"""Tests for R09 vLLM 0.36.0 + TP>1 Replicated QSA overlay & unified CLI."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch

from lastkv.integrations.vllm.cli import (
    apply_vllm_patch,
    detect_vllm_overlay_target,
    revert_vllm_patch,
    vllm_patch_status,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONTRIB_036 = REPO_ROOT / "contrib" / "vllm-0.36.0-qwen4-tp2" / "overlay" / "vllm"


def _make_mock_vllm(tmp_path: Path, version: str) -> Path:
    root = tmp_path / f"mock_vllm_{version}"
    root.mkdir(parents=True)
    (root / "_version.py").write_text(f'__version__ = "{version}"\n', encoding="utf-8")
    (root / "__init__.py").write_text("from ._version import __version__\n", encoding="utf-8")
    # Both 0.35 and 0.36 may contain hisparse/qsa_indexer; 0.36 adds _LAYER_DIM_C in kv_cache_layout.py
    (root / "v1" / "hisparse").mkdir(parents=True)
    (root / "v1" / "hisparse" / "binding.py").write_text("# mock hisparse\n", encoding="utf-8")
    if version.startswith("0.36"):
        (root / "v1" / "kv_cache_layout.py").write_text("_LAYER_DIM_C = 1\n", encoding="utf-8")
    # Seed one existing file to verify backup + byte-for-byte restoration on revert
    sched = root / "v1" / "core" / "sched" / "scheduler.py"
    sched.parent.mkdir(parents=True, exist_ok=True)
    sched.write_text("# original upstream scheduler\n", encoding="utf-8")
    return root


@pytest.mark.parametrize("version,expected_target", [("0.35.0", "vllm-0.35"), ("0.36.0", "vllm-0.36")])
def test_vllm_cli_auto_detect_apply_status_revert(tmp_path: Path, version: str, expected_target: str) -> None:
    mock_dir = _make_mock_vllm(tmp_path, version)
    assert detect_vllm_overlay_target(mock_dir) == expected_target

    res_apply = apply_vllm_patch(mock_dir, target="auto")
    assert res_apply["overlay_target"] == expected_target
    assert res_apply["num_files"] >= 9
    assert (mock_dir / "models" / "qwen4_exp" / "nvidia" / "ops" / "qsa_lastkv.py").is_file()
    if expected_target == "vllm-0.36":
        assert (mock_dir / "models" / "qwen4_exp" / "nvidia" / "ops" / "qsa_lastkv_expand.py").is_file()

    st = vllm_patch_status(mock_dir)
    assert st["installed"] is True
    assert st["overlay_target"] == expected_target
    assert st["mismatched_files"] == []
    assert st["missing_files"] == []

    rev = revert_vllm_patch(mock_dir)
    assert rev["reverted"] is True
    assert (mock_dir / "v1" / "core" / "sched" / "scheduler.py").read_text(encoding="utf-8") == (
        "# original upstream scheduler\n"
    )
    assert not (mock_dir / "models" / "qwen4_exp" / "nvidia" / "ops" / "qsa_lastkv.py").exists()
    assert vllm_patch_status(mock_dir)["installed"] is False


def test_vllm_036_and_035_overlays_have_tp_replication_and_r01_r02_r04_hooks() -> None:
    for overlay_root in (
        REPO_ROOT / "lastkv" / "integrations" / "vllm" / "qwen4_overlay",
        CONTRIB_036,
    ):
        qsa_src = (overlay_root / "models" / "qwen4_exp" / "nvidia" / "qsa.py").read_text(encoding="utf-8")
        assert "_lastkv_replicate_attn" in qsa_src
        assert "disable_tp=self._lastkv_replicate_attn" in qsa_src
        assert "short_ctx_bypass" in qsa_src

        sched_src = (overlay_root / "v1" / "core" / "sched" / "scheduler.py").read_text(encoding="utf-8")
        assert "rem_in_chunk" in sched_src
        assert "_maybe_pin_lastkv_tool_blocks" in sched_src

        mgr_src = (overlay_root / "v1" / "core" / "single_type_kv_cache_manager.py").read_text(encoding="utf-8")
        assert "def pin_request_blocks" in mgr_src

        runner_src = (overlay_root / "v1" / "worker" / "gpu" / "model_runner.py").read_text(encoding="utf-8")
        assert "_mask_evicted_unpinned_blocks" in runner_src


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for vLLM 0.36 Triton expand kernel")
def test_vllm_036_qsa_block_expand_kernel_parity() -> None:
    mod_path = CONTRIB_036 / "models" / "qwen4_exp" / "nvidia" / "ops" / "qsa_lastkv_expand.py"
    spec = importlib.util.spec_from_file_location("qsa_lastkv_expand", mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    compress_ratio = 16
    selected = torch.tensor(
        [
            [0, 1, 2, -1],
            [2, 5, 6, 7],
            [0, -1, -1, -1],
        ],
        dtype=torch.int32,
        device="cuda",
    )
    logical_positions = torch.tensor([60, 130, 12], dtype=torch.int64, device="cuda")
    out = mod.build_lastkv_token_indices(selected, logical_positions, compress_ratio)

    assert out.shape == (3, 4 * compress_ratio + compress_ratio - 1 + 1)
    # Row 0: visible=3 blocks [0,1,2] -> 0..47, plus causal open tail 48..60 (61 total tokens)
    row0_valid = int(out[0, -1].item())
    row0_toks = [int(x) for x in out[0, :-1].tolist() if x >= 0]
    assert row0_valid == 61 and len(row0_toks) == 61
    assert row0_toks == list(range(61))
    # Row 2: pos=12 < compress_ratio=16 -> visible=0, open tail 0..12 (13 tokens)
    assert int(out[2, -1].item()) == 13
    assert [int(x) for x in out[2, :-1].tolist() if x >= 0] == list(range(13))
