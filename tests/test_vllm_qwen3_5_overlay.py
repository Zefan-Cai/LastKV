"""Unit tests for the opt-in vLLM V1 Qwen3.5 (8L -> 1L) LastKV serving overlay."""

from __future__ import annotations

import importlib.util
import os
import tempfile
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from lastkv.integrations.vllm.cli import get_overlay_dir
from lastkv.models.qwen3_5 import PartialRoPEDualSubspaceAdapter


def _load_qwen3_5_ops_module():
    ops_path = get_overlay_dir() / "model_executor" / "layers" / "attention" / "qwen3_5_lastkv_ops.py"
    spec = importlib.util.spec_from_file_location("qwen3_5_lastkv_ops_test", ops_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_vllm_qwen3_5_overlay_manifest_completeness() -> None:
    overlay_dir = get_overlay_dir()
    expected = {
        "model_executor/layers/attention/attention.py",
        "model_executor/layers/attention/qwen3_5_lastkv_ops.py",
        "model_executor/models/qwen3_5.py",
        "model_executor/models/qwen3_next.py",
        "models/qwen3_5/nvidia/model.py",
    }
    for rel in expected:
        assert (overlay_dir / rel).is_file(), f"Missing overlay file: {rel}"


def test_qwen3_5_consumer_context_parity_with_pytorch_adapter() -> None:
    ops = _load_qwen3_5_ops_module()
    assert ops.compute_qwen3_5_apc_safe_sliding_window(2048, 576) == 4096
    assert ops.compute_qwen3_5_apc_safe_sliding_window(2048, 4096) == 6144

    torch.manual_seed(123)
    ad = PartialRoPEDualSubspaceAdapter(
        num_kv_heads=4,
        num_q_heads=16,
        head_dim=64,
        rotary_dim=16,
        dyn_rank=8,
        gated_dyn=True,
    )
    with torch.no_grad():
        ad.mk_rope_a.normal_(1.0, 0.1)
        ad.mk_rope_b.normal_(0.0, 0.1)
        ad.mk_nope.normal_(0.0, 0.2)
        ad.mv.normal_(0.0, 0.2)
        ad.dynq_w2.normal_(0.0, 0.1)
        ad.dyno_w2.normal_(0.0, 0.1)

    with tempfile.TemporaryDirectory() as td:
        ap = os.path.join(td, "lastkv_alphas.safetensors")
        save_file(ad.export_state(prefix="adapter.15"), ap)

        # TP=1 full parity
        ctx = ops.LastKVQwen3_5ConsumerContext(
            layer_idx=15,
            donor_layer_idx=23,
            chunk_size=2048,
            sink_tokens=256,
            num_heads=16,
            num_kv_heads=4,
            total_num_heads=16,
            total_num_kv_heads=4,
            head_dim=64,
            rotary_dim=16,
            scaling=64 ** -0.5,
            tp_rank=0,
            tp_size=1,
            alphas_path=ap,
        )
        ctx.to_device(torch.device("cpu"), torch.float32)

        q_bhsd = torch.randn(1, 16, 12, 64, dtype=torch.float32)
        o_bhsd = torch.randn(1, 16, 12, 64, dtype=torch.float32)
        q_nhd = q_bhsd[0].transpose(0, 1).contiguous()
        o_nhd = o_bhsd[0].transpose(0, 1).contiguous()

        qp_pt = ad.project_query(q_bhsd)[0].transpose(0, 1)
        qp_vllm = ctx.project_query(q_nhd)
        assert torch.allclose(qp_pt, qp_vllm, atol=2e-2, rtol=2e-2)

        op_pt = ad.project_donor_output(o_bhsd, q_raw_bhsd=q_bhsd)[0].transpose(0, 1)
        op_vllm = ctx.project_donor_output(o_nhd, q_nhd)
        assert torch.allclose(op_pt, op_vllm, atol=2e-2, rtol=2e-2)

        # TP=2 shard parity on rank 1 (heads 8..15, kv_heads 2..3)
        ctx_r1 = ops.LastKVQwen3_5ConsumerContext(
            layer_idx=15,
            donor_layer_idx=23,
            chunk_size=2048,
            sink_tokens=256,
            num_heads=8,
            num_kv_heads=2,
            total_num_heads=16,
            total_num_kv_heads=4,
            head_dim=64,
            rotary_dim=16,
            scaling=64 ** -0.5,
            tp_rank=1,
            tp_size=2,
            alphas_path=ap,
        )
        ctx_r1.to_device(torch.device("cpu"), torch.float32)
        assert torch.allclose(qp_vllm[:, 8:, :], ctx_r1.project_query(q_nhd[:, 8:, :]), atol=1e-5)
        assert torch.allclose(
            op_vllm[:, 8:, :], ctx_r1.project_donor_output(o_nhd[:, 8:, :], q_nhd[:, 8:, :]), atol=1e-5
        )
