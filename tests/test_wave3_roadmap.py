"""Unit tests covering Roadmap Wave 3 deliverables: R12, R15, R17, and R19."""

from __future__ import annotations

import json
import os
import sys

import pytest
import torch
import torch.nn as nn

from lastkv.integrations.comfyui import (
    LastKVStreamingKVCacheConfig,
    LastKVVideoDiTPatcher,
    NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS,
)
from lastkv.ops.l2_persistent_lastkv import L2PersistingWindow, l2_persistent_shared_kv_decode
from lastkv.ops.mla_lastkv import MLALastKVConfig, MLALastKVConsumerAdapter, quantize_dequantize_latent


def test_r12_multihop_constraint_mix_builder(tmp_path) -> None:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, os.path.join(repo_root, "scripts"))
    from build_multihop_constraint_retrofit_mix import build_targeted_mix

    samples = build_targeted_mix(num_samples=32, seed=7, distractor_paras=2)
    assert len(samples) == 32
    cats = {s["category"] for s in samples}
    assert cats == {
        "multihop_table_qa",
        "strict_rubric_constraints",
        "bounded_cot_csp",
        "repeated_entity_state_transitions",
    }
    trans = [s for s in samples if s["category"] == "repeated_entity_state_transitions"]
    assert all(len(s["intermediate_transitions"]) >= 20 for s in trans)

    for s in samples:
        assert s["prompt"] and s["reference_answer"]
        if s["category"] == "strict_rubric_constraints":
            assert s["reference_answer"].startswith("## Opening Memo")
            for forbid in s["checks"]["forbidden_ids"]:
                assert forbid not in s["reference_answer"]


def test_r15_comfyui_video_dit_patcher_and_vlm_calculator() -> None:
    assert "LastKVVideoDiTPatcher" in NODE_CLASS_MAPPINGS
    assert "LastKVStreamingKVCacheConfig" in NODE_DISPLAY_NAME_MAPPINGS

    class DummyVideoDiT(nn.Module):
        def __init__(self, n_blocks: int = 24):
            super().__init__()
            self.blocks = nn.ModuleList([nn.Identity() for _ in range(n_blocks)])

    dit = DummyVideoDiT(n_blocks=50)
    (cfg,) = LastKVStreamingKVCacheConfig().build(
        chunk_tokens=1950,
        donor_layer=-1,
        max_history_chunks=80,
        num_kv_heads=56,
        head_dim=128,
        kv_dtype="bfloat16",
    )
    patched, summary = LastKVVideoDiTPatcher().patch(dit, cfg)
    assert patched._lastkv_dit_state.donor_layer == 49
    assert patched.blocks[49]._lastkv_role == "donor"
    assert patched.blocks[0]._lastkv_role == "consumer"
    assert "LastKV patched 50 blocks" in summary

    mem = patched._lastkv_dit_state.kv_memory_bytes(seq_len=1950 * 80)
    assert mem["full_kv_bytes"] > 20 * mem["lastkv_total_bytes"]

    # Verify streaming VLM calculator endurance ratios
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, os.path.join(repo_root, "examples"))
    from streaming_vlm_calculator import DEFAULT_PROFILES, compute_endurance

    res_12g = compute_endurance(DEFAULT_PROFILES[0], fps=1.0, tokens_per_frame=128)
    assert res_12g["endurance_gain_vs_fullkv_bf16"]["lastkv_bf16_x"] > 7.5
    assert res_12g["endurance_gain_vs_fullkv_bf16"]["lastkv_int4_x"] > 25.0
    assert res_12g["regimes"]["lastkv_int4_kv"]["duration_hours"] > 5.0


def test_r17_mla_lastkv_accounting_and_forward_backward() -> None:
    cfg = MLALastKVConfig(
        num_layers=27,
        num_heads=16,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        adapter_rank=32,
        int4_group_size=32,
    )
    bpt = cfg.bytes_per_token_table()
    assert bpt["mla_all_layers_bf16"] == 31104.0
    assert bpt["lastkv_mla_1l_bf16"] == 1152.0
    assert bpt["lastkv_mla_1l_fp8"] == 576.0
    assert bpt["lastkv_mla_1l_int4_fp8scale_fp8rope"] == 336.0
    assert bpt["lastkv_mla_1l_int4_bf16scale_fp8rope"] == 352.0

    small_cfg = MLALastKVConfig(
        num_layers=8,
        num_heads=4,
        kv_lora_rank=64,
        qk_nope_head_dim=16,
        qk_rope_head_dim=16,
        v_head_dim=16,
        adapter_rank=16,
        int4_group_size=32,
    )
    adapter = MLALastKVConsumerAdapter(small_cfg)
    B, S_past, S_loc = 2, 24, 8
    q_nope = torch.randn(B, 4, S_loc, 16)
    q_rope = torch.randn(B, 4, S_loc, 16)
    c_loc = torch.randn(B, S_loc, 64)
    kr_loc = torch.randn(B, S_loc, 16)
    c_donor = torch.randn(B, S_past, 64, requires_grad=True)
    kr_donor = torch.randn(B, S_past, 16)

    out_bf16 = adapter(q_nope, q_rope, c_loc, kr_loc, c_donor, kr_donor, quant_mode="bf16")
    out_int4 = adapter(q_nope, q_rope, c_loc, kr_loc, c_donor, kr_donor, quant_mode="int4_fp8")
    assert out_bf16.shape == (B, 4, S_loc, 16)
    assert out_int4.shape == (B, 4, S_loc, 16)
    cos = torch.nn.functional.cosine_similarity(out_bf16.detach().flatten(), out_int4.detach().flatten(), dim=0)
    assert float(cos.item()) > 0.95

    out_int4.sum().backward()
    assert c_donor.grad is not None and c_donor.grad.abs().sum().item() > 0.0


def test_r19_l2_persistent_shared_kv_decode_parity() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    torch.manual_seed(0)
    B, H_q, H_kv, S, D = 1, 8, 2, 2048, 128
    q = torch.randn(B, H_q, 1, D, device=device, dtype=dtype)
    k = torch.randn(B, H_kv, S, D, device=device, dtype=dtype)
    v = torch.randn(B, H_kv, S, D, device=device, dtype=dtype)

    # Exact PyTorch FP32 reference
    g = H_q // H_kv
    scores = torch.matmul(q.float(), k.float().repeat_interleave(g, dim=1).transpose(-2, -1)) * (D ** -0.5)
    lse_ref = torch.logsumexp(scores, dim=-1)
    out_ref = torch.matmul(torch.softmax(scores, dim=-1), v.float().repeat_interleave(g, dim=1)).to(dtype)

    with L2PersistingWindow(k, max_persist_bytes=8 * 1024 * 1024, enabled=True) as win:
        out, lse = l2_persistent_shared_kv_decode(q, k, v, num_splits=16, use_evict_last=True)
        if device.type == "cpu":
            assert not win.active

    max_err_o = (out.float() - out_ref.float()).abs().max().item()
    max_err_lse = (lse.float() - lse_ref.float()).abs().max().item()
    assert max_err_o < 5e-3, f"Output parity error too large: {max_err_o}"
    assert max_err_lse < 5e-3, f"LSE parity error too large: {max_err_lse}"

    if device.type == "cuda" and hasattr(torch, "float8_e4m3fn"):
        k_fp8 = k.to(torch.float8_e4m3fn)
        v_fp8 = v.to(torch.float8_e4m3fn)
        scores_f = torch.matmul(
            q.float(), k_fp8.float().repeat_interleave(g, dim=1).transpose(-2, -1)
        ) * (D ** -0.5)
        out_f_ref = torch.matmul(torch.softmax(scores_f, dim=-1), v_fp8.float().repeat_interleave(g, dim=1)).to(dtype)
        out_f, _ = l2_persistent_shared_kv_decode(q, k_fp8, v_fp8, num_splits=16, use_evict_last=True)
        assert (out_f.float() - out_f_ref.float()).abs().max().item() < 5e-3
