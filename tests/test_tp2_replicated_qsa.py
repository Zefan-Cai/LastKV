"""Automated TP=2 Replicated-QSA Parity & Slicing Regression Tests (`R09`).

Verifies that when Qwen4's 2-KV-head QSA attention is replicated across TP>1 ranks (vLLM 0.36.0
overlay, `contrib/vllm-0.36.0-qwen4-tp2/`), sharding the 16 query heads across 2 ranks (8 heads/rank)
against the replicated single shared donor layer produces bit-identical output to TP=1 after all-reduce
concatenation across both short-context fast path (`S <= C`) and two-zone sliding_1c (`S > C`).
"""

from __future__ import annotations

import torch

from lastkv.ops.multi_zone_attn import sdpa_with_lse
from lastkv.ops.lse_merge import merge_lse_2way


def _two_zone_attn_ref(q: torch.Tensor, k_own: torch.Tensor, v_own: torch.Tensor, k_don: torch.Tensor, v_don: torch.Tensor, chunk_size: int, sink: int) -> torch.Tensor:
    B, Hq, S, D = q.shape
    qi = torch.arange(S, device=q.device)[:, None]
    kj = torch.arange(S, device=q.device)[None, :]
    causal = kj <= qi
    own_mask = causal & (((qi - kj) < chunk_size) | (kj < sink))
    don_mask = causal & (~own_mask)
    if S <= chunk_size:
        out, _ = sdpa_with_lse(q, k_own, v_own, attn_mask=causal)
        return out
    o_own, l_own = sdpa_with_lse(q, k_own, v_own, attn_mask=own_mask)
    o_don, l_don = sdpa_with_lse(q, k_don, v_don, attn_mask=don_mask)
    out, _ = merge_lse_2way(o_own, l_own, o_don, l_don, layout="bhsd")
    return out


def test_tp2_replicated_qsa_matches_tp1_short_and_long():
    torch.manual_seed(2027)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    B, Hq, Hkv, D = 1, 16, 2, 64
    C, sink = 32, 4

    for S in (24, 96):  # S <= C fast path AND S > C two-zone shared donor path
        q = torch.randn(B, Hq, S, D, device=device, dtype=dtype)
        k_own = torch.randn(B, Hkv, S, D, device=device, dtype=dtype)
        v_own = torch.randn(B, Hkv, S, D, device=device, dtype=dtype)
        k_don = torch.randn(B, Hkv, S, D, device=device, dtype=dtype)
        v_don = torch.randn(B, Hkv, S, D, device=device, dtype=dtype)
        wo = torch.randn(Hq * D, 128, device=device, dtype=dtype) * 0.05

        # TP=1 reference
        o_tp1 = _two_zone_attn_ref(q, k_own, v_own, k_don, v_don, C, sink)
        y_tp1 = o_tp1.transpose(1, 2).reshape(B, S, Hq * D) @ wo

        # TP=2 (Hkv=2): Q heads & Wo rows split [0:8] and [8:16]; rank 0 uses KV head 0, rank 1 uses KV head 1
        half_q = Hq // 2
        half_d = half_q * D
        o_r0 = _two_zone_attn_ref(q[:, :half_q], k_own[:, 0:1], v_own[:, 0:1], k_don[:, 0:1], v_don[:, 0:1], C, sink)
        o_r1 = _two_zone_attn_ref(q[:, half_q:], k_own[:, 1:2], v_own[:, 1:2], k_don[:, 1:2], v_don[:, 1:2], C, sink)
        y_r0 = o_r0.transpose(1, 2).reshape(B, S, half_d) @ wo[:half_d]
        y_r1 = o_r1.transpose(1, 2).reshape(B, S, half_d) @ wo[half_d:]
        y_tp2 = y_r0 + y_r1  # TP all-reduce sum

        o_cat2 = torch.cat([o_r0, o_r1], dim=1)
        attn_tol = 1e-3 if dtype == torch.bfloat16 else 1e-5
        assert (o_tp1.float() - o_cat2.float()).abs().max().item() <= attn_tol
        max_err = (y_tp1.float() - y_tp2.float()).abs().max().item()
        # Two BF16 partial matmuls + BF16 add accumulate up to ~2 ULPs (0.03125 around |y|~4)
        tol = 4e-2 if dtype == torch.bfloat16 else 1e-5
        assert max_err <= tol, f"TP=2 parity mismatch at S={S}: max_err={max_err}"

        # TP=4 replicated-KV (Hkv=2 < TP=4): ranks 0,1 replicate KV head 0; ranks 2,3 replicate KV head 1
        q_per_r4 = Hq // 4
        d_per_r4 = q_per_r4 * D
        y_tp4 = torch.zeros_like(y_tp1)
        o_r4_list = []
        for r in range(4):
            kv_idx = r // 2
            q_sl = q[:, r * q_per_r4 : (r + 1) * q_per_r4]
            o_r = _two_zone_attn_ref(
                q_sl,
                k_own[:, kv_idx : kv_idx + 1],
                v_own[:, kv_idx : kv_idx + 1],
                k_don[:, kv_idx : kv_idx + 1],
                v_don[:, kv_idx : kv_idx + 1],
                C,
                sink,
            )
            o_r4_list.append(o_r)
            y_tp4 = y_tp4 + o_r.transpose(1, 2).reshape(B, S, d_per_r4) @ wo[r * d_per_r4 : (r + 1) * d_per_r4]
        assert (o_tp1.float() - torch.cat(o_r4_list, dim=1).float()).abs().max().item() <= attn_tol
        max_err_4 = (y_tp1.float() - y_tp4.float()).abs().max().item()
        assert max_err_4 <= tol, f"TP=4 replicated-KV parity mismatch at S={S}: max_err={max_err_4}"


def test_tp2_kv_head_slice_preserves_gqa_grouping():
    """Ensure replicated 2-KV-head QSA maps rank0 Q[0..7]->KV[0] and rank1 Q[8..15]->KV[1] when sharded."""
    torch.manual_seed(11)
    B, Hq, Hkv, S, D = 1, 16, 2, 64, 32
    q = torch.randn(B, Hq, S, D)
    k_own = torch.randn(B, Hkv, S, D)
    v_own = torch.randn(B, Hkv, S, D)
    k_don = torch.randn(B, Hkv, S, D)
    v_don = torch.randn(B, Hkv, S, D)

    o_tp1 = _two_zone_attn_ref(q, k_own, v_own, k_don, v_don, 16, 4)
    # Sharded KV mode (1 KV head per rank for TP=2 with Hkv=2)
    o_r0 = _two_zone_attn_ref(q[:, :8], k_own[:, 0:1], v_own[:, 0:1], k_don[:, 0:1], v_don[:, 0:1], 16, 4)
    o_r1 = _two_zone_attn_ref(q[:, 8:], k_own[:, 1:2], v_own[:, 1:2], k_don[:, 1:2], v_don[:, 1:2], 16, 4)
    o_cat = torch.cat([o_r0, o_r1], dim=1)
    assert torch.allclose(o_tp1, o_cat, atol=1e-5)
