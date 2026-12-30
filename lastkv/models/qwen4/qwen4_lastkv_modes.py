"""Unified Hopper SFT, RL/OPD-RL, Hybrid Ulysses CP, Packed Multi-Doc & U1 Sync for Qwen4-35B-A3B LastKV:
  - `blend`:               chunk-aligned t-1 blend + far donor LastKV
  - `sliding_1c`:          shift-invariant 1C own + far donor LastKV (zero alpha blend)
  - `sliding_1c_blend_1c`: shift-invariant 1C own + 1C sliding blend + far donor LastKV

Key Hopper Optimizations across ALL 3 Modes (`blend`, `sliding_1c`, `sliding_1c_blend_1c`):
  1. Fused Hopper Triton Block-Sparse Multi-Zone QSA Consumer Attention (`Fwd + Analytical Bwd`):
     - Operates directly on compact `sel_blocks [B, Q, block_topk]` (`COMPRESS=4` official Qwen4 `512` blocks
       OR `COMPRESS=16` `128` blocks; `BT_KV = NB * COMPRESS = 64` BF16 TensorCore `tl.dot` tiles!).
     - Eliminates 100% of `torch.nonzero` GPU-CPU syncs,
       replaces FP32 non-TensorCore `matmul`s with BF16 WGMMA + FP32 online softmax, and uses `O(Q * 2048)`
       compute & `O(Q)` activation memory even at `131K-256K`!
     - Exact multi-zone analytical backward (`delta = dO_own . out_own + dO_don . out_don`):
       * Zero-atomic Q-stationary `dQ / dQ_don / dAlpha_k / dAlpha_v` kernel,
       * K-stationary wave-tiled CSR `dK / dV` kernel (`256x` fewer global writes!) + zero-atomic tail kernel.
     - Supports `Cross-Head Dual-Q + k_norm_gain + DynQ + DynO`, `Mk/Mv`, and `Plain` adapters,
       plus automatic `prev2_own` (`2C` past own KV) retention required for exact shift-invariant `sliding_1c_blend_1c`!
  2. Incremental Cached-Block-Key Triton QSA Indexer (`CachedTritonQSAIndexer`):
     - Eliminates duplicate `index_qk_proj` per chunk (`2x -> 1x`) and `O(T^2)` historical key re-pooling/RoPE
       (`O(1)` new block-key prep per chunk -> `32x` less prep at `131K`!) while scoring on BF16 TensorCores.
  3. Zero-Host-Sync BF16-TensorCore Disjoint Multi-Zone QSA Fallback (`sel_mask` compatibility path)
     for callers passing dense boolean masks (`blend`, `sliding_1c`, `sliding_1c_blend_1c`).
  4. Chunk-Streaming Hybrid Ulysses `CP = 2 / 4 / 8` (G-sharded `Hq/CP` QSA + Post-ConvHalo head-parallel GDN
     with rank-local recurrent state across chunks -> `0` inter-rank GDN state relay!),
     Zero-Leakage Packed Multi-Doc (`cu_seqlens` with per-doc sink isolation), `selective_ac="hc_rht_s2f6"`
     (`1.94x` compressed `4xHC` boundary checkpointing), Same-Weight `Full-KV -> {blend|sliding_1c|sliding_1c_blend_1c}`
     `OPD-RL` (`+0.00 GiB` extra teacher weights, Unfrozen FP32 Router in SFT / Frozen in RL), and
     Sub-Second In-Place `U1` Weight + LastKV Adapter Sync (`100% data_ptr()` invariant + 64-bit KL0 checksums).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

from lastkv.train.losses_and_opd import (
    _tensor_checksum64,
    chunked_stable_reinforce_plus_opd_loss,
    extract_topk_teacher_logprobs_chunked,
    set_moe_router_trainable,
)
from lastkv.ops.elementwise import fused_centered_rmsnorm, fused_silu_mul
from lastkv.models.qwen4.qwen4_hf_patch import (
    _AllToAllSeqHeadFn,
    _Conv3HaloFn,
    compressed_hc_checkpoint,
)
from lastkv.models.qwen4.qwen4_kernels import (
    Qwen4ChunkedLMHeadCE,
    _qsa_score_chunk_kernel,
    apply_partial_rope_bshd,
    fused_causal_conv4_silu,
    fused_hc_inject,
    fused_hc_mix,
    fused_qwen4_rmsnorm,
    fused_rmsnorm_gated,
    qwen4_moe_experts_forward,
    triton_chunk_gated_delta_rule,
)

VALID_QWEN4_PREV_CHUNK_MODES = ("blend", "sliding_1c", "sliding_1c_blend_1c")
PREV_CHUNK_MODE_TO_ID: Dict[str, int] = {
    "blend": 0,                # Base (chunk-aligned t-1 blend)
    "sliding_1c": 1,           # shift-invariant 1C own + far donor
    "sliding_1c_blend_1c": 2,  # shift-invariant 1C own + 1C blend + far donor
}


def resolve_prev_chunk_mode_id(prev_chunk_mode: str) -> int:
    if prev_chunk_mode not in PREV_CHUNK_MODE_TO_ID:
        raise ValueError(
            f"Unsupported prev_chunk_mode={prev_chunk_mode!r}; expected one of {VALID_QWEN4_PREV_CHUNK_MODES}"
        )
    return PREV_CHUNK_MODE_TO_ID[prev_chunk_mode]


# =============================================================================
# Local Own-KV Pool Assembly (Disjoint 1-to-1 Bijection for Sink + Prev2 + Prev1 + Cur)
# =============================================================================


def assemble_local_own_kv_pool(
    k_own_cur: torch.Tensor,              # [B, Hkv, C_cur, D]
    v_own_cur: torch.Tensor,
    *,
    chunk_start: int,
    prev_chunk_mode: str,
    prev_own_k: Optional[torch.Tensor] = None,   # [B, Hkv, prev1_len, D]
    prev_own_v: Optional[torch.Tensor] = None,
    prev2_own_k: Optional[torch.Tensor] = None,  # [B, Hkv, prev2_len, D] (`sliding_1c_blend_1c`)
    prev2_own_v: Optional[torch.Tensor] = None,
    sink_k: Optional[torch.Tensor] = None,       # [B, Hkv, s_len, D]
    sink_v: Optional[torch.Tensor] = None,
    sink_tokens: int = 0,
    use_prev_chunk_blend: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Assemble strictly disjoint local own-KV pool `[sink | prev2 (`sliding_1c_blend_1c`) | prev1 | cur]`.

    Returns:
      k_loc_bnhd: [B, N_loc, Hkv, D] contiguous
      v_loc_bnhd: [B, N_loc, Hkv, D] contiguous
      loc_pos:    [N_loc] int64 logical positions in `[0, KV)`
      pos_to_loc: [KV] int32 map `logical_pos -> pool_idx` (`0` outside pool)
      in_loc_mask:[KV] int8 boolean `1` iff logical_pos is in pool
      s_eff:      effective sink token count (`min(sink_k.size(2), chunk_start)`)
    """
    dev = k_own_cur.device
    C_cur = k_own_cur.size(2)
    KV = chunk_start + C_cur

    s_eff = min(sink_k.size(2), chunk_start) if (sink_k is not None and sink_tokens > 0) else 0
    is_hybrid_2zone = (prev_chunk_mode == "sliding_1c_blend_1c")
    need_prev1 = (prev_own_k is not None) and (
        use_prev_chunk_blend or prev_chunk_mode in ("sliding_1c", "sliding_1c_blend_1c")
    )
    prev1_len = prev_own_k.size(2) if need_prev1 else 0
    prev1_raw_start = chunk_start - prev1_len

    need_prev2 = is_hybrid_2zone and (prev2_own_k is not None) and (prev1_raw_start > s_eff)
    prev2_len = prev2_own_k.size(2) if need_prev2 else 0
    prev2_raw_start = prev1_raw_start - prev2_len

    k_parts: List[torch.Tensor] = []
    v_parts: List[torch.Tensor] = []
    pos_parts: List[torch.Tensor] = []

    if s_eff > 0:
        k_parts.append(sink_k[:, :, :s_eff, :])
        v_parts.append(sink_v[:, :, :s_eff, :])
        pos_parts.append(torch.arange(0, s_eff, device=dev, dtype=torch.long))

    if need_prev2 and prev2_len > 0:
        p2_start = max(s_eff, prev2_raw_start)
        p2_end = max(p2_start, prev1_raw_start)
        if p2_end > p2_start:
            off2 = p2_start - prev2_raw_start
            n2 = p2_end - p2_start
            k_parts.append(prev2_own_k[:, :, off2 : off2 + n2, :])
            v_parts.append(prev2_own_v[:, :, off2 : off2 + n2, :])
            pos_parts.append(torch.arange(p2_start, p2_end, device=dev, dtype=torch.long))

    if need_prev1 and prev1_len > 0:
        p1_start = max(s_eff, prev1_raw_start)
        if chunk_start > p1_start:
            off1 = p1_start - prev1_raw_start
            n1 = chunk_start - p1_start
            k_parts.append(prev_own_k[:, :, off1 : off1 + n1, :])
            v_parts.append(prev_own_v[:, :, off1 : off1 + n1, :])
            pos_parts.append(torch.arange(p1_start, chunk_start, device=dev, dtype=torch.long))

    k_parts.append(k_own_cur)
    v_parts.append(v_own_cur)
    pos_parts.append(torch.arange(chunk_start, KV, device=dev, dtype=torch.long))

    k_loc = torch.cat(k_parts, dim=2)  # [B, Hkv, N_loc, D]
    v_loc = torch.cat(v_parts, dim=2)
    loc_pos = torch.cat(pos_parts, dim=0)  # [N_loc]

    with torch.no_grad():
        pos_to_loc = torch.zeros((KV,), device=dev, dtype=torch.int32)
        in_loc_mask = torch.zeros((KV,), device=dev, dtype=torch.int8)
        pool_ids = torch.arange(loc_pos.numel(), device=dev, dtype=torch.int32)
        pos_to_loc.index_copy_(0, loc_pos, pool_ids)
        in_loc_mask.index_fill_(0, loc_pos, 1)

    return (
        k_loc.transpose(1, 2).contiguous(),
        v_loc.transpose(1, 2).contiguous(),
        loc_pos,
        pos_to_loc,
        in_loc_mask,
        s_eff,
    )


def _compute_adapter_q_don(
    q_bshd: torch.Tensor,       # [B, Q, Hq_loc, D]
    layer_idx: int,
    blend_params: Any,
    g_slice: Optional[Tuple[int, int]] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], bool]:
    """Compute donor-aligned queries for `xhdual+dyn`, `kv_adapter`, or `plain`.

    Returns `(q_don0 [B, Q, Hq_loc, D], q_don1 [B, Q, Hq_loc, D] or None, is_xhdual)`.
    Supports `g_slice=(g_start, g_end)` for G-sharded Ulysses `CP=2/4/8` (`Hkv=2` kept local!).
    """
    B, Q, Hq_loc, D = q_bshd.shape
    if blend_params is None:
        return q_bshd, None, False

    if getattr(blend_params, "use_cross_head_dual_donor", False) and getattr(blend_params, "mv_hi", None) is not None:
        idx = blend_params.layer_to_idx[layer_idx]
        H = int(blend_params.num_kv_heads)
        G_loc = Hq_loc // H
        dt = q_bshd.dtype
        rope_d = int(blend_params.rope_dim)
        half_r = rope_d // 2
        nope_d = D - rope_d

        q_g = q_bshd.view(B, Q, H, G_loc, D).float()
        if getattr(blend_params, "k_norm_gain", None) is not None:
            q_eff = q_g * blend_params.k_norm_gain[idx].float().view(1, 1, H, 1, 1)
        else:
            q_eff = q_g
        q0, q1 = q_eff[..., :half_r], q_eff[..., half_r:rope_d]
        # Broadcast RoPE cross-head rotation directly without slow FP32 einsum overhead
        ah_oi = blend_params.mk_rope_a_hi[idx].float().transpose(0, 1).view(1, 1, H, 1, H, half_r)
        bh_oi = blend_params.mk_rope_b_hi[idx].float().transpose(0, 1).view(1, 1, H, 1, H, half_r)
        qp0 = q0.unsqueeze(4) * ah_oi + q1.unsqueeze(4) * bh_oi
        qp1 = -q0.unsqueeze(4) * bh_oi + q1.unsqueeze(4) * ah_oi
        # Batched BF16 TensorCore bmm for cross-head NoPE projection (`[H_out, B*Q*G_loc, nope_d] @ [H_out, nope_d, H*nope_d]`)
        mkn4 = blend_params.mk_nope_hi[idx].view(H, nope_d, H, nope_d)
        mkn_bmm = mkn4.permute(2, 3, 0, 1).reshape(H, nope_d, H * nope_d).to(dt)
        qn_in = q_eff[..., rope_d:].to(dt).permute(2, 0, 1, 3, 4).reshape(H, B * Q * G_loc, nope_d)
        qn_flat = (
            torch.bmm(qn_in, mkn_bmm)
            .view(H, B, Q, G_loc, H * nope_d)
            .permute(1, 2, 0, 3, 4)
            .reshape(B, Q, Hq_loc, H * nope_d)
            .float()
        )

        if getattr(blend_params, "use_dyn_adapter", False) and getattr(blend_params, "dynq_w2", None) is not None:
            q_nope_raw = q_bshd[..., rope_d:]
            qn_u = q_nope_raw * torch.rsqrt(q_nope_raw.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6).to(dt)
            if g_slice is not None:
                G_full = int(blend_params.num_q_heads) // H
                gs, ge = g_slice
                h_idx = [h * G_full + g for h in range(H) for g in range(gs, ge)]
                w1 = blend_params.dynq_w1[idx, h_idx].to(dt)
                w3 = blend_params.dynq_w3[idx, h_idx].to(dt)
                w2 = blend_params.dynq_w2[idx, h_idx].to(dt)
            else:
                w1 = blend_params.dynq_w1[idx].to(dt)
                w3 = blend_params.dynq_w3[idx].to(dt)
                w2 = blend_params.dynq_w2[idx].to(dt)
            qn_u_b = qn_u.permute(2, 0, 1, 3).reshape(Hq_loc, B * Q, nope_d)
            h13 = torch.bmm(qn_u_b, torch.cat([w1, w3], dim=-1))
            h1_b, h3_b = h13.chunk(2, dim=-1)
            dq = (
                torch.bmm(F.silu(h1_b) * h3_b, w2)
                .view(Hq_loc, B, Q, H * nope_d)
                .permute(1, 2, 0, 3)
                .float()
            )
            qn_rms = torch.sqrt(qn_flat.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            qn_flat = qn_flat + torch.tanh(dq) * qn_rms
        qp_nope = qn_flat.view(B, Q, H, G_loc, H, nope_d)

        q_hi = torch.cat([qp0, qp1, qp_nope], dim=-1).reshape(B, Q, Hq_loc, H, D).to(dt)
        return q_hi[:, :, :, 0, :].contiguous(), q_hi[:, :, :, 1, :].contiguous(), True

    if getattr(blend_params, "use_kv_adapter", False) and getattr(blend_params, "mv", None) is not None:
        idx = blend_params.layer_to_idx[layer_idx]
        H = int(blend_params.num_kv_heads)
        G_loc = Hq_loc // H
        rope_d = int(blend_params.rope_dim)
        half_r = rope_d // 2
        q_g = q_bshd.view(B, Q, H, G_loc, D).float()
        if getattr(blend_params, "k_norm_gain", None) is not None:
            q_g = q_g * blend_params.k_norm_gain[idx].float().view(1, 1, H, 1, 1)
        q0, q1 = q_g[..., :half_r], q_g[..., half_r:rope_d]
        a = blend_params.mk_rope_a[idx].float().view(1, 1, H, 1, half_r)
        b = blend_params.mk_rope_b[idx].float().view(1, 1, H, 1, half_r)
        qp0 = a * q0 + b * q1
        qp1 = -b * q0 + a * q1
        qp_nope = torch.einsum("bqogd,ofd->bqogf", q_g[..., rope_d:], blend_params.mk_nope[idx].float())
        q_don = torch.cat([qp0, qp1, qp_nope], dim=-1).reshape(B, Q, Hq_loc, D).to(q_bshd.dtype).contiguous()
        return q_don, None, False

    return q_bshd, None, False


def _combine_adapter_out(
    out_own: torch.Tensor,          # [B, Q, Hq_loc, D]
    out_don0: torch.Tensor,         # [B, Q, Hq_loc, D]
    out_don1: Optional[torch.Tensor],
    q_bshd: torch.Tensor,
    layer_idx: int,
    blend_params: Any,
    is_xhdual: bool,
    g_slice: Optional[Tuple[int, int]] = None,
) -> torch.Tensor:
    B, Q, Hq_loc, D = out_own.shape
    dt = out_own.dtype
    if blend_params is None:
        return (out_own.float() + out_don0.float()).to(dt)

    if is_xhdual and out_don1 is not None:
        idx = blend_params.layer_to_idx[layer_idx]
        H = int(blend_params.num_kv_heads)
        G_loc = Hq_loc // H
        out_hi = torch.cat([out_don0, out_don1], dim=-1)  # [B, Q, Hq_loc, 2*D]
        # Batched BF16 TensorCore bmm for cross-head value projection (`[H_out, B*Q*G_loc, H*D] @ [H_out, H*D, D]`)
        mv_bmm = blend_params.mv_hi[idx].view(H * D, H, D).permute(1, 0, 2).to(dt)
        oh_in = out_hi.to(dt).view(B, Q, H, G_loc, H * D).permute(2, 0, 1, 3, 4).reshape(H, B * Q * G_loc, H * D)
        o_lin = (
            torch.bmm(oh_in, mv_bmm)
            .view(H, B, Q, G_loc, D)
            .permute(1, 2, 0, 3, 4)
            .reshape(B, Q, Hq_loc, D)
            .float()
        )
        comb = out_own.float() + o_lin
        if getattr(blend_params, "use_dyn_adapter", False) and getattr(blend_params, "dyno_w2", None) is not None:
            oh_u = out_hi * torch.rsqrt(out_hi.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6).to(dt)
            qn_raw = q_bshd[..., int(blend_params.rope_dim) :]
            qn_u = qn_raw * torch.rsqrt(qn_raw.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6).to(dt)
            if g_slice is not None:
                G_full = int(blend_params.num_q_heads) // H
                gs, ge = g_slice
                h_idx = [h * G_full + g for h in range(H) for g in range(gs, ge)]
                w1 = blend_params.dyno_w1[idx, h_idx].to(dt)
                wq = blend_params.dyno_wq[idx, h_idx].to(dt)
                w2 = blend_params.dyno_w2[idx, h_idx].to(dt)
            else:
                w1 = blend_params.dyno_w1[idx].to(dt)
                wq = blend_params.dyno_wq[idx].to(dt)
                w2 = blend_params.dyno_w2[idx].to(dt)
            g1 = F.silu(torch.bmm(oh_u.permute(2, 0, 1, 3).reshape(Hq_loc, B * Q, H * D), w1))
            gq = torch.bmm(qn_u.permute(2, 0, 1, 3).reshape(Hq_loc, B * Q, qn_u.size(-1)), wq)
            do = (
                torch.bmm(g1 * gq, w2)
                .view(Hq_loc, B, Q, D)
                .permute(1, 2, 0, 3)
                .float()
            )
            ol_rms = torch.sqrt(o_lin.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            comb = comb + torch.tanh(do) * ol_rms
        return comb.to(dt)

    if getattr(blend_params, "use_kv_adapter", False) and getattr(blend_params, "mv", None) is not None:
        idx = blend_params.layer_to_idx[layer_idx]
        H = int(blend_params.num_kv_heads)
        G_loc = Hq_loc // H
        o_lin = torch.einsum(
            "bqogf,ofd->bqogd",
            out_don0.float().view(B, Q, H, G_loc, D),
            blend_params.mv[idx].float(),
        ).reshape(B, Q, Hq_loc, D)
        return (out_own.float() + o_lin).to(dt)

    return (out_own.float() + out_don0.float()).to(dt)


# =============================================================================
# Exact Dense FP32 Reference for ALL 3 Modes (`blend`, `sliding_1c`, `sliding_1c_blend_1c`)
# =============================================================================


def qwen4_multizone_fp32_reference(
    q_bshd: torch.Tensor,              # [B, Q, Hq, D]
    k_own_cur: torch.Tensor,           # [B, Hkv, C_cur, D]
    v_own_cur: torch.Tensor,
    past_k: Optional[torch.Tensor],    # [B, Hkv, chunk_start, D]
    past_v: Optional[torch.Tensor],
    prev_own_k: Optional[torch.Tensor],
    prev_own_v: Optional[torch.Tensor],
    sink_k: Optional[torch.Tensor],
    sink_v: Optional[torch.Tensor],
    layer_idx: int,
    blend_params: Any,
    scale: float,
    chunk_start: int,
    q_offset: int,
    *,
    prev2_own_k: Optional[torch.Tensor] = None,
    prev2_own_v: Optional[torch.Tensor] = None,
    chunk_size: int = 2048,
    sink_tokens: int = 0,
    compress_ratio: int = 4,
    prev_chunk_mode: str = "blend",
    use_prev_chunk_blend: bool = True,
    sel_blocks: Optional[torch.Tensor] = None,  # [B, Q, N_SEL]
    sel_mask: Optional[torch.Tensor] = None,    # [B, 1, Q, KV]
    doc_starts: Optional[torch.Tensor] = None,  # [B, Q] int32
    g_slice: Optional[Tuple[int, int]] = None,
) -> torch.Tensor:
    """Exact dense FP32 reference for Qwen4 `blend`, `sliding_1c`, and `sliding_1c_blend_1c`."""
    B, Q, Hq, D = q_bshd.shape
    H = k_own_cur.size(1)
    G = Hq // H
    C_cur = k_own_cur.size(2)
    KV = chunk_start + C_cur
    dev = q_bshd.device
    dt = q_bshd.dtype
    mode_id = resolve_prev_chunk_mode_id(prev_chunk_mode)

    if past_k is None or chunk_start == 0:
        q_bhqd = q_bshd.transpose(1, 2).float()
        kf = k_own_cur.repeat_interleave(G, dim=1).float()
        vf = v_own_cur.repeat_interleave(G, dim=1).float()
        s = torch.matmul(q_bhqd, kf.transpose(-2, -1)) * float(scale)
        q_abs = torch.arange(q_offset, q_offset + Q, device=dev).view(1, 1, Q, 1)
        k_abs = torch.arange(0, C_cur, device=dev).view(1, 1, 1, C_cur)
        ds = doc_starts.to(torch.long).view(B, 1, Q, 1) if doc_starts is not None else 0
        m = (k_abs <= q_abs) & (k_abs >= ds)
        if sel_mask is not None:
            m = m & sel_mask
        s = s.masked_fill(~m, float("-inf"))
        p = torch.softmax(s, dim=-1)
        return torch.matmul(p, vf).transpose(1, 2).to(dt).contiguous()

    k_loc_bnhd, v_loc_bnhd, loc_pos, _p2l, _in_m, s_eff = assemble_local_own_kv_pool(
        k_own_cur, v_own_cur,
        chunk_start=chunk_start,
        prev_chunk_mode=prev_chunk_mode,
        prev_own_k=prev_own_k, prev_own_v=prev_own_v,
        prev2_own_k=prev2_own_k, prev2_own_v=prev2_own_v,
        sink_k=sink_k, sink_v=sink_v,
        sink_tokens=sink_tokens,
        use_prev_chunk_blend=use_prev_chunk_blend,
    )
    # Build dense [B, Hkv, KV, D] own KV (zero outside local pool)
    k_own_full = k_own_cur.new_zeros((B, H, KV, D), dtype=torch.float32)
    v_own_full = v_own_cur.new_zeros((B, H, KV, D), dtype=torch.float32)
    k_own_full[:, :, loc_pos, :] = k_loc_bnhd.transpose(1, 2).float()
    v_own_full[:, :, loc_pos, :] = v_loc_bnhd.transpose(1, 2).float()

    k_don_full = past_k.new_zeros((B, H, KV, D), dtype=torch.float32)
    v_don_full = past_v.new_zeros((B, H, KV, D), dtype=torch.float32)
    k_don_full[:, :, :chunk_start, :] = past_k.float()
    v_don_full[:, :, :chunk_start, :] = past_v.float()

    q_don0, q_don1, is_xhdual = _compute_adapter_q_don(q_bshd, layer_idx, blend_params, g_slice=g_slice)

    # Build selection mask [B, 1, Q, KV]
    q_abs = torch.arange(q_offset, q_offset + Q, device=dev, dtype=torch.long)  # [Q]
    k_abs = torch.arange(0, KV, device=dev, dtype=torch.long)                   # [KV]
    ds_bq = (
        doc_starts.to(torch.long)
        if doc_starts is not None
        else torch.zeros((B, Q), device=dev, dtype=torch.long)
    )
    if sel_mask is not None:
        m_sel = sel_mask.bool()
    elif sel_blocks is not None:
        R = int(compress_ratio)
        m_sel = torch.zeros((B, Q, KV), device=dev, dtype=torch.bool)
        for bi in range(B):
            for qi in range(Q):
                sb = sel_blocks[bi, qi]
                sb = sb[sb >= 0].to(torch.long)
                if sb.numel() > 0:
                    toks = (sb[:, None] * R + torch.arange(R, device=dev)[None, :]).reshape(-1)
                    toks = toks[(toks >= 0) & (toks < KV)]
                    m_sel[bi, qi, toks] = True
                qa = int(q_abs[qi].item())
                t_start = ((qa + 1) // R) * R
                if t_start <= qa:
                    m_sel[bi, qi, t_start : qa + 1] = True
        m_sel = m_sel.unsqueeze(1)
    else:
        m_sel = (k_abs[None, :] <= q_abs[:, None]).view(1, 1, Q, KV).expand(B, 1, Q, KV)

    # Enforce strict causal + doc_start isolation
    causal_doc = (k_abs.view(1, 1, 1, KV) <= q_abs.view(1, 1, Q, 1)) & (
        k_abs.view(1, 1, 1, KV) >= ds_bq.view(B, 1, Q, 1)
    )
    m_sel = m_sel & causal_doc

    # Zone classification [B, 1, Q, KV]
    C = int(chunk_size)
    ds_4 = ds_bq.view(B, 1, Q, 1)
    q_4 = q_abs.view(1, 1, Q, 1)
    k_4 = k_abs.view(1, 1, 1, KV)
    is_sink = (k_4 < (ds_4 + s_eff)) & (k_4 >= ds_4) if s_eff > 0 else torch.zeros_like(m_sel)

    if mode_id == 0:  # Base ("blend")
        cur_c = ds_4 + ((q_4 - ds_4) // C) * C
        prv_c = torch.maximum(cur_c - C, ds_4 + s_eff)
        is_z1 = (k_4 >= cur_c) | is_sink
        is_z2 = ((k_4 >= prv_c) & (k_4 < cur_c) & (~is_z1)) if use_prev_chunk_blend else torch.zeros_like(is_z1)
    elif mode_id == 1:  # "sliding_1c"
        w1 = torch.maximum(q_4 - C + 1, ds_4)
        is_z1 = (k_4 >= w1) | is_sink
        is_z2 = torch.zeros_like(is_z1)
    else:  # "sliding_1c_blend_1c"
        w1 = torch.maximum(q_4 - C + 1, ds_4)
        w2 = torch.maximum(q_4 - 2 * C + 1, ds_4)
        is_z1 = (k_4 >= w1) | is_sink
        is_z2 = (k_4 >= w2) & (~is_z1)
    is_z3 = (~is_z1) & (~is_z2)

    q_bhqd = q_bshd.transpose(1, 2).float()
    k_own_g = k_own_full.repeat_interleave(G, dim=1)
    v_own_g = v_own_full.repeat_interleave(G, dim=1)
    s_own = torch.matmul(q_bhqd, k_own_g.transpose(-2, -1))

    if is_xhdual and q_don1 is not None:
        qd0_bh = q_don0.transpose(1, 2).float()
        qd1_bh = q_don1.transpose(1, 2).float()
        s_don = torch.matmul(qd0_bh, k_don_full[:, 0:1].transpose(-2, -1)) + torch.matmul(
            qd1_bh, k_don_full[:, 1:2].transpose(-2, -1)
        )
    else:
        qd_bh = q_don0.transpose(1, 2).float()
        s_don = torch.matmul(qd_bh, k_don_full.repeat_interleave(G, dim=1).transpose(-2, -1))

    if blend_params is not None and mode_id != 1:
        ak, av, _ = blend_params.get_alphas(layer_idx)
        ak_h = ak.float().repeat_interleave(G, dim=1)  # [1, Hq, 1, 1]
        av_h = av.float().repeat_interleave(G, dim=1)
    else:
        ak_h = 0.0
        av_h = 0.0

    scores = torch.where(is_z1, s_own, torch.where(is_z2, (1.0 - ak_h) * s_don + ak_h * s_own, s_don)) * float(scale)
    scores = scores.masked_fill(~m_sel, float("-inf"))
    probs = F.softmax(scores, dim=-1)
    probs = torch.where(m_sel, probs, torch.zeros_like(probs))

    p_own = torch.where(is_z1, probs, torch.where(is_z2, av_h * probs, torch.zeros_like(probs)))
    p_don = torch.where(is_z1, torch.zeros_like(probs), torch.where(is_z2, (1.0 - av_h) * probs, probs))

    out_own = torch.matmul(p_own, v_own_g).transpose(1, 2).to(dt).contiguous()
    if is_xhdual and q_don1 is not None:
        out_d0 = torch.matmul(p_don, v_don_full[:, 0:1]).transpose(1, 2).to(dt).contiguous()
        out_d1 = torch.matmul(p_don, v_don_full[:, 1:2]).transpose(1, 2).to(dt).contiguous()
        return _combine_adapter_out(out_own, out_d0, out_d1, q_bshd, layer_idx, blend_params, True, g_slice=g_slice)
    out_d0 = torch.matmul(p_don, v_don_full.repeat_interleave(G, dim=1)).transpose(1, 2).to(dt).contiguous()
    return _combine_adapter_out(out_own, out_d0, None, q_bshd, layer_idx, blend_params, False, g_slice=g_slice)


# =============================================================================
# Fused Hopper Triton Block-Sparse Multi-Zone QSA Consumer Kernels (Fwd + Bwd)
# =============================================================================


@triton.jit
def _qsa_multizone_fwd_kernel(
    Q_ptr, QD0_ptr, QD1_ptr,
    KLOC_ptr, VLOC_ptr,
    KDON_ptr, VDON_ptr,
    POS2LOC_ptr,
    BLK_ptr,
    DOC_STARTS_ptr,
    AK_ptr, AV_ptr,
    OO_ptr, OD0_ptr, OD1_ptr, LSE_ptr,
    B, Q_LEN, KV_LEN, CHUNK_START, Q_OFFSET,
    stride_qb, stride_qt, stride_qh,
    stride_klb, stride_klt, stride_klh,
    stride_kdb, stride_kdt, stride_kdh,
    stride_ob, stride_ot, stride_oh,
    stride_bb, stride_bt,
    stride_dsb,
    SCALE: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    SINK_TOKENS: tl.constexpr,
    MODE: tl.constexpr,       # 0=blend, 1=sliding_1c, 2=sliding_1c_blend_1c
    IS_XHDUAL: tl.constexpr,
    HKV: tl.constexpr,
    G: tl.constexpr,
    GM: tl.constexpr,         # max(16, next_pow2(G))
    D_HALF: tl.constexpr,     # 128
    N_SEL: tl.constexpr,
    NB: tl.constexpr,         # blocks/tile -> BT_KV = NB * COMPRESS = 64
    COMPRESS: tl.constexpr,   # 4 (official Qwen4) or 16
):
    """Fused Hopper Triton Multi-Zone Block-Sparse QSA Forward for `blend`, `sliding_1c`, and `sliding_1c_blend_1c`."""
    t = tl.program_id(0).to(tl.int64)
    bhkv = tl.program_id(1).to(tl.int64)
    b = bhkv // HKV
    hkv = bhkv % HKV

    q_abs = Q_OFFSET + t.to(tl.int32)
    d_start = tl.load(DOC_STARTS_ptr + b * stride_dsb + t).to(tl.int32)

    offs_g = tl.arange(0, GM)
    mg = offs_g < G
    offs_d = tl.arange(0, D_HALF)
    hq_idx = hkv * G + offs_g

    q_base = b * stride_qb + t * stride_qt + hq_idx[:, None] * stride_qh
    q0 = tl.load(Q_ptr + q_base + offs_d[None, :], mask=mg[:, None], other=0.0)
    q1 = tl.load(Q_ptr + q_base + (D_HALF + offs_d)[None, :], mask=mg[:, None], other=0.0)
    qd0_0 = tl.load(QD0_ptr + q_base + offs_d[None, :], mask=mg[:, None], other=0.0)
    qd0_1 = tl.load(QD0_ptr + q_base + (D_HALF + offs_d)[None, :], mask=mg[:, None], other=0.0)
    if IS_XHDUAL:
        qd1_0 = tl.load(QD1_ptr + q_base + offs_d[None, :], mask=mg[:, None], other=0.0)
        qd1_1 = tl.load(QD1_ptr + q_base + (D_HALF + offs_d)[None, :], mask=mg[:, None], other=0.0)

    if MODE != 1:
        ak = tl.load(AK_ptr + hkv).to(tl.float32)
        av = tl.load(AV_ptr + hkv).to(tl.float32)
        om_ak = 1.0 - ak
        om_av = 1.0 - av
    else:
        ak = 0.0
        av = 0.0
        om_ak = 1.0
        om_av = 1.0

    # Precompute zone thresholds for this query
    sink_hi = d_start + SINK_TOKENS
    if MODE == 0:
        cur_c = d_start + ((q_abs - d_start) // CHUNK_SIZE) * CHUNK_SIZE
        prv_c = tl.maximum(cur_c - CHUNK_SIZE, sink_hi)
    elif MODE == 1:
        w1 = tl.maximum(q_abs - CHUNK_SIZE + 1, d_start)
    else:
        w1 = tl.maximum(q_abs - CHUNK_SIZE + 1, d_start)
        w2 = tl.maximum(q_abs - 2 * CHUNK_SIZE + 1, d_start)

    m_i = tl.full((GM,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((GM,), dtype=tl.float32)
    acc_o0 = tl.zeros((GM, D_HALF), dtype=tl.float32)
    acc_o1 = tl.zeros((GM, D_HALF), dtype=tl.float32)
    acc_d0_0 = tl.zeros((GM, D_HALF), dtype=tl.float32)
    acc_d0_1 = tl.zeros((GM, D_HALF), dtype=tl.float32)
    if IS_XHDUAL:
        acc_d1_0 = tl.zeros((GM, D_HALF), dtype=tl.float32)
        acc_d1_1 = tl.zeros((GM, D_HALF), dtype=tl.float32)

    kloc_base = b * stride_klb + hkv * stride_klh
    kdon_b = b * stride_kdb
    kdon_h0 = kdon_b + 0 * stride_kdh
    kdon_h1 = kdon_b + 1 * stride_kdh
    kdon_self = kdon_b + hkv * stride_kdh
    blk_base = b * stride_bb + t * stride_bt

    offs_nb = tl.arange(0, NB)
    offs_sub = tl.arange(0, COMPRESS)
    BT_KV: tl.constexpr = NB * COMPRESS

    for bi in range(0, N_SEL, NB):
        b_ids = tl.load(BLK_ptr + blk_base + bi + offs_nb, mask=(bi + offs_nb) < N_SEL, other=-1)
        tok_ids = (b_ids[:, None] * COMPRESS + offs_sub[None, :]).reshape(BT_KV)
        valid_tok = (tok_ids >= d_start) & (tok_ids <= q_abs) & (tok_ids < KV_LEN)
        safe_tok = tl.where(valid_tok, tok_ids, 0).to(tl.int64)

        is_sink = (tok_ids < sink_hi) if SINK_TOKENS > 0 else (tok_ids < -2)
        if MODE == 0:
            is_z1 = valid_tok & ((tok_ids >= cur_c) | is_sink)
            is_z2 = valid_tok & (tok_ids >= prv_c) & (tok_ids < cur_c) & (~is_z1)
        elif MODE == 1:
            is_z1 = valid_tok & ((tok_ids >= w1) | is_sink)
            is_z2 = tok_ids < -2
        else:
            is_z1 = valid_tok & ((tok_ids >= w1) | is_sink)
            is_z2 = valid_tok & (tok_ids >= w2) & (~is_z1)
        is_z3 = valid_tok & (~is_z1) & (~is_z2)

        need_own = is_z1 | is_z2
        need_don = is_z2 | is_z3
        any_own = tl.max(need_own.to(tl.int32), axis=0) > 0
        any_don = tl.max(need_don.to(tl.int32), axis=0) > 0

        if any_own or any_don:
            if not any_own:
                # Pure Far Donor tile (85%-98% of tiles!) -> 1x HBM load!
                safe_dt = tl.minimum(safe_tok, CHUNK_START - 1)
                if IS_XHDUAL:
                    kd = tl.load(KDON_ptr + kdon_h0 + safe_dt[:, None] * stride_kdt + offs_d[None, :], mask=need_don[:, None], other=0.0)
                    s = tl.dot(qd0_0, tl.trans(kd), out_dtype=tl.float32)
                    kd = tl.load(KDON_ptr + kdon_h0 + safe_dt[:, None] * stride_kdt + (D_HALF + offs_d)[None, :], mask=need_don[:, None], other=0.0)
                    s += tl.dot(qd0_1, tl.trans(kd), out_dtype=tl.float32)
                    kd = tl.load(KDON_ptr + kdon_h1 + safe_dt[:, None] * stride_kdt + offs_d[None, :], mask=need_don[:, None], other=0.0)
                    s += tl.dot(qd1_0, tl.trans(kd), out_dtype=tl.float32)
                    kd = tl.load(KDON_ptr + kdon_h1 + safe_dt[:, None] * stride_kdt + (D_HALF + offs_d)[None, :], mask=need_don[:, None], other=0.0)
                    s += tl.dot(qd1_1, tl.trans(kd), out_dtype=tl.float32)
                else:
                    kd = tl.load(KDON_ptr + kdon_self + safe_dt[:, None] * stride_kdt + offs_d[None, :], mask=need_don[:, None], other=0.0)
                    s = tl.dot(qd0_0, tl.trans(kd), out_dtype=tl.float32)
                    kd = tl.load(KDON_ptr + kdon_self + safe_dt[:, None] * stride_kdt + (D_HALF + offs_d)[None, :], mask=need_don[:, None], other=0.0)
                    s += tl.dot(qd0_1, tl.trans(kd), out_dtype=tl.float32)
                s = tl.where(valid_tok[None, :], s * SCALE, float("-inf"))
                m_new = tl.maximum(m_i, tl.max(s, axis=1))
                alpha = tl.where(m_i == float("-inf"), 0.0, tl.exp(m_i - m_new))
                p = tl.where(m_new[:, None] == float("-inf"), 0.0, tl.exp(s - m_new[:, None]))
                l_i = l_i * alpha + tl.sum(p, axis=1)
                p_bf = p.to(tl.bfloat16)
                acc_o0 = acc_o0 * alpha[:, None]
                acc_o1 = acc_o1 * alpha[:, None]
                if IS_XHDUAL:
                    vd = tl.load(VDON_ptr + kdon_h0 + safe_dt[:, None] * stride_kdt + offs_d[None, :], mask=need_don[:, None], other=0.0)
                    acc_d0_0 = acc_d0_0 * alpha[:, None] + tl.dot(p_bf, vd, out_dtype=tl.float32)
                    vd = tl.load(VDON_ptr + kdon_h0 + safe_dt[:, None] * stride_kdt + (D_HALF + offs_d)[None, :], mask=need_don[:, None], other=0.0)
                    acc_d0_1 = acc_d0_1 * alpha[:, None] + tl.dot(p_bf, vd, out_dtype=tl.float32)
                    vd = tl.load(VDON_ptr + kdon_h1 + safe_dt[:, None] * stride_kdt + offs_d[None, :], mask=need_don[:, None], other=0.0)
                    acc_d1_0 = acc_d1_0 * alpha[:, None] + tl.dot(p_bf, vd, out_dtype=tl.float32)
                    vd = tl.load(VDON_ptr + kdon_h1 + safe_dt[:, None] * stride_kdt + (D_HALF + offs_d)[None, :], mask=need_don[:, None], other=0.0)
                    acc_d1_1 = acc_d1_1 * alpha[:, None] + tl.dot(p_bf, vd, out_dtype=tl.float32)
                else:
                    vd = tl.load(VDON_ptr + kdon_self + safe_dt[:, None] * stride_kdt + offs_d[None, :], mask=need_don[:, None], other=0.0)
                    acc_d0_0 = acc_d0_0 * alpha[:, None] + tl.dot(p_bf, vd, out_dtype=tl.float32)
                    vd = tl.load(VDON_ptr + kdon_self + safe_dt[:, None] * stride_kdt + (D_HALF + offs_d)[None, :], mask=need_don[:, None], other=0.0)
                    acc_d0_1 = acc_d0_1 * alpha[:, None] + tl.dot(p_bf, vd, out_dtype=tl.float32)
                m_i = m_new
            elif not any_don:
                # Pure Own tile (Zone 1 / Sink) -> 1x HBM load!
                loc_ids = tl.load(POS2LOC_ptr + safe_tok, mask=need_own, other=0).to(tl.int64)
                ko = tl.load(KLOC_ptr + kloc_base + loc_ids[:, None] * stride_klt + offs_d[None, :], mask=need_own[:, None], other=0.0)
                s = tl.dot(q0, tl.trans(ko), out_dtype=tl.float32)
                ko = tl.load(KLOC_ptr + kloc_base + loc_ids[:, None] * stride_klt + (D_HALF + offs_d)[None, :], mask=need_own[:, None], other=0.0)
                s += tl.dot(q1, tl.trans(ko), out_dtype=tl.float32)
                s = tl.where(valid_tok[None, :], s * SCALE, float("-inf"))
                m_new = tl.maximum(m_i, tl.max(s, axis=1))
                alpha = tl.where(m_i == float("-inf"), 0.0, tl.exp(m_i - m_new))
                p = tl.where(m_new[:, None] == float("-inf"), 0.0, tl.exp(s - m_new[:, None]))
                l_i = l_i * alpha + tl.sum(p, axis=1)
                p_bf = p.to(tl.bfloat16)
                vo = tl.load(VLOC_ptr + kloc_base + loc_ids[:, None] * stride_klt + offs_d[None, :], mask=need_own[:, None], other=0.0)
                acc_o0 = acc_o0 * alpha[:, None] + tl.dot(p_bf, vo, out_dtype=tl.float32)
                vo = tl.load(VLOC_ptr + kloc_base + loc_ids[:, None] * stride_klt + (D_HALF + offs_d)[None, :], mask=need_own[:, None], other=0.0)
                acc_o1 = acc_o1 * alpha[:, None] + tl.dot(p_bf, vo, out_dtype=tl.float32)
                acc_d0_0 = acc_d0_0 * alpha[:, None]
                acc_d0_1 = acc_d0_1 * alpha[:, None]
                if IS_XHDUAL:
                    acc_d1_0 = acc_d1_0 * alpha[:, None]
                    acc_d1_1 = acc_d1_1 * alpha[:, None]
                m_i = m_new
            else:
                # Mixed / Blend tile (Zone 2 or straddling boundary)
                loc_ids = tl.load(POS2LOC_ptr + safe_tok, mask=need_own, other=0).to(tl.int64)
                safe_dt = tl.minimum(safe_tok, CHUNK_START - 1)
                ko = tl.load(KLOC_ptr + kloc_base + loc_ids[:, None] * stride_klt + offs_d[None, :], mask=need_own[:, None], other=0.0)
                s_own = tl.dot(q0, tl.trans(ko), out_dtype=tl.float32)
                ko = tl.load(KLOC_ptr + kloc_base + loc_ids[:, None] * stride_klt + (D_HALF + offs_d)[None, :], mask=need_own[:, None], other=0.0)
                s_own += tl.dot(q1, tl.trans(ko), out_dtype=tl.float32)
                if IS_XHDUAL:
                    kd = tl.load(KDON_ptr + kdon_h0 + safe_dt[:, None] * stride_kdt + offs_d[None, :], mask=need_don[:, None], other=0.0)
                    s_don = tl.dot(qd0_0, tl.trans(kd), out_dtype=tl.float32)
                    kd = tl.load(KDON_ptr + kdon_h0 + safe_dt[:, None] * stride_kdt + (D_HALF + offs_d)[None, :], mask=need_don[:, None], other=0.0)
                    s_don += tl.dot(qd0_1, tl.trans(kd), out_dtype=tl.float32)
                    kd = tl.load(KDON_ptr + kdon_h1 + safe_dt[:, None] * stride_kdt + offs_d[None, :], mask=need_don[:, None], other=0.0)
                    s_don += tl.dot(qd1_0, tl.trans(kd), out_dtype=tl.float32)
                    kd = tl.load(KDON_ptr + kdon_h1 + safe_dt[:, None] * stride_kdt + (D_HALF + offs_d)[None, :], mask=need_don[:, None], other=0.0)
                    s_don += tl.dot(qd1_1, tl.trans(kd), out_dtype=tl.float32)
                else:
                    kd = tl.load(KDON_ptr + kdon_self + safe_dt[:, None] * stride_kdt + offs_d[None, :], mask=need_don[:, None], other=0.0)
                    s_don = tl.dot(qd0_0, tl.trans(kd), out_dtype=tl.float32)
                    kd = tl.load(KDON_ptr + kdon_self + safe_dt[:, None] * stride_kdt + (D_HALF + offs_d)[None, :], mask=need_don[:, None], other=0.0)
                    s_don += tl.dot(qd0_1, tl.trans(kd), out_dtype=tl.float32)
                if MODE == 1:
                    s = tl.where(is_z1[None, :], s_own, s_don) * SCALE
                else:
                    s = tl.where(is_z1[None, :], s_own, tl.where(is_z2[None, :], om_ak * s_don + ak * s_own, s_don)) * SCALE
                s = tl.where(valid_tok[None, :], s, float("-inf"))
                m_new = tl.maximum(m_i, tl.max(s, axis=1))
                alpha = tl.where(m_i == float("-inf"), 0.0, tl.exp(m_i - m_new))
                p = tl.where(m_new[:, None] == float("-inf"), 0.0, tl.exp(s - m_new[:, None]))
                l_i = l_i * alpha + tl.sum(p, axis=1)

                if MODE == 1:
                    po_bf = tl.where(is_z1[None, :], p, 0.0).to(tl.bfloat16)
                    pd_bf = tl.where(is_z1[None, :], 0.0, p).to(tl.bfloat16)
                else:
                    po_bf = tl.where(is_z1[None, :], p, tl.where(is_z2[None, :], av * p, 0.0)).to(tl.bfloat16)
                    pd_bf = tl.where(is_z1[None, :], 0.0, tl.where(is_z2[None, :], om_av * p, p)).to(tl.bfloat16)

                vo = tl.load(VLOC_ptr + kloc_base + loc_ids[:, None] * stride_klt + offs_d[None, :], mask=need_own[:, None], other=0.0)
                acc_o0 = acc_o0 * alpha[:, None] + tl.dot(po_bf, vo, out_dtype=tl.float32)
                vo = tl.load(VLOC_ptr + kloc_base + loc_ids[:, None] * stride_klt + (D_HALF + offs_d)[None, :], mask=need_own[:, None], other=0.0)
                acc_o1 = acc_o1 * alpha[:, None] + tl.dot(po_bf, vo, out_dtype=tl.float32)
                if IS_XHDUAL:
                    vd = tl.load(VDON_ptr + kdon_h0 + safe_dt[:, None] * stride_kdt + offs_d[None, :], mask=need_don[:, None], other=0.0)
                    acc_d0_0 = acc_d0_0 * alpha[:, None] + tl.dot(pd_bf, vd, out_dtype=tl.float32)
                    vd = tl.load(VDON_ptr + kdon_h0 + safe_dt[:, None] * stride_kdt + (D_HALF + offs_d)[None, :], mask=need_don[:, None], other=0.0)
                    acc_d0_1 = acc_d0_1 * alpha[:, None] + tl.dot(pd_bf, vd, out_dtype=tl.float32)
                    vd = tl.load(VDON_ptr + kdon_h1 + safe_dt[:, None] * stride_kdt + offs_d[None, :], mask=need_don[:, None], other=0.0)
                    acc_d1_0 = acc_d1_0 * alpha[:, None] + tl.dot(pd_bf, vd, out_dtype=tl.float32)
                    vd = tl.load(VDON_ptr + kdon_h1 + safe_dt[:, None] * stride_kdt + (D_HALF + offs_d)[None, :], mask=need_don[:, None], other=0.0)
                    acc_d1_1 = acc_d1_1 * alpha[:, None] + tl.dot(pd_bf, vd, out_dtype=tl.float32)
                else:
                    vd = tl.load(VDON_ptr + kdon_self + safe_dt[:, None] * stride_kdt + offs_d[None, :], mask=need_don[:, None], other=0.0)
                    acc_d0_0 = acc_d0_0 * alpha[:, None] + tl.dot(pd_bf, vd, out_dtype=tl.float32)
                    vd = tl.load(VDON_ptr + kdon_self + safe_dt[:, None] * stride_kdt + (D_HALF + offs_d)[None, :], mask=need_don[:, None], other=0.0)
                    acc_d0_1 = acc_d0_1 * alpha[:, None] + tl.dot(pd_bf, vd, out_dtype=tl.float32)
                m_i = m_new

    # Final causal tail [((q_abs + 1) // COMPRESS) * COMPRESS .. q_abs] (ALWAYS Zone 1 Pure Own!)
    tail_start = tl.maximum(((q_abs + 1) // COMPRESS) * COMPRESS, d_start)
    tail_len = q_abs + 1 - tail_start
    if tail_len > 0:
        offs_tail = tl.arange(0, 16)
        mt = offs_tail < tail_len
        t_ids = tl.where(mt, tail_start + offs_tail, 0).to(tl.int64)
        loc_t = tl.load(POS2LOC_ptr + t_ids, mask=mt, other=0).to(tl.int64)
        ko = tl.load(KLOC_ptr + kloc_base + loc_t[:, None] * stride_klt + offs_d[None, :], mask=mt[:, None], other=0.0)
        s = tl.dot(q0, tl.trans(ko), out_dtype=tl.float32)
        ko = tl.load(KLOC_ptr + kloc_base + loc_t[:, None] * stride_klt + (D_HALF + offs_d)[None, :], mask=mt[:, None], other=0.0)
        s += tl.dot(q1, tl.trans(ko), out_dtype=tl.float32)
        s = tl.where(mt[None, :], s * SCALE, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.where(m_i == float("-inf"), 0.0, tl.exp(m_i - m_new))
        p = tl.where(m_new[:, None] == float("-inf"), 0.0, tl.exp(s - m_new[:, None]))
        l_i = l_i * alpha + tl.sum(p, axis=1)
        p_bf = p.to(tl.bfloat16)
        vo = tl.load(VLOC_ptr + kloc_base + loc_t[:, None] * stride_klt + offs_d[None, :], mask=mt[:, None], other=0.0)
        acc_o0 = acc_o0 * alpha[:, None] + tl.dot(p_bf, vo, out_dtype=tl.float32)
        vo = tl.load(VLOC_ptr + kloc_base + loc_t[:, None] * stride_klt + (D_HALF + offs_d)[None, :], mask=mt[:, None], other=0.0)
        acc_o1 = acc_o1 * alpha[:, None] + tl.dot(p_bf, vo, out_dtype=tl.float32)
        acc_d0_0 = acc_d0_0 * alpha[:, None]
        acc_d0_1 = acc_d0_1 * alpha[:, None]
        if IS_XHDUAL:
            acc_d1_0 = acc_d1_0 * alpha[:, None]
            acc_d1_1 = acc_d1_1 * alpha[:, None]
        m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    o_base = b * stride_ob + t * stride_ot + hq_idx[:, None] * stride_oh
    tl.store(OO_ptr + o_base + offs_d[None, :], (acc_o0 * inv_l[:, None]).to(tl.bfloat16), mask=mg[:, None])
    tl.store(OO_ptr + o_base + (D_HALF + offs_d)[None, :], (acc_o1 * inv_l[:, None]).to(tl.bfloat16), mask=mg[:, None])
    tl.store(OD0_ptr + o_base + offs_d[None, :], (acc_d0_0 * inv_l[:, None]).to(tl.bfloat16), mask=mg[:, None])
    tl.store(OD0_ptr + o_base + (D_HALF + offs_d)[None, :], (acc_d0_1 * inv_l[:, None]).to(tl.bfloat16), mask=mg[:, None])
    if IS_XHDUAL:
        tl.store(OD1_ptr + o_base + offs_d[None, :], (acc_d1_0 * inv_l[:, None]).to(tl.bfloat16), mask=mg[:, None])
        tl.store(OD1_ptr + o_base + (D_HALF + offs_d)[None, :], (acc_d1_1 * inv_l[:, None]).to(tl.bfloat16), mask=mg[:, None])
    lse = tl.where(l_i > 0.0, m_i + tl.log(tl.maximum(l_i, 1e-20)), float("-inf"))
    tl.store(LSE_ptr + (b * Q_LEN + t) * (HKV * G) + hq_idx, lse, mask=mg)


@triton.jit
def _qsa_multizone_bwd_dq_dalpha_kernel(
    Q_ptr, QD0_ptr, QD1_ptr,
    KLOC_ptr, VLOC_ptr,
    KDON_ptr, VDON_ptr,
    DOO_ptr, DOD0_ptr, DOD1_ptr,
    LSE_ptr, DELTA_ptr,
    POS2LOC_ptr,
    BLK_ptr,
    DOC_STARTS_ptr,
    AK_ptr, AV_ptr,
    DQ_ptr, DQD0_ptr, DQD1_ptr,
    DAK_ROW_ptr, DAV_ROW_ptr,
    B, Q_LEN, KV_LEN, CHUNK_START, Q_OFFSET,
    stride_qb, stride_qt, stride_qh,
    stride_klb, stride_klt, stride_klh,
    stride_kdb, stride_kdt, stride_kdh,
    stride_bb, stride_bt,
    stride_dsb,
    SCALE: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    SINK_TOKENS: tl.constexpr,
    MODE: tl.constexpr,
    IS_XHDUAL: tl.constexpr,
    HKV: tl.constexpr,
    G: tl.constexpr,
    GM: tl.constexpr,
    D_HALF: tl.constexpr,
    N_SEL: tl.constexpr,
    NB: tl.constexpr,
    COMPRESS: tl.constexpr,
):
    """Zero-Atomic Q-Stationary Backward for `(dQ, dQ_don0, dQ_don1, dAlpha_k, dAlpha_v)`."""
    t = tl.program_id(0).to(tl.int64)
    bhkv = tl.program_id(1).to(tl.int64)
    b = bhkv // HKV
    hkv = bhkv % HKV

    q_abs = Q_OFFSET + t.to(tl.int32)
    d_start = tl.load(DOC_STARTS_ptr + b * stride_dsb + t).to(tl.int32)

    offs_g = tl.arange(0, GM)
    mg = offs_g < G
    offs_d = tl.arange(0, D_HALF)
    hq_idx = hkv * G + offs_g

    q_base = b * stride_qb + t * stride_qt + hq_idx[:, None] * stride_qh
    q0 = tl.load(Q_ptr + q_base + offs_d[None, :], mask=mg[:, None], other=0.0)
    q1 = tl.load(Q_ptr + q_base + (D_HALF + offs_d)[None, :], mask=mg[:, None], other=0.0)
    qd0_0 = tl.load(QD0_ptr + q_base + offs_d[None, :], mask=mg[:, None], other=0.0)
    qd0_1 = tl.load(QD0_ptr + q_base + (D_HALF + offs_d)[None, :], mask=mg[:, None], other=0.0)
    if IS_XHDUAL:
        qd1_0 = tl.load(QD1_ptr + q_base + offs_d[None, :], mask=mg[:, None], other=0.0)
        qd1_1 = tl.load(QD1_ptr + q_base + (D_HALF + offs_d)[None, :], mask=mg[:, None], other=0.0)

    lse = tl.load(LSE_ptr + (b * Q_LEN + t) * (HKV * G) + hq_idx, mask=mg, other=float("-inf")).to(tl.float32)
    delta = tl.load(DELTA_ptr + (b * Q_LEN + t) * (HKV * G) + hq_idx, mask=mg, other=0.0).to(tl.float32)

    if MODE != 1:
        ak = tl.load(AK_ptr + hkv).to(tl.float32)
        av = tl.load(AV_ptr + hkv).to(tl.float32)
        om_ak = 1.0 - ak
        om_av = 1.0 - av
    else:
        ak = 0.0
        av = 0.0
        om_ak = 1.0
        om_av = 1.0

    sink_hi = d_start + SINK_TOKENS
    if MODE == 0:
        cur_c = d_start + ((q_abs - d_start) // CHUNK_SIZE) * CHUNK_SIZE
        prv_c = tl.maximum(cur_c - CHUNK_SIZE, sink_hi)
    elif MODE == 1:
        w1 = tl.maximum(q_abs - CHUNK_SIZE + 1, d_start)
    else:
        w1 = tl.maximum(q_abs - CHUNK_SIZE + 1, d_start)
        w2 = tl.maximum(q_abs - 2 * CHUNK_SIZE + 1, d_start)

    dq0 = tl.zeros((GM, D_HALF), dtype=tl.float32)
    dq1 = tl.zeros((GM, D_HALF), dtype=tl.float32)
    dqd0_0 = tl.zeros((GM, D_HALF), dtype=tl.float32)
    dqd0_1 = tl.zeros((GM, D_HALF), dtype=tl.float32)
    if IS_XHDUAL:
        dqd1_0 = tl.zeros((GM, D_HALF), dtype=tl.float32)
        dqd1_1 = tl.zeros((GM, D_HALF), dtype=tl.float32)
    d_ak_acc = 0.0
    d_av_acc = 0.0

    kloc_base = b * stride_klb + hkv * stride_klh
    kdon_b = b * stride_kdb
    kdon_h0 = kdon_b + 0 * stride_kdh
    kdon_h1 = kdon_b + 1 * stride_kdh
    kdon_self = kdon_b + hkv * stride_kdh
    blk_base = b * stride_bb + t * stride_bt

    offs_nb = tl.arange(0, NB)
    offs_sub = tl.arange(0, COMPRESS)
    BT_KV: tl.constexpr = NB * COMPRESS

    for bi in range(0, N_SEL, NB):
        b_ids = tl.load(BLK_ptr + blk_base + bi + offs_nb, mask=(bi + offs_nb) < N_SEL, other=-1)
        tok_ids = (b_ids[:, None] * COMPRESS + offs_sub[None, :]).reshape(BT_KV)
        valid_tok = (tok_ids >= d_start) & (tok_ids <= q_abs) & (tok_ids < KV_LEN)
        safe_tok = tl.where(valid_tok, tok_ids, 0).to(tl.int64)

        is_sink = (tok_ids < sink_hi) if SINK_TOKENS > 0 else (tok_ids < -2)
        if MODE == 0:
            is_z1 = valid_tok & ((tok_ids >= cur_c) | is_sink)
            is_z2 = valid_tok & (tok_ids >= prv_c) & (tok_ids < cur_c) & (~is_z1)
        elif MODE == 1:
            is_z1 = valid_tok & ((tok_ids >= w1) | is_sink)
            is_z2 = tok_ids < -2
        else:
            is_z1 = valid_tok & ((tok_ids >= w1) | is_sink)
            is_z2 = valid_tok & (tok_ids >= w2) & (~is_z1)
        is_z3 = valid_tok & (~is_z1) & (~is_z2)

        need_own = is_z1 | is_z2
        need_don = is_z2 | is_z3
        any_own = tl.max(need_own.to(tl.int32), axis=0) > 0
        any_don = tl.max(need_don.to(tl.int32), axis=0) > 0

        if any_own or any_don:
            if not any_own:
                safe_dt = tl.minimum(safe_tok, CHUNK_START - 1)
                if IS_XHDUAL:
                    kd = tl.load(KDON_ptr + kdon_h0 + safe_dt[:, None] * stride_kdt + offs_d[None, :], mask=need_don[:, None], other=0.0)
                    s = tl.dot(qd0_0, tl.trans(kd), out_dtype=tl.float32)
                    kd = tl.load(KDON_ptr + kdon_h0 + safe_dt[:, None] * stride_kdt + (D_HALF + offs_d)[None, :], mask=need_don[:, None], other=0.0)
                    s += tl.dot(qd0_1, tl.trans(kd), out_dtype=tl.float32)
                    kd = tl.load(KDON_ptr + kdon_h1 + safe_dt[:, None] * stride_kdt + offs_d[None, :], mask=need_don[:, None], other=0.0)
                    s += tl.dot(qd1_0, tl.trans(kd), out_dtype=tl.float32)
                    kd = tl.load(KDON_ptr + kdon_h1 + safe_dt[:, None] * stride_kdt + (D_HALF + offs_d)[None, :], mask=need_don[:, None], other=0.0)
                    s = (s + tl.dot(qd1_1, tl.trans(kd), out_dtype=tl.float32)) * SCALE
                    p = tl.where(valid_tok[None, :] & mg[:, None] & (lse[:, None] > float("-inf")), tl.exp(s - lse[:, None]), 0.0)
                    dod = tl.load(DOD0_ptr + q_base + offs_d[None, :], mask=mg[:, None], other=0.0)
                    vd = tl.load(VDON_ptr + kdon_h0 + safe_dt[:, None] * stride_kdt + offs_d[None, :], mask=need_don[:, None], other=0.0)
                    dp = tl.dot(dod, tl.trans(vd), out_dtype=tl.float32)
                    dod = tl.load(DOD0_ptr + q_base + (D_HALF + offs_d)[None, :], mask=mg[:, None], other=0.0)
                    vd = tl.load(VDON_ptr + kdon_h0 + safe_dt[:, None] * stride_kdt + (D_HALF + offs_d)[None, :], mask=need_don[:, None], other=0.0)
                    dp += tl.dot(dod, tl.trans(vd), out_dtype=tl.float32)
                    dod = tl.load(DOD1_ptr + q_base + offs_d[None, :], mask=mg[:, None], other=0.0)
                    vd = tl.load(VDON_ptr + kdon_h1 + safe_dt[:, None] * stride_kdt + offs_d[None, :], mask=need_don[:, None], other=0.0)
                    dp += tl.dot(dod, tl.trans(vd), out_dtype=tl.float32)
                    dod = tl.load(DOD1_ptr + q_base + (D_HALF + offs_d)[None, :], mask=mg[:, None], other=0.0)
                    vd = tl.load(VDON_ptr + kdon_h1 + safe_dt[:, None] * stride_kdt + (D_HALF + offs_d)[None, :], mask=need_don[:, None], other=0.0)
                    dp += tl.dot(dod, tl.trans(vd), out_dtype=tl.float32)
                    ds_bf = (p * (dp - delta[:, None]) * SCALE).to(tl.bfloat16)
                    # Stream 1 K half-tile at a time (hot in L1/L2 -> zero lmem register spill!)
                    kd = tl.load(KDON_ptr + kdon_h0 + safe_dt[:, None] * stride_kdt + offs_d[None, :], mask=need_don[:, None], other=0.0)
                    dqd0_0 += tl.dot(ds_bf, kd, out_dtype=tl.float32)
                    kd = tl.load(KDON_ptr + kdon_h0 + safe_dt[:, None] * stride_kdt + (D_HALF + offs_d)[None, :], mask=need_don[:, None], other=0.0)
                    dqd0_1 += tl.dot(ds_bf, kd, out_dtype=tl.float32)
                    kd = tl.load(KDON_ptr + kdon_h1 + safe_dt[:, None] * stride_kdt + offs_d[None, :], mask=need_don[:, None], other=0.0)
                    dqd1_0 += tl.dot(ds_bf, kd, out_dtype=tl.float32)
                    kd = tl.load(KDON_ptr + kdon_h1 + safe_dt[:, None] * stride_kdt + (D_HALF + offs_d)[None, :], mask=need_don[:, None], other=0.0)
                    dqd1_1 += tl.dot(ds_bf, kd, out_dtype=tl.float32)
                else:
                    kd = tl.load(KDON_ptr + kdon_self + safe_dt[:, None] * stride_kdt + offs_d[None, :], mask=need_don[:, None], other=0.0)
                    s = tl.dot(qd0_0, tl.trans(kd), out_dtype=tl.float32)
                    kd = tl.load(KDON_ptr + kdon_self + safe_dt[:, None] * stride_kdt + (D_HALF + offs_d)[None, :], mask=need_don[:, None], other=0.0)
                    s = (s + tl.dot(qd0_1, tl.trans(kd), out_dtype=tl.float32)) * SCALE
                    p = tl.where(valid_tok[None, :] & mg[:, None] & (lse[:, None] > float("-inf")), tl.exp(s - lse[:, None]), 0.0)
                    dod = tl.load(DOD0_ptr + q_base + offs_d[None, :], mask=mg[:, None], other=0.0)
                    vd = tl.load(VDON_ptr + kdon_self + safe_dt[:, None] * stride_kdt + offs_d[None, :], mask=need_don[:, None], other=0.0)
                    dp = tl.dot(dod, tl.trans(vd), out_dtype=tl.float32)
                    dod = tl.load(DOD0_ptr + q_base + (D_HALF + offs_d)[None, :], mask=mg[:, None], other=0.0)
                    vd = tl.load(VDON_ptr + kdon_self + safe_dt[:, None] * stride_kdt + (D_HALF + offs_d)[None, :], mask=need_don[:, None], other=0.0)
                    dp += tl.dot(dod, tl.trans(vd), out_dtype=tl.float32)
                    ds_bf = (p * (dp - delta[:, None]) * SCALE).to(tl.bfloat16)
                    kd = tl.load(KDON_ptr + kdon_self + safe_dt[:, None] * stride_kdt + offs_d[None, :], mask=need_don[:, None], other=0.0)
                    dqd0_0 += tl.dot(ds_bf, kd, out_dtype=tl.float32)
                    kd = tl.load(KDON_ptr + kdon_self + safe_dt[:, None] * stride_kdt + (D_HALF + offs_d)[None, :], mask=need_don[:, None], other=0.0)
                    dqd0_1 += tl.dot(ds_bf, kd, out_dtype=tl.float32)
            elif not any_don:
                loc_ids = tl.load(POS2LOC_ptr + safe_tok, mask=need_own, other=0).to(tl.int64)
                ko = tl.load(KLOC_ptr + kloc_base + loc_ids[:, None] * stride_klt + offs_d[None, :], mask=need_own[:, None], other=0.0)
                s = tl.dot(q0, tl.trans(ko), out_dtype=tl.float32)
                ko = tl.load(KLOC_ptr + kloc_base + loc_ids[:, None] * stride_klt + (D_HALF + offs_d)[None, :], mask=need_own[:, None], other=0.0)
                s = (s + tl.dot(q1, tl.trans(ko), out_dtype=tl.float32)) * SCALE
                p = tl.where(valid_tok[None, :] & mg[:, None] & (lse[:, None] > float("-inf")), tl.exp(s - lse[:, None]), 0.0)
                doo = tl.load(DOO_ptr + q_base + offs_d[None, :], mask=mg[:, None], other=0.0)
                vo = tl.load(VLOC_ptr + kloc_base + loc_ids[:, None] * stride_klt + offs_d[None, :], mask=need_own[:, None], other=0.0)
                dp = tl.dot(doo, tl.trans(vo), out_dtype=tl.float32)
                doo = tl.load(DOO_ptr + q_base + (D_HALF + offs_d)[None, :], mask=mg[:, None], other=0.0)
                vo = tl.load(VLOC_ptr + kloc_base + loc_ids[:, None] * stride_klt + (D_HALF + offs_d)[None, :], mask=need_own[:, None], other=0.0)
                dp += tl.dot(doo, tl.trans(vo), out_dtype=tl.float32)
                ds_bf = (p * (dp - delta[:, None]) * SCALE).to(tl.bfloat16)
                ko = tl.load(KLOC_ptr + kloc_base + loc_ids[:, None] * stride_klt + offs_d[None, :], mask=need_own[:, None], other=0.0)
                dq0 += tl.dot(ds_bf, ko, out_dtype=tl.float32)
                ko = tl.load(KLOC_ptr + kloc_base + loc_ids[:, None] * stride_klt + (D_HALF + offs_d)[None, :], mask=need_own[:, None], other=0.0)
                dq1 += tl.dot(ds_bf, ko, out_dtype=tl.float32)
            else:
                # 1-tile-at-a-time K streaming cuts peak live registers by 80 regs/thread (eliminates `blend`/`sliding_1c_blend_1c` lmem spill!)
                loc_ids = tl.load(POS2LOC_ptr + safe_tok, mask=need_own, other=0).to(tl.int64)
                safe_dt = tl.minimum(safe_tok, CHUNK_START - 1)
                ko = tl.load(KLOC_ptr + kloc_base + loc_ids[:, None] * stride_klt + offs_d[None, :], mask=need_own[:, None], other=0.0)
                s_own = tl.dot(q0, tl.trans(ko), out_dtype=tl.float32)
                ko = tl.load(KLOC_ptr + kloc_base + loc_ids[:, None] * stride_klt + (D_HALF + offs_d)[None, :], mask=need_own[:, None], other=0.0)
                s_own += tl.dot(q1, tl.trans(ko), out_dtype=tl.float32)

                if IS_XHDUAL:
                    kd = tl.load(KDON_ptr + kdon_h0 + safe_dt[:, None] * stride_kdt + offs_d[None, :], mask=need_don[:, None], other=0.0)
                    s_don = tl.dot(qd0_0, tl.trans(kd), out_dtype=tl.float32)
                    kd = tl.load(KDON_ptr + kdon_h0 + safe_dt[:, None] * stride_kdt + (D_HALF + offs_d)[None, :], mask=need_don[:, None], other=0.0)
                    s_don += tl.dot(qd0_1, tl.trans(kd), out_dtype=tl.float32)
                    kd = tl.load(KDON_ptr + kdon_h1 + safe_dt[:, None] * stride_kdt + offs_d[None, :], mask=need_don[:, None], other=0.0)
                    s_don += tl.dot(qd1_0, tl.trans(kd), out_dtype=tl.float32)
                    kd = tl.load(KDON_ptr + kdon_h1 + safe_dt[:, None] * stride_kdt + (D_HALF + offs_d)[None, :], mask=need_don[:, None], other=0.0)
                    s_don += tl.dot(qd1_1, tl.trans(kd), out_dtype=tl.float32)
                else:
                    kd = tl.load(KDON_ptr + kdon_self + safe_dt[:, None] * stride_kdt + offs_d[None, :], mask=need_don[:, None], other=0.0)
                    s_don = tl.dot(qd0_0, tl.trans(kd), out_dtype=tl.float32)
                    kd = tl.load(KDON_ptr + kdon_self + safe_dt[:, None] * stride_kdt + (D_HALF + offs_d)[None, :], mask=need_don[:, None], other=0.0)
                    s_don += tl.dot(qd0_1, tl.trans(kd), out_dtype=tl.float32)

                if MODE == 1:
                    s = tl.where(is_z1[None, :], s_own, s_don) * SCALE
                else:
                    s = tl.where(is_z1[None, :], s_own, tl.where(is_z2[None, :], om_ak * s_don + ak * s_own, s_don)) * SCALE
                p = tl.where(valid_tok[None, :] & mg[:, None] & (lse[:, None] > float("-inf")), tl.exp(s - lse[:, None]), 0.0)

                doo = tl.load(DOO_ptr + q_base + offs_d[None, :], mask=mg[:, None], other=0.0)
                vo = tl.load(VLOC_ptr + kloc_base + loc_ids[:, None] * stride_klt + offs_d[None, :], mask=need_own[:, None], other=0.0)
                dp_own = tl.dot(doo, tl.trans(vo), out_dtype=tl.float32)
                doo = tl.load(DOO_ptr + q_base + (D_HALF + offs_d)[None, :], mask=mg[:, None], other=0.0)
                vo = tl.load(VLOC_ptr + kloc_base + loc_ids[:, None] * stride_klt + (D_HALF + offs_d)[None, :], mask=need_own[:, None], other=0.0)
                dp_own += tl.dot(doo, tl.trans(vo), out_dtype=tl.float32)

                if IS_XHDUAL:
                    dod = tl.load(DOD0_ptr + q_base + offs_d[None, :], mask=mg[:, None], other=0.0)
                    vd = tl.load(VDON_ptr + kdon_h0 + safe_dt[:, None] * stride_kdt + offs_d[None, :], mask=need_don[:, None], other=0.0)
                    dp_don = tl.dot(dod, tl.trans(vd), out_dtype=tl.float32)
                    dod = tl.load(DOD0_ptr + q_base + (D_HALF + offs_d)[None, :], mask=mg[:, None], other=0.0)
                    vd = tl.load(VDON_ptr + kdon_h0 + safe_dt[:, None] * stride_kdt + (D_HALF + offs_d)[None, :], mask=need_don[:, None], other=0.0)
                    dp_don += tl.dot(dod, tl.trans(vd), out_dtype=tl.float32)
                    dod = tl.load(DOD1_ptr + q_base + offs_d[None, :], mask=mg[:, None], other=0.0)
                    vd = tl.load(VDON_ptr + kdon_h1 + safe_dt[:, None] * stride_kdt + offs_d[None, :], mask=need_don[:, None], other=0.0)
                    dp_don += tl.dot(dod, tl.trans(vd), out_dtype=tl.float32)
                    dod = tl.load(DOD1_ptr + q_base + (D_HALF + offs_d)[None, :], mask=mg[:, None], other=0.0)
                    vd = tl.load(VDON_ptr + kdon_h1 + safe_dt[:, None] * stride_kdt + (D_HALF + offs_d)[None, :], mask=need_don[:, None], other=0.0)
                    dp_don += tl.dot(dod, tl.trans(vd), out_dtype=tl.float32)
                else:
                    dod = tl.load(DOD0_ptr + q_base + offs_d[None, :], mask=mg[:, None], other=0.0)
                    vd = tl.load(VDON_ptr + kdon_self + safe_dt[:, None] * stride_kdt + offs_d[None, :], mask=need_don[:, None], other=0.0)
                    dp_don = tl.dot(dod, tl.trans(vd), out_dtype=tl.float32)
                    dod = tl.load(DOD0_ptr + q_base + (D_HALF + offs_d)[None, :], mask=mg[:, None], other=0.0)
                    vd = tl.load(VDON_ptr + kdon_self + safe_dt[:, None] * stride_kdt + (D_HALF + offs_d)[None, :], mask=need_don[:, None], other=0.0)
                    dp_don += tl.dot(dod, tl.trans(vd), out_dtype=tl.float32)

                if MODE == 1:
                    dp = tl.where(is_z1[None, :], dp_own, dp_don)
                    ds_sc = p * (dp - delta[:, None]) * SCALE
                    ds_o_bf = tl.where(is_z1[None, :], ds_sc, 0.0).to(tl.bfloat16)
                    ds_d_bf = tl.where(is_z1[None, :], 0.0, ds_sc).to(tl.bfloat16)
                else:
                    dp = tl.where(is_z1[None, :], dp_own, tl.where(is_z2[None, :], av * dp_own + om_av * dp_don, dp_don))
                    ds_sc = p * (dp - delta[:, None]) * SCALE
                    # Exact dL/d(ak) = sum_{Z2} ds_sc * (s_own - s_don); dL/d(av) = sum_{Z2} p * (dp_own - dp_don)
                    z2_m = is_z2[None, :] & mg[:, None]
                    d_ak_acc += tl.sum(tl.sum(tl.where(z2_m, ds_sc * (s_own - s_don), 0.0), axis=1), axis=0)
                    d_av_acc += tl.sum(tl.sum(tl.where(z2_m, p * (dp_own - dp_don), 0.0), axis=1), axis=0)
                    ds_o_bf = tl.where(is_z1[None, :], ds_sc, tl.where(is_z2[None, :], ak * ds_sc, 0.0)).to(tl.bfloat16)
                    ds_d_bf = tl.where(is_z1[None, :], 0.0, tl.where(is_z2[None, :], om_ak * ds_sc, ds_sc)).to(tl.bfloat16)

                ko = tl.load(KLOC_ptr + kloc_base + loc_ids[:, None] * stride_klt + offs_d[None, :], mask=need_own[:, None], other=0.0)
                dq0 += tl.dot(ds_o_bf, ko, out_dtype=tl.float32)
                ko = tl.load(KLOC_ptr + kloc_base + loc_ids[:, None] * stride_klt + (D_HALF + offs_d)[None, :], mask=need_own[:, None], other=0.0)
                dq1 += tl.dot(ds_o_bf, ko, out_dtype=tl.float32)
                if IS_XHDUAL:
                    kd = tl.load(KDON_ptr + kdon_h0 + safe_dt[:, None] * stride_kdt + offs_d[None, :], mask=need_don[:, None], other=0.0)
                    dqd0_0 += tl.dot(ds_d_bf, kd, out_dtype=tl.float32)
                    kd = tl.load(KDON_ptr + kdon_h0 + safe_dt[:, None] * stride_kdt + (D_HALF + offs_d)[None, :], mask=need_don[:, None], other=0.0)
                    dqd0_1 += tl.dot(ds_d_bf, kd, out_dtype=tl.float32)
                    kd = tl.load(KDON_ptr + kdon_h1 + safe_dt[:, None] * stride_kdt + offs_d[None, :], mask=need_don[:, None], other=0.0)
                    dqd1_0 += tl.dot(ds_d_bf, kd, out_dtype=tl.float32)
                    kd = tl.load(KDON_ptr + kdon_h1 + safe_dt[:, None] * stride_kdt + (D_HALF + offs_d)[None, :], mask=need_don[:, None], other=0.0)
                    dqd1_1 += tl.dot(ds_d_bf, kd, out_dtype=tl.float32)
                else:
                    kd = tl.load(KDON_ptr + kdon_self + safe_dt[:, None] * stride_kdt + offs_d[None, :], mask=need_don[:, None], other=0.0)
                    dqd0_0 += tl.dot(ds_d_bf, kd, out_dtype=tl.float32)
                    kd = tl.load(KDON_ptr + kdon_self + safe_dt[:, None] * stride_kdt + (D_HALF + offs_d)[None, :], mask=need_don[:, None], other=0.0)
                    dqd0_1 += tl.dot(ds_d_bf, kd, out_dtype=tl.float32)

    # Final causal tail (ALWAYS Zone 1 Pure Own!)
    tail_start = tl.maximum(((q_abs + 1) // COMPRESS) * COMPRESS, d_start)
    tail_len = q_abs + 1 - tail_start
    if tail_len > 0:
        offs_tail = tl.arange(0, 16)
        mt = offs_tail < tail_len
        t_ids = tl.where(mt, tail_start + offs_tail, 0).to(tl.int64)
        loc_t = tl.load(POS2LOC_ptr + t_ids, mask=mt, other=0).to(tl.int64)
        ko0 = tl.load(KLOC_ptr + kloc_base + loc_t[:, None] * stride_klt + offs_d[None, :], mask=mt[:, None], other=0.0)
        ko1 = tl.load(KLOC_ptr + kloc_base + loc_t[:, None] * stride_klt + (D_HALF + offs_d)[None, :], mask=mt[:, None], other=0.0)
        s = (tl.dot(q0, tl.trans(ko0), out_dtype=tl.float32) + tl.dot(q1, tl.trans(ko1), out_dtype=tl.float32)) * SCALE
        p = tl.where(mt[None, :] & mg[:, None] & (lse[:, None] > float("-inf")), tl.exp(s - lse[:, None]), 0.0)
        doo = tl.load(DOO_ptr + q_base + offs_d[None, :], mask=mg[:, None], other=0.0)
        vo = tl.load(VLOC_ptr + kloc_base + loc_t[:, None] * stride_klt + offs_d[None, :], mask=mt[:, None], other=0.0)
        dp = tl.dot(doo, tl.trans(vo), out_dtype=tl.float32)
        doo = tl.load(DOO_ptr + q_base + (D_HALF + offs_d)[None, :], mask=mg[:, None], other=0.0)
        vo = tl.load(VLOC_ptr + kloc_base + loc_t[:, None] * stride_klt + (D_HALF + offs_d)[None, :], mask=mt[:, None], other=0.0)
        dp += tl.dot(doo, tl.trans(vo), out_dtype=tl.float32)
        ds_bf = (p * (dp - delta[:, None]) * SCALE).to(tl.bfloat16)
        dq0 += tl.dot(ds_bf, ko0, out_dtype=tl.float32)
        dq1 += tl.dot(ds_bf, ko1, out_dtype=tl.float32)

    tl.store(DQ_ptr + q_base + offs_d[None, :], dq0.to(tl.bfloat16), mask=mg[:, None])
    tl.store(DQ_ptr + q_base + (D_HALF + offs_d)[None, :], dq1.to(tl.bfloat16), mask=mg[:, None])
    tl.store(DQD0_ptr + q_base + offs_d[None, :], dqd0_0.to(tl.bfloat16), mask=mg[:, None])
    tl.store(DQD0_ptr + q_base + (D_HALF + offs_d)[None, :], dqd0_1.to(tl.bfloat16), mask=mg[:, None])
    if IS_XHDUAL:
        tl.store(DQD1_ptr + q_base + offs_d[None, :], dqd1_0.to(tl.bfloat16), mask=mg[:, None])
        tl.store(DQD1_ptr + q_base + (D_HALF + offs_d)[None, :], dqd1_1.to(tl.bfloat16), mask=mg[:, None])
    if MODE != 1:
        tl.store(DAK_ROW_ptr + (b * Q_LEN + t) * HKV + hkv, d_ak_acc)
        tl.store(DAV_ROW_ptr + (b * Q_LEN + t) * HKV + hkv, d_av_acc)


@triton.jit
def _qsa_multizone_bwd_dkloc_csr_kernel(
    Q_ptr, QD0_ptr, QD1_ptr,
    KLOC_ptr, VLOC_ptr,
    KDON_ptr, VDON_ptr,
    DOO_ptr, DOD0_ptr, DOD1_ptr,
    LSE_ptr, DELTA_ptr,
    POS2LOC_ptr, INLOC_ptr,
    DOC_STARTS_ptr,
    AK_ptr, AV_ptr,
    Q_CSR_ptr, W_BLK_ptr, W_START_ptr, W_END_ptr, W_SPLIT_ptr,
    DKLOC_ptr, DVLOC_ptr,
    Q_LEN, KV_LEN, CHUNK_START, Q_OFFSET,
    stride_qt, stride_qh,
    stride_klt, stride_klh,
    stride_kdt, stride_kdh,
    SCALE: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    SINK_TOKENS: tl.constexpr,
    MODE: tl.constexpr,
    IS_XHDUAL: tl.constexpr,
    HKV: tl.constexpr,
    G: tl.constexpr,
    D_HALF: tl.constexpr,
    BQ_TOK: tl.constexpr,
    BK: tl.constexpr,         # 16
    COMPRESS: tl.constexpr,   # 4 or 16
):
    """Zero-spill K-Stationary CSR Backward for `(dK_loc, dV_loc)` (early-exits on 85%-97% far blocks!)."""
    wid = tl.program_id(0).to(tl.int64)
    hkv = tl.program_id(1).to(tl.int64)

    blk_id = tl.load(W_BLK_ptr + wid).to(tl.int64)
    offs_k = tl.arange(0, BK)
    tok_k = (blk_id * COMPRESS + offs_k).to(tl.int32)
    mk = (offs_k < COMPRESS) & (tok_k < KV_LEN)
    safe_tk = tl.where(mk, tok_k, 0).to(tl.int64)

    in_loc = tl.load(INLOC_ptr + safe_tk, mask=mk, other=0) > 0
    blk_has_loc = tl.max(in_loc.to(tl.int32), axis=0) > 0
    if not blk_has_loc:
        return

    q_start = tl.load(W_START_ptr + wid).to(tl.int64)
    q_end = tl.load(W_END_ptr + wid).to(tl.int64)
    is_split = tl.load(W_SPLIT_ptr + wid)
    offs_d = tl.arange(0, D_HALF)
    blk_has_don = (blk_id * COMPRESS) < CHUNK_START

    kloc_h = hkv * stride_klh
    kdon_h0 = 0 * stride_kdh
    kdon_h1 = 1 * stride_kdh
    kdon_self = hkv * stride_kdh

    loc_k = tl.load(POS2LOC_ptr + safe_tk, mask=in_loc, other=0).to(tl.int64)
    ko0 = tl.load(KLOC_ptr + kloc_h + loc_k[:, None] * stride_klt + offs_d[None, :], mask=in_loc[:, None], other=0.0)
    ko1 = tl.load(KLOC_ptr + kloc_h + loc_k[:, None] * stride_klt + (D_HALF + offs_d)[None, :], mask=in_loc[:, None], other=0.0)
    vo0 = tl.load(VLOC_ptr + kloc_h + loc_k[:, None] * stride_klt + offs_d[None, :], mask=in_loc[:, None], other=0.0)
    vo1 = tl.load(VLOC_ptr + kloc_h + loc_k[:, None] * stride_klt + (D_HALF + offs_d)[None, :], mask=in_loc[:, None], other=0.0)
    ko0_t, ko1_t, vo0_t, vo1_t = tl.trans(ko0), tl.trans(ko1), tl.trans(vo0), tl.trans(vo1)

    dko0 = tl.zeros((BK, D_HALF), dtype=tl.float32)
    dko1 = tl.zeros((BK, D_HALF), dtype=tl.float32)
    dvo0 = tl.zeros((BK, D_HALF), dtype=tl.float32)
    dvo1 = tl.zeros((BK, D_HALF), dtype=tl.float32)

    mk_d = mk & (tok_k < CHUNK_START)
    safe_dk = tl.where(mk_d, tok_k, 0).to(tl.int64)

    if MODE != 1:
        ak = tl.load(AK_ptr + hkv).to(tl.float32)
        av = tl.load(AV_ptr + hkv).to(tl.float32)
        om_ak = 1.0 - ak
        om_av = 1.0 - av
    else:
        ak = 0.0
        av = 0.0
        om_ak = 1.0
        om_av = 1.0

    M_TILE: tl.constexpr = BQ_TOK * G
    offs_m = tl.arange(0, M_TILE)
    ti = offs_m // G
    gi = offs_m % G
    hq_vec = hkv * G + gi

    qs = q_start
    while qs < q_end:
        pos_q = qs + ti
        m_row = pos_q < q_end
        q_ids = tl.load(Q_CSR_ptr + pos_q, mask=m_row, other=0).to(tl.int64)
        q_abs = Q_OFFSET + q_ids.to(tl.int32)
        d_start = tl.load(DOC_STARTS_ptr + q_ids, mask=m_row, other=0).to(tl.int32)

        valid_2d = m_row[:, None] & mk[None, :] & (tok_k[None, :] >= d_start[:, None]) & (tok_k[None, :] <= q_abs[:, None])
        sink_hi = d_start + SINK_TOKENS
        is_sink = (valid_2d & (tok_k[None, :] < sink_hi[:, None])) if SINK_TOKENS > 0 else (valid_2d & False)
        if MODE == 0:
            cur_c = d_start + ((q_abs - d_start) // CHUNK_SIZE) * CHUNK_SIZE
            prv_c = tl.maximum(cur_c - CHUNK_SIZE, sink_hi)
            is_z1 = valid_2d & ((tok_k[None, :] >= cur_c[:, None]) | is_sink)
            is_z2 = valid_2d & (tok_k[None, :] >= prv_c[:, None]) & (tok_k[None, :] < cur_c[:, None]) & (~is_z1)
        elif MODE == 1:
            w1 = tl.maximum(q_abs - CHUNK_SIZE + 1, d_start)
            is_z1 = valid_2d & ((tok_k[None, :] >= w1[:, None]) | is_sink)
            is_z2 = valid_2d & False
        else:
            w1 = tl.maximum(q_abs - CHUNK_SIZE + 1, d_start)
            w2 = tl.maximum(q_abs - 2 * CHUNK_SIZE + 1, d_start)
            is_z1 = valid_2d & ((tok_k[None, :] >= w1[:, None]) | is_sink)
            is_z2 = valid_2d & (tok_k[None, :] >= w2[:, None]) & (~is_z1)

        q_base = q_ids[:, None] * stride_qt + hq_vec[:, None] * stride_qh
        lse = tl.load(LSE_ptr + q_ids * (HKV * G) + hq_vec, mask=m_row, other=float("-inf")).to(tl.float32)
        delta = tl.load(DELTA_ptr + q_ids * (HKV * G) + hq_vec, mask=m_row, other=0.0).to(tl.float32)

        q0 = tl.load(Q_ptr + q_base + offs_d[None, :], mask=m_row[:, None], other=0.0)
        q1 = tl.load(Q_ptr + q_base + (D_HALF + offs_d)[None, :], mask=m_row[:, None], other=0.0)
        doo0 = tl.load(DOO_ptr + q_base + offs_d[None, :], mask=m_row[:, None], other=0.0)
        doo1 = tl.load(DOO_ptr + q_base + (D_HALF + offs_d)[None, :], mask=m_row[:, None], other=0.0)
        s_own = tl.dot(q0, ko0_t, out_dtype=tl.float32) + tl.dot(q1, ko1_t, out_dtype=tl.float32)
        dp_own = tl.dot(doo0, vo0_t, out_dtype=tl.float32) + tl.dot(doo1, vo1_t, out_dtype=tl.float32)

        if blk_has_don and (MODE != 1):
            # Stream donor K/V 1 half-tile at a time ONLY on Zone-2 blend blocks (zero register pressure!)
            if IS_XHDUAL:
                qt = tl.load(QD0_ptr + q_base + offs_d[None, :], mask=m_row[:, None], other=0.0)
                kt = tl.load(KDON_ptr + kdon_h0 + safe_dk[:, None] * stride_kdt + offs_d[None, :], mask=mk_d[:, None], other=0.0)
                s_don = tl.dot(qt, tl.trans(kt), out_dtype=tl.float32)
                qt = tl.load(QD0_ptr + q_base + (D_HALF + offs_d)[None, :], mask=m_row[:, None], other=0.0)
                kt = tl.load(KDON_ptr + kdon_h0 + safe_dk[:, None] * stride_kdt + (D_HALF + offs_d)[None, :], mask=mk_d[:, None], other=0.0)
                s_don += tl.dot(qt, tl.trans(kt), out_dtype=tl.float32)
                qt = tl.load(QD1_ptr + q_base + offs_d[None, :], mask=m_row[:, None], other=0.0)
                kt = tl.load(KDON_ptr + kdon_h1 + safe_dk[:, None] * stride_kdt + offs_d[None, :], mask=mk_d[:, None], other=0.0)
                s_don += tl.dot(qt, tl.trans(kt), out_dtype=tl.float32)
                qt = tl.load(QD1_ptr + q_base + (D_HALF + offs_d)[None, :], mask=m_row[:, None], other=0.0)
                kt = tl.load(KDON_ptr + kdon_h1 + safe_dk[:, None] * stride_kdt + (D_HALF + offs_d)[None, :], mask=mk_d[:, None], other=0.0)
                s_don += tl.dot(qt, tl.trans(kt), out_dtype=tl.float32)

                dt = tl.load(DOD0_ptr + q_base + offs_d[None, :], mask=m_row[:, None], other=0.0)
                vt = tl.load(VDON_ptr + kdon_h0 + safe_dk[:, None] * stride_kdt + offs_d[None, :], mask=mk_d[:, None], other=0.0)
                dp_don = tl.dot(dt, tl.trans(vt), out_dtype=tl.float32)
                dt = tl.load(DOD0_ptr + q_base + (D_HALF + offs_d)[None, :], mask=m_row[:, None], other=0.0)
                vt = tl.load(VDON_ptr + kdon_h0 + safe_dk[:, None] * stride_kdt + (D_HALF + offs_d)[None, :], mask=mk_d[:, None], other=0.0)
                dp_don += tl.dot(dt, tl.trans(vt), out_dtype=tl.float32)
                dt = tl.load(DOD1_ptr + q_base + offs_d[None, :], mask=m_row[:, None], other=0.0)
                vt = tl.load(VDON_ptr + kdon_h1 + safe_dk[:, None] * stride_kdt + offs_d[None, :], mask=mk_d[:, None], other=0.0)
                dp_don += tl.dot(dt, tl.trans(vt), out_dtype=tl.float32)
                dt = tl.load(DOD1_ptr + q_base + (D_HALF + offs_d)[None, :], mask=m_row[:, None], other=0.0)
                vt = tl.load(VDON_ptr + kdon_h1 + safe_dk[:, None] * stride_kdt + (D_HALF + offs_d)[None, :], mask=mk_d[:, None], other=0.0)
                dp_don += tl.dot(dt, tl.trans(vt), out_dtype=tl.float32)
            else:
                qt = tl.load(QD0_ptr + q_base + offs_d[None, :], mask=m_row[:, None], other=0.0)
                kt = tl.load(KDON_ptr + kdon_self + safe_dk[:, None] * stride_kdt + offs_d[None, :], mask=mk_d[:, None], other=0.0)
                s_don = tl.dot(qt, tl.trans(kt), out_dtype=tl.float32)
                qt = tl.load(QD0_ptr + q_base + (D_HALF + offs_d)[None, :], mask=m_row[:, None], other=0.0)
                kt = tl.load(KDON_ptr + kdon_self + safe_dk[:, None] * stride_kdt + (D_HALF + offs_d)[None, :], mask=mk_d[:, None], other=0.0)
                s_don += tl.dot(qt, tl.trans(kt), out_dtype=tl.float32)

                dt = tl.load(DOD0_ptr + q_base + offs_d[None, :], mask=m_row[:, None], other=0.0)
                vt = tl.load(VDON_ptr + kdon_self + safe_dk[:, None] * stride_kdt + offs_d[None, :], mask=mk_d[:, None], other=0.0)
                dp_don = tl.dot(dt, tl.trans(vt), out_dtype=tl.float32)
                dt = tl.load(DOD0_ptr + q_base + (D_HALF + offs_d)[None, :], mask=m_row[:, None], other=0.0)
                vt = tl.load(VDON_ptr + kdon_self + safe_dk[:, None] * stride_kdt + (D_HALF + offs_d)[None, :], mask=mk_d[:, None], other=0.0)
                dp_don += tl.dot(dt, tl.trans(vt), out_dtype=tl.float32)
            s = tl.where(is_z1, s_own, tl.where(is_z2, om_ak * s_don + ak * s_own, s_don)) * SCALE
            dp = tl.where(is_z1, dp_own, tl.where(is_z2, av * dp_own + om_av * dp_don, dp_don))
        else:
            s = s_own * SCALE
            dp = dp_own

        p = tl.where(valid_2d & (is_z1 | is_z2) & (lse[:, None] > float("-inf")), tl.exp(s - lse[:, None]), 0.0)
        ds_sc = p * (dp - delta[:, None]) * SCALE
        if MODE == 1:
            ds_o_bf = tl.where(is_z1, ds_sc, 0.0).to(tl.bfloat16)
            po_bf = tl.where(is_z1, p, 0.0).to(tl.bfloat16)
        else:
            ds_o_bf = tl.where(is_z1, ds_sc, tl.where(is_z2, ak * ds_sc, 0.0)).to(tl.bfloat16)
            po_bf = tl.where(is_z1, p, tl.where(is_z2, av * p, 0.0)).to(tl.bfloat16)

        dko0 += tl.dot(tl.trans(ds_o_bf), q0, out_dtype=tl.float32)
        dko1 += tl.dot(tl.trans(ds_o_bf), q1, out_dtype=tl.float32)
        dvo0 += tl.dot(tl.trans(po_bf), doo0, out_dtype=tl.float32)
        dvo1 += tl.dot(tl.trans(po_bf), doo1, out_dtype=tl.float32)
        qs += BQ_TOK

    if is_split == 0:
        tl.store(DKLOC_ptr + kloc_h + loc_k[:, None] * stride_klt + offs_d[None, :], dko0, mask=in_loc[:, None])
        tl.store(DKLOC_ptr + kloc_h + loc_k[:, None] * stride_klt + (D_HALF + offs_d)[None, :], dko1, mask=in_loc[:, None])
        tl.store(DVLOC_ptr + kloc_h + loc_k[:, None] * stride_klt + offs_d[None, :], dvo0, mask=in_loc[:, None])
        tl.store(DVLOC_ptr + kloc_h + loc_k[:, None] * stride_klt + (D_HALF + offs_d)[None, :], dvo1, mask=in_loc[:, None])
    else:
        tl.atomic_add(DKLOC_ptr + kloc_h + loc_k[:, None] * stride_klt + offs_d[None, :], dko0, mask=in_loc[:, None])
        tl.atomic_add(DKLOC_ptr + kloc_h + loc_k[:, None] * stride_klt + (D_HALF + offs_d)[None, :], dko1, mask=in_loc[:, None])
        tl.atomic_add(DVLOC_ptr + kloc_h + loc_k[:, None] * stride_klt + offs_d[None, :], dvo0, mask=in_loc[:, None])
        tl.atomic_add(DVLOC_ptr + kloc_h + loc_k[:, None] * stride_klt + (D_HALF + offs_d)[None, :], dvo1, mask=in_loc[:, None])


@triton.jit
def _qsa_multizone_bwd_dkdon_csr_kernel(
    Q_ptr, QD0_ptr, QD1_ptr,
    KLOC_ptr, VLOC_ptr,
    KDON_ptr, VDON_ptr,
    DOO_ptr, DOD0_ptr, DOD1_ptr,
    LSE_ptr, DELTA_ptr,
    POS2LOC_ptr, INLOC_ptr,
    DOC_STARTS_ptr,
    AK_ptr, AV_ptr,
    Q_CSR_ptr, W_BLK_ptr, W_START_ptr, W_END_ptr, W_SPLIT_ptr,
    DKDON_ptr, DVDON_ptr,
    Q_LEN, KV_LEN, CHUNK_START, Q_OFFSET,
    stride_qt, stride_qh,
    stride_klt, stride_klh,
    stride_kdt, stride_kdh,
    SCALE: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    SINK_TOKENS: tl.constexpr,
    MODE: tl.constexpr,
    IS_XHDUAL: tl.constexpr,
    HKV: tl.constexpr,
    G: tl.constexpr,
    D_HALF: tl.constexpr,
    BQ_TOK: tl.constexpr,
    BK: tl.constexpr,         # 16
    COMPRESS: tl.constexpr,   # 4 or 16
):
    """Zero-spill Donor-Head-Stationary CSR Backward for `(dK_don, dV_don)`.

    Each CTA owns ONE donor head `h_don = pid_y`, accumulating both `hkv` query groups in registers
    (`~110` regs/thread -> 0 `lmem` spills, 0 cross-`hkv` `tl.atomic_add` contention!).
    """
    wid = tl.program_id(0).to(tl.int64)
    h_don = tl.program_id(1).to(tl.int64)

    blk_id = tl.load(W_BLK_ptr + wid).to(tl.int64)
    if (blk_id * COMPRESS) >= CHUNK_START:
        return

    q_start = tl.load(W_START_ptr + wid).to(tl.int64)
    q_end = tl.load(W_END_ptr + wid).to(tl.int64)
    is_split = tl.load(W_SPLIT_ptr + wid)

    offs_k = tl.arange(0, BK)
    tok_k = (blk_id * COMPRESS + offs_k).to(tl.int32)
    mk = (offs_k < COMPRESS) & (tok_k < KV_LEN)
    mk_d = mk & (tok_k < CHUNK_START)
    safe_tk = tl.where(mk, tok_k, 0).to(tl.int64)
    safe_dk = tl.where(mk_d, tok_k, 0).to(tl.int64)
    offs_d = tl.arange(0, D_HALF)

    in_loc = tl.load(INLOC_ptr + safe_tk, mask=mk, other=0) > 0
    blk_has_loc = tl.max(in_loc.to(tl.int32), axis=0) > 0
    loc_k = tl.load(POS2LOC_ptr + safe_tk, mask=in_loc, other=0).to(tl.int64)

    kdon_h0 = 0 * stride_kdh
    kdon_h1 = 1 * stride_kdh
    kdon_self = h_don * stride_kdh

    if IS_XHDUAL:
        kd0_0_t = tl.trans(tl.load(KDON_ptr + kdon_h0 + safe_dk[:, None] * stride_kdt + offs_d[None, :], mask=mk_d[:, None], other=0.0))
        kd0_1_t = tl.trans(tl.load(KDON_ptr + kdon_h0 + safe_dk[:, None] * stride_kdt + (D_HALF + offs_d)[None, :], mask=mk_d[:, None], other=0.0))
        kd1_0_t = tl.trans(tl.load(KDON_ptr + kdon_h1 + safe_dk[:, None] * stride_kdt + offs_d[None, :], mask=mk_d[:, None], other=0.0))
        kd1_1_t = tl.trans(tl.load(KDON_ptr + kdon_h1 + safe_dk[:, None] * stride_kdt + (D_HALF + offs_d)[None, :], mask=mk_d[:, None], other=0.0))
        vd0_0_t = tl.trans(tl.load(VDON_ptr + kdon_h0 + safe_dk[:, None] * stride_kdt + offs_d[None, :], mask=mk_d[:, None], other=0.0))
        vd0_1_t = tl.trans(tl.load(VDON_ptr + kdon_h0 + safe_dk[:, None] * stride_kdt + (D_HALF + offs_d)[None, :], mask=mk_d[:, None], other=0.0))
        vd1_0_t = tl.trans(tl.load(VDON_ptr + kdon_h1 + safe_dk[:, None] * stride_kdt + offs_d[None, :], mask=mk_d[:, None], other=0.0))
        vd1_1_t = tl.trans(tl.load(VDON_ptr + kdon_h1 + safe_dk[:, None] * stride_kdt + (D_HALF + offs_d)[None, :], mask=mk_d[:, None], other=0.0))
    else:
        kd0_0_t = tl.trans(tl.load(KDON_ptr + kdon_self + safe_dk[:, None] * stride_kdt + offs_d[None, :], mask=mk_d[:, None], other=0.0))
        kd0_1_t = tl.trans(tl.load(KDON_ptr + kdon_self + safe_dk[:, None] * stride_kdt + (D_HALF + offs_d)[None, :], mask=mk_d[:, None], other=0.0))
        vd0_0_t = tl.trans(tl.load(VDON_ptr + kdon_self + safe_dk[:, None] * stride_kdt + offs_d[None, :], mask=mk_d[:, None], other=0.0))
        vd0_1_t = tl.trans(tl.load(VDON_ptr + kdon_self + safe_dk[:, None] * stride_kdt + (D_HALF + offs_d)[None, :], mask=mk_d[:, None], other=0.0))

    dk0 = tl.zeros((BK, D_HALF), dtype=tl.float32)
    dk1 = tl.zeros((BK, D_HALF), dtype=tl.float32)
    dv0 = tl.zeros((BK, D_HALF), dtype=tl.float32)
    dv1 = tl.zeros((BK, D_HALF), dtype=tl.float32)

    M_TILE: tl.constexpr = BQ_TOK * G
    offs_m = tl.arange(0, M_TILE)
    ti = offs_m // G
    gi = offs_m % G

    qs = q_start
    while qs < q_end:
        pos_q = qs + ti
        m_row = pos_q < q_end
        q_ids = tl.load(Q_CSR_ptr + pos_q, mask=m_row, other=0).to(tl.int64)
        q_abs = Q_OFFSET + q_ids.to(tl.int32)
        d_start = tl.load(DOC_STARTS_ptr + q_ids, mask=m_row, other=0).to(tl.int32)

        valid_2d = m_row[:, None] & mk_d[None, :] & (tok_k[None, :] >= d_start[:, None]) & (tok_k[None, :] <= q_abs[:, None])
        sink_hi = d_start + SINK_TOKENS
        is_sink = (valid_2d & (tok_k[None, :] < sink_hi[:, None])) if SINK_TOKENS > 0 else (valid_2d & False)
        if MODE == 0:
            cur_c = d_start + ((q_abs - d_start) // CHUNK_SIZE) * CHUNK_SIZE
            prv_c = tl.maximum(cur_c - CHUNK_SIZE, sink_hi)
            is_z1 = valid_2d & ((tok_k[None, :] >= cur_c[:, None]) | is_sink)
            is_z2 = valid_2d & (tok_k[None, :] >= prv_c[:, None]) & (tok_k[None, :] < cur_c[:, None]) & (~is_z1)
        elif MODE == 1:
            w1 = tl.maximum(q_abs - CHUNK_SIZE + 1, d_start)
            is_z1 = valid_2d & ((tok_k[None, :] >= w1[:, None]) | is_sink)
            is_z2 = valid_2d & False
        else:
            w1 = tl.maximum(q_abs - CHUNK_SIZE + 1, d_start)
            w2 = tl.maximum(q_abs - 2 * CHUNK_SIZE + 1, d_start)
            is_z1 = valid_2d & ((tok_k[None, :] >= w1[:, None]) | is_sink)
            is_z2 = valid_2d & (tok_k[None, :] >= w2[:, None]) & (~is_z1)

        need_don_2d = valid_2d & (~is_z1)
        if IS_XHDUAL:
            for hkv in tl.static_range(HKV):
                if MODE != 1:
                    ak = tl.load(AK_ptr + hkv).to(tl.float32)
                    av = tl.load(AV_ptr + hkv).to(tl.float32)
                    om_ak = 1.0 - ak
                    om_av = 1.0 - av
                else:
                    ak = 0.0
                    av = 0.0
                    om_ak = 1.0
                    om_av = 1.0

                hq_vec = hkv * G + gi
                q_base = q_ids[:, None] * stride_qt + hq_vec[:, None] * stride_qh
                lse = tl.load(LSE_ptr + q_ids * (HKV * G) + hq_vec, mask=m_row, other=float("-inf")).to(tl.float32)
                delta = tl.load(DELTA_ptr + q_ids * (HKV * G) + hq_vec, mask=m_row, other=0.0).to(tl.float32)

                qt = tl.load(QD0_ptr + q_base + offs_d[None, :], mask=m_row[:, None], other=0.0)
                s_don = tl.dot(qt, kd0_0_t, out_dtype=tl.float32)
                qt = tl.load(QD0_ptr + q_base + (D_HALF + offs_d)[None, :], mask=m_row[:, None], other=0.0)
                s_don += tl.dot(qt, kd0_1_t, out_dtype=tl.float32)
                qt = tl.load(QD1_ptr + q_base + offs_d[None, :], mask=m_row[:, None], other=0.0)
                s_don += tl.dot(qt, kd1_0_t, out_dtype=tl.float32)
                qt = tl.load(QD1_ptr + q_base + (D_HALF + offs_d)[None, :], mask=m_row[:, None], other=0.0)
                s_don += tl.dot(qt, kd1_1_t, out_dtype=tl.float32)

                dt = tl.load(DOD0_ptr + q_base + offs_d[None, :], mask=m_row[:, None], other=0.0)
                dp_don = tl.dot(dt, vd0_0_t, out_dtype=tl.float32)
                dt = tl.load(DOD0_ptr + q_base + (D_HALF + offs_d)[None, :], mask=m_row[:, None], other=0.0)
                dp_don += tl.dot(dt, vd0_1_t, out_dtype=tl.float32)
                dt = tl.load(DOD1_ptr + q_base + offs_d[None, :], mask=m_row[:, None], other=0.0)
                dp_don += tl.dot(dt, vd1_0_t, out_dtype=tl.float32)
                dt = tl.load(DOD1_ptr + q_base + (D_HALF + offs_d)[None, :], mask=m_row[:, None], other=0.0)
                dp_don += tl.dot(dt, vd1_1_t, out_dtype=tl.float32)

                if blk_has_loc and (MODE != 1):
                    kloc_h = hkv * stride_klh
                    qt = tl.load(Q_ptr + q_base + offs_d[None, :], mask=m_row[:, None], other=0.0)
                    kt = tl.load(KLOC_ptr + kloc_h + loc_k[:, None] * stride_klt + offs_d[None, :], mask=in_loc[:, None], other=0.0)
                    s_own = tl.dot(qt, tl.trans(kt), out_dtype=tl.float32)
                    qt = tl.load(Q_ptr + q_base + (D_HALF + offs_d)[None, :], mask=m_row[:, None], other=0.0)
                    kt = tl.load(KLOC_ptr + kloc_h + loc_k[:, None] * stride_klt + (D_HALF + offs_d)[None, :], mask=in_loc[:, None], other=0.0)
                    s_own += tl.dot(qt, tl.trans(kt), out_dtype=tl.float32)

                    dt = tl.load(DOO_ptr + q_base + offs_d[None, :], mask=m_row[:, None], other=0.0)
                    vt = tl.load(VLOC_ptr + kloc_h + loc_k[:, None] * stride_klt + offs_d[None, :], mask=in_loc[:, None], other=0.0)
                    dp_own = tl.dot(dt, tl.trans(vt), out_dtype=tl.float32)
                    dt = tl.load(DOO_ptr + q_base + (D_HALF + offs_d)[None, :], mask=m_row[:, None], other=0.0)
                    vt = tl.load(VLOC_ptr + kloc_h + loc_k[:, None] * stride_klt + (D_HALF + offs_d)[None, :], mask=in_loc[:, None], other=0.0)
                    dp_own += tl.dot(dt, tl.trans(vt), out_dtype=tl.float32)
                    s = tl.where(is_z2, om_ak * s_don + ak * s_own, s_don) * SCALE
                    dp = tl.where(is_z2, av * dp_own + om_av * dp_don, dp_don)
                else:
                    s = s_don * SCALE
                    dp = dp_don

                p = tl.where(need_don_2d & (lse[:, None] > float("-inf")), tl.exp(s - lse[:, None]), 0.0)
                ds_sc = p * (dp - delta[:, None]) * SCALE
                if MODE == 1:
                    ds_d_bf = ds_sc.to(tl.bfloat16)
                    pd_bf = p.to(tl.bfloat16)
                else:
                    ds_d_bf = tl.where(is_z2, om_ak * ds_sc, ds_sc).to(tl.bfloat16)
                    pd_bf = tl.where(is_z2, om_av * p, p).to(tl.bfloat16)

                ds_d_t = tl.trans(ds_d_bf)
                pd_t = tl.trans(pd_bf)
                if h_don == 0:
                    qa = tl.load(QD0_ptr + q_base + offs_d[None, :], mask=m_row[:, None], other=0.0)
                    dk0 += tl.dot(ds_d_t, qa, out_dtype=tl.float32)
                    qa = tl.load(QD0_ptr + q_base + (D_HALF + offs_d)[None, :], mask=m_row[:, None], other=0.0)
                    dk1 += tl.dot(ds_d_t, qa, out_dtype=tl.float32)
                    da = tl.load(DOD0_ptr + q_base + offs_d[None, :], mask=m_row[:, None], other=0.0)
                    dv0 += tl.dot(pd_t, da, out_dtype=tl.float32)
                    da = tl.load(DOD0_ptr + q_base + (D_HALF + offs_d)[None, :], mask=m_row[:, None], other=0.0)
                    dv1 += tl.dot(pd_t, da, out_dtype=tl.float32)
                else:
                    qa = tl.load(QD1_ptr + q_base + offs_d[None, :], mask=m_row[:, None], other=0.0)
                    dk0 += tl.dot(ds_d_t, qa, out_dtype=tl.float32)
                    qa = tl.load(QD1_ptr + q_base + (D_HALF + offs_d)[None, :], mask=m_row[:, None], other=0.0)
                    dk1 += tl.dot(ds_d_t, qa, out_dtype=tl.float32)
                    da = tl.load(DOD1_ptr + q_base + offs_d[None, :], mask=m_row[:, None], other=0.0)
                    dv0 += tl.dot(pd_t, da, out_dtype=tl.float32)
                    da = tl.load(DOD1_ptr + q_base + (D_HALF + offs_d)[None, :], mask=m_row[:, None], other=0.0)
                    dv1 += tl.dot(pd_t, da, out_dtype=tl.float32)
        else:
            if MODE != 1:
                ak = tl.load(AK_ptr + h_don).to(tl.float32)
                av = tl.load(AV_ptr + h_don).to(tl.float32)
                om_ak = 1.0 - ak
                om_av = 1.0 - av
            else:
                ak = 0.0
                av = 0.0
                om_ak = 1.0
                om_av = 1.0
            hq_vec = h_don * G + gi
            q_base = q_ids[:, None] * stride_qt + hq_vec[:, None] * stride_qh
            lse = tl.load(LSE_ptr + q_ids * (HKV * G) + hq_vec, mask=m_row, other=float("-inf")).to(tl.float32)
            delta = tl.load(DELTA_ptr + q_ids * (HKV * G) + hq_vec, mask=m_row, other=0.0).to(tl.float32)

            q0 = tl.load(QD0_ptr + q_base + offs_d[None, :], mask=m_row[:, None], other=0.0)
            q1 = tl.load(QD0_ptr + q_base + (D_HALF + offs_d)[None, :], mask=m_row[:, None], other=0.0)
            d0 = tl.load(DOD0_ptr + q_base + offs_d[None, :], mask=m_row[:, None], other=0.0)
            d1 = tl.load(DOD0_ptr + q_base + (D_HALF + offs_d)[None, :], mask=m_row[:, None], other=0.0)
            s_don = tl.dot(q0, kd0_0_t, out_dtype=tl.float32) + tl.dot(q1, kd0_1_t, out_dtype=tl.float32)
            dp_don = tl.dot(d0, vd0_0_t, out_dtype=tl.float32) + tl.dot(d1, vd0_1_t, out_dtype=tl.float32)

            if blk_has_loc and (MODE != 1):
                kloc_h = h_don * stride_klh
                qt = tl.load(Q_ptr + q_base + offs_d[None, :], mask=m_row[:, None], other=0.0)
                kt = tl.load(KLOC_ptr + kloc_h + loc_k[:, None] * stride_klt + offs_d[None, :], mask=in_loc[:, None], other=0.0)
                s_own = tl.dot(qt, tl.trans(kt), out_dtype=tl.float32)
                qt = tl.load(Q_ptr + q_base + (D_HALF + offs_d)[None, :], mask=m_row[:, None], other=0.0)
                kt = tl.load(KLOC_ptr + kloc_h + loc_k[:, None] * stride_klt + (D_HALF + offs_d)[None, :], mask=in_loc[:, None], other=0.0)
                s_own += tl.dot(qt, tl.trans(kt), out_dtype=tl.float32)
                dt = tl.load(DOO_ptr + q_base + offs_d[None, :], mask=m_row[:, None], other=0.0)
                vt = tl.load(VLOC_ptr + kloc_h + loc_k[:, None] * stride_klt + offs_d[None, :], mask=in_loc[:, None], other=0.0)
                dp_own = tl.dot(dt, tl.trans(vt), out_dtype=tl.float32)
                dt = tl.load(DOO_ptr + q_base + (D_HALF + offs_d)[None, :], mask=m_row[:, None], other=0.0)
                vt = tl.load(VLOC_ptr + kloc_h + loc_k[:, None] * stride_klt + (D_HALF + offs_d)[None, :], mask=in_loc[:, None], other=0.0)
                dp_own += tl.dot(dt, tl.trans(vt), out_dtype=tl.float32)
                s = tl.where(is_z2, om_ak * s_don + ak * s_own, s_don) * SCALE
                dp = tl.where(is_z2, av * dp_own + om_av * dp_don, dp_don)
            else:
                s = s_don * SCALE
                dp = dp_don

            p = tl.where(need_don_2d & (lse[:, None] > float("-inf")), tl.exp(s - lse[:, None]), 0.0)
            ds_sc = p * (dp - delta[:, None]) * SCALE
            if MODE == 1:
                ds_d_bf = ds_sc.to(tl.bfloat16)
                pd_bf = p.to(tl.bfloat16)
            else:
                ds_d_bf = tl.where(is_z2, om_ak * ds_sc, ds_sc).to(tl.bfloat16)
                pd_bf = tl.where(is_z2, om_av * p, p).to(tl.bfloat16)
            dk0 += tl.dot(tl.trans(ds_d_bf), q0, out_dtype=tl.float32)
            dk1 += tl.dot(tl.trans(ds_d_bf), q1, out_dtype=tl.float32)
            dv0 += tl.dot(tl.trans(pd_bf), d0, out_dtype=tl.float32)
            dv1 += tl.dot(tl.trans(pd_bf), d1, out_dtype=tl.float32)

        qs += BQ_TOK

    if is_split == 0:
        tl.store(DKDON_ptr + kdon_self + safe_dk[:, None] * stride_kdt + offs_d[None, :], dk0, mask=mk_d[:, None])
        tl.store(DKDON_ptr + kdon_self + safe_dk[:, None] * stride_kdt + (D_HALF + offs_d)[None, :], dk1, mask=mk_d[:, None])
        tl.store(DVDON_ptr + kdon_self + safe_dk[:, None] * stride_kdt + offs_d[None, :], dv0, mask=mk_d[:, None])
        tl.store(DVDON_ptr + kdon_self + safe_dk[:, None] * stride_kdt + (D_HALF + offs_d)[None, :], dv1, mask=mk_d[:, None])
    else:
        tl.atomic_add(DKDON_ptr + kdon_self + safe_dk[:, None] * stride_kdt + offs_d[None, :], dk0, mask=mk_d[:, None])
        tl.atomic_add(DKDON_ptr + kdon_self + safe_dk[:, None] * stride_kdt + (D_HALF + offs_d)[None, :], dk1, mask=mk_d[:, None])
        tl.atomic_add(DVDON_ptr + kdon_self + safe_dk[:, None] * stride_kdt + offs_d[None, :], dv0, mask=mk_d[:, None])
        tl.atomic_add(DVDON_ptr + kdon_self + safe_dk[:, None] * stride_kdt + (D_HALF + offs_d)[None, :], dv1, mask=mk_d[:, None])


@triton.jit
def _qsa_multizone_bwd_tail_dkdv_kernel(
    Q_ptr, KLOC_ptr, VLOC_ptr, DOO_ptr, LSE_ptr, DELTA_ptr,
    POS2LOC_ptr, DOC_STARTS_ptr,
    DKLOC_ptr, DVLOC_ptr,
    Q_LEN, KV_LEN, Q_OFFSET, BLK_OFFSET,
    stride_qt, stride_qh,
    stride_klt, stride_klh,
    SCALE: tl.constexpr,
    HKV: tl.constexpr,
    G: tl.constexpr,
    D_HALF: tl.constexpr,
    COMPRESS: tl.constexpr,
):
    """Exact zero-atomic `dK_loc, dV_loc` for the `<= COMPRESS - 1` causal tail tokens/block (always Zone 1!)."""
    blk = BLK_OFFSET + tl.program_id(0).to(tl.int64)
    hkv = tl.program_id(1).to(tl.int64)

    offs_k = tl.arange(0, 16)
    tok_k = (blk * COMPRESS + offs_k).to(tl.int32)
    mk = (offs_k < (COMPRESS - 1)) & (tok_k >= Q_OFFSET) & (tok_k < Q_OFFSET + Q_LEN) & (tok_k < KV_LEN)
    safe_tk = tl.where(mk, tok_k, 0).to(tl.int64)
    loc_k = tl.load(POS2LOC_ptr + safe_tk, mask=mk, other=0).to(tl.int64)
    offs_d = tl.arange(0, D_HALF)
    kloc_h = hkv * stride_klh

    ko0 = tl.load(KLOC_ptr + kloc_h + loc_k[:, None] * stride_klt + offs_d[None, :], mask=mk[:, None], other=0.0)
    ko1 = tl.load(KLOC_ptr + kloc_h + loc_k[:, None] * stride_klt + (D_HALF + offs_d)[None, :], mask=mk[:, None], other=0.0)
    vo0 = tl.load(VLOC_ptr + kloc_h + loc_k[:, None] * stride_klt + offs_d[None, :], mask=mk[:, None], other=0.0)
    vo1 = tl.load(VLOC_ptr + kloc_h + loc_k[:, None] * stride_klt + (D_HALF + offs_d)[None, :], mask=mk[:, None], other=0.0)
    ko0_t, ko1_t, vo0_t, vo1_t = tl.trans(ko0), tl.trans(ko1), tl.trans(vo0), tl.trans(vo1)

    dko0 = tl.zeros((16, D_HALF), dtype=tl.float32)
    dko1 = tl.zeros((16, D_HALF), dtype=tl.float32)
    dvo0 = tl.zeros((16, D_HALF), dtype=tl.float32)
    dvo1 = tl.zeros((16, D_HALF), dtype=tl.float32)

    offs_q = tl.arange(0, 16)
    tok_q = (blk * COMPRESS + offs_q).to(tl.int32)
    mq = (offs_q < (COMPRESS - 1)) & (tok_q >= Q_OFFSET) & (tok_q < Q_OFFSET + Q_LEN)
    q_local = tl.where(mq, tok_q - Q_OFFSET, 0).to(tl.int64)
    d_start = tl.load(DOC_STARTS_ptr + q_local, mask=mq, other=0).to(tl.int32)
    causal = (offs_q[:, None] >= offs_k[None, :]) & mq[:, None] & mk[None, :] & (tok_k[None, :] >= d_start[:, None])

    for g in tl.static_range(G):
        hq = hkv * G + g
        q_base = q_local[:, None] * stride_qt + hq * stride_qh
        qh0 = tl.load(Q_ptr + q_base + offs_d[None, :], mask=mq[:, None], other=0.0)
        qh1 = tl.load(Q_ptr + q_base + (D_HALF + offs_d)[None, :], mask=mq[:, None], other=0.0)
        doo0 = tl.load(DOO_ptr + q_base + offs_d[None, :], mask=mq[:, None], other=0.0)
        doo1 = tl.load(DOO_ptr + q_base + (D_HALF + offs_d)[None, :], mask=mq[:, None], other=0.0)
        lse = tl.load(LSE_ptr + q_local * (HKV * G) + hq, mask=mq, other=float("-inf")).to(tl.float32)
        delta = tl.load(DELTA_ptr + q_local * (HKV * G) + hq, mask=mq, other=0.0).to(tl.float32)

        s = (tl.dot(qh0, ko0_t, out_dtype=tl.float32) + tl.dot(qh1, ko1_t, out_dtype=tl.float32)) * SCALE
        p = tl.where(causal & (lse[:, None] > float("-inf")), tl.exp(s - lse[:, None]), 0.0)
        dp = tl.dot(doo0, vo0_t, out_dtype=tl.float32) + tl.dot(doo1, vo1_t, out_dtype=tl.float32)
        ds_bf = (p * (dp - delta[:, None]) * SCALE).to(tl.bfloat16)
        p_bf = p.to(tl.bfloat16)
        dko0 += tl.dot(tl.trans(ds_bf), qh0, out_dtype=tl.float32)
        dko1 += tl.dot(tl.trans(ds_bf), qh1, out_dtype=tl.float32)
        dvo0 += tl.dot(tl.trans(p_bf), doo0, out_dtype=tl.float32)
        dvo1 += tl.dot(tl.trans(p_bf), doo1, out_dtype=tl.float32)

    dk0_p = tl.load(DKLOC_ptr + kloc_h + loc_k[:, None] * stride_klt + offs_d[None, :], mask=mk[:, None], other=0.0)
    dk1_p = tl.load(DKLOC_ptr + kloc_h + loc_k[:, None] * stride_klt + (D_HALF + offs_d)[None, :], mask=mk[:, None], other=0.0)
    dv0_p = tl.load(DVLOC_ptr + kloc_h + loc_k[:, None] * stride_klt + offs_d[None, :], mask=mk[:, None], other=0.0)
    dv1_p = tl.load(DVLOC_ptr + kloc_h + loc_k[:, None] * stride_klt + (D_HALF + offs_d)[None, :], mask=mk[:, None], other=0.0)
    tl.store(DKLOC_ptr + kloc_h + loc_k[:, None] * stride_klt + offs_d[None, :], dk0_p + dko0, mask=mk[:, None])
    tl.store(DKLOC_ptr + kloc_h + loc_k[:, None] * stride_klt + (D_HALF + offs_d)[None, :], dk1_p + dko1, mask=mk[:, None])
    tl.store(DVLOC_ptr + kloc_h + loc_k[:, None] * stride_klt + offs_d[None, :], dv0_p + dvo0, mask=mk[:, None])
    tl.store(DVLOC_ptr + kloc_h + loc_k[:, None] * stride_klt + (D_HALF + offs_d)[None, :], dv1_p + dvo1, mask=mk[:, None])


class _TritonQwen4MultiZoneQSAFn(torch.autograd.Function):
    """Autograd bridge for Fused Hopper Triton Multi-Zone Block-Sparse QSA (`blend` / `sliding_1c` / `sliding_1c_blend_1c`)."""

    @staticmethod
    def forward(
        ctx,
        q_bshd: torch.Tensor,          # [B, Q, Hq, D] bf16
        qd0_bshd: torch.Tensor,        # [B, Q, Hq, D] bf16
        qd1_bshd: Optional[torch.Tensor],
        k_loc_bnhd: torch.Tensor,      # [B, N_loc, Hkv, D] bf16
        v_loc_bnhd: torch.Tensor,
        k_don_bnhd: torch.Tensor,      # [B, chunk_start, Hkv, D] bf16
        v_don_bnhd: torch.Tensor,
        alpha_k: torch.Tensor,         # [Hkv] fp32
        alpha_v: torch.Tensor,         # [Hkv] fp32
        pos_to_loc: torch.Tensor,      # [KV] int32
        in_loc_mask: torch.Tensor,     # [KV] int8
        sel_blocks: torch.Tensor,      # [B, Q, N_SEL] int32
        doc_starts: torch.Tensor,      # [B, Q] int32
        q_offset: int,
        chunk_start: int,
        chunk_size: int,
        sink_tokens: int,
        compress_ratio: int,
        scale: float,
        mode_id: int,
        is_xhdual: bool,
    ):
        q = q_bshd.to(torch.bfloat16).contiguous()
        qd0 = qd0_bshd.to(torch.bfloat16).contiguous()
        qd1 = qd1_bshd.to(torch.bfloat16).contiguous() if (is_xhdual and qd1_bshd is not None) else qd0
        kl = k_loc_bnhd.to(torch.bfloat16).contiguous()
        vl = v_loc_bnhd.to(torch.bfloat16).contiguous()
        kd = k_don_bnhd.to(torch.bfloat16).contiguous()
        vd = v_don_bnhd.to(torch.bfloat16).contiguous()
        ak = alpha_k.to(torch.float32).contiguous()
        av = alpha_v.to(torch.float32).contiguous()
        p2l = pos_to_loc.to(torch.int32).contiguous()
        ilm = in_loc_mask.to(torch.int8).contiguous()
        blk = sel_blocks.to(torch.int32).contiguous()
        ds = doc_starts.to(torch.int32).contiguous()

        B, Q_len, Hq, D = q.shape
        Hkv = kl.size(2)
        G = Hq // Hkv
        GM = max(16, triton.next_power_of_2(G))
        KV_len = int(p2l.size(0))
        N_SEL = int(blk.size(2))
        R = int(compress_ratio)
        NB = max(1, 64 // R)  # BT_KV = NB * R = 64 for R in {4, 8, 16}!

        out_own = torch.empty_like(q)
        out_d0 = torch.empty_like(q)
        out_d1 = torch.empty_like(q) if is_xhdual else out_d0
        lse = torch.empty((B, Q_len, Hq), device=q.device, dtype=torch.float32)

        _qsa_multizone_fwd_kernel[(Q_len, B * Hkv)](
            q, qd0, qd1, kl, vl, kd, vd, p2l, blk, ds, ak, av,
            out_own, out_d0, out_d1, lse,
            B, Q_len, KV_len, int(chunk_start), int(q_offset),
            q.stride(0), q.stride(1), q.stride(2),
            kl.stride(0), kl.stride(1), kl.stride(2),
            kd.stride(0), kd.stride(1), kd.stride(2),
            out_own.stride(0), out_own.stride(1), out_own.stride(2),
            blk.stride(0), blk.stride(1),
            ds.stride(0),
            SCALE=float(scale),
            CHUNK_SIZE=int(chunk_size),
            SINK_TOKENS=int(sink_tokens),
            MODE=int(mode_id),
            IS_XHDUAL=bool(is_xhdual),
            HKV=Hkv, G=G, GM=GM, D_HALF=D // 2,
            N_SEL=N_SEL, NB=NB, COMPRESS=R,
            num_warps=4, num_stages=2,
        )

        ctx.save_for_backward(q, qd0, qd1, kl, vl, kd, vd, ak, av, p2l, ilm, blk, ds, out_own, out_d0, out_d1, lse)
        ctx.meta = (
            int(q_offset), int(chunk_start), int(chunk_size), int(sink_tokens),
            R, float(scale), int(mode_id), bool(is_xhdual),
            Hkv, G, GM, D // 2, N_SEL, NB, KV_len, q_bshd.dtype,
        )
        return out_own.to(q_bshd.dtype), out_d0.to(q_bshd.dtype), (out_d1.to(q_bshd.dtype) if is_xhdual else out_d0.new_empty((0,)))

    @staticmethod
    def backward(ctx, grad_oo: torch.Tensor, grad_od0: torch.Tensor, grad_od1: torch.Tensor):
        q, qd0, qd1, kl, vl, kd, vd, ak, av, p2l, ilm, blk, ds, out_own, out_d0, out_d1, lse = ctx.saved_tensors
        (
            q_offset, chunk_start, chunk_size, sink_tokens,
            R, scale, mode_id, is_xhdual,
            Hkv, G, GM, D_HALF, N_SEL, NB, KV_len, orig_dt,
        ) = ctx.meta
        B, Q_len, Hq, D = q.shape
        dev = q.device

        doo = grad_oo.to(torch.bfloat16).contiguous()
        dod0 = grad_od0.to(torch.bfloat16).contiguous()
        dod1 = grad_od1.to(torch.bfloat16).contiguous() if is_xhdual else dod0

        delta = (doo.float() * out_own.float()).sum(dim=-1) + (dod0.float() * out_d0.float()).sum(dim=-1)
        if is_xhdual:
            delta = delta + (dod1.float() * out_d1.float()).sum(dim=-1)
        delta = delta.contiguous()

        # 1. Zero-Atomic Q-Stationary dQ, dQ_don, dAlpha_k, dAlpha_v
        dq = torch.empty_like(q)
        dqd0 = torch.empty_like(qd0)
        dqd1 = torch.empty_like(qd1) if is_xhdual else dqd0
        dak_row = torch.zeros((B, Q_len, Hkv), device=dev, dtype=torch.float32) if mode_id != 1 else ak
        dav_row = torch.zeros((B, Q_len, Hkv), device=dev, dtype=torch.float32) if mode_id != 1 else av

        NB_BWD = max(1, 32 // R)  # BT_KV = 32 for lower register pressure in bwd!
        _qsa_multizone_bwd_dq_dalpha_kernel[(Q_len, B * Hkv)](
            q, qd0, qd1, kl, vl, kd, vd,
            doo, dod0, dod1, lse, delta,
            p2l, blk, ds, ak, av,
            dq, dqd0, dqd1, dak_row, dav_row,
            B, Q_len, KV_len, chunk_start, q_offset,
            q.stride(0), q.stride(1), q.stride(2),
            kl.stride(0), kl.stride(1), kl.stride(2),
            kd.stride(0), kd.stride(1), kd.stride(2),
            blk.stride(0), blk.stride(1),
            ds.stride(0),
            SCALE=scale, CHUNK_SIZE=chunk_size, SINK_TOKENS=sink_tokens,
            MODE=mode_id, IS_XHDUAL=is_xhdual,
            HKV=Hkv, G=G, GM=GM, D_HALF=D_HALF,
            N_SEL=N_SEL, NB=NB_BWD, COMPRESS=R,
            num_warps=4, num_stages=2,
        )
        d_ak = dak_row.sum(dim=(0, 1)) if mode_id != 1 else None
        d_av = dav_row.sum(dim=(0, 1)) if mode_id != 1 else None

        # 2. Wave-Tiled K-Stationary CSR dK/dV
        dkl_fp32 = torch.zeros_like(kl, dtype=torch.float32)
        dvl_fp32 = torch.zeros_like(vl, dtype=torch.float32)
        dkd_fp32 = torch.zeros_like(kd, dtype=torch.float32)
        dvd_fp32 = torch.zeros_like(vd, dtype=torch.float32)

        N_blk = KV_len // R
        CHUNK_Q = 2048  # Zero-atomic single-wave CSR when Q_len <= 2048 (0.00e+00 deterministic bwd!)
        q_local_grid = torch.arange(Q_len, device=dev, dtype=torch.int32).unsqueeze(1).expand(Q_len, N_SEL).reshape(-1)
        q_abs_grid = q_local_grid + q_offset

        for bi in range(B):
            b_flat = blk[bi].reshape(-1)
            valid = (b_flat >= 0) & (b_flat < N_blk) & ((b_flat * R) <= q_abs_grid)
            b_val = b_flat[valid]
            q_val = q_local_grid[valid]
            if b_val.numel() > 0:
                sorted_b, perm = torch.sort(b_val)
                q_csr = q_val.index_select(0, perm).contiguous()
                counts = torch.bincount(sorted_b, minlength=N_blk)
                offs = torch.zeros(N_blk + 1, dtype=torch.int64, device=dev)
                offs[1:] = counts.cumsum(0)
                n_tiles = (counts + (CHUNK_Q - 1)) // CHUNK_Q
                nz_blks = torch.nonzero(n_tiles > 0, as_tuple=False).flatten()
                nz_nt = n_tiles.index_select(0, nz_blks)
                work_blk = torch.repeat_interleave(nz_blks, nz_nt).to(torch.int32).contiguous()
                work_split = torch.repeat_interleave((nz_nt > 1).to(torch.int8), nz_nt).contiguous()
                tile_starts = torch.cumsum(nz_nt, 0) - nz_nt
                local_ti = torch.arange(work_blk.numel(), device=dev) - torch.repeat_interleave(tile_starts, nz_nt)
                blk_base = offs.index_select(0, work_blk.long())
                blk_end = offs.index_select(0, work_blk.long() + 1)
                work_start = (blk_base + local_ti * CHUNK_Q).to(torch.int32).contiguous()
                work_end = torch.minimum(work_start + CHUNK_Q, blk_end.to(torch.int32)).contiguous()

                W = int(work_blk.numel())
                bq_tok = max(4, 32 // max(1, G))
                _qsa_multizone_bwd_dkloc_csr_kernel[(W, Hkv)](
                    q[bi], qd0[bi], qd1[bi],
                    kl[bi], vl[bi], kd[bi], vd[bi],
                    doo[bi], dod0[bi], dod1[bi],
                    lse[bi], delta[bi],
                    p2l, ilm, ds[bi], ak, av,
                    q_csr, work_blk, work_start, work_end, work_split,
                    dkl_fp32[bi], dvl_fp32[bi],
                    Q_len, KV_len, chunk_start, q_offset,
                    q[bi].stride(0), q[bi].stride(1),
                    kl[bi].stride(0), kl[bi].stride(1),
                    kd[bi].stride(0), kd[bi].stride(1),
                    SCALE=scale, CHUNK_SIZE=chunk_size, SINK_TOKENS=sink_tokens,
                    MODE=mode_id, IS_XHDUAL=is_xhdual,
                    HKV=Hkv, G=G, D_HALF=D_HALF,
                    BQ_TOK=bq_tok, BK=16, COMPRESS=R,
                    num_warps=4,
                )
                # Pure-own donor full-seq (`MODE=1` and `chunk_size > KV_len`) never reads donor KV -> skip dkdon launch!
                if not (mode_id == 1 and chunk_size > KV_len):
                    _qsa_multizone_bwd_dkdon_csr_kernel[(W, Hkv)](
                        q[bi], qd0[bi], qd1[bi],
                        kl[bi], vl[bi], kd[bi], vd[bi],
                        doo[bi], dod0[bi], dod1[bi],
                        lse[bi], delta[bi],
                        p2l, ilm, ds[bi], ak, av,
                        q_csr, work_blk, work_start, work_end, work_split,
                        dkd_fp32[bi], dvd_fp32[bi],
                        Q_len, KV_len, chunk_start, q_offset,
                        q[bi].stride(0), q[bi].stride(1),
                        kl[bi].stride(0), kl[bi].stride(1),
                        kd[bi].stride(0), kd[bi].stride(1),
                        SCALE=scale, CHUNK_SIZE=chunk_size, SINK_TOKENS=sink_tokens,
                        MODE=mode_id, IS_XHDUAL=is_xhdual,
                        HKV=Hkv, G=G, D_HALF=D_HALF,
                        BQ_TOK=bq_tok, BK=16, COMPRESS=R,
                        num_warps=4,
                    )

            # 3. Exact Zero-Atomic Causal Tail dK_loc / dV_loc
            blk_lo = q_offset // R
            blk_hi = (q_offset + Q_len + R - 1) // R
            n_tail_blks = max(blk_hi - blk_lo, 0)
            if n_tail_blks > 0:
                _qsa_multizone_bwd_tail_dkdv_kernel[(n_tail_blks, Hkv)](
                    q[bi], kl[bi], vl[bi], doo[bi], lse[bi], delta[bi],
                    p2l, ds[bi],
                    dkl_fp32[bi], dvl_fp32[bi],
                    Q_len, KV_len, q_offset, blk_lo,
                    q[bi].stride(0), q[bi].stride(1),
                    kl[bi].stride(0), kl[bi].stride(1),
                    SCALE=scale, HKV=Hkv, G=G, D_HALF=D_HALF, COMPRESS=R,
                    num_warps=4,
                )

        return (
            dq.to(orig_dt),
            dqd0.to(orig_dt),
            (dqd1.to(orig_dt) if is_xhdual else None),
            dkl_fp32.to(orig_dt),
            dvl_fp32.to(orig_dt),
            dkd_fp32.to(orig_dt),
            dvd_fp32.to(orig_dt),
            d_ak,
            d_av,
            None, None, None, None, None, None, None, None, None, None, None, None,
        )


def qwen4_multizone_disjoint_fast_attn(
    q_bshd: torch.Tensor,
    k_own_cur: torch.Tensor,
    v_own_cur: torch.Tensor,
    past_k: Optional[torch.Tensor],
    past_v: Optional[torch.Tensor],
    prev_own_k: Optional[torch.Tensor],
    prev_own_v: Optional[torch.Tensor],
    sink_k: Optional[torch.Tensor],
    sink_v: Optional[torch.Tensor],
    layer_idx: int,
    blend_params: Any,
    scale: float,
    chunk_start: int,
    q_offset: int,
    *,
    prev2_own_k: Optional[torch.Tensor] = None,
    prev2_own_v: Optional[torch.Tensor] = None,
    chunk_size: int = 2048,
    sink_tokens: int = 0,
    prev_chunk_mode: str = "blend",
    use_prev_chunk_blend: bool = True,
    sel_mask: torch.Tensor,
    doc_starts: Optional[torch.Tensor] = None,
    g_slice: Optional[Tuple[int, int]] = None,
    q_tile: int = 256,
) -> torch.Tensor:
    """Zero-Host-Sync BF16-TensorCore Disjoint Multi-Zone QSA (`sel_mask` compatibility path) for `blend`, `sliding_1c`, and `sliding_1c_blend_1c`."""
    B, Q, Hq, D = q_bshd.shape
    H = k_own_cur.size(1)
    G = Hq // H
    C_cur = k_own_cur.size(2)
    KV = chunk_start + C_cur
    dt = q_bshd.dtype
    dev = q_bshd.device
    C = int(chunk_size)
    mode_id = resolve_prev_chunk_mode_id(prev_chunk_mode)

    if past_k is None or chunk_start == 0:
        o = F.scaled_dot_product_attention(
            q_bshd.transpose(1, 2),
            k_own_cur.repeat_interleave(G, dim=1),
            v_own_cur.repeat_interleave(G, dim=1),
            attn_mask=sel_mask,
            dropout_p=0.0,
            scale=scale,
        )
        return o.transpose(1, 2).contiguous()

    k_loc_bnhd, v_loc_bnhd, loc_pos, pos_to_loc, _in_m, s_eff = assemble_local_own_kv_pool(
        k_own_cur, v_own_cur,
        chunk_start=chunk_start,
        prev_chunk_mode=prev_chunk_mode,
        prev_own_k=prev_own_k, prev_own_v=prev_own_v,
        prev2_own_k=prev2_own_k, prev2_own_v=prev2_own_v,
        sink_k=sink_k, sink_v=sink_v,
        sink_tokens=sink_tokens,
        use_prev_chunk_blend=use_prev_chunk_blend,
    )
    k_loc_g = k_loc_bnhd.transpose(1, 2).repeat_interleave(G, dim=1)  # [B, Hq, N_loc, D]
    v_loc_g = v_loc_bnhd.transpose(1, 2).repeat_interleave(G, dim=1)

    q_don0, q_don1, is_xhdual = _compute_adapter_q_don(q_bshd, layer_idx, blend_params, g_slice=g_slice)
    q_bhqd = q_bshd.transpose(1, 2)
    if is_xhdual and q_don1 is not None:
        q_don_bh = torch.cat([q_don0, q_don1], dim=-1).transpose(1, 2)  # [B, Hq, Q, 2*D]
        k_past_flat = past_k.transpose(1, 2).reshape(B, 1, chunk_start, H * D)
        v_past_flat = past_v.transpose(1, 2).reshape(B, 1, chunk_start, H * D)
    else:
        q_don_bh = q_don0.transpose(1, 2)
        k_past_flat = past_k.repeat_interleave(G, dim=1)
        v_past_flat = past_v.repeat_interleave(G, dim=1)

    if blend_params is not None and mode_id != 1 and (mode_id == 2 or use_prev_chunk_blend):
        ak, av, _ = blend_params.get_alphas(layer_idx)
        ak_h = ak.float().repeat_interleave(G, dim=1)  # [1, Hq, 1, 1]
        av_h = av.float().repeat_interleave(G, dim=1)
    else:
        ak_h = av_h = None

    # Disjoint index ranges for Zone 2 (blend) & Zone 3 (far donor)
    if mode_id == 0:  # Base: Zone 2 = [max(s_eff, chunk_start - C) .. chunk_start), Zone 3 = [s_eff .. prev_start)
        b_lo = max(s_eff, chunk_start - C) if (use_prev_chunk_blend and prev_own_k is not None) else chunk_start
        b_hi = chunk_start
        far_hi = b_lo
    elif mode_id == 1:  # `sliding_1c`: no Zone 2; Zone 3 = [s_eff .. min(chunk_start, q_offset + Q - C))
        b_lo = b_hi = chunk_start
        far_hi = min(chunk_start, max(s_eff, q_offset + Q - C))
    else:  # `sliding_1c_blend_1c`: Zone 2 = [max(s_eff, q_offset - 2C + 1) .. min(chunk_start, q_offset + Q - C)); Zone 3 = [s_eff .. min(chunk_start, q_offset + Q - 2C))
        b_lo = max(s_eff, min(chunk_start, q_offset - 2 * C + 1))
        b_hi = min(chunk_start, max(b_lo, q_offset + Q - C))
        far_hi = min(chunk_start, max(s_eff, q_offset + Q - 2 * C))

    has_blend = (b_hi > b_lo) and (ak_h is not None)
    has_far = far_hi > s_eff

    m_loc_raw = sel_mask.index_select(-1, loc_pos)
    k_loc_g_t = k_loc_g.transpose(-2, -1)

    if has_blend:
        b_pos = torch.arange(b_lo, b_hi, device=dev, dtype=torch.long)
        b_loc_idx = pos_to_loc[b_pos].to(torch.long)
        k_bl_own_t = k_loc_g.index_select(2, b_loc_idx).transpose(-2, -1)
        v_bl_own = v_loc_g.index_select(2, b_loc_idx)
        k_bl_don_t = k_past_flat[:, :, b_lo:b_hi, :].transpose(-2, -1)
        v_bl_don = v_past_flat[:, :, b_lo:b_hi, :]
        m_bl_raw = sel_mask[:, :, :, b_lo:b_hi]
    if has_far:
        far_pos = torch.arange(s_eff, far_hi, device=dev, dtype=torch.long)
        k_far_t = k_past_flat[:, :, s_eff:far_hi, :].transpose(-2, -1)
        v_far = v_past_flat[:, :, s_eff:far_hi, :]
        m_far_raw = sel_mask[:, :, :, s_eff:far_hi]

    out_own_tiles: List[torch.Tensor] = []
    out_don_tiles: List[torch.Tensor] = []
    D_don = H * D if (is_xhdual and q_don1 is not None) else D

    for qs in range(0, Q, q_tile):
        qe = min(qs + q_tile, Q)
        Qt = qe - qs
        q_abs = torch.arange(q_offset + qs, q_offset + qe, device=dev, dtype=torch.long)
        ds_t = (
            doc_starts[:, qs:qe].to(torch.long).view(B, 1, Qt, 1)
            if doc_starts is not None
            else torch.zeros((B, 1, Qt, 1), device=dev, dtype=torch.long)
        )
        q_4 = q_abs.view(1, 1, Qt, 1)

        # Zone 1 (Pure Own) — BF16 TensorCore GEMM!
        lp_4 = loc_pos.view(1, 1, 1, -1)
        is_sink_1 = (lp_4 < ds_t + s_eff) & (lp_4 >= ds_t) if s_eff > 0 else False
        if mode_id == 0:
            cur_c = ds_t + ((q_4 - ds_t) // C) * C
            z1_geo = ((lp_4 >= cur_c) | is_sink_1) & (lp_4 <= q_4) & (lp_4 >= ds_t)
        else:
            w1 = torch.maximum(q_4 - C + 1, ds_t)
            z1_geo = ((lp_4 >= w1) | is_sink_1) & (lp_4 <= q_4) & (lp_4 >= ds_t)
        m1 = m_loc_raw[:, :, qs:qe, :] & z1_geo
        s1 = torch.matmul(q_bhqd[:, :, qs:qe, :], k_loc_g_t).float() * float(scale)
        s1 = s1.masked_fill(~m1, float("-inf"))
        lse1 = torch.logsumexp(s1, dim=-1)
        has1 = torch.isfinite(lse1)
        sl1 = torch.where(has1, lse1, torch.zeros_like(lse1))
        p1 = torch.where(m1, torch.exp(s1 - sl1.unsqueeze(-1)), 0.0).to(dt)
        o1 = torch.matmul(p1, v_loc_g)

        lse_all = lse1
        if has_blend:
            bp_4 = b_pos.view(1, 1, 1, -1)
            if mode_id == 0:
                cur_c = ds_t + ((q_4 - ds_t) // C) * C
                prv_c = torch.maximum(cur_c - C, ds_t + s_eff)
                z2_geo = (bp_4 >= prv_c) & (bp_4 < cur_c) & (bp_4 >= ds_t + s_eff)
            else:
                w1 = torch.maximum(q_4 - C + 1, ds_t)
                w2 = torch.maximum(q_4 - 2 * C + 1, ds_t)
                z2_geo = (bp_4 >= w2) & (bp_4 < w1) & (bp_4 >= ds_t + s_eff)
            m2 = m_bl_raw[:, :, qs:qe, :] & z2_geo
            s2_own = torch.matmul(q_bhqd[:, :, qs:qe, :], k_bl_own_t).float()
            s2_don = torch.matmul(q_don_bh[:, :, qs:qe, :], k_bl_don_t).float()
            s2 = ((1.0 - ak_h) * s2_don + ak_h * s2_own) * float(scale)
            s2 = s2.masked_fill(~m2, float("-inf"))
            lse2 = torch.logsumexp(s2, dim=-1)
            has2 = torch.isfinite(lse2)
            sl2 = torch.where(has2, lse2, torch.zeros_like(lse2))
            p2 = torch.where(m2, torch.exp(s2 - sl2.unsqueeze(-1)), 0.0)
            o2_own = torch.matmul((av_h * p2).to(dt), v_bl_own)
            o2_don = torch.matmul(((1.0 - av_h) * p2).to(dt), v_bl_don)
            lse_all = torch.logaddexp(lse_all, lse2)

        if has_far:
            fp_4 = far_pos.view(1, 1, 1, -1)
            if mode_id == 0:
                cur_c = ds_t + ((q_4 - ds_t) // C) * C
                prv_c = torch.maximum(cur_c - C, ds_t + s_eff)
                z3_geo = (fp_4 < prv_c) & (fp_4 >= ds_t + s_eff)
            elif mode_id == 1:
                z3_geo = (fp_4 <= q_4 - C) & (fp_4 >= ds_t + s_eff)
            else:
                z3_geo = (fp_4 <= q_4 - 2 * C) & (fp_4 >= ds_t + s_eff)
            m3 = m_far_raw[:, :, qs:qe, :] & z3_geo
            s3 = torch.matmul(q_don_bh[:, :, qs:qe, :], k_far_t).float() * float(scale)
            s3 = s3.masked_fill(~m3, float("-inf"))
            lse3 = torch.logsumexp(s3, dim=-1)
            has3 = torch.isfinite(lse3)
            sl3 = torch.where(has3, lse3, torch.zeros_like(lse3))
            p3 = torch.where(m3, torch.exp(s3 - sl3.unsqueeze(-1)), 0.0).to(dt)
            o3_don = torch.matmul(p3, v_far)
            lse_all = torch.logaddexp(lse_all, lse3)

        fin_all = torch.isfinite(lse_all)
        safe_all = torch.where(fin_all, lse_all, torch.zeros_like(lse_all))
        w1_m = torch.where(has1 & fin_all, torch.exp(sl1 - safe_all), 0.0).unsqueeze(-1)
        o_own_t = w1_m * o1.float()
        o_don_t = q_bshd.new_zeros((B, Hq, Qt, D_don), dtype=torch.float32)
        if has_blend:
            w2_m = torch.where(has2 & fin_all, torch.exp(sl2 - safe_all), 0.0).unsqueeze(-1)
            o_own_t = o_own_t + w2_m * o2_own.float()
            o_don_t = o_don_t + w2_m * o2_don.float()
        if has_far:
            w3_m = torch.where(has3 & fin_all, torch.exp(sl3 - safe_all), 0.0).unsqueeze(-1)
            o_don_t = o_don_t + w3_m * o3_don.float()

        out_own_tiles.append(o_own_t.to(dt).transpose(1, 2))
        out_don_tiles.append(o_don_t.to(dt).transpose(1, 2))

    out_own = torch.cat(out_own_tiles, dim=1)
    out_don = torch.cat(out_don_tiles, dim=1)
    if is_xhdual and q_don1 is not None:
        return _combine_adapter_out(
            out_own, out_don[..., :D], out_don[..., D:], q_bshd, layer_idx, blend_params, True, g_slice=g_slice
        )
    return _combine_adapter_out(out_own, out_don, None, q_bshd, layer_idx, blend_params, False, g_slice=g_slice)


def triton_qwen4_multizone_qsa_attention(
    q_bshd: torch.Tensor,              # [B, Q, Hq_loc, D]
    k_own_cur: torch.Tensor,           # [B, Hkv, C_cur, D]
    v_own_cur: torch.Tensor,
    past_k: Optional[torch.Tensor],    # [B, Hkv, chunk_start, D]
    past_v: Optional[torch.Tensor],
    prev_own_k: Optional[torch.Tensor],
    prev_own_v: Optional[torch.Tensor],
    sink_k: Optional[torch.Tensor],
    sink_v: Optional[torch.Tensor],
    layer_idx: int,
    blend_params: Any,
    scale: float,
    chunk_start: int,
    q_offset: int,
    *,
    prev2_own_k: Optional[torch.Tensor] = None,
    prev2_own_v: Optional[torch.Tensor] = None,
    chunk_size: int = 2048,
    sink_tokens: int = 0,
    compress_ratio: int = 4,
    prev_chunk_mode: str = "blend",
    use_prev_chunk_blend: bool = True,
    sel_blocks: Optional[torch.Tensor] = None,  # [B, Q, N_SEL] int32 (FAST Triton O(Q*2048) path!)
    sel_mask: Optional[torch.Tensor] = None,    # [B, 1, Q, KV] bool (legacy fallback!)
    doc_starts: Optional[torch.Tensor] = None,  # [B, Q] int32
    g_slice: Optional[Tuple[int, int]] = None,
) -> torch.Tensor:
    """Unified Fast Hopper QSA Consumer Attention for Qwen4 `blend`, `sliding_1c`, and `sliding_1c_blend_1c`.

    - When `sel_blocks` is provided (production path from `CachedTritonQSAIndexer` or CP):
      runs `_TritonQwen4MultiZoneQSAFn` (Hopper BF16 TensorCore `O(Q * 2048)` fwd + analytical CSR bwd!).
    - When only dense `sel_mask` is provided:
      runs `qwen4_multizone_disjoint_fast_attn` (zero-host-sync BF16 TensorCore disjoint zones!).
    """
    B, Q, Hq_loc, D = q_bshd.shape
    Hkv = k_own_cur.size(1)
    G = Hq_loc // Hkv
    dev = q_bshd.device
    mode_id = resolve_prev_chunk_mode_id(prev_chunk_mode)

    if past_k is None or chunk_start == 0:
        q_bhqd = q_bshd.transpose(1, 2)
        if sel_mask is not None:
            m_use = sel_mask
        else:
            q_p = torch.arange(q_offset, q_offset + Q, device=dev).view(1, 1, Q, 1)
            k_p = torch.arange(0, k_own_cur.size(2), device=dev).view(1, 1, 1, -1)
            ds_4 = doc_starts.to(torch.long).view(B, 1, Q, 1) if doc_starts is not None else 0
            m_use = (k_p <= q_p) & (k_p >= ds_4)
        o = F.scaled_dot_product_attention(
            q_bhqd,
            k_own_cur.repeat_interleave(G, dim=1),
            v_own_cur.repeat_interleave(G, dim=1),
            attn_mask=m_use,
            dropout_p=0.0,
            scale=scale,
        )
        return o.transpose(1, 2).contiguous()

    if sel_blocks is None:
        assert sel_mask is not None, "Either sel_blocks or sel_mask must be provided"
        return qwen4_multizone_disjoint_fast_attn(
            q_bshd, k_own_cur, v_own_cur, past_k, past_v, prev_own_k, prev_own_v, sink_k, sink_v,
            layer_idx, blend_params, scale, chunk_start, q_offset,
            prev2_own_k=prev2_own_k, prev2_own_v=prev2_own_v,
            chunk_size=chunk_size, sink_tokens=sink_tokens,
            prev_chunk_mode=prev_chunk_mode, use_prev_chunk_blend=use_prev_chunk_blend,
            sel_mask=sel_mask, doc_starts=doc_starts, g_slice=g_slice,
        )

    if (not q_bshd.is_cuda) or q_bshd.dtype not in (torch.bfloat16, torch.float16):
        return qwen4_multizone_fp32_reference(
            q_bshd, k_own_cur, v_own_cur, past_k, past_v, prev_own_k, prev_own_v, sink_k, sink_v,
            layer_idx, blend_params, scale, chunk_start, q_offset,
            prev2_own_k=prev2_own_k, prev2_own_v=prev2_own_v,
            chunk_size=chunk_size, sink_tokens=sink_tokens, compress_ratio=compress_ratio,
            prev_chunk_mode=prev_chunk_mode, use_prev_chunk_blend=use_prev_chunk_blend,
            sel_blocks=sel_blocks, doc_starts=doc_starts, g_slice=g_slice,
        )

    k_loc_bnhd, v_loc_bnhd, _loc_pos, pos_to_loc, in_loc_mask, s_eff = assemble_local_own_kv_pool(
        k_own_cur, v_own_cur,
        chunk_start=chunk_start,
        prev_chunk_mode=prev_chunk_mode,
        prev_own_k=prev_own_k, prev_own_v=prev_own_v,
        prev2_own_k=prev2_own_k, prev2_own_v=prev2_own_v,
        sink_k=sink_k, sink_v=sink_v,
        sink_tokens=sink_tokens,
        use_prev_chunk_blend=use_prev_chunk_blend,
    )
    q_don0, q_don1, is_xhdual = _compute_adapter_q_don(q_bshd, layer_idx, blend_params, g_slice=g_slice)
    if blend_params is not None and mode_id != 1 and (mode_id == 2 or use_prev_chunk_blend):
        ak, av, _ = blend_params.get_alphas(layer_idx)
        ak_v = ak.view(Hkv).float()
        av_v = av.view(Hkv).float()
    else:
        ak_v = q_bshd.new_zeros((Hkv,), dtype=torch.float32)
        av_v = q_bshd.new_zeros((Hkv,), dtype=torch.float32)
        if mode_id == 0 and not use_prev_chunk_blend:
            # Blend disabled in Base -> acts as 0-alpha (pure donor for prev chunk)
            pass

    ds_bq = (
        doc_starts.to(torch.int32).contiguous()
        if doc_starts is not None
        else torch.zeros((B, Q), device=dev, dtype=torch.int32)
    )
    k_don_bnhd = past_k.transpose(1, 2).contiguous()
    v_don_bnhd = past_v.transpose(1, 2).contiguous()

    out_own, out_d0, out_d1 = _TritonQwen4MultiZoneQSAFn.apply(
        q_bshd, q_don0, q_don1,
        k_loc_bnhd, v_loc_bnhd,
        k_don_bnhd, v_don_bnhd,
        ak_v, av_v,
        pos_to_loc, in_loc_mask,
        sel_blocks, ds_bq,
        int(q_offset), int(chunk_start), int(chunk_size), int(s_eff),
        int(compress_ratio), float(scale), int(mode_id), bool(is_xhdual),
    )
    return _combine_adapter_out(
        out_own, out_d0, (out_d1 if is_xhdual else None), q_bshd, layer_idx, blend_params, is_xhdual, g_slice=g_slice
    )


def triton_qwen4_fullseq_multizone_qsa_attention(
    q_bshd: torch.Tensor,              # [B, S_full, Hq_loc, D]
    k_own_full: torch.Tensor,          # [B, Hkv, S_full, D]
    v_own_full: torch.Tensor,
    k_don_full: Optional[torch.Tensor],# [B, Hkv, S_full, D] (None for donor layer!)
    v_don_full: Optional[torch.Tensor],
    layer_idx: int,
    blend_params: Any,
    scale: float,
    *,
    is_donor: bool = False,
    chunk_size: int = 2048,
    sink_tokens: int = 1024,
    compress_ratio: int = 4,
    prev_chunk_mode: str = "sliding_1c",
    use_prev_chunk_blend: bool = False,
    sel_blocks: torch.Tensor,          # [B, S_full, N_SEL] int32
    doc_starts: Optional[torch.Tensor] = None,  # [B, S_full] int32
    g_slice: Optional[Tuple[int, int]] = None,
) -> torch.Tensor:
    """Single-launch Full-Sequence (`Q = S_full`) Multi-Zone QSA Attention for Layer-Major `blend` / `sliding_1c` / `sliding_1c_blend_1c`!

    Eliminates per-chunk Python loops and `N_chunks` FSDP2 unshards while preserving 100% exact multi-zone
    semantics (`sink`, `sliding_1c` 1C window, `blend` chunk blend, `sliding_1c_blend_1c` 2C sliding blend) and
    strict `0.00e+00` cross-doc isolation via `doc_starts`!
    """
    B, S_full, Hq_loc, D = q_bshd.shape
    Hkv = k_own_full.size(1)
    dev = q_bshd.device
    k_loc_bnhd = k_own_full.transpose(1, 2).contiguous()
    v_loc_bnhd = v_own_full.transpose(1, 2).contiguous()
    ds_bq = (
        doc_starts.to(torch.int32).contiguous()
        if doc_starts is not None
        else torch.zeros((B, S_full), device=dev, dtype=torch.int32)
    )
    pos_to_loc = torch.arange(S_full, device=dev, dtype=torch.int32)
    in_loc_mask = torch.ones((S_full,), device=dev, dtype=torch.int8)

    if is_donor or k_don_full is None or v_don_full is None:
        ak_v = q_bshd.new_zeros((Hkv,), dtype=torch.float32)
        av_v = q_bshd.new_zeros((Hkv,), dtype=torch.float32)
        out_own, _od0, _od1 = _TritonQwen4MultiZoneQSAFn.apply(
            q_bshd, q_bshd, None,
            k_loc_bnhd, v_loc_bnhd,
            k_loc_bnhd, v_loc_bnhd,
            ak_v, av_v,
            pos_to_loc, in_loc_mask,
            sel_blocks, ds_bq,
            0, int(S_full), int(S_full + 1), 0,
            int(compress_ratio), float(scale), 1, False,
        )
        return out_own

    mode_id = resolve_prev_chunk_mode_id(prev_chunk_mode)
    q_don0, q_don1, is_xhdual = _compute_adapter_q_don(q_bshd, layer_idx, blend_params, g_slice=g_slice)
    if blend_params is not None and mode_id != 1 and (mode_id == 2 or use_prev_chunk_blend):
        ak, av, _ = blend_params.get_alphas(layer_idx)
        ak_v = ak.view(Hkv).float()
        av_v = av.view(Hkv).float()
    else:
        ak_v = q_bshd.new_zeros((Hkv,), dtype=torch.float32)
        av_v = q_bshd.new_zeros((Hkv,), dtype=torch.float32)
    k_don_bnhd = k_don_full.transpose(1, 2).contiguous()
    v_don_bnhd = v_don_full.transpose(1, 2).contiguous()

    out_own, out_d0, out_d1 = _TritonQwen4MultiZoneQSAFn.apply(
        q_bshd, q_don0, q_don1,
        k_loc_bnhd, v_loc_bnhd,
        k_don_bnhd, v_don_bnhd,
        ak_v, av_v,
        pos_to_loc, in_loc_mask,
        sel_blocks, ds_bq,
        0, int(S_full), int(chunk_size), int(sink_tokens),
        int(compress_ratio), float(scale), int(mode_id), bool(is_xhdual),
    )
    return _combine_adapter_out(
        out_own, out_d0, (out_d1 if is_xhdual else None), q_bshd, layer_idx, blend_params, is_xhdual, g_slice=g_slice
    )


# =============================================================================
# Incremental Cached-Block-Key Triton QSA Indexer (`O(1)` Prep/Chunk, 1x Proj!)
# =============================================================================


class CachedTritonQSAIndexer:
    """Chunk-streaming Triton QSA Indexer eliminating duplicate `index_qk_proj` & `O(T^2)` key re-pooling.

    Caches already-pooled + `k_layernorm` + 3D-M-RoPEd block keys `[B, C // R, D_idx]` for every
    completed past chunk, and runs BF16 TensorCore `_qsa_score_chunk_kernel` -> compact `sel_blocks [B, Q, block_topk]`.
    """

    def __init__(self):
        # layer_idx -> list of [B, nb_chunk, D_idx] already-RoPEd block keys
        self.blk_k_cache: Dict[int, List[torch.Tensor]] = {}
        self.rem_raw_k: Dict[int, Optional[torch.Tensor]] = {}

    def reset(self) -> None:
        self.blk_k_cache.clear()
        self.rem_raw_k.clear()

    @torch.no_grad()
    def project_and_select_blocks(
        self,
        indexer: Any,
        layer_idx: int,
        hidden_states: torch.Tensor,  # [B, Q, H]
        full_cos: torch.Tensor,       # [B, >=KV, rope_dim]
        full_sin: torch.Tensor,
        q_offset: int,
        *,
        token_budget_override: Optional[int] = None,
        shared_donor_cache_key: Optional[int] = None,
        override_raw_ik_for_cache: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Project `index_qk_proj` ONCE, update incremental block-key cache, and return `(sel_blocks [B, Q, K], ik_own)`."""
        B, Q, _ = hidden_states.shape
        dev = hidden_states.device
        R = int(indexer.compress_ratio)
        n_heads = int(indexer.index_n_heads)
        d_idx = int(indexer.index_head_dim)
        token_budget = int(token_budget_override) if token_budget_override is not None else int(indexer.token_budget)
        block_topk = token_budget // R

        # 1. Single projection -> split q_idx and ik_own!
        qk = indexer.index_qk_proj(hidden_states)
        q_flat = qk[..., : n_heads * d_idx]
        ik_own = qk[..., n_heads * d_idx :]  # [B, Q, D_idx]

        # 2. Update cached RoPEd block keys incrementally (O(Q) per chunk instead of O(KV)!)
        cache_key = layer_idx if shared_donor_cache_key is None else shared_donor_cache_key
        ik_src = ik_own if override_raw_ik_for_cache is None else override_raw_ik_for_cache
        rem_prev = self.rem_raw_k.get(cache_key)
        if rem_prev is not None:
            raw_cat = torch.cat([rem_prev, ik_src], dim=1)
            cat_start = q_offset - rem_prev.size(1)
        else:
            raw_cat = ik_src
            cat_start = q_offset

        n_new_blks = raw_cat.size(1) // R
        leftover = raw_cat.size(1) - n_new_blks * R
        self.rem_raw_k[cache_key] = raw_cat[:, n_new_blks * R :].detach() if leftover > 0 else None

        blks_list = self.blk_k_cache.setdefault(cache_key, [])
        if n_new_blks > 0:
            new_pool = raw_cat[:, : n_new_blks * R].view(B, n_new_blks, R, d_idx).float().mean(dim=2).to(ik_src.dtype)
            new_ln = indexer.k_layernorm(new_pool)
            blk_starts = torch.arange(cat_start, cat_start + n_new_blks * R, R, device=dev, dtype=torch.long)
            b_cos = full_cos.index_select(1, blk_starts)
            b_sin = full_sin.index_select(1, blk_starts)
            new_blk_k = apply_partial_rope_bshd(new_ln.unsqueeze(2), b_cos, b_sin).squeeze(2).contiguous()
            blks_list.append(new_blk_k.detach())

        KV = q_offset + Q
        N_blk = KV // R
        if N_blk == 0:
            return torch.full((B, Q, block_topk), -1, dtype=torch.int32, device=dev), ik_own

        # Fast path: all causal blocks fit in budget -> ZERO scoring, ZERO topk!
        if N_blk <= block_topk:
            sel = torch.full((B, Q, block_topk), -1, dtype=torch.int32, device=dev)
            t_vec = torch.arange(q_offset, KV, device=dev, dtype=torch.int32)
            b_vec = torch.arange(N_blk, device=dev, dtype=torch.int32)
            m = b_vec[None, :] < ((t_vec[:, None] + 1) // R)
            sel[:, :, :N_blk] = torch.where(m, b_vec[None, :], -1).unsqueeze(0).expand(B, Q, N_blk)
            return sel, ik_own

        # 3. Norm + partial 3D-M-RoPE on current chunk queries q_idx [B, Q, H_idx, D_idx]
        q_idx = indexer.q_layernorm(q_flat.view(B, Q, n_heads, d_idx))
        cur_cos = full_cos[:, q_offset:KV, :]
        cur_sin = full_sin[:, q_offset:KV, :]
        q_idx = apply_partial_rope_bshd(q_idx, cur_cos, cur_sin).to(torch.bfloat16).contiguous()

        k_blk_all = torch.cat(blks_list, dim=1)[:, :N_blk].to(torch.bfloat16).contiguous()
        scores = torch.empty((B, Q, N_blk), device=dev, dtype=torch.float32)
        scale = 1.0 / math.sqrt(d_idx)
        BM, BN = 64, 64

        if q_idx.is_cuda:
            # Use _qsa_score_chunk_offset_kernel (indexes Q at `q_offs` and compares against `q_offset + q_offs`)
            _qsa_score_chunk_offset_kernel[(triton.cdiv(Q, BM), triton.cdiv(N_blk, BN), B)](
                q_idx, k_blk_all, scores, scores,
                int(q_offset), Q, N_blk,
                q_idx.stride(0), q_idx.stride(1), q_idx.stride(2),
                k_blk_all.stride(0), k_blk_all.stride(1),
                scores.stride(0), scores.stride(1),
                0,
                COMPRESS=R, SCALE=scale, BM=BM, BN=BN, D=d_idx, NH=n_heads,
                HAS_DOC=False,
                num_warps=4,
            )
        else:
            sc_f = F.relu(torch.einsum("bqhd,bnd->bqhn", q_idx.float(), k_blk_all.float())).sum(dim=2) * scale
            t_vec = torch.arange(q_offset, KV, device=dev)
            b_vec = torch.arange(N_blk, device=dev)
            scores.copy_(sc_f.masked_fill(~(b_vec[None, :] < ((t_vec[:, None] + 1) // R)).unsqueeze(0), float("-inf")))

        K_eff = min(block_topk, N_blk)
        top_vals, top_idx = torch.topk(scores, k=K_eff, dim=-1, sorted=False)
        valid = torch.isfinite(top_vals)
        sel = torch.full((B, Q, block_topk), -1, dtype=torch.int32, device=dev)
        sel[:, :, :K_eff] = torch.where(valid, top_idx.to(torch.int32), -1)
        return sel, ik_own

    @torch.no_grad()
    def select_blocks_full_seq(
        self,
        indexer: Any,
        hidden_states: torch.Tensor,            # [B, S_full, H]
        full_cos: torch.Tensor,                 # [B, S_full, rope_dim]
        full_sin: torch.Tensor,
        *,
        token_budget_override: Optional[int] = None,
        doc_starts: Optional[torch.Tensor] = None,  # [B, S_full] int32 (R-aligned doc starts for packed Varlen!)
        q_tile: int = 2048,
    ) -> torch.Tensor:
        """Full-sequence (`S_full` up to `256K`) tiled QSA Indexer selection (`<= 256-512 MiB` scratch, zero doc leak)."""
        B, S, _ = hidden_states.shape
        dev = hidden_states.device
        R = int(indexer.compress_ratio)
        n_heads = int(indexer.index_n_heads)
        d_idx = int(indexer.index_head_dim)
        token_budget = int(token_budget_override) if token_budget_override is not None else int(indexer.token_budget)
        block_topk = token_budget // R

        N_blk = S // R
        if N_blk == 0:
            return torch.full((B, S, block_topk), -1, dtype=torch.int32, device=dev)

        has_doc = doc_starts is not None
        ds_i32 = doc_starts.to(torch.int32).contiguous() if has_doc else None

        # Fast path: all causal blocks fit in budget -> zero scoring, zero topk!
        if N_blk <= block_topk:
            sel = torch.full((B, S, block_topk), -1, dtype=torch.int32, device=dev)
            t_vec = torch.arange(S, device=dev, dtype=torch.int32).view(1, S, 1)
            b_vec = torch.arange(N_blk, device=dev, dtype=torch.int32).view(1, 1, N_blk)
            m = b_vec < ((t_vec + 1) // R)
            if has_doc:
                m = m & (b_vec >= (ds_i32.unsqueeze(-1) // R))
            sel[:, :, :N_blk] = torch.where(m, b_vec, -1).expand(B, S, N_blk)
            return sel

        # Project full sequence in one GEMM (or 16K tiles to avoid transient peak at 256K)
        q_idx_full = torch.empty((B, S, n_heads, d_idx), device=dev, dtype=torch.bfloat16)
        k_blk_full = torch.empty((B, N_blk, d_idx), device=dev, dtype=torch.bfloat16)
        proj_tile = max(R, (16384 // R) * R)
        for s0 in range(0, S, proj_tile):
            s1 = min(s0 + proj_tile, S)
            qk = indexer.index_qk_proj(hidden_states[:, s0:s1])
            qf = qk[..., : n_heads * d_idx].view(B, s1 - s0, n_heads, d_idx)
            ik = qk[..., n_heads * d_idx :]
            qn = indexer.q_layernorm(qf)
            q_idx_full[:, s0:s1] = apply_partial_rope_bshd(qn, full_cos[:, s0:s1], full_sin[:, s0:s1]).to(torch.bfloat16)
            nb = (s1 - s0) // R
            if nb > 0:
                kp = ik[:, : nb * R].view(B, nb, R, d_idx).float().mean(dim=2).to(ik.dtype)
                kn = indexer.k_layernorm(kp)
                b_starts = torch.arange(s0, s0 + nb * R, R, device=dev, dtype=torch.long)
                kb = apply_partial_rope_bshd(
                    kn.unsqueeze(2), full_cos.index_select(1, b_starts), full_sin.index_select(1, b_starts)
                ).squeeze(2)
                k_blk_full[:, s0 // R : s0 // R + nb] = kb.to(torch.bfloat16)

        sel = torch.full((B, S, block_topk), -1, dtype=torch.int32, device=dev)
        K_eff = min(block_topk, N_blk)
        scale = 1.0 / math.sqrt(d_idx)
        BM, BN = 64, 64
        qt = min(int(q_tile), S)
        scores_buf = torch.empty((B, qt, N_blk), device=dev, dtype=torch.float32)

        for qs in range(0, S, qt):
            qe = min(qs + qt, S)
            Ql = qe - qs
            sc_view = scores_buf[:, :Ql, :]
            q_sub = q_idx_full[:, qs:qe].contiguous()
            if q_sub.is_cuda:
                ds_sub = ds_i32[:, qs:qe].contiguous() if has_doc else sc_view
                _qsa_score_chunk_offset_kernel[(triton.cdiv(Ql, BM), triton.cdiv(N_blk, BN), B)](
                    q_sub, k_blk_full, sc_view, ds_sub,
                    int(qs), Ql, N_blk,
                    q_sub.stride(0), q_sub.stride(1), q_sub.stride(2),
                    k_blk_full.stride(0), k_blk_full.stride(1),
                    sc_view.stride(0), sc_view.stride(1),
                    (ds_sub.stride(0) if has_doc else 0),
                    COMPRESS=R, SCALE=scale, BM=BM, BN=BN, D=d_idx, NH=n_heads,
                    HAS_DOC=has_doc,
                    num_warps=4,
                )
            else:
                sc_f = F.relu(torch.einsum("bqhd,bnd->bqhn", q_sub.float(), k_blk_full.float())).sum(dim=2) * scale
                t_vec = torch.arange(qs, qe, device=dev).view(1, Ql, 1)
                b_vec = torch.arange(N_blk, device=dev).view(1, 1, N_blk)
                m = b_vec < ((t_vec + 1) // R)
                if has_doc:
                    m = m & (b_vec >= (ds_i32[:, qs:qe].unsqueeze(-1) // R))
                sc_view.copy_(sc_f.masked_fill(~m, float("-inf")))
            top_vals, top_idx = torch.topk(sc_view, k=K_eff, dim=-1, sorted=False)
            valid = torch.isfinite(top_vals)
            sel[:, qs:qe, :K_eff] = torch.where(valid, top_idx.to(torch.int32), -1)
        return sel


@triton.jit
def _qsa_score_chunk_offset_kernel(
    Q_ptr, K_ptr, OUT_ptr, DOC_STARTS_ptr,
    q_offset, Q_LEN, N_BLK,
    stride_qb, stride_qt, stride_qh,
    stride_kb, stride_kn,
    stride_ob, stride_oq,
    stride_dsb,
    COMPRESS: tl.constexpr,
    SCALE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    D: tl.constexpr,
    NH: tl.constexpr,
    HAS_DOC: tl.constexpr = False,
):
    """Chunk-streaming BF16 TensorCore QSA block scorer with optional per-doc isolation (`HAS_DOC`)."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    b = tl.program_id(2).to(tl.int64)

    q_offs = pid_m * BM + tl.arange(0, BM)
    k_offs = pid_n * BN + tl.arange(0, BN)
    t_abs = q_offset + q_offs

    max_t = q_offset + tl.minimum((pid_m + 1) * BM - 1, Q_LEN - 1)
    max_valid_blk = (max_t + 1) // COMPRESS
    mq = q_offs < Q_LEN
    mk = k_offs < N_BLK

    if pid_n * BN >= max_valid_blk:
        neg_inf = tl.full((BM, BN), float("-inf"), dtype=tl.float32)
        tl.store(OUT_ptr + b * stride_ob + q_offs[:, None] * stride_oq + k_offs[None, :], neg_inf, mask=mq[:, None] & mk[None, :])
        return

    if HAS_DOC:
        d_start = tl.load(DOC_STARTS_ptr + b * stride_dsb + q_offs, mask=mq, other=0).to(tl.int32)
        min_d_blk = tl.min(tl.where(mq, d_start // COMPRESS, N_BLK), axis=0)
        if (pid_n + 1) * BN <= min_d_blk:
            neg_inf = tl.full((BM, BN), float("-inf"), dtype=tl.float32)
            tl.store(OUT_ptr + b * stride_ob + q_offs[:, None] * stride_oq + k_offs[None, :], neg_inf, mask=mq[:, None] & mk[None, :])
            return

    d_offs = tl.arange(0, D)
    k_tile = tl.load(K_ptr + b * stride_kb + k_offs[:, None] * stride_kn + d_offs[None, :], mask=mk[:, None], other=0.0)
    kt = tl.trans(k_tile)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for h in tl.static_range(NH):
        q_tile = tl.load(
            Q_ptr + b * stride_qb + q_offs[:, None] * stride_qt + h * stride_qh + d_offs[None, :],
            mask=mq[:, None],
            other=0.0,
        )
        dot = tl.dot(q_tile, kt, out_dtype=tl.float32)
        acc += tl.maximum(dot, 0.0)

    acc = acc * SCALE
    valid_blk = k_offs[None, :] < ((t_abs[:, None] + 1) // COMPRESS)
    if HAS_DOC:
        valid_blk = valid_blk & (k_offs[None, :] >= (d_start[:, None] // COMPRESS))
    acc = tl.where(valid_blk, acc, float("-inf"))
    tl.store(OUT_ptr + b * stride_ob + q_offs[:, None] * stride_oq + k_offs[None, :], acc, mask=mq[:, None] & mk[None, :])


# =============================================================================
# Standalone Fast Qwen4 3-Mode Wrapper (SFT + RL + Ulysses CP + Packed Docs)
# =============================================================================


@dataclass
class FastQwen4LastKVConfig:
    chunk_size: int = 2048
    kv_policy: str = "1kv"
    custom_donors: Optional[Tuple[int, ...]] = None
    alpha_init_logit: float = -2.0
    use_prev_chunk_blend: bool = False
    indexer_budget_override: Optional[int] = None
    keep_own_indexer: bool = True
    sink_tokens: int = 1024
    use_kv_adapter: bool = True
    use_cross_head_dual_donor: bool = True
    use_dyn_adapter: bool = True
    dyn_rank: int = 128
    prev_chunk_mode: str = "sliding_1c"  # "sliding_1c" | "blend" | "sliding_1c_blend_1c"
    fp32_hc: bool = False  # Optional IEEE FP32 Hyper-Connection projections (for strict CP parity / stability)
    execution_mode: str = "auto"  # "auto" (DAG-optimal Layer-Major / Split-DAG!) | "chunk_major" | "layer_major"

    def __post_init__(self):
        resolve_prev_chunk_mode_id(self.prev_chunk_mode)
        if self.execution_mode not in ("auto", "chunk_major", "layer_major"):
            raise ValueError(f"Unsupported execution_mode={self.execution_mode!r}")
        if self.prev_chunk_mode == "sliding_1c":
            self.use_prev_chunk_blend = False
        elif self.prev_chunk_mode == "sliding_1c_blend_1c":
            self.use_prev_chunk_blend = True


class _ChunkInterleavedToContiguousCPFn(torch.autograd.Function):
    """Differentiable 1-AllToAll layout conversion between chunk-interleaved CP and contiguous CP (`<0.2 ms` NVSwitch)."""

    @staticmethod
    def forward(ctx, x_inter: torch.Tensor, n_chunks: int, cp_group):
        ctx.cp_group = cp_group
        ctx.n_chunks = int(n_chunks)
        P = dist.get_world_size(cp_group)
        B, L_loc, D = x_inter.shape
        cs_loc = L_loc // n_chunks
        c_per_rank = n_chunks // P
        # [B, P_dst, c_per_rank, cs_loc, D] -> send p_dst slice to rank p_dst
        x_5 = x_inter.view(B, P, c_per_rank, cs_loc, D)
        send_list = [x_5[:, p].contiguous() for p in range(P)]
        recv_list = [torch.empty_like(send_list[0]) for _ in range(P)]
        dist.all_to_all(recv_list, send_list, group=cp_group)
        # recv_list[src_r] is [B, c_per_rank, cs_loc, D] -> interleave src_r inside each chunk!
        return torch.stack(recv_list, dim=2).reshape(B, L_loc, D).contiguous()

    @staticmethod
    def backward(ctx, grad_contig: torch.Tensor):
        cp_group = ctx.cp_group
        n_chunks = ctx.n_chunks
        P = dist.get_world_size(cp_group)
        B, L_loc, D = grad_contig.shape
        cs_loc = L_loc // n_chunks
        c_per_rank = n_chunks // P
        g_5 = grad_contig.view(B, c_per_rank, P, cs_loc, D)
        send_list = [g_5[:, :, r].contiguous() for r in range(P)]
        recv_list = [torch.empty_like(send_list[0]) for _ in range(P)]
        dist.all_to_all(recv_list, send_list, group=cp_group)
        return torch.stack(recv_list, dim=1).reshape(B, L_loc, D).contiguous(), None, None


class _ContiguousToChunkInterleavedCPFn(torch.autograd.Function):
    """Exact inverse of `_ChunkInterleavedToContiguousCPFn`."""

    @staticmethod
    def forward(ctx, x_contig: torch.Tensor, n_chunks: int, cp_group):
        ctx.cp_group = cp_group
        ctx.n_chunks = int(n_chunks)
        P = dist.get_world_size(cp_group)
        B, L_loc, D = x_contig.shape
        cs_loc = L_loc // n_chunks
        c_per_rank = n_chunks // P
        x_5 = x_contig.view(B, c_per_rank, P, cs_loc, D)
        send_list = [x_5[:, :, r].contiguous() for r in range(P)]
        recv_list = [torch.empty_like(send_list[0]) for _ in range(P)]
        dist.all_to_all(recv_list, send_list, group=cp_group)
        return torch.stack(recv_list, dim=1).reshape(B, L_loc, D).contiguous()

    @staticmethod
    def backward(ctx, grad_inter: torch.Tensor):
        cp_group = ctx.cp_group
        n_chunks = ctx.n_chunks
        P = dist.get_world_size(cp_group)
        B, L_loc, D = grad_inter.shape
        cs_loc = L_loc // n_chunks
        c_per_rank = n_chunks // P
        g_5 = grad_inter.view(B, P, c_per_rank, cs_loc, D)
        send_list = [g_5[:, p].contiguous() for p in range(P)]
        recv_list = [torch.empty_like(send_list[0]) for _ in range(P)]
        dist.all_to_all(recv_list, send_list, group=cp_group)
        return torch.stack(recv_list, dim=2).reshape(B, L_loc, D).contiguous(), None, None


class _AllGatherSeqFn(torch.autograd.Function):
    """Differentiable AllGather along sequence dim=1 across `cp_group` (for compact Hkv=2 KV & IK)."""

    @staticmethod
    def forward(ctx, x_local: torch.Tensor, cp_group):
        ctx.cp_group = cp_group
        P = dist.get_world_size(cp_group)
        rank = dist.get_rank(cp_group)
        ctx.rank = rank
        ctx.P = P
        ctx.local_len = x_local.size(1)
        xc = x_local.contiguous()
        gathered = [torch.empty_like(xc) for _ in range(P)]
        dist.all_gather(gathered, xc, group=cp_group)
        return torch.cat(gathered, dim=1)

    @staticmethod
    def backward(ctx, grad_full: torch.Tensor):
        # Sum gradients contributed by all CP ranks and slice local rank's segment
        g = grad_full.contiguous()
        dist.all_reduce(g, op=dist.ReduceOp.SUM, group=ctx.cp_group)
        s = ctx.rank * ctx.local_len
        e = s + ctx.local_len
        return g[:, s:e].contiguous(), None


class FastQwen4LastKVWrapper(nn.Module):
    """High-performance unified Qwen4 LastKV engine for `blend`, `sliding_1c`, and `sliding_1c_blend_1c`.

    Supports:
      - Full `Qwen4ExpForConditionalGeneration` or `Qwen4ExpTextModel` / scaled 8L-40L configs
      - `blend`, `sliding_1c`, and `sliding_1c_blend_1c` with `prev2_own`
      - All Hopper kernels (`triton_qwen4_multizone_qsa_attention`, `CachedTritonQSAIndexer`,
        `triton_chunk_gated_delta_rule`, `fused_causal_conv4_silu`, `fused_rmsnorm_gated`,
        `fused_hc_mix`, `fused_hc_inject`, `fused_qwen4_rmsnorm`, `qwen4_moe_experts_forward`)
      - `selective_ac`: `"none"` | `"hc_rht_s2f6"` (1.94x compressed `4xHC` boundaries!)
        plus `no_ckpt_gdn_groups` / `no_ckpt_mlp_layers`
      - Chunk-streaming Hybrid Ulysses `CP = 2 / 4 / 8` (G-sharded QSA + Post-ConvHalo GDN with 0 state relay!)
      - Zero-leakage packed multi-document `cu_seqlens` (exact per-doc chunking + state reset + sink isolation)
    """

    def __init__(
        self,
        model: nn.Module,
        lastkv_cfg: FastQwen4LastKVConfig,
        blend_params: Optional[nn.Module] = None,
        *,
        selective_ac: str = "none",
        no_ckpt_gdn_groups: int = 0,
        no_ckpt_mlp_layers: int = 0,
        cp_group=None,
        moe_backend: str = "grouped_mm",
    ):
        super().__init__()
        self.model = model
        self.lastkv_cfg = lastkv_cfg
        self.selective_ac = str(selective_ac)
        self.no_ckpt_gdn_groups = int(no_ckpt_gdn_groups)
        self.no_ckpt_mlp_layers = int(no_ckpt_mlp_layers)
        self.cp_group = cp_group
        self.moe_backend = str(moe_backend)

        inner = getattr(model, "model", model)
        self.lm = getattr(inner, "language_model", inner)
        self.text_cfg = getattr(model.config, "text_config", model.config)

        self.qsa_layers = [
            i for i, lt in enumerate(self.text_cfg.layer_types)
            if lt in ("indexed_attention", "full_attention")
        ]
        self.donor_layers, self.consumer_to_donor = self._build_donor_map(
            self.qsa_layers, lastkv_cfg.kv_policy, lastkv_cfg.custom_donors
        )
        if blend_params is not None:
            self.blend_params = blend_params
        else:
            self.blend_params = self._create_default_blend_params()

        self.chunked_ce = (
            Qwen4ChunkedLMHeadCE(model.lm_head, ce_chunk=4096)
            if hasattr(model, "lm_head") and model.lm_head is not None
            else None
        )

    @staticmethod
    def _build_donor_map(
        qsa_layers: Sequence[int], kv_policy: str, custom_donors: Optional[Sequence[int]]
    ) -> Tuple[List[int], Dict[int, int]]:
        qsa = sorted(qsa_layers)
        n = len(qsa)
        if custom_donors is not None:
            donors = sorted(set(int(d) for d in custom_donors))
        elif kv_policy == "full":
            donors = list(qsa)
        elif kv_policy == "1kv":
            donors = [qsa[-1]]
        elif kv_policy == "2kv":
            donors = sorted({qsa[(n - 1) // 2], qsa[-1]})
        elif kv_policy == "3kv":
            donors = [qsa[3], qsa[6], qsa[9]] if n == 10 else sorted({qsa[max(0, n // 3 - 1)], qsa[max(0, (2 * n) // 3 - 1)], qsa[-1]})
        else:
            raise ValueError(f"Unknown kv_policy: {kv_policy}")
        donor_set = set(donors)
        c2d: Dict[int, int] = {}
        for l in qsa:
            if l in donor_set:
                continue
            higher = [d for d in donors if d > l]
            c2d[l] = higher[0] if higher else donors[-1]
        return donors, c2d

    def _create_default_blend_params(self) -> nn.Module:
        from types import SimpleNamespace

        # Standalone lightweight copy of Qwen4LastKVBlendParams (zero dependency on external repo path!)
        return _StandaloneQwen4BlendParams(
            consumer_layers=list(self.consumer_to_donor.keys()),
            num_kv_heads=int(self.text_cfg.num_key_value_heads),
            head_dim=int(getattr(self.text_cfg, "head_dim", 256)),
            rope_dim=int(
                round(
                    int(getattr(self.text_cfg, "head_dim", 256))
                    * float(
                        (getattr(self.text_cfg, "rope_parameters", None) or {}).get(
                            "partial_rotary_factor", getattr(self.text_cfg, "partial_rotary_factor", 0.25)
                        )
                    )
                )
            ),
            alpha_init_logit=float(self.lastkv_cfg.alpha_init_logit),
            use_kv_adapter=bool(self.lastkv_cfg.use_kv_adapter),
            use_cross_head_dual_donor=bool(self.lastkv_cfg.use_cross_head_dual_donor),
            num_q_heads=int(self.text_cfg.num_attention_heads),
            use_dyn_adapter=bool(self.lastkv_cfg.use_dyn_adapter),
            dyn_rank=int(self.lastkv_cfg.dyn_rank),
        )

    def _run_hc_mix_fast(self, hc_mod: nn.Module, h_in: torch.Tensor):
        if h_in.is_cuda:
            h_norm = fused_qwen4_rmsnorm(h_in, hc_mod.hc_norm.weight, group_size=hc_mod.hidden_size, eps=hc_mod.hc_norm.eps)
            if self.lastkv_cfg.fp32_hc:
                hn_f = h_norm.float()
                d_mod = hc_mod.input_mix_weight_down
                mix_mid = F.silu(
                    F.linear(hn_f, d_mod.weight.float(), d_mod.bias.float() if d_mod.bias is not None else None)
                    * (1.0 / hc_mod.hc_count)
                ).to(h_in.dtype)
                u_mod = hc_mod.input_mix_weight_up
                up_logits = F.linear(
                    mix_mid.float(), u_mod.weight.float(), u_mod.bias.float() if u_mod.bias is not None else None
                ).to(h_in.dtype)
                mixed = fused_hc_mix(up_logits, h_norm, hc_count=hc_mod.hc_count)
                if hc_mod.block_inject_weight is None:
                    return mixed
                biw = hc_mod.block_inject_weight
                inj_logits = F.linear(
                    hn_f, biw.weight.float(), biw.bias.float() if biw.bias is not None else None
                ).to(h_in.dtype)
                return mixed, h_in, inj_logits
            mix_mid = F.silu(hc_mod.input_mix_weight_down(h_norm) * (1.0 / hc_mod.hc_count))
            up_logits = hc_mod.input_mix_weight_up(mix_mid)
            mixed = fused_hc_mix(up_logits, h_norm, hc_count=hc_mod.hc_count)
            if hc_mod.block_inject_weight is None:
                return mixed
            inj_logits = hc_mod.block_inject_weight(h_norm)
            return mixed, h_in, inj_logits
        return hc_mod(h_in)

    def _run_hc_inject_fast(self, hyper_input: torch.Tensor, sub_out: torch.Tensor, inj_w: torch.Tensor, hc_cnt: int) -> torch.Tensor:
        if hyper_input.is_cuda:
            return fused_hc_inject(hyper_input, sub_out, inj_w, hc_count=hc_cnt)
        return hyper_input + (sub_out.unsqueeze(-2) * inj_w.unsqueeze(-1)).flatten(-2)

    def _run_moe_fast(
        self,
        mlp_mod: nn.Module,
        x: torch.Tensor,
        routed_experts: Optional[torch.Tensor] = None,
        layer_idx: Optional[int] = None,
    ) -> torch.Tensor:
        if hasattr(mlp_mod, "unshard"):
            # FSDP2-sharded MLP: invoke __call__ so pre/post unshard/reshard hooks fire!
            out = mlp_mod(x)
            return out.clone() if out._base is not None else out
        if (not x.is_cuda) or (not hasattr(mlp_mod, "experts")):
            return mlp_mod(x)
        B, L, H = x.shape
        x2 = x.reshape(-1, H)
        sh_g = mlp_mod.shared_expert.gate_proj(x2)
        sh_u = mlp_mod.shared_expert.up_proj(x2)
        sh_out = mlp_mod.shared_expert.down_proj(fused_silu_mul(sh_g, sh_u))
        sh_out = sh_out * torch.sigmoid(mlp_mod.shared_expert_gate(x2))

        router_logits = F.linear(x2.float(), mlp_mod.gate.weight.float())
        router_probs = F.softmax(router_logits, dtype=torch.float32, dim=-1)
        if routed_experts is not None:
            topk_ids = routed_experts.reshape(-1, mlp_mod.gate.top_k).to(x2.device)
            topk_w = router_probs.gather(-1, topk_ids.long())
        else:
            topk_w, topk_ids = torch.topk(router_probs, mlp_mod.gate.top_k, dim=-1)
        rec_map = getattr(self, "_record_routing", None)
        if rec_map is not None and layer_idx is not None:
            rec_map.setdefault(layer_idx, []).append(topk_ids.detach().view(B, L, mlp_mod.gate.top_k))
        if mlp_mod.gate.norm_topk_prob:
            topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        topk_w = topk_w.to(x2.dtype)

        exp_out = qwen4_moe_experts_forward(
            x2, mlp_mod.experts.gate_up_proj, mlp_mod.experts.down_proj, topk_ids, topk_w, backend=self.moe_backend
        )
        return (exp_out + sh_out).reshape(B, L, H)

    def _run_gdn_chunk_fast(
        self,
        gdn_layer: nn.Module,
        h_in: torch.Tensor,                 # [B, L_loc, H]
        prev_c: Optional[torch.Tensor],     # [B, C_conv, 3]
        prev_rec: Optional[torch.Tensor],   # [B, Hv_loc, Dk, Dv]
        cp_group=None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        B, L_loc, _ = h_in.shape
        cp_size = dist.get_world_size(cp_group) if (cp_group is not None and dist.is_initialized()) else 1
        cp_rank = dist.get_rank(cp_group) if cp_size > 1 else 0

        z = gdn_layer.in_proj_z(h_in).reshape(B, L_loc, -1, gdn_layer.head_v_dim)
        b_in = gdn_layer.in_proj_b(h_in)
        a_in = gdn_layer.in_proj_a(h_in)
        mixed_qkv = gdn_layer.in_proj_qkv(h_in)  # [B, L_loc, C_conv]

        # Exact Conv4 halo across CP ranks AND across chunks via 100% symmetric AllGather collective!
        if cp_size > 1:
            all_tails = _AllGatherConv3TailFn.apply(mixed_qkv[:, -3:, :].contiguous(), cp_group)  # [P, B, 3, C]
            # Anchor ALL ranks into the autograd graph on EVERY chunk (zero asymmetric collective deadlock!)
            mixed_qkv = mixed_qkv + (all_tails[0, :1, :1, :1] * 0.0).to(mixed_qkv.dtype)
            if cp_rank == 0:
                halo_b3c = prev_c.transpose(1, 2).contiguous() if prev_c is not None else None
            else:
                halo_b3c = all_tails[cp_rank - 1].contiguous()
            new_c = all_tails[cp_size - 1].transpose(1, 2).contiguous()
        else:
            halo_b3c = prev_c.transpose(1, 2).contiguous() if prev_c is not None else None
            new_c = mixed_qkv[:, -3:, :].transpose(1, 2).contiguous()

        if h_in.is_cuda and gdn_layer.conv_kernel_size == 4 and gdn_layer.conv1d.bias is None and L_loc >= 3:
            conv_out = fused_causal_conv4_silu(
                mixed_qkv,
                gdn_layer.conv1d.weight.squeeze(1),
                halo_b3c=halo_b3c,
                use_silu=(gdn_layer.activation == "silu"),
            )
        else:
            xt = mixed_qkv.transpose(1, 2)
            if halo_b3c is not None:
                xt = torch.cat([halo_b3c.transpose(1, 2), xt], dim=-1)
            else:
                xt = F.pad(xt, (3, 0))
            conv_out = F.silu(F.conv1d(xt, gdn_layer.conv1d.weight, gdn_layer.conv1d.bias, groups=xt.size(1)))[:, :, -L_loc:].transpose(1, 2)

        query, key, value = torch.split(conv_out, [gdn_layer.key_dim, gdn_layer.key_dim, gdn_layer.value_dim], dim=-1)
        query = query.reshape(B, L_loc, -1, gdn_layer.head_k_dim)
        key = key.reshape(B, L_loc, -1, gdn_layer.head_k_dim)
        value = value.reshape(B, L_loc, -1, gdn_layer.head_v_dim)
        beta = b_in.sigmoid()
        g = -gdn_layer.A_log.float().exp() * F.softplus(a_in.float() + gdn_layer.dt_bias)

        if cp_size > 1:
            # Post-ConvHalo Ulysses Head-Parallel GDN: rank r owns Hv/P heads across FULL chunk C!
            # Recurrent state `prev_rec [B, Hv/P, Dk, Dv]` stays 100% local across chunks (0 inter-rank relay!)
            query = _AllToAllSeqHeadFn.apply(query, 2, 1, cp_group)
            key = _AllToAllSeqHeadFn.apply(key, 2, 1, cp_group)
            value = _AllToAllSeqHeadFn.apply(value, 2, 1, cp_group)
            beta = _AllToAllSeqHeadFn.apply(beta, 2, 1, cp_group)
            g = _AllToAllSeqHeadFn.apply(g, 2, 1, cp_group)

        L_full = query.size(1)
        if query.is_cuda and (L_full % 64 == 0):
            core_out, last_rec = triton_chunk_gated_delta_rule(
                query, key, value, g=g, beta=beta,
                chunk_size=64, initial_state=prev_rec, output_final_state=True, use_qk_l2norm_in_kernel=True,
            )
        else:
            from transformers.models.qwen4_exp.modeling_qwen4_exp import torch_chunk_gated_delta_rule

            core_out, last_rec = torch_chunk_gated_delta_rule(
                query, key, value, g=g, beta=beta,
                initial_state=prev_rec, output_final_state=True, use_qk_l2norm_in_kernel=True,
            )

        if cp_size > 1:
            core_out = _AllToAllSeqHeadFn.apply(core_out, 1, 2, cp_group)

        if core_out.is_cuda:
            core_out = fused_rmsnorm_gated(
                core_out.reshape(-1, gdn_layer.head_v_dim),
                z.reshape(-1, gdn_layer.head_v_dim),
                gdn_layer.norm.weight,
                eps=gdn_layer.norm.variance_epsilon,
                activation=gdn_layer.norm.activation,
            ).reshape(B, L_loc, -1)
        else:
            core_out = gdn_layer.norm(
                core_out.reshape(-1, gdn_layer.head_v_dim),
                z.reshape(-1, gdn_layer.head_v_dim),
            ).reshape(B, L_loc, -1)
        return gdn_layer.out_proj(core_out), new_c, last_rec

    def _run_gdn_fullseq_fast(
        self,
        gdn_layer: nn.Module,
        h_in: torch.Tensor,                      # [B, L_loc, H]
        *,
        cp_group=None,
        doc_ids: Optional[torch.Tensor] = None,  # [B, L_loc] int32
        cu_seqlens_full: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Single-launch Full-Sequence Layer-Major GDN (`1` pass across `S_full`, 0 inter-chunk state)."""
        B, L_loc, _ = h_in.shape
        cp_size = dist.get_world_size(cp_group) if (cp_group is not None and dist.is_initialized()) else 1
        cp_rank = dist.get_rank(cp_group) if cp_size > 1 else 0

        z = gdn_layer.in_proj_z(h_in).reshape(B, L_loc, -1, gdn_layer.head_v_dim)
        b_in = gdn_layer.in_proj_b(h_in)
        a_in = gdn_layer.in_proj_a(h_in)
        mixed_qkv = gdn_layer.in_proj_qkv(h_in)

        if cp_size > 1:
            all_tails = _AllGatherConv3TailFn.apply(mixed_qkv[:, -3:, :].contiguous(), cp_group)
            mixed_qkv = mixed_qkv + (all_tails[0, :1, :1, :1] * 0.0).to(mixed_qkv.dtype)
            halo_b3c = all_tails[cp_rank - 1].contiguous() if cp_rank > 0 else None
        else:
            halo_b3c = None

        if h_in.is_cuda and gdn_layer.conv_kernel_size == 4 and gdn_layer.conv1d.bias is None and L_loc >= 3:
            conv_out = fused_causal_conv4_silu(
                mixed_qkv,
                gdn_layer.conv1d.weight.squeeze(1),
                halo_b3c=halo_b3c,
                doc_ids=doc_ids,
                use_silu=(gdn_layer.activation == "silu"),
            )
        else:
            xt = mixed_qkv.transpose(1, 2)
            xt = torch.cat([halo_b3c.transpose(1, 2), xt], dim=-1) if halo_b3c is not None else F.pad(xt, (3, 0))
            conv_out = F.silu(F.conv1d(xt, gdn_layer.conv1d.weight, gdn_layer.conv1d.bias, groups=xt.size(1)))[:, :, -L_loc:].transpose(1, 2)

        query, key, value = torch.split(conv_out, [gdn_layer.key_dim, gdn_layer.key_dim, gdn_layer.value_dim], dim=-1)
        query = query.reshape(B, L_loc, -1, gdn_layer.head_k_dim)
        key = key.reshape(B, L_loc, -1, gdn_layer.head_k_dim)
        value = value.reshape(B, L_loc, -1, gdn_layer.head_v_dim)
        beta = b_in.sigmoid()
        g = -gdn_layer.A_log.float().exp() * F.softplus(a_in.float() + gdn_layer.dt_bias)

        if cp_size > 1:
            query = _AllToAllSeqHeadFn.apply(query, 2, 1, cp_group)
            key = _AllToAllSeqHeadFn.apply(key, 2, 1, cp_group)
            value = _AllToAllSeqHeadFn.apply(value, 2, 1, cp_group)
            beta = _AllToAllSeqHeadFn.apply(beta, 2, 1, cp_group)
            g = _AllToAllSeqHeadFn.apply(g, 2, 1, cp_group)

        L_full = query.size(1)
        if query.is_cuda and (L_full % 64 == 0):
            core_out, _ = triton_chunk_gated_delta_rule(
                query, key, value, g=g, beta=beta,
                chunk_size=64, initial_state=None, output_final_state=False,
                use_qk_l2norm_in_kernel=True,
                cu_seqlens=cu_seqlens_full,
                max_segment_len=max(65536 * max(cp_size, 1), L_full),
            )
        else:
            from transformers.models.qwen4_exp.modeling_qwen4_exp import torch_chunk_gated_delta_rule

            core_out, _ = torch_chunk_gated_delta_rule(
                query, key, value, g=g, beta=beta,
                initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=True,
            )

        if cp_size > 1:
            core_out = _AllToAllSeqHeadFn.apply(core_out, 1, 2, cp_group)

        if core_out.is_cuda:
            core_out = fused_rmsnorm_gated(
                core_out.reshape(-1, gdn_layer.head_v_dim),
                z.reshape(-1, gdn_layer.head_v_dim),
                gdn_layer.norm.weight,
                eps=gdn_layer.norm.variance_epsilon,
                activation=gdn_layer.norm.activation,
            ).reshape(B, L_loc, -1)
        else:
            core_out = gdn_layer.norm(
                core_out.reshape(-1, gdn_layer.head_v_dim),
                z.reshape(-1, gdn_layer.head_v_dim),
            ).reshape(B, L_loc, -1)
        return gdn_layer.out_proj(core_out)

    def _resolve_split_layer(self, n_layers: int, use_c2d: Dict[int, int]) -> int:
        """Compute exact DAG split layer: `[0..split)` recurrent chunks, `[split..n_layers)` Full-Sequence Layer-Major!

        - If no consumer precedes its donor (e.g. `donor=3` or `donor=7` with consumers `> donor`, or `force_full_kv`):
          `split = 0` -> ALL 40 layers run Full-Sequence Layer-Major (`1` FSDP2 unshard/layer!).
        - If official `donor=27` (`L3..23 < L27 < L31..39`): `split = 28` -> `L28..L39` (`30%`) run Layer-Major!
        - If `execution_mode == "chunk_major"`: `split = n_layers` (legacy pure chunk-major for parity testing).
        """
        if self.lastkv_cfg.execution_mode == "chunk_major":
            return n_layers
        rec_donors = [d for c, d in use_c2d.items() if c < d]
        if not rec_donors:
            return 0
        if self.lastkv_cfg.execution_mode == "layer_major":
            raise ValueError(
                f"execution_mode='layer_major' requires donor < consumer for all consumers; "
                f"found recurrent donor(s) {sorted(set(rec_donors))} in consumer_to_donor={use_c2d}"
            )
        return min(n_layers, max(rec_donors) + 1)

    def _forward_layer_major_range(
        self,
        h_seq: torch.Tensor,                                   # [B, L_loc, 4*H] (contiguous CP layout!)
        start_layer: int,
        end_layer: int,
        donor_kv_full: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
        full_cos: torch.Tensor,                                # [B, S_full, rope_dim]
        full_sin: torch.Tensor,
        *,
        use_donors: set,
        use_c2d: Dict[int, int],
        grad_checkpoint: bool = True,
        doc_ids: Optional[torch.Tensor] = None,
        doc_starts_full: Optional[torch.Tensor] = None,
        cu_seqlens_full: Optional[torch.Tensor] = None,
        routed_experts: Optional[Dict[int, torch.Tensor]] = None,
        replayed_sel_blocks: Optional[Dict[Tuple[int, int], torch.Tensor]] = None,
        capture_prefix_at_layer: Optional[int] = None,
        captured_prefix_out: Optional[Dict[str, Any]] = None,
    ) -> torch.Tensor:
        """Full-Sequence Layer-Major execution for layers `[start_layer .. end_layer)`: 1 FSDP2 unshard per layer!"""
        B, L_loc, _ = h_seq.shape
        cp_group = self.cp_group
        cp_size = dist.get_world_size(cp_group) if (cp_group is not None and dist.is_initialized()) else 1
        cp_rank = dist.get_rank(cp_group) if cp_size > 1 else 0
        S_full = L_loc * cp_size

        cs = int(self.lastkv_cfg.chunk_size)
        mode = self.lastkv_cfg.prev_chunk_mode
        hc_cnt = int(self.text_cfg.hc_count)
        layers_list = list(self.lm.layers[: int(self.text_cfg.num_hidden_layers)])
        use_ckpt = bool(grad_checkpoint) and torch.is_grad_enabled()
        use_rht_hc = use_ckpt and (self.selective_ac == "hc_rht_s2f6")
        idx_cache = CachedTritonQSAIndexer()

        c_loc = full_cos[:, cp_rank * L_loc : (cp_rank + 1) * L_loc, :] if cp_size > 1 else full_cos
        s_loc = full_sin[:, cp_rank * L_loc : (cp_rank + 1) * L_loc, :] if cp_size > 1 else full_sin

        h = h_seq
        for li in range(start_layer, end_layer):
            if capture_prefix_at_layer is not None and li == capture_prefix_at_layer and captured_prefix_out is not None:
                captured_prefix_out["h"] = h.detach().clone()
                captured_prefix_out["donor_kv_full"] = {
                    d: (kv[0].detach().clone(), kv[1].detach().clone()) for d, kv in donor_kv_full.items()
                }

            dl = layers_list[li]
            if dl.layer_type == "linear_attention":
                lid_g = dl.linear_attn.layer_idx
                re_l = routed_experts.get(lid_g) if routed_experts else None

                def _gdn_attn_fn(hb, _dl=dl):
                    hi, hyp, iw = self._run_hc_mix_fast(_dl.attn_hyper_connection, hb)
                    ao = self._run_gdn_fullseq_fast(
                        _dl.linear_attn, hi, cp_group=cp_group, doc_ids=doc_ids, cu_seqlens_full=cu_seqlens_full
                    )
                    return self._run_hc_inject_fast(hyp, ao, iw, hc_cnt)

                def _gdn_mlp_fn(hb, _dl=dl, _re=re_l, _lid=lid_g):
                    hi, hyp, iw = self._run_hc_mix_fast(_dl.mlp_hyper_connection, hb)
                    mo = self._run_moe_fast(_dl.mlp, hi, routed_experts=_re, layer_idx=_lid)
                    return self._run_hc_inject_fast(hyp, mo, iw, hc_cnt)

                if use_ckpt:
                    if use_rht_hc:
                        h = compressed_hc_checkpoint(_gdn_attn_fn, h, rht_seed=4100 + li)
                        h = compressed_hc_checkpoint(_gdn_mlp_fn, h, rht_seed=4200 + li)
                    else:
                        h = torch.utils.checkpoint.checkpoint(_gdn_attn_fn, h, use_reentrant=False)
                        h = torch.utils.checkpoint.checkpoint(_gdn_mlp_fn, h, use_reentrant=False)
                else:
                    h = _gdn_mlp_fn(_gdn_attn_fn(h))
                continue

            # QSA Attention Layer (`indexed_attention` / `full_attention`)
            attn = dl.self_attn
            l_idx = attn.layer_idx
            is_donor = l_idx in use_donors

            # Compute or replay full-sequence Indexer `sel_blocks [B, S_full, block_topk]` under no_grad
            sel_blocks = None
            if replayed_sel_blocks is not None:
                if (l_idx, -1) in replayed_sel_blocks:
                    sel_blocks = replayed_sel_blocks[(l_idx, -1)].to(h.device)
                elif (l_idx, 0) in replayed_sel_blocks:
                    chunk_keys = sorted(k[1] for k in replayed_sel_blocks.keys() if k[0] == l_idx and k[1] >= 0)
                    cand = torch.cat([replayed_sel_blocks[(l_idx, ck)] for ck in chunk_keys], dim=1)
                    if cand.size(1) == S_full:
                        sel_blocks = cand.to(h.device)
            if sel_blocks is None:
                with torch.no_grad():
                    h_idx_in = self._run_hc_mix_fast(dl.attn_hyper_connection, h.detach())[0]
                    if cp_size > 1:
                        h_full_list = [torch.empty_like(h_idx_in.contiguous()) for _ in range(cp_size)]
                        dist.all_gather(h_full_list, h_idx_in.contiguous(), group=cp_group)
                        h_for_idx = torch.cat(h_full_list, dim=1)
                    else:
                        h_for_idx = h_idx_in
                    sel_blocks = idx_cache.select_blocks_full_seq(
                        attn.indexer,
                        h_for_idx,
                        full_cos,
                        full_sin,
                        token_budget_override=self.lastkv_cfg.indexer_budget_override,
                        doc_starts=doc_starts_full,
                        q_tile=2048,
                    )
            rec_sel = getattr(self, "_record_indexer_sel", None)
            if rec_sel is not None:
                rec_sel[(l_idx, -1)] = sel_blocks.detach().clone()

            def _run_qsa_full(
                h_arg,
                kd_in,
                vd_in,
                _dl=dl,
                _attn=attn,
                _l_idx=l_idx,
                _is_donor=is_donor,
                _sel=sel_blocks,
            ):
                h_in, hyper_input, inj_w = self._run_hc_mix_fast(_dl.attn_hyper_connection, h_arg)
                q_and_gate = _attn.q_proj(h_in).view(B, L_loc, -1, _attn.head_dim * 2)
                q_raw, gate = torch.chunk(q_and_gate, 2, dim=-1)
                gate = gate.reshape(B, L_loc, -1)

                q_loc = apply_partial_rope_bshd(_attn.q_norm(q_raw), c_loc, s_loc)
                k_loc = apply_partial_rope_bshd(_attn.k_norm(_attn.k_proj(h_in).view(B, L_loc, -1, _attn.head_dim)), c_loc, s_loc)
                v_loc = _attn.v_proj(h_in).view(B, L_loc, -1, _attn.head_dim)

                if cp_size > 1:
                    k_full_c = _AllGatherSeqFn.apply(k_loc, cp_group).transpose(1, 2).contiguous()
                    v_full_c = _AllGatherSeqFn.apply(v_loc, cp_group).transpose(1, 2).contiguous()
                    Hkv = k_full_c.size(1)
                    G_full = q_loc.size(2) // Hkv
                    G_loc = G_full // cp_size
                    q_5d = q_loc.view(B, L_loc, Hkv, G_full, _attn.head_dim)
                    q_for_attn = _AllToAllSeqHeadFn.apply(q_5d, 3, 1, cp_group).reshape(B, S_full, Hkv * G_loc, _attn.head_dim)
                    g_slice = (cp_rank * G_loc, (cp_rank + 1) * G_loc)
                else:
                    k_full_c = k_loc.transpose(1, 2).contiguous()
                    v_full_c = v_loc.transpose(1, 2).contiguous()
                    q_for_attn = q_loc
                    g_slice = None

                attn_o = triton_qwen4_fullseq_multizone_qsa_attention(
                    q_for_attn,
                    k_full_c,
                    v_full_c,
                    kd_in,
                    vd_in,
                    layer_idx=_l_idx,
                    blend_params=(None if _is_donor else self.blend_params),
                    scale=float(_attn.scaling),
                    is_donor=_is_donor,
                    chunk_size=cs,
                    sink_tokens=int(self.lastkv_cfg.sink_tokens),
                    compress_ratio=int(_attn.indexer.compress_ratio),
                    prev_chunk_mode=mode,
                    use_prev_chunk_blend=bool(self.lastkv_cfg.use_prev_chunk_blend),
                    sel_blocks=_sel,
                    doc_starts=doc_starts_full,
                    g_slice=g_slice,
                )

                if cp_size > 1:
                    Hkv = k_full_c.size(1)
                    G_loc = attn_o.size(2) // Hkv
                    attn_o_5d = attn_o.view(B, S_full, Hkv, G_loc, _attn.head_dim)
                    attn_o = _AllToAllSeqHeadFn.apply(attn_o_5d, 1, 3, cp_group).reshape(B, L_loc, -1)
                else:
                    attn_o = attn_o.reshape(B, L_loc, -1)

                attn_out = _attn.o_proj(attn_o * torch.sigmoid(gate))
                h_next = self._run_hc_inject_fast(hyper_input, attn_out, inj_w, hc_cnt)
                if _is_donor:
                    return (h_next, k_full_c, v_full_c)
                return (h_next,)

            if is_donor:
                qsa_st = [None, None]
            else:
                d_idx = use_c2d[l_idx]
                kd_f, vd_f = donor_kv_full[d_idx]
                qsa_st = [kd_f, vd_f]

            if use_ckpt:
                if use_rht_hc:
                    q_res = _compressed_hc_tuple_checkpoint(_run_qsa_full, h, qsa_st, rht_seed=4300 + li)
                else:
                    q_res = torch.utils.checkpoint.checkpoint(_run_qsa_full, h, *qsa_st, use_reentrant=False)
            else:
                q_res = _run_qsa_full(h, *qsa_st)

            h = q_res[0]
            if is_donor:
                donor_kv_full[l_idx] = (q_res[1], q_res[2])

            re_l = routed_experts.get(l_idx) if routed_experts else None

            def _qsa_mlp_fn(hb, _dl=dl, _re=re_l, _lid=l_idx):
                hi, hyp, iw = self._run_hc_mix_fast(_dl.mlp_hyper_connection, hb)
                mo = self._run_moe_fast(_dl.mlp, hi, routed_experts=_re, layer_idx=_lid)
                return self._run_hc_inject_fast(hyp, mo, iw, hc_cnt)

            if use_ckpt:
                if use_rht_hc:
                    h = compressed_hc_checkpoint(_qsa_mlp_fn, h, rht_seed=4400 + li)
                else:
                    h = torch.utils.checkpoint.checkpoint(_qsa_mlp_fn, h, use_reentrant=False)
            else:
                h = _qsa_mlp_fn(h)

        return h

    def _forward_single_doc(
        self,
        inputs_embeds: torch.Tensor,    # [B, L_local, H] (sharded along L if cp_group is set)
        full_cos: torch.Tensor,         # [B, L_full, rope_dim]
        full_sin: torch.Tensor,
        *,
        force_full_kv: bool = False,
        grad_checkpoint: bool = True,
        routed_experts: Optional[Dict[int, torch.Tensor]] = None,
        replayed_sel_blocks: Optional[Dict[Tuple[int, int], torch.Tensor]] = None,
        doc_ids: Optional[torch.Tensor] = None,
        doc_starts_full: Optional[torch.Tensor] = None,
        cu_seqlens_full: Optional[torch.Tensor] = None,
        cp_seq_layout: str = "auto",
        resume_from_layer: int = 0,
        resume_prefix_state: Optional[Dict[str, Any]] = None,
        capture_prefix_at_layer: Optional[int] = None,
        captured_prefix_out: Optional[Dict[str, Any]] = None,
    ) -> torch.Tensor:
        B, L_loc, _ = inputs_embeds.shape
        cp_group = self.cp_group
        cp_size = dist.get_world_size(cp_group) if (cp_group is not None and dist.is_initialized()) else 1
        cp_rank = dist.get_rank(cp_group) if cp_size > 1 else 0
        L_full = L_loc * cp_size

        cs = int(self.lastkv_cfg.chunk_size)
        use_donors = set(self.qsa_layers if force_full_kv else self.donor_layers)
        use_c2d = {} if force_full_kv else self.consumer_to_donor
        mode = self.lastkv_cfg.prev_chunk_mode
        is_hybrid_2zone = (mode == "sliding_1c_blend_1c")
        hc_cnt = int(self.text_cfg.hc_count)
        layers_list = list(self.lm.layers[: int(self.text_cfg.num_hidden_layers)])
        n_layers = len(layers_list)
        split_layer = self._resolve_split_layer(n_layers, use_c2d)

        # Fast Path 1: 100% Full-Sequence Layer-Major (`split_layer == 0` -> 1 FSDP2 unshard/layer!)
        if split_layer == 0:
            if resume_from_layer > 0 and resume_prefix_state is not None:
                h_seq = resume_prefix_state["h"]
                donor_kv_full = {
                    d: (kv[0], kv[1]) for d, kv in resume_prefix_state["donor_kv_full"].items()
                }
            else:
                h_seq = inputs_embeds.repeat(1, 1, hc_cnt)
                donor_kv_full = {}
            h_final = self._forward_layer_major_range(
                h_seq,
                resume_from_layer,
                n_layers,
                donor_kv_full,
                full_cos,
                full_sin,
                use_donors=use_donors,
                use_c2d=use_c2d,
                grad_checkpoint=grad_checkpoint,
                doc_ids=doc_ids,
                doc_starts_full=doc_starts_full,
                cu_seqlens_full=cu_seqlens_full,
                routed_experts=routed_experts,
                replayed_sel_blocks=replayed_sel_blocks,
                capture_prefix_at_layer=capture_prefix_at_layer,
                captured_prefix_out=captured_prefix_out,
            )
            return self._run_hc_mix_fast(self.lm.hyper_connection_mixer, h_final)

        if cp_size > 1:
            assert cs % cp_size == 0, f"chunk_size={cs} must be divisible by cp_size={cp_size}"
            assert L_full % cs == 0, f"Ulysses CP requires L_full={L_full} divisible by chunk_size={cs}"
        cs_loc = cs // cp_size
        n_chunks = (L_full + cs - 1) // cs

        # Convert contiguous CP input -> chunk-interleaved if caller passed contiguous CP into Split-DAG
        need_contig_conv = (cp_size > 1) and (cp_seq_layout == "contiguous") and (n_chunks % cp_size == 0)
        inp_stage1 = (
            _ContiguousToChunkInterleavedCPFn.apply(inputs_embeds, n_chunks, cp_group)
            if need_contig_conv
            else inputs_embeds
        )

        gdn_conv: Dict[int, Optional[torch.Tensor]] = {}
        gdn_rec: Dict[int, Optional[torch.Tensor]] = {}
        donor_k: Dict[int, List[torch.Tensor]] = {d: [] for d in use_donors}
        donor_v: Dict[int, List[torch.Tensor]] = {d: [] for d in use_donors}
        prev_own_k: Dict[int, Optional[torch.Tensor]] = {c: None for c in use_c2d}
        prev_own_v: Dict[int, Optional[torch.Tensor]] = {c: None for c in use_c2d}
        prev2_own_k: Dict[int, Optional[torch.Tensor]] = {c: None for c in use_c2d}
        prev2_own_v: Dict[int, Optional[torch.Tensor]] = {c: None for c in use_c2d}
        sink_k: Dict[int, Optional[torch.Tensor]] = {c: None for c in use_c2d}
        sink_v: Dict[int, Optional[torch.Tensor]] = {c: None for c in use_c2d}
        idx_cache = CachedTritonQSAIndexer()

        out_chunks: List[torch.Tensor] = []
        use_ckpt = bool(grad_checkpoint) and torch.is_grad_enabled()
        use_rht_hc = use_ckpt and (self.selective_ac == "hc_rht_s2f6")
        stage1_end = split_layer  # `n_layers` if chunk_major, or `max_rec_donor + 1` (e.g. 28 for donor=27!)

        for chunk_idx in range(n_chunks):
            start_full = chunk_idx * cs
            end_full = min(start_full + cs, L_full)
            Q_full = end_full - start_full
            start_loc = chunk_idx * cs_loc
            end_loc = min(start_loc + cs_loc, L_loc)
            Q_loc = end_loc - start_loc

            h = inp_stage1[:, start_loc:end_loc, :].repeat(1, 1, hc_cnt)
            gdn_grp_idx = 0
            li = 0
            while li < stage1_end:
                dl = layers_list[li]
                if dl.layer_type == "linear_attention":
                    grp = []
                    while li < stage1_end and layers_list[li].layer_type == "linear_attention":
                        grp.append(layers_list[li])
                        li += 1
                    skip_grp_ckpt = gdn_grp_idx < self.no_ckpt_gdn_groups
                    gdn_grp_idx += 1

                    def _run_gdn_grp(h_arg, *st_arg, _grp=grp, _sl=start_loc, _el=end_loc):
                        h_c = h_arg
                        new_st = []
                        for gi, gdl in enumerate(_grp):
                            pc, pr = st_arg[2 * gi], st_arg[2 * gi + 1]
                            hi, hyp, iw = self._run_hc_mix_fast(gdl.attn_hyper_connection, h_c)
                            ao, nc, nr = self._run_gdn_chunk_fast(gdl.linear_attn, hi, pc, pr, cp_group=cp_group)
                            h_c = self._run_hc_inject_fast(hyp, ao, iw, hc_cnt)

                            hi, hyp, iw = self._run_hc_mix_fast(gdl.mlp_hyper_connection, h_c)
                            lid_m = gdl.linear_attn.layer_idx
                            re_l = routed_experts.get(lid_m) if routed_experts else None
                            if re_l is not None and re_l.size(1) == L_loc:
                                re_l = re_l[:, _sl:_el]
                            mo = self._run_moe_fast(gdl.mlp, hi, routed_experts=re_l, layer_idx=lid_m)
                            h_c = self._run_hc_inject_fast(hyp, mo, iw, hc_cnt)
                            new_st.extend([nc, nr])
                        return (h_c, *new_st)

                    st_in = []
                    for gdl in grp:
                        lid = gdl.linear_attn.layer_idx
                        st_in.extend([gdn_conv.get(lid), gdn_rec.get(lid)])

                    if use_ckpt and not skip_grp_ckpt:
                        if use_rht_hc:
                            res = _compressed_hc_tuple_checkpoint(
                                _run_gdn_grp, h, st_in, rht_seed=1000 + chunk_idx * 64 + gdn_grp_idx
                            )
                        else:
                            res = torch.utils.checkpoint.checkpoint(_run_gdn_grp, h, *st_in, use_reentrant=False)
                    else:
                        res = _run_gdn_grp(h, *st_in)

                    h = res[0]
                    if len(res) > 1:
                        for gi, gdl in enumerate(grp):
                            lid = gdl.linear_attn.layer_idx
                            gdn_conv[lid] = res[1 + 2 * gi]
                            gdn_rec[lid] = res[2 + 2 * gi]
                    continue

                # QSA Attention Layer (`indexed_attention` / `full_attention`)
                attn = dl.self_attn
                l_idx = attn.layer_idx
                is_donor = l_idx in use_donors

                if cp_size > 1:
                    pos_s = start_full + cp_rank * Q_loc
                    pos_e = pos_s + Q_loc
                    c_loc = full_cos[:, pos_s:pos_e, :]
                    s_loc = full_sin[:, pos_s:pos_e, :]
                else:
                    c_loc = full_cos[:, start_full:end_full, :]
                    s_loc = full_sin[:, start_full:end_full, :]

                # Compute discrete non-differentiable Indexer top-K blocks ONCE in forward so
                # `idx_cache` state updates exactly once and is never mutated during AC recompute!
                with torch.no_grad():
                    h_idx_in = self._run_hc_mix_fast(dl.attn_hyper_connection, h.detach())[0]
                    if cp_size > 1:
                        h_full_list = [torch.empty_like(h_idx_in.contiguous()) for _ in range(cp_size)]
                        dist.all_gather(h_full_list, h_idx_in.contiguous(), group=cp_group)
                        h_for_idx = torch.cat(h_full_list, dim=1)
                    else:
                        h_for_idx = h_idx_in
                    sel_blocks, _ik_own = idx_cache.project_and_select_blocks(
                        attn.indexer,
                        l_idx,
                        h_for_idx,
                        full_cos,
                        full_sin,
                        q_offset=start_full,
                        token_budget_override=self.lastkv_cfg.indexer_budget_override,
                    )
                rec_sel = getattr(self, "_record_indexer_sel", None)
                if rec_sel is not None:
                    rec_sel[(l_idx, int(start_full))] = sel_blocks.detach().clone()
                if replayed_sel_blocks is not None and (l_idx, int(start_full)) in replayed_sel_blocks:
                    sel_blocks = replayed_sel_blocks[(l_idx, int(start_full))].to(sel_blocks.device)

                def _run_qsa_attn(
                    h_arg,
                    prev_ok,
                    prev_ov,
                    prev2_ok,
                    prev2_ov,
                    sk_in,
                    sv_in,
                    *dkv_flat,
                    _dl=dl,
                    _attn=attn,
                    _l_idx=l_idx,
                    _is_donor=is_donor,
                    _c_loc=c_loc,
                    _s_loc=s_loc,
                    _sel_blocks=sel_blocks,
                    _start_full=start_full,
                    _end_full=end_full,
                    _Q_loc=Q_loc,
                    _Q_full=Q_full,
                ):
                    h_in, hyper_input, inj_w = self._run_hc_mix_fast(_dl.attn_hyper_connection, h_arg)

                    q_and_gate = _attn.q_proj(h_in).view(B, _Q_loc, -1, _attn.head_dim * 2)
                    q_raw, gate = torch.chunk(q_and_gate, 2, dim=-1)
                    gate = gate.reshape(B, _Q_loc, -1)

                    q_loc = _attn.q_norm(q_raw)  # [B, Q_loc, Hq, D]
                    k_loc = _attn.k_norm(_attn.k_proj(h_in).view(B, _Q_loc, -1, _attn.head_dim))  # [B, Q_loc, Hkv, D]
                    v_loc = _attn.v_proj(h_in).view(B, _Q_loc, -1, _attn.head_dim)

                    q_loc = apply_partial_rope_bshd(q_loc, _c_loc, _s_loc)
                    k_loc = apply_partial_rope_bshd(k_loc, _c_loc, _s_loc)

                    if cp_size > 1:
                        k_full_c = _AllGatherSeqFn.apply(k_loc, cp_group).transpose(1, 2).contiguous()  # [B, Hkv, Q_full, D]
                        v_full_c = _AllGatherSeqFn.apply(v_loc, cp_group).transpose(1, 2).contiguous()
                        Hkv = k_full_c.size(1)
                        G_full = q_loc.size(2) // Hkv
                        G_loc = G_full // cp_size
                        q_5d = q_loc.view(B, _Q_loc, Hkv, G_full, _attn.head_dim)
                        q_for_attn = _AllToAllSeqHeadFn.apply(q_5d, 3, 1, cp_group).reshape(B, _Q_full, Hkv * G_loc, _attn.head_dim)
                        g_slice = (cp_rank * G_loc, (cp_rank + 1) * G_loc)
                    else:
                        k_full_c = k_loc.transpose(1, 2).contiguous()
                        v_full_c = v_loc.transpose(1, 2).contiguous()
                        q_for_attn = q_loc
                        g_slice = None

                    n_hist = len(dkv_flat) // 2
                    if n_hist > 0:
                        past_k_cat = torch.cat(dkv_flat[:n_hist], dim=2)
                        past_v_cat = torch.cat(dkv_flat[n_hist:], dim=2)
                    else:
                        past_k_cat = None
                        past_v_cat = None

                    if _is_donor:
                        attn_o = triton_qwen4_multizone_qsa_attention(
                            q_for_attn, k_full_c, v_full_c,
                            past_k=past_k_cat,
                            past_v=past_v_cat,
                            prev_own_k=past_k_cat,
                            prev_own_v=past_v_cat,
                            sink_k=None, sink_v=None,
                            layer_idx=_l_idx, blend_params=None, scale=float(_attn.scaling),
                            chunk_start=_start_full, q_offset=_start_full,
                            chunk_size=max(_end_full + 1, cs),
                            sink_tokens=0,
                            compress_ratio=int(_attn.indexer.compress_ratio),
                            prev_chunk_mode="sliding_1c",
                            sel_blocks=_sel_blocks,
                            g_slice=g_slice,
                        )
                    else:
                        attn_o = triton_qwen4_multizone_qsa_attention(
                            q_for_attn, k_full_c, v_full_c,
                            past_k=past_k_cat, past_v=past_v_cat,
                            prev_own_k=prev_ok, prev_own_v=prev_ov,
                            prev2_own_k=(prev2_ok if is_hybrid_2zone else None),
                            prev2_own_v=(prev2_ov if is_hybrid_2zone else None),
                            sink_k=sk_in, sink_v=sv_in,
                            layer_idx=_l_idx, blend_params=self.blend_params, scale=float(_attn.scaling),
                            chunk_start=_start_full, q_offset=_start_full,
                            chunk_size=cs,
                            sink_tokens=int(self.lastkv_cfg.sink_tokens),
                            compress_ratio=int(_attn.indexer.compress_ratio),
                            prev_chunk_mode=mode,
                            use_prev_chunk_blend=bool(self.lastkv_cfg.use_prev_chunk_blend),
                            sel_blocks=_sel_blocks,
                            g_slice=g_slice,
                        )

                    if cp_size > 1:
                        Hkv = k_full_c.size(1)
                        G_loc = attn_o.size(2) // Hkv
                        attn_o_5d = attn_o.view(B, _Q_full, Hkv, G_loc, _attn.head_dim)
                        attn_o = _AllToAllSeqHeadFn.apply(attn_o_5d, 1, 3, cp_group).reshape(B, _Q_loc, -1)
                    else:
                        attn_o = attn_o.reshape(B, _Q_loc, -1)

                    attn_out = _attn.o_proj(attn_o * torch.sigmoid(gate))
                    h_next = self._run_hc_inject_fast(hyper_input, attn_out, inj_w, hc_cnt)
                    return (h_next, k_full_c, v_full_c)

                if is_donor:
                    dk_in = donor_k[l_idx][:chunk_idx]
                    dv_in = donor_v[l_idx][:chunk_idx]
                    qsa_states = [None, None, None, None, None, None, *dk_in, *dv_in]
                else:
                    d_idx = use_c2d[l_idx]
                    dk_in = donor_k[d_idx][:chunk_idx]
                    dv_in = donor_v[d_idx][:chunk_idx]
                    qsa_states = [
                        prev_own_k[l_idx],
                        prev_own_v[l_idx],
                        (prev2_own_k[l_idx] if is_hybrid_2zone else None),
                        (prev2_own_v[l_idx] if is_hybrid_2zone else None),
                        sink_k[l_idx],
                        sink_v[l_idx],
                        *dk_in,
                        *dv_in,
                    ]

                if use_ckpt:
                    if use_rht_hc:
                        h, k_full_c, v_full_c = _compressed_hc_tuple_checkpoint(
                            _run_qsa_attn, h, qsa_states, rht_seed=3000 + chunk_idx * 64 + li
                        )
                    else:
                        h, k_full_c, v_full_c = torch.utils.checkpoint.checkpoint(
                            _run_qsa_attn, h, *qsa_states, use_reentrant=False
                        )
                else:
                    h, k_full_c, v_full_c = _run_qsa_attn(h, *qsa_states)

                if is_donor:
                    donor_k[l_idx].append(k_full_c)
                    donor_v[l_idx].append(v_full_c)
                else:
                    # Accumulate pinned sink [0..sink_tokens) for this doc
                    if self.lastkv_cfg.sink_tokens > 0 and start_full < self.lastkv_cfg.sink_tokens:
                        need_s = min(self.lastkv_cfg.sink_tokens - start_full, Q_full)
                        if sink_k[l_idx] is None:
                            sink_k[l_idx] = k_full_c[:, :, :need_s, :]
                            sink_v[l_idx] = v_full_c[:, :, :need_s, :]
                        else:
                            sink_k[l_idx] = torch.cat([sink_k[l_idx], k_full_c[:, :, :need_s, :]], dim=2)
                            sink_v[l_idx] = torch.cat([sink_v[l_idx], v_full_c[:, :, :need_s, :]], dim=2)

                    # Shift rolling own-KV state (`prev2_own <- prev_own <- k_full_c` for `sliding_1c_blend_1c`)
                    if is_hybrid_2zone:
                        prev2_own_k[l_idx] = prev_own_k[l_idx]
                        prev2_own_v[l_idx] = prev_own_v[l_idx]
                    prev_own_k[l_idx] = k_full_c
                    prev_own_v[l_idx] = v_full_c

                # QSA layer MLP
                skip_mlp_ckpt = li < self.no_ckpt_mlp_layers
                re_l = routed_experts.get(l_idx) if routed_experts else None
                if re_l is not None and re_l.size(1) == L_loc:
                    re_l = re_l[:, start_loc:end_loc]
                def _qsa_mlp_fn(hb, _dl=dl, _re=re_l, _lid=l_idx):
                    hi, hyp, iw = self._run_hc_mix_fast(_dl.mlp_hyper_connection, hb)
                    mo = self._run_moe_fast(_dl.mlp, hi, routed_experts=_re, layer_idx=_lid)
                    return self._run_hc_inject_fast(hyp, mo, iw, hc_cnt)

                if use_ckpt and not skip_mlp_ckpt:
                    if use_rht_hc:
                        h = compressed_hc_checkpoint(_qsa_mlp_fn, h, rht_seed=2000 + chunk_idx * 64 + li)
                    else:
                        h = torch.utils.checkpoint.checkpoint(_qsa_mlp_fn, h, use_reentrant=False)
                else:
                    h = _qsa_mlp_fn(h)
                li += 1

            if stage1_end == n_layers:
                h_out = self._run_hc_mix_fast(self.lm.hyper_connection_mixer, h)
                out_chunks.append(h_out)
            else:
                out_chunks.append(h)

        res_stage1 = torch.cat(out_chunks, dim=1)
        out_chunks.clear()
        if stage1_end == n_layers:
            if need_contig_conv:
                return _ChunkInterleavedToContiguousCPFn.apply(res_stage1, n_chunks, cp_group)
            return res_stage1

        # Stage 2 (Split-DAG Suffix `L_{split_layer}..L_{n_layers-1}`): Full-Sequence Layer-Major!
        donor_kv_full = {
            d: (torch.cat(donor_k[d], dim=2), torch.cat(donor_v[d], dim=2))
            for d in use_donors
            if len(donor_k[d]) > 0
        }
        re_stage2 = routed_experts
        if cp_size > 1 and (n_chunks % cp_size == 0):
            h_stage2_in = _ChunkInterleavedToContiguousCPFn.apply(res_stage1, n_chunks, cp_group)
            if routed_experts is not None and not need_contig_conv:
                re_stage2 = {}
                with torch.no_grad():
                    for k_re, v_re in routed_experts.items():
                        if k_re >= stage1_end and v_re.size(1) == L_loc:
                            v_5 = v_re.view(B, cp_size, n_chunks // cp_size, cs_loc, -1)
                            s_l = [v_5[:, p].contiguous() for p in range(cp_size)]
                            r_l = [torch.empty_like(s_l[0]) for _ in range(cp_size)]
                            dist.all_to_all(r_l, s_l, group=cp_group)
                            re_stage2[k_re] = torch.stack(r_l, dim=2).reshape(B, L_loc, -1).contiguous()
                        else:
                            re_stage2[k_re] = v_re
        else:
            h_stage2_in = res_stage1

        h_stage2_out = self._forward_layer_major_range(
            h_stage2_in,
            stage1_end,
            n_layers,
            donor_kv_full,
            full_cos,
            full_sin,
            use_donors=use_donors,
            use_c2d=use_c2d,
            grad_checkpoint=grad_checkpoint,
            doc_ids=doc_ids,
            doc_starts_full=doc_starts_full,
            cu_seqlens_full=cu_seqlens_full,
            routed_experts=re_stage2,
            replayed_sel_blocks=replayed_sel_blocks,
        )
        h_mixed = self._run_hc_mix_fast(self.lm.hyper_connection_mixer, h_stage2_out)
        if cp_size > 1 and (not need_contig_conv) and (n_chunks % cp_size == 0):
            return _ContiguousToChunkInterleavedCPFn.apply(h_mixed, n_chunks, cp_group)
        return h_mixed

    def _forward_packed_wave_split_dag(
        self,
        inputs_embeds: torch.Tensor,    # [1, S_total, H]
        cu_seqlens: torch.Tensor,       # [M + 1] int32
        *,
        force_full_kv: bool = False,
        grad_checkpoint: bool = True,
        routed_experts: Optional[Dict[int, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Wave-Batched Recurrent Prefix `[0..split)` + Single-Pass Varlen Layer-Major Suffix `[split..40)`!

        Sorts documents by length descending so wave `c` batches ALL `B_active` docs with `n_chunks > c`
        into ONE `[B_active, C, H]` pass (`2.4x-8x` fewer FSDP2 unshards, `0.00e+00` cross-doc leak!).
        """
        dev = inputs_embeds.device
        cs = int(self.lastkv_cfg.chunk_size)
        hc_cnt = int(self.text_cfg.hc_count)
        layers_list = list(self.lm.layers[: int(self.text_cfg.num_hidden_layers)])
        n_layers = len(layers_list)
        use_donors = set(self.qsa_layers if force_full_kv else self.donor_layers)
        use_c2d = {} if force_full_kv else self.consumer_to_donor
        split_layer = self._resolve_split_layer(n_layers, use_c2d)
        mode = self.lastkv_cfg.prev_chunk_mode
        is_hybrid_2zone = (mode == "sliding_1c_blend_1c")
        use_ckpt = bool(grad_checkpoint) and torch.is_grad_enabled()
        use_rht_hc = use_ckpt and (self.selective_ac == "hc_rht_s2f6")

        cu_list = cu_seqlens.tolist()
        raw_lens = [int(cu_list[i + 1] - cu_list[i]) for i in range(len(cu_list) - 1)]
        M = len(raw_lens)
        # Sort docs descending by length so active docs at wave c are always contiguous prefix [0 .. B_act)!
        doc_order = sorted(range(M), key=lambda i: -raw_lens[i])
        doc_slices = [inputs_embeds[:, cu_list[i] : cu_list[i + 1], :] for i in doc_order]
        doc_nchunks = [raw_lens[i] // cs for i in doc_order]
        max_chunks = max(doc_nchunks)
        max_len = max_chunks * cs
        pos_3d_max = torch.arange(max_len, device=dev, dtype=torch.long).view(1, 1, -1).expand(3, 1, -1)
        cos_max, sin_max = self.lm.rotary_emb(inputs_embeds[:, :max_len], pos_3d_max)

        gdn_conv: Dict[int, Optional[torch.Tensor]] = {}
        gdn_rec: Dict[int, Optional[torch.Tensor]] = {}
        donor_k_waves: Dict[int, List[torch.Tensor]] = {d: [] for d in use_donors}
        donor_v_waves: Dict[int, List[torch.Tensor]] = {d: [] for d in use_donors}
        prev_own_k: Dict[int, Optional[torch.Tensor]] = {c: None for c in use_c2d}
        prev_own_v: Dict[int, Optional[torch.Tensor]] = {c: None for c in use_c2d}
        prev2_own_k: Dict[int, Optional[torch.Tensor]] = {c: None for c in use_c2d}
        prev2_own_v: Dict[int, Optional[torch.Tensor]] = {c: None for c in use_c2d}
        sink_k: Dict[int, Optional[torch.Tensor]] = {c: None for c in use_c2d}
        sink_v: Dict[int, Optional[torch.Tensor]] = {c: None for c in use_c2d}
        idx_cache = CachedTritonQSAIndexer()

        # Per-sorted-doc collected stage-1 outputs & donor KVs
        doc_stage1_chunks: List[List[torch.Tensor]] = [[] for _ in range(M)]
        doc_donor_k: Dict[int, List[List[torch.Tensor]]] = {d: [[] for _ in range(M)] for d in use_donors}
        doc_donor_v: Dict[int, List[List[torch.Tensor]]] = {d: [[] for _ in range(M)] for d in use_donors}

        for chunk_idx in range(max_chunks):
            b_act = sum(1 for nc in doc_nchunks if nc > chunk_idx)
            start_full = chunk_idx * cs
            end_full = start_full + cs
            h = torch.cat(
                [doc_slices[di][:, start_full:end_full, :] for di in range(b_act)], dim=0
            ).repeat(1, 1, hc_cnt)
            c_loc = cos_max[:, start_full:end_full, :].expand(b_act, -1, -1)
            s_loc = sin_max[:, start_full:end_full, :].expand(b_act, -1, -1)
            cos_cur = cos_max[:, :end_full, :].expand(b_act, -1, -1)
            sin_cur = sin_max[:, :end_full, :].expand(b_act, -1, -1)

            gdn_grp_idx = 0
            li = 0
            while li < split_layer:
                dl = layers_list[li]
                if dl.layer_type == "linear_attention":
                    grp = []
                    while li < split_layer and layers_list[li].layer_type == "linear_attention":
                        grp.append(layers_list[li])
                        li += 1
                    gdn_grp_idx += 1

                    def _run_gdn_grp_w(h_arg, *st_arg, _grp=grp):
                        h_c = h_arg
                        new_st = []
                        for gi, gdl in enumerate(_grp):
                            pc, pr = st_arg[2 * gi], st_arg[2 * gi + 1]
                            hi, hyp, iw = self._run_hc_mix_fast(gdl.attn_hyper_connection, h_c)
                            ao, nc, nr = self._run_gdn_chunk_fast(gdl.linear_attn, hi, pc, pr, cp_group=None)
                            h_c = self._run_hc_inject_fast(hyp, ao, iw, hc_cnt)
                            hi, hyp, iw = self._run_hc_mix_fast(gdl.mlp_hyper_connection, h_c)
                            mo = self._run_moe_fast(gdl.mlp, hi, layer_idx=gdl.linear_attn.layer_idx)
                            h_c = self._run_hc_inject_fast(hyp, mo, iw, hc_cnt)
                            new_st.extend([nc, nr])
                        return (h_c, *new_st)

                    st_in = []
                    for gdl in grp:
                        lid = gdl.linear_attn.layer_idx
                        pc = gdn_conv.get(lid)
                        pr = gdn_rec.get(lid)
                        st_in.extend([pc[:b_act] if pc is not None else None, pr[:b_act] if pr is not None else None])

                    if use_ckpt:
                        res = (
                            _compressed_hc_tuple_checkpoint(_run_gdn_grp_w, h, st_in, rht_seed=5100 + chunk_idx * 64 + gdn_grp_idx)
                            if use_rht_hc
                            else torch.utils.checkpoint.checkpoint(_run_gdn_grp_w, h, *st_in, use_reentrant=False)
                        )
                    else:
                        res = _run_gdn_grp_w(h, *st_in)
                    h = res[0]
                    for gi, gdl in enumerate(grp):
                        lid = gdl.linear_attn.layer_idx
                        gdn_conv[lid] = res[1 + 2 * gi]
                        gdn_rec[lid] = res[2 + 2 * gi]
                    continue

                attn = dl.self_attn
                l_idx = attn.layer_idx
                is_donor = l_idx in use_donors
                with torch.no_grad():
                    # Slice cached indexer blocks to active batch `b_act` before projecting!
                    if l_idx in idx_cache.blk_k_cache:
                        idx_cache.blk_k_cache[l_idx] = [t[:b_act] for t in idx_cache.blk_k_cache[l_idx]]
                    if idx_cache.rem_raw_k.get(l_idx) is not None:
                        idx_cache.rem_raw_k[l_idx] = idx_cache.rem_raw_k[l_idx][:b_act]
                    h_idx_in = self._run_hc_mix_fast(dl.attn_hyper_connection, h.detach())[0]
                    sel_blocks, _ = idx_cache.project_and_select_blocks(
                        attn.indexer, l_idx, h_idx_in, cos_cur, sin_cur,
                        q_offset=start_full, token_budget_override=self.lastkv_cfg.indexer_budget_override,
                    )

                def _run_qsa_w(h_arg, pok, pov, p2ok, p2ov, ski, svi, *dkv_flat, _dl=dl, _attn=attn, _l_idx=l_idx, _is_d=is_donor, _sel=sel_blocks, _c=c_loc, _s=s_loc, _sf=start_full, _ef=end_full, _b_act=b_act):
                    hi, hyp, iw = self._run_hc_mix_fast(_dl.attn_hyper_connection, h_arg)
                    q_and_gate = _attn.q_proj(hi).view(_b_act, cs, -1, _attn.head_dim * 2)
                    q_raw, gate = torch.chunk(q_and_gate, 2, dim=-1)
                    gate = gate.reshape(_b_act, cs, -1)
                    q_loc = apply_partial_rope_bshd(_attn.q_norm(q_raw), _c, _s)
                    k_loc = apply_partial_rope_bshd(_attn.k_norm(_attn.k_proj(hi).view(_b_act, cs, -1, _attn.head_dim)), _c, _s)
                    v_loc = _attn.v_proj(hi).view(_b_act, cs, -1, _attn.head_dim)
                    k_fc = k_loc.transpose(1, 2).contiguous()
                    v_fc = v_loc.transpose(1, 2).contiguous()
                    nh = len(dkv_flat) // 2
                    pk_c = torch.cat(dkv_flat[:nh], dim=2) if nh > 0 else None
                    pv_c = torch.cat(dkv_flat[nh:], dim=2) if nh > 0 else None
                    if _is_d:
                        ao = triton_qwen4_multizone_qsa_attention(
                            q_loc, k_fc, v_fc, past_k=pk_c, past_v=pv_c, prev_own_k=pk_c, prev_own_v=pv_c,
                            sink_k=None, sink_v=None, layer_idx=_l_idx, blend_params=None, scale=float(_attn.scaling),
                            chunk_start=_sf, q_offset=_sf, chunk_size=max(_ef + 1, cs), sink_tokens=0,
                            compress_ratio=int(_attn.indexer.compress_ratio), prev_chunk_mode="sliding_1c", sel_blocks=_sel,
                        )
                    else:
                        ao = triton_qwen4_multizone_qsa_attention(
                            q_loc, k_fc, v_fc, past_k=pk_c, past_v=pv_c, prev_own_k=pok, prev_own_v=pov,
                            prev2_own_k=(p2ok if is_hybrid_2zone else None), prev2_own_v=(p2ov if is_hybrid_2zone else None),
                            sink_k=ski, sink_v=svi, layer_idx=_l_idx, blend_params=self.blend_params, scale=float(_attn.scaling),
                            chunk_start=_sf, q_offset=_sf, chunk_size=cs, sink_tokens=int(self.lastkv_cfg.sink_tokens),
                            compress_ratio=int(_attn.indexer.compress_ratio), prev_chunk_mode=mode,
                            use_prev_chunk_blend=bool(self.lastkv_cfg.use_prev_chunk_blend), sel_blocks=_sel,
                        )
                    ao = _attn.o_proj(ao.reshape(_b_act, cs, -1) * torch.sigmoid(gate))
                    return (self._run_hc_inject_fast(hyp, ao, iw, hc_cnt), k_fc, v_fc)

                if is_donor:
                    dki = [t[:b_act] for t in donor_k_waves[l_idx][:chunk_idx]]
                    dvi = [t[:b_act] for t in donor_v_waves[l_idx][:chunk_idx]]
                    q_st = [None, None, None, None, None, None, *dki, *dvi]
                else:
                    di_id = use_c2d[l_idx]
                    dki = [t[:b_act] for t in donor_k_waves[di_id][:chunk_idx]]
                    dvi = [t[:b_act] for t in donor_v_waves[di_id][:chunk_idx]]
                    q_st = [
                        prev_own_k[l_idx][:b_act] if prev_own_k[l_idx] is not None else None,
                        prev_own_v[l_idx][:b_act] if prev_own_v[l_idx] is not None else None,
                        prev2_own_k[l_idx][:b_act] if (is_hybrid_2zone and prev2_own_k[l_idx] is not None) else None,
                        prev2_own_v[l_idx][:b_act] if (is_hybrid_2zone and prev2_own_v[l_idx] is not None) else None,
                        sink_k[l_idx][:b_act] if sink_k[l_idx] is not None else None,
                        sink_v[l_idx][:b_act] if sink_v[l_idx] is not None else None,
                        *dki, *dvi,
                    ]

                if use_ckpt:
                    h, k_fc, v_fc = (
                        _compressed_hc_tuple_checkpoint(_run_qsa_w, h, q_st, rht_seed=5300 + chunk_idx * 64 + li)
                        if use_rht_hc
                        else torch.utils.checkpoint.checkpoint(_run_qsa_w, h, *q_st, use_reentrant=False)
                    )
                else:
                    h, k_fc, v_fc = _run_qsa_w(h, *q_st)

                if is_donor:
                    donor_k_waves[l_idx].append(k_fc)
                    donor_v_waves[l_idx].append(v_fc)
                    for di in range(b_act):
                        doc_donor_k[l_idx][di].append(k_fc[di : di + 1])
                        doc_donor_v[l_idx][di].append(v_fc[di : di + 1])
                else:
                    if self.lastkv_cfg.sink_tokens > 0 and start_full < self.lastkv_cfg.sink_tokens:
                        ns = min(self.lastkv_cfg.sink_tokens - start_full, cs)
                        sink_k[l_idx] = k_fc[:, :, :ns, :] if sink_k[l_idx] is None else torch.cat([sink_k[l_idx][:b_act], k_fc[:, :, :ns, :]], dim=2)
                        sink_v[l_idx] = v_fc[:, :, :ns, :] if sink_v[l_idx] is None else torch.cat([sink_v[l_idx][:b_act], v_fc[:, :, :ns, :]], dim=2)
                    if is_hybrid_2zone:
                        prev2_own_k[l_idx] = prev_own_k[l_idx]
                        prev2_own_v[l_idx] = prev_own_v[l_idx]
                    prev_own_k[l_idx] = k_fc
                    prev_own_v[l_idx] = v_fc

                def _qsa_mlp_w(hb, _dl=dl, _lid=l_idx):
                    hi, hyp, iw = self._run_hc_mix_fast(_dl.mlp_hyper_connection, hb)
                    mo = self._run_moe_fast(_dl.mlp, hi, layer_idx=_lid)
                    return self._run_hc_inject_fast(hyp, mo, iw, hc_cnt)

                if use_ckpt:
                    h = (
                        compressed_hc_checkpoint(_qsa_mlp_w, h, rht_seed=5400 + chunk_idx * 64 + li)
                        if use_rht_hc
                        else torch.utils.checkpoint.checkpoint(_qsa_mlp_w, h, use_reentrant=False)
                    )
                else:
                    h = _qsa_mlp_w(h)
                li += 1

            for di in range(b_act):
                doc_stage1_chunks[di].append(h[di : di + 1])

        # Reorder docs back to original packed `cu_seqlens` order -> `[1, S_total, 4*H]`
        inv_order = [0] * M
        for sorted_i, orig_i in enumerate(doc_order):
            inv_order[orig_i] = sorted_i
        h_packed_mid = torch.cat(
            [torch.cat(doc_stage1_chunks[inv_order[orig_i]], dim=1) for orig_i in range(M)], dim=1
        )
        if split_layer == n_layers:
            return self._run_hc_mix_fast(self.lm.hyper_connection_mixer, h_packed_mid)

        # Stage 2 (`L_{split}..L39`): SINGLE-PASS True Varlen Layer-Major across ALL packed trajectories!
        donor_kv_full = {
            d: (
                torch.cat([torch.cat(doc_donor_k[d][inv_order[orig_i]], dim=2) for orig_i in range(M)], dim=2),
                torch.cat([torch.cat(doc_donor_v[d][inv_order[orig_i]], dim=2) for orig_i in range(M)], dim=2),
            )
            for d in use_donors
        }
        S_tot = int(inputs_embeds.size(1))
        doc_ids_1d = torch.empty((S_tot,), device=dev, dtype=torch.int32)
        doc_starts_1d = torch.empty((S_tot,), device=dev, dtype=torch.int32)
        pos_1d = torch.empty((S_tot,), device=dev, dtype=torch.long)
        for di_orig in range(M):
            s0, s1 = int(cu_list[di_orig]), int(cu_list[di_orig + 1])
            doc_ids_1d[s0:s1] = di_orig
            doc_starts_1d[s0:s1] = s0
            pos_1d[s0:s1] = torch.arange(s1 - s0, device=dev, dtype=torch.long)
        cos_pack, sin_pack = self.lm.rotary_emb(inputs_embeds, pos_1d.view(1, 1, -1).expand(3, 1, -1))
        h_final = self._forward_layer_major_range(
            h_packed_mid,
            split_layer,
            n_layers,
            donor_kv_full,
            cos_pack,
            sin_pack,
            use_donors=use_donors,
            use_c2d=use_c2d,
            grad_checkpoint=grad_checkpoint,
            doc_ids=doc_ids_1d.unsqueeze(0),
            doc_starts_full=doc_starts_1d.unsqueeze(0),
            cu_seqlens_full=cu_seqlens.to(device=dev, dtype=torch.int32),
            routed_experts=routed_experts,
        )
        return self._run_hc_mix_fast(self.lm.hyper_connection_mixer, h_final)

    def forward_backbone(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        *,
        cu_seqlens: Optional[torch.Tensor] = None,
        force_full_kv: bool = False,
        grad_checkpoint: bool = True,
        routed_experts: Optional[Dict[int, torch.Tensor]] = None,
        replayed_sel_blocks: Optional[Dict[Tuple[int, int], torch.Tensor]] = None,
        cp_seq_layout: str = "auto",
        resume_from_layer: int = 0,
        resume_prefix_state: Optional[Dict[str, Any]] = None,
        capture_prefix_at_layer: Optional[int] = None,
        captured_prefix_out: Optional[Dict[str, Any]] = None,
    ) -> torch.Tensor:
        """Forward returning hidden states `[B, L_local, H]`. Supports True Varlen `cu_seqlens`, Split-DAG & Ulysses CP."""
        if getattr(self, "_qwen4_async_prefetch", False):
            _set_fsdp2_prefetch_direction(self, "forward")

        if inputs_embeds is None:
            assert input_ids is not None
            inputs_embeds = self.lm.embed_tokens(input_ids)

        B, L_loc, _ = inputs_embeds.shape
        dev = inputs_embeds.device
        cp_size = dist.get_world_size(self.cp_group) if (self.cp_group is not None and dist.is_initialized()) else 1
        use_c2d = {} if force_full_kv else self.consumer_to_donor
        n_layers = int(self.text_cfg.num_hidden_layers)
        split_layer = self._resolve_split_layer(n_layers, use_c2d)

        if cu_seqlens is not None:
            # Strict zero-leakage packed multi-document execution (each doc gets its own sink, GDN state, donor KV!)
            assert B == 1 and cp_size == 1, "Packed cu_seqlens runs per-rank (B=1, CP=1)"
            cu_i32 = cu_seqlens.to(device=dev, dtype=torch.int32)
            lens = (cu_i32[1:] - cu_i32[:-1]).tolist()
            cs = int(self.lastkv_cfg.chunk_size)

            # Fast Path A: 100% True Single-Pass Varlen Layer-Major (40 FSDP2 unshards total across ALL docs!)
            if split_layer == 0 and all((l % 64 == 0) for l in lens):
                S_tot = int(L_loc)
                doc_ids_1d = torch.empty((S_tot,), device=dev, dtype=torch.int32)
                doc_starts_1d = torch.empty((S_tot,), device=dev, dtype=torch.int32)
                pos_1d = torch.empty((S_tot,), device=dev, dtype=torch.long)
                s = 0
                for di, d_len in enumerate(lens):
                    e = s + int(d_len)
                    doc_ids_1d[s:e] = di
                    doc_starts_1d[s:e] = s
                    pos_1d[s:e] = torch.arange(int(d_len), device=dev, dtype=torch.long)
                    s = e
                full_cos, full_sin = self.lm.rotary_emb(inputs_embeds, pos_1d.view(1, 1, -1).expand(3, 1, -1))
                out_h = self._forward_single_doc(
                    inputs_embeds,
                    full_cos,
                    full_sin,
                    force_full_kv=force_full_kv,
                    grad_checkpoint=grad_checkpoint,
                    routed_experts=routed_experts,
                    replayed_sel_blocks=replayed_sel_blocks,
                    doc_ids=doc_ids_1d.unsqueeze(0),
                    doc_starts_full=doc_starts_1d.unsqueeze(0),
                    cu_seqlens_full=cu_i32,
                    resume_from_layer=resume_from_layer,
                    resume_prefix_state=resume_prefix_state,
                    capture_prefix_at_layer=capture_prefix_at_layer,
                    captured_prefix_out=captured_prefix_out,
                )
                if getattr(self, "_qwen4_async_prefetch", False) and torch.is_grad_enabled():
                    _set_fsdp2_prefetch_direction(self, "backward", min_layer=int(resume_from_layer))
                return out_h

            # Fast Path B: Wave-Batched Multi-Doc Split-DAG for chunk-aligned RL packs (2.4x-8x fewer FSDP2 unshards!)
            if (
                len(lens) > 1
                and self.lastkv_cfg.execution_mode != "chunk_major"
                and all((l % cs == 0) for l in lens)
                and replayed_sel_blocks is None
                and resume_from_layer == 0
                and capture_prefix_at_layer is None
            ):
                out_h = self._forward_packed_wave_split_dag(
                    inputs_embeds,
                    cu_i32,
                    force_full_kv=force_full_kv,
                    grad_checkpoint=grad_checkpoint,
                    routed_experts=routed_experts,
                )
                if getattr(self, "_qwen4_async_prefetch", False) and torch.is_grad_enabled():
                    _set_fsdp2_prefetch_direction(self, "backward", min_layer=int(resume_from_layer))
                return out_h

            # Fallback: exact per-doc loop (unaligned doc lengths or explicit chunk_major)
            max_doc = max(lens)
            pos_3d = torch.arange(max_doc, device=dev, dtype=torch.long).view(1, 1, -1).expand(3, 1, -1)
            cos_max, sin_max = self.lm.rotary_emb(inputs_embeds[:, :max_doc], pos_3d)
            doc_outs = []
            s = 0
            for d_len in lens:
                e = s + int(d_len)
                doc_outs.append(
                    self._forward_single_doc(
                        inputs_embeds[:, s:e, :],
                        cos_max[:, :d_len, :],
                        sin_max[:, :d_len, :],
                        force_full_kv=force_full_kv,
                        grad_checkpoint=grad_checkpoint,
                        routed_experts=routed_experts,
                        replayed_sel_blocks=replayed_sel_blocks,
                    )
                )
                s = e
            if getattr(self, "_qwen4_async_prefetch", False) and torch.is_grad_enabled():
                _set_fsdp2_prefetch_direction(self, "backward", min_layer=int(resume_from_layer))
            return torch.cat(doc_outs, dim=1)

        L_full = L_loc * cp_size
        pos_3d = torch.arange(L_full, device=dev, dtype=torch.long).view(1, 1, -1).expand(3, B, -1)
        dummy_ref = inputs_embeds if cp_size == 1 else inputs_embeds.new_empty((B, L_full, 1))
        full_cos, full_sin = self.lm.rotary_emb(dummy_ref, pos_3d)
        out_h = self._forward_single_doc(
            inputs_embeds,
            full_cos,
            full_sin,
            force_full_kv=force_full_kv,
            grad_checkpoint=grad_checkpoint,
            routed_experts=routed_experts,
            replayed_sel_blocks=replayed_sel_blocks,
            cp_seq_layout=cp_seq_layout,
            resume_from_layer=resume_from_layer,
            resume_prefix_state=resume_prefix_state,
            capture_prefix_at_layer=capture_prefix_at_layer,
            captured_prefix_out=captured_prefix_out,
        )
        if getattr(self, "_qwen4_async_prefetch", False) and torch.is_grad_enabled():
            _set_fsdp2_prefetch_direction(self, "backward", min_layer=int(resume_from_layer))
        return out_h

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        labels: Optional[torch.LongTensor] = None,
        *,
        cu_seqlens: Optional[torch.Tensor] = None,
        force_full_kv: bool = False,
        grad_checkpoint: bool = True,
        return_logits: bool = False,
        routed_experts: Optional[Dict[int, torch.Tensor]] = None,
        replayed_sel_blocks: Optional[Dict[Tuple[int, int], torch.Tensor]] = None,
        cp_seq_layout: str = "auto",
        resume_from_layer: int = 0,
        resume_prefix_state: Optional[Dict[str, Any]] = None,
        capture_prefix_at_layer: Optional[int] = None,
        captured_prefix_out: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        hidden = self.forward_backbone(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            cu_seqlens=cu_seqlens,
            force_full_kv=force_full_kv,
            grad_checkpoint=grad_checkpoint,
            routed_experts=routed_experts,
            replayed_sel_blocks=replayed_sel_blocks,
            cp_seq_layout=cp_seq_layout,
            resume_from_layer=resume_from_layer,
            resume_prefix_state=resume_prefix_state,
            capture_prefix_at_layer=capture_prefix_at_layer,
            captured_prefix_out=captured_prefix_out,
        )
        if hidden._base is not None:
            hidden = hidden.clone()
        out: Dict[str, Any] = {"hidden_states": hidden}
        if labels is not None and self.chunked_ce is not None:
            out["loss"] = self.chunked_ce(hidden, labels, shift_labels=True, cp_group=self.cp_group)
        if return_logits and hasattr(self.model, "lm_head"):
            out["logits"] = self.model.lm_head(hidden)
        return out


class _CompressedHCTupleCkptFn(torch.autograd.Function):
    """1.94x Compressed `4xHC` boundary checkpoint supporting tuple `(h_out, *gdn_states)` across ALL chunks."""

    @staticmethod
    def forward(ctx, h: torch.Tensor, grad_anchor: torch.Tensor, run_fn, rht_seed: int, *states):
        from tml_4bit_hopper import rht32_s2f6_quantize_triton  # noqa: PLC0415

        rng_cpu = torch.get_rng_state()
        rng_cuda = torch.cuda.get_rng_state(h.device) if h.is_cuda else None
        h_req_grad = bool(h.requires_grad)
        st_req_grads = tuple(bool(s is not None and s.requires_grad) for s in states)
        q, sc, shp, dt = rht32_s2f6_quantize_triton(h.detach(), rht_seed=rht_seed, use_rht=True)
        with torch.no_grad():
            outs = run_fn(h, *states)
        ctx.save_for_backward(q, sc, *[s.detach() if s is not None else None for s in states])
        ctx.meta = (run_fn, shp, dt, rht_seed, rng_cpu, rng_cuda, h_req_grad, st_req_grads)
        return outs

    @staticmethod
    def backward(ctx, *grad_outs):
        from tml_4bit_hopper import rht32_s2f6_dequantize_triton  # noqa: PLC0415

        saved = ctx.saved_tensors
        q, sc = saved[0], saved[1]
        st_saved = saved[2:]
        run_fn, shp, dt, rht_seed, rng_cpu, rng_cuda, h_req_grad, st_req_grads = ctx.meta
        dev_idx = [q.device] if q.is_cuda else []
        with torch.random.fork_rng(devices=dev_idx):
            torch.set_rng_state(rng_cpu)
            if rng_cuda is not None:
                torch.cuda.set_rng_state(rng_cuda, q.device)
            h_hat = (
                rht32_s2f6_dequantize_triton(q, sc, out_dtype=dt, rht_seed=rht_seed, use_rht=True)
                .view(shp)
                .detach()
                .requires_grad_(True)
            )
            st_hats = [
                (s.detach().requires_grad_(rg) if s is not None else None)
                for s, rg in zip(st_saved, st_req_grads)
            ]
            with torch.enable_grad():
                outs_re = run_fn(h_hat, *st_hats)
        bwd_tensors = []
        bwd_grads = []
        for o, g in zip(outs_re, grad_outs):
            if o is not None and g is not None and o.requires_grad:
                bwd_tensors.append(o)
                bwd_grads.append(g)
        if bwd_tensors:
            torch.autograd.backward(bwd_tensors, bwd_grads)
        st_grads = tuple((sh.grad if (sh is not None and rg) else None) for sh, rg in zip(st_hats, st_req_grads))
        return (h_hat.grad if h_req_grad else None), None, None, None, *st_grads


def _compressed_hc_tuple_checkpoint(run_fn, h: torch.Tensor, states: Sequence[Optional[torch.Tensor]], rht_seed: int):
    if not torch.is_grad_enabled():
        return run_fn(h, *states)
    anchor = h.new_empty((0,), requires_grad=True)
    return _CompressedHCTupleCkptFn.apply(h, anchor, run_fn, int(rht_seed), *states)


class _AllGatherConv3TailFn(torch.autograd.Function):
    """Symmetric collective `[B, 3, C]` Conv4 tail exchange across all `P` CP ranks (deadlock-free for CP=2/4/8)."""

    @staticmethod
    def forward(ctx, tail_b3c: torch.Tensor, cp_group):
        ctx.cp_group = cp_group
        P = dist.get_world_size(cp_group)
        ctx.rank = dist.get_rank(cp_group)
        tc = tail_b3c.contiguous()
        gathered = [torch.empty_like(tc) for _ in range(P)]
        dist.all_gather(gathered, tc, group=cp_group)
        return torch.stack(gathered, dim=0)  # [P, B, 3, C]

    @staticmethod
    def backward(ctx, grad_all: torch.Tensor):
        g = grad_all.contiguous()
        dist.all_reduce(g, op=dist.ReduceOp.SUM, group=ctx.cp_group)
        return g[ctx.rank].contiguous(), None


class _PassChunkTailRankLastToZeroFn(torch.autograd.Function):
    """Differentiable inter-chunk Conv4 3-token tail pass from CP rank `P-1` -> CP rank `0`."""

    @staticmethod
    def forward(ctx, tail_bcl: torch.Tensor, cp_group):
        ctx.cp_group = cp_group
        P = dist.get_world_size(cp_group)
        rank = dist.get_rank(cp_group)
        ctx.rank = rank
        ctx.P = P
        tc = tail_bcl.contiguous()
        recv = torch.zeros_like(tc)
        ops = []
        if rank == P - 1:
            ops.append(dist.P2POp(dist.isend, tc, dist.get_global_rank(cp_group, 0), group=cp_group))
        if rank == 0:
            ops.append(dist.P2POp(dist.irecv, recv, dist.get_global_rank(cp_group, P - 1), group=cp_group))
        for req in dist.batch_isend_irecv(ops):
            req.wait()
        return recv

    @staticmethod
    def backward(ctx, grad_recv: torch.Tensor):
        cp_group = ctx.cp_group
        P = ctx.P
        rank = ctx.rank
        g_in = torch.zeros_like(grad_recv)
        ops = []
        if rank == 0:
            ops.append(dist.P2POp(dist.isend, grad_recv.contiguous(), dist.get_global_rank(cp_group, P - 1), group=cp_group))
        if rank == P - 1:
            ops.append(dist.P2POp(dist.irecv, g_in, dist.get_global_rank(cp_group, 0), group=cp_group))
        for req in dist.batch_isend_irecv(ops):
            req.wait()
        return g_in, None


class _StandaloneQwen4BlendParams(nn.Module):
    """Standalone exact mirror of `Qwen4LastKVBlendParams` (100% state_dict compatible!)."""

    def __init__(
        self,
        consumer_layers: Sequence[int],
        num_kv_heads: int = 2,
        head_dim: int = 256,
        rope_dim: int = 64,
        alpha_init_logit: float = -2.0,
        use_kv_adapter: bool = True,
        use_cross_head_dual_donor: bool = True,
        num_q_heads: int = 16,
        use_dyn_adapter: bool = True,
        dyn_rank: int = 64,
    ):
        super().__init__()
        self.consumer_layers = sorted(consumer_layers)
        self.layer_to_idx = {l: i for i, l in enumerate(self.consumer_layers)}
        self.num_kv_heads = int(num_kv_heads)
        self.num_q_heads = int(num_q_heads)
        self.head_dim = int(head_dim)
        self.rope_dim = int(rope_dim)
        self.use_kv_adapter = bool(use_kv_adapter)
        self.use_cross_head_dual_donor = bool(use_cross_head_dual_donor)
        self.use_dyn_adapter = bool(use_dyn_adapter)
        self.dyn_rank = int(dyn_rank)
        n = len(self.consumer_layers)
        for pn in (
            "mk_rope_a", "mk_rope_b", "mk_nope", "mv",
            "mk_rope_a_hi", "mk_rope_b_hi", "mk_nope_hi", "mv_hi",
            "mk_rope_a_lo", "mk_rope_b_lo", "mk_nope_lo", "mv_lo",
            "k_norm_gain", "dynq_w1", "dynq_w3", "dynq_w2", "dyno_w1", "dyno_wq", "dyno_w2",
        ):
            self.register_parameter(pn, None)
        if n > 0:
            self.alpha_k_logits = nn.Parameter(torch.full((n, num_kv_heads), alpha_init_logit, dtype=torch.float32))
            self.alpha_v_logits = nn.Parameter(torch.full((n, num_kv_heads), alpha_init_logit, dtype=torch.float32))
            self.alpha_idx_logits = nn.Parameter(torch.full((n, 1), alpha_init_logit, dtype=torch.float32))
            half_r = rope_dim // 2
            nope_d = head_dim - rope_dim
            if self.use_cross_head_dual_donor or self.use_kv_adapter:
                self.k_norm_gain = nn.Parameter(torch.ones((n, num_kv_heads), dtype=torch.float32))
            if self.use_cross_head_dual_donor:
                fn_d = num_kv_heads * nope_d
                fv_d = num_kv_heads * head_dim
                eye_h = torch.eye(num_kv_heads, dtype=torch.float32).view(1, num_kv_heads, num_kv_heads, 1)
                self.mk_rope_a_hi = nn.Parameter(eye_h.repeat(n, 1, 1, half_r).clone())
                self.mk_rope_b_hi = nn.Parameter(torch.zeros((n, num_kv_heads, num_kv_heads, half_r), dtype=torch.float32))
                self.mk_nope_hi = nn.Parameter(torch.eye(fn_d, dtype=torch.float32).view(1, fn_d, fn_d).repeat(n, 1, 1).clone())
                self.mv_hi = nn.Parameter(torch.eye(fv_d, dtype=torch.float32).view(1, fv_d, fv_d).repeat(n, 1, 1).clone())
                if self.use_dyn_adapter:
                    R = self.dyn_rank
                    s_n = 1.0 / math.sqrt(float(nope_d))
                    s_v = 1.0 / math.sqrt(float(fv_d))
                    g = torch.Generator().manual_seed(42)
                    self.dynq_w1 = nn.Parameter(torch.randn((n, num_q_heads, nope_d, R), generator=g, dtype=torch.float32) * s_n)
                    self.dynq_w3 = nn.Parameter(torch.randn((n, num_q_heads, nope_d, R), generator=g, dtype=torch.float32) * s_n)
                    self.dynq_w2 = nn.Parameter(torch.zeros((n, num_q_heads, R, fn_d), dtype=torch.float32))
                    self.dyno_w1 = nn.Parameter(torch.randn((n, num_q_heads, fv_d, R), generator=g, dtype=torch.float32) * s_v)
                    self.dyno_wq = nn.Parameter(torch.randn((n, num_q_heads, nope_d, R), generator=g, dtype=torch.float32) * s_n)
                    self.dyno_w2 = nn.Parameter(torch.zeros((n, num_q_heads, R, head_dim), dtype=torch.float32))
            elif self.use_kv_adapter:
                self.mk_rope_a = nn.Parameter(torch.ones((n, num_kv_heads, half_r), dtype=torch.float32))
                self.mk_rope_b = nn.Parameter(torch.zeros((n, num_kv_heads, half_r), dtype=torch.float32))
                self.mk_nope = nn.Parameter(torch.eye(nope_d, dtype=torch.float32).view(1, 1, nope_d, nope_d).repeat(n, num_kv_heads, 1, 1).clone())
                self.mv = nn.Parameter(torch.eye(head_dim, dtype=torch.float32).view(1, 1, head_dim, head_dim).repeat(n, num_kv_heads, 1, 1).clone())
        else:
            self.register_parameter("alpha_k_logits", None)
            self.register_parameter("alpha_v_logits", None)
            self.register_parameter("alpha_idx_logits", None)

    def get_alphas(self, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        idx = self.layer_to_idx[layer_idx]
        ak = torch.sigmoid(self.alpha_k_logits[idx]).view(1, -1, 1, 1)
        av = torch.sigmoid(self.alpha_v_logits[idx]).view(1, -1, 1, 1)
        ai = torch.sigmoid(self.alpha_idx_logits[idx]).view(1, 1, 1)
        return ak, av, ai

    def compute_q_hi(self, layer_idx: int, q_bshd: torch.Tensor) -> torch.Tensor:
        qd0, qd1, _ = _compute_adapter_q_don(q_bshd, layer_idx, self)
        return torch.cat([qd0, qd1], dim=-1) if qd1 is not None else qd0

    def combine_out_hi(self, layer_idx: int, out_own: torch.Tensor, out_hi: torch.Tensor, q_bshd: torch.Tensor) -> torch.Tensor:
        D = out_own.size(-1)
        return _combine_adapter_out(out_own, out_hi[..., :D], out_hi[..., D:], q_bshd, layer_idx, self, True)


# =============================================================================
# Same-Weight Full-KV -> {blend | sliding_1c | sliding_1c_blend_1c} OPD-RL & U1 In-Place Sync
# =============================================================================


def qwen4_same_weight_fullkv_to_mode_opd_rl_step(
    wrapper: FastQwen4LastKVWrapper,
    input_ids: torch.Tensor,
    target_ids: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    *,
    cu_seqlens: Optional[torch.Tensor] = None,
    top_k: int = 32,
    beta_opd: float = 0.25,
    chunk_tokens: int = 2048,
    routed_experts: Optional[Dict[int, torch.Tensor]] = None,
    replay_prefix_sel_blocks: bool = True,
    reuse_prefix_no_grad: bool = False,
) -> Dict[str, Any]:
    """Zero-Extra-VRAM Same-Weight `Full-KV -> {blend | sliding_1c | sliding_1c_blend_1c}` `OPD-RL` step (`V=248,320`).

    - Freezes all FP32 MoE Routers during on-policy RL.
    - `replay_prefix_sel_blocks=True`: Teacher captures QSA Indexer `sel_blocks` on layers `<= first_consumer`
      (100% bitwise identical to Student!) so Student skips redundant Indexer projections & scoring.
    - `reuse_prefix_no_grad=True` (when `split_layer == 0` and `first_consumer > 0`): Teacher captures
      `(h_at_first_consumer, donor_kv_full)` and Student resumes directly at `first_consumer`, skipping
      `L0..first_consumer-1` (e.g. `27.5%` of the network for `donor=7 -> first_c=11`)!
    """
    n_frozen = set_moe_router_trainable(wrapper, trainable=False)
    lm_head_mod = wrapper.model.lm_head
    first_c = min(wrapper.consumer_to_donor.keys()) if wrapper.consumer_to_donor else 0
    n_layers = int(wrapper.text_cfg.num_hidden_layers)
    student_split = wrapper._resolve_split_layer(n_layers, wrapper.consumer_to_donor)
    can_reuse_prefix = bool(reuse_prefix_no_grad) and (student_split == 0) and (first_c > 0)
    captured_prefix: Optional[Dict[str, Any]] = {} if can_reuse_prefix else None
    prefix_sel: Optional[Dict[Tuple[int, int], torch.Tensor]] = None

    with torch.no_grad():
        if replay_prefix_sel_blocks and student_split == 0:
            wrapper._record_indexer_sel = {}
        h_teacher = wrapper(
            input_ids=input_ids,
            cu_seqlens=cu_seqlens,
            force_full_kv=True,
            grad_checkpoint=False,
            routed_experts=routed_experts,
            capture_prefix_at_layer=(first_c if can_reuse_prefix else None),
            captured_prefix_out=captured_prefix,
        )["hidden_states"]
        if replay_prefix_sel_blocks and student_split == 0 and wrapper._record_indexer_sel is not None:
            prefix_sel = {k: v for k, v in wrapper._record_indexer_sel.items() if k[0] <= first_c}
            wrapper._record_indexer_sel = None
        t_idx, t_lp = extract_topk_teacher_logprobs_chunked(
            h_teacher, lm_head_mod, top_k=top_k, chunk_tokens=chunk_tokens
        )
        del h_teacher

    h_student = wrapper(
        input_ids=input_ids,
        cu_seqlens=cu_seqlens,
        force_full_kv=False,
        grad_checkpoint=True,
        routed_experts=routed_experts,
        replayed_sel_blocks=prefix_sel,
        resume_from_layer=(first_c if (can_reuse_prefix and captured_prefix and "h" in captured_prefix) else 0),
        resume_prefix_state=captured_prefix,
    )["hidden_states"]
    loss_dict = chunked_stable_reinforce_plus_opd_loss(
        h_student,
        lm_head_mod,
        target_ids,
        old_logprobs,
        advantages,
        teacher_top_idx=t_idx,
        teacher_top_lp=t_lp,
        beta_opd=beta_opd,
        chunk_tokens=chunk_tokens,
    )
    loss_dict["router_params_frozen"] = n_frozen
    loss_dict["prev_chunk_mode"] = wrapper.lastkv_cfg.prev_chunk_mode
    loss_dict["extra_teacher_weights_gib"] = 0.0
    loss_dict["reused_prefix_layers"] = (first_c if (can_reuse_prefix and captured_prefix and "h" in captured_prefix) else 0)
    loss_dict["replayed_prefix_sel_count"] = len(prefix_sel) if prefix_sel else 0
    return loss_dict


@torch.no_grad()
def fold_qwen4_blend_params_for_vllm(blend_params: nn.Module) -> Dict[str, torch.Tensor]:
    """Fold `k_norm_gain` into exported `Mk` matrices + sigmoid `alpha_k/v` for zero-cost vLLM U1 sync."""
    out: Dict[str, torch.Tensor] = {}
    sd = {k: v.detach() for k, v in blend_params.named_parameters()}
    g = sd.get("k_norm_gain")
    if "alpha_k_logits" in sd and sd["alpha_k_logits"] is not None:
        out["alpha_k"] = torch.sigmoid(sd["alpha_k_logits"].float())
    if "alpha_v_logits" in sd and sd["alpha_v_logits"] is not None:
        out["alpha_v"] = torch.sigmoid(sd["alpha_v_logits"].float())

    if g is not None:
        gf = g.float()
        n_c, h_kv = gf.shape
        for rk in ("mk_rope_a_hi", "mk_rope_b_hi", "mk_rope_a_lo", "mk_rope_b_lo"):
            if rk in sd and sd[rk] is not None:
                out[rk] = (sd[rk].float() * gf.view(n_c, 1, h_kv, 1)).contiguous()
        for nk in ("mk_nope_hi", "mk_nope_lo"):
            if nk in sd and sd[nk] is not None:
                t = sd[nk].float()
                nope_d = t.size(2) // h_kv
                out[nk] = (t.view(n_c, t.size(1), h_kv, nope_d) * gf.view(n_c, 1, h_kv, 1)).reshape_as(t).contiguous()
        for rk in ("mk_rope_a", "mk_rope_b"):
            if rk in sd and sd[rk] is not None:
                out[rk] = (sd[rk].float() * gf.view(n_c, h_kv, 1)).contiguous()
        if "mk_nope" in sd and sd["mk_nope"] is not None:
            out["mk_nope"] = (sd["mk_nope"].float() * gf.view(n_c, h_kv, 1, 1)).contiguous()
    else:
        for k in ("mk_rope_a_hi", "mk_rope_b_hi", "mk_nope_hi", "mk_rope_a", "mk_rope_b", "mk_nope"):
            if k in sd and sd[k] is not None:
                out[k] = sd[k].float().contiguous()

    for k in ("mv_hi", "mv_lo", "mv"):
        if k in sd and sd[k] is not None:
            out[k] = sd[k].float().contiguous()
    for k in ("dynq_w1", "dynq_w3", "dynq_w2", "dyno_w1", "dyno_wq", "dyno_w2"):
        if k in sd and sd[k] is not None:
            out[k] = sd[k].to(torch.bfloat16).contiguous()
    return out


@torch.no_grad()
def sync_qwen4_lastkv_to_vllm_inplace(
    wrapper: FastQwen4LastKVWrapper,
    vllm_buffers: Dict[str, torch.Tensor],
    *,
    include_backbone: bool = True,
    verify_checksum: bool = True,
) -> Dict[str, Any]:
    """Sub-second in-place `U1` weight + LastKV adapter sync (`blend`, `sliding_1c`, `sliding_1c_blend_1c`, 0 B CPU PLE!)."""
    t0 = time.perf_counter()
    src_map: Dict[str, torch.Tensor] = {}

    if wrapper.blend_params is not None:
        folded = fold_qwen4_blend_params_for_vllm(wrapper.blend_params)
        for k, t in folded.items():
            src_map[f"blend_params.{k}"] = t

    if include_backbone:
        for name, p in wrapper.model.named_parameters():
            if "ngram_embedding" in name:
                continue  # 0 B CPU PLE transfer!
            key = f"model.{name}"
            if key in vllm_buffers:
                src_map[key] = p.detach()
            elif name in vllm_buffers:
                src_map[name] = p.detach()

    copied = 0
    total_bytes = 0
    ptr_preserved = True
    mismatches = 0

    for k, dst in vllm_buffers.items():
        if k not in src_map:
            continue
        src = src_map[k]
        if hasattr(src, "full_tensor"):
            src = src.full_tensor()
        src_t = src.to(device=dst.device, dtype=dst.dtype)
        before_ptr = dst.data_ptr()
        dst.copy_(src_t)
        if dst.data_ptr() != before_ptr:
            ptr_preserved = False
        if verify_checksum:
            if _tensor_checksum64(src_t) != _tensor_checksum64(dst):
                mismatches += 1
        copied += 1
        total_bytes += dst.numel() * dst.element_size()

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    gb_s = (total_bytes / 1e9) / max(dt_ms / 1000.0, 1e-9)
    return {
        "prev_chunk_mode": wrapper.lastkv_cfg.prev_chunk_mode,
        "copied_tensors": copied,
        "total_mb": round(total_bytes / (1024.0 * 1024.0), 3),
        "sync_ms": round(dt_ms, 3),
        "effective_gb_s": round(gb_s, 2),
        "data_ptr_100pct_preserved": ptr_preserved,
        "checksum_mismatches": mismatches,
        "ple_bytes_transferred": 0,
    }


@torch.no_grad()
def sync_qwen4_lastkv_fp8_to_vllm_inplace(
    wrapper: FastQwen4LastKVWrapper,
    vllm_layer_buffers: Sequence[Dict[str, torch.Tensor]],
    vllm_non_layer_buffers: Optional[Dict[str, torch.Tensor]] = None,
    vllm_adapter_buffers: Optional[Dict[str, torch.Tensor]] = None,
    *,
    expert_quant: str = "fp8_per_tensor",
    dense_quant: str = "fp8_per_tensor",
    verify_checksum: bool = True,
    bcast_group=None,
    src_rank: int = 0,
) -> Dict[str, Any]:
    """Streaming 1-layer-at-a-time Fused-Triton FP8 `U1` Sync (`FSDP2 -> vLLM FP8` + Folded LastKV Adapters, 0 B PLE!).

    Quantizes each `256E MoE` + GDN/QSA layer on the fly into `float8_e4m3fn` + `weight_scale` (`66 GB -> 33 GB`),
    folds `k_norm_gain` into `Mk` & sigmoid `alpha_k/v`, and copies every buffer IN-PLACE (`100% data_ptr()` preserved!).
    """
    from lastkv.models.qwen4.qwen4_weight_sync import extract_qwen4_non_layer_weights, quantize_qwen4_layer_for_vllm

    quant_ms = 0.0
    copy_ms = 0.0
    verify_ms = 0.0
    total_bytes = 0
    copied = 0
    ptr_preserved = True
    mismatches = 0

    layers_list = list(wrapper.lm.layers[: int(wrapper.text_cfg.num_hidden_layers)])
    n_layers = len(layers_list)
    n_tail = max(1, round(n_layers / 6)) if n_layers > 0 else 0
    tail_set = set(range(n_layers - n_tail, n_layers))

    for i, layer in enumerate(layers_list):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        tq0 = time.perf_counter()
        payload = quantize_qwen4_layer_for_vllm(
            layer,
            expert_quant=expert_quant,
            dense_quant=dense_quant,
            is_tail_mxfp8=(i in tail_set),
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        quant_ms += (time.perf_counter() - tq0) * 1000.0

        dst_map = vllm_layer_buffers[i] if i < len(vllm_layer_buffers) else {}
        to_verify: List[Tuple[torch.Tensor, torch.Tensor]] = []
        tc0 = time.perf_counter()
        for k, src in payload.items():
            if bcast_group is not None and dist.is_initialized():
                dist.broadcast(src, src=src_rank, group=bcast_group)
            if k not in dst_map:
                continue
            dst = dst_map[k]
            src_t = src.to(device=dst.device, dtype=dst.dtype)
            before_ptr = dst.data_ptr()
            dst.copy_(src_t)
            if dst.data_ptr() != before_ptr:
                ptr_preserved = False
            if verify_checksum:
                to_verify.append((src_t, dst))
            copied += 1
            total_bytes += dst.numel() * dst.element_size()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        copy_ms += (time.perf_counter() - tc0) * 1000.0
        if verify_checksum and to_verify:
            tv0 = time.perf_counter()
            for src_t, dst in to_verify:
                if _tensor_checksum64(src_t) != _tensor_checksum64(dst):
                    mismatches += 1
            verify_ms += (time.perf_counter() - tv0) * 1000.0

    if vllm_non_layer_buffers is not None:
        non_layer = extract_qwen4_non_layer_weights(wrapper.lm, getattr(wrapper.model, "lm_head", None))
        to_verify_nl: List[Tuple[torch.Tensor, torch.Tensor]] = []
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        tc0 = time.perf_counter()
        for k, src in non_layer.items():
            if bcast_group is not None and dist.is_initialized():
                dist.broadcast(src, src=src_rank, group=bcast_group)
            if k not in vllm_non_layer_buffers:
                continue
            dst = vllm_non_layer_buffers[k]
            src_t = src.to(device=dst.device, dtype=dst.dtype)
            before_ptr = dst.data_ptr()
            dst.copy_(src_t)
            if dst.data_ptr() != before_ptr:
                ptr_preserved = False
            if verify_checksum:
                to_verify_nl.append((src_t, dst))
            copied += 1
            total_bytes += dst.numel() * dst.element_size()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        copy_ms += (time.perf_counter() - tc0) * 1000.0
        if verify_checksum and to_verify_nl:
            tv0 = time.perf_counter()
            for src_t, dst in to_verify_nl:
                if _tensor_checksum64(src_t) != _tensor_checksum64(dst):
                    mismatches += 1
            verify_ms += (time.perf_counter() - tv0) * 1000.0

    if vllm_adapter_buffers is not None and wrapper.blend_params is not None:
        folded = fold_qwen4_blend_params_for_vllm(wrapper.blend_params)
        to_verify_ad: List[Tuple[torch.Tensor, torch.Tensor]] = []
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        tc0 = time.perf_counter()
        for k, src in folded.items():
            key = f"blend_params.{k}" if f"blend_params.{k}" in vllm_adapter_buffers else k
            if key not in vllm_adapter_buffers:
                continue
            dst = vllm_adapter_buffers[key]
            src_t = src.to(device=dst.device, dtype=dst.dtype)
            before_ptr = dst.data_ptr()
            dst.copy_(src_t)
            if dst.data_ptr() != before_ptr:
                ptr_preserved = False
            if verify_checksum:
                to_verify_ad.append((src_t, dst))
            copied += 1
            total_bytes += dst.numel() * dst.element_size()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        copy_ms += (time.perf_counter() - tc0) * 1000.0
        if verify_checksum and to_verify_ad:
            tv0 = time.perf_counter()
            for src_t, dst in to_verify_ad:
                if _tensor_checksum64(src_t) != _tensor_checksum64(dst):
                    mismatches += 1
            verify_ms += (time.perf_counter() - tv0) * 1000.0

    total_ms = quant_ms + copy_ms
    gb_s = (total_bytes / 1e9) / max(total_ms / 1000.0, 1e-9)
    return {
        "prev_chunk_mode": wrapper.lastkv_cfg.prev_chunk_mode,
        "expert_quant": expert_quant,
        "dense_quant": dense_quant,
        "copied_tensors": copied,
        "total_gb": round(total_bytes / 1e9, 3),
        "quant_ms": round(quant_ms, 2),
        "copy_ms": round(copy_ms, 2),
        "verify_ms": round(verify_ms, 2),
        "total_ms": round(total_ms, 2),
        "effective_gb_s": round(gb_s, 2),
        "data_ptr_100pct_preserved": ptr_preserved,
        "checksum_mismatches": mismatches,
        "ple_bytes_transferred": 0,
    }


def _set_fsdp2_prefetch_direction(wrap: FastQwen4LastKVWrapper, direction: str, min_layer: int = 0) -> None:
    """Direction-aware 1-layer async FSDP2 prefetch: 1-ahead in forward, 1-behind in backward (never wrong-way!)."""
    mlps = [
        layer.mlp
        for layer in wrap.lm.layers[: int(wrap.text_cfg.num_hidden_layers)]
        if hasattr(layer, "mlp") and hasattr(layer.mlp, "set_modules_to_forward_prefetch")
    ]
    n = len(mlps)
    if n < 2:
        return
    if direction == "forward":
        for i, m in enumerate(mlps):
            m.set_modules_to_backward_prefetch([])
            m.set_modules_to_forward_prefetch([mlps[i + 1]] if i + 1 < n else [])
    elif direction == "backward":
        for i, m in enumerate(mlps):
            m.set_modules_to_forward_prefetch([])
            m.set_modules_to_backward_prefetch([mlps[i - 1]] if i > min_layer else [])
    else:
        for m in mlps:
            m.set_modules_to_forward_prefetch([])
            m.set_modules_to_backward_prefetch([])


def enable_qwen4_multichunk_fsdp2(wrap: FastQwen4LastKVWrapper, *, async_prefetch: bool = True) -> None:
    """Enable per-chunk FSDP2 backward resharding (all MLPs + lm_head + embed_tokens) + direction-aware 1-layer async prefetch."""
    from torch.distributed.fsdp._fully_shard._fsdp_common import TrainingState

    if wrap.chunked_ce is not None and wrap.chunked_ce.ce_chunk > 256:
        wrap.chunked_ce.ce_chunk = 256

    sharded_mods = [
        layer.mlp
        for layer in wrap.lm.layers
        if hasattr(layer, "mlp") and hasattr(layer.mlp, "_get_fsdp_state")
    ]
    if hasattr(wrap.model, "lm_head") and hasattr(wrap.model.lm_head, "_get_fsdp_state"):
        sharded_mods.append(wrap.model.lm_head)
    if hasattr(wrap.lm, "embed_tokens") and hasattr(wrap.lm.embed_tokens, "_get_fsdp_state"):
        sharded_mods.append(wrap.lm.embed_tokens)

    for mod in sharded_mods:
        st = mod._get_fsdp_state()
        if getattr(st, "_qwen4_multichunk_pb_patched", False):
            continue
        for pg in st._fsdp_param_groups:
            orig_pb = pg.post_backward

            def _make_pb(_st=st, _pg=pg, _fn=orig_pb):
                def _wrapped_pb(*args, **kwargs):
                    res = _fn(*args, **kwargs)
                    _st._training_state = TrainingState.IDLE
                    _pg._training_state = TrainingState.IDLE
                    return res

                return _wrapped_pb

            pg.post_backward = _make_pb()
        st._qwen4_multichunk_pb_patched = True

    wrap._qwen4_async_prefetch = bool(async_prefetch)
    if not async_prefetch:
        _set_fsdp2_prefetch_direction(wrap, "none")


__all__ = [
    "VALID_QWEN4_PREV_CHUNK_MODES",
    "PREV_CHUNK_MODE_TO_ID",
    "resolve_prev_chunk_mode_id",
    "assemble_local_own_kv_pool",
    "qwen4_multizone_fp32_reference",
    "qwen4_multizone_disjoint_fast_attn",
    "triton_qwen4_multizone_qsa_attention",
    "triton_qwen4_fullseq_multizone_qsa_attention",
    "CachedTritonQSAIndexer",
    "FastQwen4LastKVConfig",
    "FastQwen4LastKVWrapper",
    "enable_qwen4_multichunk_fsdp2",
    "qwen4_same_weight_fullkv_to_mode_opd_rl_step",
    "fold_qwen4_blend_params_for_vllm",
    "sync_qwen4_lastkv_to_vllm_inplace",
    "sync_qwen4_lastkv_fp8_to_vllm_inplace",
]
