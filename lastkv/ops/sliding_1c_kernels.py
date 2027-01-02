"""Core Hopper/Triton Kernels for `sliding_1c` Shift-Invariant 2-Zone 1-KV / LastKV.

Provides:
  1. Recompile-free multi-row tiled Triton 2-way LSE merge (fwd + analytical bwd, dynamic Q,
     optional fused sigmoid output gate) supporting both [B, Q, H, D] and packed [T, H, D].
  2. `sliding_2zone_attn_v2`: Exact 2-zone chunked `sliding_1c` attention saving ONLY ONE
     `(O_tot, LSE_tot)` for backward, with automatic dispatch across:
       (a) `flash_attn` native `_wrapped_flash_attn_forward/backward` (FA2/FA3, 1 call/zone),
       (b) `vllm.vllm_flash_attn` FA3 varlen (inference fast path when `flash_attn` absent),
       (c) Zero-dependency Hopper `FlexAttention` (analytical `BlockMask.from_kv_blocks`) +
           exact split-prefix/diag `aten._scaled_dot_product_flash_attention` (training fast path
           when `flash_attn` wheel is absent — avoids O(Q*KV) FP32 dense fallback OOM!),
       (d) Pure PyTorch FP32 SDPA reference fallback on CPU.
  3. `sliding_1c_fullseq_attn`: 1-shot full-sequence `sliding_1c` attention (`q[:C]` Zone 1 only,
     `q[C:]` Zone 1 SWA-C + Zone 2 shifted-causal `k_donor[:-C]`) with zero chunk loop.
  4. `sliding_1c_varlen_attn`: Zero-leakage packed multi-document / unpadded RL varlen `sliding_1c`
     attention (`cu_seqlens`) executing Zone 1 across all docs in 1 launch and Zone 2 across
     long docs (`L_m > C`) in 1 launch with `0.00e+00` cross-document leak.
  5. `chunked_linear_ce_and_logprobs`: Exact FP32 chunked cross-entropy & per-token logprobs
     without ever materializing `[B, S, V]` full-vocabulary logits.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:
    triton = None
    tl = None
    _TRITON_AVAILABLE = False

try:
    from flash_attn.flash_attn_interface import (
        _wrapped_flash_attn_backward,
        _wrapped_flash_attn_forward,
        _wrapped_flash_attn_varlen_backward,
        _wrapped_flash_attn_varlen_forward,
        flash_attn_func as _fa_func,
        flash_attn_varlen_func as _fa_varlen_func,
    )

    _FA_TRAIN_AVAILABLE = True
except Exception:
    _wrapped_flash_attn_forward = None
    _wrapped_flash_attn_backward = None
    _wrapped_flash_attn_varlen_forward = None
    _wrapped_flash_attn_varlen_backward = None
    _fa_func = None
    _fa_varlen_func = None
    _FA_TRAIN_AVAILABLE = False

try:
    from vllm.vllm_flash_attn.flash_attn_interface import (
        flash_attn_varlen_func as _vllm_fa_varlen_func,
    )

    _VLLM_FA_AVAILABLE = True
except Exception:
    _vllm_fa_varlen_func = None
    _VLLM_FA_AVAILABLE = False

try:
    from torch.nn.attention.flex_attention import (
        AuxRequest as _FlexAuxRequest,
        BlockMask as _FlexBlockMask,
        flex_attention as _raw_flex_attention,
    )

    _FLEX_AVAILABLE = True
except Exception:
    _FlexAuxRequest = None
    _FlexBlockMask = None
    _raw_flex_attention = None
    _FLEX_AVAILABLE = False


def _cuda_has_sm80(dev: torch.device) -> bool:
    """Return True iff ``dev`` is an Ampere+ (sm_80+) CUDA GPU supporting FlashAttention / FlexAttention."""
    if dev.type != "cuda" or not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(dev)
    return major >= 8


def _ensure_last_dim_contiguous(t: torch.Tensor) -> torch.Tensor:
    return t if t.stride(-1) == 1 else t.contiguous()


def _expand_kv_heads_bshd(
    num_q_heads: int, k: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    if k.size(2) != num_q_heads:
        groups = num_q_heads // k.size(2)
        k = k.repeat_interleave(groups, dim=2)
        v = v.repeat_interleave(groups, dim=2)
    return k, v


def _expand_kv_heads_bhsd(
    num_q_heads: int, k: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    if k.size(1) != num_q_heads:
        groups = num_q_heads // k.size(1)
        k = k.repeat_interleave(groups, dim=1)
        v = v.repeat_interleave(groups, dim=1)
    return k, v


# =============================================================================
# 1. Recompile-Free Multi-Row Tiled Triton 2-Way LSE Merge (Fwd + Analytical Bwd)
# =============================================================================

if _TRITON_AVAILABLE:

    @triton.jit(do_not_specialize=["B", "Q"])
    def _triton_merge_2way_bshd_tiled_fwd(
        O1_ptr,
        LSE1_ptr,
        O2_ptr,
        LSE2_ptr,
        Gate_ptr,
        Out_ptr,
        LSE_out_ptr,
        B,
        Q,
        H,
        stride_o1b,
        stride_o1q,
        stride_o1h,
        stride_o1d,
        stride_o2b,
        stride_o2q,
        stride_o2h,
        stride_o2d,
        stride_gb,
        stride_gq,
        stride_gh,
        stride_gd,
        stride_oob,
        stride_ooq,
        stride_ooh,
        stride_ood,
        stride_l1b,
        stride_l1h,
        stride_l1q,
        stride_l2b,
        stride_l2h,
        stride_l2q,
        stride_lob,
        stride_loh,
        stride_loq,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        HAS_GATE: tl.constexpr,
        GATE_IS_SCALAR: tl.constexpr,
    ):
        """Multi-row tiled 2-way online-softmax merge over [B, Q, H, D] with dynamic Q (0 recompiles!)."""
        q_blk = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        b = tl.program_id(2).to(tl.int64)

        qs = q_blk * BLOCK_Q + tl.arange(0, BLOCK_Q).to(tl.int64)
        mq = qs < Q
        ds = tl.arange(0, BLOCK_D).to(tl.int64)
        md = ds < D
        m2 = mq[:, None] & md[None, :]

        l1 = tl.load(LSE1_ptr + b * stride_l1b + h * stride_l1h + qs * stride_l1q, mask=mq, other=float("-inf")).to(
            tl.float32
        )
        l2 = tl.load(LSE2_ptr + b * stride_l2b + h * stride_l2h + qs * stride_l2q, mask=mq, other=float("-inf")).to(
            tl.float32
        )

        m = tl.maximum(l1, l2)
        m_fin = m > float("-inf")
        safe_m = tl.where(m_fin, m, 0.0)
        w1 = tl.where(l1 > float("-inf"), tl.exp(l1 - safe_m), 0.0)
        w2 = tl.where(l2 > float("-inf"), tl.exp(l2 - safe_m), 0.0)
        denom = w1 + w2
        lse_tot = tl.where(denom > 0.0, safe_m + tl.log(denom), float("-inf"))
        tl.store(LSE_out_ptr + b * stride_lob + h * stride_loh + qs * stride_loq, lse_tot, mask=mq)

        inv_d = tl.where(denom > 0.0, 1.0 / denom, 0.0)
        a1 = w1 * inv_d
        a2 = w2 * inv_d

        v1 = tl.load(
            O1_ptr + b * stride_o1b + qs[:, None] * stride_o1q + h * stride_o1h + ds[None, :] * stride_o1d,
            mask=m2,
            other=0.0,
        ).to(tl.float32)
        v2 = tl.load(
            O2_ptr + b * stride_o2b + qs[:, None] * stride_o2q + h * stride_o2h + ds[None, :] * stride_o2d,
            mask=m2,
            other=0.0,
        ).to(tl.float32)

        c1 = tl.where((w1 > 0.0)[:, None], a1[:, None] * v1, 0.0)
        c2 = tl.where((w2 > 0.0)[:, None], a2[:, None] * v2, 0.0)
        out = c1 + c2

        if HAS_GATE:
            if GATE_IS_SCALAR:
                g = tl.load(Gate_ptr + b * stride_gb + qs * stride_gq + h * stride_gh, mask=mq, other=0.0).to(
                    tl.float32
                )
                out = out * tl.sigmoid(g)[:, None]
            else:
                g = tl.load(
                    Gate_ptr + b * stride_gb + qs[:, None] * stride_gq + h * stride_gh + ds[None, :] * stride_gd,
                    mask=m2,
                    other=0.0,
                ).to(tl.float32)
                out = out * tl.sigmoid(g)

        tl.store(
            Out_ptr + b * stride_oob + qs[:, None] * stride_ooq + h * stride_ooh + ds[None, :] * stride_ood,
            out.to(Out_ptr.dtype.element_ty),
            mask=m2,
        )

    @triton.jit(do_not_specialize=["B", "Q"])
    def _triton_merge_2way_bshd_tiled_bwd(
        dOut_ptr,
        O1_ptr,
        LSE1_ptr,
        O2_ptr,
        LSE2_ptr,
        LSE_tot_ptr,
        dO1_ptr,
        dLSE1_ptr,
        dO2_ptr,
        dLSE2_ptr,
        B,
        Q,
        H,
        stride_dob,
        stride_doq,
        stride_doh,
        stride_dod,
        stride_o1b,
        stride_o1q,
        stride_o1h,
        stride_o1d,
        stride_o2b,
        stride_o2q,
        stride_o2h,
        stride_o2d,
        stride_l1b,
        stride_l1h,
        stride_l1q,
        stride_l2b,
        stride_l2h,
        stride_l2q,
        stride_ltb,
        stride_lth,
        stride_ltq,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_Q: tl.constexpr,
    ):
        """Exact analytical backward for 2-way LSE merge returning (dO1, dLSE1, dO2, dLSE2)."""
        q_blk = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        b = tl.program_id(2).to(tl.int64)

        qs = q_blk * BLOCK_Q + tl.arange(0, BLOCK_Q).to(tl.int64)
        mq = qs < Q
        ds = tl.arange(0, BLOCK_D).to(tl.int64)
        md = ds < D
        m2 = mq[:, None] & md[None, :]

        l1 = tl.load(LSE1_ptr + b * stride_l1b + h * stride_l1h + qs * stride_l1q, mask=mq, other=float("-inf")).to(
            tl.float32
        )
        l2 = tl.load(LSE2_ptr + b * stride_l2b + h * stride_l2h + qs * stride_l2q, mask=mq, other=float("-inf")).to(
            tl.float32
        )
        lt = tl.load(LSE_tot_ptr + b * stride_ltb + h * stride_lth + qs * stride_ltq, mask=mq, other=float("-inf")).to(
            tl.float32
        )

        fin_t = lt > float("-inf")
        safe_lt = tl.where(fin_t, lt, 0.0)
        a1 = tl.where((l1 > float("-inf")) & fin_t, tl.exp(l1 - safe_lt), 0.0)
        a2 = tl.where((l2 > float("-inf")) & fin_t, tl.exp(l2 - safe_lt), 0.0)

        g = tl.load(
            dOut_ptr + b * stride_dob + qs[:, None] * stride_doq + h * stride_doh + ds[None, :] * stride_dod,
            mask=m2,
            other=0.0,
        ).to(tl.float32)
        v1 = tl.load(
            O1_ptr + b * stride_o1b + qs[:, None] * stride_o1q + h * stride_o1h + ds[None, :] * stride_o1d,
            mask=m2,
            other=0.0,
        ).to(tl.float32)
        v2 = tl.load(
            O2_ptr + b * stride_o2b + qs[:, None] * stride_o2q + h * stride_o2h + ds[None, :] * stride_o2d,
            mask=m2,
            other=0.0,
        ).to(tl.float32)

        do1 = a1[:, None] * g
        do2 = a2[:, None] * g
        tl.store(
            dO1_ptr + b * stride_o1b + qs[:, None] * stride_o1q + h * stride_o1h + ds[None, :] * stride_o1d,
            do1.to(dO1_ptr.dtype.element_ty),
            mask=m2,
        )
        tl.store(
            dO2_ptr + b * stride_o2b + qs[:, None] * stride_o2q + h * stride_o2h + ds[None, :] * stride_o2d,
            do2.to(dO2_ptr.dtype.element_ty),
            mask=m2,
        )

        o_tot = a1[:, None] * v1 + a2[:, None] * v2
        dot1 = tl.sum(g * (v1 - o_tot), axis=1)
        dot2 = tl.sum(g * (v2 - o_tot), axis=1)
        dl1 = a1 * dot1
        dl2 = a2 * dot2
        tl.store(dLSE1_ptr + b * stride_l1b + h * stride_l1h + qs * stride_l1q, dl1, mask=mq)
        tl.store(dLSE2_ptr + b * stride_l2b + h * stride_l2h + qs * stride_l2q, dl2, mask=mq)


def merge_lse_2way_tiled(
    o1: torch.Tensor,
    lse1: torch.Tensor,
    o2: torch.Tensor,
    lse2: torch.Tensor,
    *,
    gate: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Recompile-free multi-row tiled 2-way LSE merge on [B, Q, H, D] + [B, H, Q] (inference / no_grad)."""
    B, Q, H, D = o1.shape
    if _TRITON_AVAILABLE and o1.is_cuda and not (
        o1.requires_grad or o2.requires_grad or lse1.requires_grad or lse2.requires_grad
        or (gate is not None and gate.requires_grad)
    ):
        o_out = torch.empty((B, Q, H, D), device=o1.device, dtype=o1.dtype)
        lse_out = torch.empty_like(lse1, dtype=torch.float32)
        if lse_out.size(-1) > Q:
            lse_out[..., Q:].zero_()
        BLOCK_D = triton.next_power_of_2(D)
        BLOCK_Q = 16
        has_gate = gate is not None
        gate_is_scalar = bool(has_gate and (gate.ndim == 3 or gate.size(-1) == 1))
        g_t = gate if has_gate else o1
        if has_gate and g_t.ndim == 3:
            g_t = g_t.unsqueeze(-1)
        grid = (triton.cdiv(Q, BLOCK_Q), H, B)
        _triton_merge_2way_bshd_tiled_fwd[grid](
            o1,
            lse1,
            o2,
            lse2,
            g_t,
            o_out,
            lse_out,
            B,
            Q,
            H,
            o1.stride(0),
            o1.stride(1),
            o1.stride(2),
            o1.stride(3),
            o2.stride(0),
            o2.stride(1),
            o2.stride(2),
            o2.stride(3),
            g_t.stride(0),
            g_t.stride(1),
            g_t.stride(2),
            g_t.stride(3),
            o_out.stride(0),
            o_out.stride(1),
            o_out.stride(2),
            o_out.stride(3),
            lse1.stride(0),
            lse1.stride(1),
            lse1.stride(2),
            lse2.stride(0),
            lse2.stride(1),
            lse2.stride(2),
            lse_out.stride(0),
            lse_out.stride(1),
            lse_out.stride(2),
            D=D,
            BLOCK_D=BLOCK_D,
            BLOCK_Q=BLOCK_Q,
            HAS_GATE=has_gate,
            GATE_IS_SCALAR=gate_is_scalar,
            num_warps=4 if BLOCK_D <= 128 else 8,
        )
        return o_out, lse_out

    # Differentiable PyTorch FP32 fallback
    l1 = lse1[..., :Q].float()
    l2 = lse2[..., :Q].float()
    m = torch.maximum(l1, l2)
    safe_m = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
    f1 = torch.isfinite(l1)
    f2 = torch.isfinite(l2)
    w1 = torch.where(f1, torch.exp(torch.where(f1, l1 - safe_m, torch.zeros_like(l1))), torch.zeros_like(l1))
    w2 = torch.where(f2, torch.exp(torch.where(f2, l2 - safe_m, torch.zeros_like(l2))), torch.zeros_like(l2))
    denom = w1 + w2
    safe_denom = torch.where(denom > 0, denom, torch.ones_like(denom))
    a1 = (w1 / safe_denom).transpose(1, 2).unsqueeze(-1)
    a2 = (w2 / safe_denom).transpose(1, 2).unsqueeze(-1)
    out = (
        torch.where((w1 > 0).transpose(1, 2).unsqueeze(-1), a1 * o1.float(), 0.0)
        + torch.where((w2 > 0).transpose(1, 2).unsqueeze(-1), a2 * o2.float(), 0.0)
    )
    if gate is not None:
        g = gate.float()
        if g.ndim == 3:
            g = g.unsqueeze(-1)
        out = out * torch.sigmoid(g)
    lse_q = torch.where(denom > 0, safe_m + torch.log(safe_denom), torch.full_like(safe_m, float("-inf")))
    if lse1.size(-1) > Q:
        lse_out = torch.zeros_like(lse1, dtype=torch.float32)
        lse_out[..., :Q] = lse_q
    else:
        lse_out = lse_q
    return out.to(o1.dtype), lse_out


class _DifferentiableMergeLSE2WayFn(torch.autograd.Function):
    """Differentiable Triton 2-way LSE merge (fwd + analytical bwd) for general dual-zone attention."""

    @staticmethod
    def forward(ctx, o1: torch.Tensor, lse1: torch.Tensor, o2: torch.Tensor, lse2: torch.Tensor):
        o1_c = o1.contiguous()
        o2_c = o2.contiguous()
        l1_c = lse1.float().contiguous()
        l2_c = lse2.float().contiguous()
        out, lse_tot = merge_lse_2way_tiled(o1_c.detach(), l1_c.detach(), o2_c.detach(), l2_c.detach())
        ctx.save_for_backward(o1_c, l1_c, o2_c, l2_c, lse_tot)
        return out, lse_tot

    @staticmethod
    def backward(ctx, dout: torch.Tensor, dlse_tot: Optional[torch.Tensor]):
        o1, l1, o2, l2, lse_tot = ctx.saved_tensors
        B, Q, H, D = o1.shape
        dout_c = dout.contiguous()
        if _TRITON_AVAILABLE and o1.is_cuda:
            do1 = torch.empty_like(o1)
            do2 = torch.empty_like(o2)
            dl1 = torch.empty_like(l1)
            dl2 = torch.empty_like(l2)
            BLOCK_D = triton.next_power_of_2(D)
            BLOCK_Q = 16
            grid = (triton.cdiv(Q, BLOCK_Q), H, B)
            _triton_merge_2way_bshd_tiled_bwd[grid](
                dout_c,
                o1,
                l1,
                o2,
                l2,
                lse_tot,
                do1,
                dl1,
                do2,
                dl2,
                B,
                Q,
                H,
                dout_c.stride(0),
                dout_c.stride(1),
                dout_c.stride(2),
                dout_c.stride(3),
                o1.stride(0),
                o1.stride(1),
                o1.stride(2),
                o1.stride(3),
                o2.stride(0),
                o2.stride(1),
                o2.stride(2),
                o2.stride(3),
                l1.stride(0),
                l1.stride(1),
                l1.stride(2),
                l2.stride(0),
                l2.stride(1),
                l2.stride(2),
                lse_tot.stride(0),
                lse_tot.stride(1),
                lse_tot.stride(2),
                D=D,
                BLOCK_D=BLOCK_D,
                BLOCK_Q=BLOCK_Q,
                num_warps=4 if BLOCK_D <= 128 else 8,
            )
            if dlse_tot is not None:
                fin_t = torch.isfinite(lse_tot[..., :Q])
                safe_lt = torch.where(fin_t, lse_tot[..., :Q], torch.zeros_like(lse_tot[..., :Q]))
                a1 = torch.where(torch.isfinite(l1[..., :Q]) & fin_t, torch.exp(l1[..., :Q] - safe_lt), 0.0)
                a2 = torch.where(torch.isfinite(l2[..., :Q]) & fin_t, torch.exp(l2[..., :Q] - safe_lt), 0.0)
                dl1[..., :Q].add_(a1 * dlse_tot[..., :Q].float())
                dl2[..., :Q].add_(a2 * dlse_tot[..., :Q].float())
            return do1, dl1, do2, dl2

        # CPU fallback
        fin_t = torch.isfinite(lse_tot[..., :Q])
        safe_lt = torch.where(fin_t, lse_tot[..., :Q], torch.zeros_like(lse_tot[..., :Q]))
        a1 = torch.where(torch.isfinite(l1[..., :Q]) & fin_t, torch.exp(l1[..., :Q] - safe_lt), 0.0)
        a2 = torch.where(torch.isfinite(l2[..., :Q]) & fin_t, torch.exp(l2[..., :Q] - safe_lt), 0.0)
        a1_e = a1.transpose(1, 2).unsqueeze(-1)
        a2_e = a2.transpose(1, 2).unsqueeze(-1)
        g = dout_c.float()
        o_tot = a1_e * o1.float() + a2_e * o2.float()
        do1 = (a1_e * g).to(o1.dtype)
        do2 = (a2_e * g).to(o2.dtype)
        dl1_q = a1 * (g * (o1.float() - o_tot)).sum(dim=-1).transpose(1, 2)
        dl2_q = a2 * (g * (o2.float() - o_tot)).sum(dim=-1).transpose(1, 2)
        if dlse_tot is not None:
            dl1_q = dl1_q + a1 * dlse_tot[..., :Q].float()
            dl2_q = dl2_q + a2 * dlse_tot[..., :Q].float()
        dl1 = torch.zeros_like(l1)
        dl2 = torch.zeros_like(l2)
        dl1[..., :Q] = dl1_q
        dl2[..., :Q] = dl2_q
        return do1, dl1, do2, dl2


def merge_lse_2way_tiled_diff(
    o1: torch.Tensor,
    lse1: torch.Tensor,
    o2: torch.Tensor,
    lse2: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable multi-row tiled 2-way LSE merge on [B, Q, H, D] + [B, H, Q]."""
    return _DifferentiableMergeLSE2WayFn.apply(o1, lse1, o2, lse2)


# =============================================================================
# 2. Zero-Dependency Hopper Analytical FlexAttention + Split-Flash Backends
#    (Active when `flash_attn` wheel is absent, e.g. PyTorch 2.14 + vLLM 0.35.0)
# =============================================================================

_FLEX_BS = 128
_FLEX_BM_CACHE: "OrderedDict[tuple, object]" = OrderedDict()
_FLEX_BM_MAX = 128
_FLEX_I32_QO: dict[tuple[int, torch.device], torch.Tensor] = {}
_FLEX_I32_WIN: dict[tuple[int, torch.device], torch.Tensor] = {}

if _FLEX_AVAILABLE:
    _compiled_flex_plain = torch.compile(_raw_flex_attention, dynamic=True)
else:
    _compiled_flex_plain = None


def _get_flex_i32(cache: dict, val: int, dev: torch.device) -> torch.Tensor:
    key = (int(val), dev)
    t = cache.get(key)
    if t is None:
        if len(cache) > 512:
            cache.clear()
        t = torch.tensor(int(val), dtype=torch.int32, device=dev)
        cache[key] = t
    return t


def _get_analytical_window_block_mask(
    q_len: int,
    kv_len: int,
    q_off: int,
    win: Optional[int],
    dev: torch.device,
):
    """Build exact FlexAttention BlockMask via BlockMask.from_kv_blocks (~0.05 ms, 0 Dynamo compile)."""
    key = (q_len, kv_len, q_off, win, dev)
    bm = _FLEX_BM_CACHE.get(key)
    if bm is not None:
        _FLEX_BM_CACHE.move_to_end(key)
        return bm

    BS = _FLEX_BS
    qb_n = (q_len + BS - 1) // BS
    kb_n = (kv_len + BS - 1) // BS
    win_int = int(win) if win is not None else 1_000_000_000

    qb = torch.arange(qb_n, device=dev, dtype=torch.int64)
    kb = torch.arange(kb_n, device=dev, dtype=torch.int64)
    q_min = q_off + qb * BS
    q_max = torch.minimum(q_min + (BS - 1), torch.tensor(q_off + q_len - 1, device=dev, dtype=torch.int64))
    k_min = kb * BS
    k_max = torch.minimum(k_min + (BS - 1), torch.tensor(kv_len - 1, device=dev, dtype=torch.int64))

    any_valid = ((q_max[:, None] >= k_min[None, :]) & ((q_min[:, None] - k_max[None, :]) < win_int))[None, None]
    all_valid = (
        (q_min[:, None] >= k_max[None, :])
        & ((q_max[:, None] - k_min[None, :]) < win_int)
        & ((qb * BS + BS <= q_len)[:, None])
        & ((kb * BS + BS <= kv_len)[None, :])
    )[None, None]
    partial_only = any_valid & (~all_valid)

    kv_num_blocks = partial_only.sum(dim=-1, dtype=torch.int32).contiguous()
    kv_indices = torch.argsort(partial_only.to(torch.int32), dim=-1, descending=True, stable=True).to(
        torch.int32
    ).contiguous()
    full_kv_num_blocks = all_valid.sum(dim=-1, dtype=torch.int32).contiguous()
    full_kv_indices = torch.argsort(all_valid.to(torch.int32), dim=-1, descending=True, stable=True).to(
        torch.int32
    ).contiguous()

    qo_t = _get_flex_i32(_FLEX_I32_QO, q_off, dev)
    wt_t = _get_flex_i32(_FLEX_I32_WIN, win_int, dev)

    def mask_mod(b, h, qi, ki):
        d = (qo_t + qi) - ki
        return (d >= 0) & (d < wt_t)

    bm = _FlexBlockMask.from_kv_blocks(
        kv_num_blocks=kv_num_blocks,
        kv_indices=kv_indices,
        full_kv_num_blocks=full_kv_num_blocks,
        full_kv_indices=full_kv_indices,
        BLOCK_SIZE=BS,
        mask_mod=mask_mod,
        seq_lengths=(q_len, kv_len),
        compute_q_blocks=True,
    )
    _FLEX_BM_CACHE[key] = bm
    while len(_FLEX_BM_CACHE) > _FLEX_BM_MAX:
        _FLEX_BM_CACHE.popitem(last=False)
    return bm


def _flex_attn_with_lse_bshd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    win: Optional[int],
    softmax_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable FlexAttention with analytical BlockMask returning (O [B, Q, H, D], LSE [B, H, Q])."""
    if _compiled_flex_plain is None or not _cuda_has_sm80(q.device):
        return _sdpa_single_with_lse_bshd(q, k, v, win, float(softmax_scale))
    q_len = q.size(1)
    kv_len = k.size(1)
    q_off = kv_len - q_len
    pad_q = (_FLEX_BS - (q_len % _FLEX_BS)) % _FLEX_BS
    pad_k = (_FLEX_BS - (kv_len % _FLEX_BS)) % _FLEX_BS

    qh = q.transpose(1, 2).contiguous()
    kh = k.transpose(1, 2).contiguous()
    vh = v.transpose(1, 2).contiguous()
    if pad_q:
        qh = F.pad(qh, (0, 0, 0, pad_q))
    if pad_k:
        kh = F.pad(kh, (0, 0, 0, pad_k))
        vh = F.pad(vh, (0, 0, 0, pad_k))

    bm = _get_analytical_window_block_mask(qh.size(2), kh.size(2), q_off, win, q.device)
    out, aux = _compiled_flex_plain(
        qh,
        kh,
        vh,
        score_mod=None,
        block_mask=bm,
        scale=float(softmax_scale),
        enable_gqa=(qh.size(1) != kh.size(1)),
        return_aux=_FlexAuxRequest(lse=True),
    )
    lse = aux.lse
    if pad_q:
        out = out[:, :, :q_len, :]
        lse = lse[:, :, :q_len]
    return out.transpose(1, 2).contiguous(), lse.float().contiguous()


class _AtenFlashAttnWithLSEFn(torch.autograd.Function):
    """Exact differentiable PyTorch aten._scaled_dot_product_flash_attention returning (O, LSE) with full d_lse!

    Used when `flash_attn` wheel is unavailable and `is_causal=False` OR square `Sq == Sk` (`is_causal=True`).
    Recovers 100% of `dL/d(lse)` via `O_fake = O - (d_lse / ||dO||^2) * dO` inside FA backward!
    """

    @staticmethod
    def forward(ctx, q_bhsd: torch.Tensor, k_bhsd: torch.Tensor, v_bhsd: torch.Tensor, is_causal: bool, scale: float):
        res = torch.ops.aten._scaled_dot_product_flash_attention(
            q_bhsd, k_bhsd, v_bhsd, 0.0, is_causal, False, scale=scale
        )
        out, lse = res[0], res[1]
        extra_t = [t for t in res[2:] if isinstance(t, torch.Tensor)]
        ctx.save_for_backward(q_bhsd, k_bhsd, v_bhsd, out, lse, *extra_t)
        ctx.res_meta = [x for x in res[2:] if not isinstance(x, torch.Tensor)]
        ctx.res_types = [isinstance(x, torch.Tensor) for x in res[2:]]
        ctx.is_causal = is_causal
        ctx.scale = scale
        return out, lse

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor, grad_lse: Optional[torch.Tensor]):
        saved = ctx.saved_tensors
        q, k, v, out, lse = saved[:5]
        extra_t = list(saved[5:])
        extra_m = list(ctx.res_meta)
        rest = [extra_t.pop(0) if is_t else extra_m.pop(0) for is_t in ctx.res_types]
        cum_q, cum_k, max_q, max_k = rest[0], rest[1], rest[2], rest[3]
        philox_seed, philox_offset = rest[-2], rest[-1]

        do = grad_out.contiguous()
        if grad_lse is not None:
            dof = do.float()
            do_sq = dof.pow(2).sum(dim=-1, keepdim=True)
            coeff = torch.where(
                do_sq > 1e-18,
                (-grad_lse.float().unsqueeze(-1)) / do_sq.clamp_min(1e-18),
                torch.zeros_like(do_sq),
            )
            o_eff = (out.float() + coeff * dof).clamp(-1.0e6, 1.0e6).to(out.dtype).contiguous()
        else:
            o_eff = out.contiguous()

        dq, dk, dv = torch.ops.aten._scaled_dot_product_flash_attention_backward(
            do,
            q,
            k,
            v,
            o_eff,
            lse,
            cum_q,
            cum_k,
            max_q,
            max_k,
            0.0,
            ctx.is_causal,
            philox_seed,
            philox_offset,
            scale=ctx.scale,
        )
        return dq, dk, dv, None, None


def _aten_bottom_right_causal_with_lse_bshd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    softmax_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact bottom-right causal Hopper FA2 returning (O [B, Q, H, D], LSE [B, H, Q]) with exact d_lse!

    Decomposes `K [B, P+Q, H, D]` into unmasked prefix `[0:P]` (`is_causal=False`) + square causal
    diagonal `[P:P+Q]` (`is_causal=True`, `Sq == Sk == Q`), avoiding PyTorch's top-left causal bug!
    On pre-Ampere GPUs (`sm < 80`, e.g. Turing `sm_75`), falls back cleanly to tiled SDPA with LSE.
    """
    if not _cuda_has_sm80(q.device):
        return _sdpa_single_with_lse_bshd(q, k, v, None, float(softmax_scale))
    B, Q, Hq, D = q.shape
    Sk = k.size(1)
    qh = q.transpose(1, 2).contiguous()
    kh, vh = _expand_kv_heads_bhsd(Hq, k.transpose(1, 2), v.transpose(1, 2))
    kh = kh.contiguous()
    vh = vh.contiguous()

    if Sk == Q:
        out_h, lse = _AtenFlashAttnWithLSEFn.apply(qh, kh, vh, True, float(softmax_scale))
        return out_h.transpose(1, 2).contiguous(), lse.float()

    P = Sk - Q
    if P <= 0:
        # Rare edge case Sk < Q: fall back to FlexAttention or SDPA
        return _flex_attn_with_lse_bshd(q, k, v, win=None, softmax_scale=softmax_scale)

    o_pre_h, lse_pre = _AtenFlashAttnWithLSEFn.apply(
        qh, kh[:, :, :P, :].contiguous(), vh[:, :, :P, :].contiguous(), False, float(softmax_scale)
    )
    o_dia_h, lse_dia = _AtenFlashAttnWithLSEFn.apply(
        qh, kh[:, :, P:, :].contiguous(), vh[:, :, P:, :].contiguous(), True, float(softmax_scale)
    )
    return merge_lse_2way_tiled_diff(
        o_pre_h.transpose(1, 2).contiguous(),
        lse_pre.float(),
        o_dia_h.transpose(1, 2).contiguous(),
        lse_dia.float(),
    )


def _vllm_fa3_2zone_infer(
    q: torch.Tensor,
    k1: torch.Tensor,
    v1: torch.Tensor,
    k2: torch.Tensor,
    v2: torch.Tensor,
    win1_left: int,
    softmax_scale: float,
) -> torch.Tensor:
    """Zero-grad Hopper FA3 varlen 2-zone forward (via vllm.vllm_flash_attn) + tiled Triton LSE merge."""
    B, Q, Hq, D = q.shape
    Sk1, Hkv = k1.size(1), k1.size(2)
    Sk2 = k2.size(1)
    dev = q.device

    cu_q = torch.arange(0, (B + 1) * Q, Q, dtype=torch.int32, device=dev)
    cu_k1 = torch.arange(0, (B + 1) * Sk1, Sk1, dtype=torch.int32, device=dev)
    cu_k2 = torch.arange(0, (B + 1) * Sk2, Sk2, dtype=torch.int32, device=dev)

    qf = q.reshape(B * Q, Hq, D).contiguous()
    k1f = k1.reshape(B * Sk1, Hkv, D).contiguous()
    v1f = v1.reshape(B * Sk1, Hkv, D).contiguous()
    k2f = k2.reshape(B * Sk2, Hkv, D).contiguous()
    v2f = v2.reshape(B * Sk2, Hkv, D).contiguous()

    o1, lse1 = _vllm_fa_varlen_func(
        qf,
        k1f,
        v1f,
        Q,
        cu_q,
        Sk1,
        cu_k1,
        softmax_scale=softmax_scale,
        causal=True,
        window_size=[win1_left, 0],
        return_softmax_lse=True,
        fa_version=3,
    )
    o2, lse2 = _vllm_fa_varlen_func(
        qf,
        k2f,
        v2f,
        Q,
        cu_q,
        Sk2,
        cu_k2,
        softmax_scale=softmax_scale,
        causal=True,
        window_size=[-1, -1],
        return_softmax_lse=True,
        fa_version=3,
    )
    # vllm FA3 varlen returns lse of shape [Hq, B*Q] -> reshape [B, Hq, Q]
    lse1_bhq = lse1.view(Hq, B, Q).transpose(0, 1).contiguous()
    lse2_bhq = lse2.view(Hq, B, Q).transpose(0, 1).contiguous()
    out, _ = merge_lse_2way_tiled(o1.view(B, Q, Hq, D), lse1_bhq, o2.view(B, Q, Hq, D), lse2_bhq)
    return out


# =============================================================================
# 3. SlidingTwoZoneFlashAttnV2 (Chunked & 1-Shot Full-Sequence `sliding_1c`)
# =============================================================================


class SlidingTwoZoneFlashAttnV2(torch.autograd.Function):
    """Exact 2-zone `sliding_1c` FlashAttention (B, S, H, D) saving ONLY ONE (O_tot, L_tot) for backward."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k1: torch.Tensor,
        v1: torch.Tensor,
        k2: torch.Tensor,
        v2: torch.Tensor,
        win1_left: int,
        softmax_scale: float,
        deterministic: bool,
    ) -> torch.Tensor:
        q = _ensure_last_dim_contiguous(q)
        k1 = _ensure_last_dim_contiguous(k1)
        v1 = _ensure_last_dim_contiguous(v1)
        k2 = _ensure_last_dim_contiguous(k2)
        v2 = _ensure_last_dim_contiguous(v2)

        head_size_og = q.size(3)
        pad_d = (8 - head_size_og % 8) % 8
        if pad_d:
            q = F.pad(q, [0, pad_d])
            k1 = F.pad(k1, [0, pad_d])
            v1 = F.pad(v1, [0, pad_d])
            k2 = F.pad(k2, [0, pad_d])
            v2 = F.pad(v2, [0, pad_d])

        o1, lse1, _, rng1 = _wrapped_flash_attn_forward(
            q,
            k1,
            v1,
            0.0,
            softmax_scale,
            causal=True,
            window_size_left=win1_left,
            window_size_right=0,
            softcap=0.0,
            alibi_slopes=None,
            return_softmax=False,
        )
        o2, lse2, _, rng2 = _wrapped_flash_attn_forward(
            q,
            k2,
            v2,
            0.0,
            softmax_scale,
            causal=True,
            window_size_left=-1,
            window_size_right=-1,
            softcap=0.0,
            alibi_slopes=None,
            return_softmax=False,
        )

        o_merged_padded, lse_merged = merge_lse_2way_tiled(
            o1.detach(), lse1.detach(), o2.detach(), lse2.detach()
        )
        del o1, lse1, o2, lse2

        if any(ctx.needs_input_grad):
            ctx.save_for_backward(q, k1, v1, k2, v2, o_merged_padded, lse_merged, rng1, rng2)
            ctx.win1_left = win1_left
            ctx.softmax_scale = softmax_scale
            ctx.deterministic = deterministic
            ctx.head_size_og = head_size_og

        return o_merged_padded[..., :head_size_og] if pad_d else o_merged_padded

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        q, k1, v1, k2, v2, o_merged_padded, lse_merged, rng1, rng2 = ctx.saved_tensors
        dout = _ensure_last_dim_contiguous(dout)
        head_size_og = ctx.head_size_og
        pad_d = q.size(3) - head_size_og
        dout_padded = F.pad(dout, [0, pad_d]) if pad_d else dout

        dq1 = torch.empty_like(q, memory_format=torch.contiguous_format)
        dk1 = torch.empty_like(k1, memory_format=torch.contiguous_format)
        dv1 = torch.empty_like(v1, memory_format=torch.contiguous_format)
        _wrapped_flash_attn_backward(
            dout_padded,
            q,
            k1,
            v1,
            o_merged_padded,
            lse_merged,
            dq1,
            dk1,
            dv1,
            0.0,
            ctx.softmax_scale,
            True,
            ctx.win1_left,
            0,
            0.0,
            None,
            ctx.deterministic,
            rng_state=rng1,
        )

        dq2 = torch.empty_like(q, memory_format=torch.contiguous_format)
        dk2 = torch.empty_like(k2, memory_format=torch.contiguous_format)
        dv2 = torch.empty_like(v2, memory_format=torch.contiguous_format)
        _wrapped_flash_attn_backward(
            dout_padded,
            q,
            k2,
            v2,
            o_merged_padded,
            lse_merged,
            dq2,
            dk2,
            dv2,
            0.0,
            ctx.softmax_scale,
            True,
            -1,
            -1,
            0.0,
            None,
            ctx.deterministic,
            rng_state=rng2,
        )
        dq1.add_(dq2)
        del dq2

        if pad_d:
            dq1 = dq1[..., :head_size_og]
            dk1 = dk1[..., :head_size_og]
            dv1 = dv1[..., :head_size_og]
            dk2 = dk2[..., :head_size_og]
            dv2 = dv2[..., :head_size_og]

        return dq1, dk1, dv1, dk2, dv2, None, None, None


def _sdpa_2zone_reference(
    q: torch.Tensor,
    k1: torch.Tensor,
    v1: torch.Tensor,
    k2: torch.Tensor,
    v2: torch.Tensor,
    win1_left: int,
    softmax_scale: float,
) -> torch.Tensor:
    orig_dtype = q.dtype
    Hq = q.size(2)
    Q = q.size(1)
    qt = q.transpose(1, 2).float()

    def _zone_scores(km, vm, win_left):
        kt, vt = _expand_kv_heads_bhsd(Hq, km.transpose(1, 2).float(), vm.transpose(1, 2).float())
        Sk = kt.size(2)
        sc = torch.matmul(qt, kt.transpose(-2, -1)) * softmax_scale
        off = Sk - Q
        qp = torch.arange(Q, device=q.device).view(Q, 1) + off
        kp = torch.arange(Sk, device=q.device).view(1, Sk)
        m = kp <= qp
        if win_left >= 0:
            m = m & (kp >= (qp - win_left))
        return sc.masked_fill(~m.unsqueeze(0).unsqueeze(0), float("-inf")), vt

    s1, vt1 = _zone_scores(k1, v1, win1_left)
    s2, vt2 = _zone_scores(k2, v2, -1)
    probs = torch.softmax(torch.cat([s1, s2], dim=-1), dim=-1)
    out = torch.matmul(probs, torch.cat([vt1, vt2], dim=-2))
    return out.transpose(1, 2).to(orig_dtype).contiguous()


def dispatch_single_zone_causal_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    window_size: Optional[int] = None,
    softmax_scale: Optional[float] = None,
) -> torch.Tensor:
    """Fast 1-zone bottom-right causal attention on [B, S, H, D] across FA2/FA3/AtenFlash/Flex/SDPA."""
    scale = (q.size(-1) ** (-0.5)) if softmax_scale is None else float(softmax_scale)
    if q.is_cuda and _cuda_has_sm80(q.device) and q.dtype in (torch.bfloat16, torch.float16):
        if _FA_TRAIN_AVAILABLE:
            ws = (window_size - 1, 0) if window_size is not None else (-1, -1)
            return _fa_func(q, k, v, softmax_scale=scale, causal=True, window_size=ws)

        needs_grad = q.requires_grad or k.requires_grad or v.requires_grad
        if (not needs_grad) and _VLLM_FA_AVAILABLE:
            B, Q, Hq, D = q.shape
            Sk, Hkv = k.size(1), k.size(2)
            cu_q = torch.arange(0, (B + 1) * Q, Q, dtype=torch.int32, device=q.device)
            cu_k = torch.arange(0, (B + 1) * Sk, Sk, dtype=torch.int32, device=q.device)
            ws = [window_size - 1, 0] if window_size is not None else [-1, -1]
            out = _vllm_fa_varlen_func(
                q.reshape(B * Q, Hq, D).contiguous(),
                k.reshape(B * Sk, Hkv, D).contiguous(),
                v.reshape(B * Sk, Hkv, D).contiguous(),
                Q,
                cu_q,
                Sk,
                cu_k,
                softmax_scale=scale,
                causal=True,
                window_size=ws,
                fa_version=3,
            )
            return out.view(B, Q, Hq, D)

        if window_size is None:
            out, _ = _aten_bottom_right_causal_with_lse_bshd(q, k, v, scale)
            return out

        if _FLEX_AVAILABLE:
            out, _ = _flex_attn_with_lse_bshd(q, k, v, win=window_size, softmax_scale=scale)
            return out

    # CPU / fallback exact SDPA
    qt = q.transpose(1, 2)
    kt, vt = _expand_kv_heads_bhsd(q.size(2), k.transpose(1, 2), v.transpose(1, 2))
    Q, Sk = qt.size(2), kt.size(2)
    if window_size is None and Q == Sk:
        return F.scaled_dot_product_attention(qt, kt, vt, is_causal=True, scale=scale).transpose(1, 2).contiguous()
    off = Sk - Q
    qp = torch.arange(Q, device=q.device).view(Q, 1) + off
    kp = torch.arange(Sk, device=q.device).view(1, Sk)
    m = kp <= qp
    if window_size is not None:
        m = m & (kp >= (qp - (window_size - 1)))
    return F.scaled_dot_product_attention(qt, kt, vt, attn_mask=m, is_causal=False, scale=scale).transpose(
        1, 2
    ).contiguous()


def sliding_2zone_attn_v2(
    q: torch.Tensor,
    k_curr_win: torch.Tensor,
    v_curr_win: torch.Tensor,
    k_far: torch.Tensor,
    v_far: torch.Tensor,
    window_size: int,
    softmax_scale: Optional[float] = None,
    deterministic: bool = False,
) -> torch.Tensor:
    """Exact 2-zone `sliding_1c` attention (B, S, H, D) with automatic FA2/FA3/Hopper-Flex+AtenFlash dispatch."""
    scale = (q.size(-1) ** (-0.5)) if softmax_scale is None else float(softmax_scale)
    win_left = window_size - 1

    if q.is_cuda and _cuda_has_sm80(q.device) and q.dtype in (torch.bfloat16, torch.float16):
        if _FA_TRAIN_AVAILABLE:
            return SlidingTwoZoneFlashAttnV2.apply(
                q, k_curr_win, v_curr_win, k_far, v_far, win_left, scale, deterministic
            )

        needs_grad = (
            q.requires_grad
            or k_curr_win.requires_grad
            or v_curr_win.requires_grad
            or k_far.requires_grad
            or v_far.requires_grad
        )
        if (not needs_grad) and _VLLM_FA_AVAILABLE:
            return _vllm_fa3_2zone_infer(q, k_curr_win, v_curr_win, k_far, v_far, win_left, scale)

        if _FLEX_AVAILABLE:
            # Zone 1: FlexAttention SWA-C (analytical BlockMask, exact autograd d_lse!)
            o1, lse1 = _flex_attn_with_lse_bshd(q, k_curr_win, v_curr_win, win=window_size, softmax_scale=scale)
            # Zone 2: Exact Hopper aten FlashAttention (split unmasked prefix + square causal diag!)
            o2, lse2 = _aten_bottom_right_causal_with_lse_bshd(q, k_far, v_far, scale)
            out, _ = merge_lse_2way_tiled_diff(o1, lse1, o2, lse2)
            return out

    if q.size(1) * (k_curr_win.size(1) + k_far.size(1)) <= 4_194_304:
        return _sdpa_2zone_reference(q, k_curr_win, v_curr_win, k_far, v_far, win_left, scale)
    o1, lse1 = _sdpa_single_with_lse_bshd(q, k_curr_win, v_curr_win, window_size, scale)
    o2, lse2 = _sdpa_single_with_lse_bshd(q, k_far, v_far, None, scale)
    out, _ = merge_lse_2way_tiled_diff(o1, lse1, o2, lse2)
    return out


def sliding_1c_fullseq_attn(
    q: torch.Tensor,
    k_own: torch.Tensor,
    v_own: torch.Tensor,
    k_donor: torch.Tensor,
    v_donor: torch.Tensor,
    window_size: int,
    softmax_scale: Optional[float] = None,
    deterministic: bool = False,
) -> torch.Tensor:
    """1-Shot Full-Sequence `sliding_1c` attention (zero chunk loop when donor KV is available for [0, S-C)).

    For every query position i in [0, S):
      - Zone 1: j in [max(0, i - C + 1), i] from (k_own, v_own)
      - Zone 2: j in [0, i - C] from (k_donor, v_donor)  [empty for i < C!]
    """
    B, S, Hq, D = q.shape
    C = int(window_size)
    scale = (D ** (-0.5)) if softmax_scale is None else float(softmax_scale)
    if S <= C:
        return dispatch_single_zone_causal_attn(q, k_own, v_own, window_size=None, softmax_scale=scale)

    # First C tokens have empty Zone 2 -> 1-zone causal on [0:C]
    out_head = dispatch_single_zone_causal_attn(
        q[:, :C], k_own[:, :C], v_own[:, :C], window_size=None, softmax_scale=scale
    )
    # Remaining S-C tokens attend to Zone 1 (k_own[0:S] with window=(C-1,0) & bottom-right align on q[C:S])
    # and Zone 2 (k_donor[0:S-C] with causal=True & offset=0 on q[C:S])!
    # Verify alignment:
    #   Zone 1: q_tail has length S-C, k_own has length S => bottom-right offset = S - (S-C) = C.
    #           Query r (global C+r) attends to [C+r-(C-1), C+r] = [r+1, C+r]!
    #   Zone 2: q_tail has length S-C, k_donor[:, :S-C] has length S-C => offset = 0.
    #           Query r (global C+r) attends to [0, r] = [0, (C+r) - C]!
    #   Union = [0, C+r] — 100% disjoint, 100% complete, ZERO chunk loop!
    out_tail = sliding_2zone_attn_v2(
        q[:, C:],
        k_own,
        v_own,
        k_donor[:, : S - C],
        v_donor[:, : S - C],
        window_size=C,
        softmax_scale=scale,
        deterministic=deterministic,
    )
    return torch.cat([out_head, out_tail], dim=1)


# =============================================================================
# 4. Zero-Leakage Packed Multi-Document / Unpadded Varlen `sliding_1c` (cu_seqlens)
# =============================================================================


@dataclass
class PackedSeqMetadata:
    """Precomputed index & cu_seqlens tables for zero-leakage packed `sliding_1c`."""

    cu_seqlens: torch.Tensor       # [N_docs + 1] int32
    max_seqlen: int
    window_size: int
    doc_ids: torch.Tensor          # [T_total] int32
    doc_pos: torch.Tensor          # [T_total] int32 (0..L_m-1 within each doc)
    q_far_idx: torch.Tensor        # [T_far] int64 indices of tokens with doc_pos >= C
    kv_far_idx: torch.Tensor       # [T_far] int64 indices of donor tokens with doc_pos < L_m - C
    cu_seqlens_far: torch.Tensor   # [N_long_docs + 1] int32
    max_seqlen_far: int
    total_tokens: int

    @classmethod
    def from_cu_seqlens(cls, cu_seqlens: torch.Tensor, window_size: int) -> "PackedSeqMetadata":
        cu_cpu = cu_seqlens.detach().to(device="cpu", dtype=torch.int64).tolist()
        dev = cu_seqlens.device
        C = int(window_size)
        total_tokens = int(cu_cpu[-1])
        lengths = [cu_cpu[i + 1] - cu_cpu[i] for i in range(len(cu_cpu) - 1)]
        max_seqlen = max(lengths) if lengths else 0

        doc_ids_list = []
        doc_pos_list = []
        q_far_parts = []
        kv_far_parts = []
        cu_far_list = [0]
        max_far = 0

        for m, (s, e) in enumerate(zip(cu_cpu[:-1], cu_cpu[1:])):
            L_m = e - s
            if L_m <= 0:
                continue
            doc_ids_list.append(torch.full((L_m,), m, dtype=torch.int32, device=dev))
            doc_pos_list.append(torch.arange(L_m, dtype=torch.int32, device=dev))
            if L_m > C:
                far_len = L_m - C
                q_far_parts.append(torch.arange(s + C, e, dtype=torch.int64, device=dev))
                kv_far_parts.append(torch.arange(s, e - C, dtype=torch.int64, device=dev))
                cu_far_list.append(cu_far_list[-1] + far_len)
                if far_len > max_far:
                    max_far = far_len

        doc_ids = torch.cat(doc_ids_list, dim=0) if doc_ids_list else torch.empty(0, dtype=torch.int32, device=dev)
        doc_pos = torch.cat(doc_pos_list, dim=0) if doc_pos_list else torch.empty(0, dtype=torch.int32, device=dev)
        q_far_idx = torch.cat(q_far_parts, dim=0) if q_far_parts else torch.empty(0, dtype=torch.int64, device=dev)
        kv_far_idx = torch.cat(kv_far_parts, dim=0) if kv_far_parts else torch.empty(0, dtype=torch.int64, device=dev)
        cu_far = torch.tensor(cu_far_list, dtype=torch.int32, device=dev)

        return cls(
            cu_seqlens=cu_seqlens.to(dtype=torch.int32, device=dev).contiguous(),
            max_seqlen=max_seqlen,
            window_size=C,
            doc_ids=doc_ids,
            doc_pos=doc_pos,
            q_far_idx=q_far_idx,
            kv_far_idx=kv_far_idx,
            cu_seqlens_far=cu_far,
            max_seqlen_far=max_far,
            total_tokens=total_tokens,
        )


def _varlen_attn_with_lse_thd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    *,
    window_size: Optional[int],
    softmax_scale: float,
    doc_ids: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable packed varlen causal/window attention returning (O [T, Hq, D], LSE [Hq, T])."""
    T, Hq, D = q.shape
    needs_grad = q.requires_grad or k.requires_grad or v.requires_grad

    has_sm80 = _cuda_has_sm80(q.device)
    if (not needs_grad) and has_sm80 and q.dtype in (torch.bfloat16, torch.float16) and _VLLM_FA_AVAILABLE:
        ws = [window_size - 1, 0] if window_size is not None else [-1, -1]
        out, lse = _vllm_fa_varlen_func(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            max_seqlen,
            cu_seqlens,
            max_seqlen,
            cu_seqlens,
            softmax_scale=softmax_scale,
            causal=True,
            window_size=ws,
            return_softmax_lse=True,
            fa_version=3,
        )
        return out, lse.float()

    # Exact differentiable per-document dispatch using Hopper Flex/AtenFlash/FA2 (0 cross-doc leak!)
    cu_list = cu_seqlens.detach().cpu().tolist()
    outs = []
    lses = []
    for s, e in zip(cu_list[:-1], cu_list[1:]):
        if e <= s:
            continue
        qi = q[s:e].unsqueeze(0)
        ki = k[s:e].unsqueeze(0)
        vi = v[s:e].unsqueeze(0)
        if has_sm80 and q.dtype in (torch.bfloat16, torch.float16):
            if window_size is None:
                oi, li = _aten_bottom_right_causal_with_lse_bshd(qi, ki, vi, softmax_scale)
            elif _FLEX_AVAILABLE:
                oi, li = _flex_attn_with_lse_bshd(qi, ki, vi, win=window_size, softmax_scale=softmax_scale)
            else:
                oi, li = _sdpa_single_with_lse_bshd(qi, ki, vi, window_size, softmax_scale)
        else:
            oi, li = _sdpa_single_with_lse_bshd(qi, ki, vi, window_size, softmax_scale)
        outs.append(oi.squeeze(0))
        lses.append(li.squeeze(0))
    return torch.cat(outs, dim=0), torch.cat(lses, dim=1)


def _sdpa_single_with_lse_bshd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    window_size: Optional[int],
    softmax_scale: float,
    q_tile: int = 512,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, Q, Hq, D = q.shape
    Sk = k.size(1)
    qt = q.transpose(1, 2).float()
    kt, vt = _expand_kv_heads_bhsd(Hq, k.transpose(1, 2).float(), v.transpose(1, 2).float())
    off = Sk - Q
    kp = torch.arange(Sk, device=q.device).view(1, Sk)

    if Q <= q_tile:
        sc = torch.matmul(qt, kt.transpose(-2, -1)) * softmax_scale
        qp = torch.arange(Q, device=q.device).view(Q, 1) + off
        m = kp <= qp
        if window_size is not None:
            m = m & (kp >= (qp - (window_size - 1)))
        sc = sc.masked_fill(~m.unsqueeze(0).unsqueeze(0), float("-inf"))
        lse = torch.logsumexp(sc, dim=-1)
        has_valid = torch.isfinite(lse)
        safe_lse = torch.where(has_valid, lse, torch.zeros_like(lse))
        probs = torch.where(has_valid.unsqueeze(-1), torch.exp(sc - safe_lse.unsqueeze(-1)), torch.zeros_like(sc))
        out = torch.matmul(probs, vt).transpose(1, 2).to(q.dtype).contiguous()
        return out, lse

    out_chunks: list[torch.Tensor] = []
    lse_chunks: list[torch.Tensor] = []
    kt_t = kt.transpose(-2, -1)
    for qs in range(0, Q, q_tile):
        qe = min(qs + q_tile, Q)
        q_sub = qt[:, :, qs:qe, :]
        qp = torch.arange(qs, qe, device=q.device).view(qe - qs, 1) + off
        k_hi = min(Sk, int(qe - 1 + off) + 1)
        k_lo = max(0, int(qs + off) - (window_size - 1)) if window_size is not None else 0
        if k_lo >= k_hi:
            out_chunks.append(torch.zeros((B, Hq, qe - qs, D), dtype=q.dtype, device=q.device))
            lse_chunks.append(torch.full((B, Hq, qe - qs), float("-inf"), dtype=torch.float32, device=q.device))
            continue
        kp_sub = kp[:, k_lo:k_hi]
        sc = torch.matmul(q_sub, kt_t[:, :, :, k_lo:k_hi]) * softmax_scale
        m = kp_sub <= qp
        if window_size is not None:
            m = m & (kp_sub >= (qp - (window_size - 1)))
        sc = sc.masked_fill(~m.unsqueeze(0).unsqueeze(0), float("-inf"))
        lse_c = torch.logsumexp(sc, dim=-1)
        has_valid = torch.isfinite(lse_c)
        safe_lse = torch.where(has_valid, lse_c, torch.zeros_like(lse_c))
        probs = torch.where(has_valid.unsqueeze(-1), torch.exp(sc - safe_lse.unsqueeze(-1)), torch.zeros_like(sc))
        out_chunks.append(torch.matmul(probs, vt[:, :, k_lo:k_hi, :]).to(q.dtype))
        lse_chunks.append(lse_c)
    out = torch.cat(out_chunks, dim=2).transpose(1, 2).contiguous()
    lse = torch.cat(lse_chunks, dim=2).contiguous()
    return out, lse


class _SlidingVarlenTwoZoneFAFunc(torch.autograd.Function):
    """Native flash_attn_varlen 2-zone `sliding_1c` autograd saving ONLY (O_tot, LSE_tot)."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k_own: torch.Tensor,
        v_own: torch.Tensor,
        k_donor: torch.Tensor,
        v_donor: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        q_far_idx: torch.Tensor,
        kv_far_idx: torch.Tensor,
        cu_seqlens_far: torch.Tensor,
        max_seqlen_far: int,
        win1_left: int,
        softmax_scale: float,
        deterministic: bool,
    ):
        q = _ensure_last_dim_contiguous(q)
        k_own = _ensure_last_dim_contiguous(k_own)
        v_own = _ensure_last_dim_contiguous(v_own)
        k_donor = _ensure_last_dim_contiguous(k_donor)
        v_donor = _ensure_last_dim_contiguous(v_donor)

        o1, lse1, _, rng1 = _wrapped_flash_attn_varlen_forward(
            q,
            k_own,
            v_own,
            cu_seqlens,
            cu_seqlens,
            max_seqlen,
            max_seqlen,
            0.0,
            softmax_scale,
            causal=True,
            window_size_left=win1_left,
            window_size_right=0,
            softcap=0.0,
            alibi_slopes=None,
            return_softmax=False,
            block_table=None,
        )

        has_far = q_far_idx.numel() > 0
        if not has_far:
            if any(ctx.needs_input_grad):
                ctx.save_for_backward(q, k_own, v_own, o1, lse1, cu_seqlens, rng1)
                ctx.has_far = False
                ctx.max_seqlen = max_seqlen
                ctx.win1_left = win1_left
                ctx.softmax_scale = softmax_scale
                ctx.deterministic = deterministic
            return o1

        q_far = q.index_select(0, q_far_idx).contiguous()
        k_far = k_donor.index_select(0, kv_far_idx).contiguous()
        v_far = v_donor.index_select(0, kv_far_idx).contiguous()
        o2_far, lse2_far, _, rng2 = _wrapped_flash_attn_varlen_forward(
            q_far,
            k_far,
            v_far,
            cu_seqlens_far,
            cu_seqlens_far,
            max_seqlen_far,
            max_seqlen_far,
            0.0,
            softmax_scale,
            causal=True,
            window_size_left=-1,
            window_size_right=-1,
            softcap=0.0,
            alibi_slopes=None,
            return_softmax=False,
            block_table=None,
        )

        # Merge only the q_far_idx rows into o_tot and lse_tot (flash_attn varlen lse is [Hq, T])
        o1_far = o1.index_select(0, q_far_idx).unsqueeze(0)
        l1_far = lse1.index_select(1, q_far_idx).unsqueeze(0)
        o_m_far, lse_m_far = merge_lse_2way_tiled(
            o1_far.detach(), l1_far.detach(), o2_far.unsqueeze(0).detach(), lse2_far.unsqueeze(0).detach()
        )
        o_tot = o1.clone()
        lse_tot = lse1.clone()
        o_tot.index_copy_(0, q_far_idx, o_m_far.squeeze(0))
        lse_tot.index_copy_(1, q_far_idx, lse_m_far.squeeze(0))
        del o1, lse1, o2_far, lse2_far, o1_far, l1_far

        if any(ctx.needs_input_grad):
            ctx.save_for_backward(
                q,
                k_own,
                v_own,
                k_donor,
                v_donor,
                o_tot,
                lse_tot,
                cu_seqlens,
                q_far_idx,
                kv_far_idx,
                cu_seqlens_far,
                rng1,
                rng2,
            )
            ctx.has_far = True
            ctx.max_seqlen = max_seqlen
            ctx.max_seqlen_far = max_seqlen_far
            ctx.win1_left = win1_left
            ctx.softmax_scale = softmax_scale
            ctx.deterministic = deterministic
        return o_tot

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        dout = _ensure_last_dim_contiguous(dout)
        if not ctx.has_far:
            q, k_own, v_own, o1, lse1, cu_seqlens, rng1 = ctx.saved_tensors
            dq = torch.empty_like(q)
            dk_own = torch.empty_like(k_own)
            dv_own = torch.empty_like(v_own)
            _wrapped_flash_attn_varlen_backward(
                dout,
                q,
                k_own,
                v_own,
                o1,
                lse1,
                dq,
                dk_own,
                dv_own,
                cu_seqlens,
                cu_seqlens,
                ctx.max_seqlen,
                ctx.max_seqlen,
                0.0,
                ctx.softmax_scale,
                True,
                ctx.win1_left,
                0,
                0.0,
                None,
                ctx.deterministic,
                rng_state=rng1,
            )
            return dq, dk_own, dv_own, None, None, None, None, None, None, None, None, None, None, None

        (
            q,
            k_own,
            v_own,
            k_donor,
            v_donor,
            o_tot,
            lse_tot,
            cu_seqlens,
            q_far_idx,
            kv_far_idx,
            cu_seqlens_far,
            rng1,
            rng2,
        ) = ctx.saved_tensors

        dq = torch.empty_like(q)
        dk_own = torch.empty_like(k_own)
        dv_own = torch.empty_like(v_own)
        _wrapped_flash_attn_varlen_backward(
            dout,
            q,
            k_own,
            v_own,
            o_tot,
            lse_tot,
            dq,
            dk_own,
            dv_own,
            cu_seqlens,
            cu_seqlens,
            ctx.max_seqlen,
            ctx.max_seqlen,
            0.0,
            ctx.softmax_scale,
            True,
            ctx.win1_left,
            0,
            0.0,
            None,
            ctx.deterministic,
            rng_state=rng1,
        )

        q_far = q.index_select(0, q_far_idx).contiguous()
        k_far = k_donor.index_select(0, kv_far_idx).contiguous()
        v_far = v_donor.index_select(0, kv_far_idx).contiguous()
        dout_far = dout.index_select(0, q_far_idx).contiguous()
        o_far_tot = o_tot.index_select(0, q_far_idx).contiguous()
        lse_far_tot = lse_tot.index_select(1, q_far_idx).contiguous()

        dq_far = torch.empty_like(q_far)
        dk_far = torch.empty_like(k_far)
        dv_far = torch.empty_like(v_far)
        _wrapped_flash_attn_varlen_backward(
            dout_far,
            q_far,
            k_far,
            v_far,
            o_far_tot,
            lse_far_tot,
            dq_far,
            dk_far,
            dv_far,
            cu_seqlens_far,
            cu_seqlens_far,
            ctx.max_seqlen_far,
            ctx.max_seqlen_far,
            0.0,
            ctx.softmax_scale,
            True,
            -1,
            -1,
            0.0,
            None,
            ctx.deterministic,
            rng_state=rng2,
        )

        dq.index_add_(0, q_far_idx, dq_far)
        dk_donor = torch.zeros_like(k_donor)
        dv_donor = torch.zeros_like(v_donor)
        dk_donor.index_add_(0, kv_far_idx, dk_far)
        dv_donor.index_add_(0, kv_far_idx, dv_far)
        return dq, dk_own, dv_own, dk_donor, dv_donor, None, None, None, None, None, None, None, None, None


def sliding_1c_varlen_attn(
    q: torch.Tensor,
    k_own: torch.Tensor,
    v_own: torch.Tensor,
    k_donor: torch.Tensor,
    v_donor: torch.Tensor,
    meta: PackedSeqMetadata,
    *,
    softmax_scale: Optional[float] = None,
    deterministic: bool = False,
) -> torch.Tensor:
    """Zero-leakage packed multi-document / unpadded RL `sliding_1c` attention on [T_total, H, D]."""
    scale = (q.size(-1) ** (-0.5)) if softmax_scale is None else float(softmax_scale)
    win_left = meta.window_size - 1

    if _FA_TRAIN_AVAILABLE and _cuda_has_sm80(q.device) and q.dtype in (torch.bfloat16, torch.float16):
        return _SlidingVarlenTwoZoneFAFunc.apply(
            q,
            k_own,
            v_own,
            k_donor,
            v_donor,
            meta.cu_seqlens,
            meta.max_seqlen,
            meta.q_far_idx,
            meta.kv_far_idx,
            meta.cu_seqlens_far,
            meta.max_seqlen_far,
            win_left,
            scale,
            deterministic,
        )

    # Fallback (vLLM FA3 inference or Hopper Flex+AtenFlash training or CPU)
    o1, lse1 = _varlen_attn_with_lse_thd(
        q, k_own, v_own, meta.cu_seqlens, meta.max_seqlen, window_size=meta.window_size, softmax_scale=scale
    )
    if meta.q_far_idx.numel() == 0:
        return o1

    q_far = q.index_select(0, meta.q_far_idx)
    k_far = k_donor.index_select(0, meta.kv_far_idx)
    v_far = v_donor.index_select(0, meta.kv_far_idx)
    o2_far, lse2_far = _varlen_attn_with_lse_thd(
        q_far, k_far, v_far, meta.cu_seqlens_far, meta.max_seqlen_far, window_size=None, softmax_scale=scale
    )
    o1_far = o1.index_select(0, meta.q_far_idx).unsqueeze(0)
    l1_far = lse1.index_select(1, meta.q_far_idx).unsqueeze(0)
    o_m_far, _ = merge_lse_2way_tiled_diff(o1_far, l1_far, o2_far.unsqueeze(0), lse2_far.unsqueeze(0))
    return o1.index_copy(0, meta.q_far_idx, o_m_far.squeeze(0))


# =============================================================================
# 5. Chunked FP32 Cross-Entropy & Per-Token Logprobs (Zero [B, S, V] Blowup!)
# =============================================================================


class _ChunkedLinearCEFn(torch.autograd.Function):
    """Exact chunked FP32 lm_head + cross-entropy loss avoiding [B, S, V] logit allocation."""

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        labels: torch.Tensor,
        ignore_index: int,
        chunk_tokens: int,
    ) -> torch.Tensor:
        orig_shape = hidden.shape
        H = orig_shape[-1]
        h_flat = hidden.reshape(-1, H)
        y_flat = labels.reshape(-1)
        N = h_flat.size(0)
        valid_total = (y_flat != ignore_index).sum().clamp_min(1).float()

        loss_sum = torch.zeros((), dtype=torch.float32, device=hidden.device)
        with torch.no_grad():
            for s in range(0, N, chunk_tokens):
                e = min(s + chunk_tokens, N)
                logits = F.linear(h_flat[s:e], weight, bias).float()
                loss_sum += F.cross_entropy(logits, y_flat[s:e], ignore_index=ignore_index, reduction="sum")

        loss = loss_sum / valid_total
        ctx.save_for_backward(h_flat, weight, bias if bias is not None else torch.empty(0, device=hidden.device), y_flat)
        ctx.has_bias = bias is not None
        ctx.ignore_index = ignore_index
        ctx.chunk_tokens = chunk_tokens
        ctx.orig_shape = orig_shape
        ctx.inv_valid = float(1.0 / valid_total.item())
        return loss

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor):
        h_flat, weight, bias_t, y_flat = ctx.saved_tensors
        bias = bias_t if ctx.has_bias else None
        N, H = h_flat.shape
        dh_flat = torch.empty_like(h_flat) if ctx.needs_input_grad[0] else None
        dw = torch.zeros_like(weight, dtype=torch.float32) if ctx.needs_input_grad[1] else None
        db = torch.zeros_like(bias, dtype=torch.float32) if (ctx.has_bias and ctx.needs_input_grad[2]) else None

        scale = float(grad_loss.item()) * ctx.inv_valid
        with torch.no_grad():
            for s in range(0, N, ctx.chunk_tokens):
                e = min(s + ctx.chunk_tokens, N)
                hc = h_flat[s:e]
                yc = y_flat[s:e]
                valid = yc != ctx.ignore_index
                logits = F.linear(hc, weight, bias).float()
                probs = torch.softmax(logits, dim=-1)
                if valid.any():
                    safe_y = torch.where(valid, yc, torch.zeros_like(yc))
                    probs.scatter_add_(
                        1,
                        safe_y.unsqueeze(1),
                        torch.where(valid, -1.0, 0.0).to(probs.dtype).unsqueeze(1),
                    )
                dlogits = (probs * (valid.float().unsqueeze(1) * scale)).to(hc.dtype)
                if dh_flat is not None:
                    dh_flat[s:e] = dlogits @ weight
                if dw is not None:
                    dw.add_(torch.matmul(dlogits.transpose(0, 1).float(), hc.float()))
                if db is not None:
                    db.add_(dlogits.float().sum(dim=0))

        return (
            dh_flat.view(ctx.orig_shape) if dh_flat is not None else None,
            dw.to(weight.dtype) if dw is not None else None,
            db.to(bias.dtype) if db is not None else None,
            None,
            None,
            None,
        )


def chunked_linear_ce_and_logprobs(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    labels: torch.Tensor,
    *,
    lm_head_bias: Optional[torch.Tensor] = None,
    ignore_index: int = -100,
    chunk_tokens: int = 2048,
    return_logprobs: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Exact chunked FP32 lm_head CE loss (and optional per-token logprobs for RL) with O(chunk*V) VRAM."""
    if not return_logprobs:
        return _ChunkedLinearCEFn.apply(
            hidden_states, lm_head_weight, lm_head_bias, labels, int(ignore_index), int(chunk_tokens)
        )

    # Differentiable per-token logprobs + mean CE in chunks (checkpointed per chunk -> O(chunk*V) peak VRAM!)
    orig_shape = hidden_states.shape[:-1]
    H = hidden_states.shape[-1]
    h_flat = hidden_states.reshape(-1, H)
    y_flat = labels.reshape(-1)
    N = h_flat.size(0)
    lp_chunks = []

    def _lp_chunk(hc: torch.Tensor, yc: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        logits = F.linear(hc, w, lm_head_bias).float()
        lse = torch.logsumexp(logits, dim=-1)
        safe_y = torch.where(yc != ignore_index, yc, torch.zeros_like(yc))
        zy = logits.gather(-1, safe_y.unsqueeze(-1)).squeeze(-1)
        return torch.where(yc != ignore_index, zy - lse, torch.zeros_like(lse))

    for s in range(0, N, chunk_tokens):
        e = min(s + chunk_tokens, N)
        hc = h_flat[s:e]
        yc = y_flat[s:e]
        if torch.is_grad_enabled() and (hc.requires_grad or lm_head_weight.requires_grad):
            lpc = torch.utils.checkpoint.checkpoint(_lp_chunk, hc, yc, lm_head_weight, use_reentrant=False)
        else:
            lpc = _lp_chunk(hc, yc, lm_head_weight)
        lp_chunks.append(lpc)

    logprobs = torch.cat(lp_chunks, dim=0).view(*orig_shape)
    valid = (labels != ignore_index).float()
    loss = -(logprobs * valid).sum() / valid.sum().clamp_min(1.0)
    return loss, logprobs

