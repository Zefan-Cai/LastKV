"""Unified Multi-Zone Attention Primitives for Inference & Training across 3D, Video, and LLMs.

Provides:
  - ``sdpa_with_lse``: Hopper cuDNN FlashAttention returning ``(O, LSE)`` on CUDA BF16/FP16
    with an exact differentiable FP32 PyTorch fallback on CPU / arbitrary shapes.
  - ``akv_video_attention``: Zero-allocation tiled Video AKV-Local attention (``50L -> 1L``)
    fusing ``regain_k_rope_bhsd``, Hopper cuDNN FA, and exact ``v_scale`` LSE merge.
  - ``dual_subspace_multi_zone_attn``: Exact dual-subspace ``(M_k, M_v)`` donor + own attention
    computing ``Q_past = Q @ M_k^T`` and ``O_donor @ M_v`` with ZERO donor KV mutation.
  - ``sliding_2zone_attn`` & ``sliding_3zone_attn``: Exact analytical forward & backward
    multi-zone FlashAttention + Triton LSE merge (saving only ONE ``(O_tot, L_tot)`` pair
    for backward) with an exact pure-PyTorch SDPA autograd fallback on CPU.
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn.functional as F

from lastkv.cache.static_cache import AKVWorkspace
from lastkv.nn.adapters import DualSubspaceAdapter
from lastkv.ops.lse_merge import merge_lse_2way, merge_lse_3way
from lastkv.ops.rope_gain import regain_k_rope_bhsd

try:
    from flash_attn.flash_attn_interface import (
        _wrapped_flash_attn_backward,
        _wrapped_flash_attn_forward,
    )

    _FLASH_ATTN_AVAILABLE = True
except ImportError:  # pragma: no cover - CPU / non-FlashAttention environments
    _wrapped_flash_attn_forward = None
    _wrapped_flash_attn_backward = None
    _FLASH_ATTN_AVAILABLE = False


def _expand_kv_heads_bhsd(num_q_heads: int, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    num_kv_heads = k.size(1)
    if num_kv_heads != num_q_heads:
        groups = num_q_heads // num_kv_heads
        k = k.repeat_interleave(groups, dim=1)
        v = v.repeat_interleave(groups, dim=1)
    return k, v


def sdpa_with_lse(
    q_bhsd: torch.Tensor,
    k_bhsd: torch.Tensor,
    v_bhsd: torch.Tensor,
    *,
    is_causal: bool = False,
    softmax_scale: float | None = None,
    attn_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute scaled dot-product attention returning ``(out [B,H,Sq,D], lse [B,H,Sq] fp32)``.

    Uses Hopper cuDNN FlashAttention on CUDA BF16/FP16 when available (inference fast path)
    and falls back to exact differentiable FP32 PyTorch math on CPU or when gradients / masks are needed.
    """
    B, H_q, S_q, D = q_bhsd.shape
    needs_grad = q_bhsd.requires_grad or k_bhsd.requires_grad or v_bhsd.requires_grad

    if (
        q_bhsd.is_cuda
        and not needs_grad
        and attn_mask is None
        and q_bhsd.dtype in (torch.bfloat16, torch.float16)
        and k_bhsd.size(1) == H_q
        and softmax_scale is None
        and hasattr(torch.ops.aten, "_scaled_dot_product_cudnn_attention")
    ):
        try:
            out, lse, *_ = torch.ops.aten._scaled_dot_product_cudnn_attention(
                q_bhsd,
                k_bhsd,
                v_bhsd,
                attn_bias=None,
                compute_log_sumexp=True,
                dropout_p=0.0,
                is_causal=is_causal,
            )
            return out, lse.squeeze(-1).float()
        except RuntimeError:
            # Fall back cleanly on non-Hopper GPUs or unsupported head dimensions
            pass

    scale = (1.0 / math.sqrt(D)) if softmax_scale is None else float(softmax_scale)
    k_exp, v_exp = _expand_kv_heads_bhsd(H_q, k_bhsd, v_bhsd)
    scores = torch.matmul(q_bhsd.float(), k_exp.float().transpose(-2, -1)) * scale
    if attn_mask is not None:
        bmask = attn_mask.to(device=q_bhsd.device)
        if bmask.dtype == torch.bool:
            while bmask.ndim < 4:
                bmask = bmask.unsqueeze(0)
            scores = scores.masked_fill(~bmask, float("-inf"))
        else:
            while bmask.ndim < 4:
                bmask = bmask.unsqueeze(0)
            scores = scores + bmask.float()
    elif is_causal:
        S_k = k_exp.size(2)
        offset = S_k - S_q
        q_pos = torch.arange(S_q, device=q_bhsd.device).view(S_q, 1) + offset
        k_pos = torch.arange(S_k, device=q_bhsd.device).view(1, S_k)
        causal_mask = k_pos <= q_pos
        scores = scores.masked_fill(~causal_mask.unsqueeze(0).unsqueeze(0), float("-inf"))

    lse = torch.logsumexp(scores, dim=-1)
    has_valid = torch.isfinite(lse)
    safe_lse = torch.where(has_valid, lse, torch.zeros_like(lse))
    probs = torch.where(has_valid.unsqueeze(-1), torch.exp(scores - safe_lse.unsqueeze(-1)), torch.zeros_like(scores))
    out = torch.matmul(probs, v_exp.float()).to(q_bhsd.dtype)
    return out, lse


def akv_video_attention(
    q_bhsd: torch.Tensor,
    k_curr_bhsd: torch.Tensor,
    v_curr_bhsd: torch.Tensor,
    *,
    k_old_bhsd: torch.Tensor | None = None,
    v_old_bhsd: torch.Tensor | None = None,
    cos_old: torch.Tensor | None = None,
    sin_old: torch.Tensor | None = None,
    gain: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
    k_prev_bhsd: torch.Tensor | None = None,
    v_prev_bhsd: torch.Tensor | None = None,
    workspace: AKVWorkspace | None = None,
) -> torch.Tensor:
    """Zero-approximation high-throughput AKV-Local video attention on ``(B, H, S, D)``.

    Uses:
      1. Fixed O(1)-memory tiled ``regain_k_rope_bhsd`` over shared ``k_old_bhsd`` (zero V_old copy).
      2. ``sdpa_with_lse`` (Hopper cuDNN FA on CUDA, exact FP32 on CPU).
      3. Single fused online-softmax LSE merge applying per-head ``v_scale`` ONCE to ``O_old``.
    """
    B, H, S_q, D = q_bhsd.shape
    S_curr = k_curr_bhsd.shape[2]
    S_old = 0 if (k_old_bhsd is None or k_old_bhsd.shape[2] == 0) else k_old_bhsd.shape[2]
    S_prev = 0 if (k_prev_bhsd is None or k_prev_bhsd.shape[2] == 0) else k_prev_bhsd.shape[2]

    if workspace is None:
        workspace = AKVWorkspace()

    # 1. Local attention over [blended_prev | curr]
    if S_prev > 0:
        if q_bhsd.requires_grad or k_prev_bhsd.requires_grad or k_curr_bhsd.requires_grad:
            k_loc = torch.cat([k_prev_bhsd, k_curr_bhsd], dim=2)
            v_loc = torch.cat([v_prev_bhsd, v_curr_bhsd], dim=2)
        else:
            k_loc, v_loc = workspace.get_local_kv(B, H, S_prev + S_curr, q_bhsd.device, q_bhsd.dtype, head_dim=D)
            k_loc[:, :, :S_prev, :].copy_(k_prev_bhsd)
            k_loc[:, :, S_prev:, :].copy_(k_curr_bhsd)
            v_loc[:, :, :S_prev, :].copy_(v_prev_bhsd)
            v_loc[:, :, S_prev:, :].copy_(v_curr_bhsd)
    else:
        k_loc, v_loc = k_curr_bhsd, v_curr_bhsd

    if S_old == 0:
        return F.scaled_dot_product_attention(q_bhsd, k_loc, v_loc)

    o_loc, lse_loc = sdpa_with_lse(q_bhsd, k_loc, v_loc, is_causal=False)

    # 2. Tiled fused regain_k_rope + attention over shared LastKV older tokens
    tile_s = workspace.tile_s
    o_old_acc: torch.Tensor | None = None
    lse_old_acc: torch.Tensor | None = None
    use_workspace = not (
        torch.is_grad_enabled()
        and (
            q_bhsd.requires_grad
            or k_old_bhsd.requires_grad
            or v_old_bhsd.requires_grad
            or (gain is not None and gain.requires_grad)
        )
    )

    for start in range(0, S_old, tile_s):
        end = min(start + tile_s, S_old)
        t_len = end - start
        k_slice = k_old_bhsd[:, :, start:end, :]
        if gain is not None and cos_old is not None and sin_old is not None:
            if use_workspace:
                k_tile = workspace.get_k_tile(B, H, t_len, q_bhsd.device, q_bhsd.dtype, head_dim=D)
                k_tile = regain_k_rope_bhsd(k_slice, cos_old[start:end], sin_old[start:end], gain, out=k_tile)
            else:
                k_tile = regain_k_rope_bhsd(k_slice, cos_old[start:end], sin_old[start:end], gain, out=None)
        else:
            k_tile = k_slice

        v_tile = v_old_bhsd[:, :, start:end, :]
        o_t, lse_t = sdpa_with_lse(q_bhsd, k_tile, v_tile, is_causal=False)
        if o_old_acc is None:
            o_old_acc, lse_old_acc = o_t, lse_t
        else:
            o_old_acc, lse_old_acc = merge_lse_2way(
                o_old_acc,
                lse_old_acc,
                o_t,
                lse_t,
                v_scale=None,
                layout="bhsd",
                out=(o_old_acc, lse_old_acc) if use_workspace else None,
            )

    # 3. Single fused online-softmax merge applying per-head v_scale ONCE to O_old
    out, _ = merge_lse_2way(
        o_old_acc,
        lse_old_acc,
        o_loc,
        lse_loc,
        v_scale=v_scale,
        layout="bhsd",
        out=(o_loc, lse_loc) if use_workspace else None,
    )
    return out


def dual_subspace_multi_zone_attn(
    q_bhsd: torch.Tensor,
    k_own_bhsd: torch.Tensor,
    v_own_bhsd: torch.Tensor,
    k_donor_bhsd: torch.Tensor,
    v_donor_bhsd: torch.Tensor,
    adapter: DualSubspaceAdapter | None = None,
    *,
    is_causal_own: bool = False,
    softmax_scale: float | None = None,
) -> torch.Tensor:
    """Exact dual-subspace attention merging immutable Donor KV and Own local KV via LSE merge.

    When ``adapter`` is provided (per-head ``cross_head=False``):
      - Projects ``Q_past = Q @ M_k^T`` once (O(Sq) compute, ZERO extra KV bytes)
      - Computes ``(O_donor, LSE_donor) = SDPA(Q_past, K_donor, V_donor)``
      - Projects ``O_donor_proj = O_donor @ M_v``
      - Merges ``(O_donor_proj, LSE_donor)`` with ``(O_own, LSE_own)`` via ``merge_lse_2way``
    Mathematically identical to global softmax over ``cat([K_donor @ M_k, K_own], [V_donor @ M_v, V_own])``.
    """
    if adapter is None:
        q_past = q_bhsd
    else:
        q_past = adapter.project_query(q_bhsd)

    o_don, lse_don = sdpa_with_lse(
        q_past, k_donor_bhsd, v_donor_bhsd, is_causal=False, softmax_scale=softmax_scale
    )
    if adapter is not None:
        o_don = adapter.project_donor_output(o_don)

    o_own, lse_own = sdpa_with_lse(
        q_bhsd, k_own_bhsd, v_own_bhsd, is_causal=is_causal_own, softmax_scale=softmax_scale
    )
    out, _ = merge_lse_2way(o_don, lse_don, o_own, lse_own, layout="bhsd")
    return out


# =============================================================================
# Sliding Multi-Zone FlashAttention with Exact Single-(O_tot, L_tot) Autograd
# =============================================================================


def _ensure_last_dim_contiguous(t: torch.Tensor) -> torch.Tensor:
    return t if t.stride(-1) == 1 else t.contiguous()


class SlidingTwoZoneFlashAttnFunc(torch.autograd.Function):
    """Exact 2-zone FlashAttention (B, S, H, D) saving ONLY ONE ``(O_tot, L_tot)`` for backward."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k1: torch.Tensor,
        v1: torch.Tensor,
        k2: torch.Tensor,
        v2: torch.Tensor,
        win1_left: int,
        softmax_scale: float | None,
        deterministic: bool,
    ) -> torch.Tensor:
        q = _ensure_last_dim_contiguous(q)
        k1 = _ensure_last_dim_contiguous(k1)
        v1 = _ensure_last_dim_contiguous(v1)
        k2 = _ensure_last_dim_contiguous(k2)
        v2 = _ensure_last_dim_contiguous(v2)

        if softmax_scale is None:
            softmax_scale = q.shape[-1] ** (-0.5)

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

        o_merged_padded, lse_merged = merge_lse_2way(
            o1.detach(), lse1.detach(), o2.detach(), lse2.detach(), layout="bshd"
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


class SlidingThreeZoneFlashAttnFunc(torch.autograd.Function):
    """Exact 3-zone FlashAttention (B, S, H, D) saving ONLY ONE ``(O_tot, L_tot)`` for backward."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k1: torch.Tensor,
        v1: torch.Tensor,
        k2: torch.Tensor,
        v2: torch.Tensor,
        k3: torch.Tensor,
        v3: torch.Tensor,
        win1_left: int,
        win2_left: int,
        softmax_scale: float | None,
        deterministic: bool,
    ) -> torch.Tensor:
        q = _ensure_last_dim_contiguous(q)
        k1 = _ensure_last_dim_contiguous(k1)
        v1 = _ensure_last_dim_contiguous(v1)
        k2 = _ensure_last_dim_contiguous(k2)
        v2 = _ensure_last_dim_contiguous(v2)
        k3 = _ensure_last_dim_contiguous(k3)
        v3 = _ensure_last_dim_contiguous(v3)

        if softmax_scale is None:
            softmax_scale = q.shape[-1] ** (-0.5)

        head_size_og = q.size(3)
        pad_d = (8 - head_size_og % 8) % 8
        if pad_d:
            q = F.pad(q, [0, pad_d])
            k1 = F.pad(k1, [0, pad_d])
            v1 = F.pad(v1, [0, pad_d])
            k2 = F.pad(k2, [0, pad_d])
            v2 = F.pad(v2, [0, pad_d])
            k3 = F.pad(k3, [0, pad_d])
            v3 = F.pad(v3, [0, pad_d])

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
            window_size_left=win2_left,
            window_size_right=0,
            softcap=0.0,
            alibi_slopes=None,
            return_softmax=False,
        )
        o3, lse3, _, rng3 = _wrapped_flash_attn_forward(
            q,
            k3,
            v3,
            0.0,
            softmax_scale,
            causal=True,
            window_size_left=-1,
            window_size_right=-1,
            softcap=0.0,
            alibi_slopes=None,
            return_softmax=False,
        )

        o_merged_padded, lse_merged = merge_lse_3way(
            o1.detach(), lse1.detach(), o2.detach(), lse2.detach(), o3.detach(), lse3.detach(), layout="bshd"
        )
        del o1, lse1, o2, lse2, o3, lse3

        if any(ctx.needs_input_grad):
            ctx.save_for_backward(
                q, k1, v1, k2, v2, k3, v3, o_merged_padded, lse_merged, rng1, rng2, rng3
            )
            ctx.win1_left = win1_left
            ctx.win2_left = win2_left
            ctx.softmax_scale = softmax_scale
            ctx.deterministic = deterministic
            ctx.head_size_og = head_size_og

        return o_merged_padded[..., :head_size_og] if pad_d else o_merged_padded

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        (
            q,
            k1,
            v1,
            k2,
            v2,
            k3,
            v3,
            o_merged_padded,
            lse_merged,
            rng1,
            rng2,
            rng3,
        ) = ctx.saved_tensors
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
            ctx.win2_left,
            0,
            0.0,
            None,
            ctx.deterministic,
            rng_state=rng2,
        )
        dq1.add_(dq2)
        del dq2

        dq3 = torch.empty_like(q, memory_format=torch.contiguous_format)
        dk3 = torch.empty_like(k3, memory_format=torch.contiguous_format)
        dv3 = torch.empty_like(v3, memory_format=torch.contiguous_format)
        _wrapped_flash_attn_backward(
            dout_padded,
            q,
            k3,
            v3,
            o_merged_padded,
            lse_merged,
            dq3,
            dk3,
            dv3,
            0.0,
            ctx.softmax_scale,
            True,
            -1,
            -1,
            0.0,
            None,
            ctx.deterministic,
            rng_state=rng3,
        )
        dq1.add_(dq3)
        del dq3

        if pad_d:
            dq1 = dq1[..., :head_size_og]
            dk1 = dk1[..., :head_size_og]
            dv1 = dv1[..., :head_size_og]
            dk2 = dk2[..., :head_size_og]
            dv2 = dv2[..., :head_size_og]
            dk3 = dk3[..., :head_size_og]
            dv3 = dv3[..., :head_size_og]

        return dq1, dk1, dv1, dk2, dv2, dk3, dv3, None, None, None, None


def _bottom_right_window_mask(
    q_len: int, k_len: int, win_left: int, device: torch.device
) -> torch.Tensor:
    """Boolean mask ``[q_len, k_len]`` matching FlashAttention ``causal=True, window=(win_left, 0)``."""
    offset = k_len - q_len
    q_pos = torch.arange(q_len, device=device).view(q_len, 1) + offset
    k_pos = torch.arange(k_len, device=device).view(1, k_len)
    mask = k_pos <= q_pos
    if win_left >= 0:
        mask = mask & (k_pos >= (q_pos - win_left))
    return mask


def _sdpa_multi_zone_attn(
    q: torch.Tensor,
    zones: list[Tuple[torch.Tensor, torch.Tensor, int]],
    softmax_scale: float | None = None,
) -> torch.Tensor:
    """Exact differentiable PyTorch reference multi-zone attention in ``[B, S, H, D]`` layout."""
    orig_dtype = q.dtype
    scale = (1.0 / math.sqrt(q.size(-1))) if softmax_scale is None else softmax_scale
    q_t = q.transpose(1, 2).float()  # [B, H, Q, D]
    num_q_heads = q_t.size(1)
    q_len = q_t.size(2)

    score_chunks = []
    v_chunks = []
    for km, vm, win_left in zones:
        kt = km.transpose(1, 2).float()
        vt = vm.transpose(1, 2).float()
        kt, vt = _expand_kv_heads_bhsd(num_q_heads, kt, vt)
        scores = torch.matmul(q_t, kt.transpose(-2, -1)) * scale
        mask = _bottom_right_window_mask(q_len, kt.size(2), win_left, q.device)
        scores = scores.masked_fill(~mask.unsqueeze(0).unsqueeze(0), float("-inf"))
        score_chunks.append(scores)
        v_chunks.append(vt)

    all_scores = torch.cat(score_chunks, dim=-1)
    all_v = torch.cat(v_chunks, dim=-2)
    probs = torch.softmax(all_scores, dim=-1)
    out = torch.matmul(probs, all_v)
    return out.transpose(1, 2).to(orig_dtype).contiguous()


def sliding_2zone_attn(
    q: torch.Tensor,
    k_curr_win: torch.Tensor,
    v_curr_win: torch.Tensor,
    k_far: torch.Tensor,
    v_far: torch.Tensor,
    window_size: int,
    softmax_scale: float | None = None,
    deterministic: bool = False,
) -> torch.Tensor:
    """Exact 2-zone sliding-window attention (B, S, H, D) with CUDA FA + CPU SDPA autograd."""
    win_left = window_size - 1
    if (
        _FLASH_ATTN_AVAILABLE
        and q.is_cuda
        and torch.cuda.get_device_capability(q.device)[0] >= 8
        and q.dtype in (torch.bfloat16, torch.float16)
    ):
        return SlidingTwoZoneFlashAttnFunc.apply(
            q,
            k_curr_win,
            v_curr_win,
            k_far,
            v_far,
            win_left,
            softmax_scale,
            deterministic,
        )
    return _sdpa_multi_zone_attn(
        q,
        [(k_curr_win, v_curr_win, win_left), (k_far, v_far, -1)],
        softmax_scale=softmax_scale,
    )


def sliding_3zone_attn(
    q: torch.Tensor,
    k_curr_win: torch.Tensor,
    v_curr_win: torch.Tensor,
    k_blend_win: torch.Tensor,
    v_blend_win: torch.Tensor,
    k_far: torch.Tensor,
    v_far: torch.Tensor,
    window_size: int,
    softmax_scale: float | None = None,
    deterministic: bool = False,
) -> torch.Tensor:
    """Exact 3-zone sliding-window attention (B, S, H, D) with CUDA FA + CPU SDPA autograd."""
    win_left = window_size - 1
    if (
        _FLASH_ATTN_AVAILABLE
        and q.is_cuda
        and torch.cuda.get_device_capability(q.device)[0] >= 8
        and q.dtype in (torch.bfloat16, torch.float16)
    ):
        return SlidingThreeZoneFlashAttnFunc.apply(
            q,
            k_curr_win,
            v_curr_win,
            k_blend_win,
            v_blend_win,
            k_far,
            v_far,
            win_left,
            win_left,
            softmax_scale,
            deterministic,
        )
    return _sdpa_multi_zone_attn(
        q,
        [
            (k_curr_win, v_curr_win, win_left),
            (k_blend_win, v_blend_win, win_left),
            (k_far, v_far, -1),
        ],
        softmax_scale=softmax_scale,
    )
