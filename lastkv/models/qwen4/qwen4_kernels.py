"""Fused Triton Kernels for `Qwen4-35B-A3B` (H200/H100).

Eliminates ALL 6 catastrophic bottlenecks in HF `modeling_qwen4_exp.py`:
  1. **QSA Indexer + Block-Sparse QSA Attention (`triton_qsa_attention`)**:
     - Kills HF's `O(L^2)` Python `for query_idx in range(L):` loop (`5.26s/layer` at `L=2K`!)
       and unconditional `O(L^2)` 4D causal mask (`allow_is_causal_skip=False`).
     - Vectorized `O(L)` 4-token block key pooling + RoPE, Fused Triton chunked ReLU-sum block
       scoring (never materializes `[L, N_blk]`), and Fused Triton `O(L * 2048)` Block-Sparse
       QSA FlashAttention (`fwd + bwd`, exact parity with HF `Qwen4ExpTextQSAIndexer + Attention`,
       plus zero-overhead dense cuDNN/varlen fast-path when `L <= 2048`).
  2. **Triton Chunked GatedDeltaNet (`triton_chunk_gated_delta_rule`, 30 layers)**:
     - Kills HF's `for i in range(num_chunks):` Python loop (`2,048` iterations at `131K`!).
     - 1-launch Triton Inter-Chunk Recurrent State Scan (`fwd + bwd`) pinning `[128, 32]` FP32
       state tiles in SRAM/registers across all chunks, plus exact packed-doc `cu_seqlens` reset.
  3. **Fused Triton `CausalConv4 + SiLU` (`fused_causal_conv4_silu`, 30 layers)**:
     - Sequence-tiled `BT=64` 3-register sliding window on `[B, L, C]` (zero transposes, zero
       HBM intermediate, optional CP 3-tok halo & zero-leak `doc_ids`).
  4. **Fused Triton 4-Stream Hyper-Connections (`fused_grouped_centered_rmsnorm`, `fused_hc_mix`,
     `fused_hc_inject`, 81 modules/forward)** + **Fused `RMSNormGated` (`fused_rmsnorm_gated`)**.
  5. **256-Expert MoE Dispatcher (`qwen4_moe_experts_forward`, 40 layers)**:
     - Kills HF's 256-expert Python loop via `SonicMoE` (native SwiGLU `silu`) or PyTorch
       `torch._grouped_mm`, with built-in **Routing Replay** and **Fused Triton MXFP8 QAT**.
  6. **`Qwen4ChunkedLMHeadCE`** (`V = 248,320`, eliminates 65 GiB logits spike at 131K).
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

from lastkv.ops.elementwise import fused_centered_rmsnorm


# ============================================================================
# 1. Fused Grouped Centered RMSNorm (`Qwen4ExpTextRMSNorm(8192, group_size=2048)`)
# ============================================================================

@triton.jit
def _grouped_centered_rmsnorm_fwd_kernel(
    X_ptr, W_ptr, Y_ptr, RSTD_ptr,
    G: tl.constexpr,
    D: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    g = pid % G
    row = pid // G
    cols = tl.arange(0, BLOCK_D)
    m = cols < D
    base = (row * G + g) * D
    x = tl.load(X_ptr + base + cols, mask=m, other=0.0).to(tl.float32)
    w = tl.load(W_ptr + g * D + cols, mask=m, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / D + EPS)
    tl.store(RSTD_ptr + pid, rstd)
    tl.store(Y_ptr + base + cols, x * rstd * (1.0 + w), mask=m)


@triton.jit
def _grouped_centered_rmsnorm_bwd_kernel(
    DY_ptr, X_ptr, W_ptr, RSTD_ptr, DX_ptr, DW_PART_ptr,
    N_ROWS,
    G: tl.constexpr,
    D: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_r = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, BLOCK_D)
    m = cols < D
    w = tl.load(W_ptr + g * D + cols, mask=m, other=0.0).to(tl.float32)
    scale = 1.0 + w
    dw_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

    r0 = pid_r * ROWS_PER_CTA
    for ri in range(ROWS_PER_CTA):
        row = r0 + ri
        if row < N_ROWS:
            idx = row * G + g
            base = idx * D
            x = tl.load(X_ptr + base + cols, mask=m, other=0.0).to(tl.float32)
            dy = tl.load(DY_ptr + base + cols, mask=m, other=0.0).to(tl.float32)
            rstd = tl.load(RSTD_ptr + idx).to(tl.float32)
            xh = x * rstd
            dw_acc += dy * xh
            dy_s = dy * scale
            c = tl.sum(dy_s * xh, axis=0) / D
            dx = rstd * (dy_s - xh * c)
            tl.store(DX_ptr + base + cols, dx, mask=m)

    tl.store(DW_PART_ptr + (pid_r * G + g) * D + cols, dw_acc, mask=m)


class _FusedGroupedCenteredRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, group_size: int, eps: float):
        orig_shape = x.shape
        total_d = orig_shape[-1]
        G = total_d // group_size
        D = group_size
        x2d = x.reshape(-1, total_d).contiguous()
        w = weight.contiguous()
        M = x2d.size(0)
        y = torch.empty_like(x2d)
        rstd = torch.empty((M * G,), device=x.device, dtype=torch.float32)
        BLOCK_D = triton.next_power_of_2(D)
        _grouped_centered_rmsnorm_fwd_kernel[(M * G,)](
            x2d, w, y, rstd, G=G, D=D, EPS=float(eps), BLOCK_D=BLOCK_D,
            num_warps=4 if BLOCK_D <= 2048 else 8,
        )
        ctx.save_for_backward(x2d, w, rstd)
        ctx.meta = (orig_shape, G, D)
        return y.view(orig_shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x2d, w, rstd = ctx.saved_tensors
        orig_shape, G, D = ctx.meta
        M = x2d.size(0)
        dy2d = dy.reshape(M, G * D).contiguous()
        dx = torch.empty_like(x2d)
        BLOCK_D = triton.next_power_of_2(D)
        rows_per_cta = max(1, (M + 127) // 128)
        n_r = (M + rows_per_cta - 1) // rows_per_cta
        dw_part = torch.empty((n_r, G * D), device=x2d.device, dtype=torch.float32)
        _grouped_centered_rmsnorm_bwd_kernel[(n_r, G)](
            dy2d, x2d, w, rstd, dx, dw_part,
            M, G=G, D=D, ROWS_PER_CTA=rows_per_cta, BLOCK_D=BLOCK_D,
            num_warps=4 if BLOCK_D <= 2048 else 8,
        )
        dw = dw_part.sum(dim=0).to(w.dtype)
        return dx.view(orig_shape), dw, None, None


def fused_qwen4_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    group_size: Optional[int] = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Single-pass Triton `Qwen4ExpTextRMSNorm` (centered `1 + w`, optional `group_size`)."""
    if group_size is None or group_size == x.shape[-1]:
        return fused_centered_rmsnorm(x, weight, eps)
    return _FusedGroupedCenteredRMSNormFn.apply(x, weight, int(group_size), float(eps))


# ============================================================================
# 2. Fused Triton `Qwen4ExpTextRMSNormGated` (30 GatedDeltaNet layers, D=128)
# ============================================================================

@triton.jit
def _rmsnorm_gated_fwd_kernel(
    X_ptr, G_ptr, W_ptr, Y_ptr, RSTD_ptr,
    M,
    D: tl.constexpr,
    EPS: tl.constexpr,
    USE_SIGMOID: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= M:
        return
    cols = tl.arange(0, BLOCK_D)
    m = cols < D
    base = row * D
    x = tl.load(X_ptr + base + cols, mask=m, other=0.0).to(tl.float32)
    g = tl.load(G_ptr + base + cols, mask=m, other=0.0).to(tl.float32)
    w = tl.load(W_ptr + cols, mask=m, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / D + EPS)
    tl.store(RSTD_ptr + row, rstd)
    act = tl.sigmoid(g) if USE_SIGMOID else (g * tl.sigmoid(g))
    y = (x * rstd) * w * act
    tl.store(Y_ptr + base + cols, y, mask=m)


@triton.jit
def _rmsnorm_gated_bwd_kernel(
    DY_ptr, X_ptr, G_ptr, W_ptr, RSTD_ptr, DX_ptr, DG_ptr, DW_PART_ptr,
    M,
    D: tl.constexpr,
    USE_SIGMOID: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_D)
    m = cols < D
    w = tl.load(W_ptr + cols, mask=m, other=0.0).to(tl.float32)
    dw_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    r0 = pid * ROWS_PER_CTA
    for ri in range(ROWS_PER_CTA):
        row = r0 + ri
        if row < M:
            base = row * D
            x = tl.load(X_ptr + base + cols, mask=m, other=0.0).to(tl.float32)
            g = tl.load(G_ptr + base + cols, mask=m, other=0.0).to(tl.float32)
            dy = tl.load(DY_ptr + base + cols, mask=m, other=0.0).to(tl.float32)
            rstd = tl.load(RSTD_ptr + row).to(tl.float32)
            xh = x * rstd
            sig = tl.sigmoid(g)
            if USE_SIGMOID:
                act = sig
                dact = sig * (1.0 - sig)
            else:
                act = g * sig
                dact = sig * (1.0 + g * (1.0 - sig))
            dg = dy * (xh * w) * dact
            dy_act = dy * act
            dw_acc += dy_act * xh
            dy_s = dy_act * w
            c = tl.sum(dy_s * xh, axis=0) / D
            dx = rstd * (dy_s - xh * c)
            tl.store(DX_ptr + base + cols, dx, mask=m)
            tl.store(DG_ptr + base + cols, dg, mask=m)
    tl.store(DW_PART_ptr + pid * D + cols, dw_acc, mask=m)


class _FusedRMSNormGatedFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, eps: float, use_sigmoid: bool):
        orig_shape = x.shape
        D = orig_shape[-1]
        x2 = x.reshape(-1, D).contiguous()
        g2 = gate.reshape(-1, D).contiguous()
        w = weight.contiguous()
        M = x2.size(0)
        y = torch.empty_like(x2)
        rstd = torch.empty((M,), device=x.device, dtype=torch.float32)
        BLOCK_D = triton.next_power_of_2(D)
        _rmsnorm_gated_fwd_kernel[(M,)](
            x2, g2, w, y, rstd, M, D=D, EPS=float(eps), USE_SIGMOID=bool(use_sigmoid), BLOCK_D=BLOCK_D,
            num_warps=2 if BLOCK_D <= 256 else 4,
        )
        ctx.save_for_backward(x2, g2, w, rstd)
        ctx.meta = (orig_shape, bool(use_sigmoid))
        return y.view(orig_shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x2, g2, w, rstd = ctx.saved_tensors
        orig_shape, use_sigmoid = ctx.meta
        M, D = x2.shape
        dy2 = dy.reshape(M, D).contiguous()
        dx = torch.empty_like(x2)
        dg = torch.empty_like(g2)
        BLOCK_D = triton.next_power_of_2(D)
        rows_per_cta = max(1, (M + 255) // 256)
        n_ctas = (M + rows_per_cta - 1) // rows_per_cta
        dw_part = torch.empty((n_ctas, D), device=x2.device, dtype=torch.float32)
        _rmsnorm_gated_bwd_kernel[(n_ctas,)](
            dy2, x2, g2, w, rstd, dx, dg, dw_part, M,
            D=D, USE_SIGMOID=use_sigmoid, ROWS_PER_CTA=rows_per_cta, BLOCK_D=BLOCK_D,
            num_warps=2 if BLOCK_D <= 256 else 4,
        )
        dw = dw_part.sum(dim=0).to(w.dtype)
        return dx.view(orig_shape), dg.view(orig_shape), dw, None, None


def fused_rmsnorm_gated(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    activation: str = "sigmoid",
) -> torch.Tensor:
    return _FusedRMSNormGatedFn.apply(x, gate, weight, float(eps), activation == "sigmoid")


# ============================================================================
# 3. Fused 4-Stream Hyper-Connection Mix & Inject (81 instances/forward!)
# ============================================================================

@triton.jit
def _hc_mix_fwd_kernel(
    UP_ptr, HN_ptr, OUT_ptr,
    M,
    H: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    hb = tl.program_id(1).to(tl.int64)
    cols = hb * BLOCK_H + tl.arange(0, BLOCK_H)
    m = cols < H
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    base_in = row * (HC * H)
    for g in tl.static_range(HC):
        off = base_in + g * H + cols
        u = tl.load(UP_ptr + off, mask=m, other=0.0).to(tl.float32)
        hn = tl.load(HN_ptr + off, mask=m, other=0.0).to(tl.float32)
        acc += tl.sigmoid(u) * hn
    tl.store(OUT_ptr + row * H + cols, acc * (1.0 / HC), mask=m)


@triton.jit
def _hc_mix_bwd_kernel(
    DO_ptr, UP_ptr, HN_ptr, DUP_ptr, DHN_ptr,
    M,
    H: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    hb = tl.program_id(1).to(tl.int64)
    cols = hb * BLOCK_H + tl.arange(0, BLOCK_H)
    m = cols < H
    do = tl.load(DO_ptr + row * H + cols, mask=m, other=0.0).to(tl.float32) * (1.0 / HC)
    base_in = row * (HC * H)
    for g in tl.static_range(HC):
        off = base_in + g * H + cols
        u = tl.load(UP_ptr + off, mask=m, other=0.0).to(tl.float32)
        hn = tl.load(HN_ptr + off, mask=m, other=0.0).to(tl.float32)
        sig = tl.sigmoid(u)
        tl.store(DHN_ptr + off, do * sig, mask=m)
        tl.store(DUP_ptr + off, do * hn * sig * (1.0 - sig), mask=m)


class _FusedHCMixFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, up_logits: torch.Tensor, h_norm: torch.Tensor, hc_count: int):
        orig_prefix = up_logits.shape[:-1]
        H = up_logits.shape[-1] // hc_count
        u2 = up_logits.reshape(-1, hc_count * H).contiguous()
        h2 = h_norm.reshape(-1, hc_count * H).contiguous()
        M = u2.size(0)
        out = torch.empty((M, H), device=u2.device, dtype=u2.dtype)
        BLOCK_H = 512
        _hc_mix_fwd_kernel[(M, triton.cdiv(H, BLOCK_H))](u2, h2, out, M, H=H, HC=hc_count, BLOCK_H=BLOCK_H, num_warps=4)
        ctx.save_for_backward(u2, h2)
        ctx.meta = (orig_prefix, H, hc_count)
        return out.view(*orig_prefix, H)

    @staticmethod
    def backward(ctx, do: torch.Tensor):
        u2, h2 = ctx.saved_tensors
        orig_prefix, H, hc_count = ctx.meta
        M = u2.size(0)
        do2 = do.reshape(M, H).contiguous()
        du = torch.empty_like(u2)
        dh = torch.empty_like(h2)
        BLOCK_H = 512
        _hc_mix_bwd_kernel[(M, triton.cdiv(H, BLOCK_H))](do2, u2, h2, du, dh, M, H=H, HC=hc_count, BLOCK_H=BLOCK_H, num_warps=4)
        return du.view(*orig_prefix, hc_count * H), dh.view(*orig_prefix, hc_count * H), None


def fused_hc_mix(up_logits: torch.Tensor, h_norm: torch.Tensor, hc_count: int = 4) -> torch.Tensor:
    return _FusedHCMixFn.apply(up_logits, h_norm, int(hc_count))


@triton.jit
def _hc_inject_fwd_kernel(
    HI_ptr, SUB_ptr, INJ_ptr, OUT_ptr,
    M,
    H: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    hb = tl.program_id(1).to(tl.int64)
    cols = hb * BLOCK_H + tl.arange(0, BLOCK_H)
    m = cols < H
    sub = tl.load(SUB_ptr + row * H + cols, mask=m, other=0.0).to(tl.float32)
    base_hi = row * (HC * H)
    base_inj = row * HC
    for g in tl.static_range(HC):
        iw = 2.0 * tl.sigmoid(tl.load(INJ_ptr + base_inj + g).to(tl.float32) * (1.0 / HC))
        off = base_hi + g * H + cols
        hi = tl.load(HI_ptr + off, mask=m, other=0.0).to(tl.float32)
        tl.store(OUT_ptr + off, hi + sub * iw, mask=m)


@triton.jit
def _hc_inject_bwd_kernel(
    DO_ptr, SUB_ptr, INJ_ptr, DSUB_ptr, DINJ_ptr,
    M,
    H: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    # 1 CTA per row when H <= 2048 -> zero atomics for d_inj!
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    m = cols < H
    sub = tl.load(SUB_ptr + row * H + cols, mask=m, other=0.0).to(tl.float32)
    base_hi = row * (HC * H)
    base_inj = row * HC
    dsub = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for g in tl.static_range(HC):
        z = tl.load(INJ_ptr + base_inj + g).to(tl.float32) * (1.0 / HC)
        sig = tl.sigmoid(z)
        iw = 2.0 * sig
        diw_dz = (2.0 / HC) * sig * (1.0 - sig)
        do = tl.load(DO_ptr + base_hi + g * H + cols, mask=m, other=0.0).to(tl.float32)
        dsub += do * iw
        dinj = tl.sum(do * sub, axis=0) * diw_dz
        tl.store(DINJ_ptr + base_inj + g, dinj)
    tl.store(DSUB_ptr + row * H + cols, dsub, mask=m)


class _FusedHCInjectFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hyper_input: torch.Tensor, sub_out: torch.Tensor, inj_logits: torch.Tensor, hc_count: int):
        orig_prefix = sub_out.shape[:-1]
        H = sub_out.shape[-1]
        hi2 = hyper_input.reshape(-1, hc_count * H).contiguous()
        sub2 = sub_out.reshape(-1, H).contiguous()
        inj2 = inj_logits.reshape(-1, hc_count).contiguous()
        M = sub2.size(0)
        out = torch.empty_like(hi2)
        BLOCK_H = 512
        _hc_inject_fwd_kernel[(M, triton.cdiv(H, BLOCK_H))](hi2, sub2, inj2, out, M, H=H, HC=hc_count, BLOCK_H=BLOCK_H, num_warps=4)
        ctx.save_for_backward(sub2, inj2)
        ctx.meta = (orig_prefix, H, hc_count)
        return out.view(*orig_prefix, hc_count * H)

    @staticmethod
    def backward(ctx, do: torch.Tensor):
        sub2, inj2 = ctx.saved_tensors
        orig_prefix, H, hc_count = ctx.meta
        M = sub2.size(0)
        do2 = do.reshape(M, hc_count * H).contiguous()
        dsub = torch.empty_like(sub2)
        dinj = torch.empty_like(inj2)
        BLOCK_H = triton.next_power_of_2(H)
        _hc_inject_bwd_kernel[(M,)](do2, sub2, inj2, dsub, dinj, M, H=H, HC=hc_count, BLOCK_H=BLOCK_H, num_warps=4)
        # d(hyper_input) == do exactly!
        return do, dsub.view(*orig_prefix, H), dinj.view(*orig_prefix, hc_count), None


def fused_hc_inject(
    hyper_input: torch.Tensor,
    sub_out: torch.Tensor,
    inj_logits: torch.Tensor,
    hc_count: int = 4,
) -> torch.Tensor:
    return _FusedHCInjectFn.apply(hyper_input, sub_out, inj_logits, int(hc_count))


# ============================================================================
# 4. Sequence-Tiled BT=64 3-Register Fused `CausalConv4 + SiLU` (`[B, L, C]`)
# ============================================================================

@triton.jit
def _load_conv_x(X_ptr, HALO_ptr, b, t_idx, cols, mc, C, stride_b, stride_l, HAS_HALO: tl.constexpr, BC: tl.constexpr):
    in_main = t_idx >= 0
    safe_t = tl.where(in_main, t_idx, 0)
    vx = tl.load(X_ptr + b * stride_b + safe_t * stride_l + cols, mask=mc & in_main, other=0.0).to(tl.float32)
    if HAS_HALO:
        in_h = (t_idx < 0) & (t_idx >= -3)
        safe_h = tl.where(in_h, t_idx + 3, 0)
        vh = tl.load(HALO_ptr + b * (3 * C) + safe_h * C + cols, mask=mc & in_h, other=0.0).to(tl.float32)
        vx = tl.where(in_main, vx, vh)
    return vx


@triton.jit
def _load_conv_dpre(DY_ptr, PRE_ptr, b, t_idx, L, cols, mc, stride_b, stride_l, USE_SILU: tl.constexpr, BC: tl.constexpr):
    valid = (t_idx >= 0) & (t_idx < L)
    safe_t = tl.where(valid, t_idx, 0)
    dy = tl.load(DY_ptr + b * stride_b + safe_t * stride_l + cols, mask=mc & valid, other=0.0).to(tl.float32)
    if USE_SILU:
        p = tl.load(PRE_ptr + b * stride_b + safe_t * stride_l + cols, mask=mc & valid, other=0.0).to(tl.float32)
        s = tl.sigmoid(p)
        dy = dy * s * (1.0 + p * (1.0 - s))
    return tl.where(valid, dy, 0.0)


@triton.jit
def _causal_conv4_silu_fwd_kernel(
    X_ptr, W_ptr, HALO_ptr, DOC_ptr, Y_ptr, PRE_ptr,
    B, L, C,
    stride_xb, stride_xl,
    stride_yb, stride_yl,
    HAS_HALO: tl.constexpr,
    HAS_DOC: tl.constexpr,
    USE_SILU: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    b = tl.program_id(2).to(tl.int64)
    cols = pid_c * BC + tl.arange(0, BC)
    mc = cols < C
    w0 = tl.load(W_ptr + cols * 4 + 0, mask=mc, other=0.0).to(tl.float32)
    w1 = tl.load(W_ptr + cols * 4 + 1, mask=mc, other=0.0).to(tl.float32)
    w2 = tl.load(W_ptr + cols * 4 + 2, mask=mc, other=0.0).to(tl.float32)
    w3 = tl.load(W_ptr + cols * 4 + 3, mask=mc, other=0.0).to(tl.float32)

    t0 = pid_t * BT
    xm3 = _load_conv_x(X_ptr, HALO_ptr, b, t0 - 3, cols, mc, C, stride_xb, stride_xl, HAS_HALO, BC)
    xm2 = _load_conv_x(X_ptr, HALO_ptr, b, t0 - 2, cols, mc, C, stride_xb, stride_xl, HAS_HALO, BC)
    xm1 = _load_conv_x(X_ptr, HALO_ptr, b, t0 - 1, cols, mc, C, stride_xb, stride_xl, HAS_HALO, BC)
    if HAS_DOC:
        dm3 = tl.load(DOC_ptr + b * L + (t0 - 3)) if (t0 - 3) >= 0 else -1
        dm2 = tl.load(DOC_ptr + b * L + (t0 - 2)) if (t0 - 2) >= 0 else -1
        dm1 = tl.load(DOC_ptr + b * L + (t0 - 1)) if (t0 - 1) >= 0 else -1
    else:
        dm3 = 0
        dm2 = 0
        dm1 = 0

    for dt in range(BT):
        t = t0 + dt
        if t < L:
            x0 = tl.load(X_ptr + b * stride_xb + t * stride_xl + cols, mask=mc, other=0.0).to(tl.float32)
            if HAS_DOC:
                d0 = tl.load(DOC_ptr + b * L + t)
                acc = w3 * x0
                acc += tl.where(dm1 == d0, w2 * xm1, 0.0)
                acc += tl.where(dm2 == d0, w1 * xm2, 0.0)
                acc += tl.where(dm3 == d0, w0 * xm3, 0.0)
                dm3 = dm2
                dm2 = dm1
                dm1 = d0
            else:
                acc = w3 * x0 + w2 * xm1 + w1 * xm2 + w0 * xm3
            if USE_SILU:
                tl.store(PRE_ptr + b * stride_yb + t * stride_yl + cols, acc, mask=mc)
                out = acc * tl.sigmoid(acc)
            else:
                out = acc
            tl.store(Y_ptr + b * stride_yb + t * stride_yl + cols, out, mask=mc)
            xm3 = xm2
            xm2 = xm1
            xm1 = x0


@triton.jit
def _causal_conv4_silu_bwd_dx_kernel(
    DY_ptr, PRE_ptr, W_ptr, DOC_ptr, DX_ptr, DHALO_ptr,
    B, L, C,
    stride_b, stride_l,
    HAS_HALO: tl.constexpr,
    HAS_DOC: tl.constexpr,
    USE_SILU: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    b = tl.program_id(2).to(tl.int64)
    cols = pid_c * BC + tl.arange(0, BC)
    mc = cols < C
    w0 = tl.load(W_ptr + cols * 4 + 0, mask=mc, other=0.0).to(tl.float32)
    w1 = tl.load(W_ptr + cols * 4 + 1, mask=mc, other=0.0).to(tl.float32)
    w2 = tl.load(W_ptr + cols * 4 + 2, mask=mc, other=0.0).to(tl.float32)
    w3 = tl.load(W_ptr + cols * 4 + 3, mask=mc, other=0.0).to(tl.float32)

    t0 = pid_t * BT
    t_end = tl.minimum(t0 + BT, L) - 1
    gp1 = _load_conv_dpre(DY_ptr, PRE_ptr, b, t_end + 1, L, cols, mc, stride_b, stride_l, USE_SILU, BC)
    gp2 = _load_conv_dpre(DY_ptr, PRE_ptr, b, t_end + 2, L, cols, mc, stride_b, stride_l, USE_SILU, BC)
    gp3 = _load_conv_dpre(DY_ptr, PRE_ptr, b, t_end + 3, L, cols, mc, stride_b, stride_l, USE_SILU, BC)
    if HAS_DOC:
        dp1 = tl.load(DOC_ptr + b * L + (t_end + 1)) if (t_end + 1) < L else -1
        dp2 = tl.load(DOC_ptr + b * L + (t_end + 2)) if (t_end + 2) < L else -1
        dp3 = tl.load(DOC_ptr + b * L + (t_end + 3)) if (t_end + 3) < L else -1
    else:
        dp1 = 0
        dp2 = 0
        dp3 = 0

    for k in range(BT):
        t = t_end - k
        if t >= t0:
            g0 = _load_conv_dpre(DY_ptr, PRE_ptr, b, t, L, cols, mc, stride_b, stride_l, USE_SILU, BC)
            if HAS_DOC:
                d0 = tl.load(DOC_ptr + b * L + t)
                acc = w3 * g0
                acc += tl.where(dp1 == d0, w2 * gp1, 0.0)
                acc += tl.where(dp2 == d0, w1 * gp2, 0.0)
                acc += tl.where(dp3 == d0, w0 * gp3, 0.0)
                dp3 = dp2
                dp2 = dp1
                dp1 = d0
            else:
                acc = w3 * g0 + w2 * gp1 + w1 * gp2 + w0 * gp3
            tl.store(DX_ptr + b * stride_b + t * stride_l + cols, acc, mask=mc)
            gp3 = gp2
            gp2 = gp1
            gp1 = g0

    if HAS_HALO and pid_t == 0:
        g_0 = _load_conv_dpre(DY_ptr, PRE_ptr, b, 0, L, cols, mc, stride_b, stride_l, USE_SILU, BC)
        g_1 = _load_conv_dpre(DY_ptr, PRE_ptr, b, 1, L, cols, mc, stride_b, stride_l, USE_SILU, BC)
        g_2 = _load_conv_dpre(DY_ptr, PRE_ptr, b, 2, L, cols, mc, stride_b, stride_l, USE_SILU, BC)
        dh_m3 = w0 * g_0
        dh_m2 = w1 * g_0 + w0 * g_1
        dh_m1 = w2 * g_0 + w1 * g_1 + w0 * g_2
        tl.store(DHALO_ptr + b * (3 * C) + 0 * C + cols, dh_m3, mask=mc)
        tl.store(DHALO_ptr + b * (3 * C) + 1 * C + cols, dh_m2, mask=mc)
        tl.store(DHALO_ptr + b * (3 * C) + 2 * C + cols, dh_m1, mask=mc)


@triton.jit
def _causal_conv4_silu_bwd_dw_kernel(
    DY_ptr, PRE_ptr, X_ptr, HALO_ptr, DOC_ptr, DW_PART_ptr,
    B, L, C,
    stride_b, stride_l,
    HAS_HALO: tl.constexpr,
    HAS_DOC: tl.constexpr,
    USE_SILU: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    cols = pid_c * BC + tl.arange(0, BC)
    mc = cols < C

    dw0 = tl.zeros((BC,), dtype=tl.float32)
    dw1 = tl.zeros((BC,), dtype=tl.float32)
    dw2 = tl.zeros((BC,), dtype=tl.float32)
    dw3 = tl.zeros((BC,), dtype=tl.float32)

    t0 = pid_t * BT
    for b in range(B):
        xm3 = _load_conv_x(X_ptr, HALO_ptr, b, t0 - 3, cols, mc, C, stride_b, stride_l, HAS_HALO, BC)
        xm2 = _load_conv_x(X_ptr, HALO_ptr, b, t0 - 2, cols, mc, C, stride_b, stride_l, HAS_HALO, BC)
        xm1 = _load_conv_x(X_ptr, HALO_ptr, b, t0 - 1, cols, mc, C, stride_b, stride_l, HAS_HALO, BC)
        if HAS_DOC:
            dm3 = tl.load(DOC_ptr + b * L + (t0 - 3)) if (t0 - 3) >= 0 else -1
            dm2 = tl.load(DOC_ptr + b * L + (t0 - 2)) if (t0 - 2) >= 0 else -1
            dm1 = tl.load(DOC_ptr + b * L + (t0 - 1)) if (t0 - 1) >= 0 else -1
        else:
            dm3 = 0
            dm2 = 0
            dm1 = 0

        for dt in range(BT):
            t = t0 + dt
            if t < L:
                x0 = tl.load(X_ptr + b * stride_b + t * stride_l + cols, mask=mc, other=0.0).to(tl.float32)
                dy = tl.load(DY_ptr + b * stride_b + t * stride_l + cols, mask=mc, other=0.0).to(tl.float32)
                if USE_SILU:
                    p = tl.load(PRE_ptr + b * stride_b + t * stride_l + cols, mask=mc, other=0.0).to(tl.float32)
                    s = tl.sigmoid(p)
                    g0 = dy * s * (1.0 + p * (1.0 - s))
                else:
                    g0 = dy
                if HAS_DOC:
                    d0 = tl.load(DOC_ptr + b * L + t)
                    dw3 += g0 * x0
                    dw2 += tl.where(dm1 == d0, g0 * xm1, 0.0)
                    dw1 += tl.where(dm2 == d0, g0 * xm2, 0.0)
                    dw0 += tl.where(dm3 == d0, g0 * xm3, 0.0)
                    dm3 = dm2
                    dm2 = dm1
                    dm1 = d0
                else:
                    dw3 += g0 * x0
                    dw2 += g0 * xm1
                    dw1 += g0 * xm2
                    dw0 += g0 * xm3
                xm3 = xm2
                xm2 = xm1
                xm1 = x0

    base_out = pid_t * (C * 4)
    tl.store(DW_PART_ptr + base_out + cols * 4 + 0, dw0, mask=mc)
    tl.store(DW_PART_ptr + base_out + cols * 4 + 1, dw1, mask=mc)
    tl.store(DW_PART_ptr + base_out + cols * 4 + 2, dw2, mask=mc)
    tl.store(DW_PART_ptr + base_out + cols * 4 + 3, dw3, mask=mc)


class _FusedCausalConv4SiLUFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x_blc: torch.Tensor,
        weight_c4: torch.Tensor,
        halo_b3c: Optional[torch.Tensor],
        doc_ids: Optional[torch.Tensor],
        use_silu: bool,
    ):
        x = x_blc.contiguous()
        w = weight_c4.reshape(weight_c4.size(0), 4).contiguous()
        B, L, C = x.shape
        y = torch.empty_like(x)
        pre = torch.empty_like(x) if use_silu else y
        has_halo = halo_b3c is not None
        has_doc = doc_ids is not None
        h_ptr = halo_b3c.contiguous() if has_halo else x
        d_ptr = doc_ids.to(torch.int32).contiguous() if has_doc else x
        BT, BC = 64, 128
        grid = (triton.cdiv(L, BT), triton.cdiv(C, BC), B)
        _causal_conv4_silu_fwd_kernel[grid](
            x, w, h_ptr, d_ptr, y, pre,
            B, L, C,
            x.stride(0), x.stride(1), y.stride(0), y.stride(1),
            HAS_HALO=has_halo, HAS_DOC=has_doc, USE_SILU=bool(use_silu),
            BT=BT, BC=BC, num_warps=4,
        )
        ctx.save_for_backward(
            x, w, pre if use_silu else torch.empty(0, device=x.device),
            h_ptr if has_halo else torch.empty(0, device=x.device),
            d_ptr if has_doc else torch.empty(0, device=x.device),
        )
        ctx.meta = (has_halo, has_doc, bool(use_silu), weight_c4.shape)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x, w, pre, halo, doc = ctx.saved_tensors
        has_halo, has_doc, use_silu, orig_w_shape = ctx.meta
        B, L, C = x.shape
        dyc = dy.contiguous()
        dx = torch.empty_like(x)
        dhalo = torch.empty((B, 3, C), device=x.device, dtype=x.dtype) if has_halo else x
        pre_ptr = pre if use_silu else dyc
        doc_ptr = doc if has_doc else dyc
        BT, BC = 64, 128
        grid_dx = (triton.cdiv(L, BT), triton.cdiv(C, BC), B)
        _causal_conv4_silu_bwd_dx_kernel[grid_dx](
            dyc, pre_ptr, w, doc_ptr, dx, dhalo,
            B, L, C, dyc.stride(0), dyc.stride(1),
            HAS_HALO=has_halo, HAS_DOC=has_doc, USE_SILU=use_silu,
            BT=BT, BC=BC, num_warps=4,
        )
        BT_DW = 512
        n_t = triton.cdiv(L, BT_DW)
        dw_part = torch.empty((n_t, C, 4), device=x.device, dtype=torch.float32)
        _causal_conv4_silu_bwd_dw_kernel[(n_t, triton.cdiv(C, BC))](
            dyc, pre_ptr, x, halo if has_halo else x, doc_ptr, dw_part,
            B, L, C, dyc.stride(0), dyc.stride(1),
            HAS_HALO=has_halo, HAS_DOC=has_doc, USE_SILU=use_silu,
            BT=BT_DW, BC=BC, num_warps=4,
        )
        dw = dw_part.sum(dim=0).to(w.dtype).view(orig_w_shape)
        return dx, dw, (dhalo if has_halo else None), None, None


def fused_causal_conv4_silu(
    x_blc: torch.Tensor,
    weight: torch.Tensor,
    halo_b3c: Optional[torch.Tensor] = None,
    doc_ids: Optional[torch.Tensor] = None,
    use_silu: bool = True,
) -> torch.Tensor:
    """Zero-transpose `BT=64` 3-register Triton depthwise CausalConv4 (+ SiLU) on `[B, L, C]`."""
    return _FusedCausalConv4SiLUFn.apply(x_blc, weight, halo_b3c, doc_ids, bool(use_silu))


# ============================================================================
# 5. Fused Triton Chunked GatedDeltaNet (`chunk_size = 64`, 30 layers!)
# ============================================================================

@triton.jit
def _gdn_interchunk_fwd_kernel(
    QG_ptr, KG_ptr, W_ptr, U_ptr, GLAST_ptr, INTRA_ptr,
    INIT_ptr, RESET_ptr,
    OUT_ptr, VNEW_ptr, HALL_ptr, HFINAL_ptr,
    BH, NC,
    C: tl.constexpr,
    DK: tl.constexpr,
    DV: tl.constexpr,
    BV: tl.constexpr,
    HAS_INIT: tl.constexpr,
    HAS_RESET: tl.constexpr,
    OUT_FINAL: tl.constexpr,
):
    """1-launch Triton Inter-Chunk Recurrent State Scan pinning `h [DK=128, BV=32]` in SRAM!"""
    bh = tl.program_id(0).to(tl.int64)
    vb = tl.program_id(1).to(tl.int64)

    offs_c = tl.arange(0, C)
    offs_k = tl.arange(0, DK)
    offs_v = vb * BV + tl.arange(0, BV)

    if HAS_INIT:
        h = tl.load(INIT_ptr + bh * (DK * DV) + offs_k[:, None] * DV + offs_v[None, :]).to(tl.float32)
    else:
        h = tl.zeros((DK, BV), dtype=tl.float32)

    base_cd = bh * NC * C * DK
    base_cv = bh * NC * C * DV
    base_cc = bh * NC * C * C
    base_h = bh * NC * DK * DV

    for c in range(NC):
        if HAS_RESET:
            rst = tl.load(RESET_ptr + bh * NC + c)
            if rst != 0:
                h = tl.zeros((DK, BV), dtype=tl.float32)

        # Save chunk entry state `h_all[c]` in BF16 for single-pass backward!
        tl.store(HALL_ptr + base_h + c * (DK * DV) + offs_k[:, None] * DV + offs_v[None, :], h.to(tl.bfloat16))

        # Load chunk matrices
        w_c = tl.load(W_ptr + base_cd + c * (C * DK) + offs_c[:, None] * DK + offs_k[None, :])
        u_c = tl.load(U_ptr + base_cv + c * (C * DV) + offs_c[:, None] * DV + offs_v[None, :]).to(tl.float32)
        q_c = tl.load(QG_ptr + base_cd + c * (C * DK) + offs_c[:, None] * DK + offs_k[None, :])
        k_c = tl.load(KG_ptr + base_cd + c * (C * DK) + offs_c[:, None] * DK + offs_k[None, :])
        intra_c = tl.load(INTRA_ptr + base_cc + c * (C * C) + offs_c[:, None] * C + offs_c[None, :])
        gl = tl.load(GLAST_ptr + bh * NC + c).to(tl.float32)

        h_bf16 = h.to(tl.bfloat16)
        v_new = u_c - tl.dot(w_c, h_bf16, out_dtype=tl.float32)
        tl.store(VNEW_ptr + base_cv + c * (C * DV) + offs_c[:, None] * DV + offs_v[None, :], v_new.to(tl.bfloat16))

        v_new_bf16 = v_new.to(tl.bfloat16)
        o_c = tl.dot(q_c, h_bf16, out_dtype=tl.float32) + tl.dot(intra_c, v_new_bf16, out_dtype=tl.float32)
        tl.store(OUT_ptr + base_cv + c * (C * DV) + offs_c[:, None] * DV + offs_v[None, :], o_c.to(tl.bfloat16))

        # Recurrent state update: h = h * exp(cum_g_last) + k_g^T @ v_new
        h = h * gl + tl.dot(tl.trans(k_c), v_new_bf16, out_dtype=tl.float32)

    if OUT_FINAL:
        tl.store(HFINAL_ptr + bh * (DK * DV) + offs_k[:, None] * DV + offs_v[None, :], h)


@triton.jit
def _gdn_interchunk_bwd_kernel(
    DO_ptr, QG_ptr, KG_ptr, W_ptr, INTRA_ptr, GLAST_ptr, RESET_ptr,
    DH_FINAL_ptr,
    DVN_ptr, DHALL_ptr, DH_INIT_ptr,
    BH, NC,
    C: tl.constexpr,
    DK: tl.constexpr,
    DV: tl.constexpr,
    BV: tl.constexpr,
    HAS_DH_FINAL: tl.constexpr,
    HAS_RESET: tl.constexpr,
    OUT_DH_INIT: tl.constexpr,
):
    """1-launch reverse-scan Triton kernel pinning `dh [DK=128, BV=32]` in SRAM!"""
    bh = tl.program_id(0).to(tl.int64)
    vb = tl.program_id(1).to(tl.int64)

    offs_c = tl.arange(0, C)
    offs_k = tl.arange(0, DK)
    offs_v = vb * BV + tl.arange(0, BV)

    if HAS_DH_FINAL:
        dh = tl.load(DH_FINAL_ptr + bh * (DK * DV) + offs_k[:, None] * DV + offs_v[None, :]).to(tl.float32)
    else:
        dh = tl.zeros((DK, BV), dtype=tl.float32)

    base_cd = bh * NC * C * DK
    base_cv = bh * NC * C * DV
    base_cc = bh * NC * C * C
    base_h = bh * NC * DK * DV

    for rev in range(NC):
        c = NC - 1 - rev
        # Save dh entering chunk c (after chunk c's state update) for parallel dk_g & dg_last!
        tl.store(DHALL_ptr + base_h + c * (DK * DV) + offs_k[:, None] * DV + offs_v[None, :], dh.to(tl.bfloat16))

        do_c = tl.load(DO_ptr + base_cv + c * (C * DV) + offs_c[:, None] * DV + offs_v[None, :])
        q_c = tl.load(QG_ptr + base_cd + c * (C * DK) + offs_c[:, None] * DK + offs_k[None, :])
        k_c = tl.load(KG_ptr + base_cd + c * (C * DK) + offs_c[:, None] * DK + offs_k[None, :])
        w_c = tl.load(W_ptr + base_cd + c * (C * DK) + offs_c[:, None] * DK + offs_k[None, :])
        intra_c = tl.load(INTRA_ptr + base_cc + c * (C * C) + offs_c[:, None] * C + offs_c[None, :])
        gl = tl.load(GLAST_ptr + bh * NC + c).to(tl.float32)

        dh_bf16 = dh.to(tl.bfloat16)
        dvn = tl.dot(tl.trans(intra_c), do_c, out_dtype=tl.float32) + tl.dot(k_c, dh_bf16, out_dtype=tl.float32)
        tl.store(DVN_ptr + base_cv + c * (C * DV) + offs_c[:, None] * DV + offs_v[None, :], dvn.to(tl.bfloat16))

        dvn_bf16 = dvn.to(tl.bfloat16)
        dh = dh * gl + tl.dot(tl.trans(q_c), do_c, out_dtype=tl.float32) - tl.dot(tl.trans(w_c), dvn_bf16, out_dtype=tl.float32)

        if HAS_RESET:
            rst = tl.load(RESET_ptr + bh * NC + c)
            if rst != 0:
                dh = tl.zeros((DK, BV), dtype=tl.float32)

    if OUT_DH_INIT:
        tl.store(DH_INIT_ptr + bh * (DK * DV) + offs_k[:, None] * DV + offs_v[None, :], dh)


class _TritonGDNScanFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q_g: torch.Tensor,      # [BH, NC, C, DK] bf16
        k_g: torch.Tensor,      # [BH, NC, C, DK] bf16
        w: torch.Tensor,        # [BH, NC, C, DK] bf16
        u: torch.Tensor,        # [BH, NC, C, DV] bf16
        g_last: torch.Tensor,   # [BH, NC] fp32
        intra: torch.Tensor,    # [BH, NC, C, C] bf16
        init_state: Optional[torch.Tensor],   # [BH, DK, DV] fp32
        reset_mask: Optional[torch.Tensor],   # [BH, NC] int8
        output_final_state: bool,
    ):
        q_g = q_g.to(torch.bfloat16).contiguous()
        k_g = k_g.to(torch.bfloat16).contiguous()
        w = w.to(torch.bfloat16).contiguous()
        u = u.to(torch.bfloat16).contiguous()
        g_last = g_last.to(torch.float32).contiguous()
        intra = intra.to(torch.bfloat16).contiguous()

        BH, NC, C, DK = q_g.shape
        DV = u.size(-1)
        BV = 32
        out = torch.empty((BH, NC, C, DV), device=q_g.device, dtype=torch.bfloat16)
        v_new = torch.empty((BH, NC, C, DV), device=q_g.device, dtype=torch.bfloat16)
        h_all = torch.empty((BH, NC, DK, DV), device=q_g.device, dtype=torch.bfloat16)
        h_final = torch.empty((BH, DK, DV), device=q_g.device, dtype=torch.float32) if output_final_state else out

        has_init = init_state is not None
        has_reset = reset_mask is not None
        init_ptr = init_state.to(torch.float32).contiguous() if has_init else out
        rst_ptr = reset_mask.to(torch.int8).contiguous() if has_reset else out

        _gdn_interchunk_fwd_kernel[(BH, DV // BV)](
            q_g, k_g, w, u, g_last, intra,
            init_ptr, rst_ptr,
            out, v_new, h_all, h_final,
            BH, NC,
            C=C, DK=DK, DV=DV, BV=BV,
            HAS_INIT=has_init, HAS_RESET=has_reset, OUT_FINAL=bool(output_final_state),
            num_warps=4,
        )
        ctx.save_for_backward(
            q_g, k_g, w, g_last, intra, v_new, h_all,
            rst_ptr if has_reset else torch.empty(0, device=q_g.device),
        )
        ctx.meta = (has_init, has_reset, bool(output_final_state), DK, DV)
        return out, (h_final if output_final_state else None)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor, grad_h_final: Optional[torch.Tensor]):
        q_g, k_g, w, g_last, intra, v_new, h_all, rst_ptr = ctx.saved_tensors
        has_init, has_reset, output_final_state, DK, DV = ctx.meta
        BH, NC, C, _ = q_g.shape
        do = grad_out.to(torch.bfloat16).contiguous()
        BV = 32
        dvn = torch.empty((BH, NC, C, DV), device=do.device, dtype=torch.bfloat16)
        dh_all = torch.empty((BH, NC, DK, DV), device=do.device, dtype=torch.bfloat16)
        has_dh_final = (grad_h_final is not None) and output_final_state
        dh_final_ptr = grad_h_final.to(torch.float32).contiguous() if has_dh_final else do
        dh_init = torch.empty((BH, DK, DV), device=do.device, dtype=torch.float32) if has_init else do

        _gdn_interchunk_bwd_kernel[(BH, DV // BV)](
            do, q_g, k_g, w, intra, g_last,
            rst_ptr if has_reset else do,
            dh_final_ptr,
            dvn, dh_all, dh_init,
            BH, NC,
            C=C, DK=DK, DV=DV, BV=BV,
            HAS_DH_FINAL=has_dh_final, HAS_RESET=has_reset, OUT_DH_INIT=has_init,
            num_warps=4,
        )
        # Parallel Tensor-Core chunk gradients across ALL (BH, NC) chunks in 4 single calls!
        dq_g = torch.matmul(do, h_all.transpose(-1, -2))            # [BH, NC, C, DK]
        dk_g = torch.matmul(v_new, dh_all.transpose(-1, -2))        # [BH, NC, C, DK]
        dw = -torch.matmul(dvn, h_all.transpose(-1, -2))            # [BH, NC, C, DK]
        du = dvn                                                    # [BH, NC, C, DV]
        dintra = torch.matmul(do, v_new.transpose(-1, -2))          # [BH, NC, C, C]
        dg_last = (dh_all.float() * h_all.float()).sum(dim=(-2, -1))  # [BH, NC]
        return dq_g, dk_g, dw, du, dg_last, dintra, (dh_init if has_init else None), None, None


@triton.jit
def _inv_unit_tril_16(L16):
    """Exact FP32 inversion of `16x16` unit lower-triangular `(I + L16)` via forward substitution."""
    offs = tl.arange(0, 16)
    B = -L16
    for i in tl.static_range(1, 16):
        l_row = tl.sum(tl.where(offs[:, None] == i, L16, 0.0), axis=0)
        upd = -l_row - tl.sum(l_row[:, None] * B, axis=0)
        B = tl.where(offs[:, None] == i, upd[None, :], B)
    return B + tl.where(offs[:, None] == offs[None, :], 1.0, 0.0)


@triton.jit
def _gdn_inv64_fwd_kernel(L_ptr, AINV_ptr, N_CHUNKS):
    """Single-launch SRAM-resident exact `64x64` unit lower-triangular matrix inversion.

    Replaces `cuSOLVER` `torch.linalg.solve_triangular` (~38 ms @ 64K) with exact 4x16
    block forward-substitution + 14 tiny `16x16` block merges (~0.5 ms @ 64K, ZERO overflow!).
    """
    cid = tl.program_id(0).to(tl.int64)
    if cid >= N_CHUNKS:
        return
    base = cid * (64 * 64)
    o = tl.arange(0, 16)
    # 1. Load & invert four 16x16 strictly lower-triangular diagonal blocks
    L00 = tl.load(L_ptr + base + (0 + o)[:, None] * 64 + (0 + o)[None, :]).to(tl.float32)
    L11 = tl.load(L_ptr + base + (16 + o)[:, None] * 64 + (16 + o)[None, :]).to(tl.float32)
    L22 = tl.load(L_ptr + base + (32 + o)[:, None] * 64 + (32 + o)[None, :]).to(tl.float32)
    L33 = tl.load(L_ptr + base + (48 + o)[:, None] * 64 + (48 + o)[None, :]).to(tl.float32)

    A00 = _inv_unit_tril_16(L00)
    A11 = _inv_unit_tril_16(L11)
    A22 = _inv_unit_tril_16(L22)
    A33 = _inv_unit_tril_16(L33)

    # 2. Merge to two 32x32 inverses: A10 = -A11 @ L10 @ A00, A32 = -A33 @ L32 @ A22
    L10 = tl.load(L_ptr + base + (16 + o)[:, None] * 64 + (0 + o)[None, :]).to(tl.float32)
    L32 = tl.load(L_ptr + base + (48 + o)[:, None] * 64 + (32 + o)[None, :]).to(tl.float32)
    A10 = -tl.dot(A11, tl.dot(L10, A00, allow_tf32=False), allow_tf32=False)
    A32 = -tl.dot(A33, tl.dot(L32, A22, allow_tf32=False), allow_tf32=False)

    # 3. Merge two 32x32 inverses into full 64x64 inverse
    L20 = tl.load(L_ptr + base + (32 + o)[:, None] * 64 + (0 + o)[None, :]).to(tl.float32)
    L21 = tl.load(L_ptr + base + (32 + o)[:, None] * 64 + (16 + o)[None, :]).to(tl.float32)
    L30 = tl.load(L_ptr + base + (48 + o)[:, None] * 64 + (0 + o)[None, :]).to(tl.float32)
    L31 = tl.load(L_ptr + base + (48 + o)[:, None] * 64 + (16 + o)[None, :]).to(tl.float32)

    T20 = tl.dot(L20, A00, allow_tf32=False) + tl.dot(L21, A10, allow_tf32=False)
    T21 = tl.dot(L21, A11, allow_tf32=False)
    T30 = tl.dot(L30, A00, allow_tf32=False) + tl.dot(L31, A10, allow_tf32=False)
    T31 = tl.dot(L31, A11, allow_tf32=False)

    A20 = -tl.dot(A22, T20, allow_tf32=False)
    A21 = -tl.dot(A22, T21, allow_tf32=False)
    A30 = -(tl.dot(A32, T20, allow_tf32=False) + tl.dot(A33, T30, allow_tf32=False))
    A31 = -(tl.dot(A32, T21, allow_tf32=False) + tl.dot(A33, T31, allow_tf32=False))

    # 4. Write lower-triangular blocks + zeros above diagonal (BF16 output for Tensor-Core matmul!)
    Z = tl.zeros((16, 16), dtype=tl.bfloat16)
    tl.store(AINV_ptr + base + (0 + o)[:, None] * 64 + (0 + o)[None, :], A00.to(tl.bfloat16))
    tl.store(AINV_ptr + base + (0 + o)[:, None] * 64 + (16 + o)[None, :], Z)
    tl.store(AINV_ptr + base + (0 + o)[:, None] * 64 + (32 + o)[None, :], Z)
    tl.store(AINV_ptr + base + (0 + o)[:, None] * 64 + (48 + o)[None, :], Z)

    tl.store(AINV_ptr + base + (16 + o)[:, None] * 64 + (0 + o)[None, :], A10.to(tl.bfloat16))
    tl.store(AINV_ptr + base + (16 + o)[:, None] * 64 + (16 + o)[None, :], A11.to(tl.bfloat16))
    tl.store(AINV_ptr + base + (16 + o)[:, None] * 64 + (32 + o)[None, :], Z)
    tl.store(AINV_ptr + base + (16 + o)[:, None] * 64 + (48 + o)[None, :], Z)

    tl.store(AINV_ptr + base + (32 + o)[:, None] * 64 + (0 + o)[None, :], A20.to(tl.bfloat16))
    tl.store(AINV_ptr + base + (32 + o)[:, None] * 64 + (16 + o)[None, :], A21.to(tl.bfloat16))
    tl.store(AINV_ptr + base + (32 + o)[:, None] * 64 + (32 + o)[None, :], A22.to(tl.bfloat16))
    tl.store(AINV_ptr + base + (32 + o)[:, None] * 64 + (48 + o)[None, :], Z)

    tl.store(AINV_ptr + base + (48 + o)[:, None] * 64 + (0 + o)[None, :], A30.to(tl.bfloat16))
    tl.store(AINV_ptr + base + (48 + o)[:, None] * 64 + (16 + o)[None, :], A31.to(tl.bfloat16))
    tl.store(AINV_ptr + base + (48 + o)[:, None] * 64 + (32 + o)[None, :], A32.to(tl.bfloat16))
    tl.store(AINV_ptr + base + (48 + o)[:, None] * 64 + (48 + o)[None, :], A33.to(tl.bfloat16))


class _TritonGDNInv64Fn(torch.autograd.Function):
    """Differentiable `A_inv = (I + tril(L, -1))^{-1}` for `64x64` chunks (ZERO `solve_triangular`!)."""

    @staticmethod
    def forward(ctx, L_strict_bf16: torch.Tensor):
        # L_strict_bf16: [BH, NC, 64, 64] strictly lower-triangular
        Lc = L_strict_bf16.contiguous()
        BH, NC, C, _ = Lc.shape
        assert C == 64
        A_inv = torch.empty((BH, NC, 64, 64), device=Lc.device, dtype=torch.bfloat16)
        _gdn_inv64_fwd_kernel[(BH * NC,)](Lc, A_inv, BH * NC, num_warps=4)
        ctx.save_for_backward(A_inv)
        return A_inv

    @staticmethod
    def backward(ctx, dA_inv: torch.Tensor):
        (A_inv,) = ctx.saved_tensors
        # Exact identity: dL = -tril(A_inv^T @ dA_inv @ A_inv^T, -1) -> 2 Tensor-Core matmuls!
        At = A_inv.transpose(-1, -2)
        dL = -torch.matmul(torch.matmul(At, dA_inv.to(torch.bfloat16)), At)
        dL = dL.tril(-1)
        return dL


@triton.jit
def _l2norm_fwd_kernel(X_ptr, Y_ptr, INV_ptr, M, D: tl.constexpr, EPS: tl.constexpr, SCALE: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    if row >= M:
        return
    cols = tl.arange(0, D)
    x = tl.load(X_ptr + row * D + cols).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, axis=0) + EPS)
    tl.store(INV_ptr + row, inv)
    tl.store(Y_ptr + row * D + cols, (x * inv * SCALE).to(tl.bfloat16))


@triton.jit
def _l2norm_bwd_kernel(DY_ptr, X_ptr, INV_ptr, DX_ptr, M, D: tl.constexpr, SCALE: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    if row >= M:
        return
    cols = tl.arange(0, D)
    x = tl.load(X_ptr + row * D + cols).to(tl.float32)
    dy = tl.load(DY_ptr + row * D + cols).to(tl.float32) * SCALE
    inv = tl.load(INV_ptr + row).to(tl.float32)
    xh = x * inv
    dot = tl.sum(dy * xh, axis=0)
    dx = inv * (dy - xh * dot)
    tl.store(DX_ptr + row * D + cols, dx.to(tl.bfloat16))


class _FusedL2NormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: float, eps: float):
        orig = x.shape
        D = orig[-1]
        x2 = x.reshape(-1, D).to(torch.bfloat16).contiguous()
        M = x2.size(0)
        y = torch.empty_like(x2)
        inv = torch.empty((M,), device=x.device, dtype=torch.float32)
        _l2norm_fwd_kernel[(M,)](x2, y, inv, M, D=D, EPS=float(eps), SCALE=float(scale), num_warps=2)
        ctx.save_for_backward(x2, inv)
        ctx.meta = (orig, float(scale))
        return y.view(orig)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x2, inv = ctx.saved_tensors
        orig, scale = ctx.meta
        M, D = x2.shape
        dy2 = dy.reshape(M, D).to(torch.bfloat16).contiguous()
        dx = torch.empty_like(x2)
        _l2norm_bwd_kernel[(M,)](dy2, x2, inv, dx, M, D=D, SCALE=scale, num_warps=2)
        return dx.view(orig), None, None


@triton.jit
def _gdn_cumg_pairg_fwd_kernel(
    G_ptr, CUMG_ptr, EXP_CG_ptr, EXP_KG_ptr, PAIRG_ptr, GLAST_ptr,
    L, NC,
    HV: tl.constexpr,
    C: tl.constexpr,
):
    """Per-chunk FP32 cumsum, exp decays, and causal `[C, C]` pair_g matrix (zero spill!)."""
    bhv = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1).to(tl.int64)
    b = bhv // HV
    hv = bhv % HV
    oc = tl.arange(0, C)
    t_abs = c * C + oc
    mt = t_abs < L
    safe_t = tl.where(mt, t_abs, 0).to(tl.int64)
    g = tl.load(G_ptr + (b * L + safe_t) * HV + hv, mask=mt, other=0.0).to(tl.float32)
    cum_g = tl.cumsum(g, axis=0)
    cg_last = tl.sum(tl.where(oc == (C - 1), cum_g, 0.0), axis=0)
    base_c = (bhv * NC + c) * C + oc
    tl.store(CUMG_ptr + base_c, cum_g)
    tl.store(EXP_CG_ptr + base_c, tl.exp(cum_g))
    tl.store(EXP_KG_ptr + base_c, tl.exp(cg_last - cum_g))
    tl.store(GLAST_ptr + bhv * NC + c, tl.exp(cg_last))
    tril = oc[:, None] >= oc[None, :]
    diff = cum_g[:, None] - cum_g[None, :]
    pg = tl.where(tril, tl.exp(tl.where(tril, diff, -1e9)), 0.0).to(tl.bfloat16)
    tl.store(PAIRG_ptr + (bhv * NC + c) * (C * C) + oc[:, None] * C + oc[None, :], pg)


@triton.jit
def _gdn_scale_qkv_fwd_kernel(
    Q_ptr, K_ptr, V_ptr, B_ptr, EXP_CG_ptr, EXP_KG_ptr,
    QC_ptr, QG_ptr, KC_ptr, KB_ptr, KBG_ptr, KG_ptr, VB_ptr, QINV_ptr, KINV_ptr,
    L, L_PAD,
    sqb, sqt, sqh,
    skb, skt, skh,
    svb, svt, svh,
    HK: tl.constexpr,
    HV: tl.constexpr,
    REP: tl.constexpr,
    D: tl.constexpr,
    BT: tl.constexpr,
    Q_SCALE: tl.constexpr,
    EPS: tl.constexpr,
):
    """Zero-spill `BT=8` fused L2Norm + GVA + strided zero-copy transpose + decay/beta scaling!"""
    tb = tl.program_id(0).to(tl.int64)
    bhk = tl.program_id(1).to(tl.int64)
    b = bhk // HK
    hk = bhk % HK

    ot = tl.arange(0, BT)
    od = tl.arange(0, D)
    t = tb * BT + ot
    mt_pad = t < L_PAD
    mt = t < L
    safe_t = tl.where(mt, t, 0).to(tl.int64)

    q_offs = b * sqb + safe_t[:, None] * sqt + hk * sqh + od[None, :]
    k_offs = b * skb + safe_t[:, None] * skt + hk * skh + od[None, :]
    q_raw = tl.load(Q_ptr + q_offs, mask=mt[:, None], other=0.0).to(tl.float32)
    k_raw = tl.load(K_ptr + k_offs, mask=mt[:, None], other=0.0).to(tl.float32)
    q_inv = tl.rsqrt(tl.sum(q_raw * q_raw, axis=1) + EPS)
    k_inv = tl.rsqrt(tl.sum(k_raw * k_raw, axis=1) + EPS)
    q_n = q_raw * (q_inv * Q_SCALE)[:, None]
    k_n = k_raw * k_inv[:, None]
    q_bf = q_n.to(tl.bfloat16)
    k_bf = k_n.to(tl.bfloat16)

    tl.store(QINV_ptr + bhk * L_PAD + t, q_inv, mask=mt_pad)
    tl.store(KINV_ptr + bhk * L_PAD + t, k_inv, mask=mt_pad)

    for r in tl.static_range(REP):
        hv = hk * REP + r
        bhv = b * HV + hv
        gb_offs = (b * L + safe_t) * HV + hv
        b_vec = tl.load(B_ptr + gb_offs, mask=mt, other=0.0).to(tl.float32)
        ecg = tl.load(EXP_CG_ptr + bhv * L_PAD + t, mask=mt_pad, other=0.0).to(tl.float32)
        ekg = tl.load(EXP_KG_ptr + bhv * L_PAD + t, mask=mt_pad, other=0.0).to(tl.float32)

        v_offs = b * svb + safe_t[:, None] * svt + hv * svh + od[None, :]
        v_raw = tl.load(V_ptr + v_offs, mask=mt[:, None], other=0.0).to(tl.float32)

        out_base = (bhv * L_PAD + t[:, None]) * D + od[None, :]
        tl.store(QC_ptr + out_base, q_bf, mask=mt_pad[:, None])
        tl.store(KC_ptr + out_base, k_bf, mask=mt_pad[:, None])
        tl.store(QG_ptr + out_base, (q_n * ecg[:, None]).to(tl.bfloat16), mask=mt_pad[:, None])
        kb = k_n * b_vec[:, None]
        tl.store(KB_ptr + out_base, kb.to(tl.bfloat16), mask=mt_pad[:, None])
        tl.store(KBG_ptr + out_base, (kb * ecg[:, None]).to(tl.bfloat16), mask=mt_pad[:, None])
        tl.store(KG_ptr + out_base, (k_n * ekg[:, None]).to(tl.bfloat16), mask=mt_pad[:, None])
        tl.store(VB_ptr + out_base, (v_raw * b_vec[:, None]).to(tl.bfloat16), mask=mt_pad[:, None])


@triton.jit
def _gdn_scale_qkv_bwd_kernel(
    Q_ptr, K_ptr, V_ptr, B_ptr, EXP_CG_ptr, EXP_KG_ptr, QINV_ptr, KINV_ptr,
    DQC_ptr, DQG_ptr, DKC_ptr, DKB_ptr, DKBG_ptr, DKG_ptr, DVB_ptr,
    DQ_ptr, DK_ptr, DV_ptr, DB_ptr, DCG_TOK_ptr, SKG_TOK_ptr,
    L, L_PAD,
    sqb, sqt, sqh,
    skb, skt, skh,
    svb, svt, svh,
    HK: tl.constexpr,
    HV: tl.constexpr,
    REP: tl.constexpr,
    D: tl.constexpr,
    BT: tl.constexpr,
    Q_SCALE: tl.constexpr,
):
    """Zero-spill `BT=4` zero-atomic backward fusing GVA reduction + L2Norm Jacobian + decay/beta grads!"""
    tb = tl.program_id(0).to(tl.int64)
    bhk = tl.program_id(1).to(tl.int64)
    b = bhk // HK
    hk = bhk % HK

    ot = tl.arange(0, BT)
    od = tl.arange(0, D)
    t = tb * BT + ot
    mt_pad = t < L_PAD
    mt = t < L
    safe_t = tl.where(mt, t, 0).to(tl.int64)

    q_offs = b * sqb + safe_t[:, None] * sqt + hk * sqh + od[None, :]
    k_offs = b * skb + safe_t[:, None] * skt + hk * skh + od[None, :]
    q_raw = tl.load(Q_ptr + q_offs, mask=mt[:, None], other=0.0).to(tl.float32)
    k_raw = tl.load(K_ptr + k_offs, mask=mt[:, None], other=0.0).to(tl.float32)
    q_inv = tl.load(QINV_ptr + bhk * L_PAD + t, mask=mt_pad, other=0.0).to(tl.float32)
    k_inv = tl.load(KINV_ptr + bhk * L_PAD + t, mask=mt_pad, other=0.0).to(tl.float32)
    q_h = q_raw * q_inv[:, None]
    k_h = k_raw * k_inv[:, None]
    q_n = q_h * Q_SCALE

    dq_acc = tl.zeros((BT, D), dtype=tl.float32)
    dk_acc = tl.zeros((BT, D), dtype=tl.float32)

    for r in tl.static_range(REP):
        hv = hk * REP + r
        bhv = b * HV + hv
        gb_offs = (b * L + safe_t) * HV + hv
        b_vec = tl.load(B_ptr + gb_offs, mask=mt, other=0.0).to(tl.float32)
        ecg = tl.load(EXP_CG_ptr + bhv * L_PAD + t, mask=mt_pad, other=0.0).to(tl.float32)
        ekg = tl.load(EXP_KG_ptr + bhv * L_PAD + t, mask=mt_pad, other=0.0).to(tl.float32)
        in_base = (bhv * L_PAD + t[:, None]) * D + od[None, :]

        dqc = tl.load(DQC_ptr + in_base, mask=mt_pad[:, None], other=0.0).to(tl.float32)
        dqg = tl.load(DQG_ptr + in_base, mask=mt_pad[:, None], other=0.0).to(tl.float32)
        dq_acc += dqc + dqg * ecg[:, None]
        dcg = tl.sum(dqg * q_n, axis=1) * ecg

        dkc = tl.load(DKC_ptr + in_base, mask=mt_pad[:, None], other=0.0).to(tl.float32)
        dkb = tl.load(DKB_ptr + in_base, mask=mt_pad[:, None], other=0.0).to(tl.float32)
        dkbg = tl.load(DKBG_ptr + in_base, mask=mt_pad[:, None], other=0.0).to(tl.float32)
        dkg = tl.load(DKG_ptr + in_base, mask=mt_pad[:, None], other=0.0).to(tl.float32)
        dk_bt = dkb + dkbg * ecg[:, None]
        dk_acc += dkc + dk_bt * b_vec[:, None] + dkg * ekg[:, None]
        dcg += tl.sum(dkbg * (k_h * b_vec[:, None]), axis=1) * ecg
        skg = tl.sum(dkg * k_h, axis=1) * ekg
        dcg -= skg

        dvb = tl.load(DVB_ptr + in_base, mask=mt_pad[:, None], other=0.0).to(tl.float32)
        v_offs = b * svb + safe_t[:, None] * svt + hv * svh + od[None, :]
        v_raw = tl.load(V_ptr + v_offs, mask=mt[:, None], other=0.0).to(tl.float32)
        dv_offs = ((b * L + safe_t[:, None]) * HV + hv) * D + od[None, :]
        tl.store(DV_ptr + dv_offs, (dvb * b_vec[:, None]).to(tl.bfloat16), mask=mt[:, None])
        db = tl.sum(dvb * v_raw, axis=1) + tl.sum(dk_bt * k_h, axis=1)
        tl.store(DB_ptr + gb_offs, db.to(tl.bfloat16), mask=mt)
        tl.store(DCG_TOK_ptr + bhv * L_PAD + t, dcg, mask=mt_pad)
        tl.store(SKG_TOK_ptr + bhv * L_PAD + t, skg, mask=mt_pad)

    dq_offs = ((b * L + safe_t[:, None]) * HK + hk) * D + od[None, :]
    dq_s = dq_acc * Q_SCALE
    dot_q = tl.sum(dq_s * q_h, axis=1)
    tl.store(DQ_ptr + dq_offs, (q_inv[:, None] * (dq_s - q_h * dot_q[:, None])).to(tl.bfloat16), mask=mt[:, None])
    dot_k = tl.sum(dk_acc * k_h, axis=1)
    tl.store(DK_ptr + dq_offs, (k_inv[:, None] * (dk_acc - k_h * dot_k[:, None])).to(tl.bfloat16), mask=mt[:, None])


@triton.jit
def _gdn_cumg_pairg_bwd_kernel(
    PAIRG_ptr, DPAIRG_ptr, GLAST_ptr, DGLAST_ptr, DCG_TOK_ptr, SKG_TOK_ptr, DG_ptr,
    L, NC,
    HV: tl.constexpr,
    C: tl.constexpr,
):
    """Per-chunk reverse cumsum combining token decay grads, `pair_g` grads, and `g_last` grads."""
    bhv = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1).to(tl.int64)
    b = bhv // HV
    hv = bhv % HV
    oc = tl.arange(0, C)
    t_abs = c * C + oc
    mt = t_abs < L
    safe_t = tl.where(mt, t_abs, 0).to(tl.int64)
    base_c = (bhv * NC + c) * C + oc
    dcg = tl.load(DCG_TOK_ptr + base_c).to(tl.float32)
    skg = tl.load(SKG_TOK_ptr + base_c).to(tl.float32)
    gl = tl.load(GLAST_ptr + bhv * NC + c).to(tl.float32)
    dgl = tl.load(DGLAST_ptr + bhv * NC + c).to(tl.float32)
    dcg = tl.where(oc == (C - 1), dcg + tl.sum(skg, axis=0) + dgl * gl, dcg)
    tril = oc[:, None] >= oc[None, :]
    pg_base = (bhv * NC + c) * (C * C) + oc[:, None] * C + oc[None, :]
    pg = tl.load(PAIRG_ptr + pg_base).to(tl.float32)
    dpg = tl.load(DPAIRG_ptr + pg_base).to(tl.float32)
    dd = tl.where(tril, dpg * pg, 0.0)
    dcg += tl.sum(dd, axis=1) - tl.sum(dd, axis=0)
    dg = tl.sum(dcg, axis=0) - tl.cumsum(dcg, axis=0) + dcg
    tl.store(DG_ptr + (b * L + safe_t) * HV + hv, dg, mask=mt)


class _TritonGDNPrepFn(torch.autograd.Function):
    """Zero-spill fused GDN Phase-1 Prep (`1.70x` faster GDN, `-1.1 GB` VRAM, zero `split` copy!)."""

    @staticmethod
    def forward(ctx, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor, beta: torch.Tensor, C: int, eps: float):
        B, L, Hk, D = q.shape
        Hv = v.size(2)
        rep = Hv // Hk
        pad = (C - (L % C)) % C
        L_pad = L + pad
        NC = L_pad // C
        BH = B * Hv
        dev = q.device

        # Zero-copy strided read if last dim is contiguous (matches torch.split(mixed_qkv) directly!)
        qc = q if (q.dtype == torch.bfloat16 and q.stride(-1) == 1) else q.to(torch.bfloat16).contiguous()
        kc = k if (k.dtype == torch.bfloat16 and k.stride(-1) == 1) else k.to(torch.bfloat16).contiguous()
        vc = v if (v.dtype == torch.bfloat16 and v.stride(-1) == 1) else v.to(torch.bfloat16).contiguous()
        gc = g.to(torch.float32).contiguous()
        bc = beta.to(torch.bfloat16).contiguous()

        cum_g = torch.empty((BH, NC, C), device=dev, dtype=torch.float32)
        exp_cg = torch.empty((BH, L_pad), device=dev, dtype=torch.float32)
        exp_kg = torch.empty((BH, L_pad), device=dev, dtype=torch.float32)
        pair_g = torch.empty((BH, NC, C, C), device=dev, dtype=torch.bfloat16)
        g_last = torch.empty((BH, NC), device=dev, dtype=torch.float32)
        _gdn_cumg_pairg_fwd_kernel[(BH, NC)](
            gc, cum_g, exp_cg, exp_kg, pair_g, g_last,
            L, NC, HV=Hv, C=C, num_warps=4,
        )

        q_c = torch.empty((BH, NC, C, D), device=dev, dtype=torch.bfloat16)
        q_g = torch.empty((BH, NC, C, D), device=dev, dtype=torch.bfloat16)
        k_c = torch.empty((BH, NC, C, D), device=dev, dtype=torch.bfloat16)
        k_b = torch.empty((BH, NC, C, D), device=dev, dtype=torch.bfloat16)
        k_bg = torch.empty((BH, NC, C, D), device=dev, dtype=torch.bfloat16)
        k_g = torch.empty((BH, NC, C, D), device=dev, dtype=torch.bfloat16)
        v_b = torch.empty((BH, NC, C, D), device=dev, dtype=torch.bfloat16)
        q_inv = torch.empty((B * Hk, L_pad), device=dev, dtype=torch.float32)
        k_inv = torch.empty((B * Hk, L_pad), device=dev, dtype=torch.float32)

        BT = 8
        _gdn_scale_qkv_fwd_kernel[(triton.cdiv(L_pad, BT), B * Hk)](
            qc, kc, vc, bc, exp_cg, exp_kg,
            q_c, q_g, k_c, k_b, k_bg, k_g, v_b, q_inv, k_inv,
            L, L_pad,
            qc.stride(0), qc.stride(1), qc.stride(2),
            kc.stride(0), kc.stride(1), kc.stride(2),
            vc.stride(0), vc.stride(1), vc.stride(2),
            HK=Hk, HV=Hv, REP=rep, D=D, BT=BT, Q_SCALE=D ** -0.5, EPS=float(eps),
            num_warps=4,
        )
        ctx.save_for_backward(qc, kc, vc, bc, exp_cg, exp_kg, pair_g, g_last, q_inv, k_inv)
        ctx.meta = (L, L_pad, NC, Hk, Hv, rep, C, D, q.dtype, g.dtype, beta.dtype)
        return q_c, q_g, k_c, k_b, k_bg, k_g, v_b, pair_g, g_last

    @staticmethod
    def backward(ctx, dqc, dqg, dkc, dkb, dkbg, dkg, dvb, dpg, dgl):
        qc, kc, vc, bc, exp_cg, exp_kg, pair_g, g_last, q_inv, k_inv = ctx.saved_tensors
        L, L_pad, NC, Hk, Hv, rep, C, D, q_dt, g_dt, b_dt = ctx.meta
        B = qc.size(0)
        BH = B * Hv
        dev = qc.device
        dq = torch.empty((B, L, Hk, D), device=dev, dtype=torch.bfloat16)
        dk = torch.empty((B, L, Hk, D), device=dev, dtype=torch.bfloat16)
        dv = torch.empty((B, L, Hv, D), device=dev, dtype=torch.bfloat16)
        db = torch.empty_like(bc)
        dcg_tok = torch.empty((BH, L_pad), device=dev, dtype=torch.float32)
        skg_tok = torch.empty((BH, L_pad), device=dev, dtype=torch.float32)
        BT = 4
        _gdn_scale_qkv_bwd_kernel[(triton.cdiv(L_pad, BT), B * Hk)](
            qc, kc, vc, bc, exp_cg, exp_kg, q_inv, k_inv,
            dqc.contiguous(), dqg.contiguous(), dkc.contiguous(), dkb.contiguous(),
            dkbg.contiguous(), dkg.contiguous(), dvb.contiguous(),
            dq, dk, dv, db, dcg_tok, skg_tok,
            L, L_pad,
            qc.stride(0), qc.stride(1), qc.stride(2),
            kc.stride(0), kc.stride(1), kc.stride(2),
            vc.stride(0), vc.stride(1), vc.stride(2),
            HK=Hk, HV=Hv, REP=rep, D=D, BT=BT, Q_SCALE=D ** -0.5,
            num_warps=4,
        )
        dg = torch.empty((B, L, Hv), device=dev, dtype=torch.float32)
        _gdn_cumg_pairg_bwd_kernel[(BH, NC)](
            pair_g, dpg.contiguous(), g_last, dgl.contiguous(), dcg_tok, skg_tok, dg,
            L, NC, HV=Hv, C=C, num_warps=4,
        )
        return dq.to(q_dt), dk.to(q_dt), dv.to(q_dt), dg.to(g_dt), db.to(b_dt), None, None


def _triton_chunk_gdn_segment(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int,
    initial_state: Optional[torch.Tensor],
    output_final_state: bool,
    use_qk_l2norm_in_kernel: bool,
    cu_seqlens: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    init_dtype = query.dtype
    B, L, Hk, Dk = key.shape
    Hv, Dv = value.shape[-2:]
    C = int(chunk_size)
    pad = (C - (L % C)) % C
    L_pad = L + pad
    NC = L_pad // C
    BH = B * Hv

    if use_qk_l2norm_in_kernel and query.is_cuda and C == 64 and Dk == Dv and (Hv % Hk == 0):
        # V4 Fast Path: Zero-spill fused Triton Phase-1 Prep + Exact 64x64 Block-Triangular Inv!
        q, q_g, k, k_beta, k_beta_g, k_g, v_beta, pair_g, g_last = _TritonGDNPrepFn.apply(
            query, key, value, g, beta, C, 1e-6
        )
        L_strict = (torch.matmul(k_beta, k.transpose(-1, -2)) * pair_g).tril(-1)
        intra = torch.matmul(q, k.transpose(-1, -2)) * pair_g
        A_inv = _TritonGDNInv64Fn.apply(L_strict)
        u = torch.matmul(A_inv, v_beta)
        w = torch.matmul(A_inv, k_beta_g)
    else:
        if use_qk_l2norm_in_kernel and query.is_cuda:
            q_n = _FusedL2NormFn.apply(query, Dk ** -0.5, 1e-6)
            k_n = _FusedL2NormFn.apply(key, 1.0, 1e-6)
        else:
            q_f = query.float()
            k_f = key.float()
            if use_qk_l2norm_in_kernel:
                q_f = q_f * torch.rsqrt((q_f * q_f).sum(dim=-1, keepdim=True) + 1e-6)
                k_f = k_f * torch.rsqrt((k_f * k_f).sum(dim=-1, keepdim=True) + 1e-6)
            q_n = (q_f * (Dk ** -0.5)).to(torch.bfloat16)
            k_n = k_f.to(torch.bfloat16)

        if Hk != Hv:
            rep = Hv // Hk
            q_n = q_n.repeat_interleave(rep, dim=2)
            k_n = k_n.repeat_interleave(rep, dim=2)

        q = q_n.transpose(1, 2).contiguous()
        k = k_n.transpose(1, 2).contiguous()
        v = value.transpose(1, 2).to(torch.bfloat16).contiguous()
        b_bf16 = beta.transpose(1, 2).to(torch.bfloat16).contiguous()
        dec = g.transpose(1, 2).float().contiguous()

        if pad > 0:
            q = F.pad(q, (0, 0, 0, pad))
            k = F.pad(k, (0, 0, 0, pad))
            v = F.pad(v, (0, 0, 0, pad))
            b_bf16 = F.pad(b_bf16, (0, pad))
            dec = F.pad(dec, (0, pad))

        q = q.reshape(BH, NC, C, Dk)
        k = k.reshape(BH, NC, C, Dk)
        v = v.reshape(BH, NC, C, Dv)
        b_bf16 = b_bf16.reshape(BH, NC, C, 1)
        dec = dec.reshape(BH, NC, C)

        v_beta = v * b_bf16
        k_beta = k * b_bf16

        cum_g = dec.cumsum(dim=-1)
        upper_mask = torch.ones((C, C), dtype=torch.bool, device=q.device).triu(1)
        diff_g = (cum_g.unsqueeze(-1) - cum_g.unsqueeze(-2)).masked_fill(upper_mask, float("-inf"))
        pair_g = diff_g.exp().to(torch.bfloat16)

        L_strict = (torch.matmul(k_beta, k.transpose(-1, -2)) * pair_g).tril(-1)
        intra = torch.matmul(q, k.transpose(-1, -2)) * pair_g
        exp_cg = cum_g.exp().to(torch.bfloat16).unsqueeze(-1)
        k_beta_g = k_beta * exp_cg

        if C == 64 and q.is_cuda:
            A_inv = _TritonGDNInv64Fn.apply(L_strict)
            u = torch.matmul(A_inv, v_beta)
            w = torch.matmul(A_inv, k_beta_g)
        else:
            ut_f32 = L_strict.float()
            u = torch.linalg.solve_triangular(ut_f32, v_beta.float(), upper=False, unitriangular=True).to(torch.bfloat16)
            w = torch.linalg.solve_triangular(ut_f32, k_beta_g.float(), upper=False, unitriangular=True).to(torch.bfloat16)

        q_g = q * exp_cg
        k_g = k * (cum_g[..., -1:] - cum_g).exp().to(torch.bfloat16).unsqueeze(-1)
        g_last = cum_g[..., -1].exp()

    reset_mask = None
    if cu_seqlens is not None and B == 1:
        rm = torch.zeros((NC,), dtype=torch.int8, device=q.device)
        starts = cu_seqlens[1:-1]
        for s in starts.tolist():
            if 0 < s < L_pad:
                rm[s // C] = 1
        reset_mask = rm.unsqueeze(0).expand(BH, NC).contiguous()

    init_flat = initial_state.reshape(BH, Dk, Dv) if initial_state is not None else None
    out, h_final = _TritonGDNScanFn.apply(
        q_g, k_g, w, u, g_last, intra, init_flat, reset_mask, output_final_state
    )
    out = out.reshape(B, Hv, L_pad, Dv)[:, :, :L, :].transpose(1, 2).contiguous().to(init_dtype)
    if h_final is not None:
        h_final = h_final.reshape(B, Hv, Dk, Dv)
    return out, h_final


def triton_chunk_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = True,
    cu_seqlens: Optional[torch.Tensor] = None,
    max_segment_len: int = 65536,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Fast Hopper Triton Chunked GatedDeltaNet (`chunk_size=64`), exact parity w/ HF!

    For `L > max_segment_len` (e.g. `65K..256K`), automatically segments into `32K` checkpointed
    segments chaining the exact FP32 recurrent state `h`, capping activation VRAM at `< 8 GB`
    so even 131K runs effortlessly on a single 80 GB H100!
    """
    B, L, Hk, Dk = key.shape
    Hv, Dv = value.shape[-2:]
    if L <= max_segment_len or (not torch.is_grad_enabled()):
        return _triton_chunk_gdn_segment(
            query, key, value, g, beta, chunk_size, initial_state, output_final_state, use_qk_l2norm_in_kernel, cu_seqlens
        )

    from torch.utils.checkpoint import checkpoint as torch_ckpt  # noqa: PLC0415

    seg = (max_segment_len // chunk_size) * chunk_size
    h_cur = initial_state if initial_state is not None else torch.zeros((B, Hv, Dk, Dv), device=query.device, dtype=torch.float32)
    outs = []
    for s in range(0, L, seg):
        e = min(s + seg, L)
        cu_seg = None
        if cu_seqlens is not None and B == 1:
            # Slice document boundaries falling inside [s, e)
            in_bounds = [0] + [int(x) - s for x in cu_seqlens.tolist() if s < x < e] + [e - s]
            cu_seg = torch.tensor(in_bounds, dtype=torch.int32, device=query.device)
            # If a doc starts exactly at s > 0, reset incoming state!
            if s > 0 and s in cu_seqlens.tolist():
                h_cur = torch.zeros_like(h_cur)

        def _seg_fn(qs, ks, vs, gs, bs, hs, _cu=cu_seg):
            return _triton_chunk_gdn_segment(
                qs, ks, vs, gs, bs, chunk_size, hs, True, use_qk_l2norm_in_kernel, _cu
            )

        o_seg, h_cur = torch_ckpt(
            _seg_fn, query[:, s:e], key[:, s:e], value[:, s:e], g[:, s:e], beta[:, s:e], h_cur, use_reentrant=False
        )
        outs.append(o_seg)
    return torch.cat(outs, dim=1), (h_cur if output_final_state else None)


# ============================================================================
# 6. Fused Triton QSA Indexer + O(L * 2048) Block-Sparse QSA Attention (10 layers!)
# ============================================================================

def apply_partial_rope_bshd(
    x_bshd: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Partial NeoX RoPE on `[B, S, H, D]` where `cos/sin` have shape `[B, S, rotary_dim]`."""
    r = cos.shape[-1]
    c = cos.unsqueeze(2)
    s = sin.unsqueeze(2)
    xr = x_bshd[..., :r]
    h = r // 2
    x_rot = torch.cat((-xr[..., h:], xr[..., :h]), dim=-1)
    xr_out = xr * c + x_rot * s
    if r == x_bshd.shape[-1]:
        return xr_out
    return torch.cat([xr_out, x_bshd[..., r:]], dim=-1)


@triton.jit
def _qsa_score_chunk_kernel(
    Q_ptr, K_ptr, OUT_ptr,
    q_start,
    Q_LEN, N_BLK,
    L_TOTAL,
    stride_qb, stride_qt, stride_qh,
    stride_kb, stride_kn,
    stride_ob, stride_oq,
    COMPRESS: tl.constexpr,
    SCALE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    D: tl.constexpr,
    NH: tl.constexpr,
):
    """Fused Triton QSA block scorer: `sum_{h=0..3} relu(Q[t,h] @ K_blk[b]^T) / sqrt(128)`."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    b = tl.program_id(2).to(tl.int64)

    q_offs = pid_m * BM + tl.arange(0, BM)
    k_offs = pid_n * BN + tl.arange(0, BN)
    t_abs = q_start + q_offs

    # Strictly-future tile skip: max valid complete blocks for t_max is (t_max + 1) // COMPRESS
    max_t = q_start + tl.minimum((pid_m + 1) * BM - 1, Q_LEN - 1)
    max_valid_blk = (max_t + 1) // COMPRESS
    mq = q_offs < Q_LEN
    mk = k_offs < N_BLK

    if pid_n * BN >= max_valid_blk:
        # Fill -inf cleanly for causal masking
        neg_inf = tl.full((BM, BN), float("-inf"), dtype=tl.float32)
        tl.store(OUT_ptr + b * stride_ob + q_offs[:, None] * stride_oq + k_offs[None, :], neg_inf, mask=mq[:, None] & mk[None, :])
        return

    d_offs = tl.arange(0, D)
    k_tile = tl.load(K_ptr + b * stride_kb + k_offs[:, None] * stride_kn + d_offs[None, :], mask=mk[:, None], other=0.0)
    kt = tl.trans(k_tile)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for h in tl.static_range(NH):
        q_tile = tl.load(
            Q_ptr + b * stride_qb + t_abs[:, None] * stride_qt + h * stride_qh + d_offs[None, :],
            mask=mq[:, None],
            other=0.0,
        )
        dot = tl.dot(q_tile, kt, out_dtype=tl.float32)
        acc += tl.maximum(dot, 0.0)

    acc = acc * SCALE
    valid_blk = k_offs[None, :] < ((t_abs[:, None] + 1) // COMPRESS)
    acc = tl.where(valid_blk, acc, float("-inf"))
    tl.store(OUT_ptr + b * stride_ob + q_offs[:, None] * stride_oq + k_offs[None, :], acc, mask=mq[:, None] & mk[None, :])


@torch.no_grad()
def triton_qsa_select_blocks(
    q_idx: torch.Tensor,     # [B, L, 4, 128] bf16 (already normed + partial-RoPEd)
    raw_k: torch.Tensor,     # [B, L, 128] bf16
    k_ln_weight: torch.Tensor,
    k_ln_eps: float,
    cos: torch.Tensor,       # [B, L, rotary_dim]
    sin: torch.Tensor,
    *,
    compress_ratio: int = 4,
    block_topk: int = 512,
    q_chunk: int = 1024,
) -> torch.Tensor:
    """Zero-Python-loop O(L) Triton QSA Indexer returning sorted `selected_blocks [B, L, block_topk]` (int32).

    Matches official HF `Qwen4ExpTextQSAIndexer` block pooling, `k_layernorm`, partial RoPE,
    ReLU-sum scoring, and Top-K causal block selection! Invalid entries (for `t < token_budget`)
    are marked `-1`.
    """
    B, L, NH, D = q_idx.shape
    N_blk = L // compress_ratio
    if N_blk == 0:
        return torch.full((B, L, block_topk), -1, dtype=torch.int32, device=q_idx.device)

    # 1. Compute ALL N_blk pooled block keys ONCE in O(L) (instead of L times in Python!)
    k_pool = raw_k[:, : N_blk * compress_ratio].view(B, N_blk, compress_ratio, D).float().mean(dim=2).to(raw_k.dtype)
    k_blk = fused_centered_rmsnorm(k_pool, k_ln_weight, k_ln_eps)
    group_starts = torch.arange(0, N_blk * compress_ratio, compress_ratio, device=raw_k.device)
    k_blk = apply_partial_rope_bshd(
        k_blk.unsqueeze(2),
        cos.index_select(1, group_starts),
        sin.index_select(1, group_starts),
    ).squeeze(2).contiguous()

    q_c = q_idx.contiguous()
    sel = torch.full((B, L, block_topk), -1, dtype=torch.int32, device=q_idx.device)
    K_eff = min(block_topk, N_blk)
    scores_buf = torch.empty((B, q_chunk, N_blk), device=q_idx.device, dtype=torch.float32)
    scale = 1.0 / math.sqrt(D)
    BM, BN = 64, 64

    for qs in range(0, L, q_chunk):
        ql = min(q_chunk, L - qs)
        n_valid = min(N_blk, (qs + ql) // compress_ratio)
        if n_valid == 0:
            continue
        if n_valid <= block_topk:
            # Every complete causal block fits inside budget -> zero scoring, zero topk!
            t_vec = torch.arange(qs, qs + ql, device=q_idx.device, dtype=torch.int32)
            b_vec = torch.arange(n_valid, device=q_idx.device, dtype=torch.int32)
            mask = b_vec[None, :] < ((t_vec[:, None] + 1) // compress_ratio)
            sel[:, qs : qs + ql, :n_valid] = torch.where(mask, b_vec[None, :], -1).unsqueeze(0).expand(B, ql, n_valid)
            continue
        sc = scores_buf[:, :ql, :n_valid]
        grid = (triton.cdiv(ql, BM), triton.cdiv(n_valid, BN), B)
        _qsa_score_chunk_kernel[grid](
            q_c, k_blk, sc,
            qs, ql, n_valid, L,
            q_c.stride(0), q_c.stride(1), q_c.stride(2),
            k_blk.stride(0), k_blk.stride(1),
            sc.stride(0), sc.stride(1),
            COMPRESS=compress_ratio, SCALE=scale, BM=BM, BN=BN, D=D, NH=NH,
            num_warps=4,
        )
        top_vals, top_idx = torch.topk(sc, k=K_eff, dim=-1, sorted=False)
        valid = torch.isfinite(top_vals)
        top_i32 = torch.where(valid, top_idx.to(torch.int32), -1)
        sel[:, qs : qs + ql, :K_eff] = top_i32

    return sel


@triton.jit
def _qsa_sparse_attn_fwd_kernel(
    Q_ptr, K_ptr, V_ptr, BLK_ptr, O_ptr, LSE_ptr,
    B, L,
    stride_qb, stride_qt, stride_qh,
    stride_kb, stride_kt, stride_kh,
    stride_ob, stride_ot, stride_oh,
    stride_bb, stride_bt,
    SCALE: tl.constexpr,
    HKV: tl.constexpr,
    G: tl.constexpr,         # Hq // Hkv = 8
    GM: tl.constexpr,        # 16 (padded for TensorCore tl.dot)
    D_HALF: tl.constexpr,    # 128 (D = 256 split into two 128-dim register halves)
    N_SEL: tl.constexpr,     # 512 blocks
    NB: tl.constexpr,        # 16 blocks per tile -> 64 KV tokens per tile!
    COMPRESS: tl.constexpr,  # 4
):
    t = tl.program_id(0).to(tl.int64)
    bhkv = tl.program_id(1).to(tl.int64)
    b = bhkv // HKV
    hkv = bhkv % HKV

    offs_g = tl.arange(0, GM)
    mg = offs_g < G
    offs_d = tl.arange(0, D_HALF)
    hq_idx = hkv * G + offs_g

    q_base = b * stride_qb + t * stride_qt + hq_idx[:, None] * stride_qh
    q0 = tl.load(Q_ptr + q_base + offs_d[None, :], mask=mg[:, None], other=0.0)
    q1 = tl.load(Q_ptr + q_base + (D_HALF + offs_d)[None, :], mask=mg[:, None], other=0.0)

    m_i = tl.full((GM,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((GM,), dtype=tl.float32)
    acc0 = tl.zeros((GM, D_HALF), dtype=tl.float32)
    acc1 = tl.zeros((GM, D_HALF), dtype=tl.float32)

    kv_base = b * stride_kb + hkv * stride_kh
    blk_base = b * stride_bb + t * stride_bt
    offs_nb = tl.arange(0, NB)
    offs_sub = tl.arange(0, COMPRESS)
    BT_KV: tl.constexpr = NB * COMPRESS  # 64

    # 1. Loop over all 512 selected 4-token blocks (NB=16 blocks = 64 KV tokens/iter)
    for bi in range(0, N_SEL, NB):
        b_ids = tl.load(BLK_ptr + blk_base + bi + offs_nb, mask=(bi + offs_nb) < N_SEL, other=-1)
        tok_ids = (b_ids[:, None] * COMPRESS + offs_sub[None, :]).reshape(BT_KV)
        valid_tok = (tok_ids >= 0) & (tok_ids <= t)
        safe_tok = tl.where(valid_tok, tok_ids, 0).to(tl.int64)

        k0 = tl.load(K_ptr + kv_base + safe_tok[:, None] * stride_kt + offs_d[None, :], mask=valid_tok[:, None], other=0.0)
        k1 = tl.load(K_ptr + kv_base + safe_tok[:, None] * stride_kt + (D_HALF + offs_d)[None, :], mask=valid_tok[:, None], other=0.0)
        v0 = tl.load(V_ptr + kv_base + safe_tok[:, None] * stride_kt + offs_d[None, :], mask=valid_tok[:, None], other=0.0)
        v1 = tl.load(V_ptr + kv_base + safe_tok[:, None] * stride_kt + (D_HALF + offs_d)[None, :], mask=valid_tok[:, None], other=0.0)

        s = (tl.dot(q0, tl.trans(k0), out_dtype=tl.float32) + tl.dot(q1, tl.trans(k1), out_dtype=tl.float32)) * SCALE
        s = tl.where(valid_tok[None, :], s, float("-inf"))

        m_ij = tl.max(s, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.where(m_i == float("-inf"), 0.0, tl.exp(m_i - m_new))
        p = tl.where(m_new[:, None] == float("-inf"), 0.0, tl.exp(s - m_new[:, None]))
        l_i = l_i * alpha + tl.sum(p, axis=1)
        p_bf16 = p.to(tl.bfloat16)
        acc0 = acc0 * alpha[:, None] + tl.dot(p_bf16, v0, out_dtype=tl.float32)
        acc1 = acc1 * alpha[:, None] + tl.dot(p_bf16, v1, out_dtype=tl.float32)
        m_i = m_new

    # 2. Final tail tokens [4 * ((t+1)//4) .. t] (0..3 tokens, always causal!)
    tail_start = ((t + 1) // COMPRESS) * COMPRESS
    tail_len = t + 1 - tail_start
    if tail_len > 0:
        offs_tail = tl.arange(0, 16)
        mt = offs_tail < tail_len
        t_ids = tl.where(mt, tail_start + offs_tail, 0).to(tl.int64)
        k0 = tl.load(K_ptr + kv_base + t_ids[:, None] * stride_kt + offs_d[None, :], mask=mt[:, None], other=0.0)
        k1 = tl.load(K_ptr + kv_base + t_ids[:, None] * stride_kt + (D_HALF + offs_d)[None, :], mask=mt[:, None], other=0.0)
        v0 = tl.load(V_ptr + kv_base + t_ids[:, None] * stride_kt + offs_d[None, :], mask=mt[:, None], other=0.0)
        v1 = tl.load(V_ptr + kv_base + t_ids[:, None] * stride_kt + (D_HALF + offs_d)[None, :], mask=mt[:, None], other=0.0)
        s = (tl.dot(q0, tl.trans(k0), out_dtype=tl.float32) + tl.dot(q1, tl.trans(k1), out_dtype=tl.float32)) * SCALE
        s = tl.where(mt[None, :], s, float("-inf"))
        m_ij = tl.max(s, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.where(m_i == float("-inf"), 0.0, tl.exp(m_i - m_new))
        p = tl.where(m_new[:, None] == float("-inf"), 0.0, tl.exp(s - m_new[:, None]))
        l_i = l_i * alpha + tl.sum(p, axis=1)
        p_bf16 = p.to(tl.bfloat16)
        acc0 = acc0 * alpha[:, None] + tl.dot(p_bf16, v0, out_dtype=tl.float32)
        acc1 = acc1 * alpha[:, None] + tl.dot(p_bf16, v1, out_dtype=tl.float32)
        m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    o0 = (acc0 * inv_l[:, None]).to(tl.bfloat16)
    o1 = (acc1 * inv_l[:, None]).to(tl.bfloat16)
    o_base = b * stride_ob + t * stride_ot + hq_idx[:, None] * stride_oh
    tl.store(O_ptr + o_base + offs_d[None, :], o0, mask=mg[:, None])
    tl.store(O_ptr + o_base + (D_HALF + offs_d)[None, :], o1, mask=mg[:, None])
    lse = m_i + tl.log(tl.maximum(l_i, 1e-20))
    # q-major [B, L, Hq] layout -> coalesced 32B loads in backward dK/dV!
    tl.store(LSE_ptr + (b * L + t) * (HKV * G) + hq_idx, lse, mask=mg)


@triton.jit
def _qsa_sparse_attn_bwd_dq_kernel(
    Q_ptr, K_ptr, V_ptr, DO_ptr, LSE_ptr, DELTA_ptr, BLK_ptr,
    DQ_ptr,
    B, L,
    stride_qb, stride_qt, stride_qh,
    stride_kb, stride_kt, stride_kh,
    stride_bb, stride_bt,
    SCALE: tl.constexpr,
    HKV: tl.constexpr,
    G: tl.constexpr,
    GM: tl.constexpr,
    D_HALF: tl.constexpr,
    N_SEL: tl.constexpr,
    NB: tl.constexpr,
    COMPRESS: tl.constexpr,
):
    """QSA V2 Backward Kernel 1: 100% ZERO-ATOMIC Q-stationary `dQ` kernel."""
    t = tl.program_id(0).to(tl.int64)
    bhkv = tl.program_id(1).to(tl.int64)
    b = bhkv // HKV
    hkv = bhkv % HKV

    offs_g = tl.arange(0, GM)
    mg = offs_g < G
    offs_d = tl.arange(0, D_HALF)
    hq_idx = hkv * G + offs_g

    q_base = b * stride_qb + t * stride_qt + hq_idx[:, None] * stride_qh
    q0 = tl.load(Q_ptr + q_base + offs_d[None, :], mask=mg[:, None], other=0.0)
    q1 = tl.load(Q_ptr + q_base + (D_HALF + offs_d)[None, :], mask=mg[:, None], other=0.0)
    do0 = tl.load(DO_ptr + q_base + offs_d[None, :], mask=mg[:, None], other=0.0)
    do1 = tl.load(DO_ptr + q_base + (D_HALF + offs_d)[None, :], mask=mg[:, None], other=0.0)
    lse = tl.load(LSE_ptr + (b * L + t) * (HKV * G) + hq_idx, mask=mg, other=0.0).to(tl.float32)
    delta = tl.load(DELTA_ptr + (b * L + t) * (HKV * G) + hq_idx, mask=mg, other=0.0).to(tl.float32)

    dq0 = tl.zeros((GM, D_HALF), dtype=tl.float32)
    dq1 = tl.zeros((GM, D_HALF), dtype=tl.float32)

    kv_base = b * stride_kb + hkv * stride_kh
    blk_base = b * stride_bb + t * stride_bt
    offs_nb = tl.arange(0, NB)
    offs_sub = tl.arange(0, COMPRESS)
    BT_KV: tl.constexpr = NB * COMPRESS

    for bi in range(0, N_SEL, NB):
        b_ids = tl.load(BLK_ptr + blk_base + bi + offs_nb, mask=(bi + offs_nb) < N_SEL, other=-1)
        tok_ids = (b_ids[:, None] * COMPRESS + offs_sub[None, :]).reshape(BT_KV)
        valid_tok = (tok_ids >= 0) & (tok_ids <= t)
        safe_tok = tl.where(valid_tok, tok_ids, 0).to(tl.int64)

        k0 = tl.load(K_ptr + kv_base + safe_tok[:, None] * stride_kt + offs_d[None, :], mask=valid_tok[:, None], other=0.0)
        k1 = tl.load(K_ptr + kv_base + safe_tok[:, None] * stride_kt + (D_HALF + offs_d)[None, :], mask=valid_tok[:, None], other=0.0)
        v0 = tl.load(V_ptr + kv_base + safe_tok[:, None] * stride_kt + offs_d[None, :], mask=valid_tok[:, None], other=0.0)
        v1 = tl.load(V_ptr + kv_base + safe_tok[:, None] * stride_kt + (D_HALF + offs_d)[None, :], mask=valid_tok[:, None], other=0.0)

        s = (tl.dot(q0, tl.trans(k0), out_dtype=tl.float32) + tl.dot(q1, tl.trans(k1), out_dtype=tl.float32)) * SCALE
        p = tl.where(valid_tok[None, :] & mg[:, None], tl.exp(s - lse[:, None]), 0.0)
        dp = tl.dot(do0, tl.trans(v0), out_dtype=tl.float32) + tl.dot(do1, tl.trans(v1), out_dtype=tl.float32)
        ds_bf16 = (p * (dp - delta[:, None]) * SCALE).to(tl.bfloat16)

        dq0 += tl.dot(ds_bf16, k0, out_dtype=tl.float32)
        dq1 += tl.dot(ds_bf16, k1, out_dtype=tl.float32)

    tail_start = ((t + 1) // COMPRESS) * COMPRESS
    tail_len = t + 1 - tail_start
    if tail_len > 0:
        offs_tail = tl.arange(0, 16)
        mt = offs_tail < tail_len
        t_ids = tl.where(mt, tail_start + offs_tail, 0).to(tl.int64)
        k0 = tl.load(K_ptr + kv_base + t_ids[:, None] * stride_kt + offs_d[None, :], mask=mt[:, None], other=0.0)
        k1 = tl.load(K_ptr + kv_base + t_ids[:, None] * stride_kt + (D_HALF + offs_d)[None, :], mask=mt[:, None], other=0.0)
        v0 = tl.load(V_ptr + kv_base + t_ids[:, None] * stride_kt + offs_d[None, :], mask=mt[:, None], other=0.0)
        v1 = tl.load(V_ptr + kv_base + t_ids[:, None] * stride_kt + (D_HALF + offs_d)[None, :], mask=mt[:, None], other=0.0)
        s = (tl.dot(q0, tl.trans(k0), out_dtype=tl.float32) + tl.dot(q1, tl.trans(k1), out_dtype=tl.float32)) * SCALE
        p = tl.where(mt[None, :] & mg[:, None], tl.exp(s - lse[:, None]), 0.0)
        dp = tl.dot(do0, tl.trans(v0), out_dtype=tl.float32) + tl.dot(do1, tl.trans(v1), out_dtype=tl.float32)
        ds_bf16 = (p * (dp - delta[:, None]) * SCALE).to(tl.bfloat16)
        dq0 += tl.dot(ds_bf16, k0, out_dtype=tl.float32)
        dq1 += tl.dot(ds_bf16, k1, out_dtype=tl.float32)

    tl.store(DQ_ptr + q_base + offs_d[None, :], dq0.to(tl.bfloat16), mask=mg[:, None])
    tl.store(DQ_ptr + q_base + (D_HALF + offs_d)[None, :], dq1.to(tl.bfloat16), mask=mg[:, None])


@triton.jit
def _qsa_sparse_attn_bwd_dkdv_v3_kernel(
    Q_ptr, K_ptr, V_ptr, DO_ptr, LSE_ptr, DELTA_ptr,
    Q_CSR_ptr, W_BLK_ptr, W_START_ptr, W_END_ptr, W_SPLIT_ptr,
    DK_ptr, DV_ptr,
    L,
    stride_qt, stride_qh,
    stride_kt, stride_kh,
    SCALE: tl.constexpr,
    HKV: tl.constexpr,
    G: tl.constexpr,         # 8 Q heads per KV head
    D_HALF: tl.constexpr,    # 128
    BQ_TOK: tl.constexpr,    # 4 queries x 8 heads = 32 contiguous rows (ZERO `for g` loop!)
    BK: tl.constexpr,        # 16 padded rows for COMPRESS=4 KV tokens
    COMPRESS: tl.constexpr,  # 4
):
    """QSA V3 Backward Kernel 2: GQA-Collapsed K-Stationary CSR `dK/dV` kernel.

    Collapses `(BQ_TOK queries, G=8 Q heads)` into a single `M = BQ_TOK * 8` matrix tile:
      - Eliminates the `for g in range(8):` Python/Triton inner loop (`8x` fewer `tl.dot`s!)
      - Reads contiguous `[q, hkv*8:hkv*8+8, 0:256]` 4 KB bursts per query!
      - Issues plain `tl.store` (ZERO atomics!) for unsplit blocks (`W_SPLIT == 0`)!
    """
    wid = tl.program_id(0).to(tl.int64)
    hkv = tl.program_id(1).to(tl.int64)

    blk_id = tl.load(W_BLK_ptr + wid).to(tl.int64)
    q_start = tl.load(W_START_ptr + wid).to(tl.int64)
    q_end = tl.load(W_END_ptr + wid).to(tl.int64)
    is_split = tl.load(W_SPLIT_ptr + wid)

    offs_k = tl.arange(0, BK)
    mk = offs_k < COMPRESS
    tok_k = blk_id * COMPRESS + offs_k
    safe_tk = tl.where(mk, tok_k, 0).to(tl.int64)
    offs_d = tl.arange(0, D_HALF)
    kv_base = hkv * stride_kh

    k0 = tl.load(K_ptr + kv_base + safe_tk[:, None] * stride_kt + offs_d[None, :], mask=mk[:, None], other=0.0)
    k1 = tl.load(K_ptr + kv_base + safe_tk[:, None] * stride_kt + (D_HALF + offs_d)[None, :], mask=mk[:, None], other=0.0)
    v0 = tl.load(V_ptr + kv_base + safe_tk[:, None] * stride_kt + offs_d[None, :], mask=mk[:, None], other=0.0)
    v1 = tl.load(V_ptr + kv_base + safe_tk[:, None] * stride_kt + (D_HALF + offs_d)[None, :], mask=mk[:, None], other=0.0)
    k0_t = tl.trans(k0)
    k1_t = tl.trans(k1)
    v0_t = tl.trans(v0)
    v1_t = tl.trans(v1)

    dk0 = tl.zeros((BK, D_HALF), dtype=tl.float32)
    dk1 = tl.zeros((BK, D_HALF), dtype=tl.float32)
    dv0 = tl.zeros((BK, D_HALF), dtype=tl.float32)
    dv1 = tl.zeros((BK, D_HALF), dtype=tl.float32)

    M_TILE: tl.constexpr = BQ_TOK * G
    offs_m = tl.arange(0, M_TILE)
    ti = offs_m // G                     # 0 .. BQ_TOK - 1
    gi = offs_m % G                      # 0 .. 7
    hq_vec = hkv * G + gi                # [M_TILE]

    qs = q_start
    while qs < q_end:
        pos_q = qs + ti
        m_row = pos_q < q_end
        q_ids = tl.load(Q_CSR_ptr + pos_q, mask=m_row, other=0).to(tl.int64)

        q_base = q_ids[:, None] * stride_qt + hq_vec[:, None] * stride_qh
        q0 = tl.load(Q_ptr + q_base + offs_d[None, :], mask=m_row[:, None], other=0.0)
        q1 = tl.load(Q_ptr + q_base + (D_HALF + offs_d)[None, :], mask=m_row[:, None], other=0.0)
        do0 = tl.load(DO_ptr + q_base + offs_d[None, :], mask=m_row[:, None], other=0.0)
        do1 = tl.load(DO_ptr + q_base + (D_HALF + offs_d)[None, :], mask=m_row[:, None], other=0.0)
        lse = tl.load(LSE_ptr + q_ids * (HKV * G) + hq_vec, mask=m_row, other=0.0).to(tl.float32)
        delta = tl.load(DELTA_ptr + q_ids * (HKV * G) + hq_vec, mask=m_row, other=0.0).to(tl.float32)

        s = (tl.dot(q0, k0_t, out_dtype=tl.float32) + tl.dot(q1, k1_t, out_dtype=tl.float32)) * SCALE
        p = tl.where(m_row[:, None] & mk[None, :], tl.exp(s - lse[:, None]), 0.0)
        dp = tl.dot(do0, v0_t, out_dtype=tl.float32) + tl.dot(do1, v1_t, out_dtype=tl.float32)
        ds_bf16 = (p * (dp - delta[:, None]) * SCALE).to(tl.bfloat16)
        p_bf16 = p.to(tl.bfloat16)

        dk0 += tl.dot(tl.trans(ds_bf16), q0, out_dtype=tl.float32)
        dk1 += tl.dot(tl.trans(ds_bf16), q1, out_dtype=tl.float32)
        dv0 += tl.dot(tl.trans(p_bf16), do0, out_dtype=tl.float32)
        dv1 += tl.dot(tl.trans(p_bf16), do1, out_dtype=tl.float32)

        qs += BQ_TOK

    if is_split == 0:
        tl.store(DK_ptr + kv_base + safe_tk[:, None] * stride_kt + offs_d[None, :], dk0, mask=mk[:, None])
        tl.store(DK_ptr + kv_base + safe_tk[:, None] * stride_kt + (D_HALF + offs_d)[None, :], dk1, mask=mk[:, None])
        tl.store(DV_ptr + kv_base + safe_tk[:, None] * stride_kt + offs_d[None, :], dv0, mask=mk[:, None])
        tl.store(DV_ptr + kv_base + safe_tk[:, None] * stride_kt + (D_HALF + offs_d)[None, :], dv1, mask=mk[:, None])
    else:
        tl.atomic_add(DK_ptr + kv_base + safe_tk[:, None] * stride_kt + offs_d[None, :], dk0, mask=mk[:, None])
        tl.atomic_add(DK_ptr + kv_base + safe_tk[:, None] * stride_kt + (D_HALF + offs_d)[None, :], dk1, mask=mk[:, None])
        tl.atomic_add(DV_ptr + kv_base + safe_tk[:, None] * stride_kt + offs_d[None, :], dv0, mask=mk[:, None])
        tl.atomic_add(DV_ptr + kv_base + safe_tk[:, None] * stride_kt + (D_HALF + offs_d)[None, :], dv1, mask=mk[:, None])


@triton.jit
def _qsa_sparse_attn_bwd_dkdv_kernel(
    Q_ptr, K_ptr, V_ptr, DO_ptr, LSE_ptr, DELTA_ptr,
    Q_CSR_ptr, W_BLK_ptr, W_START_ptr, W_END_ptr,
    DK_ptr, DV_ptr,
    L,
    stride_qt, stride_qh,
    stride_kt, stride_kh,
    SCALE: tl.constexpr,
    HKV: tl.constexpr,
    G: tl.constexpr,
    D_HALF: tl.constexpr,
    BQ: tl.constexpr,        # 16 queries per step
    BK: tl.constexpr,        # 16 padded rows for COMPRESS=4 KV tokens
    COMPRESS: tl.constexpr,  # 4
):
    """QSA V2 Backward Kernel 2: Load-Balanced K-Stationary CSR `dK/dV` kernel.

    Pins the 4 KV tokens of block `blk_id` in registers across up to `CHUNK_Q=256` queries,
    accumulating `dK, dV` 100% in registers and issuing only ONE 4-row atomic add per CTA!
    Cuts global atomic writes by `256x-1000x` -> `10x-15x` faster backward!
    """
    wid = tl.program_id(0).to(tl.int64)
    hkv = tl.program_id(1).to(tl.int64)

    blk_id = tl.load(W_BLK_ptr + wid).to(tl.int64)
    q_start = tl.load(W_START_ptr + wid).to(tl.int64)
    q_end = tl.load(W_END_ptr + wid).to(tl.int64)

    offs_k = tl.arange(0, BK)
    mk = offs_k < COMPRESS
    tok_k = blk_id * COMPRESS + offs_k
    safe_tk = tl.where(mk, tok_k, 0).to(tl.int64)
    offs_d = tl.arange(0, D_HALF)
    kv_base = hkv * stride_kh

    k0 = tl.load(K_ptr + kv_base + safe_tk[:, None] * stride_kt + offs_d[None, :], mask=mk[:, None], other=0.0)
    k1 = tl.load(K_ptr + kv_base + safe_tk[:, None] * stride_kt + (D_HALF + offs_d)[None, :], mask=mk[:, None], other=0.0)
    v0 = tl.load(V_ptr + kv_base + safe_tk[:, None] * stride_kt + offs_d[None, :], mask=mk[:, None], other=0.0)
    v1 = tl.load(V_ptr + kv_base + safe_tk[:, None] * stride_kt + (D_HALF + offs_d)[None, :], mask=mk[:, None], other=0.0)
    k0_t = tl.trans(k0)
    k1_t = tl.trans(k1)
    v0_t = tl.trans(v0)
    v1_t = tl.trans(v1)

    dk0 = tl.zeros((BK, D_HALF), dtype=tl.float32)
    dk1 = tl.zeros((BK, D_HALF), dtype=tl.float32)
    dv0 = tl.zeros((BK, D_HALF), dtype=tl.float32)
    dv1 = tl.zeros((BK, D_HALF), dtype=tl.float32)

    offs_q = tl.arange(0, BQ)
    qs = q_start
    while qs < q_end:
        mq = (qs + offs_q) < q_end
        q_ids = tl.load(Q_CSR_ptr + qs + offs_q, mask=mq, other=0).to(tl.int64)

        for g in tl.static_range(G):
            hq = hkv * G + g
            q_base = q_ids[:, None] * stride_qt + hq * stride_qh
            qh0 = tl.load(Q_ptr + q_base + offs_d[None, :], mask=mq[:, None], other=0.0)
            qh1 = tl.load(Q_ptr + q_base + (D_HALF + offs_d)[None, :], mask=mq[:, None], other=0.0)
            doh0 = tl.load(DO_ptr + q_base + offs_d[None, :], mask=mq[:, None], other=0.0)
            doh1 = tl.load(DO_ptr + q_base + (D_HALF + offs_d)[None, :], mask=mq[:, None], other=0.0)
            lse = tl.load(LSE_ptr + hq * L + q_ids, mask=mq, other=0.0).to(tl.float32)
            delta = tl.load(DELTA_ptr + hq * L + q_ids, mask=mq, other=0.0).to(tl.float32)

            s = (tl.dot(qh0, k0_t, out_dtype=tl.float32) + tl.dot(qh1, k1_t, out_dtype=tl.float32)) * SCALE
            p = tl.where(mq[:, None] & mk[None, :], tl.exp(s - lse[:, None]), 0.0)
            dp = tl.dot(doh0, v0_t, out_dtype=tl.float32) + tl.dot(doh1, v1_t, out_dtype=tl.float32)
            ds_bf16 = (p * (dp - delta[:, None]) * SCALE).to(tl.bfloat16)
            p_bf16 = p.to(tl.bfloat16)

            dk0 += tl.dot(tl.trans(ds_bf16), qh0, out_dtype=tl.float32)
            dk1 += tl.dot(tl.trans(ds_bf16), qh1, out_dtype=tl.float32)
            dv0 += tl.dot(tl.trans(p_bf16), doh0, out_dtype=tl.float32)
            dv1 += tl.dot(tl.trans(p_bf16), doh1, out_dtype=tl.float32)

        qs += BQ

    tl.atomic_add(DK_ptr + kv_base + safe_tk[:, None] * stride_kt + offs_d[None, :], dk0, mask=mk[:, None])
    tl.atomic_add(DK_ptr + kv_base + safe_tk[:, None] * stride_kt + (D_HALF + offs_d)[None, :], dk1, mask=mk[:, None])
    tl.atomic_add(DV_ptr + kv_base + safe_tk[:, None] * stride_kt + offs_d[None, :], dv0, mask=mk[:, None])
    tl.atomic_add(DV_ptr + kv_base + safe_tk[:, None] * stride_kt + (D_HALF + offs_d)[None, :], dv1, mask=mk[:, None])


@triton.jit
def _qsa_sparse_attn_bwd_tail_dkdv_kernel(
    Q_ptr, K_ptr, V_ptr, DO_ptr, LSE_ptr, DELTA_ptr,
    DK_ptr, DV_ptr,
    L,
    stride_qt, stride_qh,
    stride_kt, stride_kh,
    SCALE: tl.constexpr,
    HKV: tl.constexpr,
    G: tl.constexpr,
    D_HALF: tl.constexpr,
    COMPRESS: tl.constexpr,  # 4
):
    """QSA V2 Backward Kernel 3: Exact zero-atomic `dK/dV` for the `<= 3` causal tail tokens/block."""
    blk = tl.program_id(0).to(tl.int64)
    hkv = tl.program_id(1).to(tl.int64)

    offs_k = tl.arange(0, 16)
    tok_k = blk * COMPRESS + offs_k
    mk = (offs_k < (COMPRESS - 1)) & (tok_k < L)
    safe_tk = tl.where(mk, tok_k, 0).to(tl.int64)
    offs_d = tl.arange(0, D_HALF)
    kv_base = hkv * stride_kh

    k0 = tl.load(K_ptr + kv_base + safe_tk[:, None] * stride_kt + offs_d[None, :], mask=mk[:, None], other=0.0)
    k1 = tl.load(K_ptr + kv_base + safe_tk[:, None] * stride_kt + (D_HALF + offs_d)[None, :], mask=mk[:, None], other=0.0)
    v0 = tl.load(V_ptr + kv_base + safe_tk[:, None] * stride_kt + offs_d[None, :], mask=mk[:, None], other=0.0)
    v1 = tl.load(V_ptr + kv_base + safe_tk[:, None] * stride_kt + (D_HALF + offs_d)[None, :], mask=mk[:, None], other=0.0)
    k0_t = tl.trans(k0)
    k1_t = tl.trans(k1)
    v0_t = tl.trans(v0)
    v1_t = tl.trans(v1)

    dk0 = tl.zeros((16, D_HALF), dtype=tl.float32)
    dk1 = tl.zeros((16, D_HALF), dtype=tl.float32)
    dv0 = tl.zeros((16, D_HALF), dtype=tl.float32)
    dv1 = tl.zeros((16, D_HALF), dtype=tl.float32)

    offs_q = tl.arange(0, 16)
    tok_q = blk * COMPRESS + offs_q
    mq = (offs_q < (COMPRESS - 1)) & (tok_q < L)
    safe_tq = tl.where(mq, tok_q, 0).to(tl.int64)
    causal = (offs_q[:, None] >= offs_k[None, :]) & mq[:, None] & mk[None, :]

    for g in tl.static_range(G):
        hq = hkv * G + g
        q_base = safe_tq[:, None] * stride_qt + hq * stride_qh
        qh0 = tl.load(Q_ptr + q_base + offs_d[None, :], mask=mq[:, None], other=0.0)
        qh1 = tl.load(Q_ptr + q_base + (D_HALF + offs_d)[None, :], mask=mq[:, None], other=0.0)
        doh0 = tl.load(DO_ptr + q_base + offs_d[None, :], mask=mq[:, None], other=0.0)
        doh1 = tl.load(DO_ptr + q_base + (D_HALF + offs_d)[None, :], mask=mq[:, None], other=0.0)
        lse = tl.load(LSE_ptr + safe_tq * (HKV * G) + hq, mask=mq, other=0.0).to(tl.float32)
        delta = tl.load(DELTA_ptr + safe_tq * (HKV * G) + hq, mask=mq, other=0.0).to(tl.float32)

        s = (tl.dot(qh0, k0_t, out_dtype=tl.float32) + tl.dot(qh1, k1_t, out_dtype=tl.float32)) * SCALE
        p = tl.where(causal, tl.exp(s - lse[:, None]), 0.0)
        dp = tl.dot(doh0, v0_t, out_dtype=tl.float32) + tl.dot(doh1, v1_t, out_dtype=tl.float32)
        ds_bf16 = (p * (dp - delta[:, None]) * SCALE).to(tl.bfloat16)
        p_bf16 = p.to(tl.bfloat16)

        dk0 += tl.dot(tl.trans(ds_bf16), qh0, out_dtype=tl.float32)
        dk1 += tl.dot(tl.trans(ds_bf16), qh1, out_dtype=tl.float32)
        dv0 += tl.dot(tl.trans(p_bf16), doh0, out_dtype=tl.float32)
        dv1 += tl.dot(tl.trans(p_bf16), doh1, out_dtype=tl.float32)

    # Disjoint blocks -> plain load + add + store (ZERO atomics!)
    dk0_prev = tl.load(DK_ptr + kv_base + safe_tk[:, None] * stride_kt + offs_d[None, :], mask=mk[:, None], other=0.0)
    dk1_prev = tl.load(DK_ptr + kv_base + safe_tk[:, None] * stride_kt + (D_HALF + offs_d)[None, :], mask=mk[:, None], other=0.0)
    dv0_prev = tl.load(DV_ptr + kv_base + safe_tk[:, None] * stride_kt + offs_d[None, :], mask=mk[:, None], other=0.0)
    dv1_prev = tl.load(DV_ptr + kv_base + safe_tk[:, None] * stride_kt + (D_HALF + offs_d)[None, :], mask=mk[:, None], other=0.0)
    tl.store(DK_ptr + kv_base + safe_tk[:, None] * stride_kt + offs_d[None, :], dk0_prev + dk0, mask=mk[:, None])
    tl.store(DK_ptr + kv_base + safe_tk[:, None] * stride_kt + (D_HALF + offs_d)[None, :], dk1_prev + dk1, mask=mk[:, None])
    tl.store(DV_ptr + kv_base + safe_tk[:, None] * stride_kt + offs_d[None, :], dv0_prev + dv0, mask=mk[:, None])
    tl.store(DV_ptr + kv_base + safe_tk[:, None] * stride_kt + (D_HALF + offs_d)[None, :], dv1_prev + dv1, mask=mk[:, None])


class _TritonQSASparseAttnFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q_bshd: torch.Tensor,   # [B, L, Hq=16, D=256] bf16
        k_bshd: torch.Tensor,   # [B, L, Hkv=2, D=256] bf16
        v_bshd: torch.Tensor,   # [B, L, Hkv=2, D=256] bf16
        selected_blocks: torch.Tensor,  # [B, L, 512] int32
        scale: float,
        compress_ratio: int,
    ):
        q = q_bshd.to(torch.bfloat16).contiguous()
        k = k_bshd.to(torch.bfloat16).contiguous()
        v = v_bshd.to(torch.bfloat16).contiguous()
        blk = selected_blocks.to(torch.int32).contiguous()
        B, L, Hq, D = q.shape
        Hkv = k.size(2)
        G = Hq // Hkv
        GM = max(16, triton.next_power_of_2(G))
        N_SEL = blk.size(2)
        NB = 16

        o = torch.empty_like(q)
        # q-major [B, L, Hq] LSE -> zero transpose in backward & coalesced 32B loads!
        lse = torch.empty((B, L, Hq), device=q.device, dtype=torch.float32)
        _qsa_sparse_attn_fwd_kernel[(L, B * Hkv)](
            q, k, v, blk, o, lse,
            B, L,
            q.stride(0), q.stride(1), q.stride(2),
            k.stride(0), k.stride(1), k.stride(2),
            o.stride(0), o.stride(1), o.stride(2),
            blk.stride(0), blk.stride(1),
            SCALE=float(scale), HKV=Hkv, G=G, GM=GM, D_HALF=D // 2,
            N_SEL=N_SEL, NB=NB, COMPRESS=int(compress_ratio),
            num_warps=4, num_stages=3,
        )
        ctx.save_for_backward(q, k, v, o, lse, blk)
        ctx.meta = (float(scale), int(compress_ratio), Hkv, G, GM, D // 2, N_SEL, NB)
        return o

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        q, k, v, o, lse, blk = ctx.saved_tensors
        scale, compress_ratio, Hkv, G, GM, D_HALF, N_SEL, NB = ctx.meta
        B, L, Hq, D = q.shape
        dev = q.device
        do = grad_out.to(torch.bfloat16).contiguous()
        delta = (o.float() * do.float()).sum(dim=-1).contiguous()  # [B, L, Hq] q-major!

        # 1. Zero-atomic Q-stationary dQ
        dq = torch.empty_like(q)
        _qsa_sparse_attn_bwd_dq_kernel[(L, B * Hkv)](
            q, k, v, do, lse, delta, blk,
            dq,
            B, L,
            q.stride(0), q.stride(1), q.stride(2),
            k.stride(0), k.stride(1), k.stride(2),
            blk.stride(0), blk.stride(1),
            SCALE=scale, HKV=Hkv, G=G, GM=GM, D_HALF=D_HALF,
            N_SEL=N_SEL, NB=NB, COMPRESS=compress_ratio,
            num_warps=4, num_stages=3,
        )

        # 2. L2-Cache Wave-Tiled K-Stationary CSR dK/dV (Q_WAVE=2048 pins 16 MB Q/dO in H100 50 MB L2!)
        dk_fp32 = torch.zeros((B, L, Hkv, D), device=dev, dtype=torch.float32)
        dv_fp32 = torch.zeros((B, L, Hkv, D), device=dev, dtype=torch.float32)
        N_blk = L // compress_ratio
        N_blk_tail = (L + compress_ratio - 1) // compress_ratio
        CHUNK_Q = 256
        Q_WAVE = 2048
        q_grid = torch.arange(L, device=dev, dtype=torch.int32).unsqueeze(1).expand(L, N_SEL).reshape(-1)

        for bi in range(B):
            b_flat = blk[bi].reshape(-1)
            valid = (b_flat >= 0) & ((b_flat * compress_ratio) <= q_grid)
            b_val = b_flat[valid]
            q_val = q_grid[valid]
            if b_val.numel() > 0:
                if L > Q_WAVE:
                    n_waves = (L + Q_WAVE - 1) // Q_WAVE
                    key = (q_val // Q_WAVE).to(torch.int32) * N_blk + b_val
                    sorted_k, perm = torch.sort(key)
                    q_csr = q_val.index_select(0, perm).contiguous()
                    total_keys = n_waves * N_blk
                    counts = torch.bincount(sorted_k, minlength=total_keys)
                    offs = torch.zeros(total_keys + 1, dtype=torch.int64, device=dev)
                    offs[1:] = counts.cumsum(0)
                    n_tiles = (counts + (CHUNK_Q - 1)) // CHUNK_Q
                    nz_keys = torch.nonzero(n_tiles > 0, as_tuple=False).flatten()
                    nz_nt = n_tiles.index_select(0, nz_keys)
                    work_key = torch.repeat_interleave(nz_keys, nz_nt)
                    work_blk = (work_key % N_blk).to(torch.int32).contiguous()
                    work_split = torch.ones(work_blk.numel(), dtype=torch.int8, device=dev)
                    tile_starts = torch.cumsum(nz_nt, 0) - nz_nt
                    local_ti = torch.arange(work_blk.numel(), device=dev) - torch.repeat_interleave(tile_starts, nz_nt)
                    blk_base = offs.index_select(0, work_key)
                    blk_end = offs.index_select(0, work_key + 1)
                else:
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

                W = work_blk.numel()
                qb, kb, vb, dob = q[bi], k[bi], v[bi], do[bi]
                lseb, deltab = lse[bi], delta[bi]
                dkb, dvb = dk_fp32[bi], dv_fp32[bi]

                # Ensure M_TILE = BQ_TOK * G >= 16 for Hopper Triton `tl.dot` even at CP=8 (G=2)!
                bq_tok_v3 = max(4, 32 // max(1, G))
                _qsa_sparse_attn_bwd_dkdv_v3_kernel[(W, Hkv)](
                    qb, kb, vb, dob, lseb, deltab,
                    q_csr, work_blk, work_start, work_end, work_split,
                    dkb, dvb,
                    L,
                    qb.stride(0), qb.stride(1),
                    kb.stride(0), kb.stride(1),
                    SCALE=scale, HKV=Hkv, G=G, D_HALF=D_HALF,
                    BQ_TOK=bq_tok_v3, BK=16, COMPRESS=compress_ratio,
                    num_warps=4,
                )

            # 3. Zero-atomic tail dK/dV (<= 3 causal tail tokens per block)
            qb, kb, vb, dob = q[bi], k[bi], v[bi], do[bi]
            lseb, deltab = lse[bi], delta[bi]
            dkb, dvb = dk_fp32[bi], dv_fp32[bi]
            _qsa_sparse_attn_bwd_tail_dkdv_kernel[(N_blk_tail, Hkv)](
                qb, kb, vb, dob, lseb, deltab,
                dkb, dvb,
                L,
                qb.stride(0), qb.stride(1),
                kb.stride(0), kb.stride(1),
                SCALE=scale, HKV=Hkv, G=G, D_HALF=D_HALF, COMPRESS=compress_ratio,
                num_warps=4,
            )

        return dq, dk_fp32.to(k.dtype), dv_fp32.to(v.dtype), None, None, None


def triton_qsa_attention(
    q_bshd: torch.Tensor,
    k_bshd: torch.Tensor,
    v_bshd: torch.Tensor,
    q_idx_bshd: torch.Tensor,
    raw_k_bsd: torch.Tensor,
    k_ln_weight: torch.Tensor,
    k_ln_eps: float,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    scale: float,
    token_budget: int = 2048,
    compress_ratio: int = 4,
    cu_seqlens: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact QSA Indexed Sparse Attention (`fwd + bwd`, O(L * 2048), zero 4D masks!).

    - If `L <= token_budget` (single doc) or every packed doc has `len <= token_budget`:
      100% mathematically identical to dense causal FlashAttention -> zero-overhead cuDNN / varlen!
    - For `L > token_budget` (`4K .. 256K`):
      runs Fused Triton QSA Indexer + Fused Triton Block-Sparse QSA FlashAttention (`fwd + bwd`)!
    """
    B, L, Hq, D = q_bshd.shape
    Hkv = k_bshd.size(2)

    if cu_seqlens is not None:
        # Process each packed document strictly independently (zero cross-doc leak!)
        assert B == 1
        lens = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
        if max(lens) <= token_budget:
            cu = cu_seqlens.to(device=q_bshd.device, dtype=torch.int32).contiguous()
            mx = max(lens)
            qt = q_bshd.reshape(-1, Hq, D).contiguous()
            kt = k_bshd.reshape(-1, Hkv, D).contiguous()
            vt = v_bshd.reshape(-1, Hkv, D).contiguous()
            try:
                from torch.nn.attention.varlen import varlen_attn  # noqa: PLC0415

                o = varlen_attn(
                    qt, kt, vt, cu, cu, mx, mx,
                    window_size=(-1, 0),
                    enable_gqa=(Hq != Hkv),
                    scale=float(scale),
                )
            except ImportError:
                from flash_attn import flash_attn_varlen_func  # noqa: PLC0415

                o = flash_attn_varlen_func(
                    qt, kt, vt, cu, cu, mx, mx,
                    dropout_p=0.0,
                    softmax_scale=float(scale),
                    causal=True,
                    window_size=(-1, 0),
                )
            return o.view(1, L, Hq, D)
        outs = []
        s = 0
        for ln in lens:
            e = s + ln
            outs.append(
                triton_qsa_attention(
                    q_bshd[:, s:e], k_bshd[:, s:e], v_bshd[:, s:e],
                    q_idx_bshd[:, s:e], raw_k_bsd[:, s:e],
                    k_ln_weight, k_ln_eps,
                    cos[:, s:e], sin[:, s:e],
                    scale=scale, token_budget=token_budget, compress_ratio=compress_ratio,
                    cu_seqlens=None,
                )
            )
            s = e
        return torch.cat(outs, dim=1)

    # Single-doc fast path when every causal token fits in budget!
    if L <= token_budget:
        o = F.scaled_dot_product_attention(
            q_bshd.transpose(1, 2).contiguous(),
            k_bshd.transpose(1, 2).contiguous(),
            v_bshd.transpose(1, 2).contiguous(),
            is_causal=True,
            scale=float(scale),
            enable_gqa=(Hq != Hkv),
        )
        return o.transpose(1, 2).contiguous()

    sel_blocks = triton_qsa_select_blocks(
        q_idx_bshd, raw_k_bsd, k_ln_weight, k_ln_eps, cos, sin,
        compress_ratio=compress_ratio,
        block_topk=token_budget // compress_ratio,
    )
    return _TritonQSASparseAttnFn.apply(q_bshd, k_bshd, v_bshd, sel_blocks, float(scale), int(compress_ratio))


# ============================================================================
# 7. Fast 256-Expert MoE Dispatcher (`torch._grouped_mm` & optional `SonicMoE`)
# ============================================================================

def _check_sonicmoe_available() -> bool:
    try:
        import sonicmoe  # noqa: F401
        return True
    except Exception:
        return False


@triton.jit
def _moe_silu_mul_split_fwd_kernel(GU_ptr, Y_ptr, M, I: tl.constexpr, BI: tl.constexpr):
    """Zero-copy SwiGLU on contiguous `[M, 2*I]` gate_up output (eliminates `chunk().contiguous()`!)."""
    row = tl.program_id(0).to(tl.int64)
    ib = tl.program_id(1).to(tl.int64)
    if row >= M:
        return
    cols = ib * BI + tl.arange(0, BI)
    mc = cols < I
    base = row * (2 * I)
    g = tl.load(GU_ptr + base + cols, mask=mc, other=0.0).to(tl.float32)
    u = tl.load(GU_ptr + base + I + cols, mask=mc, other=0.0).to(tl.float32)
    tl.store(Y_ptr + row * I + cols, ((g * tl.sigmoid(g)) * u).to(tl.bfloat16), mask=mc)


@triton.jit
def _moe_silu_mul_split_bwd_kernel(
    DY_ptr, GU_ptr, DGU_ptr, ACT_ptr, M,
    I: tl.constexpr, BI: tl.constexpr, RECOMP_ACT: tl.constexpr,
):
    """Fused SwiGLU backward + `act` recompute (saves `[T*K, I]` activation VRAM!)."""
    row = tl.program_id(0).to(tl.int64)
    ib = tl.program_id(1).to(tl.int64)
    if row >= M:
        return
    cols = ib * BI + tl.arange(0, BI)
    mc = cols < I
    base = row * (2 * I)
    g = tl.load(GU_ptr + base + cols, mask=mc, other=0.0).to(tl.float32)
    u = tl.load(GU_ptr + base + I + cols, mask=mc, other=0.0).to(tl.float32)
    dy = tl.load(DY_ptr + row * I + cols, mask=mc, other=0.0).to(tl.float32)
    sig = tl.sigmoid(g)
    silu = g * sig
    tl.store(DGU_ptr + base + cols, (dy * u * sig * (1.0 + g * (1.0 - sig))).to(tl.bfloat16), mask=mc)
    tl.store(DGU_ptr + base + I + cols, (dy * silu).to(tl.bfloat16), mask=mc)
    if RECOMP_ACT:
        tl.store(ACT_ptr + row * I + cols, (silu * u).to(tl.bfloat16), mask=mc)


@triton.jit
def _moe_gather_fwd_kernel(X_ptr, TOK_ptr, XS_ptr, N, H: tl.constexpr, BH: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    hb = tl.program_id(1).to(tl.int64)
    if row >= N:
        return
    t = tl.load(TOK_ptr + row).to(tl.int64)
    cols = hb * BH + tl.arange(0, BH)
    m = cols < H
    tl.store(XS_ptr + row * H + cols, tl.load(X_ptr + t * H + cols, mask=m, other=0.0), mask=m)


@triton.jit
def _moe_wcombine_fwd_kernel(YS_ptr, INV_ptr, TW_ptr, OUT_ptr, T, K: tl.constexpr, H: tl.constexpr, BH: tl.constexpr):
    """Zero-atomic token-stationary weighted combine reading `K` sorted expert rows per token."""
    t = tl.program_id(0).to(tl.int64)
    hb = tl.program_id(1).to(tl.int64)
    if t >= T:
        return
    cols = hb * BH + tl.arange(0, BH)
    m = cols < H
    acc = tl.zeros((BH,), dtype=tl.float32)
    for k in tl.static_range(K):
        sidx = tl.load(INV_ptr + t * K + k).to(tl.int64)
        w = tl.load(TW_ptr + t * K + k).to(tl.float32)
        acc += tl.load(YS_ptr + sidx * H + cols, mask=m, other=0.0).to(tl.float32) * w
    tl.store(OUT_ptr + t * H + cols, acc.to(tl.bfloat16), mask=m)


@triton.jit
def _moe_wcombine_bwd_kernel(
    DO_ptr, YS_ptr, INV_ptr, TW_ptr, DYS_ptr, DTW_ptr, T,
    K: tl.constexpr, H: tl.constexpr, BH: tl.constexpr, COMPUTE_DTW: tl.constexpr,
):
    """1 CTA per token (`BH >= H`): fused `dY_sorted` (+ optional `dTopkWeights` when router unfrozen), 0 atomics!"""
    t = tl.program_id(0).to(tl.int64)
    if t >= T:
        return
    cols = tl.arange(0, BH)
    m = cols < H
    do = tl.load(DO_ptr + t * H + cols, mask=m, other=0.0).to(tl.float32)
    for k in tl.static_range(K):
        sidx = tl.load(INV_ptr + t * K + k).to(tl.int64)
        w = tl.load(TW_ptr + t * K + k).to(tl.float32)
        tl.store(DYS_ptr + sidx * H + cols, (do * w).to(tl.bfloat16), mask=m)
        if COMPUTE_DTW:
            y = tl.load(YS_ptr + sidx * H + cols, mask=m, other=0.0).to(tl.float32)
            tl.store(DTW_ptr + t * K + k, tl.sum(do * y, axis=0))


@triton.jit
def _moe_gather_bwd_kernel(DXS_ptr, INV_ptr, DX_ptr, T, K: tl.constexpr, H: tl.constexpr, BH: tl.constexpr):
    """Zero-atomic token-stationary gather backward summing `K` sorted `dX` rows per token."""
    t = tl.program_id(0).to(tl.int64)
    hb = tl.program_id(1).to(tl.int64)
    if t >= T:
        return
    cols = hb * BH + tl.arange(0, BH)
    m = cols < H
    acc = tl.zeros((BH,), dtype=tl.float32)
    for k in tl.static_range(K):
        sidx = tl.load(INV_ptr + t * K + k).to(tl.int64)
        acc += tl.load(DXS_ptr + sidx * H + cols, mask=m, other=0.0).to(tl.float32)
    tl.store(DX_ptr + t * H + cols, acc.to(tl.bfloat16), mask=m)


class _FastQwen4GroupedMoEFn(torch.autograd.Function):
    """Zero-copy token-stationary 256E SwiGLU MoE (`1.81x` faster & `-4.0 GB` VRAM @ 64K!)."""

    @staticmethod
    def forward(ctx, x, gate_up_proj, down_proj, topk_ids, topk_weights, grad_on=True):
        T, H = x.shape
        E = gate_up_proj.size(0)
        I = down_proj.size(2)
        K = topk_ids.size(1)
        N = T * K
        dev = x.device
        xc = x.to(torch.bfloat16).contiguous()
        tw = topk_weights.to(torch.float32).contiguous()

        flat_e = topk_ids.reshape(-1).to(torch.int32)
        order = torch.argsort(flat_e, stable=True)
        inv_order = torch.empty_like(order)
        inv_order.scatter_(0, order, torch.arange(N, device=dev, dtype=order.dtype))
        inv_tk = inv_order.view(T, K).to(torch.int32).contiguous()
        tok_idx = torch.div(order, K, rounding_mode="floor").to(torch.int32).contiguous()
        sorted_e = flat_e.index_select(0, order)
        offs = torch.cumsum(torch.bincount(sorted_e, minlength=E), dim=0, dtype=torch.int32)

        x_sorted = torch.empty((N, H), device=dev, dtype=torch.bfloat16)
        BH = 512
        _moe_gather_fwd_kernel[(N, triton.cdiv(H, BH))](xc, tok_idx, x_sorted, N, H=H, BH=BH, num_warps=4)

        gu = torch._grouped_mm(x_sorted, gate_up_proj.transpose(-1, -2), offs=offs)
        act = torch.empty((N, I), device=dev, dtype=torch.bfloat16)
        BI = min(512, triton.next_power_of_2(I))
        _moe_silu_mul_split_fwd_kernel[(N, triton.cdiv(I, BI))](gu, act, N, I=I, BI=BI, num_warps=4)

        y_sorted = torch._grouped_mm(act, down_proj.transpose(-1, -2), offs=offs)
        del act
        out = torch.empty((T, H), device=dev, dtype=torch.bfloat16)
        _moe_wcombine_fwd_kernel[(T, triton.cdiv(H, BH))](y_sorted, inv_tk, tw, out, T, K=K, H=H, BH=BH, num_warps=4)

        if not grad_on:
            del x_sorted, gu, y_sorted
            ctx.meta = None
            return out.to(x.dtype)

        # NOTE: torch.is_grad_enabled() is ALWAYS False inside autograd.Function.forward; use caller's `grad_on`!
        save_ys = bool(topk_weights.requires_grad)
        if save_ys:
            ctx.save_for_backward(x_sorted, gu, y_sorted, gate_up_proj, down_proj, inv_tk, tw, offs)
        else:
            del y_sorted
            ctx.save_for_backward(x_sorted, gu, gate_up_proj, down_proj, inv_tk, tw, offs)
        ctx.meta = (T, H, E, I, K, x.dtype, topk_weights.dtype, save_ys)
        return out.to(x.dtype)

    @staticmethod
    def backward(ctx, grad_out):
        T, H, E, I, K, x_dtype, tw_dtype, save_ys = ctx.meta
        if save_ys:
            x_sorted, gu, y_sorted, gate_up_proj, down_proj, inv_tk, tw, offs = ctx.saved_tensors
        else:
            x_sorted, gu, gate_up_proj, down_proj, inv_tk, tw, offs = ctx.saved_tensors
            y_sorted = x_sorted
        need_x, need_gu, need_dn, _, need_tw, _ = ctx.needs_input_grad
        N = T * K
        dev = grad_out.device
        do = grad_out.to(torch.bfloat16).contiguous()

        dys = torch.empty((N, H), device=dev, dtype=torch.bfloat16)
        compute_dtw = bool(need_tw and save_ys)
        dtw = torch.empty((T, K), device=dev, dtype=torch.float32) if compute_dtw else None
        dtw_buf = dtw if compute_dtw else tw
        _moe_wcombine_bwd_kernel[(T,)](
            do, y_sorted, inv_tk, tw, dys, dtw_buf, T,
            K=K, H=H, BH=triton.next_power_of_2(H), COMPUTE_DTW=compute_dtw, num_warps=4,
        )

        dact = torch._grouped_mm(dys, down_proj, offs=offs)
        dgu = torch.empty_like(gu)
        act = torch.empty((N, I), device=dev, dtype=torch.bfloat16) if need_dn else dact
        BI = min(512, triton.next_power_of_2(I))
        _moe_silu_mul_split_bwd_kernel[(N, triton.cdiv(I, BI))](
            dact, gu, dgu, act, N, I=I, BI=BI, RECOMP_ACT=bool(need_dn), num_warps=4
        )
        del dact

        dw_down = torch._grouped_mm(dys.transpose(0, 1), act, offs=offs).to(down_proj.dtype) if need_dn else None
        del dys, act

        dx = None
        if need_x:
            dxs = torch._grouped_mm(dgu, gate_up_proj, offs=offs)
            dx = torch.empty((T, H), device=dev, dtype=torch.bfloat16)
            BH = 512
            _moe_gather_bwd_kernel[(T, triton.cdiv(H, BH))](dxs, inv_tk, dx, T, K=K, H=H, BH=BH, num_warps=4)
            del dxs
            dx = dx.to(x_dtype)

        dw_gu = torch._grouped_mm(dgu.transpose(0, 1), x_sorted, offs=offs).to(gate_up_proj.dtype) if need_gu else None
        del dgu
        return dx, dw_gu, dw_down, None, (dtw.to(tw_dtype) if compute_dtw else None), None


def _qwen4_moe_grouped_mm_chunk(
    x: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
) -> torch.Tensor:
    if x.is_cuda and x.size(1) <= 4096 and topk_ids.size(1) <= 16:
        return _FastQwen4GroupedMoEFn.apply(
            x, gate_up_proj, down_proj, topk_ids, topk_weights, bool(torch.is_grad_enabled())
        )
    T, H = x.shape
    E = gate_up_proj.size(0)
    K = topk_ids.size(1)

    flat_e = topk_ids.reshape(-1)
    order = torch.argsort(flat_e, stable=True)
    sorted_e = flat_e.index_select(0, order)
    tok_idx = torch.div(order, K, rounding_mode="floor")
    sorted_w = topk_weights.reshape(-1).index_select(0, order).to(x.dtype)

    counts = torch.bincount(sorted_e, minlength=E)
    offs = torch.cumsum(counts, dim=0, dtype=torch.int32)

    x_sorted = x.index_select(0, tok_idx).contiguous()
    gu = torch._grouped_mm(x_sorted, gate_up_proj.transpose(-1, -2), offs=offs)
    gate, up = gu.chunk(2, dim=-1)
    from lastkv.ops.elementwise import fused_silu_mul  # noqa: PLC0415
    act = fused_silu_mul(gate, up)
    y_sorted = torch._grouped_mm(act, down_proj.transpose(-1, -2), offs=offs)
    y_weighted = y_sorted * sorted_w.unsqueeze(-1)

    out = torch.zeros((T, H), device=x.device, dtype=x.dtype)
    out.index_add_(0, tok_idx, y_weighted)
    return out


def qwen4_moe_experts_grouped_mm(
    x: torch.Tensor,              # [T, H] bf16
    gate_up_proj: torch.Tensor,   # [E, 2*I, H] bf16
    down_proj: torch.Tensor,      # [E, H, I] bf16
    topk_ids: torch.Tensor,       # [T, K] int64/int32
    topk_weights: torch.Tensor,   # [T, K] bf16/fp32
    chunk_tokens: int = 65536,
) -> torch.Tensor:
    """Zero-Python-loop token-chunked 256-expert SwiGLU MoE via `torch._grouped_mm` (131K-safe!)."""
    T = x.size(0)
    if T <= chunk_tokens or (not torch.is_grad_enabled()):
        return _qwen4_moe_grouped_mm_chunk(x, gate_up_proj, down_proj, topk_ids, topk_weights)
    from torch.utils.checkpoint import checkpoint as torch_ckpt  # noqa: PLC0415
    outs = []
    for s in range(0, T, chunk_tokens):
        e = min(s + chunk_tokens, T)
        outs.append(
            torch_ckpt(
                _qwen4_moe_grouped_mm_chunk,
                x[s:e], gate_up_proj, down_proj, topk_ids[s:e], topk_weights[s:e],
                use_reentrant=False,
            )
        )
    return torch.cat(outs, dim=0)


def qwen4_moe_experts_forward(
    x: torch.Tensor,              # [T, H] bf16
    gate_up_proj: torch.Tensor,   # [E, 2*I, H] bf16
    down_proj: torch.Tensor,      # [E, H, I] bf16
    topk_ids: torch.Tensor,       # [T, K] int64/int32
    topk_weights: torch.Tensor,   # [T, K] bf16/fp32
    backend: str = "auto",        # "auto" | "sonicmoe" | "grouped_mm"
) -> torch.Tensor:
    """Unified 256-expert SwiGLU MoE dispatcher (`SonicMoE` Hopper WGMMA or `torch._grouped_mm`)."""
    use_sonic = (backend == "sonicmoe") or (backend == "auto" and _check_sonicmoe_available())
    if use_sonic and x.is_cuda:
        sonicmoe_situ_full = None  # optional external SonicMoE backend  # noqa: PLC0415
        return sonicmoe_situ_full(x, topk_ids, topk_weights, gate_up_proj, down_proj, use_situ=False)
    return qwen4_moe_experts_grouped_mm(x, gate_up_proj, down_proj, topk_ids, topk_weights)


# ============================================================================
# 8. Chunked LMHead CE for Qwen4 (`V = 248,320` -> eliminates 65 GiB spike!)
# ============================================================================

class Qwen4ChunkedLMHeadCE(nn.Module):
    def __init__(self, lm_head: nn.Module, ce_chunk: int = 4096):
        super().__init__()
        self.lm_head = lm_head
        self.ce_chunk = int(ce_chunk)

    def forward(
        self,
        hidden_states: torch.Tensor,
        labels: torch.Tensor,
        *,
        shift_labels: bool = True,
        cp_group=None,
    ) -> torch.Tensor:
        from torch.utils.checkpoint import checkpoint as torch_ckpt  # noqa: PLC0415

        B, L, H = hidden_states.shape
        if shift_labels:
            h_flat = hidden_states[:, :-1, :].reshape(-1, H)
            y_flat = labels[:, 1:].reshape(-1)
        else:
            h_flat = hidden_states.reshape(-1, H)
            y_flat = labels.reshape(-1)

        valid_local = (y_flat != -100).sum().to(torch.float32)
        if cp_group is not None:
            cp_size = dist.get_world_size(cp_group)
            valid_global = valid_local.clone()
            dist.all_reduce(valid_global, op=dist.ReduceOp.SUM, group=cp_group)
            scale_factor = float(cp_size) / valid_global.clamp_min(1.0)
        else:
            scale_factor = 1.0 / valid_local.clamp_min(1.0)

        w_lm = getattr(self.lm_head, "weight", None)
        b_lm = getattr(self.lm_head, "bias", None)
        if valid_local.item() == 0.0:
            zero_w = (w_lm[:1, :1].float().sum() * 0.0) if w_lm is not None else 0.0
            return (h_flat[:1, :1].float().sum() * 0.0) + zero_w

        if (
            w_lm is not None
            and not hasattr(w_lm, "_local_tensor")
        ):
            from lastkv.ops.sliding_1c_kernels import chunked_linear_ce_and_logprobs  # noqa: PLC0415

            mean_loss = chunked_linear_ce_and_logprobs(
                h_flat.unsqueeze(0),
                w_lm,
                y_flat.unsqueeze(0),
                lm_head_bias=b_lm,
                chunk_tokens=self.ce_chunk,
                ignore_index=-100,
            )
            return mean_loss * (valid_local * scale_factor)

        def _chunk(hc: torch.Tensor, yc: torch.Tensor) -> torch.Tensor:
            logits = self.lm_head(hc).float()
            return F.cross_entropy(logits, yc, ignore_index=-100, reduction="sum")

        total = hidden_states.new_zeros((), dtype=torch.float32)
        T = h_flat.size(0)
        for s in range(0, T, self.ce_chunk):
            e = min(s + self.ce_chunk, T)
            if self.training and torch.is_grad_enabled():
                total = total + torch_ckpt(_chunk, h_flat[s:e], y_flat[s:e], use_reentrant=False)
            else:
                total = total + _chunk(h_flat[s:e], y_flat[s:e])
        return total * scale_factor


@triton.jit
def _gdn_decode_step_kernel(
    Q_ptr, K_ptr, V_ptr, G_ptr, B_ptr, STATE_ptr, OUT_ptr,
    BS,
    HK: tl.constexpr,
    HV: tl.constexpr,
    REP: tl.constexpr,
    DK: tl.constexpr,
    DV: tl.constexpr,
    BV: tl.constexpr,
    Q_SCALE: tl.constexpr,
    EPS: tl.constexpr,
):
    """1-launch in-place GDN single-token decode step (6.6x-11.5x faster than HF eager!).

    Fuses L2Norm(Q,K) + GVA repeat + decay + delta state update + readout in SRAM registers.
    """
    bhv = tl.program_id(0).to(tl.int64)
    vb = tl.program_id(1).to(tl.int64)
    b = bhv // HV
    hv = bhv % HV
    hk = hv // REP

    ok = tl.arange(0, DK)
    ov = vb * BV + tl.arange(0, BV)

    q_raw = tl.load(Q_ptr + (b * HK + hk) * DK + ok).to(tl.float32)
    k_raw = tl.load(K_ptr + (b * HK + hk) * DK + ok).to(tl.float32)
    q = q_raw * tl.rsqrt(tl.sum(q_raw * q_raw, axis=0) + EPS) * Q_SCALE
    k = k_raw * tl.rsqrt(tl.sum(k_raw * k_raw, axis=0) + EPS)

    v = tl.load(V_ptr + bhv * DV + ov).to(tl.float32)
    g = tl.load(G_ptr + bhv).to(tl.float32)
    beta = tl.load(B_ptr + bhv).to(tl.float32)
    dec = tl.exp(g)

    s_offs = bhv * (DK * DV) + ok[:, None] * DV + ov[None, :]
    h = tl.load(STATE_ptr + s_offs).to(tl.float32) * dec
    kv_mem = tl.sum(h * k[:, None], axis=0)
    delta = (v - kv_mem) * beta
    h = h + k[:, None] * delta[None, :]
    tl.store(STATE_ptr + s_offs, h)
    o = tl.sum(h * q[:, None], axis=0)
    tl.store(OUT_ptr + bhv * DV + ov, o.to(tl.bfloat16))


@torch.no_grad()
def triton_gdn_decode_step(
    q: torch.Tensor,      # [BS, Hk, Dk] bf16
    k: torch.Tensor,      # [BS, Hk, Dk] bf16
    v: torch.Tensor,      # [BS, Hv, Dv] bf16
    g: torch.Tensor,      # [BS, Hv] fp32
    beta: torch.Tensor,   # [BS, Hv] bf16/fp32
    state: torch.Tensor,  # [BS, Hv, Dk, Dv] fp32 (updated in-place!)
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """1-launch in-place Triton GDN recurrent decode step (`6.6x-11.5x` faster than HF eager!)."""
    BS, HK, DK = q.shape
    HV, DV = v.shape[1], v.shape[2]
    out = torch.empty((BS, HV, DV), device=q.device, dtype=q.dtype)
    BV = 32
    _gdn_decode_step_kernel[(BS * HV, DV // BV)](
        q.contiguous(), k.contiguous(), v.contiguous(),
        g.to(torch.float32).contiguous(), beta.contiguous(), state, out,
        BS, HK=HK, HV=HV, REP=HV // HK, DK=DK, DV=DV, BV=BV,
        Q_SCALE=DK ** -0.5, EPS=float(eps), num_warps=4,
    )
    return out, state


__all__ = [
    "fused_qwen4_rmsnorm",
    "fused_rmsnorm_gated",
    "fused_hc_mix",
    "fused_hc_inject",
    "fused_causal_conv4_silu",
    "triton_chunk_gated_delta_rule",
    "triton_gdn_decode_step",
    "apply_partial_rope_bshd",
    "triton_qsa_select_blocks",
    "triton_qsa_attention",
    "qwen4_moe_experts_grouped_mm",
    "qwen4_moe_experts_forward",
    "Qwen4ChunkedLMHeadCE",
]
