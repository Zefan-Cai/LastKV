"""Fused Triton elementwise, RMSNorm, FP8 quantization, and in-place weight-sync primitives.

Provides single-pass Triton kernels on CUDA with exact PyTorch CPU fallbacks so every
downstream training and inference module stays portable across CPU tests and Hopper GPUs.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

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


if _TRITON_AVAILABLE:

    @triton.jit
    def _rmsnorm_fwd_kernel(
        X_ptr,
        W_ptr,
        Y_ptr,
        RSTD_ptr,
        stride_x,
        stride_y,
        N_COLS: tl.constexpr,
        EPS: tl.constexpr,
        CENTERED: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_N).to(tl.int64)
        mask = cols < N_COLS
        x = tl.load(X_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        mean_sq = tl.sum(x * x, axis=0) / N_COLS
        rstd = tl.rsqrt(mean_sq + EPS)
        tl.store(RSTD_ptr + row, rstd)
        y = x * rstd
        if HAS_WEIGHT:
            w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            y = y * (1.0 + w) if CENTERED else y * w
        tl.store(Y_ptr + row * stride_y + cols, y, mask=mask)

    @triton.jit
    def _rmsnorm_bwd_dx_dw_kernel(
        DY_ptr,
        X_ptr,
        W_ptr,
        RSTD_ptr,
        DX_ptr,
        DW_PART_ptr,
        stride_dy,
        stride_x,
        stride_dx,
        N_ROWS,
        N_COLS: tl.constexpr,
        CENTERED: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_N).to(tl.int64)
        mask = cols < N_COLS
        if HAS_WEIGHT:
            w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            scale = (1.0 + w) if CENTERED else w
            dw_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        else:
            scale = 1.0

        row_start = pid * ROWS_PER_CTA
        for r in range(ROWS_PER_CTA):
            row = row_start + r
            if row < N_ROWS:
                x = tl.load(X_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
                dy = tl.load(DY_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
                rstd = tl.load(RSTD_ptr + row).to(tl.float32)
                x_hat = x * rstd
                if HAS_WEIGHT:
                    dw_acc += dy * x_hat
                    dy_s = dy * scale
                else:
                    dy_s = dy
                c = tl.sum(dy_s * x_hat, axis=0) / N_COLS
                dx = rstd * (dy_s - x_hat * c)
                tl.store(DX_ptr + row * stride_dx + cols, dx, mask=mask)

        if HAS_WEIGHT:
            tl.store(DW_PART_ptr + pid * N_COLS + cols, dw_acc, mask=mask)

    @triton.jit
    def _silu_mul_fwd_kernel(G_ptr, U_ptr, O_ptr, N, BLOCK: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < N
        g = tl.load(G_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(U_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        tl.store(O_ptr + offs, g * sig * u, mask=mask)

    @triton.jit
    def _silu_mul_bwd_kernel(DO_ptr, G_ptr, U_ptr, DG_ptr, DU_ptr, N, BLOCK: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < N
        do = tl.load(DO_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(G_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(U_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        silu_g = g * sig
        du = do * silu_g
        dg = do * u * sig * (1.0 + g * (1.0 - sig))
        tl.store(DG_ptr + offs, dg, mask=mask)
        tl.store(DU_ptr + offs, du, mask=mask)

    @triton.jit
    def _sigmoid_mul_fwd_kernel(X_ptr, G_ptr, O_ptr, N, BLOCK: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < N
        x = tl.load(X_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(G_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(O_ptr + offs, x * tl.sigmoid(g), mask=mask)

    @triton.jit
    def _sigmoid_mul_bwd_kernel(DO_ptr, X_ptr, G_ptr, DX_ptr, DG_ptr, N, BLOCK: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < N
        do = tl.load(DO_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(X_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(G_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        tl.store(DX_ptr + offs, do * sig, mask=mask)
        tl.store(DG_ptr + offs, do * x * sig * (1.0 - sig), mask=mask)

    @triton.jit
    def _fp8_pertensor_amax_kernel(X_ptr, PART_ptr, N, BLOCK: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < N
        v = tl.load(X_ptr + offs, mask=m, other=0.0).to(tl.float32)
        tl.store(PART_ptr + pid, tl.max(tl.abs(v), axis=0))

    @triton.jit
    def _fp8_pertensor_cast_kernel(X_ptr, INV_SCALE_ptr, Q_ptr, N, BLOCK: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < N
        inv_sc = tl.load(INV_SCALE_ptr)
        v = tl.load(X_ptr + offs, mask=m, other=0.0).to(tl.float32)
        q = tl.clamp(v * inv_sc, -448.0, 448.0).to(tl.float8e4nv)
        tl.store(Q_ptr + offs, q, mask=m)


class _FusedRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: Optional[torch.Tensor], eps: float, centered: bool):
        orig_shape = x.shape
        D = orig_shape[-1]
        x2d = x.reshape(-1, D).contiguous()
        M = x2d.shape[0]
        y = torch.empty_like(x2d)
        rstd = torch.empty((M,), device=x.device, dtype=torch.float32)
        BLOCK_N = triton.next_power_of_2(D)
        has_w = weight is not None
        w_ptr = weight.contiguous() if has_w else x2d
        _rmsnorm_fwd_kernel[(M,)](
            x2d,
            w_ptr,
            y,
            rstd,
            x2d.stride(0),
            y.stride(0),
            N_COLS=D,
            EPS=float(eps),
            CENTERED=bool(centered),
            HAS_WEIGHT=has_w,
            BLOCK_N=BLOCK_N,
            num_warps=8 if BLOCK_N >= 4096 else 4,
        )
        ctx.save_for_backward(x2d, weight if has_w else torch.empty(0, device=x.device), rstd)
        ctx.has_w = has_w
        ctx.centered = bool(centered)
        ctx.orig_shape = orig_shape
        return y.view(orig_shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x2d, weight, rstd = ctx.saved_tensors
        M, D = x2d.shape
        dy2d = dy.reshape(M, D).contiguous()
        dx = torch.empty_like(x2d)
        BLOCK_N = triton.next_power_of_2(D)
        rows_per_cta = max(1, (M + 255) // 256)
        n_ctas = (M + rows_per_cta - 1) // rows_per_cta
        dw_part = torch.empty((n_ctas, D), device=x2d.device, dtype=torch.float32) if ctx.has_w else dx
        w_ptr = weight.contiguous() if ctx.has_w else x2d
        _rmsnorm_bwd_dx_dw_kernel[(n_ctas,)](
            dy2d,
            x2d,
            w_ptr,
            rstd,
            dx,
            dw_part,
            dy2d.stride(0),
            x2d.stride(0),
            dx.stride(0),
            M,
            N_COLS=D,
            CENTERED=ctx.centered,
            HAS_WEIGHT=ctx.has_w,
            ROWS_PER_CTA=rows_per_cta,
            BLOCK_N=BLOCK_N,
            num_warps=8 if BLOCK_N >= 4096 else 4,
        )
        dw = dw_part.sum(dim=0).to(weight.dtype) if ctx.has_w else None
        return dx.view(ctx.orig_shape), dw, None, None


class _FusedSiLUMulFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor):
        g = gate.contiguous()
        u = up.contiguous()
        out = torch.empty_like(g)
        N = g.numel()
        BLOCK = 1024
        _silu_mul_fwd_kernel[(triton.cdiv(N, BLOCK),)](g, u, out, N, BLOCK=BLOCK, num_warps=4)
        ctx.save_for_backward(g, u)
        return out

    @staticmethod
    def backward(ctx, do: torch.Tensor):
        g, u = ctx.saved_tensors
        do_c = do.contiguous()
        dg = torch.empty_like(g)
        du = torch.empty_like(u)
        N = g.numel()
        BLOCK = 1024
        _silu_mul_bwd_kernel[(triton.cdiv(N, BLOCK),)](do_c, g, u, dg, du, N, BLOCK=BLOCK, num_warps=4)
        return dg, du


class _FusedSigmoidMulFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, g: torch.Tensor):
        xc, gc = x.contiguous(), g.contiguous()
        out = torch.empty_like(xc)
        N = xc.numel()
        BLOCK = 1024
        _sigmoid_mul_fwd_kernel[(triton.cdiv(N, BLOCK),)](xc, gc, out, N, BLOCK=BLOCK, num_warps=4)
        ctx.save_for_backward(xc, gc)
        return out

    @staticmethod
    def backward(ctx, do: torch.Tensor):
        xc, gc = ctx.saved_tensors
        doc = do.contiguous()
        dx = torch.empty_like(xc)
        dg = torch.empty_like(gc)
        N = xc.numel()
        BLOCK = 1024
        _sigmoid_mul_bwd_kernel[(triton.cdiv(N, BLOCK),)](doc, xc, gc, dx, dg, N, BLOCK=BLOCK, num_warps=4)
        return dx, dg


def fused_centered_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Single-pass Triton centered RMSNorm: ``x * rsqrt(mean(x^2) + eps) * (1 + weight)``."""
    if not (_TRITON_AVAILABLE and x.is_cuda):
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + weight.float())
        return y.type_as(x)
    return _FusedRMSNormFn.apply(x, weight, eps, True)


def fused_rmsnorm(x: torch.Tensor, weight: Optional[torch.Tensor] = None, eps: float = 1e-6) -> torch.Tensor:
    """Single-pass Triton standard/weightless RMSNorm."""
    if not (_TRITON_AVAILABLE and x.is_cuda):
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
        if weight is not None:
            y = y * weight.float()
        return y.type_as(x)
    return _FusedRMSNormFn.apply(x, weight, eps, False)


def fused_silu_mul(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Single-pass Triton SwiGLU activation: ``silu(gate) * up``."""
    if not (_TRITON_AVAILABLE and gate.is_cuda and up.is_cuda):
        return (F.silu(gate.float()) * up.float()).type_as(gate)
    return _FusedSiLUMulFn.apply(gate, up)


def fused_sigmoid_mul(x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """Single-pass Triton sigmoid gating: ``x * sigmoid(g)``."""
    if not (_TRITON_AVAILABLE and x.is_cuda and g.is_cuda):
        return (x.float() * torch.sigmoid(g.float())).type_as(x)
    return _FusedSigmoidMulFn.apply(x, g)


def _cuda_has_native_fp8_e4m3(dev: torch.device) -> bool:
    """Return True iff ``dev`` is an Ada/Hopper/Blackwell (sm_89+) GPU with native Triton fp8e4nv support."""
    return dev.type == "cuda" and torch.cuda.is_available() and torch.cuda.get_device_capability(dev) >= (8, 9)


@torch.no_grad()
def quant_fp8_per_tensor_triton(
    w_bf16: torch.Tensor,
    out_q: Optional[torch.Tensor] = None,
    out_scale: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-tensor E4M3 FP8 quantization matching vLLM ``fp8_per_tensor_static``.

    Uses the fused Triton kernel on Ada/Hopper/Blackwell (``sm_89+``) where native ``fp8e4nv`` is
    supported, and falls back cleanly to exact PyTorch E4M3FN casting on ``sm < 89`` (e.g. Turing /
    Ampere) and CPU. When ``out_q`` and ``out_scale`` are supplied, writes in-place preserving ``data_ptr()``.
    """
    wc = w_bf16.contiguous()
    if not (_TRITON_AVAILABLE and wc.is_cuda and _cuda_has_native_fp8_e4m3(wc.device)):
        wf = wc.float()
        amax = wf.abs().amax().clamp(min=1e-12)
        sc = (amax * (1.0 / 448.0)).view(1)
        q_val = (wf * (448.0 / amax)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        if out_scale is not None:
            out_scale.copy_(sc.view_as(out_scale))
            scale_ret = out_scale
        else:
            scale_ret = sc
        if out_q is not None:
            out_q.copy_(q_val.view_as(out_q))
            q_ret = out_q
        else:
            q_ret = q_val
        return q_ret, scale_ret

    N = wc.numel()
    BLOCK = 4096
    n_blk = triton.cdiv(N, BLOCK)
    part = torch.empty((n_blk,), device=wc.device, dtype=torch.float32)
    _fp8_pertensor_amax_kernel[(n_blk,)](wc, part, N, BLOCK=BLOCK, num_warps=4)
    amax = part.amax().clamp(min=1e-12)
    sc = (amax * (1.0 / 448.0)).view(1)
    inv_sc = (448.0 / amax).view(1)
    if out_scale is not None:
        out_scale.copy_(sc.view_as(out_scale))
        scale_ret = out_scale
    else:
        scale_ret = sc
    q = out_q if out_q is not None else torch.empty(wc.shape, dtype=torch.float8_e4m3fn, device=wc.device)
    _fp8_pertensor_cast_kernel[(n_blk,)](wc, inv_sc, q, N, BLOCK=BLOCK, num_warps=4)
    return q, scale_ret


@torch.no_grad()
def copy_payload_inplace_verify(
    dst_tensors: Dict[str, torch.Tensor],
    src_payload: Dict[str, torch.Tensor],
) -> Tuple[int, int]:
    """Copy tensors in-place (``dst.copy_(src)``) and assert 100% ``data_ptr()`` invariance."""
    ptrs_before = {k: v.data_ptr() for k, v in dst_tensors.items() if k in src_payload}
    copied = 0
    for k, src in src_payload.items():
        if k in dst_tensors:
            dst = dst_tensors[k]
            dst.copy_(src.to(device=dst.device, dtype=dst.dtype).view_as(dst), non_blocking=True)
            copied += 1
    invariants = sum(1 for k, ptr in ptrs_before.items() if dst_tensors[k].data_ptr() == ptr)
    assert invariants == copied, f"data_ptr() changed during in-place sync: {invariants}/{copied}"
    return copied, invariants


__all__ = [
    "fused_centered_rmsnorm",
    "fused_rmsnorm",
    "fused_silu_mul",
    "fused_sigmoid_mul",
    "quant_fp8_per_tensor_triton",
    "copy_payload_inplace_verify",
]
