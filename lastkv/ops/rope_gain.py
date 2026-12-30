"""Fused Key-Regain + 3-Axis RoPE Kernel (Triton CUDA + Exact PyTorch Fallback).

Used by autoregressive Video generation (``LastKV-H3`` AKV-Local) to project shared
pre-RoPE unit-direction keys ``K_dir`` into each consumer layer's key space on-the-fly:
    ``K_out = RoPE(K_dir * gain, cos, sin)``
in a single coalesced bandwidth-optimal pass into a fixed O(1)-memory ``K_tile`` buffer.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:  # pragma: no cover - CPU / non-Triton environments
    triton = None
    tl = None
    _TRITON_AVAILABLE = False


if _TRITON_AVAILABLE:

    @triton.jit
    def _regain_k_rope_bhsd_kernel(
        K_in_ptr,
        Cos_ptr,
        Sin_ptr,
        Gain_ptr,
        K_out_ptr,
        si_b,
        si_h,
        si_s,
        so_b,
        so_h,
        so_s,
        sc_s,
        S_tile,
        H,
        BLOCK_S: tl.constexpr,
    ):
        """Apply ``RoPE(K_dir * gain, cos, sin)`` on ``(B, H, S_tile, 128)`` with 128-wide coalesced I/O."""
        pid_s = tl.program_id(0)
        pid_bh = tl.program_id(1)
        pid_b = pid_bh // H
        pid_h = pid_bh % H

        offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
        mask_s = offs_s < S_tile

        o32 = tl.arange(0, 32)
        o16 = tl.arange(0, 16)

        in_base = K_in_ptr + pid_b * si_b + pid_h * si_h + offs_s[:, None] * si_s
        out_base = K_out_ptr + pid_b * so_b + pid_h * so_h + offs_s[:, None] * so_s
        c_base = Cos_ptr + offs_s[:, None] * sc_s
        s_base = Sin_ptr + offs_s[:, None] * sc_s
        out_dtype = K_out_ptr.dtype.element_ty

        # Part A: rotary pairs (0..31) <-> (48..79)
        g_a0 = tl.load(Gain_ptr + o32).to(tl.float32)
        g_b0 = tl.load(Gain_ptr + (48 + o32)).to(tl.float32)
        k_a0 = tl.load(in_base + o32[None, :], mask=mask_s[:, None], other=0.0).to(tl.float32) * g_a0[None, :]
        k_b0 = tl.load(in_base + (48 + o32)[None, :], mask=mask_s[:, None], other=0.0).to(tl.float32) * g_b0[None, :]
        c0 = tl.load(c_base + o32[None, :], mask=mask_s[:, None], other=1.0).to(tl.float32)
        s0 = tl.load(s_base + o32[None, :], mask=mask_s[:, None], other=0.0).to(tl.float32)
        tl.store(out_base + o32[None, :], (k_a0 * c0 - k_b0 * s0).to(out_dtype), mask=mask_s[:, None])
        tl.store(out_base + (48 + o32)[None, :], (k_b0 * c0 + k_a0 * s0).to(out_dtype), mask=mask_s[:, None])

        # Part B: rotary pairs (32..47) <-> (80..95)
        g_a1 = tl.load(Gain_ptr + (32 + o16)).to(tl.float32)
        g_b1 = tl.load(Gain_ptr + (80 + o16)).to(tl.float32)
        k_a1 = tl.load(in_base + (32 + o16)[None, :], mask=mask_s[:, None], other=0.0).to(tl.float32) * g_a1[None, :]
        k_b1 = tl.load(in_base + (80 + o16)[None, :], mask=mask_s[:, None], other=0.0).to(tl.float32) * g_b1[None, :]
        c1 = tl.load(c_base + (32 + o16)[None, :], mask=mask_s[:, None], other=1.0).to(tl.float32)
        s1 = tl.load(s_base + (32 + o16)[None, :], mask=mask_s[:, None], other=0.0).to(tl.float32)
        tl.store(out_base + (32 + o16)[None, :], (k_a1 * c1 - k_b1 * s1).to(out_dtype), mask=mask_s[:, None])
        tl.store(out_base + (80 + o16)[None, :], (k_b1 * c1 + k_a1 * s1).to(out_dtype), mask=mask_s[:, None])

        # Part C: pass-through (96..127)
        g_p = tl.load(Gain_ptr + (96 + o32)).to(tl.float32)
        k_p = tl.load(in_base + (96 + o32)[None, :], mask=mask_s[:, None], other=0.0).to(tl.float32) * g_p[None, :]
        tl.store(out_base + (96 + o32)[None, :], k_p.to(out_dtype), mask=mask_s[:, None])


def regain_k_rope_bhsd(
    k_dir: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    gain: torch.Tensor,
    out: torch.Tensor | None = None,
    *,
    cos_doubled: bool | None = None,
) -> torch.Tensor:
    """Compute ``RoPE(k_dir * gain, cos, sin)`` on ``(B, H, S, D)`` (Triton on CUDA D=128, FP32 fallback elsewhere).

    Accepts both doubled ``(S, rot_dim)`` cos/sin tables (e.g. ``(S, 96)`` from ``LastKVH3RotaryPosEmbed``)
    and half-width ``(S, rot_dim // 2)`` tables (e.g. ``(S, 48)``).
    """
    B, H, S, D = k_dir.shape
    c_dim = cos.shape[-1]
    if cos_doubled is None:
        cos_doubled = (2 * c_dim) > D
    half = (c_dim // 2) if cos_doubled else c_dim
    rot_dim = 2 * half
    if rot_dim > D:
        raise ValueError(f"Rotary dim ({rot_dim}) exceeds head_dim ({D})")

    needs_grad = torch.is_grad_enabled() and (
        k_dir.requires_grad or gain.requires_grad or cos.requires_grad or sin.requires_grad
    )

    if (
        _TRITON_AVAILABLE
        and k_dir.is_cuda
        and not needs_grad
        and D == 128
        and half == 48
    ):
        if out is None:
            out = torch.empty_like(k_dir)
        BLOCK_S = 64
        grid = (triton.cdiv(S, BLOCK_S), B * H)
        _regain_k_rope_bhsd_kernel[grid](
            k_dir,
            cos,
            sin,
            gain,
            out,
            k_dir.stride(0),
            k_dir.stride(1),
            k_dir.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            cos.stride(0),
            S,
            H,
            BLOCK_S=BLOCK_S,
            num_warps=4,
        )
        return out

    # Exact differentiable FP32 PyTorch fallback supporting any head_dim and rotary split
    k_g = k_dir.float() * gain.float().view(1, 1, 1, D)
    c = (cos[..., :half] if cos_doubled else cos).float()
    s = (sin[..., :half] if cos_doubled else sin).float()
    if c.ndim == 2:
        c = c.view(1, 1, S, half)
        s = s.view(1, 1, S, half)

    k_a = k_g[..., :half]
    k_b = k_g[..., half:rot_dim]
    r_a = k_a * c - k_b * s
    r_b = k_b * c + k_a * s
    if rot_dim < D:
        res = torch.cat([r_a, r_b, k_g[..., rot_dim:]], dim=-1)
    else:
        res = torch.cat([r_a, r_b], dim=-1)

    target_dtype = out.dtype if out is not None else k_dir.dtype
    res = res.to(target_dtype)
    if out is not None:
        out.copy_(res)
        return out
    return res


if _TRITON_AVAILABLE:

    @triton.jit
    def _fused_qk_rmsnorm_rope_bhsd_kernel(
        Q_in_ptr,
        K_in_ptr,
        Cos_ptr,
        Sin_ptr,
        WQ_ptr,
        WK_ptr,
        Q_out_ptr,
        K_out_ptr,
        K_dir_ptr,
        sq_b, sq_s, sq_h,
        sk_b, sk_s, sk_h,
        so_b, so_h, so_s,
        sd_b, sd_s, sd_h,
        sc_s,
        eps,
        S,
        H,
        WRITE_K_DIR: tl.constexpr,
    ):
        """Fused RMSNorm + 3-axis RoPE + (B,S,H,128) -> (B,H,S,128) for Video LastKV-H3."""
        pid_s = tl.program_id(0)
        pid_bh = tl.program_id(1)
        pid_b = pid_bh // H
        pid_h = pid_bh % H
        if pid_s >= S:
            return

        o32 = tl.arange(0, 32)
        o16 = tl.arange(0, 16)
        o128 = tl.arange(0, 128)

        q_in_base = Q_in_ptr + pid_b * sq_b + pid_s * sq_s + pid_h * sq_h
        k_in_base = K_in_ptr + pid_b * sk_b + pid_s * sk_s + pid_h * sk_h
        out_base = pid_b * so_b + pid_h * so_h + pid_s * so_s
        c_base = Cos_ptr + pid_s * sc_s
        s_base = Sin_ptr + pid_s * sc_s

        # 1. Compute FP32 RMS scale for Q and K across D=128
        qv = tl.load(q_in_base + o128).to(tl.float32)
        kv = tl.load(k_in_base + o128).to(tl.float32)
        q_rrms = tl.math.rsqrt(tl.sum(qv * qv, axis=0) * (1.0 / 128.0) + eps)
        k_rrms = tl.math.rsqrt(tl.sum(kv * kv, axis=0) * (1.0 / 128.0) + eps)

        if WRITE_K_DIR:
            k_dir_base = K_dir_ptr + pid_b * sd_b + pid_s * sd_s + pid_h * sd_h
            tl.store(k_dir_base + o128, (kv * k_rrms).to(K_dir_ptr.dtype.element_ty))

        q_dtype = Q_out_ptr.dtype.element_ty
        k_dtype = K_out_ptr.dtype.element_ty

        # Load cos/sin [0..31] & [32..47] once, reuse for BOTH Q and K!
        c0 = tl.load(c_base + o32).to(tl.float32)
        s0 = tl.load(s_base + o32).to(tl.float32)
        c1 = tl.load(c_base + (32 + o16)).to(tl.float32)
        s1 = tl.load(s_base + (32 + o16)).to(tl.float32)

        # Part A: rotary pairs (0..31) <-> (48..79)
        qa0 = tl.load(q_in_base + o32).to(tl.float32) * q_rrms * tl.load(WQ_ptr + o32).to(tl.float32)
        qb0 = tl.load(q_in_base + (48 + o32)).to(tl.float32) * q_rrms * tl.load(WQ_ptr + (48 + o32)).to(tl.float32)
        tl.store(Q_out_ptr + out_base + o32, (qa0 * c0 - qb0 * s0).to(q_dtype))
        tl.store(Q_out_ptr + out_base + (48 + o32), (qb0 * c0 + qa0 * s0).to(q_dtype))

        ka0 = tl.load(k_in_base + o32).to(tl.float32) * k_rrms * tl.load(WK_ptr + o32).to(tl.float32)
        kb0 = tl.load(k_in_base + (48 + o32)).to(tl.float32) * k_rrms * tl.load(WK_ptr + (48 + o32)).to(tl.float32)
        tl.store(K_out_ptr + out_base + o32, (ka0 * c0 - kb0 * s0).to(k_dtype))
        tl.store(K_out_ptr + out_base + (48 + o32), (kb0 * c0 + ka0 * s0).to(k_dtype))

        # Part B: rotary pairs (32..47) <-> (80..95)
        qa1 = tl.load(q_in_base + (32 + o16)).to(tl.float32) * q_rrms * tl.load(WQ_ptr + (32 + o16)).to(tl.float32)
        qb1 = tl.load(q_in_base + (80 + o16)).to(tl.float32) * q_rrms * tl.load(WQ_ptr + (80 + o16)).to(tl.float32)
        tl.store(Q_out_ptr + out_base + (32 + o16), (qa1 * c1 - qb1 * s1).to(q_dtype))
        tl.store(Q_out_ptr + out_base + (80 + o16), (qb1 * c1 + qa1 * s1).to(q_dtype))

        ka1 = tl.load(k_in_base + (32 + o16)).to(tl.float32) * k_rrms * tl.load(WK_ptr + (32 + o16)).to(tl.float32)
        kb1 = tl.load(k_in_base + (80 + o16)).to(tl.float32) * k_rrms * tl.load(WK_ptr + (80 + o16)).to(tl.float32)
        tl.store(K_out_ptr + out_base + (32 + o16), (ka1 * c1 - kb1 * s1).to(k_dtype))
        tl.store(K_out_ptr + out_base + (80 + o16), (kb1 * c1 + ka1 * s1).to(k_dtype))

        # Part C: pass-through (96..127)
        qp = tl.load(q_in_base + (96 + o32)).to(tl.float32) * q_rrms * tl.load(WQ_ptr + (96 + o32)).to(tl.float32)
        kp = tl.load(k_in_base + (96 + o32)).to(tl.float32) * k_rrms * tl.load(WK_ptr + (96 + o32)).to(tl.float32)
        tl.store(Q_out_ptr + out_base + (96 + o32), qp.to(q_dtype))
        tl.store(K_out_ptr + out_base + (96 + o32), kp.to(k_dtype))


def fused_qk_rmsnorm_rope_bhsd(
    q_bshd: torch.Tensor,
    k_bshd: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    eps: float = 1e-5,
    *,
    return_k_dir: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Fused Q/K RMSNorm + 3-axis RoPE + (B,S,H,D) -> (B,H,S,D) transpose (Triton CUDA + CPU fallback)."""
    B, S, H, D = q_bshd.shape
    c_dim = cos.shape[-1]
    cos_doubled = (2 * c_dim) > D
    half = (c_dim // 2) if cos_doubled else c_dim
    needs_grad = torch.is_grad_enabled() and (
        q_bshd.requires_grad or k_bshd.requires_grad or w_q.requires_grad or w_k.requires_grad
    )

    if _TRITON_AVAILABLE and q_bshd.is_cuda and not needs_grad and D == 128 and half == 48:
        q_out = torch.empty((B, H, S, D), device=q_bshd.device, dtype=q_bshd.dtype)
        k_out = torch.empty((B, H, S, D), device=k_bshd.device, dtype=k_bshd.dtype)
        k_dir = torch.empty((B, S, H, D), device=k_bshd.device, dtype=k_bshd.dtype) if return_k_dir else k_bshd
        _fused_qk_rmsnorm_rope_bhsd_kernel[(S, B * H)](
            q_bshd,
            k_bshd,
            cos,
            sin,
            w_q,
            w_k,
            q_out,
            k_out,
            k_dir,
            q_bshd.stride(0), q_bshd.stride(1), q_bshd.stride(2),
            k_bshd.stride(0), k_bshd.stride(1), k_bshd.stride(2),
            q_out.stride(0), q_out.stride(1), q_out.stride(2),
            k_dir.stride(0), k_dir.stride(1), k_dir.stride(2),
            cos.stride(0),
            float(eps),
            S,
            H,
            WRITE_K_DIR=return_k_dir,
            num_warps=4,
        )
        return q_out, k_out, (k_dir if return_k_dir else None)

    q_u = q_bshd.float() * torch.rsqrt(q_bshd.float().pow(2).mean(dim=-1, keepdim=True) + eps)
    k_u = k_bshd.float() * torch.rsqrt(k_bshd.float().pow(2).mean(dim=-1, keepdim=True) + eps)
    q_out = regain_k_rope_bhsd(q_u.transpose(1, 2), cos, sin, w_q, cos_doubled=cos_doubled).to(q_bshd.dtype).contiguous()
    k_out = regain_k_rope_bhsd(k_u.transpose(1, 2), cos, sin, w_k, cos_doubled=cos_doubled).to(k_bshd.dtype).contiguous()
    k_dir_out = k_u.to(k_bshd.dtype).contiguous() if return_k_dir else None
    return q_out, k_out, k_dir_out


if _TRITON_AVAILABLE:

    @triton.jit
    def _fused_adaln_rmsnorm_kernel(
        X_ptr,
        W_ptr,
        Scale_ptr,
        Shift_ptr,
        Idx_ptr,
        Out_ptr,
        stride_xb,
        stride_xs,
        stride_scale_m,
        stride_shift_m,
        stride_ob,
        stride_os,
        eps,
        S,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Fused RMSNorm + indexed AdaLN modulation: ``RMSNorm(x, w) * (1 + scale[idx[s]]) + shift[idx[s]]``."""
        pid = tl.program_id(0)
        b = pid // S
        s = pid % S
        idx = tl.load(Idx_ptr + s).to(tl.int64)

        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        x = tl.load(X_ptr + b * stride_xb + s * stride_xs + offs, mask=mask, other=0.0).to(tl.float32)
        rrms = tl.math.rsqrt(tl.sum(x * x, axis=0) * (1.0 / D) + eps)
        w = tl.load(W_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sc = tl.load(Scale_ptr + idx * stride_scale_m + offs, mask=mask, other=0.0).to(tl.float32)
        sh = tl.load(Shift_ptr + idx * stride_shift_m + offs, mask=mask, other=0.0).to(tl.float32)
        y = (x * rrms * w) * (1.0 + sc) + sh
        tl.store(Out_ptr + b * stride_ob + s * stride_os + offs, y.to(Out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _fused_gated_residual_add_kernel(
        Res_ptr,
        X_ptr,
        Gate_ptr,
        Idx_ptr,
        Out_ptr,
        stride_rb,
        stride_rs,
        stride_xb,
        stride_xs,
        stride_gate_m,
        stride_ob,
        stride_os,
        S,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Fused indexed gated residual: ``residual + gate[idx[s]] * x``."""
        pid_row = tl.program_id(0)
        pid_d = tl.program_id(1)
        b = pid_row // S
        s = pid_row % S
        idx = tl.load(Idx_ptr + s).to(tl.int64)

        offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = offs < D
        res = tl.load(Res_ptr + b * stride_rb + s * stride_rs + offs, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(X_ptr + b * stride_xb + s * stride_xs + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(Gate_ptr + idx * stride_gate_m + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(Out_ptr + b * stride_ob + s * stride_os + offs, (res + g * x).to(Out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _fused_swiglu_chunk2_kernel(
        In_ptr,
        Out_ptr,
        N_rows,
        D_ff,
        stride_in_r,
        stride_out_r,
        BLOCK_D: tl.constexpr,
    ):
        """Fused ``x1 * silu(x2)`` directly on ``[..., 2 * D_ff]`` without strided chunk copies."""
        row = tl.program_id(0)
        pid_d = tl.program_id(1)
        if row >= N_rows:
            return
        offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = offs < D_ff
        base = row.to(tl.int64) * stride_in_r
        x1 = tl.load(In_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(In_ptr + base + D_ff + offs, mask=mask, other=0.0).to(tl.float32)
        y = x1 * (x2 / (1.0 + tl.exp(-x2)))
        tl.store(Out_ptr + row.to(tl.int64) * stride_out_r + offs, y.to(Out_ptr.dtype.element_ty), mask=mask)


def fused_adaln_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale_table: torch.Tensor,
    shift_table: torch.Tensor,
    indices: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Compute ``RMSNorm(x, weight, eps) * (1 + scale_table[indices]) + shift_table[indices]`` in 1 pass."""
    needs_grad = torch.is_grad_enabled() and (
        x.requires_grad or weight.requires_grad or scale_table.requires_grad or shift_table.requires_grad
    )
    B, S, D = x.shape
    if (
        _TRITON_AVAILABLE
        and x.is_cuda
        and not needs_grad
        and x.stride(-1) == 1
        and weight.stride(-1) == 1
        and scale_table.stride(-1) == 1
        and shift_table.stride(-1) == 1
        and D <= 8192
    ):
        out = torch.empty_like(x)
        BLOCK_D = triton.next_power_of_2(D)
        num_warps = 4 if BLOCK_D <= 2048 else 8
        _fused_adaln_rmsnorm_kernel[(B * S,)](
            x,
            weight,
            scale_table,
            shift_table,
            indices,
            out,
            x.stride(0),
            x.stride(1),
            scale_table.stride(0),
            shift_table.stride(0),
            out.stride(0),
            out.stride(1),
            float(eps),
            S,
            D=D,
            BLOCK_D=BLOCK_D,
            num_warps=num_warps,
        )
        return out

    x_norm = torch.nn.functional.rms_norm(x, (D,), weight, eps=eps)
    return x_norm * (1.0 + scale_table.index_select(0, indices)) + shift_table.index_select(0, indices)


def fused_gated_residual_add(
    residual: torch.Tensor,
    x: torch.Tensor,
    gate_table: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    """Compute ``residual + gate_table[indices] * x`` in 1 pass without ``index_select`` materialization."""
    needs_grad = torch.is_grad_enabled() and (
        residual.requires_grad or x.requires_grad or gate_table.requires_grad
    )
    B, S, D = residual.shape
    if (
        _TRITON_AVAILABLE
        and residual.is_cuda
        and not needs_grad
        and residual.stride(-1) == 1
        and x.stride(-1) == 1
        and gate_table.stride(-1) == 1
    ):
        out = torch.empty_like(residual)
        BLOCK_D = 1024
        grid = (B * S, triton.cdiv(D, BLOCK_D))
        _fused_gated_residual_add_kernel[grid](
            residual,
            x,
            gate_table,
            indices,
            out,
            residual.stride(0),
            residual.stride(1),
            x.stride(0),
            x.stride(1),
            gate_table.stride(0),
            out.stride(0),
            out.stride(1),
            S,
            D=D,
            BLOCK_D=BLOCK_D,
            num_warps=4,
        )
        return out

    return residual + gate_table.index_select(0, indices) * x


def fused_swiglu_chunk2(proj_out: torch.Tensor) -> torch.Tensor:
    """Compute ``x1 * silu(x2)`` on ``(..., 2 * D_ff)`` in a single coalesced pass."""
    needs_grad = torch.is_grad_enabled() and proj_out.requires_grad
    d_ff = proj_out.shape[-1] // 2
    if _TRITON_AVAILABLE and proj_out.is_cuda and not needs_grad and proj_out.is_contiguous():
        in_2d = proj_out.view(-1, 2 * d_ff)
        n_rows = in_2d.shape[0]
        out = torch.empty((*proj_out.shape[:-1], d_ff), device=proj_out.device, dtype=proj_out.dtype)
        out_2d = out.view(n_rows, d_ff)
        BLOCK_D = 1024
        grid = (n_rows, triton.cdiv(d_ff, BLOCK_D))
        _fused_swiglu_chunk2_kernel[grid](
            in_2d,
            out_2d,
            n_rows,
            d_ff,
            in_2d.stride(0),
            out_2d.stride(0),
            BLOCK_D=BLOCK_D,
            num_warps=4,
        )
        return out

    x1, x2 = proj_out.chunk(2, dim=-1)
    return x1 * torch.nn.functional.silu(x2)


triton_regain_k_rope_bhsd = regain_k_rope_bhsd
