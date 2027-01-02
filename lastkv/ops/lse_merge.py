"""Unified Online-Softmax Log-Sum-Exp (LSE) Merge Kernels (Triton CUDA + Differentiable PyTorch).

Merges outputs ``(O_m, LSE_m)`` from disjoint attention key partitions ``J_1, ..., J_M``:
  - ``LSE_tot = log(sum_m exp(LSE_m))``
  - ``O_tot   = sum_m exp(LSE_m - LSE_tot) * scale_m * O_m``

Supports both:
  - ``layout="bhsd"``: ``O`` of shape ``[B, H, Sq, D]``, ``LSE`` of shape ``[B, H, Sq]``
    (Video LastKV-H3 AKV, PyTorch SDPA, Hopper cuDNN FlashAttention)
  - ``layout="bshd"``: ``O`` of shape ``[B, Sq, H, D]``, ``LSE`` of shape ``[B, H, Sq]``
    (FlashAttention-2/3 multi-zone sliding-window training & inference)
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
    def _triton_merge_2way_bhsd_kernel(
        O1_ptr,
        LSE1_ptr,
        O2_ptr,
        LSE2_ptr,
        VScale_ptr,
        Out_ptr,
        LSE_out_ptr,
        N_rows,
        H,
        S_q,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        SCALE_O1: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        """Merge ``(O1 * v_scale?, LSE1)`` and ``(O2, LSE2)`` in ``[B, H, Sq, D]`` layout."""
        pid = tl.program_id(0)
        rows = pid * BLOCK_R + tl.arange(0, BLOCK_R)
        mask_r = rows < N_rows
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D

        lse1 = tl.load(LSE1_ptr + rows, mask=mask_r, other=float("-inf")).to(tl.float32)
        lse2 = tl.load(LSE2_ptr + rows, mask=mask_r, other=float("-inf")).to(tl.float32)
        m = tl.maximum(lse1, lse2)
        m_finite = m > float("-inf")
        safe_m = tl.where(m_finite, m, 0.0)

        w1 = tl.where(lse1 > float("-inf"), tl.exp(lse1 - safe_m), 0.0)
        w2 = tl.where(lse2 > float("-inf"), tl.exp(lse2 - safe_m), 0.0)
        denom = w1 + w2
        lse_tot = tl.where(denom > 0.0, safe_m + tl.log(denom), float("-inf"))
        tl.store(LSE_out_ptr + rows, lse_tot, mask=mask_r)

        inv_z = tl.where(denom > 0.0, 1.0 / denom, 0.0)
        a1 = w1 * inv_z
        a2 = w2 * inv_z

        if SCALE_O1:
            h_idx = (rows // S_q) % H
            vs = tl.load(VScale_ptr + h_idx, mask=mask_r, other=1.0).to(tl.float32)
            a1 = a1 * vs

        mask_2d = mask_r[:, None] & mask_d[None, :]
        row_offs = rows[:, None].to(tl.int64) * D + offs_d[None, :].to(tl.int64)
        o1 = tl.load(O1_ptr + row_offs, mask=mask_2d, other=0.0).to(tl.float32)
        o2 = tl.load(O2_ptr + row_offs, mask=mask_2d, other=0.0).to(tl.float32)

        c1 = tl.where(w1[:, None] > 0.0, a1[:, None] * o1, 0.0)
        c2 = tl.where(w2[:, None] > 0.0, a2[:, None] * o2, 0.0)
        out = (c1 + c2).to(Out_ptr.dtype.element_ty)
        tl.store(Out_ptr + row_offs, out, mask=mask_2d)

    @triton.jit
    def _triton_merge_2way_bshd_kernel(
        O1_ptr,
        LSE1_ptr,
        O2_ptr,
        LSE2_ptr,
        O_out_ptr,
        LSE_out_ptr,
        Q,
        H: tl.constexpr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        stride_o1b,
        stride_o1q,
        stride_o1h,
        stride_o1d,
        stride_o2b,
        stride_o2q,
        stride_o2h,
        stride_o2d,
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
    ):
        pid_bq = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        b = pid_bq // Q
        q = pid_bq - b * Q

        l1 = tl.load(LSE1_ptr + b * stride_l1b + h * stride_l1h + q * stride_l1q).to(tl.float32)
        l2 = tl.load(LSE2_ptr + b * stride_l2b + h * stride_l2h + q * stride_l2q).to(tl.float32)

        m = tl.maximum(l1, l2)
        safe_m = tl.where(m > float("-inf"), m, 0.0)
        w1 = tl.where(l1 > float("-inf"), tl.exp(l1 - safe_m), 0.0)
        w2 = tl.where(l2 > float("-inf"), tl.exp(l2 - safe_m), 0.0)
        denom = w1 + w2
        lse_tot = tl.where(denom > 0.0, safe_m + tl.log(denom), float("-inf"))
        tl.store(LSE_out_ptr + b * stride_lob + h * stride_loh + q * stride_loq, lse_tot)

        inv_d = tl.where(denom > 0.0, 1.0 / denom, 0.0)
        a1 = w1 * inv_d
        a2 = w2 * inv_d

        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = d_offs < D

        v1 = tl.load(
            O1_ptr + b * stride_o1b + q * stride_o1q + h * stride_o1h + d_offs * stride_o1d,
            mask=d_mask,
            other=0.0,
        ).to(tl.float32)
        v2 = tl.load(
            O2_ptr + b * stride_o2b + q * stride_o2q + h * stride_o2h + d_offs * stride_o2d,
            mask=d_mask,
            other=0.0,
        ).to(tl.float32)

        c1 = tl.where(w1 > 0.0, a1 * v1, 0.0)
        c2 = tl.where(w2 > 0.0, a2 * v2, 0.0)
        out = c1 + c2

        tl.store(
            O_out_ptr + b * stride_oob + q * stride_ooq + h * stride_ooh + d_offs * stride_ood,
            out.to(O_out_ptr.dtype.element_ty),
            mask=d_mask,
        )

    @triton.jit
    def _triton_merge_3way_bshd_kernel(
        O1_ptr,
        LSE1_ptr,
        O2_ptr,
        LSE2_ptr,
        O3_ptr,
        LSE3_ptr,
        O_out_ptr,
        LSE_out_ptr,
        Q,
        H: tl.constexpr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        stride_o1b,
        stride_o1q,
        stride_o1h,
        stride_o1d,
        stride_o2b,
        stride_o2q,
        stride_o2h,
        stride_o2d,
        stride_o3b,
        stride_o3q,
        stride_o3h,
        stride_o3d,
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
        stride_l3b,
        stride_l3h,
        stride_l3q,
        stride_lob,
        stride_loh,
        stride_loq,
    ):
        pid_bq = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        b = pid_bq // Q
        q = pid_bq - b * Q

        l1 = tl.load(LSE1_ptr + b * stride_l1b + h * stride_l1h + q * stride_l1q).to(tl.float32)
        l2 = tl.load(LSE2_ptr + b * stride_l2b + h * stride_l2h + q * stride_l2q).to(tl.float32)
        l3 = tl.load(LSE3_ptr + b * stride_l3b + h * stride_l3h + q * stride_l3q).to(tl.float32)

        m = tl.maximum(tl.maximum(l1, l2), l3)
        safe_m = tl.where(m > float("-inf"), m, 0.0)
        w1 = tl.where(l1 > float("-inf"), tl.exp(l1 - safe_m), 0.0)
        w2 = tl.where(l2 > float("-inf"), tl.exp(l2 - safe_m), 0.0)
        w3 = tl.where(l3 > float("-inf"), tl.exp(l3 - safe_m), 0.0)
        denom = w1 + w2 + w3
        lse_tot = tl.where(denom > 0.0, safe_m + tl.log(denom), float("-inf"))
        tl.store(LSE_out_ptr + b * stride_lob + h * stride_loh + q * stride_loq, lse_tot)

        inv_d = tl.where(denom > 0.0, 1.0 / denom, 0.0)
        a1 = w1 * inv_d
        a2 = w2 * inv_d
        a3 = w3 * inv_d

        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = d_offs < D

        v1 = tl.load(
            O1_ptr + b * stride_o1b + q * stride_o1q + h * stride_o1h + d_offs * stride_o1d,
            mask=d_mask,
            other=0.0,
        ).to(tl.float32)
        v2 = tl.load(
            O2_ptr + b * stride_o2b + q * stride_o2q + h * stride_o2h + d_offs * stride_o2d,
            mask=d_mask,
            other=0.0,
        ).to(tl.float32)
        v3 = tl.load(
            O3_ptr + b * stride_o3b + q * stride_o3q + h * stride_o3h + d_offs * stride_o3d,
            mask=d_mask,
            other=0.0,
        ).to(tl.float32)

        c1 = tl.where(w1 > 0.0, a1 * v1, 0.0)
        c2 = tl.where(w2 > 0.0, a2 * v2, 0.0)
        c3 = tl.where(w3 > 0.0, a3 * v3, 0.0)
        out = c1 + c2 + c3

        tl.store(
            O_out_ptr + b * stride_oob + q * stride_ooq + h * stride_ooh + d_offs * stride_ood,
            out.to(O_out_ptr.dtype.element_ty),
            mask=d_mask,
        )


def _pytorch_merge_lse_2way(
    o1: torch.Tensor,
    lse1: torch.Tensor,
    o2: torch.Tensor,
    lse2: torch.Tensor,
    *,
    v_scale: torch.Tensor | None = None,
    layout: str = "bhsd",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact differentiable FP32 online-softmax merge with full ``-inf`` / empty-row safety."""
    orig_dtype = o1.dtype
    l1 = lse1.float()
    l2 = lse2.float()
    if layout == "bshd":
        q_len = o1.shape[1]
        l1_q = l1[..., :q_len]
        l2_q = l2[..., :q_len]
    else:
        l1_q = l1
        l2_q = l2

    m = torch.maximum(l1_q, l2_q)
    safe_m = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
    f1 = torch.isfinite(l1_q)
    f2 = torch.isfinite(l2_q)
    w1 = torch.where(f1, torch.exp(torch.where(f1, l1_q - safe_m, torch.zeros_like(l1_q))), torch.zeros_like(l1_q))
    w2 = torch.where(f2, torch.exp(torch.where(f2, l2_q - safe_m, torch.zeros_like(l2_q))), torch.zeros_like(l2_q))
    denom = w1 + w2
    safe_denom = torch.where(denom > 0, denom, torch.ones_like(denom))
    a1 = w1 / safe_denom
    a2 = w2 / safe_denom

    if v_scale is not None:
        vs = v_scale.float().view(1, -1, 1)
        a1 = a1 * vs

    lse_q = torch.where(denom > 0, safe_m + torch.log(safe_denom), torch.full_like(safe_m, float("-inf")))

    if layout == "bshd":
        a1_e = a1.transpose(1, 2).unsqueeze(-1)
        a2_e = a2.transpose(1, 2).unsqueeze(-1)
        m1 = (w1 > 0).transpose(1, 2).unsqueeze(-1)
        m2 = (w2 > 0).transpose(1, 2).unsqueeze(-1)
        if l1.size(-1) > q_len:
            lse_out = torch.zeros_like(l1)
            lse_out[..., :q_len] = lse_q
        else:
            lse_out = lse_q
    else:
        a1_e = a1.unsqueeze(-1)
        a2_e = a2.unsqueeze(-1)
        m1 = (w1 > 0).unsqueeze(-1)
        m2 = (w2 > 0).unsqueeze(-1)
        lse_out = lse_q

    c1 = torch.where(m1, a1_e * o1.float(), torch.zeros_like(o1, dtype=torch.float32))
    c2 = torch.where(m2, a2_e * o2.float(), torch.zeros_like(o2, dtype=torch.float32))
    return (c1 + c2).to(orig_dtype), lse_out


def _pytorch_merge_lse_3way(
    o1: torch.Tensor,
    lse1: torch.Tensor,
    o2: torch.Tensor,
    lse2: torch.Tensor,
    o3: torch.Tensor,
    lse3: torch.Tensor,
    *,
    layout: str = "bhsd",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact differentiable FP32 3-way online-softmax merge with ``-inf`` / empty-row safety."""
    orig_dtype = o1.dtype
    l1, l2, l3 = lse1.float(), lse2.float(), lse3.float()
    if layout == "bshd":
        q_len = o1.shape[1]
        l1_q, l2_q, l3_q = l1[..., :q_len], l2[..., :q_len], l3[..., :q_len]
    else:
        l1_q, l2_q, l3_q = l1, l2, l3

    m = torch.maximum(torch.maximum(l1_q, l2_q), l3_q)
    safe_m = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
    f1, f2, f3 = torch.isfinite(l1_q), torch.isfinite(l2_q), torch.isfinite(l3_q)
    w1 = torch.where(f1, torch.exp(torch.where(f1, l1_q - safe_m, torch.zeros_like(l1_q))), torch.zeros_like(l1_q))
    w2 = torch.where(f2, torch.exp(torch.where(f2, l2_q - safe_m, torch.zeros_like(l2_q))), torch.zeros_like(l2_q))
    w3 = torch.where(f3, torch.exp(torch.where(f3, l3_q - safe_m, torch.zeros_like(l3_q))), torch.zeros_like(l3_q))

    denom = w1 + w2 + w3
    safe_denom = torch.where(denom > 0, denom, torch.ones_like(denom))
    a1, a2, a3 = w1 / safe_denom, w2 / safe_denom, w3 / safe_denom
    lse_q = torch.where(denom > 0, safe_m + torch.log(safe_denom), torch.full_like(safe_m, float("-inf")))

    if layout == "bshd":
        a1_e = a1.transpose(1, 2).unsqueeze(-1)
        a2_e = a2.transpose(1, 2).unsqueeze(-1)
        a3_e = a3.transpose(1, 2).unsqueeze(-1)
        m1 = (w1 > 0).transpose(1, 2).unsqueeze(-1)
        m2 = (w2 > 0).transpose(1, 2).unsqueeze(-1)
        m3 = (w3 > 0).transpose(1, 2).unsqueeze(-1)
        if l1.size(-1) > q_len:
            lse_out = torch.zeros_like(l1)
            lse_out[..., :q_len] = lse_q
        else:
            lse_out = lse_q
    else:
        a1_e, a2_e, a3_e = a1.unsqueeze(-1), a2.unsqueeze(-1), a3.unsqueeze(-1)
        m1, m2, m3 = (w1 > 0).unsqueeze(-1), (w2 > 0).unsqueeze(-1), (w3 > 0).unsqueeze(-1)
        lse_out = lse_q

    c1 = torch.where(m1, a1_e * o1.float(), torch.zeros_like(o1, dtype=torch.float32))
    c2 = torch.where(m2, a2_e * o2.float(), torch.zeros_like(o2, dtype=torch.float32))
    c3 = torch.where(m3, a3_e * o3.float(), torch.zeros_like(o3, dtype=torch.float32))
    return (c1 + c2 + c3).to(orig_dtype), lse_out


def _select_lse_triton_meta(device: torch.device, block_d: int, n_rows: int) -> tuple[int, int, int]:
    """Select `(BLOCK_R, num_warps, num_stages)` tuned for Blackwell SM100/SM120, Hopper SM90, and Ampere/Turing.

    Cached by `(device.index, block_d)` without calling any GPU sync so CUDA Graph capture never breaks.
    """
    major, _minor = torch.cuda.get_device_capability(device)
    if major >= 10:
        # Blackwell (SM100 / SM120, e.g., RTX 5090 / RTX PRO 6000 / B200): smaller row tiles + higher stages
        # maximize CTA occupancy for low-concurrency decode (`B=1..8`) while hiding HBM/GDDR7 latency.
        block_r = 4 if n_rows <= 64 else (8 if n_rows <= 512 else 16)
        num_warps = 2 if block_d <= 128 else 4
        num_stages = 3
    elif major == 9:
        block_r = 8 if n_rows <= 128 else 16
        num_warps = 4 if block_d <= 128 else 8
        num_stages = 3
    else:
        block_r = 16
        num_warps = 4 if block_d <= 128 else 8
        num_stages = 2
    return block_r, num_warps, num_stages


def merge_lse_2way(
    o1: torch.Tensor,
    lse1: torch.Tensor,
    o2: torch.Tensor,
    lse2: torch.Tensor,
    *,
    v_scale: torch.Tensor | None = None,
    layout: str = "bhsd",
    use_triton: bool = True,
    out: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge two partial attention outputs ``(o1 * v_scale?, lse1)`` and ``(o2, lse2)``."""
    if layout not in ("bhsd", "bshd"):
        raise ValueError(f"layout must be 'bhsd' or 'bshd', got {layout!r}")

    needs_grad = o1.requires_grad or o2.requires_grad or lse1.requires_grad or lse2.requires_grad
    if v_scale is not None:
        needs_grad = needs_grad or v_scale.requires_grad

    if use_triton and _TRITON_AVAILABLE and o1.is_cuda and not needs_grad:
        if layout == "bhsd":
            o1_c = o1.contiguous()
            o2_c = o2.contiguous()
            l1_c = lse1.contiguous()
            l2_c = lse2.contiguous()
            B, H, S_q, D = o1_c.shape
            if (
                out is not None
                and out[0].shape == o1_c.shape
                and out[0].dtype == o1_c.dtype
                and out[0].is_contiguous()
                and out[1].shape == (B, H, S_q)
                and out[1].dtype == torch.float32
                and out[1].is_contiguous()
            ):
                out_t, lse_out = out
            else:
                out_t = torch.empty_like(o1_c)
                lse_out = torch.empty((B, H, S_q), device=o1_c.device, dtype=torch.float32)
            n_rows = B * H * S_q
            BLOCK_D = triton.next_power_of_2(D)
            BLOCK_R, num_warps, num_stages = _select_lse_triton_meta(o1_c.device, BLOCK_D, n_rows)
            scale_o1 = v_scale is not None
            vs = v_scale.contiguous() if scale_o1 else o1_c
            grid = (triton.cdiv(n_rows, BLOCK_R),)
            _triton_merge_2way_bhsd_kernel[grid](
                o1_c,
                l1_c,
                o2_c,
                l2_c,
                vs,
                out_t,
                lse_out,
                n_rows,
                H,
                S_q,
                D=D,
                BLOCK_D=BLOCK_D,
                SCALE_O1=scale_o1,
                BLOCK_R=BLOCK_R,
                num_warps=num_warps,
                num_stages=num_stages,
            )
            return out_t, lse_out

        if layout == "bshd" and v_scale is None:
            B, Q, H, D = o1.shape
            o_out = torch.empty((B, Q, H, D), device=o1.device, dtype=o1.dtype)
            lse_out = torch.empty_like(lse1, dtype=torch.float32)
            if lse_out.size(-1) > Q:
                lse_out[..., Q:].zero_()
            BLOCK_D = triton.next_power_of_2(D)
            _, num_warps, num_stages = _select_lse_triton_meta(o1.device, BLOCK_D, B * Q * H)
            grid = (B * Q, H)
            _triton_merge_2way_bshd_kernel[grid](
                o1,
                lse1,
                o2,
                lse2,
                o_out,
                lse_out,
                Q,
                H=H,
                D=D,
                BLOCK_D=BLOCK_D,
                stride_o1b=o1.stride(0),
                stride_o1q=o1.stride(1),
                stride_o1h=o1.stride(2),
                stride_o1d=o1.stride(3),
                stride_o2b=o2.stride(0),
                stride_o2q=o2.stride(1),
                stride_o2h=o2.stride(2),
                stride_o2d=o2.stride(3),
                stride_oob=o_out.stride(0),
                stride_ooq=o_out.stride(1),
                stride_ooh=o_out.stride(2),
                stride_ood=o_out.stride(3),
                stride_l1b=lse1.stride(0),
                stride_l1h=lse1.stride(1),
                stride_l1q=lse1.stride(2),
                stride_l2b=lse2.stride(0),
                stride_l2h=lse2.stride(1),
                stride_l2q=lse2.stride(2),
                stride_lob=lse_out.stride(0),
                stride_loh=lse_out.stride(1),
                stride_loq=lse_out.stride(2),
                num_warps=num_warps,
                num_stages=num_stages,
            )
            return o_out, lse_out

    res_o, res_lse = _pytorch_merge_lse_2way(o1, lse1, o2, lse2, v_scale=v_scale, layout=layout)
    if out is not None and layout == "bhsd" and not needs_grad:
        out[0].copy_(res_o)
        out[1].copy_(res_lse)
        return out[0], out[1]
    return res_o, res_lse


def merge_lse_3way(
    o1: torch.Tensor,
    lse1: torch.Tensor,
    o2: torch.Tensor,
    lse2: torch.Tensor,
    o3: torch.Tensor,
    lse3: torch.Tensor,
    *,
    layout: str = "bhsd",
    use_triton: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge three partial attention outputs ``(o1, lse1)``, ``(o2, lse2)``, ``(o3, lse3)``."""
    if layout not in ("bhsd", "bshd"):
        raise ValueError(f"layout must be 'bhsd' or 'bshd', got {layout!r}")

    needs_grad = (
        o1.requires_grad
        or o2.requires_grad
        or o3.requires_grad
        or lse1.requires_grad
        or lse2.requires_grad
        or lse3.requires_grad
    )

    if use_triton and _TRITON_AVAILABLE and o1.is_cuda and not needs_grad and layout == "bshd":
        B, Q, H, D = o1.shape
        o_out = torch.empty((B, Q, H, D), device=o1.device, dtype=o1.dtype)
        lse_out = torch.empty_like(lse1, dtype=torch.float32)
        if lse_out.size(-1) > Q:
            lse_out[..., Q:].zero_()
        BLOCK_D = triton.next_power_of_2(D)
        _, num_warps, num_stages = _select_lse_triton_meta(o1.device, BLOCK_D, B * Q * H)
        grid = (B * Q, H)
        _triton_merge_3way_bshd_kernel[grid](
            o1,
            lse1,
            o2,
            lse2,
            o3,
            lse3,
            o_out,
            lse_out,
            Q,
            H=H,
            D=D,
            BLOCK_D=BLOCK_D,
            stride_o1b=o1.stride(0),
            stride_o1q=o1.stride(1),
            stride_o1h=o1.stride(2),
            stride_o1d=o1.stride(3),
            stride_o2b=o2.stride(0),
            stride_o2q=o2.stride(1),
            stride_o2h=o2.stride(2),
            stride_o2d=o2.stride(3),
            stride_o3b=o3.stride(0),
            stride_o3q=o3.stride(1),
            stride_o3h=o3.stride(2),
            stride_o3d=o3.stride(3),
            stride_oob=o_out.stride(0),
            stride_ooq=o_out.stride(1),
            stride_ooh=o_out.stride(2),
            stride_ood=o_out.stride(3),
            stride_l1b=lse1.stride(0),
            stride_l1h=lse1.stride(1),
            stride_l1q=lse1.stride(2),
            stride_l2b=lse2.stride(0),
            stride_l2h=lse2.stride(1),
            stride_l2q=lse2.stride(2),
            stride_l3b=lse3.stride(0),
            stride_l3h=lse3.stride(1),
            stride_l3q=lse3.stride(2),
            stride_lob=lse_out.stride(0),
            stride_loh=lse_out.stride(1),
            stride_loq=lse_out.stride(2),
            num_warps=num_warps,
            num_stages=num_stages,
        )
        return o_out, lse_out

    return _pytorch_merge_lse_3way(o1, lse1, o2, lse2, o3, lse3, layout=layout)
