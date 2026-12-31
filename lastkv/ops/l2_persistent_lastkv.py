"""L2 Cache Residency Hints & Portable GQA Split-K Shared-KV Decode Kernel (R19).

When the single shared LastKV donor KV buffer fits within the GPU L2 cache
(e.g. <= 32 MiB on NVIDIA H100's 50 MB L2 for <=64K context in FP8/INT4 or
<=32K in BF16), all ``L`` consumer layers read the exact same physical donor
KV addresses back-to-back during single-stream (``B=1``) decode.

This module combines two portable mechanisms (zero NVIDIA-only PTX inline asm,
fully ROCm/HIP compatible):
  1. Portable Triton GQA-grouped split-K Flash-Decoding (loading shared donor
     ``K/V`` once per KV head for all ``G = H_q // H_kv`` query heads) with
     ``eviction_policy="evict_last"`` on shared donor ``K/V`` loads and
     ``eviction_policy="evict_first"`` on transient per-layer partials.
  2. Optional CUDA Runtime ``cudaAccessPolicyWindow`` L2 persisting window
     (``L2PersistingWindow``) clamped automatically to the GPU's hardware
     ``cudaDevAttrMaxPersistingL2CacheSize``, cleanly degrading to a no-op
     on CPU/ROCm.
"""

from __future__ import annotations

import ctypes
import math
from typing import Optional, Tuple

import torch

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:  # pragma: no cover
    triton = None
    tl = None
    _TRITON_AVAILABLE = False


# CUDA driver_types.h constants for L2 persisting access policy windows
_CUDA_LIMIT_PERSISTING_L2_CACHE_SIZE = 0x06
_CUDA_DEV_ATTR_MAX_PERSISTING_L2_CACHE_SIZE = 108
_CUDA_STREAM_ATTR_ACCESS_POLICY_WINDOW = 1
_CUDA_ACCESS_PROPERTY_NORMAL = 0
_CUDA_ACCESS_PROPERTY_STREAMING = 1
_CUDA_ACCESS_PROPERTY_PERSISTING = 2


class _CudaAccessPolicyWindow(ctypes.Structure):
    _fields_ = [
        ("base_ptr", ctypes.c_void_p),
        ("num_bytes", ctypes.c_size_t),
        ("hitRatio", ctypes.c_float),
        ("hitProp", ctypes.c_int),
        ("missProp", ctypes.c_int),
        ("_pad", ctypes.c_ubyte * 32),
    ]


def _load_libcudart() -> Optional[ctypes.CDLL]:
    for lib_name in ("libcudart.so", "libcudart.so.12", "libcudart.so.11.0"):
        try:
            return ctypes.CDLL(lib_name)
        except OSError:
            continue
    return None


def get_max_persisting_l2_bytes(device_index: int = 0) -> int:
    """Query the GPU's hardware ``cudaDevAttrMaxPersistingL2CacheSize`` in bytes."""
    if not torch.cuda.is_available() or getattr(torch.version, "hip", None):
        return 0
    cudart = _load_libcudart()
    if cudart is None:
        return 0
    val = ctypes.c_int(0)
    try:
        rc = cudart.cudaDeviceGetAttribute(
            ctypes.byref(val),
            ctypes.c_int(_CUDA_DEV_ATTR_MAX_PERSISTING_L2_CACHE_SIZE),
            ctypes.c_int(device_index),
        )
        return int(val.value) if rc == 0 and val.value > 0 else 0
    except Exception:
        return 0


class L2PersistingWindow:
    """Context manager pinning a contiguous shared KV tensor into GPU persisting L2.

    Automatically queries ``cudaDevAttrMaxPersistingL2CacheSize`` so buffers up
    to the hardware limit are pinned cleanly without ``cudaErrorInvalidValue``.
    """

    def __init__(
        self,
        tensor: torch.Tensor,
        max_persist_bytes: Optional[int] = None,
        hit_ratio: float = 1.0,
        enabled: bool = True,
    ) -> None:
        self.tensor = tensor
        self.max_persist_bytes = max_persist_bytes
        self.hit_ratio = float(hit_ratio)
        self.enabled = bool(enabled)
        self.active = False
        self.pinned_bytes = 0
        self.device_max_persist_bytes = 0
        self._cudart: Optional[ctypes.CDLL] = None
        self._stream_ptr: int = 0

    def __enter__(self) -> "L2PersistingWindow":
        if not self.enabled or not self.tensor.is_cuda or getattr(torch.version, "hip", None):
            return self
        cudart = _load_libcudart()
        if cudart is None:
            return self

        dev_idx = int(self.tensor.device.index or 0)
        hw_max = get_max_persisting_l2_bytes(dev_idx)
        self.device_max_persist_bytes = hw_max
        if hw_max <= 0:
            return self

        nbytes = int(self.tensor.numel() * self.tensor.element_size())
        cap = hw_max if self.max_persist_bytes is None else min(int(self.max_persist_bytes), hw_max)
        pin_bytes = min(nbytes, cap)
        if pin_bytes <= 0:
            return self

        try:
            rc_lim = cudart.cudaDeviceSetLimit(
                ctypes.c_int(_CUDA_LIMIT_PERSISTING_L2_CACHE_SIZE),
                ctypes.c_size_t(pin_bytes),
            )
            stream_ptr = int(torch.cuda.current_stream(self.tensor.device).cuda_stream)
            win = _CudaAccessPolicyWindow()
            win.base_ptr = ctypes.c_void_p(int(self.tensor.data_ptr()))
            win.num_bytes = ctypes.c_size_t(pin_bytes)
            win.hitRatio = ctypes.c_float(self.hit_ratio)
            win.hitProp = ctypes.c_int(_CUDA_ACCESS_PROPERTY_PERSISTING)
            win.missProp = ctypes.c_int(_CUDA_ACCESS_PROPERTY_STREAMING)

            rc_attr = cudart.cudaStreamSetAttribute(
                ctypes.c_void_p(stream_ptr),
                ctypes.c_int(_CUDA_STREAM_ATTR_ACCESS_POLICY_WINDOW),
                ctypes.byref(win),
            )
            if rc_lim == 0 and rc_attr == 0:
                self._cudart = cudart
                self._stream_ptr = stream_ptr
                self.active = True
                self.pinned_bytes = pin_bytes
        except Exception:
            self.active = False
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.active and self._cudart is not None:
            try:
                win = _CudaAccessPolicyWindow()
                win.base_ptr = ctypes.c_void_p(0)
                win.num_bytes = ctypes.c_size_t(0)
                win.hitRatio = ctypes.c_float(0.0)
                win.hitProp = ctypes.c_int(_CUDA_ACCESS_PROPERTY_NORMAL)
                win.missProp = ctypes.c_int(_CUDA_ACCESS_PROPERTY_NORMAL)
                self._cudart.cudaStreamSetAttribute(
                    ctypes.c_void_p(self._stream_ptr),
                    ctypes.c_int(_CUDA_STREAM_ATTR_ACCESS_POLICY_WINDOW),
                    ctypes.byref(win),
                )
            except Exception:
                pass
        self.active = False


if _TRITON_AVAILABLE:

    @triton.jit
    def _l2_shared_kv_decode_gqa_splitk_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        O_part_ptr,
        LSE_part_ptr,
        K_scale,
        V_scale,
        sm_scale,
        S_kv,
        stride_qb,
        stride_qh,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_ks,
        stride_kd,
        stride_vb,
        stride_vh,
        stride_vs,
        stride_vd,
        stride_op_bh,
        stride_op_sp,
        stride_op_d,
        stride_lp_bh,
        stride_lp_sp,
        H_kv: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        GROUP_PAD: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_N: tl.constexpr,
        USE_EVICT_LAST: tl.constexpr,
    ):
        """GQA-grouped Flash-Decoding: loads K/V once per KV head for all G query heads."""
        pid_bkv = tl.program_id(0)
        pid_sp = tl.program_id(1)
        b = pid_bkv // H_kv
        hkv = pid_bkv % H_kv
        hq_start = hkv * GROUP_SIZE

        offs_g = tl.arange(0, GROUP_PAD)
        mask_g = offs_g < GROUP_SIZE
        offs_d = tl.arange(0, HEAD_DIM)

        q_ptrs = Q_ptr + b * stride_qb + (hq_start + offs_g[:, None]) * stride_qh + offs_d[None, :] * stride_qd
        if USE_EVICT_LAST:
            q = tl.load(q_ptrs, mask=mask_g[:, None], other=0.0, eviction_policy="evict_first").to(tl.float32)
        else:
            q = tl.load(q_ptrs, mask=mask_g[:, None], other=0.0).to(tl.float32)
        q_scaled = (q * sm_scale).to(tl.float16)

        tokens_per_split = tl.cdiv(S_kv, NUM_SPLITS)
        start_n = pid_sp * tokens_per_split
        end_n = tl.minimum(start_n + tokens_per_split, S_kv)

        m_i = tl.full([GROUP_PAD], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([GROUP_PAD], dtype=tl.float32)
        acc = tl.zeros([GROUP_PAD, HEAD_DIM], dtype=tl.float32)

        k_base = K_ptr + b * stride_kb + hkv * stride_kh
        v_base = V_ptr + b * stride_vb + hkv * stride_vh

        n = start_n
        while n < end_n:
            offs_n = n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < end_n
            k_ptrs = k_base + offs_n[:, None] * stride_ks + offs_d[None, :] * stride_kd
            v_ptrs = v_base + offs_n[:, None] * stride_vs + offs_d[None, :] * stride_vd
            if USE_EVICT_LAST:
                k = tl.load(k_ptrs, mask=mask_n[:, None], other=0.0, eviction_policy="evict_last").to(tl.float16)
                v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0, eviction_policy="evict_last").to(tl.float16)
            else:
                k = tl.load(k_ptrs, mask=mask_n[:, None], other=0.0).to(tl.float16)
                v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0).to(tl.float16)

            # [GROUP_PAD, HEAD_DIM] @ [HEAD_DIM, BLOCK_N] -> [GROUP_PAD, BLOCK_N]
            qk = tl.dot(q_scaled, tl.trans(k), out_dtype=tl.float32) * K_scale
            qk = tl.where(mask_n[None, :], qk, -float("inf"))

            m_ij = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.where(m_i > -float("inf"), tl.exp(m_i - m_new), 0.0)
            p = tl.where(mask_n[None, :], tl.exp(qk - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            pv = tl.dot(p.to(tl.float16), v, out_dtype=tl.float32) * V_scale
            acc = acc * alpha[:, None] + pv
            m_i = m_new
            n += BLOCK_N

        lse = tl.where(l_i > 0.0, m_i + tl.log(l_i), -float("inf"))
        out = tl.where(l_i[:, None] > 0.0, acc / l_i[:, None], 0.0)

        bh_offs = b * (H_kv * GROUP_SIZE) + hq_start + offs_g
        op_ptrs = O_part_ptr + bh_offs[:, None] * stride_op_bh + pid_sp * stride_op_sp + offs_d[None, :] * stride_op_d
        lp_ptrs = LSE_part_ptr + bh_offs * stride_lp_bh + pid_sp * stride_lp_sp
        if USE_EVICT_LAST:
            tl.store(op_ptrs, out, mask=mask_g[:, None], eviction_policy="evict_first")
            tl.store(lp_ptrs, lse, mask=mask_g, eviction_policy="evict_first")
        else:
            tl.store(op_ptrs, out, mask=mask_g[:, None])
            tl.store(lp_ptrs, lse, mask=mask_g)

    @triton.jit
    def _l2_shared_kv_reduce_kernel(
        O_part_ptr,
        LSE_part_ptr,
        Out_ptr,
        LSE_out_ptr,
        stride_op_bh,
        stride_op_sp,
        stride_op_d,
        stride_lp_bh,
        stride_lp_sp,
        stride_out_bh,
        stride_out_d,
        NUM_SPLITS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        offs_sp = tl.arange(0, NUM_SPLITS)
        offs_d = tl.arange(0, HEAD_DIM)

        lse = tl.load(LSE_part_ptr + pid_bh * stride_lp_bh + offs_sp * stride_lp_sp).to(tl.float32)
        m = tl.max(lse, axis=0)
        safe_m = tl.where(m > -float("inf"), m, 0.0)
        w = tl.where(lse > -float("inf"), tl.exp(lse - safe_m), 0.0)
        denom = tl.sum(w, axis=0)
        lse_tot = tl.where(denom > 0.0, safe_m + tl.log(denom), -float("inf"))
        inv_z = tl.where(denom > 0.0, 1.0 / denom, 0.0)
        probs = w * inv_z

        o_part = tl.load(
            O_part_ptr + pid_bh * stride_op_bh + offs_sp[:, None] * stride_op_sp + offs_d[None, :] * stride_op_d
        ).to(tl.float32)
        out = tl.sum(probs[:, None] * o_part, axis=0).to(Out_ptr.dtype.element_ty)

        tl.store(Out_ptr + pid_bh * stride_out_bh + offs_d * stride_out_d, out)
        tl.store(LSE_out_ptr + pid_bh, lse_tot)


def l2_persistent_shared_kv_decode(
    q: torch.Tensor,
    k_shared: torch.Tensor,
    v_shared: torch.Tensor,
    *,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    sm_scale: Optional[float] = None,
    num_splits: int = 64,
    use_evict_last: bool = True,
    block_n: int = 64,
    workspace: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single-query GQA decode over a shared LastKV donor buffer with L2 residency hints.

    Loads shared ``K/V`` once per KV head for all ``G = H_q // H_kv`` query heads
    using portable Tensor-Core ``tl.dot`` and L2-persisting ``eviction_policy``.
    """
    B, H_q, Sq, D = q.shape
    if Sq != 1:
        raise ValueError(f"l2_persistent_shared_kv_decode expects Sq=1, got {Sq}")
    _, H_kv, S_kv, Dk = k_shared.shape
    if Dk != D or H_q % H_kv != 0:
        raise ValueError(f"Incompatible shapes: q={tuple(q.shape)}, k={tuple(k_shared.shape)}")
    scale = (1.0 / math.sqrt(D)) if sm_scale is None else float(sm_scale)

    if not (_TRITON_AVAILABLE and q.is_cuda and D in (64, 128, 256)):
        g = H_q // H_kv
        kf = k_shared.float() * k_scale
        vf = v_shared.float() * v_scale
        if g > 1:
            kf = kf.repeat_interleave(g, dim=1)
            vf = vf.repeat_interleave(g, dim=1)
        scores = torch.matmul(q.float(), kf.transpose(-2, -1)) * scale
        lse = torch.logsumexp(scores, dim=-1)
        probs = torch.softmax(scores, dim=-1)
        out = torch.matmul(probs, vf).to(q.dtype)
        return out, lse

    sp = 1
    while sp * 2 <= num_splits:
        sp *= 2

    group_size = H_q // H_kv
    # tl.dot requires M >= 16 on Hopper/Ampere Tensor Cores
    group_pad = 16
    while group_pad < group_size:
        group_pad *= 2

    q_3d = q.squeeze(2).contiguous()
    if workspace is None:
        o_part = torch.empty((B * H_q, sp, D), device=q.device, dtype=torch.float32)
        lse_part = torch.empty((B * H_q, sp), device=q.device, dtype=torch.float32)
        out = torch.empty((B * H_q, D), device=q.device, dtype=q.dtype)
        lse_out = torch.empty((B * H_q,), device=q.device, dtype=torch.float32)
    else:
        o_part, lse_part, out, lse_out = workspace

    _l2_shared_kv_decode_gqa_splitk_kernel[(B * H_kv, sp)](
        q_3d,
        k_shared,
        v_shared,
        o_part,
        lse_part,
        float(k_scale),
        float(v_scale),
        float(scale),
        S_kv,
        q_3d.stride(0),
        q_3d.stride(1),
        q_3d.stride(2),
        k_shared.stride(0),
        k_shared.stride(1),
        k_shared.stride(2),
        k_shared.stride(3),
        v_shared.stride(0),
        v_shared.stride(1),
        v_shared.stride(2),
        v_shared.stride(3),
        o_part.stride(0),
        o_part.stride(1),
        o_part.stride(2),
        lse_part.stride(0),
        lse_part.stride(1),
        H_kv=H_kv,
        GROUP_SIZE=group_size,
        GROUP_PAD=group_pad,
        NUM_SPLITS=sp,
        HEAD_DIM=D,
        BLOCK_N=block_n,
        USE_EVICT_LAST=use_evict_last,
    )

    _l2_shared_kv_reduce_kernel[(B * H_q,)](
        o_part,
        lse_part,
        out,
        lse_out,
        o_part.stride(0),
        o_part.stride(1),
        o_part.stride(2),
        lse_part.stride(0),
        lse_part.stride(1),
        out.stride(0),
        out.stride(1),
        NUM_SPLITS=sp,
        HEAD_DIM=D,
    )
    return out.view(B, H_q, 1, D), lse_out.view(B, H_q, 1)


__all__ = [
    "L2PersistingWindow",
    "get_max_persisting_l2_bytes",
    "l2_persistent_shared_kv_decode",
]
