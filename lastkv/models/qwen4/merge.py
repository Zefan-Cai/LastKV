"""White-box subspace-aware checkpoint merging utilities for multi-domain LastKV specialists.

Implements batched 3D randomized-SVD nullspace-protected orthogonal grafting (projecting a
secondary specialist's task delta onto the orthogonal complement of a primary specialist's
top-``k`` right singular subspace) alongside Polyak bus-EMA averaging for shared LastKV
adapters and linear/attention layers.
"""

from __future__ import annotations

from typing import Dict

import torch


@torch.no_grad()
def batched_top_right_singular_vectors(
    matrix_batch: torch.Tensor,
    k: int,
    *,
    oversample: int = 4,
    niter: int = 2,
    seed: int = 42,
) -> torch.Tensor:
    """Compute top-``k`` right singular vectors ``V_k`` of shape ``[B, N, k_eff]`` for batched ``[B, M, N]`` tensors."""
    B, m, n = matrix_batch.shape
    q = min(int(k) + int(oversample), m, n)
    k_eff = min(int(k), q)
    if k_eff <= 0:
        return torch.zeros((B, n, 0), device=matrix_batch.device, dtype=matrix_batch.dtype)
    A = matrix_batch.float()
    gen = torch.Generator(device=A.device)
    gen.manual_seed(int(seed))
    omega = torch.randn((B, m, q), device=A.device, dtype=A.dtype, generator=gen)
    Y = torch.bmm(A.transpose(1, 2), omega)
    Q, _ = torch.linalg.qr(Y, mode="reduced")
    for _ in range(int(niter)):
        Z = torch.bmm(A, Q)
        Qz, _ = torch.linalg.qr(Z, mode="reduced")
        Y = torch.bmm(A.transpose(1, 2), Qz)
        Q, _ = torch.linalg.qr(Y, mode="reduced")
    B_mat = torch.bmm(A, Q)
    _, _, Vh = torch.linalg.svd(B_mat, full_matrices=False)
    V_k = torch.bmm(Q, Vh[:, :k_eff, :].transpose(1, 2))
    nz = (A.flatten(1).norm(dim=1) > 1e-10).to(A.dtype)[:, None, None]
    return (V_k * nz).to(matrix_batch.dtype)


@torch.no_grad()
def nullspace_orthogonal_graft(
    base_weight: torch.Tensor,
    primary_weight: torch.Tensor,
    secondary_weight: torch.Tensor,
    *,
    rank_k: int = 16,
    primary_scale: float = 1.0,
    secondary_scale: float = 1.0,
) -> torch.Tensor:
    """Merge two specialist weights onto ``base_weight`` via nullspace-protected orthogonal grafting.

    Projects ``delta_secondary = secondary - base`` onto the orthogonal complement of
    ``delta_primary = primary - base``'s top-``rank_k`` right singular input subspace so
    grafted capabilities do not destructively interfere with primary-domain behavior.
    """
    orig_dtype = base_weight.dtype
    orig_shape = base_weight.shape
    d_pri = (primary_weight.float() - base_weight.float())
    d_sec = (secondary_weight.float() - base_weight.float())

    if d_pri.ndim == 2:
        d_pri_3d = d_pri.unsqueeze(0)
        d_sec_3d = d_sec.unsqueeze(0)
    elif d_pri.ndim == 3:
        d_pri_3d = d_pri
        d_sec_3d = d_sec
    else:
        merged = base_weight.float() + float(primary_scale) * d_pri + float(secondary_scale) * d_sec
        return merged.to(orig_dtype)

    V_k = batched_top_right_singular_vectors(d_pri_3d, k=rank_k)
    if V_k.shape[-1] > 0:
        proj = torch.bmm(torch.bmm(d_sec_3d, V_k), V_k.transpose(1, 2))
        d_sec_orth = d_sec_3d - proj
    else:
        d_sec_orth = d_sec_3d

    merged = base_weight.float().reshape_as(d_pri_3d) + float(primary_scale) * d_pri_3d + float(secondary_scale) * d_sec_orth
    return merged.reshape(orig_shape).to(orig_dtype)


@torch.no_grad()
def merge_lastkv_state_dicts(
    base_sd: Dict[str, torch.Tensor],
    primary_sd: Dict[str, torch.Tensor],
    secondary_sd: Dict[str, torch.Tensor],
    *,
    rank_k: int = 16,
    primary_scale: float = 1.0,
    secondary_scale: float = 1.0,
    bus_ema_weight: float = 0.75,
) -> Dict[str, torch.Tensor]:
    """Merge two LastKV specialist state dicts with nullspace grafting on 2D/3D matrices and Polyak EMA on bus/adapters."""
    out: Dict[str, torch.Tensor] = {}
    for key, w_base in base_sd.items():
        w_pri = primary_sd.get(key, w_base)
        w_sec = secondary_sd.get(key, w_base)
        is_bus = any(tag in key for tag in ("blend_params", "adapter.", "gate.", "norm", "linear_attn"))
        if is_bus or w_base.ndim < 2:
            w = float(bus_ema_weight) * w_pri.float() + (1.0 - float(bus_ema_weight)) * w_sec.float()
            out[key] = w.to(w_base.dtype)
        else:
            out[key] = nullspace_orthogonal_graft(
                w_base,
                w_pri,
                w_sec,
                rank_k=rank_k,
                primary_scale=primary_scale,
                secondary_scale=secondary_scale,
            )
    return out


__all__ = [
    "batched_top_right_singular_vectors",
    "nullspace_orthogonal_graft",
    "merge_lastkv_state_dicts",
]
