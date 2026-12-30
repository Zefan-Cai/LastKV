"""Chunk boundary blending gates shared by inference and training."""

from __future__ import annotations

import torch
import torch.nn as nn


class ChunkBlendGate(nn.Module):
    """Learnable (or fixed-ratio) sigmoid gate blending donor KV and local chunk KV.

    Supports an optional temperature ``temperature`` for progressive gate annealing
    during post-training distillation (``Full-KV -> K-KV -> 1-KV``).
    """

    def __init__(
        self,
        num_heads: int = 1,
        init_logit: float = 0.0,
        fixed_ratio: float | None = None,
        separate_kv: bool = False,
    ) -> None:
        super().__init__()
        self.num_heads = int(num_heads)
        self.fixed_ratio = fixed_ratio
        self.separate_kv = bool(separate_kv)
        self.temperature: float = 1.0

        shape = (self.num_heads,) if self.num_heads > 1 else (1,)
        if fixed_ratio is None:
            if self.separate_kv:
                self.alpha_k_logit = nn.Parameter(torch.full(shape, float(init_logit)))
                self.alpha_v_logit = nn.Parameter(torch.full(shape, float(init_logit)))
            else:
                self.prev_chunk_alpha = nn.Parameter(torch.full(shape, float(init_logit)))
        else:
            if not (0.0 < float(fixed_ratio) <= 1.0):
                raise ValueError(f"fixed_ratio must be in (0, 1], got {fixed_ratio}")
            self.register_buffer("_fixed_alpha", torch.tensor(float(fixed_ratio)), persistent=False)

    def get_alpha(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(alpha_k, alpha_v)`` in ``(0, 1]`` where ``alpha`` weights the donor/source KV."""
        if self.fixed_ratio is not None:
            return self._fixed_alpha, self._fixed_alpha
        temp = max(float(self.temperature), 1e-4)
        if self.separate_kv:
            return torch.sigmoid(self.alpha_k_logit / temp), torch.sigmoid(self.alpha_v_logit / temp)
        a = torch.sigmoid(self.prev_chunk_alpha / temp)
        return a, a

    def blend(
        self,
        k_donor: torch.Tensor,
        v_donor: torch.Tensor,
        k_own: torch.Tensor,
        v_own: torch.Tensor,
        head_dim_axis: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute ``alpha * donor + (1 - alpha) * own`` with broadcasting along ``head_dim_axis``."""
        ak, av = self.get_alpha()
        if ak.numel() > 1:
            view_shape = [1] * k_own.ndim
            view_shape[head_dim_axis] = -1
            ak = ak.view(*view_shape)
            av = av.view(*view_shape)
        ak = ak.to(dtype=k_own.dtype, device=k_own.device)
        av = av.to(dtype=v_own.dtype, device=v_own.device)
        k_blend = ak * k_donor.to(k_own.dtype) + (1.0 - ak) * k_own
        v_blend = av * v_donor.to(v_own.dtype) + (1.0 - av) * v_own
        return k_blend, v_blend
