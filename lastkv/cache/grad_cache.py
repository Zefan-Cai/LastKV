"""Differentiable zero-copy cross-chunk KV cache for LastKV pretraining & post-training."""

from __future__ import annotations

import torch


class CacheAppend(torch.autograd.Function):
    """Appends a chunk to a preallocated KV storage view while preserving exact autograd gradients.

    Forward writes ``x`` into ``storage[:bs, start:end]`` in place and returns a view
    ``storage[:bs, :end]``. Backward slices ``grad_output`` cleanly back into
    ``(None, grad_active_prefix, grad_x)`` with zero intermediate ``torch.cat`` copies.
    """

    @staticmethod
    def forward(ctx, storage: torch.Tensor, active_cache: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        bs = active_cache.size(0)
        start = active_cache.size(1)
        end = start + x.size(1)
        storage.data[:bs, start:end] = x.to(storage.dtype)
        ctx.bs = bs
        ctx.start = start
        ctx.end = end
        return storage[:bs, :end]

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        bs = ctx.bs
        start = ctx.start
        end = ctx.end
        return None, grad_output[:bs, :start], grad_output[:bs, start:end]


cache_append = CacheAppend.apply


class DifferentiableLastKVCache:
    """Preallocated differentiable 1-layer donor KV cache for chunk-wise training (BSHD layout)."""

    def __init__(
        self,
        batch_size: int,
        max_seq_len: int,
        num_kv_heads: int,
        head_dim: int,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        self._k_storage = torch.empty(
            (batch_size, max_seq_len, num_kv_heads, head_dim),
            device=device,
            dtype=dtype,
        )
        self._v_storage = torch.empty_like(self._k_storage)
        self.k_active: torch.Tensor | None = None
        self.v_active: torch.Tensor | None = None

    @property
    def seq_len(self) -> int:
        return 0 if self.k_active is None else int(self.k_active.size(1))

    def append(self, k_chunk: torch.Tensor, v_chunk: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Differentiably append ``(B, C, H_kv, D)`` chunk into the shared donor storage."""
        if self.k_active is None:
            empty_k = self._k_storage[: k_chunk.size(0), :0]
            empty_v = self._v_storage[: v_chunk.size(0), :0]
            self.k_active = cache_append(self._k_storage, empty_k, k_chunk)
            self.v_active = cache_append(self._v_storage, empty_v, v_chunk)
        else:
            self.k_active = cache_append(self._k_storage, self.k_active, k_chunk)
            self.v_active = cache_append(self._v_storage, self.v_active, v_chunk)
        return self.k_active, self.v_active

    def get(self) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        return self.k_active, self.v_active
