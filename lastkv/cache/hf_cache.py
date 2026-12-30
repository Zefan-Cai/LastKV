"""HuggingFace-compatible lightweight wrapper around StaticLastKVCache."""

from __future__ import annotations

from typing import Any

import torch

from lastkv.cache.static_cache import StaticLastKVCache


class LastKVHFCache:
    """Drop-in ``past_key_values`` container backed by ``StaticLastKVCache``.

    Avoids ``DynamicCache`` per-step ``torch.cat`` allocations while preserving
    ``get_seq_length()`` / ``update()`` ergonomics for HuggingFace-style loops.
    """

    def __init__(
        self,
        num_layers: int,
        donor_layer_idx: int,
        batch_size: int,
        num_kv_heads: int,
        max_seq_len: int,
        head_dim: int,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.bfloat16,
        chunk_size: int = 1024,
    ) -> None:
        self.num_layers = int(num_layers)
        self.donor_layer_idx = int(donor_layer_idx)
        self.chunk_size = int(chunk_size)
        self.storage = StaticLastKVCache(
            batch_size=batch_size,
            num_kv_heads=num_kv_heads,
            max_seq_len=max_seq_len,
            head_dim=head_dim,
            device=device,
            dtype=dtype,
            local_window_size=chunk_size,
            num_local_layers=num_layers,
        )
        self._seen_tokens: int = 0

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self._seen_tokens

    def get_usable_length(self, new_seq_length: int, layer_idx: int = 0) -> int:
        return self._seen_tokens

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Update donor buffer on ``donor_layer_idx``; consumer layers read shared donor view."""
        s = key_states.shape[2]
        if layer_idx == self.donor_layer_idx:
            new_len = self.storage.write_donor(key_states, value_states, pos=self._seen_tokens)
            self._seen_tokens = new_len
            return self.storage.get_donor(new_len)
        return self.storage.write_tail_view(key_states, value_states, pos=self._seen_tokens)

    def reset(self) -> None:
        self.storage.reset()
        self._seen_tokens = 0
