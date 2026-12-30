"""Zero-copy static 1-KV buffers and O(1) workspaces for inference across 3D, Video, and LLMs."""

from __future__ import annotations

import torch


class StaticLastKVCache:
    """Pre-allocated zero-copy 1-layer shared Donor KV buffer (plus optional bounded local chunk).

    Eliminates ``torch.cat`` memory fragmentation and reallocations during autoregressive
    decoding, 3D novel-view rendering, and long-horizon video generation.

    Layout is ``(B, H_kv, max_seq_len, D)`` (BHSD), matching PyTorch SDPA & Hopper cuDNN FA.
    """

    def __init__(
        self,
        batch_size: int,
        num_kv_heads: int,
        max_seq_len: int,
        head_dim: int,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.bfloat16,
        local_window_size: int = 0,
        num_local_layers: int = 0,
    ) -> None:
        self.batch_size = int(batch_size)
        self.num_kv_heads = int(num_kv_heads)
        self.max_seq_len = int(max_seq_len)
        self.head_dim = int(head_dim)
        self.device = torch.device(device)
        self.dtype = dtype

        self.k_buf = torch.empty(
            (self.batch_size, self.num_kv_heads, self.max_seq_len, self.head_dim),
            device=self.device,
            dtype=self.dtype,
        )
        self.v_buf = torch.empty_like(self.k_buf)
        self.seq_len: int = 0

        self.local_window_size = int(local_window_size)
        self.num_local_layers = int(num_local_layers)
        if self.local_window_size > 0 and self.num_local_layers > 0:
            self.local_k = [
                torch.empty(
                    (self.batch_size, self.num_kv_heads, self.local_window_size, self.head_dim),
                    device=self.device,
                    dtype=self.dtype,
                )
                for _ in range(self.num_local_layers)
            ]
            self.local_v = [torch.empty_like(t) for t in self.local_k]
            self.local_len: int = 0
        else:
            self.local_k = []
            self.local_v = []
            self.local_len = 0

    def reset(self) -> None:
        self.seq_len = 0
        self.local_len = 0

    def write_donor(self, k: torch.Tensor, v: torch.Tensor, pos: int | None = None) -> int:
        """Write ``(B, H_kv, S, D)`` keys/values into the shared donor buffer without allocation."""
        start = self.seq_len if pos is None else int(pos)
        s = k.shape[2]
        end = start + s
        if end > self.max_seq_len:
            raise IndexError(f"StaticLastKVCache overflow: {end} > max_seq_len ({self.max_seq_len})")
        self.k_buf[:, :, start:end, :] = k.to(self.dtype)
        self.v_buf[:, :, start:end, :] = v.to(self.dtype)
        if pos is None:
            self.seq_len = end
        else:
            self.seq_len = max(self.seq_len, end)
        return self.seq_len

    def get_donor(self, end_pos: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        end = self.seq_len if end_pos is None else int(end_pos)
        return self.k_buf[:, :, :end, :], self.v_buf[:, :, :end, :]

    def write_tail_view(self, k: torch.Tensor, v: torch.Tensor, pos: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Write transient query/target tokens at ``[pos : pos + S]`` and return ``[:pos + S]`` view.

        Used by 3D LastKV-NVS target rendering so target views share the donor buffer with zero copy
        and do not permanently advance ``self.seq_len``.
        """
        s = k.shape[2]
        end = pos + s
        if end > self.max_seq_len:
            raise IndexError(f"StaticLastKVCache tail overflow: {end} > max_seq_len ({self.max_seq_len})")
        self.k_buf[:, :, pos:end, :] = k.to(self.dtype)
        self.v_buf[:, :, pos:end, :] = v.to(self.dtype)
        return self.k_buf[:, :, :end, :], self.v_buf[:, :, :end, :]

    def memory_bytes(self) -> int:
        total = self.k_buf.numel() * self.k_buf.element_size() + self.v_buf.numel() * self.v_buf.element_size()
        for lk, lv in zip(self.local_k, self.local_v):
            total += lk.numel() * lk.element_size() + lv.numel() * lv.element_size()
        return int(total)

    def fullkv_memory_bytes(self, num_layers: int) -> int:
        """Equivalent Full-KV memory footprint for ``num_layers`` identical layers."""
        per_layer = self.k_buf.numel() * self.k_buf.element_size() + self.v_buf.numel() * self.v_buf.element_size()
        return int(per_layer * int(num_layers))

    def compression_ratio(self, num_layers: int) -> float:
        return self.fullkv_memory_bytes(num_layers) / float(max(self.memory_bytes(), 1))


class StaticFullKVCache:
    """Pre-allocated zero-copy ``num_layers`` Full-KV buffer in ``(B, H_kv, max_seq_len, D)`` layout.

    Mirrors ``StaticLastKVCache`` so 3D NVS and multi-layer Full-KV baselines share the exact same
    zero-allocation static buffer and CUDA-Graph execution path for apples-to-apples comparisons.
    """

    def __init__(
        self,
        batch_size: int,
        num_layers: int,
        num_kv_heads: int,
        max_seq_len: int,
        head_dim: int,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.batch_size = int(batch_size)
        self.num_layers = int(num_layers)
        self.num_kv_heads = int(num_kv_heads)
        self.max_seq_len = int(max_seq_len)
        self.head_dim = int(head_dim)
        self.device = torch.device(device)
        self.dtype = dtype

        self.k_bufs = [
            torch.empty(
                (self.batch_size, self.num_kv_heads, self.max_seq_len, self.head_dim),
                device=self.device,
                dtype=self.dtype,
            )
            for _ in range(self.num_layers)
        ]
        self.v_bufs = [torch.empty_like(t) for t in self.k_bufs]
        self.seq_len: int = 0

    def reset(self) -> None:
        self.seq_len = 0

    def memory_bytes(self) -> int:
        return int(
            sum(t.numel() * t.element_size() for t in self.k_bufs)
            + sum(t.numel() * t.element_size() for t in self.v_bufs)
        )


class AKVWorkspace:
    """Fixed O(1)-memory reusable workspace shared across all Video DiT transformer blocks.

    Holds:
      - ``k_tile``: ``(B, H, min(tile_s, S_old), D)`` — capped at ``tile_s`` tokens
        (default 16,384 -> ~224 MiB for B=1, H=56, BF16), so workspace memory NEVER grows with length!
      - ``k_loc``, ``v_loc``: ``(B, H, S_prev + S_curr, D)`` — fixed 1-chunk + curr (~56 MiB for B=1).
    """

    def __init__(self, tile_s: int = 16384) -> None:
        self.tile_s = int(tile_s)
        self._k_tile: torch.Tensor | None = None
        self._k_loc: torch.Tensor | None = None
        self._v_loc: torch.Tensor | None = None

    def get_k_tile(
        self,
        B: int,
        H: int,
        need_s: int,
        device: torch.device,
        dtype: torch.dtype,
        head_dim: int = 128,
    ) -> torch.Tensor:
        cap = min(int(need_s), self.tile_s)
        if (
            self._k_tile is None
            or self._k_tile.shape[0] != B
            or self._k_tile.shape[1] != H
            or self._k_tile.shape[2] < cap
            or self._k_tile.shape[3] != head_dim
            or self._k_tile.device != device
            or self._k_tile.dtype != dtype
        ):
            self._k_tile = torch.empty((B, H, cap, head_dim), device=device, dtype=dtype)
        return self._k_tile[:, :, :cap, :]

    def get_local_kv(
        self,
        B: int,
        H: int,
        need_s: int,
        device: torch.device,
        dtype: torch.dtype,
        head_dim: int = 128,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            self._k_loc is None
            or self._k_loc.shape[0] != B
            or self._k_loc.shape[1] != H
            or self._k_loc.shape[2] < need_s
            or self._k_loc.shape[3] != head_dim
            or self._k_loc.device != device
            or self._k_loc.dtype != dtype
        ):
            self._k_loc = torch.empty((B, H, need_s, head_dim), device=device, dtype=dtype)
            self._v_loc = torch.empty((B, H, need_s, head_dim), device=device, dtype=dtype)
        return self._k_loc[:, :, :need_s, :], self._v_loc[:, :, :need_s, :]

    def clear(self) -> None:
        self._k_tile = None
        self._k_loc = None
        self._v_loc = None
