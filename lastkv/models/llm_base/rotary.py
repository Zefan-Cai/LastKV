"""Self-contained Rotary Position Embeddings (RoPE) for ``lastkv.models.llm_base``.

Zero external dependencies (works identically on CPU and CUDA, supports full autograd).
"""

from __future__ import annotations

import torch
import torch.nn as nn


def rotate_half(x: torch.Tensor, interleaved: bool = False) -> torch.Tensor:
    if not interleaved:
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


def apply_rotary_emb(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    seqlen_offset: int | torch.Tensor = 0,
    interleaved: bool = False,
) -> torch.Tensor:
    """Apply rotary position embeddings to ``x`` of shape ``[B, T, H, D]``."""
    B, T, H, D = x.shape
    half = cos.shape[-1]
    ro_dim = half * 2
    if ro_dim > D:
        raise ValueError(f"Rotary dim ({ro_dim}) exceeds head dim ({D})")

    if isinstance(seqlen_offset, int):
        c = cos[seqlen_offset : seqlen_offset + T]
        s = sin[seqlen_offset : seqlen_offset + T]
        c = c.unsqueeze(0).unsqueeze(2)  # [1, T, 1, half]
        s = s.unsqueeze(0).unsqueeze(2)
    else:
        pos = seqlen_offset.to(device=cos.device, dtype=torch.long).view(B, 1) + torch.arange(
            T, device=cos.device, dtype=torch.long
        ).view(1, T)
        c = cos[pos].unsqueeze(2)  # [B, T, 1, half]
        s = sin[pos].unsqueeze(2)

    c = c.to(x.dtype)
    s = s.to(x.dtype)
    x_rot = x[..., :ro_dim]
    if not interleaved:
        c2 = torch.cat((c, c), dim=-1)
        s2 = torch.cat((s, s), dim=-1)
    else:
        c2 = torch.repeat_interleave(c, 2, dim=-1)
        s2 = torch.repeat_interleave(s, 2, dim=-1)

    y_rot = x_rot * c2 + rotate_half(x_rot, interleaved=interleaved) * s2
    if ro_dim < D:
        return torch.cat((y_rot, x[..., ro_dim:]), dim=-1)
    return y_rot


class RotaryEmbedding(nn.Module):
    """Exact GPT-NeoX / RoFormer rotary position embedding compatible with ``RecurrentLastKVModel``."""

    def __init__(
        self,
        dim: int,
        base: float = 10000.0,
        interleaved: bool = False,
        pos_idx_in_fp32: bool = True,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.base = float(base)
        self.interleaved = bool(interleaved)
        self.pos_idx_in_fp32 = bool(pos_idx_in_fp32)
        self.register_buffer(
            "inv_freq",
            torch.empty(-(self.dim // -2), dtype=torch.float32, device=device),
            persistent=False,
        )
        self._seq_len_cached: int = 0
        self._cos_cached: torch.Tensor | None = None
        self._sin_cached: torch.Tensor | None = None
        self.reset_parameters()

    def _compute_inv_freq(self, device: torch.device | None = None) -> torch.Tensor:
        return 1.0 / (
            self.base ** (torch.arange(0, self.dim, 2, device=device, dtype=torch.float32) / self.dim)
        )

    def reset_parameters(self) -> None:
        with torch.no_grad():
            self.inv_freq.copy_(self._compute_inv_freq(device=self.inv_freq.device))

    def _update_cos_sin_cache(
        self,
        seqlen: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        dev = self.inv_freq.device if device is None else device
        dt = torch.float32 if dtype is None else dtype
        if (
            seqlen > self._seq_len_cached
            or self._cos_cached is None
            or self._cos_cached.device != dev
            or self._cos_cached.dtype != dt
            or (self.training and self._cos_cached.is_inference())
        ):
            self._seq_len_cached = int(seqlen)
            if self.pos_idx_in_fp32:
                t = torch.arange(self._seq_len_cached, device=dev, dtype=torch.float32)
                inv_freq = (
                    self._compute_inv_freq(device=dev)
                    if (self.inv_freq.dtype != torch.float32 or self.inv_freq.device != dev)
                    else self.inv_freq
                )
            else:
                t = torch.arange(self._seq_len_cached, device=dev, dtype=self.inv_freq.dtype)
                inv_freq = self.inv_freq.to(dev)
            freqs = torch.outer(t, inv_freq)
            self._cos_cached = torch.cos(freqs).to(dt)
            self._sin_cached = torch.sin(freqs).to(dt)

    def forward(
        self,
        q: torch.Tensor | None,
        k: torch.Tensor,
        seqlen_offset: int | torch.Tensor = 0,
        cu_seqlens: torch.Tensor | None = None,
        max_seqlen: int | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        del cu_seqlens
        t_len = k.shape[1]
        if isinstance(seqlen_offset, int):
            needed = seqlen_offset + t_len
        else:
            needed = int(seqlen_offset.max().item()) + t_len
        if max_seqlen is not None:
            needed = max(needed, int(max_seqlen))
        self._update_cos_sin_cache(needed, device=k.device, dtype=k.dtype)

        q_out = (
            apply_rotary_emb(
                q,
                self._cos_cached,
                self._sin_cached,
                seqlen_offset=seqlen_offset,
                interleaved=self.interleaved,
            )
            if q is not None
            else None
        )
        k_out = apply_rotary_emb(
            k,
            self._cos_cached,
            self._sin_cached,
            seqlen_offset=seqlen_offset,
            interleaved=self.interleaved,
        )
        return q_out, k_out
