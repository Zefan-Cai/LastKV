"""3D Novel-View Synthesis LastKV Model (``LastKV-NVS``, 24L -> 1L, 184.8M params).

Matches released HuggingFace checkpoints parameter-for-parameter (196 state_dict tensors,
184,800,768 parameters):
  - ``ZefanCai/LastKV-NVS-Objaverse`` (1024x1024, patch=8 -> 16,384 tok/view)
  - ``ZefanCai/LastKV-NVS-DL3DV``     (512x512,  patch=8 ->  4,096 tok/view)

Supports:
  - Zero-copy static 1-KV inference via ``StaticLastKVCache`` (24.0x KV reduction, exact parity)
  - Reference ``torch.cat`` LastKV and 24-layer Full-KV modes for apples-to-apples benchmarking
  - Differentiable forward pass for end-to-end training on the exact same ``state_dict``
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from lastkv.cache.static_cache import StaticFullKVCache, StaticLastKVCache
from lastkv.ops.lse_merge import merge_lse_2way
from lastkv.ops.multi_zone_attn import sdpa_with_lse


@dataclass(frozen=True)
class NVSConfig:
    """Configuration for ``LastKVNVSModel`` (exact match to Objaverse 1024^2 and DL3DV 512^2)."""

    image_size: int = 512
    patch_size: int = 8
    dim: int = 768
    layers: int = 24
    head_dim: int = 64
    inter_multi: int = 3
    vi_rms_norm: bool = True
    to_kv_mode: str = "shared_last"

    @property
    def num_heads(self) -> int:
        return self.dim // self.head_dim

    @property
    def tokens_per_view(self) -> int:
        return (self.image_size // self.patch_size) ** 2

    @classmethod
    def for_domain(cls, domain: str) -> "NVSConfig":
        sizes = {"objaverse": 1024, "dl3dv": 512}
        key = domain.lower()
        if key not in sizes:
            raise ValueError(f"Unknown NVS domain {domain!r}; expected one of {tuple(sizes)}")
        return cls(image_size=sizes[key])

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_RAY_GRID_CACHE: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}


def _get_ray_grid(height: int, width: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    key = (height, width, device, dtype)
    cached = _RAY_GRID_CACHE.get(key)
    if cached is not None:
        return cached
    y, x = torch.meshgrid(
        torch.arange(height, device=device, dtype=dtype),
        torch.arange(width, device=device, dtype=dtype),
        indexing="ij",
    )
    pair = (x.flatten()[None].contiguous() + 0.5, y.flatten()[None].contiguous() + 0.5)
    if not (device.type == "cuda" and torch.cuda.is_current_stream_capturing()):
        _RAY_GRID_CACHE[key] = pair
    return pair


def compute_rays(
    intrinsics: torch.Tensor,
    c2w: torch.Tensor,
    height: int,
    width: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-pixel camera ray origins and unit directions in FP32."""
    batch, views = intrinsics.shape[:2]
    intrinsics = intrinsics.reshape(batch * views, 4)
    c2w = c2w.reshape(batch * views, 4, 4)
    x_grid, y_grid = _get_ray_grid(height, width, c2w.device, c2w.dtype)
    x = (x_grid - intrinsics[:, 2:3]) / intrinsics[:, 0:1]
    y = (y_grid - intrinsics[:, 3:4]) / intrinsics[:, 1:2]
    directions = c2w[:, :3, :3] @ torch.stack((x, y, torch.ones_like(x)), dim=1)
    directions = directions / directions.norm(dim=1, keepdim=True)
    origins = c2w[:, :3, 3:4].expand(-1, -1, height * width)
    shape = (batch, views, 3, height, width)
    return origins.reshape(shape), directions.reshape(shape)


class _Patchify(nn.Module):
    def __init__(self, patch_size: int) -> None:
        super().__init__()
        self.patch_size = patch_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, v, c, h, w = x.shape
        p = self.patch_size
        return (
            x.reshape(b, v, c, h // p, p, w // p, p)
            .permute(0, 1, 3, 5, 4, 6, 2)
            .reshape(b, v * (h // p) * (w // p), p * p * c)
        )


class _Unpatchify(nn.Module):
    def __init__(self, image_size: int, patch_size: int) -> None:
        super().__init__()
        self.grid = image_size // patch_size
        self.patch_size = patch_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, _ = x.shape
        p, g = self.patch_size, self.grid
        return (
            x.reshape(b, -1, g, g, p, p, 3)
            .permute(0, 1, 6, 2, 4, 3, 5)
            .reshape(b, -1, 3, g * p, g * p)
        )


class _Attention(nn.Module):
    def __init__(self, config: NVSConfig) -> None:
        super().__init__()
        d = config.dim
        self.head_dim = config.head_dim
        self.heads = d // self.head_dim
        self.to_q = nn.Linear(d, d, bias=False)
        self.to_kv = nn.Linear(d, 2 * d, bias=False)
        self.to_out = nn.Linear(d, d, bias=False)
        self._fused_qkv_w: torch.Tensor | None = None

    def train(self, mode: bool = True):
        if mode:
            self._fused_qkv_w = None
        return super().train(mode)

    def _qkv_bhsd(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not self.training:
            if (
                self._fused_qkv_w is None
                or self._fused_qkv_w.device != self.to_q.weight.device
                or self._fused_qkv_w.dtype != self.to_q.weight.dtype
            ):
                self._fused_qkv_w = torch.cat(
                    (self.to_q.weight.detach(), self.to_kv.weight.detach()), dim=0
                ).contiguous()
            qkv = F.linear(x, self._fused_qkv_w).unflatten(-1, (3, self.heads, self.head_dim))
            q, k, v = qkv.unbind(dim=2)
            return q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        q = self.to_q(x).unflatten(-1, (self.heads, self.head_dim)).transpose(1, 2)
        k, v = self.keys_values(x)
        return q, k, v

    def keys_values(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        kv = self.to_kv(x).unflatten(-1, (2, self.heads, self.head_dim))
        k, v = kv.unbind(dim=2)
        return k.transpose(1, 2), v.transpose(1, 2)

    def forward_cat(
        self,
        x: torch.Tensor,
        cache: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q, k, v = self._qkv_bhsd(x)
        if cache is not None:
            k_all = torch.cat((cache[0], k), dim=2)
            v_all = torch.cat((cache[1], v), dim=2)
        else:
            k_all, v_all = k, v
        out = F.scaled_dot_product_attention(q, k_all, v_all, dropout_p=0.0)
        return self.to_out(out.transpose(1, 2).flatten(-2)), k_all, v_all

    def forward_static(
        self,
        x: torch.Tensor,
        k_buf: torch.Tensor,
        v_buf: torch.Tensor,
        pos: int,
    ) -> torch.Tensor:
        q, k, v = self._qkv_bhsd(x)
        s = k.shape[2]
        k_buf[:, :, pos : pos + s, :] = k
        v_buf[:, :, pos : pos + s, :] = v
        k_view = k_buf[:, :, : pos + s, :]
        v_view = v_buf[:, :, : pos + s, :]
        out = F.scaled_dot_product_attention(q, k_view, v_view, dropout_p=0.0)
        return self.to_out(out.transpose(1, 2).flatten(-2))

    def forward_split_lse(
        self,
        x: torch.Tensor,
        k_ctx: torch.Tensor,
        v_ctx: torch.Tensor,
    ) -> torch.Tensor:
        """Zero-write target view attention: merges immutable context KV + target self KV via LSE."""
        q, k, v = self._qkv_bhsd(x)
        q_c = q.contiguous()
        o_ctx, lse_ctx = sdpa_with_lse(q_c, k_ctx, v_ctx, is_causal=False)
        o_self, lse_self = sdpa_with_lse(q_c, k.contiguous(), v.contiguous(), is_causal=False)
        out, _ = merge_lse_2way(o_ctx, lse_ctx, o_self, lse_self, layout="bhsd")
        return self.to_out(out.transpose(1, 2).flatten(-2))


class _MLP(nn.Module):
    def __init__(self, config: NVSConfig) -> None:
        super().__init__()
        d, hidden = config.dim, config.dim * config.inter_multi
        self.gate = nn.Linear(d, hidden, bias=False)
        self.up = nn.Linear(d, hidden, bias=False)
        self.down = nn.Linear(hidden, d, bias=False)
        self._fused_gu_w: torch.Tensor | None = None

    def train(self, mode: bool = True):
        if mode:
            self._fused_gu_w = None
        return super().train(mode)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training:
            if (
                self._fused_gu_w is None
                or self._fused_gu_w.device != self.gate.weight.device
                or self._fused_gu_w.dtype != self.gate.weight.dtype
            ):
                self._fused_gu_w = torch.cat((self.gate.weight.detach(), self.up.weight.detach()), dim=0).contiguous()
            g, u = F.linear(x, self._fused_gu_w).chunk(2, dim=-1)
            return self.down(F.silu(g) * u)
        return self.down(F.silu(self.gate(x)) * self.up(x))


class _Block(nn.Module):
    def __init__(self, config: NVSConfig) -> None:
        super().__init__()
        self.ln_attn = nn.RMSNorm(config.dim, eps=1e-5)
        self.self_attention = _Attention(config)
        self.ln_mlp = nn.RMSNorm(config.dim, eps=1e-5)
        self.mlp = _MLP(config)


class _MemoryModel(nn.Module):
    def __init__(self, config: NVSConfig) -> None:
        super().__init__()
        self.config = config
        self.blocks = nn.ModuleList([_Block(config) for _ in range(config.layers)])
        self.gradient_checkpointing: bool = False

    @staticmethod
    def _run_block_ref(
        block: _Block,
        x: torch.Tensor,
        cache: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        memory_in = block.ln_attn(x)
        attn_out, _, _ = block.self_attention.forward_cat(memory_in, cache)
        x = x + attn_out
        x = x + block.mlp(block.ln_mlp(x))
        return x, memory_in

    def forward_lastkv_ref(
        self,
        x: torch.Tensor,
        cache: tuple[torch.Tensor, torch.Tensor] | None,
        update: bool,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        memory_in = None
        use_ckpt = self.gradient_checkpointing and torch.is_grad_enabled()
        for block in self.blocks:
            if use_ckpt:
                x, memory_in = torch.utils.checkpoint.checkpoint(
                    self._run_block_ref,
                    block,
                    x,
                    cache,
                    use_reentrant=False,
                )
            else:
                x, memory_in = self._run_block_ref(block, x, cache)
        if update:
            if self.config.vi_rms_norm:
                memory_in = F.rms_norm(memory_in, (self.config.dim,), eps=1e-5)
            k, v = self.blocks[-1].self_attention.keys_values(memory_in)
            if cache is not None:
                k = torch.cat((cache[0], k), dim=2)
                v = torch.cat((cache[1], v), dim=2)
            cache = (k, v)
        return x, cache

    def forward_lastkv_fast(
        self,
        x: torch.Tensor,
        k_buf: torch.Tensor,
        v_buf: torch.Tensor,
        pos: int,
        update: bool,
    ) -> torch.Tensor:
        memory_in = None
        for block in self.blocks:
            memory_in = block.ln_attn(x)
            attn_out = block.self_attention.forward_static(memory_in, k_buf, v_buf, pos)
            x = x + attn_out
            x = x + block.mlp(block.ln_mlp(x))
        if update:
            if self.config.vi_rms_norm:
                memory_in = F.rms_norm(memory_in, (self.config.dim,), eps=1e-5)
            k, v = self.blocks[-1].self_attention.keys_values(memory_in)
            s = k.shape[2]
            k_buf[:, :, pos : pos + s, :] = k
            v_buf[:, :, pos : pos + s, :] = v
        return x

    def forward_fullkv_ref(
        self,
        x: torch.Tensor,
        caches: list[tuple[torch.Tensor, torch.Tensor]] | None,
        update: bool,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]] | None]:
        new_caches = [] if update else caches
        for i, block in enumerate(self.blocks):
            layer_cache = None if caches is None else caches[i]
            memory_in = block.ln_attn(x)
            attn_out, k_all, v_all = block.self_attention.forward_cat(memory_in, layer_cache)
            x = x + attn_out
            x = x + block.mlp(block.ln_mlp(x))
            if update:
                new_caches.append((k_all, v_all))
        return x, new_caches

    def forward_fullkv_fast(
        self,
        x: torch.Tensor,
        k_bufs: list[torch.Tensor],
        v_bufs: list[torch.Tensor],
        pos: int,
    ) -> torch.Tensor:
        for i, block in enumerate(self.blocks):
            memory_in = block.ln_attn(x)
            attn_out = block.self_attention.forward_static(memory_in, k_bufs[i], v_bufs[i], pos)
            x = x + attn_out
            x = x + block.mlp(block.ln_mlp(x))
        return x


class LastKVNVSModel(nn.Module):
    """Unified 3D LastKV-NVS model (24L -> 1L shared KV, 196 tensors, 184,800,768 params)."""

    def __init__(self, config: NVSConfig | None = None) -> None:
        super().__init__()
        self.config = config or NVSConfig()
        c = self.config
        self.image_tokenizer = nn.Sequential(
            _Patchify(c.patch_size),
            nn.Linear(12 * c.patch_size**2, c.dim, bias=False),
        )
        self.transformer_input_layernorm = nn.LayerNorm(c.dim, bias=False)
        self.transformer_blocks = _MemoryModel(c)
        self.image_token_decoder = nn.Sequential(
            nn.LayerNorm(c.dim, bias=False),
            nn.Linear(c.dim, c.patch_size**2 * 3, bias=False),
            _Unpatchify(c.image_size, c.patch_size),
            nn.Sigmoid(),
        )
        self._cg_cache: dict[tuple, tuple[torch.cuda.CUDAGraph, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self.gradient_checkpointing: bool = False

    def gradient_checkpointing_enable(self) -> None:
        self.gradient_checkpointing = True
        self.transformer_blocks.gradient_checkpointing = True

    def gradient_checkpointing_disable(self) -> None:
        self.gradient_checkpointing = False
        self.transformer_blocks.gradient_checkpointing = False

    def forward_train(
        self,
        ctx_intrinsics: torch.Tensor,
        ctx_c2w: torch.Tensor,
        ctx_images: torch.Tensor,
        tgt_intrinsics: torch.Tensor,
        tgt_c2w: torch.Tensor,
        tgt_images: torch.Tensor,
        *,
        l1_weight: float = 0.2,
        fullkv: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Differentiable end-to-end 3D NVS training forward on the exact 196-tensor state_dict.

        Encodes ``ctx_images`` into 1-layer LastKV (or 24-layer Full-KV when ``fullkv=True``),
        renders ``tgt_images`` differentiably, and computes photometric MSE + L1 loss.
        """
        self.transformer_blocks.gradient_checkpointing = bool(self.gradient_checkpointing)
        if fullkv:
            cache = self.encode_context_views_fullkv(ctx_intrinsics, ctx_c2w, ctx_images, fast=False)
            pred = self.render_target_views_fullkv(tgt_intrinsics, tgt_c2w, cache, fast=False)
        else:
            cache = self.encode_context_views(ctx_intrinsics, ctx_c2w, ctx_images, fast=False)
            pred = self.render_target_views(tgt_intrinsics, tgt_c2w, cache, fast=False)
        target = tgt_images.float()
        mse_loss = F.mse_loss(pred, target)
        l1_loss = F.l1_loss(pred, target)
        loss = mse_loss + float(l1_weight) * l1_loss
        return {
            "loss": loss,
            "mse_loss": mse_loss.detach(),
            "l1_loss": l1_loss.detach(),
            "pred_views": pred,
        }

    def forward_autoregressive_train(
        self,
        intrinsics: torch.Tensor,
        c2w: torch.Tensor,
        images: torch.Tensor,
        *,
        l1_weight: float = 0.0,
        lpips_fn: Any = None,
        lpips_weight: float = 0.0,
        fullkv: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Causal interleaved multi-view NVS training forward on ``V >= 2`` ordered views.

        For each step ``t = 0 .. V - 2``:
          1. Encode posed observation view ``t`` with ``update=True`` into the causal 1-layer
             LastKV memory (or 24-layer Full-KV memory when ``fullkv=True``).
          2. Query pose-only target view ``t + 1`` with ``update=False`` against the causal
             prefix ``[0 .. t]`` and decode RGB in ``[0, 1]``.
        Computes L2 MSE (plus optional L1 / LPIPS) and per-view PSNR over views ``1 .. V - 1``.
        """
        v_total = int(images.shape[1])
        if v_total < 2:
            raise ValueError(f"forward_autoregressive_train requires V >= 2 views, got {v_total}")
        self.transformer_blocks.gradient_checkpointing = bool(self.gradient_checkpointing)

        cache: Any = None
        rendered: list[torch.Tensor] = []
        for t in range(v_total - 1):
            ctx_tok = self._tokens(intrinsics[:, t : t + 1], c2w[:, t : t + 1], images[:, t : t + 1])
            if fullkv:
                _, cache = self.transformer_blocks.forward_fullkv_ref(ctx_tok, cache, update=True)
            else:
                _, cache = self.transformer_blocks.forward_lastkv_ref(ctx_tok, cache, update=True)

            tgt_tok = self._tokens(intrinsics[:, t + 1 : t + 2], c2w[:, t + 1 : t + 2], image=None)
            if fullkv:
                out_tok, _ = self.transformer_blocks.forward_fullkv_ref(tgt_tok, cache, update=False)
            else:
                out_tok, _ = self.transformer_blocks.forward_lastkv_ref(tgt_tok, cache, update=False)
            rendered.append(self.image_token_decoder(out_tok).float())

        pred = torch.cat(rendered, dim=1)  # [B, V-1, 3, H, W]
        target = images[:, 1:].float().clamp(0.0, 1.0)
        l2_diff = (pred - target) ** 2
        l2_loss = l2_diff.mean()
        loss = l2_loss

        with torch.no_grad():
            psnr_per_view = -10.0 * torch.log10(l2_diff.mean(dim=(2, 3, 4)).clamp_min(1e-10))
            psnr = psnr_per_view.mean()

        l1_loss = pred.new_zeros(())
        if float(l1_weight) > 0.0:
            l1_loss = F.l1_loss(pred, target)
            loss = loss + float(l1_weight) * l1_loss

        lpips_loss = pred.new_zeros(())
        if lpips_fn is not None and float(lpips_weight) > 0.0:
            b, v_out, c, h, w = pred.shape
            lpips_loss = lpips_fn(pred.reshape(b * v_out, c, h, w), target.reshape(b * v_out, c, h, w)).mean()
            loss = loss + float(lpips_weight) * lpips_loss

        return {
            "loss": loss,
            "l2_loss": l2_loss.detach(),
            "l1_loss": l1_loss.detach(),
            "lpips_loss": lpips_loss.detach(),
            "psnr": psnr.detach(),
            "psnr_per_view": psnr_per_view.detach(),
            "pred_views": pred,
        }

    def train(self, mode: bool = True):
        if mode:
            self._cg_cache.clear()
        return super().train(mode)

    def _tokens(
        self,
        intrinsics: torch.Tensor,
        c2w: torch.Tensor,
        image: torch.Tensor | None = None,
    ) -> torch.Tensor:
        size = self.config.image_size
        origins, directions = compute_rays(intrinsics, c2w, size, size)
        rgb = torch.zeros_like(origins) if image is None else image * 2.0 - 1.0
        posed = torch.cat((origins, directions, torch.cross(origins, directions, dim=2), rgb), dim=2)
        dtype = self.image_tokenizer[1].weight.dtype
        return self.transformer_input_layernorm(self.image_tokenizer(posed.to(dtype)))

    def allocate_cache(
        self,
        batch_size: int,
        max_views: int,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> StaticLastKVCache:
        """Allocate a zero-copy 1-layer ``StaticLastKVCache`` (24.0x compression vs Full-KV).

        Reserve ``max_views >= num_context_views + 1`` so target rendering can reuse the
        trailing view slot with zero allocations.
        """
        param = self.image_tokenizer[1].weight
        dev = param.device if device is None else torch.device(device)
        dt = param.dtype if dtype is None else dtype
        return StaticLastKVCache(
            batch_size=batch_size,
            num_kv_heads=self.config.num_heads,
            max_seq_len=int(max_views) * self.config.tokens_per_view,
            head_dim=self.config.head_dim,
            device=dev,
            dtype=dt,
        )

    def allocate_fullkv_cache(
        self,
        batch_size: int,
        max_views: int,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> StaticFullKVCache:
        """Allocate a zero-copy 24-layer ``StaticFullKVCache`` mirroring ``StaticLastKVCache``.

        Reserve ``max_views >= num_context_views + 1`` so Full-KV target rendering uses the exact
        same static-buffer + 24-layer CUDA Graph capture/replay path as LastKV.
        """
        param = self.image_tokenizer[1].weight
        dev = param.device if device is None else torch.device(device)
        dt = param.dtype if dtype is None else dtype
        return StaticFullKVCache(
            batch_size=batch_size,
            num_layers=self.config.layers,
            num_kv_heads=self.config.num_heads,
            max_seq_len=int(max_views) * self.config.tokens_per_view,
            head_dim=self.config.head_dim,
            device=dev,
            dtype=dt,
        )

    def encode_context_views(
        self,
        intrinsics: torch.Tensor,
        c2w: torch.Tensor,
        images: torch.Tensor,
        cache: StaticLastKVCache | StaticFullKVCache | tuple[torch.Tensor, torch.Tensor] | list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        *,
        fast: bool = True,
    ) -> StaticLastKVCache | StaticFullKVCache | tuple[torch.Tensor, torch.Tensor] | list[tuple[torch.Tensor, torch.Tensor]]:
        """Encode ``V_ctx`` context views sequentially into 1-layer LastKV or 24-layer Full-KV memory."""
        if isinstance(cache, StaticFullKVCache) or isinstance(cache, list):
            return self.encode_context_views_fullkv(intrinsics, c2w, images, cache=cache, fast=fast)
        b, v_ctx = intrinsics.shape[:2]
        s_view = self.config.tokens_per_view

        if fast and not self.training:
            if cache is None:
                cache = self.allocate_cache(b, v_ctx + 1, device=intrinsics.device)
            if not isinstance(cache, StaticLastKVCache):
                raise TypeError("fast=True requires a StaticLastKVCache, StaticFullKVCache, or None")
            for i in range(v_ctx):
                tok = self._tokens(intrinsics[:, i : i + 1], c2w[:, i : i + 1], images[:, i : i + 1])
                self.transformer_blocks.forward_lastkv_fast(
                    tok, cache.k_buf, cache.v_buf, pos=cache.seq_len, update=True
                )
                cache.seq_len += s_view
            return cache

        ref_cache = cache if isinstance(cache, tuple) else None
        for i in range(v_ctx):
            tok = self._tokens(intrinsics[:, i : i + 1], c2w[:, i : i + 1], images[:, i : i + 1])
            _, ref_cache = self.transformer_blocks.forward_lastkv_ref(tok, ref_cache, update=True)
        return ref_cache  # type: ignore[return-value]

    def encode_context_views_fullkv(
        self,
        intrinsics: torch.Tensor,
        c2w: torch.Tensor,
        images: torch.Tensor,
        cache: StaticFullKVCache | list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        *,
        fast: bool = True,
    ) -> StaticFullKVCache | list[tuple[torch.Tensor, torch.Tensor]]:
        """Encode ``V_ctx`` context views sequentially into 24-layer Full-KV memory."""
        b, v_ctx = intrinsics.shape[:2]
        s_view = self.config.tokens_per_view

        if fast and not self.training:
            if cache is None:
                cache = self.allocate_fullkv_cache(b, v_ctx + 1, device=intrinsics.device)
            if not isinstance(cache, StaticFullKVCache):
                raise TypeError("fast=True requires a StaticFullKVCache (or None)")
            for i in range(v_ctx):
                tok = self._tokens(intrinsics[:, i : i + 1], c2w[:, i : i + 1], images[:, i : i + 1])
                self.transformer_blocks.forward_fullkv_fast(
                    tok, cache.k_bufs, cache.v_bufs, pos=cache.seq_len
                )
                cache.seq_len += s_view
            return cache

        ref_caches = cache if isinstance(cache, list) else None
        for i in range(v_ctx):
            tok = self._tokens(intrinsics[:, i : i + 1], c2w[:, i : i + 1], images[:, i : i + 1])
            _, ref_caches = self.transformer_blocks.forward_fullkv_ref(tok, ref_caches, update=True)
        return ref_caches  # type: ignore[return-value]

    def render_target_views(
        self,
        intrinsics: torch.Tensor,
        c2w: torch.Tensor,
        cache: StaticLastKVCache | StaticFullKVCache | tuple[torch.Tensor, torch.Tensor] | list[tuple[torch.Tensor, torch.Tensor]],
        *,
        fast: bool = True,
        cudagraph: bool = True,
    ) -> torch.Tensor:
        """Render ``V_tgt`` novel target views from shared 1-KV or 24-layer Full-KV memory."""
        if isinstance(cache, (StaticFullKVCache, list)):
            return self.render_target_views_fullkv(intrinsics, c2w, cache, fast=fast, cudagraph=cudagraph)
        b, v_tgt = intrinsics.shape[:2]
        outs: list[torch.Tensor] = []

        if fast and isinstance(cache, StaticLastKVCache) and not self.training:
            pos = cache.seq_len
            use_cg = (
                cudagraph
                and intrinsics.is_cuda
                and not torch.is_grad_enabled()
                and not torch.cuda.is_current_stream_capturing()
            )
            if use_cg:
                cg_key = (
                    "lastkv",
                    b,
                    pos,
                    cache.k_buf.data_ptr(),
                    cache.v_buf.data_ptr(),
                    intrinsics.device,
                    intrinsics.dtype,
                    c2w.dtype,
                )
                entry = self._cg_cache.get(cg_key)
                if entry is None:
                    s_intr = intrinsics[:, :1].contiguous().clone()
                    s_c2w = c2w[:, :1].contiguous().clone()
                    # Warmup eager twice on current stream to materialize fused QKV/MLP & ray grid
                    for _ in range(2):
                        tok_w = self._tokens(s_intr, s_c2w, image=None)
                        tok_w = self.transformer_blocks.forward_lastkv_fast(
                            tok_w, cache.k_buf, cache.v_buf, pos=pos, update=False
                        )
                        s_out = self.image_token_decoder(tok_w).float()
                    torch.cuda.synchronize(intrinsics.device)
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        tok_g = self._tokens(s_intr, s_c2w, image=None)
                        tok_g = self.transformer_blocks.forward_lastkv_fast(
                            tok_g, cache.k_buf, cache.v_buf, pos=pos, update=False
                        )
                        s_out.copy_(self.image_token_decoder(tok_g).float())
                    entry = (g, s_intr, s_c2w, s_out)
                    self._cg_cache[cg_key] = entry
                g, s_intr, s_c2w, s_out = entry
                for i in range(v_tgt):
                    s_intr.copy_(intrinsics[:, i : i + 1])
                    s_c2w.copy_(c2w[:, i : i + 1])
                    g.replay()
                    outs.append(s_out.clone())
                return outs[0] if v_tgt == 1 else torch.cat(outs, dim=1)

            for i in range(v_tgt):
                tok = self._tokens(intrinsics[:, i : i + 1], c2w[:, i : i + 1], image=None)
                tok = self.transformer_blocks.forward_lastkv_fast(
                    tok, cache.k_buf, cache.v_buf, pos=pos, update=False
                )
                outs.append(self.image_token_decoder(tok).float())
            return torch.cat(outs, dim=1)

        ref_cache = cache.get_donor() if isinstance(cache, StaticLastKVCache) else cache
        for i in range(v_tgt):
            tok = self._tokens(intrinsics[:, i : i + 1], c2w[:, i : i + 1], image=None)
            tok, _ = self.transformer_blocks.forward_lastkv_ref(tok, ref_cache, update=False)
            outs.append(self.image_token_decoder(tok).float())
        return torch.cat(outs, dim=1)

    def render_target_views_fullkv(
        self,
        intrinsics: torch.Tensor,
        c2w: torch.Tensor,
        cache: StaticFullKVCache | list[tuple[torch.Tensor, torch.Tensor]],
        *,
        fast: bool = True,
        cudagraph: bool = True,
    ) -> torch.Tensor:
        """Render ``V_tgt`` novel target views from 24-layer Full-KV memory with identical CUDA-Graph replay."""
        b, v_tgt = intrinsics.shape[:2]
        outs: list[torch.Tensor] = []

        if fast and isinstance(cache, StaticFullKVCache) and not self.training:
            pos = cache.seq_len
            use_cg = (
                cudagraph
                and intrinsics.is_cuda
                and not torch.is_grad_enabled()
                and not torch.cuda.is_current_stream_capturing()
            )
            if use_cg:
                cg_key = (
                    "fullkv",
                    b,
                    pos,
                    cache.k_bufs[0].data_ptr(),
                    cache.v_bufs[0].data_ptr(),
                    intrinsics.device,
                    intrinsics.dtype,
                    c2w.dtype,
                )
                entry = self._cg_cache.get(cg_key)
                if entry is None:
                    s_intr = intrinsics[:, :1].contiguous().clone()
                    s_c2w = c2w[:, :1].contiguous().clone()
                    for _ in range(2):
                        tok_w = self._tokens(s_intr, s_c2w, image=None)
                        tok_w = self.transformer_blocks.forward_fullkv_fast(
                            tok_w, cache.k_bufs, cache.v_bufs, pos=pos
                        )
                        s_out = self.image_token_decoder(tok_w).float()
                    torch.cuda.synchronize(intrinsics.device)
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        tok_g = self._tokens(s_intr, s_c2w, image=None)
                        tok_g = self.transformer_blocks.forward_fullkv_fast(
                            tok_g, cache.k_bufs, cache.v_bufs, pos=pos
                        )
                        s_out.copy_(self.image_token_decoder(tok_g).float())
                    entry = (g, s_intr, s_c2w, s_out)
                    self._cg_cache[cg_key] = entry
                g, s_intr, s_c2w, s_out = entry
                for i in range(v_tgt):
                    s_intr.copy_(intrinsics[:, i : i + 1])
                    s_c2w.copy_(c2w[:, i : i + 1])
                    g.replay()
                    outs.append(s_out.clone())
                return outs[0] if v_tgt == 1 else torch.cat(outs, dim=1)

            for i in range(v_tgt):
                tok = self._tokens(intrinsics[:, i : i + 1], c2w[:, i : i + 1], image=None)
                tok = self.transformer_blocks.forward_fullkv_fast(
                    tok, cache.k_bufs, cache.v_bufs, pos=pos
                )
                outs.append(self.image_token_decoder(tok).float())
            return torch.cat(outs, dim=1)

        ref_caches = (
            [(k[:, :, : cache.seq_len, :], v[:, :, : cache.seq_len, :]) for k, v in zip(cache.k_bufs, cache.v_bufs)]
            if isinstance(cache, StaticFullKVCache)
            else cache
        )
        for i in range(v_tgt):
            tok = self._tokens(intrinsics[:, i : i + 1], c2w[:, i : i + 1], image=None)
            tok, _ = self.transformer_blocks.forward_fullkv_ref(tok, ref_caches, update=False)
            outs.append(self.image_token_decoder(tok).float())
        return torch.cat(outs, dim=1)

    @torch.inference_mode()
    def render(
        self,
        context_images: torch.Tensor,
        context_intrinsics: torch.Tensor,
        context_c2w: torch.Tensor,
        target_intrinsics: torch.Tensor,
        target_c2w: torch.Tensor,
        *,
        fast: bool = True,
    ) -> torch.Tensor:
        """Encode posed context views into a 1-layer LastKV cache and render all target views."""
        param = self.image_tokenizer[1].weight
        dev = param.device
        context_images = context_images.to(device=dev)
        context_intrinsics = context_intrinsics.to(device=dev)
        context_c2w = context_c2w.to(device=dev)
        target_intrinsics = target_intrinsics.to(device=dev)
        target_c2w = target_c2w.to(device=dev)

        batch_size, num_ctx = context_images.shape[:2]
        cache = self.allocate_cache(batch_size=batch_size, max_views=num_ctx + 1)
        self.encode_context_views(context_intrinsics, context_c2w, context_images, cache=cache, fast=fast)
        return self.render_target_views(target_intrinsics, target_c2w, cache=cache, fast=fast)

    @classmethod
    def from_pretrained(
        cls,
        repo_or_dir: str,
        *,
        config: NVSConfig | None = None,
        domain: str | None = None,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.bfloat16,
    ) -> "LastKVNVSModel":
        """Load weights from a local checkpoint directory/file or HuggingFace Hub repository.

        Supports both PyTorch training checkpoints (``model.pt`` with optional ``"model"`` key
        and ``checkpoint_info.json``, as published in ``ZefanCai/LastKV-NVS-DL3DV`` and
        ``ZefanCai/LastKV-NVS-Objaverse``) and ``safetensors`` checkpoints (``model.safetensors``
        + ``config.json``).
        """
        cfg_path = ""
        info_path = ""
        weights_path = ""

        if os.path.isfile(repo_or_dir):
            weights_path = repo_or_dir
            parent = os.path.dirname(repo_or_dir) or "."
            cand_cfg = os.path.join(parent, "config.json")
            cand_info = os.path.join(parent, "checkpoint_info.json")
            if os.path.isfile(cand_cfg):
                cfg_path = cand_cfg
            if os.path.isfile(cand_info):
                info_path = cand_info
        elif os.path.isdir(repo_or_dir):
            cand_cfg = os.path.join(repo_or_dir, "config.json")
            cand_info = os.path.join(repo_or_dir, "checkpoint_info.json")
            if os.path.isfile(cand_cfg):
                cfg_path = cand_cfg
            if os.path.isfile(cand_info):
                info_path = cand_info
            preferred = None
            if info_path:
                with open(info_path, "r", encoding="utf-8") as fh:
                    preferred = json.load(fh).get("filename")
            candidates = [c for c in (preferred, "model.pt", "model.safetensors") if c]
            for fname in candidates:
                p = os.path.join(repo_or_dir, fname)
                if os.path.isfile(p):
                    weights_path = p
                    break
            if not weights_path:
                raise FileNotFoundError(
                    f"No model.pt or model.safetensors found in directory: {repo_or_dir}"
                )
        else:
            try:
                from huggingface_hub import hf_hub_download
            except ImportError as exc:
                raise ImportError(
                    "Loading from HuggingFace Hub requires `huggingface_hub` (`pip install -e .`)."
                ) from exc

            for meta_name in ("config.json", "checkpoint_info.json"):
                try:
                    downloaded = hf_hub_download(repo_or_dir, meta_name)
                    if meta_name == "config.json":
                        cfg_path = downloaded
                    else:
                        info_path = downloaded
                except Exception:
                    pass

            preferred = None
            if info_path and os.path.isfile(info_path):
                with open(info_path, "r", encoding="utf-8") as fh:
                    preferred = json.load(fh).get("filename")

            candidates = []
            for fname in (preferred, "model.pt", "model.safetensors"):
                if fname and fname not in candidates:
                    candidates.append(fname)

            last_err: Exception | None = None
            for fname in candidates:
                try:
                    weights_path = hf_hub_download(repo_or_dir, fname)
                    break
                except Exception as exc:
                    last_err = exc
            if not weights_path:
                raise FileNotFoundError(
                    f"Could not download {candidates} from HuggingFace Hub repo {repo_or_dir!r}."
                ) from last_err

        if config is not None:
            cfg = config
        elif cfg_path and os.path.isfile(cfg_path):
            with open(cfg_path, "r", encoding="utf-8") as fh:
                raw = json.load(fh)
            valid = {k: v for k, v in raw.items() if k in NVSConfig.__dataclass_fields__}
            cfg = NVSConfig(**valid)
        elif info_path and os.path.isfile(info_path):
            with open(info_path, "r", encoding="utf-8") as fh:
                info = json.load(fh)
            res = int(info.get("image_resolution", 1024 if "objaverse" in repo_or_dir.lower() else 512))
            base = NVSConfig.for_domain(domain) if domain is not None else (
                NVSConfig.for_domain("objaverse") if res >= 1024 else NVSConfig.for_domain("dl3dv")
            )
            cfg = NVSConfig(
                image_size=res,
                patch_size=int(info.get("patch_size", base.patch_size)),
                dim=int(info.get("hidden_size", base.dim)),
                layers=int(info.get("num_layers", base.layers)),
                head_dim=int(info.get("head_dim", base.head_dim)),
                inter_multi=int(info.get("inter_multi", base.inter_multi)),
                vi_rms_norm=bool(info.get("vi_rms_norm", base.vi_rms_norm)),
            )
        elif domain is not None:
            cfg = NVSConfig.for_domain(domain)
        elif "objaverse" in repo_or_dir.lower():
            cfg = NVSConfig.for_domain("objaverse")
        else:
            cfg = NVSConfig.for_domain("dl3dv")

        model = cls(cfg)
        if weights_path.endswith(".safetensors"):
            from safetensors.torch import load_file

            sd = load_file(weights_path, device="cpu")
        else:
            raw_ckpt = torch.load(weights_path, map_location="cpu", weights_only=True)
            sd = (
                raw_ckpt["model"]
                if isinstance(raw_ckpt, dict) and isinstance(raw_ckpt.get("model"), dict)
                else raw_ckpt
            )

        if any(k.startswith("_orig_mod.") for k in sd):
            sd = {k.removeprefix("_orig_mod."): v for k, v in sd.items()}

        model.load_state_dict(sd, strict=True)
        for blk in model.transformer_blocks.blocks:
            blk.self_attention._fused_qkv_w = None
            blk.mlp._fused_gu_w = None
        return model.to(device=device, dtype=dtype).eval()

    def compile_blocks(self, mode: str = "default") -> "LastKVNVSModel":
        """Optionally torch.compile the 24-block transformer stack for maximum target views/s."""
        self.transformer_blocks = torch.compile(self.transformer_blocks, mode=mode)  # type: ignore[assignment]
        return self


NVSModel = LastKVNVSModel
