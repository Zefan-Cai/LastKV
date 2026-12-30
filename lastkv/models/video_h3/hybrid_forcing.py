"""Hybrid Forcing training, V-scale calibration, Ulysses CP, and KV-cached sampling for ``LastKV-H3``.

Standalone PyTorch implementation with zero external ``diffusers`` or config-framework
dependencies. Provides:

- Official 3D spatiotemporal RoPE grid and video patchify/unpatchify helpers
- Hybrid Forcing packed layout, visibility predicate, dense & FlexAttention masks
- Shift-warped Flow-Matching scheduler (data-ward velocity target ``v = x0 - noise``)
- Explicit-group differentiable Ulysses Context Parallelism (``ChunkCPConfig``)
- Per-(layer, head) V-scale calibration (``calibrate_h3_v_scale``) & SHA256 JSON I/O
- End-to-end ``LastKVH3HybridForcingTrainer`` (clean/noisy chunk mixing, noisy-only loss,
  deterministic held-out validation) and low-RAM FSDP2 weight streaming
- Autoregressive KV-cached sampler (``sample_kv``) and cache-free oracle (``sample_naive``)
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch.nn.attention.flex_attention import BlockMask as _FlexBlockMask
except Exception:  # pragma: no cover
    _FlexBlockMask = None

VIDEO_TAG = 0
TEXT_TAG = 1
AUDIO_TAG = 2

HF_TEXT = 0
HF_VIDEO = 1
PAD_BLOCK = 10**6
FLEX_TILE = 128

_ROPE_FRAME_RESCALE = 5.0 / 3.0
_ROPE_FRAMES_PER_LATENT = (1, 4, 4, 4, 4)
_ROPE_SPATIAL_SCALE = 32.0


# ── Patchify & Official 3D Spatiotemporal RoPE Layout ────────────────────────


def patchify_video_latents(
    latents: torch.Tensor,
    patch_size: tuple[int, int, int] = (1, 2, 2),
) -> torch.Tensor:
    """Patchify ``(B, C, F, H, W)`` latents into ``(B * (F/pt) * (H/ph) * (W/pw), C * pt * ph * pw)``."""
    pt, ph, pw = (int(patch_size[0]), int(patch_size[1]), int(patch_size[2]))
    b, c, f, h, w = latents.shape
    if f % pt != 0 or h % ph != 0 or w % pw != 0:
        raise ValueError(f"Latent shape {(b, c, f, h, w)} not divisible by patch_size={(pt, ph, pw)}")
    x = latents.reshape(b, c, f // pt, pt, h // ph, ph, w // pw, pw)
    x = x.permute(0, 2, 4, 6, 1, 3, 5, 7)
    return x.reshape(-1, c * pt * ph * pw).contiguous()


def unpatchify_video_latents(
    rows: torch.Tensor,
    patch_size: tuple[int, int, int],
    num_frames: int,
    height: int,
    width: int,
) -> torch.Tensor:
    """Inverse of :func:`patchify_video_latents`: returns ``(B, C, F, H, W)``."""
    pt, ph, pw = (int(patch_size[0]), int(patch_size[1]), int(patch_size[2]))
    c = rows.shape[-1] // (pt * ph * pw)
    x = rows.reshape(-1, num_frames // pt, height // ph, width // pw, c, pt, ph, pw)
    x = x.permute(0, 4, 1, 5, 2, 6, 3, 7)
    return x.reshape(-1, c, num_frames, height, width).contiguous()


def _spatial_position_grid(dim: int, patch: int, sqrt_area: float) -> torch.Tensor:
    ratio = float(dim) / float(sqrt_area)
    left = (1.0 - ratio) / 2.0
    grid = np.linspace(left, left + ratio, dim // patch, endpoint=False) * _ROPE_SPATIAL_SCALE
    return torch.from_numpy(grid).to(torch.float64)


def _temporal_position_grid(num_latent_frames: int, origin: float) -> torch.Tensor:
    spans = torch.tensor(
        [
            _ROPE_FRAME_RESCALE * _ROPE_FRAMES_PER_LATENT[i % len(_ROPE_FRAMES_PER_LATENT)]
            for i in range(num_latent_frames)
        ],
        dtype=torch.float64,
    )
    return float(origin) + torch.cat([torch.zeros(1, dtype=torch.float64), spans[:-1].cumsum(0)])


def _frame_position_grid(
    latent_height: int,
    latent_width: int,
    patch_h: int,
    patch_w: int,
) -> torch.Tensor:
    sqrt_area = float(np.sqrt(latent_height * latent_width))
    hg = _spatial_position_grid(latent_height, patch_h, sqrt_area)
    wg = _spatial_position_grid(latent_width, patch_w, sqrt_area)
    grids = torch.meshgrid(hg, wg, indexing="ij")
    return torch.stack([g.reshape(-1) for g in grids], dim=-1)


def h3_base_layout(
    num_frames: int,
    latent_height: int,
    latent_width: int,
    text_len: int,
    patch_size: tuple[int, int, int] = (1, 2, 2),
    text_token_tags: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Build single-copy ``[text | video]`` 3-axis RoPE position and modality tag geometry."""
    _, ph, pw = (int(patch_size[0]), int(patch_size[1]), int(patch_size[2]))
    rows_per_frame = (int(latent_height) // ph) * (int(latent_width) // pw)

    text_pos = torch.zeros((int(text_len), 3), dtype=torch.float64)
    text_pos[:, 0] = torch.arange(int(text_len), dtype=torch.float64)

    frame_grid = _frame_position_grid(int(latent_height), int(latent_width), ph, pw)
    video_pos = torch.empty((int(num_frames), rows_per_frame, 3), dtype=torch.float64)
    video_pos[:, :, 0] = _temporal_position_grid(int(num_frames), float(text_len))[:, None]
    video_pos[:, :, 1:] = frame_grid[None]
    video_pos = video_pos.reshape(-1, 3)

    if text_token_tags is None:
        text_tags = torch.full((int(text_len),), TEXT_TAG, dtype=torch.long)
    else:
        text_tags = text_token_tags.detach().cpu().to(torch.long).view(-1)
        if int(text_tags.shape[0]) != int(text_len):
            raise ValueError(f"text_token_tags len {text_tags.shape[0]} != text_len {text_len}")
    video_tags = torch.full((int(num_frames) * rows_per_frame,), VIDEO_TAG, dtype=torch.long)

    return {
        "text_pos": text_pos,
        "video_pos": video_pos,
        "text_tags": text_tags,
        "video_tags": video_tags,
        "rows_per_frame": rows_per_frame,
    }


def condition_sigma(clean_t: float) -> float:
    """Return sigma such that ``fp32(1.0) - fp32(sigma) == fp32(clean_t)``."""
    ct = float(clean_t)
    if not (0.0 < ct <= 1.0):
        raise ValueError(f"clean_t must be in (0, 1], got {clean_t!r}")
    t32 = torch.tensor(ct, dtype=torch.float32)
    return float((1.0 - t32).item())


def condition_latent(x0: torch.Tensor, noise: torch.Tensor, clean_t: float) -> torch.Tensor:
    """Clean condition latent with mild noise augmentation: ``clean_t * x0 + (1 - clean_t) * noise``."""
    ct = float(clean_t)
    if not (0.0 < ct <= 1.0):
        raise ValueError(f"clean_t must be in (0, 1], got {clean_t!r}")
    return ct * x0.to(torch.float32) + (1.0 - ct) * noise.to(torch.float32)


def hf_allow(
    q_kind: torch.Tensor,
    q_block: torch.Tensor,
    k_kind: torch.Tensor,
    k_block: torch.Tensor,
    text_mode: str = "chunk_copies",
) -> torch.Tensor:
    """Single source of truth for block-causal Hybrid Forcing visibility."""
    if text_mode == "chunk_copies":
        return ((k_kind == HF_TEXT) & (k_block == q_block)) | (
            (k_kind == HF_VIDEO) & (k_block <= q_block)
        )
    if text_mode == "shared":
        q_is_text = q_kind == HF_TEXT
        k_is_text = k_kind == HF_TEXT
        k_is_vid = k_kind == HF_VIDEO
        return (q_is_text & k_is_text & (k_block == q_block)) | (
            (~q_is_text) & ((k_is_text & (k_block == 0)) | (k_is_vid & (k_block <= q_block)))
        )
    raise ValueError(f"Unknown text_mode: {text_mode!r}")


def build_hf_dense_mask(
    kind: torch.Tensor,
    block: torch.Tensor,
    text_mode: str = "chunk_copies",
) -> torch.Tensor:
    """Boolean ``(S, S)`` visibility matrix built via :func:`hf_allow`."""
    k = kind.view(-1).to(torch.long)
    b = block.view(-1).to(torch.long)
    return hf_allow(k[:, None], b[:, None], k[None, :], b[None, :], text_mode=text_mode)


def _feature_runs(kind: torch.Tensor, block: torch.Tensor, device: torch.device):
    feats = torch.stack([kind, block], dim=1)
    change = (feats[1:] != feats[:-1]).any(dim=1)
    run_id = torch.cat([torch.zeros(1, dtype=torch.long, device=device), change.cumsum(0)])
    starts = torch.cat(
        [torch.zeros(1, dtype=torch.long, device=device), change.nonzero().flatten() + 1]
    )
    return run_id, starts


def _blocks_csr(mask2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    num = mask2d.sum(dim=1, dtype=torch.int32)
    idx = torch.argsort(mask2d.to(torch.int8), dim=1, descending=True, stable=True).to(torch.int32)
    return num[None, None], idx[None, None]


def build_hf_block_mask(
    kind: torch.Tensor,
    block: torch.Tensor,
    device: torch.device | str | None = None,
    tile: int = FLEX_TILE,
    text_mode: str = "chunk_copies",
    use_flex: bool = True,
):
    """Build tile-classified FlexAttention ``BlockMask`` (or boolean dense mask fallback)."""
    dev = torch.device(device) if device is not None else kind.device
    k = kind.view(-1).to(device=dev, dtype=torch.long)
    b = block.view(-1).to(device=dev, dtype=torch.long)

    if (not use_flex) or (_FlexBlockMask is None) or (dev.type != "cuda"):
        return build_hf_dense_mask(k, b, text_mode=text_mode)

    n = int(k.shape[0])
    n_tiles = (n + tile - 1) // tile
    padded = n_tiles * tile
    if padded != n:
        pad_n = padded - n
        k = torch.cat([k, torch.full((pad_n,), HF_TEXT, dtype=torch.long, device=dev)])
        b = torch.cat([b, torch.full((pad_n,), PAD_BLOCK, dtype=torch.long, device=dev)])

    run_id, starts = _feature_runs(k, b, dev)
    n_runs = int(starts.shape[0])
    table = hf_allow(
        k[starts].view(n_runs, 1),
        b[starts].view(n_runs, 1),
        k[starts].view(1, n_runs),
        b[starts].view(1, n_runs),
        text_mode=text_mode,
    )
    psum = torch.zeros(n_runs + 1, n_runs + 1, dtype=torch.int64, device=dev)
    psum[1:, 1:] = table.to(torch.int64).cumsum(0).cumsum(1)

    lo = run_id.view(n_tiles, tile)[:, 0]
    hi = run_id.view(n_tiles, tile)[:, -1]
    q_lo, q_hi = lo.view(n_tiles, 1), hi.view(n_tiles, 1)
    kv_lo, kv_hi = lo.view(1, n_tiles), hi.view(1, n_tiles)

    rect = psum[q_hi + 1, kv_hi + 1] - psum[q_lo, kv_hi + 1] - psum[q_hi + 1, kv_lo] + psum[q_lo, kv_lo]
    area = (q_hi - q_lo + 1) * (kv_hi - kv_lo + 1)
    full_tiles = rect == area
    partial_tiles = (rect > 0) & ~full_tiles

    kv_num, kv_idx = _blocks_csr(partial_tiles)
    full_num, full_idx = _blocks_csr(full_tiles)

    def mask_mod(batch_idx, head_idx, q_idx, kv_idx_):
        return hf_allow(k[q_idx], b[q_idx], k[kv_idx_], b[kv_idx_], text_mode=text_mode)

    return _FlexBlockMask.from_kv_blocks(
        kv_num,
        kv_idx,
        full_num,
        full_idx,
        BLOCK_SIZE=tile,
        mask_mod=mask_mod,
        seq_lengths=(padded, padded),
    )


def build_hf_example(
    latent_in: torch.Tensor,
    sigma_chunk: torch.Tensor,
    prompt_embeds: torch.Tensor,
    *,
    num_frame_per_block: int = 5,
    patch_size: tuple[int, int, int] = (1, 2, 2),
    text_mode: str = "chunk_copies",
    text_sigma: str | float = "chunk",
    text_token_tags: torch.Tensor | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.bfloat16,
    build_mask: bool = False,
    use_flex_mask: bool = False,
) -> dict[str, Any]:
    """Pack one Hybrid Forcing video example ready for ``LastKVH3Model.forward_hybrid_forcing``."""
    if latent_in.ndim != 4:
        raise ValueError(f"latent_in must be (F, C, H, W), got {tuple(latent_in.shape)}")
    num_frames, _c, lh, lw = (int(x) for x in latent_in.shape)
    nfpb = int(num_frame_per_block)
    if num_frames % nfpb != 0:
        raise ValueError(f"num_frames={num_frames} not divisible by num_frame_per_block={nfpb}")
    num_chunks = num_frames // nfpb

    sigma_c = sigma_chunk.detach().to(torch.float32).view(-1)
    if int(sigma_c.shape[0]) != num_chunks:
        raise ValueError(f"sigma_chunk len {sigma_c.shape[0]} != num_chunks {num_chunks}")

    if prompt_embeds.ndim != 2:
        raise ValueError(f"prompt_embeds must be (L, D), got {tuple(prompt_embeds.shape)}")
    text_len = int(prompt_embeds.shape[0])

    if text_mode == "chunk_copies":
        n_copies = num_chunks
    elif text_mode == "shared":
        n_copies = 1
        if text_sigma == "chunk":
            raise ValueError("text_sigma='chunk' is incompatible with text_mode='shared'")
    else:
        raise ValueError(f"Unknown text_mode: {text_mode!r}")

    dev = torch.device(device) if device is not None else latent_in.device

    base = h3_base_layout(
        num_frames=num_frames,
        latent_height=lh,
        latent_width=lw,
        text_len=text_len,
        patch_size=patch_size,
        text_token_tags=text_token_tags,
    )
    rows_per_chunk = nfpb * base["rows_per_frame"]
    n_text_rows = n_copies * text_len
    n_video_rows = num_chunks * rows_per_chunk
    seq_len = n_text_rows + n_video_rows

    text_kind = torch.full((n_text_rows,), HF_TEXT, dtype=torch.long)
    text_block = torch.arange(n_copies, dtype=torch.long).repeat_interleave(text_len)
    vid_kind = torch.full((n_video_rows,), HF_VIDEO, dtype=torch.long)
    vid_block = torch.arange(num_chunks, dtype=torch.long).repeat_interleave(rows_per_chunk)
    kind = torch.cat([text_kind, vid_kind], dim=0)
    block = torch.cat([text_block, vid_block], dim=0)

    position_ids = torch.cat([base["text_pos"].repeat(n_copies, 1), base["video_pos"]], dim=0)
    token_tags = torch.cat([base["text_tags"].repeat(n_copies), base["video_tags"]], dim=0)

    sigma_c_cpu = sigma_c.cpu()
    if text_sigma == "chunk":
        sigma_text = sigma_c_cpu.repeat_interleave(text_len)
    else:
        ts_val = float(text_sigma)
        if not (0.0 <= ts_val < 1.0):
            raise ValueError(f"numeric text_sigma must be in [0, 1), got {text_sigma!r}")
        sigma_text = torch.full((n_text_rows,), ts_val, dtype=torch.float32)
    sigma_vid = sigma_c_cpu.repeat_interleave(rows_per_chunk)
    sigma_row = torch.cat([sigma_text, sigma_vid], dim=0)
    t_row = (1.0 - sigma_row).to(torch.float32)
    timestep, timestep_indices = torch.unique(t_row, sorted=True, return_inverse=True)

    hidden_states = (
        patchify_video_latents(latent_in.permute(1, 0, 2, 3).unsqueeze(0), patch_size)
        .unsqueeze(0)
        .to(device=dev, dtype=dtype)
    )
    encoder_hidden_states = prompt_embeds.unsqueeze(0).to(device=dev, dtype=dtype)

    text_indices = torch.arange(0, n_text_rows, device=dev, dtype=torch.long)
    video_indices = torch.arange(n_text_rows, seq_len, device=dev, dtype=torch.long)

    attn_mask = (
        build_hf_block_mask(kind, block, device=dev, text_mode=text_mode, use_flex=use_flex_mask)
        if build_mask
        else None
    )

    kwargs = dict(
        hidden_states=hidden_states,
        encoder_hidden_states=encoder_hidden_states,
        timestep=timestep.to(dev),
        timestep_indices=timestep_indices.to(dev),
        token_tags=token_tags.to(dev),
        position_ids=position_ids.to(dev),
        video_indices=video_indices,
        text_indices=text_indices,
        attn_mask=attn_mask,
        text_copies=n_copies,
    )
    return dict(
        kwargs=kwargs,
        kind=kind,
        block=block,
        rows_per_chunk=rows_per_chunk,
        rows_per_frame=base["rows_per_frame"],
        num_chunks=num_chunks,
        text_len=text_len,
        text_copies=n_copies,
        seq_len=seq_len,
        n_video_rows=n_video_rows,
    )


# ── Flow-Matching Scheduler ──────────────────────────────────────────────────


class H3FlowMatchScheduler:
    """Shift-warped Flow-Matching scheduler with data-ward velocity target ``v = x0 - noise``."""

    def __init__(self, num_train_timesteps: int = 1000, shift: float = 8.0):
        self.num_train_timesteps = int(num_train_timesteps)
        self.shift = float(shift)

        sigma_max = 1.0
        sigma_min = 0.003 / 1.002
        base = torch.linspace(sigma_max, sigma_min, self.num_train_timesteps, dtype=torch.float32)
        self.sigmas = self.shift * base / (1.0 + (self.shift - 1.0) * base)
        self.timesteps = self.sigmas * self.num_train_timesteps

    def _sigma_of(self, timestep: torch.Tensor) -> torch.Tensor:
        self.sigmas = self.sigmas.to(timestep.device)
        self.timesteps = self.timesteps.to(timestep.device)
        if timestep.dtype in (torch.int32, torch.int64):
            return self.sigmas[timestep]
        timestep_id = torch.argmin(
            (self.timesteps.unsqueeze(0) - timestep.flatten().unsqueeze(1)).abs(), dim=1
        )
        return self.sigmas[timestep_id].reshape(timestep.shape)

    def add_noise(self, x0: torch.Tensor, noise: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        """Return ``sigma * noise + (1 - sigma) * x0``."""
        if x0.shape != noise.shape:
            raise ValueError(f"x0 shape {tuple(x0.shape)} != noise shape {tuple(noise.shape)}")
        if timestep.ndim == 2:
            timestep = timestep.flatten(0, 1)
        sigma = self._sigma_of(timestep).to(x0.device, x0.dtype)
        sigma = sigma.reshape(sigma.shape + (1,) * (x0.ndim - sigma.ndim))
        return (sigma * noise + (1.0 - sigma) * x0).type_as(noise)

    def training_target(
        self,
        x0: torch.Tensor,
        noise: torch.Tensor,
        timestep: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Data-ward Flow-Matching velocity target ``v = x0 - noise`` (``x0 = x_t + sigma * v``)."""
        return x0 - noise

    def training_weight(self, timestep: torch.Tensor) -> torch.Tensor:
        return torch.ones_like(timestep, dtype=torch.float32)


# ── Explicit-Group Differentiable Ulysses Context Parallelism ────────────────


@dataclass
class ChunkCPConfig:
    """Explicit-group per-chunk Ulysses CP metadata surviving activation checkpointing."""

    rows: int
    cp_size: int = 1
    group: Any = None
    head_offset: int = 0


class _AllToAllSingle(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, group: Any) -> torch.Tensor:
        ctx.group = group
        x_c = x.contiguous()
        out = torch.empty_like(x_c)
        dist.all_to_all_single(out, x_c, group=group)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        g_c = grad_out.contiguous()
        grad_in = torch.empty_like(g_c)
        dist.all_to_all_single(grad_in, g_c, group=ctx.group)
        return grad_in, None


def pad_rows(x: torch.Tensor, pad_to: int, dim: int) -> torch.Tensor:
    """Zero-pad ``dim`` up to ``pad_to``."""
    cur = x.size(dim)
    if cur == pad_to:
        return x
    if cur > pad_to:
        raise ValueError(f"pad_rows: size {cur} exceeds pad_to {pad_to}")
    pad_shape = list(x.shape)
    pad_shape[dim] = pad_to - cur
    return torch.cat([x, x.new_zeros(pad_shape)], dim=dim)


def local_rows(x: torch.Tensor, dim: int, process_group: Any, cp_size: int | None = None) -> torch.Tensor:
    """Slice this CP rank's contiguous chunk along ``dim``."""
    cp = dist.get_world_size(process_group) if cp_size is None else int(cp_size)
    n = x.size(dim)
    if n % cp != 0:
        raise ValueError(f"local_rows: length {n} not divisible by cp_size {cp}")
    stride = n // cp
    rank = dist.get_rank(process_group)
    return x.narrow(dim, rank * stride, stride).contiguous()


def gather_rows(x: torch.Tensor, dim: int, length: int = -1, *, process_group: Any) -> torch.Tensor:
    """Differentiable rank-order gather along ``dim`` via dual ``all_to_all_single``."""
    cp = dist.get_world_size(process_group)
    x_rep = x.contiguous().unsqueeze(0).expand(cp, *x.shape).contiguous()
    gathered = _AllToAllSingle.apply(x_rep, process_group)
    full = torch.cat(list(gathered.unbind(0)), dim=dim)
    if length != -1:
        full = full.narrow(dim, 0, length)
    return full


def seq_to_heads_a2a(x: torch.Tensor, process_group: Any, cp_size: int | None = None) -> torch.Tensor:
    """``[B, local_S, H, D] -> [B, full_S, H/cp, D]`` via one differentiable ``all_to_all_single``."""
    if process_group is None:
        raise ValueError("seq_to_heads_a2a requires an explicit process_group")
    cp = dist.get_world_size(process_group)
    if cp_size is not None and int(cp_size) != cp:
        raise ValueError(f"cp_size {cp_size} != process_group size {cp}")
    b, s_local, h, d = x.shape
    if h % cp != 0:
        raise ValueError(f"num_heads {h} not divisible by cp_size {cp}")
    h_local = h // cp
    send = x.reshape(b, s_local, cp, h_local, d).permute(2, 0, 1, 3, 4).contiguous()
    recv = _AllToAllSingle.apply(send, process_group)
    return recv.permute(1, 0, 2, 3, 4).reshape(b, cp * s_local, h_local, d).contiguous()


def heads_to_seq_a2a(x: torch.Tensor, process_group: Any) -> torch.Tensor:
    """``[B, full_S, H/cp, D] -> [B, local_S, H, D]`` (inverse of :func:`seq_to_heads_a2a`)."""
    if process_group is None:
        raise ValueError("heads_to_seq_a2a requires an explicit process_group")
    cp = dist.get_world_size(process_group)
    b, s_full, h_local, d = x.shape
    if s_full % cp != 0:
        raise ValueError(f"seq_len {s_full} not divisible by cp_size {cp}")
    s_local = s_full // cp
    send = x.reshape(b, cp, s_local, h_local, d).permute(1, 0, 2, 3, 4).contiguous()
    recv = _AllToAllSingle.apply(send, process_group)
    return recv.permute(1, 2, 0, 3, 4).reshape(b, s_local, cp * h_local, d).contiguous()


# ── V-Scale Calibration & JSON I/O ───────────────────────────────────────────


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_v_scale_calibration(
    path: str,
    expected_sha256: str | None = None,
    *,
    num_layers: int,
    num_heads: int,
    field: str = "log_scale",
) -> torch.Tensor:
    """Load and optionally SHA256-verify a per-(layer, head) V-scale calibration JSON."""
    if not path or not os.path.isfile(path):
        raise FileNotFoundError(f"V-scale calibration file not found: {path!r}")
    if expected_sha256 is not None:
        actual = _sha256_file(path)
        if actual.lower() != str(expected_sha256).lower():
            raise ValueError(f"Calibration SHA256 mismatch for {path}: expected {expected_sha256}, got {actual}")
    with open(path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    if field not in payload:
        raise KeyError(f"Field {field!r} missing from calibration JSON {path}")
    t = torch.tensor(payload[field], dtype=torch.float64)
    if t.shape != (int(num_layers), int(num_heads)):
        raise ValueError(f"Calibration {field!r} shape {tuple(t.shape)} != {(int(num_layers), int(num_heads))}")
    if not torch.isfinite(t).all():
        raise ValueError(f"Calibration {field!r} contains non-finite values")
    return t


def save_v_scale_calibration(result: dict[str, Any], output_path: str) -> str:
    """Write V-scale calibration JSON and return its SHA256 hex digest."""
    out_dir = os.path.dirname(os.path.abspath(output_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    payload = {
        "log_scale": result["log_scale"].detach().cpu().to(torch.float64).tolist(),
        "rms": result["rms"].detach().cpu().to(torch.float64).tolist(),
        "history_source": int(result["history_source"]),
        "num_clips": int(result["num_clips"]),
        "total_video_rows": int(result["total_video_rows"]),
    }
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    return _sha256_file(output_path)


def _load_calibration_clip(item: Any, in_channels: int) -> tuple[torch.Tensor, torch.Tensor]:
    if isinstance(item, str):
        from safetensors.torch import load_file

        sd = load_file(item)
        lat = sd.get("latent", sd.get("latents"))
        if lat is None:
            raise KeyError(f"Neither 'latent' nor 'latents' found in {item}")
        if lat.ndim == 4 and lat.shape[0] == in_channels and lat.shape[1] != in_channels:
            lat = lat.permute(1, 0, 2, 3).contiguous()
        pe = sd["prompt_embeds"]
        if pe.ndim == 3 and pe.shape[0] == 1:
            pe = pe.squeeze(0)
        return lat, pe
    lat, pe = item
    if pe.ndim == 3 and pe.shape[0] == 1:
        pe = pe.squeeze(0)
    return lat, pe


@torch.no_grad()
def calibrate_h3_v_scale(
    fullkv_model: Any,
    clips: Sequence[Any],
    *,
    num_frame_per_block: int = 5,
    num_clean_chunks: int = 2,
    clean_t: float = 0.999,
    shift: float = 8.0,
    min_step: int = 20,
    max_step: int = 980,
    seed_offset: int = 1000,
    history_source: int | None = None,
) -> dict[str, Any]:
    """Calibrate per-(layer, head) ``log_scale = log(RMS[L, h] / RMS[source, h])`` on a Full-KV H3 model."""
    if getattr(fullkv_model, "is_akv", False):
        raise ValueError("calibrate_h3_v_scale requires a Full-KV base model (is_akv=False).")
    if len(clips) == 0:
        raise ValueError("clips must be non-empty")

    was_training = fullkv_model.training
    fullkv_model.eval()

    first_param = next(fullkv_model.parameters())
    device = first_param.device
    dtype = fullkv_model.transformer_blocks[0].attn.to_q.weight.dtype
    num_layers = len(fullkv_model.transformer_blocks)
    num_heads = int(fullkv_model.transformer_blocks[0].attn.heads)
    head_dim = int(fullkv_model.transformer_blocks[0].attn.head_dim)
    patch_size = tuple(fullkv_model.config["patch_size"])
    in_channels = int(fullkv_model.config["in_channels"])
    src = (num_layers - 1) if history_source is None else int(history_source)

    sched = H3FlowMatchScheduler(num_train_timesteps=1000, shift=shift)
    sigmas = sched.sigmas.to(device)
    cond_sig = condition_sigma(clean_t)

    sq_sum = torch.zeros((num_layers, num_heads), dtype=torch.float64, device=device)
    total_video_rows = 0
    active_vid_idx: list[torch.Tensor | None] = [None]

    hooks = []
    for layer_idx, blk in enumerate(fullkv_model.transformer_blocks):
        def _make_hook(l_idx: int):
            def _hook(_mod, _inp, out):
                vid_idx = active_vid_idx[0]
                v = out.index_select(1, vid_idx).unflatten(-1, (num_heads, head_dim)).to(torch.float64)
                sq_sum[l_idx] += (v * v).sum(dim=(0, 1, 3))
            return _hook

        hooks.append(blk.attn.to_v.register_forward_hook(_make_hook(layer_idx)))

    try:
        for idx, clip in enumerate(clips):
            x0, prompt_embeds = _load_calibration_clip(clip, in_channels=in_channels)
            x0 = x0.to(device=device, dtype=torch.float32)
            num_frames = int(x0.shape[0])
            if num_frames % num_frame_per_block != 0:
                raise ValueError(f"Clip {idx} num_frames={num_frames} not divisible by {num_frame_per_block}")
            num_chunks = num_frames // num_frame_per_block
            if num_clean_chunks >= num_chunks:
                raise ValueError(f"num_clean_chunks={num_clean_chunks} must be < num_chunks={num_chunks}")

            gen = torch.Generator(device=device).manual_seed(int(seed_offset) + idx)
            t_chunks = torch.randint(min_step, max_step, (num_chunks,), generator=gen, device=device)
            t_frames = t_chunks.repeat_interleave(num_frame_per_block)
            noise = torch.randn(x0.shape, dtype=torch.float32, device=device, generator=gen)
            clean_idx = torch.randperm(num_chunks, generator=gen, device=device)[:num_clean_chunks]
            clean_mask = torch.zeros(num_chunks, dtype=torch.bool, device=device)
            if int(clean_idx.numel()) > 0:
                clean_mask[clean_idx] = True

            noisy_all = sched.add_noise(x0, noise, t_frames)
            cond_all = condition_latent(x0, noise, clean_t)
            frame_clean = clean_mask.repeat_interleave(num_frame_per_block).view(num_frames, 1, 1, 1)
            latent_in = torch.where(frame_clean, cond_all, noisy_all)

            sigma_chunk = sigmas[t_chunks].clone()
            sigma_chunk[clean_mask] = cond_sig

            ex = build_hf_example(
                latent_in=latent_in,
                sigma_chunk=sigma_chunk,
                prompt_embeds=prompt_embeds.to(device=device),
                num_frame_per_block=num_frame_per_block,
                patch_size=patch_size,
                text_mode="chunk_copies",
                text_sigma="chunk",
                device=device,
                dtype=dtype,
                build_mask=True,
                use_flex_mask=False,
            )
            active_vid_idx[0] = ex["kwargs"]["video_indices"]
            fullkv_model.forward_hybrid_forcing(**ex["kwargs"], return_dict=True)
            total_video_rows += int(ex["n_video_rows"])
    finally:
        for h in hooks:
            h.remove()
        if was_training:
            fullkv_model.train()

    rms = torch.sqrt(sq_sum / max(1, total_video_rows * head_dim)).clamp_min(1e-12)
    log_scale = torch.log(rms / rms[src : src + 1])
    log_scale[src].zero_()
    return {
        "log_scale": log_scale.cpu(),
        "rms": rms.cpu(),
        "history_source": src,
        "num_clips": len(clips),
        "total_video_rows": total_video_rows,
    }


# ── Hybrid Forcing Trainer & FSDP2 Streaming Loader ──────────────────────────


@dataclass
class H3HybridForcingConfig:
    """Hyperparameters for Hybrid Forcing autoregressive video DiT training."""

    num_train_timesteps: int = 1000
    timestep_shift: float = 8.0
    min_step: int = 20
    max_step: int = 980
    num_frame_per_block: int = 5
    clean_mode: str = "random"  # "random" | "prefix"
    num_clean_chunks: int = 2
    text_mode: str = "chunk_copies"  # "chunk_copies" | "shared"
    text_sigma: str | float = "chunk"
    clean_t: float = 0.999
    clean_t_min: float | None = None
    uniform_timestep: bool = False

    def __post_init__(self) -> None:
        if self.clean_mode not in ("random", "prefix"):
            raise ValueError(f"clean_mode must be 'random' or 'prefix', got {self.clean_mode!r}")
        if self.text_mode not in ("chunk_copies", "shared"):
            raise ValueError(f"text_mode must be 'chunk_copies' or 'shared', got {self.text_mode!r}")
        if self.text_mode == "shared" and self.text_sigma == "chunk":
            raise ValueError("text_sigma='chunk' requires text_mode='chunk_copies'")
        if not (0.0 < float(self.clean_t) <= 1.0):
            raise ValueError(f"clean_t must be in (0, 1], got {self.clean_t!r}")
        if self.clean_t_min is not None and not (0.0 < float(self.clean_t_min) <= float(self.clean_t)):
            raise ValueError(f"clean_t_min={self.clean_t_min} must be in (0, clean_t={self.clean_t}]")
        if not (0 <= int(self.min_step) < int(self.max_step) <= int(self.num_train_timesteps)):
            raise ValueError(
                f"Invalid timestep range [{self.min_step}, {self.max_step}) for {self.num_train_timesteps}"
            )


class LastKVH3HybridForcingTrainer:
    """Authentic Hybrid Forcing trainer for both ``LastKV-H3`` (1-KV) and Full-KV (50L) baselines."""

    def __init__(
        self,
        model: Any,
        config: H3HybridForcingConfig | None = None,
        *,
        cp_group: Any = None,
        use_flex_mask: bool = False,
    ):
        self.model = model
        self.config = config if config is not None else H3HybridForcingConfig()
        self.cp_group = cp_group
        self.use_flex_mask = bool(use_flex_mask)
        self.scheduler = H3FlowMatchScheduler(
            num_train_timesteps=self.config.num_train_timesteps,
            shift=self.config.timestep_shift,
        )

    def _sample_timesteps(
        self,
        num_frames: int,
        gen: torch.Generator,
        device: torch.device,
    ) -> torch.Tensor:
        cfg = self.config
        nfpb = int(cfg.num_frame_per_block)
        num_chunks = num_frames // nfpb
        if cfg.uniform_timestep:
            t_val = torch.randint(cfg.min_step, cfg.max_step, (1,), generator=gen, device=device)
            return t_val.expand(num_frames)
        t_chunks = torch.randint(cfg.min_step, cfg.max_step, (num_chunks,), generator=gen, device=device)
        return t_chunks.repeat_interleave(nfpb)

    def compute_loss(
        self,
        clean_latents: torch.Tensor,
        prompt_embeds: torch.Tensor | Sequence[torch.Tensor],
        *,
        clip_seeds: Sequence[int] | None = None,
        text_token_tags: Sequence[torch.Tensor | None] | None = None,
        loss_scale: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Compute Hybrid Forcing velocity MSE strictly over noisy target chunks.

        Args:
            clean_latents: ``(B, F, C, H, W)`` clean video latents.
            prompt_embeds: ``(B, L, D_text)`` tensor or length-``B`` sequence of ``(L_b, D_text)``.
            clip_seeds: Optional per-sample RNG seeds for deterministic noise & clean-chunk draws.
            text_token_tags: Optional per-sample text token tag tensors.
            loss_scale: Optional per-sample validity weights ``(B,)`` for distributed loss averaging.
        """
        if clean_latents.ndim != 5:
            raise ValueError(f"clean_latents must be (B, F, C, H, W), got {tuple(clean_latents.shape)}")
        cfg = self.config
        batch_size, num_frames = int(clean_latents.shape[0]), int(clean_latents.shape[1])
        nfpb = int(cfg.num_frame_per_block)
        if num_frames % nfpb != 0:
            raise ValueError(f"num_frames={num_frames} not divisible by num_frame_per_block={nfpb}")
        num_chunks = num_frames // nfpb
        if cfg.clean_mode == "random" and cfg.num_clean_chunks >= num_chunks:
            raise ValueError(
                f"num_clean_chunks={cfg.num_clean_chunks} must be < num_chunks={num_chunks}"
            )

        device = clean_latents.device
        model_dtype = self.model.transformer_blocks[0].attn.to_q.weight.dtype
        patch_size = tuple(self.model.config["patch_size"])
        sigmas_tbl = self.scheduler.sigmas.to(device)
        build_mask = not bool(getattr(self.model, "is_akv", False))

        per_sample_losses: list[torch.Tensor] = []
        clean_masks: list[torch.Tensor] = []
        sigma_chunks_out: list[torch.Tensor] = []
        x0_preds: list[torch.Tensor] = []

        for b in range(batch_size):
            gen = torch.Generator(device=device)
            if clip_seeds is not None:
                gen.manual_seed(int(clip_seeds[b]))
            else:
                gen.manual_seed(int(torch.randint(0, 2**31 - 1, (1,)).item()))

            t_frame = self._sample_timesteps(num_frames, gen=gen, device=device)
            x0 = clean_latents[b].to(torch.float32)
            noise = torch.randn(x0.shape, dtype=torch.float32, device=device, generator=gen)

            if cfg.clean_mode == "random":
                clean_idx = torch.randperm(num_chunks, generator=gen, device=device)[: cfg.num_clean_chunks]
            else:
                cut = int(torch.randint(0, num_chunks, (1,), generator=gen, device=device).item())
                clean_idx = torch.arange(cut, device=device)

            if cfg.clean_t_min is not None:
                u = float(torch.rand((), generator=gen, device=device).item())
                ct = float(cfg.clean_t_min) + u * (float(cfg.clean_t) - float(cfg.clean_t_min))
            else:
                ct = float(cfg.clean_t)

            clean_chunk_mask = torch.zeros(num_chunks, dtype=torch.bool, device=device)
            if int(clean_idx.numel()) > 0:
                clean_chunk_mask[clean_idx] = True
            noisy_chunk_mask = ~clean_chunk_mask

            noisy_all = self.scheduler.add_noise(x0, noise, t_frame)
            cond_all = condition_latent(x0, noise, ct)
            target = self.scheduler.training_target(x0, noise, t_frame)

            frame_clean = clean_chunk_mask.repeat_interleave(nfpb).view(num_frames, 1, 1, 1)
            latent_in = torch.where(frame_clean, cond_all, noisy_all)

            t_chunk = t_frame.reshape(num_chunks, nfpb)[:, 0]
            sigma_chunk = sigmas_tbl[t_chunk].clone()
            sigma_chunk[clean_chunk_mask] = condition_sigma(ct)

            pe_b = prompt_embeds[b] if isinstance(prompt_embeds, torch.Tensor) else prompt_embeds[b]
            tags_b = None if text_token_tags is None else text_token_tags[b]

            ex = build_hf_example(
                latent_in=latent_in,
                sigma_chunk=sigma_chunk,
                prompt_embeds=pe_b,
                num_frame_per_block=nfpb,
                patch_size=patch_size,
                text_mode=cfg.text_mode,
                text_sigma=cfg.text_sigma,
                text_token_tags=tags_b,
                device=device,
                dtype=model_dtype,
                build_mask=build_mask,
                use_flex_mask=self.use_flex_mask,
            )

            out = self.model.forward_hybrid_forcing(
                **ex["kwargs"],
                cp_group=self.cp_group,
                return_dict=True,
            )
            pred = out.sample.to(torch.float32)
            target_rows = patchify_video_latents(
                target.permute(1, 0, 2, 3).unsqueeze(0), patch_size
            ).unsqueeze(0)

            rpc = ex["rows_per_chunk"]
            noisy_row_mask = noisy_chunk_mask.repeat_interleave(rpc)
            noisy_frame_ts = t_frame[noisy_chunk_mask.repeat_interleave(nfpb)]
            weight = self.scheduler.training_weight(noisy_frame_ts).mean()
            loss_b = weight * F.mse_loss(
                pred[:, noisy_row_mask], target_rows[:, noisy_row_mask], reduction="mean"
            )

            per_sample_losses.append(loss_b)
            clean_masks.append(clean_chunk_mask.detach())
            sigma_chunks_out.append(sigma_chunk.detach())

            with torch.no_grad():
                rpf = ex["rows_per_frame"]
                sigma_row = sigma_chunk.repeat_interleave(nfpb).repeat_interleave(rpf).view(1, -1, 1)
                xt_rows = patchify_video_latents(
                    latent_in.permute(1, 0, 2, 3).unsqueeze(0), patch_size
                ).unsqueeze(0)
                x0_pred_rows = xt_rows + sigma_row * pred
                x0_preds.append(
                    unpatchify_video_latents(
                        x0_pred_rows[0], patch_size, num_frames, x0.shape[-2], x0.shape[-1]
                    )[0].permute(1, 0, 2, 3)
                )

        loss_vec = torch.stack(per_sample_losses)
        if loss_scale is None:
            loss_scale_t = torch.ones((batch_size,), dtype=torch.float32, device=device)
        else:
            loss_scale_t = loss_scale.to(device=device, dtype=torch.float32).view(-1)

        local_sum = (loss_vec * loss_scale_t).sum()
        local_count = loss_scale_t.sum()
        if dist.is_available() and dist.is_initialized():
            world = dist.get_world_size()
            global_count = local_count.detach().clone()
            dist.all_reduce(global_count, op=dist.ReduceOp.SUM)
            if float(global_count.item()) <= 0.0:
                raise RuntimeError("Global real-sample count is 0")
            loss = local_sum * (float(world) / global_count)
        else:
            loss = local_sum / local_count.clamp_min(1.0)

        return {
            "loss": loss,
            "per_sample_loss": loss_vec.detach(),
            "clean_chunk_masks": torch.stack(clean_masks),
            "sigma_chunks": torch.stack(sigma_chunks_out),
            "x0_pred": torch.stack(x0_preds),
        }

    @torch.no_grad()
    def validation_loss(
        self,
        clean_latents: torch.Tensor,
        prompt_embeds: torch.Tensor | Sequence[torch.Tensor],
        *,
        eval_timesteps: Sequence[int] = (50, 150, 250, 400, 600, 800),
        seed: int = 42,
    ) -> dict[str, Any]:
        """Deterministic held-out Hybrid Forcing validation across a fixed timestep grid."""
        was_training = self.model.training
        self.model.eval()
        cfg = self.config
        nfpb = int(cfg.num_frame_per_block)
        batch_size, num_frames = int(clean_latents.shape[0]), int(clean_latents.shape[1])
        num_chunks = num_frames // nfpb
        device = clean_latents.device
        model_dtype = self.model.transformer_blocks[0].attn.to_q.weight.dtype
        patch_size = tuple(self.model.config["patch_size"])
        sigmas_tbl = self.scheduler.sigmas.to(device)
        build_mask = not bool(getattr(self.model, "is_akv", False))
        cond_sig = condition_sigma(cfg.clean_t)

        per_t: dict[int, float] = {}
        try:
            for t_idx in eval_timesteps:
                losses_t: list[float] = []
                for b in range(batch_size):
                    gen = torch.Generator(device=device).manual_seed(int(seed) + b * 1009 + int(t_idx))
                    x0 = clean_latents[b].to(torch.float32)
                    noise = torch.randn(x0.shape, dtype=torch.float32, device=device, generator=gen)
                    t_frame = torch.full((num_frames,), int(t_idx), dtype=torch.long, device=device)

                    n_clean = min(int(cfg.num_clean_chunks), max(0, num_chunks - 1))
                    clean_mask = torch.zeros(num_chunks, dtype=torch.bool, device=device)
                    if n_clean > 0:
                        clean_mask[:n_clean] = True
                    noisy_mask = ~clean_mask

                    noisy_all = self.scheduler.add_noise(x0, noise, t_frame)
                    cond_all = condition_latent(x0, noise, cfg.clean_t)
                    target = self.scheduler.training_target(x0, noise, t_frame)
                    frame_clean = clean_mask.repeat_interleave(nfpb).view(num_frames, 1, 1, 1)
                    latent_in = torch.where(frame_clean, cond_all, noisy_all)

                    sigma_chunk = sigmas_tbl[t_frame.reshape(num_chunks, nfpb)[:, 0]].clone()
                    sigma_chunk[clean_mask] = cond_sig

                    pe_b = prompt_embeds[b] if isinstance(prompt_embeds, torch.Tensor) else prompt_embeds[b]
                    ex = build_hf_example(
                        latent_in=latent_in,
                        sigma_chunk=sigma_chunk,
                        prompt_embeds=pe_b,
                        num_frame_per_block=nfpb,
                        patch_size=patch_size,
                        text_mode=cfg.text_mode,
                        text_sigma=cfg.text_sigma,
                        device=device,
                        dtype=model_dtype,
                        build_mask=build_mask,
                        use_flex_mask=self.use_flex_mask,
                    )
                    out = self.model.forward_hybrid_forcing(**ex["kwargs"], cp_group=self.cp_group, return_dict=True)
                    pred = out.sample.to(torch.float32)
                    target_rows = patchify_video_latents(
                        target.permute(1, 0, 2, 3).unsqueeze(0), patch_size
                    ).unsqueeze(0)
                    noisy_row_mask = noisy_mask.repeat_interleave(ex["rows_per_chunk"])
                    loss_b = F.mse_loss(pred[:, noisy_row_mask], target_rows[:, noisy_row_mask], reduction="mean")
                    losses_t.append(float(loss_b.item()))
                per_t[int(t_idx)] = sum(losses_t) / max(1, len(losses_t))
        finally:
            if was_training:
                self.model.train()

        mean_loss = sum(per_t.values()) / max(1, len(per_t))
        return {"mean_loss": mean_loss, "per_timestep_loss": per_t}


@torch.no_grad()
def materialize_h3_fsdp2_weights(
    model: nn.Module,
    pretrained_dir: str,
    device: torch.device | str,
    *,
    v_scale_calib: torch.Tensor | None = None,
    alpha_init_logit: float | None = None,
) -> None:
    """Stream safetensors shards from rank 0 into materialized/FSDP2 parameters (~1 GiB host RAM)."""
    from safetensors.torch import load_file

    try:
        from torch.distributed.tensor import DTensor, distribute_tensor
    except Exception:  # pragma: no cover
        DTensor = None
        distribute_tensor = None

    dev = torch.device(device)
    rank = dist.get_rank() if (dist.is_available() and dist.is_initialized()) else 0

    weights_dir = pretrained_dir
    sub = os.path.join(pretrained_dir, "transformer")
    if os.path.isdir(sub) and any(f.endswith(".safetensors") for f in os.listdir(sub)):
        weights_dir = sub

    shards: list[str] = []
    for idx_name in ("diffusion_pytorch_model.safetensors.index.json", "model.safetensors.index.json"):
        ip = os.path.join(weights_dir, idx_name)
        if os.path.isfile(ip):
            with open(ip, "r", encoding="utf-8") as fh:
                shards = sorted(set(json.load(fh)["weight_map"].values()))
            break
    if not shards:
        shards = sorted(f for f in os.listdir(weights_dir) if f.endswith(".safetensors"))
    if not shards:
        raise FileNotFoundError(f"No safetensors shards found under {weights_dir}")

    named_params = dict(model.named_parameters())

    def _copy_param(param: nn.Parameter, full_gpu: torch.Tensor) -> None:
        if DTensor is not None and isinstance(param.data, DTensor):
            dt = distribute_tensor(full_gpu, param.device_mesh, param.placements)
            param._local_tensor.copy_(dt._local_tensor)
        else:
            param.data.copy_(full_gpu)

    loaded: set[str] = set()
    for sname in shards:
        part = load_file(os.path.join(weights_dir, sname), device="cpu") if rank == 0 else None
        keys = sorted(part.keys()) if rank == 0 else None
        if dist.is_available() and dist.is_initialized():
            obj = [keys]
            dist.broadcast_object_list(obj, src=0)
            keys = obj[0]
        for k in keys:
            if k not in named_params:
                continue
            p = named_params[k]
            if rank == 0:
                t_gpu = part.pop(k).to(device=dev, dtype=p.dtype).contiguous()
            else:
                t_gpu = torch.empty(tuple(p.shape), dtype=p.dtype, device=dev)
            if dist.is_available() and dist.is_initialized():
                dist.broadcast(t_gpu, src=0)
            _copy_param(p, t_gpu)
            loaded.add(k)
        del part

    if getattr(model, "is_akv", False):
        if v_scale_calib is not None:
            model.attach_v_scale(v_scale_calib)
        if alpha_init_logit is not None:
            for i in model.readers:
                key = f"transformer_blocks.{i}.attn.hist_prev_alpha_logit"
                if key in named_params and key not in loaded:
                    p = named_params[key]
                    _copy_param(p, torch.full(tuple(p.shape), float(alpha_init_logit), device=dev, dtype=p.dtype))

    if dist.is_available() and dist.is_initialized():
        dist.barrier()


# ── Autoregressive KV-Cached & Cache-Free Samplers ───────────────────────────


def hf_sigma_grid(steps: int, shift: float = 5.0) -> torch.Tensor:
    """Shift-warped inference sigma schedule."""
    steps = int(steps)
    shift = float(shift)
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    base = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float64)
    sigmas = shift * base / (1.0 + (shift - 1.0) * base)
    return sigmas.to(torch.float32)


def _step_update(
    x: torch.Tensor,
    v: torch.Tensor,
    sigma_now: float,
    sigma_next: float,
    eta: float,
    eta_gen: torch.Generator,
) -> torch.Tensor:
    """Euler step when ``eta == 0`` or ``sigma_next == 0``; stochastic re-noise when ``eta > 0``."""
    if eta == 0.0 or sigma_next == 0.0:
        return x + (sigma_now - sigma_next) * v
    x0 = x + sigma_now * v
    eps_hat = x0 - v
    z = torch.randn(x.shape, dtype=torch.float32, generator=eta_gen).to(x.device, x.dtype)
    return (1.0 - sigma_next) * x0 + sigma_next * (
        math.sqrt(1.0 - eta * eta) * eps_hat + eta * z
    )


def _prepare_step_inputs(
    chunk_latent: torch.Tensor,
    sigma_val: float,
    text_embeds: torch.Tensor | None,
    base_layout: dict[str, Any],
    chunk_idx: int,
    rows_per_chunk: int,
    patch_size: tuple[int, int, int],
    include_text: bool,
    text_sigma_val: float,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    video_states = (
        patchify_video_latents(chunk_latent.permute(1, 0, 2, 3).unsqueeze(0), patch_size)
        .unsqueeze(0)
        .to(device=device, dtype=dtype)
    )
    v_start = chunk_idx * rows_per_chunk
    v_end = v_start + rows_per_chunk
    v_pos = base_layout["video_pos"][v_start:v_end]
    v_tags = base_layout["video_tags"][v_start:v_end]

    if include_text and text_embeds is not None:
        n_text = int(text_embeds.shape[1])
        t_pos = base_layout["text_pos"]
        t_tags = base_layout["text_tags"]
        position_ids = torch.cat([t_pos, v_pos], dim=0).to(device)
        token_tags = torch.cat([t_tags, v_tags], dim=0).to(device=device, dtype=torch.long)
        text_indices = torch.arange(0, n_text, device=device, dtype=torch.long)
        video_indices = torch.arange(n_text, n_text + rows_per_chunk, device=device, dtype=torch.long)
        t_row = torch.cat(
            [
                torch.full((n_text,), 1.0 - float(text_sigma_val), dtype=torch.float32),
                torch.full((rows_per_chunk,), 1.0 - float(sigma_val), dtype=torch.float32),
            ]
        )
    else:
        position_ids = v_pos.to(device)
        token_tags = v_tags.to(device=device, dtype=torch.long)
        text_indices = None
        video_indices = torch.arange(0, rows_per_chunk, device=device, dtype=torch.long)
        t_row = torch.full((rows_per_chunk,), 1.0 - float(sigma_val), dtype=torch.float32)

    timestep, timestep_indices = torch.unique(t_row, sorted=True, return_inverse=True)
    return dict(
        video_states=video_states,
        text_embeds=text_embeds if include_text else None,
        timestep=timestep.to(device),
        timestep_indices=timestep_indices.to(device),
        token_tags=token_tags,
        position_ids=position_ids,
        video_indices=video_indices,
        text_indices=text_indices,
    )


@torch.no_grad()
def sample_kv(
    model: Any,
    prompt_embeds: torch.Tensor,
    *,
    num_frames: int = 35,
    latent_height: int = 30,
    latent_width: int = 52,
    in_channels: int = 24,
    num_frame_per_block: int = 5,
    patch_size: tuple[int, int, int] = (1, 2, 2),
    steps: int = 50,
    shift: float = 5.0,
    eta: float = 0.0,
    clean_t: float = 0.999,
    seed: int = 1234,
    text_mode: str = "chunk_copies",
    text_sigma: str | float = "chunk",
    text_token_tags: torch.Tensor | None = None,
    prefix: str = "self",
    gt_latents: torch.Tensor | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
    mode: str = "auto",
) -> torch.Tensor:
    """Autoregressive KV-cached Flow-Matching video sampler for Full-KV and LastKV-H3."""
    if not (0.0 <= float(eta) <= 1.0):
        raise ValueError(f"eta must be in [0, 1], got {eta!r}")
    nfpb = int(num_frame_per_block)
    if num_frames % nfpb != 0:
        raise ValueError(f"num_frames={num_frames} not divisible by num_frame_per_block={nfpb}")
    num_chunks = num_frames // nfpb
    if prefix == "gt" and gt_latents is None:
        raise ValueError("prefix='gt' requires gt_latents")
    if text_mode == "shared" and text_sigma == "chunk":
        raise ValueError("text_mode='shared' requires numeric text_sigma")

    dev = torch.device(device) if device is not None else next(model.parameters()).device
    run_dtype = model.transformer_blocks[0].attn.to_q.weight.dtype if dtype is None else dtype
    work_dtype = torch.float64 if run_dtype == torch.float64 else torch.float32

    g_init = torch.Generator(device="cpu").manual_seed(int(seed))
    g_eta = torch.Generator(device="cpu").manual_seed(int(seed) + 1_000_003)
    g_commit = torch.Generator(device="cpu").manual_seed(int(seed) + 3_000_003)

    init_noise = torch.randn(
        (num_frames, in_channels, latent_height, latent_width),
        dtype=torch.float32,
        generator=g_init,
    ).to(device=dev, dtype=work_dtype)
    sigmas = hf_sigma_grid(steps, shift)
    cond_sig = condition_sigma(clean_t)

    text_len = int(prompt_embeds.shape[0])
    base = h3_base_layout(
        num_frames=num_frames,
        latent_height=latent_height,
        latent_width=latent_width,
        text_len=text_len,
        patch_size=patch_size,
        text_token_tags=text_token_tags,
    )
    rows_per_chunk = nfpb * base["rows_per_frame"]
    text_embeds = model.encode_text(prompt_embeds.unsqueeze(0).to(device=dev, dtype=run_dtype))

    cache = None
    if text_mode == "shared":
        t_sig = float(text_sigma)
        t_row = torch.full((text_len,), 1.0 - t_sig, dtype=torch.float32)
        ts, tsi = torch.unique(t_row, sorted=True, return_inverse=True)
        empty_vid = torch.empty((1, 0, model.proj_in.in_features), device=dev, dtype=run_dtype)
        _, cache = model.forward_cached(
            video_states=empty_vid,
            text_embeds=text_embeds,
            timestep=ts.to(dev),
            timestep_indices=tsi.to(dev),
            token_tags=base["text_tags"].to(device=dev, dtype=torch.long),
            position_ids=base["text_pos"].to(dev),
            video_indices=torch.empty((0,), device=dev, dtype=torch.long),
            text_indices=torch.arange(0, text_len, device=dev, dtype=torch.long),
            kv_cache=None,
            keep_rows=torch.arange(0, text_len, device=dev, dtype=torch.long),
            mode=mode,
        )

    chunks_out: list[torch.Tensor] = []
    for k in range(num_chunks):
        f0, f1 = k * nfpb, (k + 1) * nfpb
        x = init_noise[f0:f1].clone()
        include_text = text_mode == "chunk_copies"

        for i in range(steps):
            s_now = float(sigmas[i].item())
            s_next = float(sigmas[i + 1].item())
            t_sig = s_now if text_sigma == "chunk" else float(text_sigma)
            step_in = _prepare_step_inputs(
                chunk_latent=x,
                sigma_val=s_now,
                text_embeds=text_embeds,
                base_layout=base,
                chunk_idx=k,
                rows_per_chunk=rows_per_chunk,
                patch_size=patch_size,
                include_text=include_text,
                text_sigma_val=t_sig,
                device=dev,
                dtype=run_dtype,
            )
            v_rows = model.forward_cached(**step_in, kv_cache=cache, keep_rows=None, mode=mode)
            v = unpatchify_video_latents(
                v_rows[0].to(work_dtype), patch_size, nfpb, latent_height, latent_width
            )[0].permute(1, 0, 2, 3)
            x = _step_update(x, v, s_now, s_next, float(eta), g_eta)

        chunks_out.append(x)

        if k < num_chunks - 1:
            src_chunk = gt_latents[f0:f1].to(device=dev, dtype=work_dtype) if prefix == "gt" else x
            eps_c = torch.randn(
                src_chunk.shape, dtype=torch.float32, generator=g_commit
            ).to(device=dev, dtype=work_dtype)
            x_cond = float(clean_t) * src_chunk + (1.0 - float(clean_t)) * eps_c
            t_sig_c = cond_sig if text_sigma == "chunk" else float(text_sigma)
            commit_in = _prepare_step_inputs(
                chunk_latent=x_cond,
                sigma_val=cond_sig,
                text_embeds=text_embeds,
                base_layout=base,
                chunk_idx=k,
                rows_per_chunk=rows_per_chunk,
                patch_size=patch_size,
                include_text=include_text,
                text_sigma_val=t_sig_c,
                device=dev,
                dtype=run_dtype,
            )
            _, kept = model.forward_cached(
                **commit_in,
                kv_cache=cache,
                keep_rows=commit_in["video_indices"],
                mode=mode,
            )
            cache = kept if cache is None else model.extend_cache(cache, kept, mode=mode)

    return torch.cat(chunks_out, dim=0)


@torch.no_grad()
def sample_naive(
    model: Any,
    prompt_embeds: torch.Tensor,
    *,
    num_frames: int = 35,
    latent_height: int = 30,
    latent_width: int = 52,
    in_channels: int = 24,
    num_frame_per_block: int = 5,
    patch_size: tuple[int, int, int] = (1, 2, 2),
    steps: int = 50,
    shift: float = 5.0,
    eta: float = 0.0,
    clean_t: float = 0.999,
    seed: int = 1234,
    text_mode: str = "chunk_copies",
    text_sigma: str | float = "chunk",
    text_token_tags: torch.Tensor | None = None,
    prefix: str = "self",
    gt_latents: torch.Tensor | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Cache-free reference sampler invoking ``model.forward_hybrid_forcing`` every step."""
    nfpb = int(num_frame_per_block)
    num_chunks = num_frames // nfpb
    dev = torch.device(device) if device is not None else next(model.parameters()).device
    run_dtype = model.transformer_blocks[0].attn.to_q.weight.dtype if dtype is None else dtype
    work_dtype = torch.float64 if run_dtype == torch.float64 else torch.float32
    build_mask = not bool(getattr(model, "is_akv", False))

    g_init = torch.Generator(device="cpu").manual_seed(int(seed))
    g_eta = torch.Generator(device="cpu").manual_seed(int(seed) + 1_000_003)
    g_commit = torch.Generator(device="cpu").manual_seed(int(seed) + 3_000_003)

    init_noise = torch.randn(
        (num_frames, in_channels, latent_height, latent_width),
        dtype=torch.float32,
        generator=g_init,
    ).to(device=dev, dtype=work_dtype)
    sigmas = hf_sigma_grid(steps, shift)
    cond_sig = condition_sigma(clean_t)

    committed: list[torch.Tensor] = []
    chunks_out: list[torch.Tensor] = []
    for k in range(num_chunks):
        f0, f1 = k * nfpb, (k + 1) * nfpb
        x = init_noise[f0:f1].clone()
        for i in range(steps):
            s_now = float(sigmas[i].item())
            s_next = float(sigmas[i + 1].item())
            lat_all = torch.cat(committed + [x], dim=0)
            sig_all = torch.tensor([cond_sig] * k + [s_now], dtype=torch.float32, device=dev)
            ex = build_hf_example(
                latent_in=lat_all,
                sigma_chunk=sig_all,
                prompt_embeds=prompt_embeds,
                num_frame_per_block=nfpb,
                patch_size=patch_size,
                text_mode=text_mode,
                text_sigma=text_sigma,
                text_token_tags=text_token_tags,
                device=dev,
                dtype=run_dtype,
                build_mask=build_mask,
                use_flex_mask=False,
            )
            out = model.forward_hybrid_forcing(**ex["kwargs"], return_dict=True)
            rpc = ex["rows_per_chunk"]
            v_rows = out.sample[:, k * rpc : (k + 1) * rpc]
            v = unpatchify_video_latents(
                v_rows[0].to(work_dtype), patch_size, nfpb, latent_height, latent_width
            )[0].permute(1, 0, 2, 3)
            x = _step_update(x, v, s_now, s_next, float(eta), g_eta)
        chunks_out.append(x)
        if k < num_chunks - 1:
            src_chunk = gt_latents[f0:f1].to(device=dev, dtype=work_dtype) if prefix == "gt" else x
            eps_c = torch.randn(
                src_chunk.shape, dtype=torch.float32, generator=g_commit
            ).to(device=dev, dtype=work_dtype)
            x_cond = float(clean_t) * src_chunk + (1.0 - float(clean_t)) * eps_c
            committed.append(x_cond)

    return torch.cat(chunks_out, dim=0)


# ── Sharded Safetensors & FSDP2 DCP Checkpoint Exporter ──────────────────────

_H3_KEEP_IN_FP32_MODULES = (
    "proj_in",
    "audio_proj_in",
    "time_embedder",
    "proj_out",
    "audio_proj_out",
    "rope",
)


def _strip_dcp_prefix(key: str, top: str) -> str:
    if key.startswith(f"{top}.model."):
        return key[len(f"{top}.model.") :]
    if key.startswith(f"{top}."):
        return key[len(f"{top}.") :]
    return key


def _is_h3_fp32_param(name: str) -> bool:
    return any(tag in name for tag in _H3_KEEP_IN_FP32_MODULES)


@torch.no_grad()
def export_h3_checkpoint(
    state_dict_or_model: nn.Module | dict[str, torch.Tensor],
    output_dir: str,
    config: dict[str, Any] | str,
    *,
    ema_state_dict: dict[str, torch.Tensor] | None = None,
    max_shard_gb: float = 4.5,
) -> dict[str, Any]:
    """Export a ``LastKV-H3`` state dict (with optional EMA overlay) to sharded safetensors.

    Preserves precision-sensitive modules (``proj_in``, ``audio_proj_in``, ``time_embedder``,
    ``proj_out``, ``audio_proj_out``, ``rope``) in FP32 and casts remaining weights to BF16.
    Writes ``diffusion_pytorch_model-*.safetensors``, ``diffusion_pytorch_model.safetensors.index.json``
    (with portable metadata and no local filesystem paths), and ``config.json``.
    """
    from safetensors.torch import save_file

    if isinstance(state_dict_or_model, nn.Module):
        raw_sd = {k: v.detach().cpu() for k, v in state_dict_or_model.state_dict().items()}
    else:
        raw_sd = {k: v.detach().cpu() for k, v in state_dict_or_model.items()}

    merged: dict[str, torch.Tensor] = {
        k: v for k, v in raw_sd.items() if not k.endswith(".inv_freq")
    }

    ema_overlaid = 0
    if ema_state_dict:
        for k, v in ema_state_dict.items():
            if k.endswith(".inv_freq"):
                continue
            if k not in merged:
                raise KeyError(f"EMA key {k!r} not found in base model state_dict")
            merged[k] = v.detach().cpu()
            ema_overlaid += 1

    fp32_count = 0
    bf16_count = 0
    for name in list(merged.keys()):
        t = merged[name]
        if _is_h3_fp32_param(name):
            merged[name] = t.to(torch.float32).contiguous()
            fp32_count += 1
        else:
            merged[name] = t.to(torch.bfloat16).contiguous()
            bf16_count += 1

    os.makedirs(output_dir, exist_ok=True)
    max_bytes = max(1, int(float(max_shard_gb) * (1024**3)))
    shards: list[dict[str, torch.Tensor]] = []
    cur_shard: dict[str, torch.Tensor] = {}
    cur_bytes = 0
    total_size = 0

    for name in sorted(merged.keys()):
        t = merged[name]
        nbytes = t.numel() * t.element_size()
        total_size += nbytes
        if cur_shard and (cur_bytes + nbytes > max_bytes):
            shards.append(cur_shard)
            cur_shard = {}
            cur_bytes = 0
        cur_shard[name] = t
        cur_bytes += nbytes
    if cur_shard:
        shards.append(cur_shard)

    n_shards = len(shards)
    weight_map: dict[str, str] = {}
    for idx, shard_dict in enumerate(shards, start=1):
        fname = f"diffusion_pytorch_model-{idx:05d}-of-{n_shards:05d}.safetensors"
        save_file(shard_dict, os.path.join(output_dir, fname))
        for k in shard_dict:
            weight_map[k] = fname

    index_path = os.path.join(output_dir, "diffusion_pytorch_model.safetensors.index.json")
    with open(index_path, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "metadata": {
                    "total_size": total_size,
                    "used_ema": bool(ema_overlaid > 0),
                    "ema_overlaid_tensors": ema_overlaid,
                },
                "weight_map": weight_map,
            },
            fh,
            indent=2,
        )

    if isinstance(config, str):
        cfg_src = os.path.join(config, "config.json") if os.path.isdir(config) else config
        with open(cfg_src, "r", encoding="utf-8") as fh:
            cfg_dict = json.load(fh)
    else:
        cfg_dict = dict(config)
    with open(os.path.join(output_dir, "config.json"), "w", encoding="utf-8") as fh:
        json.dump(cfg_dict, fh, indent=2)

    return {
        "num_tensors": len(weight_map),
        "num_shards": n_shards,
        "total_bytes": total_size,
        "used_ema": bool(ema_overlaid > 0),
        "ema_overlaid": ema_overlaid,
        "fp32_tensors": fp32_count,
        "bf16_tensors": bf16_count,
    }


@torch.no_grad()
def export_h3_dcp_to_safetensors(
    dcp_dir: str,
    output_dir: str,
    config_or_path: dict[str, Any] | str,
    *,
    prefer_ema: bool = True,
    max_shard_gb: float = 4.5,
) -> dict[str, Any]:
    """Export an FSDP2 Distributed Checkpoint (DCP) directory to portable sharded safetensors.

    Loads only ``model.*`` and ``ema.*`` entries from DCP metadata (skipping optimizer states),
    overlays EMA weights when present and ``prefer_ema=True``, and delegates to
    :func:`export_h3_checkpoint`.
    """
    import torch.distributed.checkpoint as dist_ckpt
    from torch.distributed.checkpoint.metadata import TensorStorageMetadata

    if not os.path.isfile(os.path.join(dcp_dir, ".metadata")):
        raise FileNotFoundError(f"Not a DCP directory (missing .metadata): {dcp_dir}")

    reader = dist_ckpt.FileSystemReader(dcp_dir)
    md = reader.read_metadata()

    model_keys = [
        k for k, v in md.state_dict_metadata.items()
        if k.startswith("model.") and isinstance(v, TensorStorageMetadata)
    ]
    ema_keys = [
        k for k, v in md.state_dict_metadata.items()
        if k.startswith("ema.") and isinstance(v, TensorStorageMetadata)
    ]
    if not model_keys:
        raise RuntimeError(f"No model.* tensor entries found in DCP directory {dcp_dir}")

    use_ema = bool(prefer_ema and ema_keys)
    wanted = list(model_keys) + (list(ema_keys) if use_ema else [])
    state_dict: dict[str, torch.Tensor] = {}
    for k in wanted:
        meta = md.state_dict_metadata[k]
        state_dict[k] = torch.empty(meta.size, dtype=meta.properties.dtype, device="cpu")

    dist_ckpt.load(state_dict, storage_reader=reader, no_dist=True)

    base_sd = {_strip_dcp_prefix(k, "model"): state_dict.pop(k) for k in model_keys}
    ema_sd = {_strip_dcp_prefix(k, "ema"): state_dict.pop(k) for k in ema_keys} if use_ema else None
    return export_h3_checkpoint(
        base_sd,
        output_dir,
        config_or_path,
        ema_state_dict=ema_sd,
        max_shard_gb=max_shard_gb,
    )
