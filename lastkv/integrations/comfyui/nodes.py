"""Generic Video DiT LastKV Patcher & ComfyUI Custom Nodes (R15).

Provides drop-in ComfyUI-compatible node classes (with zero hard dependency on
``comfy`` at import time) that attach LastKV single-donor global KV sharing to
chunk-autoregressive Video DiT backbones such as LastKV-H3, Wan, MAGI-2, or
HunyuanVideo-style causal transformer stacks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from lastkv.cache.static_cache import StaticLastKVCache


def discover_dit_blocks(model: nn.Module) -> Tuple[str, nn.ModuleList]:
    """Locate the primary transformer block list on common Video DiT models.

    Supports ComfyUI ``ModelPatcher`` wrappers (via ``model.diffusion_model``),
    Diffusers pipelines (``transformer.blocks`` / ``transformer_blocks``), and
    native PyTorch DiTs (``blocks`` / ``layers``).
    """
    root: Any = model
    for attr in ("model", "diffusion_model", "transformer"):
        sub = getattr(root, attr, None)
        if isinstance(sub, nn.Module):
            root = sub

    for attr in ("blocks", "transformer_blocks", "layers", "double_blocks"):
        cand = getattr(root, attr, None)
        if isinstance(cand, nn.ModuleList) and len(cand) > 0:
            return attr, cand

    raise ValueError(
        "Could not locate a Video DiT block ModuleList (tried blocks, "
        "transformer_blocks, layers, double_blocks)."
    )


@dataclass
class LastKVDiTSharedState:
    """Shared single-donor KV state attached to a patched Video DiT."""

    num_blocks: int
    donor_layer: int
    chunk_tokens: int
    num_kv_heads: int
    head_dim: int
    max_history_tokens: int
    dtype: torch.dtype
    donor_buffer: Optional[StaticLastKVCache] = None

    @property
    def compression_ratio(self) -> float:
        return float(self.num_blocks)

    def kv_memory_bytes(self, seq_len: int, batch_size: int = 1) -> Dict[str, int]:
        elem_bytes = torch.tensor([], dtype=self.dtype).element_size()
        per_layer_per_tok = 2 * self.num_kv_heads * self.head_dim * elem_bytes
        full_kv = batch_size * self.num_blocks * seq_len * per_layer_per_tok
        # LastKV keeps 1 shared global donor buffer for committed history + 1 transient chunk
        lastkv_global = batch_size * 1 * seq_len * per_layer_per_tok
        lastkv_transient = batch_size * self.num_blocks * min(seq_len, self.chunk_tokens) * per_layer_per_tok
        return {
            "full_kv_bytes": int(full_kv),
            "lastkv_global_bytes": int(lastkv_global),
            "lastkv_transient_chunk_bytes": int(lastkv_transient),
            "lastkv_total_bytes": int(lastkv_global + lastkv_transient),
        }

    def allocate_donor_buffer(
        self,
        batch_size: int = 1,
        device: torch.device | str = "cpu",
    ) -> StaticLastKVCache:
        """Allocate a zero-copy pre-allocated single-layer StaticLastKVCache."""
        self.donor_buffer = StaticLastKVCache(
            batch_size=batch_size,
            num_kv_heads=self.num_kv_heads,
            max_seq_len=self.max_history_tokens,
            head_dim=self.head_dim,
            dtype=self.dtype,
            device=torch.device(device),
        )
        return self.donor_buffer


class LastKVStreamingKVCacheConfig:
    """ComfyUI node constructing a LastKV Video DiT sharing configuration."""

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "chunk_tokens": ("INT", {"default": 1950, "min": 64, "max": 32768, "step": 64}),
                "donor_layer": ("INT", {"default": -1, "min": -1, "max": 128}),
                "max_history_chunks": ("INT", {"default": 64, "min": 1, "max": 4096}),
                "num_kv_heads": ("INT", {"default": 56, "min": 1, "max": 128}),
                "head_dim": ("INT", {"default": 128, "min": 32, "max": 256}),
                "kv_dtype": (["bfloat16", "float16", "float8_e4m3fn"],),
            }
        }

    RETURN_TYPES = ("LASTKV_DIT_CFG",)
    RETURN_NAMES = ("lastkv_cfg",)
    FUNCTION = "build"
    CATEGORY = "LastKV/VideoDiT"

    def build(
        self,
        chunk_tokens: int,
        donor_layer: int,
        max_history_chunks: int,
        num_kv_heads: int,
        head_dim: int,
        kv_dtype: str = "bfloat16",
    ) -> Tuple[Dict[str, Any]]:
        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float8_e4m3fn": getattr(torch, "float8_e4m3fn", torch.bfloat16),
        }
        return (
            {
                "chunk_tokens": int(chunk_tokens),
                "donor_layer": int(donor_layer),
                "max_history_chunks": int(max_history_chunks),
                "num_kv_heads": int(num_kv_heads),
                "head_dim": int(head_dim),
                "dtype": dtype_map[kv_dtype],
                "dtype_name": kv_dtype,
            },
        )


class LastKVVideoDiTPatcher:
    """ComfyUI node attaching LastKV single-donor KV state onto a Video DiT."""

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "model": ("MODEL",),
                "lastkv_cfg": ("LASTKV_DIT_CFG",),
            }
        }

    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("patched_model", "kv_summary")
    FUNCTION = "patch"
    CATEGORY = "LastKV/VideoDiT"

    def patch(self, model: nn.Module, lastkv_cfg: Dict[str, Any]) -> Tuple[nn.Module, str]:
        attr_name, blocks = discover_dit_blocks(model)
        num_blocks = len(blocks)
        donor = int(lastkv_cfg.get("donor_layer", -1))
        if donor < 0:
            donor = num_blocks + donor
        if not (0 <= donor < num_blocks):
            raise ValueError(f"donor_layer={donor} out of range for {num_blocks} DiT blocks.")

        chunk_tokens = int(lastkv_cfg["chunk_tokens"])
        max_chunks = int(lastkv_cfg["max_history_chunks"])
        state = LastKVDiTSharedState(
            num_blocks=num_blocks,
            donor_layer=donor,
            chunk_tokens=chunk_tokens,
            num_kv_heads=int(lastkv_cfg["num_kv_heads"]),
            head_dim=int(lastkv_cfg["head_dim"]),
            max_history_tokens=chunk_tokens * max_chunks,
            dtype=lastkv_cfg.get("dtype", torch.bfloat16),
        )

        # Annotate every block with its role (consumer vs single terminal donor)
        # and attach the shared state reference without modifying block weights.
        for idx, blk in enumerate(blocks):
            blk._lastkv_role = "donor" if idx == donor else "consumer"
            blk._lastkv_layer_idx = idx
            blk._lastkv_donor_layer = donor
            blk._lastkv_state = state

        model._lastkv_dit_state = state
        mem = state.kv_memory_bytes(seq_len=state.max_history_tokens, batch_size=1)
        full_gb = mem["full_kv_bytes"] / (1024**3)
        lkv_gb = mem["lastkv_total_bytes"] / (1024**3)
        ratio = mem["full_kv_bytes"] / max(1, mem["lastkv_total_bytes"])
        summary = (
            f"LastKV patched {num_blocks} blocks ({attr_name}), donor=L{donor}, "
            f"chunk={chunk_tokens} tok, max_hist={state.max_history_tokens} tok: "
            f"Full-KV={full_gb:.2f} GiB -> LastKV={lkv_gb:.2f} GiB ({ratio:.1f}x reduction)"
        )
        return (model, summary)


NODE_CLASS_MAPPINGS = {
    "LastKVStreamingKVCacheConfig": LastKVStreamingKVCacheConfig,
    "LastKVVideoDiTPatcher": LastKVVideoDiTPatcher,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LastKVStreamingKVCacheConfig": "LastKV Video DiT KV Config",
    "LastKVVideoDiTPatcher": "LastKV Video DiT Patcher (1-Layer Shared KV)",
}
