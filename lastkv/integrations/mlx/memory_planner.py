"""Apple Silicon Unified-Memory Headroom & Cold-Resume Planner for LastKV (MLX & Ollama)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple


# Representative Apple Silicon Unified Memory tiers (leaving realistic macOS wired/GUI reserve)
APPLE_SILICON_PROFILES: Dict[str, Tuple[float, float]] = {
    # label -> (total_ram_gib, macos_reserve_gib)
    "16GB MacBook Air": (16.0, 3.5),
    "24GB MacBook Pro/Air": (24.0, 4.5),
    "32GB MacBook Pro / Studio": (32.0, 5.0),
    "64GB Mac Studio": (64.0, 6.0),
    "128GB Mac Studio": (128.0, 8.0),
}

# Architecture specifications: (total_params_b, full_attn_layers, kv_heads, head_dim, gdn_state_mib_per_seq)
MODEL_ARCH_PROFILES: Dict[str, Dict[str, float]] = {
    "qwen3.5-4b": {
        "label": "Qwen3.5-4B (24 GDN + 8 Full -> 1L [L23])",
        "params_b": 4.0,
        "full_layers": 8,
        "kv_heads": 4,
        "head_dim": 256,
        "gdn_mib_per_seq": 64.0,
        "chunk_size": 2048,
        "sink_tokens": 256,
    },
    "qwen3.5-9b": {
        "label": "Qwen3.5-9B (24 GDN + 8 Full -> 1L [L23])",
        "params_b": 9.0,
        "full_layers": 8,
        "kv_heads": 4,
        "head_dim": 256,
        "gdn_mib_per_seq": 96.0,
        "chunk_size": 2048,
        "sink_tokens": 256,
    },
    "dense-9b": {
        "label": "Dense 9B (36 Full -> 1L)",
        "params_b": 9.0,
        "full_layers": 36,
        "kv_heads": 8,
        "head_dim": 128,
        "gdn_mib_per_seq": 0.0,
        "chunk_size": 2048,
        "sink_tokens": 256,
    },
    "qwen4-35b-a3b": {
        "label": "Qwen4-35B-A3B (30 GDN + 10 Full -> 1L [L27])",
        "params_b": 35.0,
        "full_layers": 10,
        "kv_heads": 2,
        "head_dim": 256,
        "gdn_mib_per_seq": 192.0,
        "chunk_size": 2048,
        "sink_tokens": 256,
    },
}

_WEIGHT_BYTES_PER_PARAM = {
    "bf16": 2.0,
    "q8": 1.06,
    "q4": 0.56,
}

_KV_BYTES_PER_ELEM = {
    "bf16": 2.0,
    "fp8": 1.0,
    "fp8k_int4v": 0.78125,  # avg of 1.0 B/elem (FP8 K) + 0.5625 B/elem (INT4-g64 V)
    "q4": 0.5625,
}


@dataclass(frozen=True)
class MacMemoryPlan:
    mac_tier: str
    model_key: str
    weight_quant: str
    kv_quant: str
    total_ram_gib: float
    macos_reserve_gib: float
    weights_gib: float
    fixed_state_and_window_gib: float
    headroom_for_kv_gib: float
    full_kv_kib_per_tok: float
    lastkv_kib_per_tok: float
    kv_compression_x: float
    full_kv_max_ctx_tokens: int
    lastkv_max_ctx_tokens: int
    lastkv_256k_kv_mib: float
    full_kv_256k_kv_mib: float
    cold_resume_io_speedup_x: float
    fits_model: bool


def plan_apple_silicon_memory(
    mac_tier: str,
    model_key: str,
    *,
    weight_quant: str = "q4",
    kv_quant: str = "fp8",
    activation_buffer_gib: float = 0.75,
) -> MacMemoryPlan:
    """Compute exact Apple Silicon unified-memory context limits for Full-KV vs LastKV."""
    if mac_tier not in APPLE_SILICON_PROFILES:
        raise ValueError(f"Unknown mac_tier={mac_tier!r}; choices={list(APPLE_SILICON_PROFILES)}")
    if model_key not in MODEL_ARCH_PROFILES:
        raise ValueError(f"Unknown model_key={model_key!r}; choices={list(MODEL_ARCH_PROFILES)}")
    if weight_quant not in _WEIGHT_BYTES_PER_PARAM:
        raise ValueError(f"Unknown weight_quant={weight_quant!r}")
    if kv_quant not in _KV_BYTES_PER_ELEM:
        raise ValueError(f"Unknown kv_quant={kv_quant!r}")

    total_ram_gib, os_reserve_gib = APPLE_SILICON_PROFILES[mac_tier]
    arch = MODEL_ARCH_PROFILES[model_key]
    params_b = arch["params_b"]
    n_full = int(arch["full_layers"])
    kv_h = int(arch["kv_heads"])
    head_d = int(arch["head_dim"])
    gdn_mib = float(arch["gdn_mib_per_seq"])
    win_rows = int(arch["chunk_size"]) + int(arch["sink_tokens"])

    # 1 GiB = 1024^3 bytes
    weights_gib = (params_b * 1e9 * _WEIGHT_BYTES_PER_PARAM[weight_quant]) / (1024**3)
    kv_bpe = _KV_BYTES_PER_ELEM[kv_quant]

    # Per-layer KV bytes/token (K + V = 2 * kv_h * head_d * kv_bpe)
    per_layer_bytes_per_tok = 2.0 * kv_h * head_d * kv_bpe
    full_bytes_per_tok = per_layer_bytes_per_tok * n_full
    lastkv_bytes_per_tok = per_layer_bytes_per_tok * 1.0

    # Consumer transient O(1) window scratchpad across (n_full - 1) consumers (kept in FP16/BF16 = 2 B/elem)
    consumer_window_mib = ((n_full - 1) * win_rows * 2.0 * kv_h * head_d * 2.0) / (1024**2)
    fixed_gib = (gdn_mib + consumer_window_mib) / 1024.0 + activation_buffer_gib

    usable_gib = total_ram_gib - os_reserve_gib
    headroom_gib = usable_gib - weights_gib - fixed_gib
    fits = headroom_gib > 0.25

    if not fits:
        full_max_ctx = 0
        lastkv_max_ctx = 0
    else:
        avail_bytes = headroom_gib * (1024**3)
        # Round down to 1K token increments, capped at 1,048,576 (1M)
        full_max_ctx = min(1_048_576, (int(avail_bytes // full_bytes_per_tok) // 1024) * 1024)
        lastkv_max_ctx = min(1_048_576, (int(avail_bytes // lastkv_bytes_per_tok) // 1024) * 1024)

    full_256k_mib = (262_144 * full_bytes_per_tok) / (1024**2)
    lastkv_256k_mib = (262_144 * lastkv_bytes_per_tok) / (1024**2) + consumer_window_mib
    io_speedup = full_256k_mib / max(lastkv_256k_mib, 1e-6)

    return MacMemoryPlan(
        mac_tier=mac_tier,
        model_key=model_key,
        weight_quant=weight_quant,
        kv_quant=kv_quant,
        total_ram_gib=total_ram_gib,
        macos_reserve_gib=os_reserve_gib,
        weights_gib=round(weights_gib, 2),
        fixed_state_and_window_gib=round(fixed_gib, 2),
        headroom_for_kv_gib=round(max(0.0, headroom_gib), 2),
        full_kv_kib_per_tok=round(full_bytes_per_tok / 1024.0, 2),
        lastkv_kib_per_tok=round(lastkv_bytes_per_tok / 1024.0, 2),
        kv_compression_x=float(n_full),
        full_kv_max_ctx_tokens=full_max_ctx,
        lastkv_max_ctx_tokens=lastkv_max_ctx,
        lastkv_256k_kv_mib=round(lastkv_256k_mib, 1),
        full_kv_256k_kv_mib=round(full_256k_mib, 1),
        cold_resume_io_speedup_x=round(io_speedup, 2),
        fits_model=fits,
    )


def format_mac_memory_table(rows: List[MacMemoryPlan]) -> str:
    """Format a Markdown table comparing Full-KV vs LastKV on Apple Silicon Unified Memory."""
    lines = [
        "| Apple Silicon Tier | Model | Weights / KV | Free KV RAM | Full-KV Max Ctx | **LastKV Max Ctx** | `256K` KV (`Full -> LastKV`) | Cold-Resume I/O |",
        "|---|---|---|---:|---:|---:|---|---:|",
    ]
    for r in rows:
        def _fmt_ctx(n: int) -> str:
            if n <= 0:
                return "OOM"
            if n >= 1_048_576:
                return "1M (cap)"
            return f"{n // 1024}K"

        lines.append(
            f"| {r.mac_tier} | `{r.model_key}` | `{r.weight_quant.upper()}` ({r.weights_gib:.1f} GiB) / `{r.kv_quant.upper()}` | "
            f"`{r.headroom_for_kv_gib:.2f} GiB` | {_fmt_ctx(r.full_kv_max_ctx_tokens)} | **{_fmt_ctx(r.lastkv_max_ctx_tokens)}** | "
            f"`{r.full_kv_256k_kv_mib:.0f} -> {r.lastkv_256k_kv_mib:.0f} MiB` | **`{r.cold_resume_io_speedup_x:.1f}x`** |"
        )
    return "\n".join(lines)
