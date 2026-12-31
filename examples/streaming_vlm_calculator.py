#!/usr/bin/env python3
"""Always-On Streaming VLM Endurance Calculator (Smart Glasses & Edge GPUs, R15).

Computes continuous video-stream memory horizon (in minutes and hours) for
always-on VLMs under Full-KV vs. LastKV (BF16, FP8 KV, and INT4 KV) after
accounting for model weights, fixed linear-attention (GDN) states, and
transient chunk scratchpad buffers.

Example:
    python examples/streaming_vlm_calculator.py --fps 1.0 --tokens-per-frame 128
    python examples/streaming_vlm_calculator.py --out-json /tmp/r15_endurance.json
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass
from typing import Dict, List


@dataclass(frozen=True)
class HardwareProfile:
    name: str
    model_name: str
    vram_gib: float
    weights_gib: float
    fixed_state_and_overhead_gib: float
    full_attn_layers: int
    kv_heads: int
    head_dim: int
    chunk_size: int = 2048


# Exact architectural constants for LastKV-Qwen3.5-4B-Preview (8 full layers,
# 4 KV heads, d=256 -> 32 KiB/tok BF16 Full-KV -> 4 KiB/tok LastKV BF16) and
# LastKV-Qwen4-Preview (10 full layers, 2 KV heads, d=256 -> 20 KiB/tok BF16
# Full-KV -> 2 KiB/tok LastKV BF16).
DEFAULT_PROFILES: List[HardwareProfile] = [
    HardwareProfile(
        name="12 GB Smart-Glasses Companion / Phone (INT4 weights)",
        model_name="LastKV-Qwen3.5-4B-Preview (8L -> 1L)",
        vram_gib=12.0,
        weights_gib=2.6,
        fixed_state_and_overhead_gib=1.6,
        full_attn_layers=8,
        kv_heads=4,
        head_dim=256,
    ),
    HardwareProfile(
        name="24 GB Consumer GPU (RTX 4090 / 7900 XTX, INT4 weights)",
        model_name="LastKV-Qwen4-Preview (10L -> 1L)",
        vram_gib=24.0,
        weights_gib=19.2,
        fixed_state_and_overhead_gib=1.3,
        full_attn_layers=10,
        kv_heads=2,
        head_dim=256,
    ),
    HardwareProfile(
        name="24 GB Consumer GPU (RTX 4090, BF16 weights)",
        model_name="LastKV-Qwen3.5-4B-Preview (8L -> 1L)",
        vram_gib=24.0,
        weights_gib=8.2,
        fixed_state_and_overhead_gib=1.8,
        full_attn_layers=8,
        kv_heads=4,
        head_dim=256,
    ),
    HardwareProfile(
        name="48 GB Workstation GPU (RTX 6000 Ada, FP8 weights)",
        model_name="LastKV-Qwen4-Preview (10L -> 1L)",
        vram_gib=48.0,
        weights_gib=35.0,
        fixed_state_and_overhead_gib=2.2,
        full_attn_layers=10,
        kv_heads=2,
        head_dim=256,
    ),
    HardwareProfile(
        name="80 GB Datacenter GPU (1x H100, BF16 weights)",
        model_name="LastKV-Qwen4-Preview (10L -> 1L)",
        vram_gib=80.0,
        weights_gib=69.5,
        fixed_state_and_overhead_gib=2.5,
        full_attn_layers=10,
        kv_heads=2,
        head_dim=256,
    ),
]


def compute_endurance(
    profile: HardwareProfile,
    fps: float = 1.0,
    tokens_per_frame: int = 128,
    text_tokens_per_min: float = 60.0,
) -> Dict:
    """Compute exact continuous streaming endurance across KV regimes."""
    kv_budget_gib = max(0.0, profile.vram_gib - profile.weights_gib - profile.fixed_state_and_overhead_gib)
    kv_budget_bytes = kv_budget_gib * (1024**3)
    tokens_per_sec = fps * tokens_per_frame + (text_tokens_per_min / 60.0)

    # Bytes per token per full-attention layer (K + V)
    bf16_per_layer = 2 * profile.kv_heads * profile.head_dim * 2
    fp8_per_layer = 2 * profile.kv_heads * profile.head_dim * 1
    # INT4 with per-32 BF16 group scale: 0.5 + (2/32) = 0.5625 bytes/elem
    int4_per_layer = int(round(2 * profile.kv_heads * profile.head_dim * 0.5625))

    regimes = [
        ("full_kv_bf16", profile.full_attn_layers * bf16_per_layer, 0),
        ("lastkv_bf16", 1 * bf16_per_layer, (profile.full_attn_layers - 1) * profile.chunk_size * bf16_per_layer),
        ("lastkv_fp8_kv", 1 * fp8_per_layer, (profile.full_attn_layers - 1) * profile.chunk_size * bf16_per_layer),
        ("lastkv_int4_kv", 1 * int4_per_layer, (profile.full_attn_layers - 1) * profile.chunk_size * bf16_per_layer),
    ]

    results = {}
    for key, bytes_per_tok, local_window_bytes in regimes:
        usable_bytes = max(0.0, kv_budget_bytes - local_window_bytes)
        max_tokens = int(usable_bytes // bytes_per_tok) if bytes_per_tok > 0 else 0
        duration_sec = max_tokens / tokens_per_sec if tokens_per_sec > 0 else 0.0
        results[key] = {
            "global_kv_bytes_per_tok": int(bytes_per_tok),
            "local_window_mib": round(local_window_bytes / (1024**2), 2),
            "max_tokens": max_tokens,
            "duration_minutes": round(duration_sec / 60.0, 2),
            "duration_hours": round(duration_sec / 3600.0, 2),
        }

    full_min = max(1e-6, results["full_kv_bf16"]["duration_minutes"])
    return {
        "profile": asdict(profile),
        "stream_config": {
            "fps": fps,
            "tokens_per_frame": tokens_per_frame,
            "text_tokens_per_min": text_tokens_per_min,
            "tokens_per_sec": round(tokens_per_sec, 2),
            "kv_budget_gib": round(kv_budget_gib, 2),
        },
        "regimes": results,
        "endurance_gain_vs_fullkv_bf16": {
            "lastkv_bf16_x": round(results["lastkv_bf16"]["duration_minutes"] / full_min, 2),
            "lastkv_fp8_x": round(results["lastkv_fp8_kv"]["duration_minutes"] / full_min, 2),
            "lastkv_int4_x": round(results["lastkv_int4_kv"]["duration_minutes"] / full_min, 2),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Always-on streaming VLM endurance calculator (R15).")
    parser.add_argument("--fps", type=float, default=1.0, help="Video frames per second.")
    parser.add_argument("--tokens-per-frame", type=int, default=128, help="Visual tokens per frame.")
    parser.add_argument("--text-tokens-per-min", type=float, default=60.0, help="Audio/text transcript tokens/min.")
    parser.add_argument("--vram-gb", type=float, default=None, help="Optional single custom VRAM budget (GiB).")
    parser.add_argument("--out-json", type=str, default=None, help="Optional path to save JSON table.")
    args = parser.parse_args()

    profiles = list(DEFAULT_PROFILES)
    if args.vram_gb is not None:
        profiles = [
            HardwareProfile(
                name=f"Custom {args.vram_gb:.0f} GB Device",
                model_name="LastKV-Qwen3.5-4B-Preview (8L -> 1L)",
                vram_gib=args.vram_gb,
                weights_gib=min(2.6, args.vram_gb * 0.35),
                fixed_state_and_overhead_gib=1.5,
                full_attn_layers=8,
                kv_heads=4,
                head_dim=256,
            )
        ]

    rows = [
        compute_endurance(
            p,
            fps=args.fps,
            tokens_per_frame=args.tokens_per_frame,
            text_tokens_per_min=args.text_tokens_per_min,
        )
        for p in profiles
    ]

    print(
        f"Streaming VLM Endurance @ {args.fps} FPS x {args.tokens_per_frame} tok/frame "
        f"(+{args.text_tokens_per_min:.0f} text tok/min):"
    )
    print(f"{'Hardware / Model':<62} | {'Full BF16':>10} | {'LastKV BF16':>11} | {'LastKV FP8':>10} | {'LastKV INT4':>11}")
    print("-" * 116)
    for r in rows:
        p = r["profile"]
        reg = r["regimes"]
        label = f"{p['name'][:36]} | {p['model_name'][:22]}"
        print(
            f"{label:<62} | "
            f"{reg['full_kv_bf16']['duration_minutes']:>7.1f} m | "
            f"{reg['lastkv_bf16']['duration_hours']:>8.2f} hr | "
            f"{reg['lastkv_fp8_kv']['duration_hours']:>7.2f} hr | "
            f"{reg['lastkv_int4_kv']['duration_hours']:>8.2f} hr"
        )

    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump({"fps": args.fps, "tokens_per_frame": args.tokens_per_frame, "rows": rows}, f, indent=2)
        print(f"Saved JSON to {args.out_json}")


if __name__ == "__main__":
    main()
