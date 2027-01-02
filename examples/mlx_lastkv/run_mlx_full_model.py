#!/usr/bin/env python3
"""Full-Model Apple Silicon MLX Demo & Unified-Memory Context Planner for LastKV.

Examples:
    # Run multi-layer N->1L prefill + decode + long --think rollback parity check
    python examples/mlx_lastkv/run_mlx_full_model.py --demo-generate --backend auto

    # Print 16GB MacBook Air .. 128GB Mac Studio context-capacity & cold-resume table
    python examples/mlx_lastkv/run_mlx_full_model.py --plan-mac
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from lastkv.integrations.mlx import (  # noqa: E402
    HAS_MLX,
    LastKVMLXConfig,
    LastKVMLXTransformer,
    format_mac_memory_table,
    plan_apple_silicon_memory,
)


def run_demo_generate(backend: str) -> None:
    cfg = LastKVMLXConfig(
        num_layers=6,
        donor_layer=4,
        hidden_size=128,
        num_q_heads=4,
        num_kv_heads=2,
        head_dim=32,
        rotary_dim=16,
        vocab_size=256,
        chunk_size=16,
        sink_tokens=4,
    )
    model = LastKVMLXTransformer(cfg, backend=backend, seed=2027)
    rng = np.random.default_rng(7)

    # 1. Short prompt (S=12 <= C=16): verifies zero-overhead fast path
    short_prompt = rng.integers(0, cfg.vocab_size, size=(1, 12), dtype=np.int64)
    short_out, short_cache = model.generate(short_prompt, max_new_tokens=3)
    assert short_cache.short_fastpath_hits > 0 and short_cache.two_zone_hits == 0

    # 2. Long prompt (S=48 > C=16) with pinned tool span [6, 10)
    long_prompt = rng.integers(0, cfg.vocab_size, size=(1, 48), dtype=np.int64)
    out1, cache = model.generate(long_prompt, max_new_tokens=40, pinned_spans=[(6, 10)])
    assert cache.two_zone_hits > 0

    # 3. Rollback after > 2*C thinking tokens (40 > 32) and verify exact deterministic replay
    cache.rollback_to_prompt()
    replayed = []
    # Re-generate next token from rolled-back state vs fresh prefill
    fresh_out, _ = model.generate(long_prompt, max_new_tokens=6, pinned_spans=[(6, 10)])
    # Feed first generated token from fresh_out into rolled-back cache and compare step-by-step
    cur = fresh_out[:, 48:49]
    replayed.append(cur)
    for _ in range(5):
        logits = model.decode_step(cur, cache)
        nxt = np.argmax(np.array(logits)[:, -1, :], axis=-1, keepdims=True).astype(np.int64)
        replayed.append(nxt)
        cur = nxt
    replayed_ids = np.concatenate(replayed, axis=1)
    assert np.array_equal(replayed_ids, fresh_out[:, 48:54]), "Rollback replay diverged!"

    mem = cache.memory_report_bytes()
    print(f"Backend: {'mlx (Apple Silicon Metal)' if model.use_mlx else 'numpy (CPU fallback)'} (HAS_MLX={HAS_MLX})")
    print(f"Short-context fastpath hits (S<=C): {short_cache.short_fastpath_hits}, two-zone hits: {short_cache.two_zone_hits}")
    print(f"Long-context (S=48 + 40 decode > 2*C) rollback parity: EXACT MATCH (6/6 tokens)")
    print(
        f"Shared KV bytes: donor={mem['donor_bytes']}B, bounded_consumers={mem['consumers_bounded_bytes']}B, "
        f"total={mem['total_lastkv_bytes']}B vs full_kv={mem['full_kv_equivalent_bytes']}B"
    )


def run_plan_mac() -> None:
    specs = [
        ("16GB MacBook Air", "qwen3.5-4b", "q4", "fp8"),
        ("16GB MacBook Air", "qwen3.5-4b", "q4", "fp8k_int4v"),
        ("16GB MacBook Air", "qwen3.5-9b", "q4", "bf16"),
        ("16GB MacBook Air", "qwen3.5-9b", "q4", "fp8"),
        ("16GB MacBook Air", "dense-9b", "q4", "bf16"),
        ("16GB MacBook Air", "dense-9b", "q4", "fp8"),
        ("24GB MacBook Pro/Air", "dense-9b", "q4", "bf16"),
        ("32GB MacBook Pro / Studio", "qwen4-35b-a3b", "q4", "bf16"),
        ("32GB MacBook Pro / Studio", "qwen4-35b-a3b", "q4", "fp8k_int4v"),
        ("64GB Mac Studio", "qwen4-35b-a3b", "q8", "bf16"),
        ("128GB Mac Studio", "qwen4-35b-a3b", "bf16", "bf16"),
    ]
    rows = [plan_apple_silicon_memory(mac, mdl, weight_quant=wq, kv_quant=kq) for mac, mdl, wq, kq in specs]
    print(format_mac_memory_table(rows))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backend", choices=["auto", "mlx", "numpy"], default="auto")
    ap.add_argument("--demo-generate", action="store_true")
    ap.add_argument("--plan-mac", action="store_true")
    args = ap.parse_args()
    if not args.demo_generate and not args.plan_mac:
        args.demo_generate = True
        args.plan_mac = True
    if args.demo_generate:
        run_demo_generate(args.backend)
        print()
    if args.plan_mac:
        run_plan_mac()


if __name__ == "__main__":
    main()
