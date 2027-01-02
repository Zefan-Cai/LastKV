#!/usr/bin/env python3
"""Analyze Multi-Label Failure Cases JSONL with Combinatorial Buckets & 3-Seed Stability (`R12`).

Reports:
  1. Per-tag counts (`retrieval_miss`, `multi_hop_reasoning`, `state_confusion`, `cot_budget_overrun`),
  2. Exact **combinatorial multi-label buckets** (`retrieval_only`, `reasoning_only`,
     `retrieval+reasoning_joint`, `state_confusion_only`, `cot_budget_overrun_only`, etc.),
  3. 3-seed stability metrics (`unstable_across_seeds`, pass@1 mean vs majority-vote),
  4. Breakdown by context-length band (`<=64K`, `64K-256K`, `>256K`) and KV precision (`bf16`, `fp8`, `fp8k_int4v`).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

VALID_TAGS = frozenset({"retrieval_miss", "multi_hop_reasoning", "state_confusion", "cot_budget_overrun"})


def _bucket_name(tags: List[str]) -> str:
    s = sorted(set(tags))
    if not s:
        return "unlabeled"
    if len(s) == 1:
        mapping = {
            "retrieval_miss": "retrieval_only",
            "multi_hop_reasoning": "reasoning_only",
            "state_confusion": "state_confusion_only",
            "cot_budget_overrun": "cot_overrun_only",
        }
        return mapping.get(s[0], s[0])
    if s == ["multi_hop_reasoning", "retrieval_miss"]:
        return "retrieval+reasoning_joint"
    return "+".join(s)


def _ctx_band(tokens: int) -> str:
    if tokens <= 65536:
        return "<=64K"
    if tokens <= 262144:
        return "64K-256K"
    return ">256K"


def analyze_failure_jsonl(path: str | Path) -> Dict[str, Any]:
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    tag_counts: Counter = Counter()
    combo_counts: Counter = Counter()
    band_counts: Counter = Counter()
    prec_counts: Counter = Counter()
    unstable = 0
    full_kv_correct = 0
    lastkv_seed_passes = 0
    total_seed_runs = 0

    for row in rows:
        tags = list(row.get("failure_tags", []))
        unknown = set(tags) - VALID_TAGS
        if unknown:
            raise ValueError(f"Unknown failure tags {unknown} in record {row.get('id')}")
        for t in tags:
            tag_counts[t] += 1
        combo_counts[_bucket_name(tags)] += 1
        band_counts[_ctx_band(int(row["context_tokens"]))] += 1
        prec_counts[str(row.get("kv_precision", "bf16"))] += 1

        runs = row.get("seed_runs", [])
        if len(runs) != 3:
            raise ValueError(f"Expected 3 seed_runs in record {row.get('id')}, got {len(runs)}")
        pass_flags = [bool(r["correct"]) for r in runs]
        is_unstable = len(set(pass_flags)) > 1
        if bool(row.get("unstable_across_seeds")) != is_unstable:
            raise ValueError(f"unstable_across_seeds mismatch in {row.get('id')}")
        if is_unstable:
            unstable += 1
        lastkv_seed_passes += sum(pass_flags)
        total_seed_runs += len(runs)
        if row.get("full_kv_correct"):
            full_kv_correct += 1

    return {
        "n_cases": len(rows),
        "full_kv_correct_cases": full_kv_correct,
        "lastkv_3seed_pass_rate": round(lastkv_seed_passes / max(1, total_seed_runs), 4),
        "unstable_across_seeds_count": unstable,
        "unstable_across_seeds_rate": round(unstable / max(1, len(rows)), 4),
        "combinatorial_buckets": dict(combo_counts.most_common()),
        "marginal_tag_counts": dict(tag_counts.most_common()),
        "context_bands": dict(band_counts),
        "kv_precisions": dict(prec_counts),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--jsonl",
        type=str,
        default="benchmarks/evals/failure_cases_longbench_v2.jsonl",
    )
    args = ap.parse_args()
    summary = analyze_failure_jsonl(args.jsonl)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
