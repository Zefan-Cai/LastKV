#!/usr/bin/env python3
"""Audit `llm-perf-bench` `suite_d` Teacher-Forcing KL Buckets & Drift Diagnostics (`R12`).

Inspects ``benchmarks/results/roadmap_2026/llm_perf_bench_qwen4_h100.json`` (or any compatible
`perfbench kl` JSON) to surface per-category KL (`k3`, `top_k_kl`, `top1_match`, `ppl_ratio`),
flag missing/unscored categories (`agent_vision`, `long_context_top_k=0`), and detect
retokenization drift so benchmark pipelines can enforce token-ID-locked multimodal replay.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict


def audit_perfbench_json(path: str | Path) -> Dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    models = data.get("models", {})
    report: Dict[str, Any] = {"source": str(path), "models": {}}

    for mkey, mval in models.items():
        sd = (
            mval.get("suite_d_kl_vs_10l_bf16")
            or mval.get("suite_d_kl_lite")
            or mval.get("suite_d_kl")
            or next((v for k, v in mval.items() if k.startswith("suite_d_kl") and isinstance(v, dict)), None)
            or {}
        )
        if not sd:
            continue
        overall = sd.get("global", sd.get("overall", {}))
        cats = sd.get("by_category", sd.get("categories", {}))
        gaps = []
        if sd.get("long_context_top_k", None) == 0:
            gaps.append("long_context_top_k=0: top-20 KL disabled on long_context bucket (pass --long-context-top-k 20)")
        bucket_rows = {}
        for cname, cdata in cats.items():
            valid = int(cdata.get("valid_samples", cdata.get("valid_sessions", cdata.get("valid", 0))))
            total = int(cdata.get("total_samples", cdata.get("total_sessions", cdata.get("total", valid))))
            drift = int(cdata.get("drift_samples", 0))
            errs = int(cdata.get("error_samples", 0))
            k3 = cdata.get("k3_mean", cdata.get("k3"))
            has_topk = bool(cdata.get("has_top_k", cdata.get("topk_kl_mean") is not None))
            top20 = cdata.get("topk_kl_mean", cdata.get("top_k_kl_mean", cdata.get("top20_kl"))) if has_topk else None
            top1 = cdata.get("top1_agreement", cdata.get("top1_match_rate", cdata.get("top1_match")))
            bucket_rows[cname] = {
                "valid": valid,
                "total": total,
                "drift_samples": drift,
                "error_samples": errs,
                "k3": k3,
                "top20_kl": top20,
                "top1_match": top1,
                "ppl_ratio": cdata.get("ppl_ratio"),
            }
            if total > 0 and valid < total:
                gaps.append(
                    f"{cname}: {valid}/{total} scored (drift={drift}, error={errs}; enforce token-ID-locked replay)"
                )
            if top20 is None and valid > 0:
                gaps.append(f"{cname}: top_k_kl omitted (enable --logprobs 20 with token-ID-locked prompt replay)")
        report["models"][mkey] = {
            "label": mval.get("label", mkey),
            "valid_samples": overall.get("valid_samples"),
            "total_samples": overall.get("total_samples"),
            "overall_k3": overall.get("k3_mean", overall.get("k3")),
            "overall_top20_kl": overall.get("topk_kl_mean", overall.get("top_k_kl_mean", overall.get("top20_kl"))),
            "overall_top1_match": overall.get("top1_agreement", overall.get("top1_match_rate", overall.get("top1_match"))),
            "overall_ppl_ratio": overall.get("ppl_ratio"),
            "gate_status": (sd.get("gate") or {}).get("status"),
            "buckets": bucket_rows,
            "suite_d_gaps": gaps,
        }
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--json",
        type=str,
        default="benchmarks/results/roadmap_2026/llm_perf_bench_qwen4_h100.json",
    )
    args = ap.parse_args()
    print(json.dumps(audit_perfbench_json(args.json), indent=2))


if __name__ == "__main__":
    main()
