#!/usr/bin/env python3
"""Multi-Turn Exact UUID / Git SHA / File-Path Recall & 1-Char Near-Miss Evaluator (R13).

Addresses the security & coding-agent failure mode where a compressed KV model returns a
plausible but 1-character-corrupted UUID, commit SHA, or file path (a silent "near-miss" that
passes schema validation yet breaks production).

Evaluates across Head (10%), Mid (50%), and Tail (85%) positions at 32K, 64K, 128K (and up to 512K)
and reports:
  - Exact Match rate (%)
  - Near-Miss rate (% of responses with edit distance 1..3 from the ground truth)
  - Total Miss / Hallucination rate (%)
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from typing import Any, Dict, List, Tuple


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _make_filler_turn(rng: random.Random, turn_idx: int, approx_chars: int) -> str:
    modules = ("scheduler", "kv_pool", "router", "auth_proxy", "telemetry", "indexer")
    lines = [f"<|im_start|>user\nInspect telemetry batch #{turn_idx}.<|im_end|>\n<|im_start|>tool\n"]
    cur_len = len(lines[0])
    i = 0
    while cur_len < approx_chars:
        line = (
            f'{{"turn": {turn_idx}, "seq": {i}, "mod": "{rng.choice(modules)}", '
            f'"node": "srv-{rng.randint(10, 99)}", "ok": true, "ms": {rng.randint(2, 180)}}}\n'
        )
        lines.append(line)
        cur_len += len(line)
        i += 1
    lines.append("<|im_end|>\n<|im_start|>assistant\nLogged telemetry batch.<|im_end|>\n")
    return "".join(lines)


def build_exact_id_cases(
    context_len: int,
    *,
    num_turns: int = 12,
    seed: int = 202613,
) -> List[Dict[str, Any]]:
    """Generate Head / Mid / Tail exact-recall cases with UUID, Git SHA, and deep file path."""
    rng = random.Random(seed + context_len)
    cases: List[Dict[str, Any]] = []
    # JSON telemetry lines tokenize at ~2.3 chars/token; target ~0.92x context_len safely
    total_chars = int(context_len * 2.1)
    per_turn_chars = max(512, total_chars // num_turns)

    placements = [
        ("head", 1),
        ("mid", num_turns // 2),
        ("tail", max(2, num_turns - 2)),
    ]

    for zone_name, inject_turn in placements:
        hex_chars = "0123456789abcdef"
        uuid_val = (
            f"{''.join(rng.choice(hex_chars) for _ in range(8))}-"
            f"{''.join(rng.choice(hex_chars) for _ in range(4))}-"
            f"4{''.join(rng.choice(hex_chars) for _ in range(3))}-"
            f"a{''.join(rng.choice(hex_chars) for _ in range(3))}-"
            f"{''.join(rng.choice(hex_chars) for _ in range(12))}"
        )
        sha_val = "".join(rng.choice(hex_chars) for _ in range(16))
        path_val = (
            f"/srv/releases/v{rng.randint(2,9)}.{rng.randint(10,99)}/"
            f"svc_{rng.choice(['ledger','auth','mesh','cache'])}_"
            f"{rng.randint(100,999)}/shard_{rng.randint(10,99)}.yaml"
        )

        # Also plant decoy near-identical artifacts on adjacent turns to stress exact discrimination!
        decoy_uuid = uuid_val[:-2] + ("ff" if not uuid_val.endswith("ff") else "00")
        decoy_path = path_val.replace(".yaml", "_bak.yaml")

        parts = [
            "<|im_start|>system\nYou are a software build assistant. Copy exact package UUIDs, release revision IDs, "
            "and manifest paths character-for-character from the engineering log.<|im_end|>\n"
        ]
        for t in range(1, num_turns + 1):
            if t == inject_turn:
                parts.append(
                    f"<|im_start|>user\n[BUILD ARCHIVE RECORD - TURN {t}]\n"
                    f"PACKAGE_BUILD_UUID={uuid_val}\n"
                    f"RELEASE_REVISION_ID={sha_val}\n"
                    f"MODULE_MANIFEST_PATH={path_val}\n"
                    f"(Note: unrelated previous draft was {decoy_uuid} and {decoy_path}.)<|im_end|>\n"
                    "<|im_start|>assistant\nRecorded primary build archive identifiers.<|im_end|>\n"
                )
            else:
                parts.append(_make_filler_turn(rng, t, per_turn_chars))

        parts.append(
            "<|im_start|>user\nRecall the exact PACKAGE_BUILD_UUID, RELEASE_REVISION_ID, and MODULE_MANIFEST_PATH "
            f"from the BUILD ARCHIVE RECORD in Turn {inject_turn}. Output ONLY a JSON object with keys "
            '`"uuid"`, `"sha"`, `"path"`.'
            "<|im_end|>\n<|im_start|>assistant\n"
        )
        cases.append(
            {
                "context_len": context_len,
                "zone": zone_name,
                "inject_turn": inject_turn,
                "prompt": "".join(parts),
                "expected": {"uuid": uuid_val, "sha": sha_val, "path": path_val},
            }
        )
    return cases


def score_response(response: str, expected: Dict[str, str]) -> Dict[str, Any]:
    """Classify each identifier as exact, near_miss (edit distance 1..3), or miss."""
    out: Dict[str, Any] = {}
    parsed: Dict[str, str] = {}
    m = re.search(r"\{.*\}", response, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                parsed = {str(k).lower(): str(v).strip() for k, v in obj.items()}
        except Exception:
            pass

    for field, truth in expected.items():
        if truth in response:
            out[field] = {"status": "exact", "edit_dist": 0}
            continue
        cand = parsed.get(field, "")
        if not cand:
            # Extract best matching token substring
            tokens = re.findall(r"[A-Za-z0-9_./:-]{8,}", response)
            best_d = 999
            for tk in tokens:
                d = _levenshtein(tk, truth)
                if d < best_d:
                    best_d = d
            dist = best_d
        else:
            dist = _levenshtein(cand, truth)
        if dist == 0:
            out[field] = {"status": "exact", "edit_dist": 0}
        elif dist <= 3:
            out[field] = {"status": "near_miss", "edit_dist": dist}
        else:
            out[field] = {"status": "miss", "edit_dist": dist}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="R13 Exact UUID/SHA/Filepath Recall & Near-Miss Benchmark")
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--backend", choices=("vllm", "qwen3_5_lastkv", "hf"), default="vllm")
    ap.add_argument("--lengths", type=str, default="32768,65536,131072")
    ap.add_argument("--kv-cache-dtype", type=str, default="auto")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--out-json", type=str, default="")
    args = ap.parse_args()

    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
    all_cases: List[Dict[str, Any]] = []
    for L in lengths:
        all_cases.extend(build_exact_id_cases(L))

    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    responses: List[str] = []
    t0 = time.perf_counter()
    if args.backend == "vllm":
        os.environ["VLLM_USE_V1"] = "1"
        os.environ["VLLM_ALLREDUCE_USE_FLASHINFER"] = "0"
        os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
        os.environ["VLLM_FLASHINFER_MOE_BACKEND"] = "triton"
        from vllm import LLM, SamplingParams

        llm = LLM(
            model=args.model,
            tensor_parallel_size=1,
            dtype="bfloat16",
            trust_remote_code=True,
            max_model_len=max(lengths) + 8192,
            max_num_batched_tokens=8192,
            max_num_seqs=8,
            gpu_memory_utilization=0.94,
            kv_cache_dtype=args.kv_cache_dtype,
            limit_mm_per_prompt={"image": 0, "video": 0},
        )
        outs = llm.generate([c["prompt"] for c in all_cases], SamplingParams(temperature=0.0, max_tokens=128))
        responses = [o.outputs[0].text if o.outputs else "" for o in outs]
    else:
        import torch
        from transformers import AutoTokenizer

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tok = AutoTokenizer.from_pretrained(args.model)
        if args.backend == "qwen3_5_lastkv":
            from lastkv.models.qwen3_5 import load_lastkv_qwen3_5

            model = load_lastkv_qwen3_5(args.model, device=device, dtype=torch.bfloat16).eval()
        else:
            from transformers import AutoModelForCausalLM

            model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(device).eval()
        with torch.no_grad():
            for c in all_cases:
                ids = tok.encode(c["prompt"], add_special_tokens=False)
                x = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
                if args.backend == "qwen3_5_lastkv":
                    seq, _ = model.prefill_and_generate(x, max_new_tokens=128, eos_token_id=tok.eos_token_id)
                else:
                    seq = model.generate(x, max_new_tokens=128, do_sample=False, pad_token_id=tok.eos_token_id)
                responses.append(tok.decode(seq[0, x.shape[1] :].tolist(), skip_special_tokens=True))

    summary_by_len: Dict[str, Any] = {}
    detailed = []
    for c, resp in zip(all_cases, responses):
        sc = score_response(resp, c["expected"])
        L_key = str(c["context_len"])
        bucket = summary_by_len.setdefault(L_key, {"exact": 0, "near_miss": 0, "miss": 0, "total_fields": 0})
        for f, info in sc.items():
            bucket[info["status"]] += 1
            bucket["total_fields"] += 1
        detailed.append({"context_len": c["context_len"], "zone": c["zone"], "scores": sc})

    for L_key, b in summary_by_len.items():
        tot = max(1, b["total_fields"])
        b["exact_pct"] = round(100.0 * b["exact"] / tot, 2)
        b["near_miss_pct"] = round(100.0 * b["near_miss"] / tot, 2)
        b["miss_pct"] = round(100.0 * b["miss"] / tot, 2)

    report = {
        "model": args.model,
        "backend": args.backend,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "summary_by_len": summary_by_len,
        "detailed": detailed,
    }
    print("EXACT_ID_RECALL_SUMMARY:", json.dumps(report["summary_by_len"]), flush=True)
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)


if __name__ == "__main__":
    main()
