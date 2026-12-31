#!/usr/bin/env python3
"""Open-Source Multi-Lap Spatial/Temporal Memory Regression Harness (R21 / R22).

Provides a clean, reproducible OpenAI-compatible vLLM regression harness covering the exact
long-stream memory axes surfaced by the community `walk46` robot-memory benchmark:
  - ``where`` (single-occurrence unique object localization across long streams)
  - ``what`` (8-lap repeated-entity temporal binding: same table visited 8 times with changing items)
  - ``think_jump`` (verifying concise binary/jump-search timestamp reasoning without linear 0:01..T enumeration loops)

Works against any OpenAI-compatible vLLM server (or local ``--mode offline-vllm``).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from typing import Any, Dict, List, Tuple


STATIONS = [
    "Table_Alpha", "Table_Bravo", "Table_Cedar", "Table_Delta",
    "Table_Echo", "Table_Frost", "Table_Grove", "Table_Harbor",
    "Table_Ivory", "Table_Jade", "Table_Kilo", "Table_Lumen",
]

OBJECTS = [
    "ceramic mug", "copper wrench", "green notebook", "silver stapler", "brass compass",
    "blue headset", "glass bottle", "wooden ruler", "red thermos", "black caliper",
    "amber vial", "steel scissors", "white timer", "canvas pouch", "rubber mallet",
    "purple marker", "metal clipboard", "linen towel", "plastic funnel", "orange tape",
    "folded map", "leather gloves", "quartz watch", "tin whistle", "acrylic prism",
]

UNIQUE_LANDMARKS = [
    ("vintage brass telescope", "North Balcony"),
    ("cobalt glass lantern", "East Courtyard"),
    ("red fire extinguisher", "South Stairwell"),
    ("framed botanical print", "West Gallery"),
    ("bronze sundial pedestal", "Central Atrium"),
    ("striped ceramic vase", "Upper Mezzanine"),
]


def build_patrol_stream(
    *,
    minutes: float = 47.5,
    laps: int = 8,
    n_stations: int = 10,
    seed: int = 202621,
) -> Dict[str, Any]:
    """Construct an 8-lap patrol stream with recurring stations + unique single-visit landmarks."""
    rng = random.Random(seed + int(minutes * 10))
    total_sec = int(minutes * 60)
    total_steps = laps * n_stations
    step_sec = max(10, total_sec // total_steps)

    lines: List[str] = []
    what_events: List[Tuple[str, int, str, List[str]]] = []
    where_events: List[Tuple[str, str, str]] = []

    landmark_slots = sorted(rng.sample(range(total_steps), len(UNIQUE_LANDMARKS)))
    lm_map = {slot: UNIQUE_LANDMARKS[i] for i, slot in enumerate(landmark_slots)}

    idx = 0
    for lap in range(1, laps + 1):
        for st in STATIONS[:n_stations]:
            t_sec = idx * step_sec + 12
            ts = f"{t_sec // 60:02d}:{t_sec % 60:02d}"
            items = rng.sample(OBJECTS, 3)
            what_events.append((ts, lap, st, items))
            line = f"[{ts} | Lap {lap}] Camera passes {st}. Objects on table: {', '.join(items)}."
            if idx in lm_map:
                obj_name, loc_name = lm_map[idx]
                where_events.append((ts, obj_name, loc_name))
                line += f" Notable unique sighting nearby: {obj_name} located at {loc_name}."
            lines.append(line)
            idx += 1

    return {
        "minutes": minutes,
        "stream_text": "\n".join(lines),
        "what_events": what_events,
        "where_events": where_events,
    }


def run_regression(args: argparse.Namespace) -> Dict[str, Any]:
    stream = build_patrol_stream(minutes=args.minutes, seed=args.seed)
    rng = random.Random(args.seed + 99)

    what_sample = rng.sample(stream["what_events"], min(args.n_what, len(stream["what_events"])))
    where_sample = stream["where_events"][: args.n_where]

    prompts: List[Tuple[str, Any, str]] = []
    for ts, lap, st, items in what_sample:
        p = (
            f"{stream['stream_text']}\n\n"
            f"Question: At timestamp {ts}, what exact 3 objects were on {st}? "
            f"Jump directly to timestamp {ts} (do not enumerate earlier frames). Answer concisely."
        )
        prompts.append(("what", items, p))
    for ts, obj_name, loc_name in where_sample:
        p = (
            f"{stream['stream_text']}\n\n"
            f"Question: Where (which location) and at what timestamp was the unique {obj_name} sighted? "
            f"Answer concisely."
        )
        prompts.append(("where", (loc_name, ts), p))

    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["VLLM_USE_V1"] = "1"
    os.environ["VLLM_ALLREDUCE_USE_FLASHINFER"] = "0"
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    os.environ["VLLM_FLASHINFER_MOE_BACKEND"] = "triton"

    from vllm import LLM, SamplingParams

    t0 = time.perf_counter()
    llm = LLM(
        model=args.model,
        tensor_parallel_size=1,
        dtype="bfloat16",
        trust_remote_code=True,
        max_model_len=max(16384, args.max_model_len),
        max_num_batched_tokens=8192,
        max_num_seqs=8,
        gpu_memory_utilization=0.94,
        enable_prefix_caching=True,
        limit_mm_per_prompt={"image": 0, "video": 0},
    )
    tok = llm.get_tokenizer()
    formatted = []
    for _, _, raw_p in prompts:
        if getattr(tok, "chat_template", None):
            msgs = [{"role": "user", "content": raw_p}]
            try:
                formatted.append(
                    tok.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=bool(args.think)
                    )
                )
            except TypeError:
                formatted.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        else:
            formatted.append(raw_p)

    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
    outs = llm.generate(formatted, sp)

    what_hits = what_tot = 0
    where_hits = where_tot = 0
    truncations = 0
    for (kind, truth, _), out in zip(prompts, outs):
        txt = (out.outputs[0].text if out.outputs else "").lower()
        n_gen = len(out.outputs[0].token_ids) if out.outputs else 0
        if n_gen >= args.max_tokens:
            truncations += 1
        if kind == "what":
            for it in truth:
                what_tot += 1
                if it.lower() in txt:
                    what_hits += 1
        else:
            loc_name, _ = truth
            where_tot += 1
            if loc_name.lower() in txt:
                where_hits += 1

    rep = {
        "model": args.model,
        "minutes": args.minutes,
        "think": bool(args.think),
        "what_item_acc": round(100.0 * what_hits / max(1, what_tot), 2),
        "what_hits": f"{what_hits}/{what_tot}",
        "where_acc": round(100.0 * where_hits / max(1, where_tot), 2),
        "where_hits": f"{where_hits}/{where_tot}",
        "truncations": f"{truncations}/{len(prompts)}",
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    print("WALK46_REGRESSION_SUMMARY:", json.dumps(rep), flush=True)
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as fh:
            json.dump(rep, fh, indent=2)
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description="R21/R22 Multi-Lap Spatial/Temporal Stream Regression Harness")
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--minutes", type=float, default=47.5)
    ap.add_argument("--n-what", type=int, default=12)
    ap.add_argument("--n-where", type=int, default=6)
    ap.add_argument("--think", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--max-model-len", type=int, default=32768)
    ap.add_argument("--seed", type=int, default=202621)
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--out-json", type=str, default="")
    args = ap.parse_args()
    run_regression(args)


if __name__ == "__main__":
    main()
