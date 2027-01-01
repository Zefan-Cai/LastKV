#!/usr/bin/env python3
"""Targeted v1.1 Retrofit Data Mixer for LongBench-v2 & ComplexConstraints (R12).

Generates clean, deterministic synthetic distillation prompts and ground-truth
verification targets across the three primary failure families identified in
``docs/FAILURE_ANALYSIS_LONGBENCH_COMPLEXCONSTRAINTS.md``:

  1. ``multihop_table_qa`` (35%): 3-hop cross-document entity linking + dense
     numerical table aggregation separated by long distractor passages.
  2. ``strict_rubric_constraints`` (25%): Multi-clause workplace prompts with
     strict section-ordering requirements and explicit negative-exclusion clauses.
  3. ``bounded_cot_csp`` (20% + 20% binary-jump): Constraint-satisfaction
     scheduling and long-log binary-jump search with explicit bounded-CoT
     early-commit targets to prevent 64K-token thinking overruns.

Example:
    python scripts/build_multihop_constraint_retrofit_mix.py \
        --out-jsonl /tmp/lastkv_v1_1_mix.jsonl --num-samples 200 --seed 42
"""

from __future__ import annotations

import argparse
import json
import os
import random
from typing import Dict, List


_DEPARTMENTS = ["Lighting", "Camera", "Sound", "Rigging", "Logistics", "Compliance"]
_CITIES = ["Seattle", "Denver", "Boston", "Austin", "Chicago", "Portland"]
_METRICS = ["Gross Margin", "Operating Cash", "Net Backlog", "Unit Yield"]


def _make_multihop_table_sample(rng: random.Random, idx: int, distractor_paras: int = 8) -> Dict:
    code_a = f"DOC-{idx:04d}-A"
    code_b = f"DOC-{idx:04d}-B"
    code_c = f"DOC-{idx:04d}-C"
    project = f"Project-{rng.choice(['Orion', 'Helios', 'Vega', 'Lyra', 'Altair'])}-{idx}"
    subsidiary = f"SubUnit-{rng.randint(10, 99)}"
    region = rng.choice(_CITIES)
    metric = rng.choice(_METRICS)

    rows = []
    target_val_q1 = rng.randint(120, 890)
    target_val_q4 = rng.randint(150, 980)
    rows.append((subsidiary, target_val_q1, target_val_q4))
    for k in range(5):
        other = f"SubUnit-{(int(subsidiary.split('-')[1]) + k + 7) % 89 + 10}"
        rows.append((other, rng.randint(100, 950), rng.randint(100, 950)))
    rng.shuffle(rows)

    table_lines = [f"| Unit | Q1 {metric} | Q4 {metric} |", "|---|---:|---:|"]
    for u, q1, q4 in rows:
        table_lines.append(f"| {u} | {q1} | {q4} |")

    filler = "\n".join(
        f"[Archive Section {p}] Quarterly operational notes for {rng.choice(_CITIES)} "
        f"division confirm routine inventory reconciliation batch #{rng.randint(1000, 9999)}."
        for p in range(distractor_paras)
    )

    prompt = (
        f"=== {code_a} (Executive Roster) ===\n"
        f"{project} is governed exclusively by subsidiary {subsidiary} headquartered in {region}.\n\n"
        f"{filler}\n\n"
        f"=== {code_b} (Regional Ledger) ===\n"
        + "\n".join(table_lines)
        + f"\n\n{filler}\n\n"
        f"=== {code_c} (Audit Instruction) ===\n"
        f"Compute the exact Q4 minus Q1 change in {metric} for the subsidiary governing {project}. "
        f"Output a single JSON object: {{\"subsidiary\": ..., \"delta\": <int>}}."
    )
    delta = target_val_q4 - target_val_q1
    reference = json.dumps({"subsidiary": subsidiary, "delta": delta})
    return {
        "id": f"r12_multihop_{idx:05d}",
        "category": "multihop_table_qa",
        "prompt": prompt,
        "reference_answer": reference,
        "checks": {
            "hops": 3,
            "expected_subsidiary": subsidiary,
            "expected_delta": delta,
        },
    }


def _make_strict_rubric_sample(rng: random.Random, idx: int) -> Dict:
    qualifying = [
        (f"#{rng.randint(10, 49)}", f"555-01{rng.randint(10, 99)}", rng.choice(_DEPARTMENTS))
        for _ in range(3)
    ]
    below_thresh = [
        (f"#{rng.randint(50, 99)}", f"555-02{rng.randint(10, 99)}", rng.choice(_DEPARTMENTS))
        for _ in range(4)
    ]
    old_hour = rng.choice([7, 8, 9])
    new_hour = old_hour + 3

    records = []
    for cid, phone, dept in qualifying:
        records.append(f"Staff {cid} ({dept}, phone {phone}): exposure_minutes={rng.randint(20, 45)} [MEETS THRESHOLD]")
    for cid, phone, dept in below_thresh:
        records.append(f"Staff {cid} ({dept}, phone {phone}): exposure_minutes={rng.randint(1, 10)} [BELOW THRESHOLD]")
    rng.shuffle(records)

    prompt = (
        "You must draft an operational response obeying EVERY structural and negative constraint:\n"
        "1. BEGIN the response immediately with a section titled '## Opening Memo' (no preamble before it).\n"
        f"2. State inside '## Opening Memo' that call time moves from {old_hour}:00 AM to {new_hour}:00 PM "
        "and explicitly write 'We believe operations will continue without a shutdown.'\n"
        "3. Follow with a second section titled '## Action List' containing ONLY the ID and phone number of "
        "staff who MEET the >=15-minute threshold.\n"
        "4. NEGATIVE CONSTRAINT: Do NOT mention, list, or reference any below-threshold staff IDs or "
        "departments anywhere inside '## Action List'.\n\n"
        "Source Log:\n" + "\n".join(records)
    )

    action_lines = "\n".join(f"- {cid}: {phone}" for cid, phone, _ in qualifying)
    reference = (
        "## Opening Memo\n"
        f"Tomorrow's general call time is pushed from {old_hour}:00 AM to {new_hour}:00 PM. "
        "We believe operations will continue without a shutdown.\n\n"
        "## Action List\n"
        f"{action_lines}"
    )
    return {
        "id": f"r12_rubric_{idx:05d}",
        "category": "strict_rubric_constraints",
        "prompt": prompt,
        "reference_answer": reference,
        "checks": {
            "must_start_with": "## Opening Memo",
            "required_phrase": "We believe operations will continue without a shutdown.",
            "must_include_ids": [c[0] for c in qualifying],
            "forbidden_ids": [c[0] for c in below_thresh],
            "pin_instruction_span": True,
        },
    }


def _make_bounded_cot_csp_sample(rng: random.Random, idx: int) -> Dict:
    staff = [f"Emp{k}" for k in range(1, 5)]
    certified = staff[:2]
    shift_days = ["Mon", "Tue", "Wed"]
    prompt = (
        "Assign exactly 1 certified lead and 1 support staff per day for Mon, Tue, Wed.\n"
        f"Certified leads: {', '.join(certified)}. Support pool: {', '.join(staff[2:])}.\n"
        "Rule: No person works more than 2 days. Keep reasoning concise (<=200 tokens) and emit "
        "a single valid JSON schedule without backtracking loops."
    )
    schedule = {
        "Mon": {"lead": certified[0], "support": staff[2]},
        "Tue": {"lead": certified[1], "support": staff[3]},
        "Wed": {"lead": certified[0], "support": staff[2]},
    }
    return {
        "id": f"r12_bounded_csp_{idx:05d}",
        "category": "bounded_cot_csp",
        "prompt": prompt,
        "reference_answer": json.dumps(schedule),
        "checks": {
            "max_thinking_tokens": 512,
            "days": shift_days,
            "certified_leads": certified,
        },
    }


def _make_repeated_entity_transition_sample(rng: random.Random, idx: int, n_laps: int = 8) -> Dict:
    """R21: 8-lap repeated-entity state log with explicit before->after intermediate transitions."""
    entities = ["Table_Alpha", "Table_Bravo", "Table_Cedar", "Table_Delta"]
    items_pool = [
        "ceramic mug", "copper wrench", "green notebook", "silver stapler",
        "brass compass", "blue headset", "glass bottle", "red thermos",
        "amber vial", "steel scissors", "canvas pouch", "quartz watch",
    ]
    log_lines: List[str] = []
    intermediate_transitions: List[Dict] = []
    last_state: Dict[str, tuple[str, int, List[str]]] = {}
    t_sec = 10
    for lap in range(1, n_laps + 1):
        for ent in entities:
            ts = f"{t_sec // 60:02d}:{t_sec % 60:02d}"
            curr = rng.sample(items_pool, 3)
            log_lines.append(f"[{ts} | Lap {lap}] {ent}: {', '.join(curr)}")
            if ent in last_state:
                p_ts, p_lap, p_val = last_state[ent]
                intermediate_transitions.append({
                    "entity": ent,
                    "prev_lap": p_lap,
                    "prev_ts": p_ts,
                    "prev_value": p_val,
                    "curr_lap": lap,
                    "curr_ts": ts,
                    "curr_value": curr,
                })
            last_state[ent] = (ts, lap, curr)
            t_sec += rng.randint(45, 75)

    target = rng.choice(intermediate_transitions[len(entities) :])
    prompt = (
        "Timestamped multi-lap inspection log:\n"
        + "\n".join(log_lines)
        + f"\n\nQuery: Using binary timestamp lookup (no frame-by-frame enumeration), "
        f"report BOTH the previous state (before) and updated state (after) for {target['entity']} "
        f"at {target['curr_ts']} (Lap {target['curr_lap']}). Output JSON with keys "
        "entity, prev_ts, before_items, curr_ts, after_items."
    )
    reference = json.dumps({
        "entity": target["entity"],
        "prev_ts": target["prev_ts"],
        "before_items": target["prev_value"],
        "curr_ts": target["curr_ts"],
        "after_items": target["curr_value"],
    })
    return {
        "id": f"r21_transition_{idx:05d}",
        "category": "repeated_entity_state_transitions",
        "prompt": prompt,
        "reference_answer": reference,
        "intermediate_transitions": intermediate_transitions,
        "checks": {
            "n_laps": n_laps,
            "n_intermediate_supervision_signals": len(intermediate_transitions),
            "target_entity": target["entity"],
            "target_ts": target["curr_ts"],
        },
    }


def build_targeted_mix(num_samples: int = 100, seed: int = 42, distractor_paras: int = 8) -> List[Dict]:
    """Generate the R12 + R21 targeted retrofit dataset with deterministic ratios."""
    rng = random.Random(seed)
    n_multihop = max(1, int(round(num_samples * 0.35)))
    n_rubric = max(1, int(round(num_samples * 0.25)))
    n_csp = max(1, int(round(num_samples * 0.20)))
    n_trans = max(1, num_samples - n_multihop - n_rubric - n_csp)

    samples: List[Dict] = []
    for i in range(n_multihop):
        samples.append(_make_multihop_table_sample(rng, i, distractor_paras=distractor_paras))
    for i in range(n_rubric):
        samples.append(_make_strict_rubric_sample(rng, i))
    for i in range(n_csp):
        samples.append(_make_bounded_cot_csp_sample(rng, i))
    for i in range(n_trans):
        samples.append(_make_repeated_entity_transition_sample(rng, i))

    rng.shuffle(samples)
    return samples[:num_samples]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build R12 targeted multi-hop & constraint retrofit mix.")
    parser.add_argument("--out-jsonl", type=str, required=True, help="Output JSONL file path.")
    parser.add_argument("--num-samples", type=int, default=300, help="Total synthetic samples to generate.")
    parser.add_argument("--distractor-paras", type=int, default=8, help="Distractor paragraphs per multi-hop doc.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    samples = build_targeted_mix(
        num_samples=args.num_samples,
        seed=args.seed,
        distractor_paras=args.distractor_paras,
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out_jsonl)), exist_ok=True)
    with open(args.out_jsonl, "w", encoding="utf-8") as f:
        for row in samples:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    counts: Dict[str, int] = {}
    for s in samples:
        counts[s["category"]] = counts.get(s["category"], 0) + 1
    print(f"Wrote {len(samples)} R12 retrofit samples to {args.out_jsonl}: {counts}")


if __name__ == "__main__":
    main()
