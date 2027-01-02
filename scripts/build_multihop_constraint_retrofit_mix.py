#!/usr/bin/env python3
"""Targeted v1.1 Retrofit Data Mixer for LongBench-v2, ComplexConstraints, R21 & R01.

Generates deterministic synthetic distillation & regression prompts across six targeted families:
  1. ``multihop_table_qa`` (25%): 3-hop cross-document entity linking + dense numerical tables.
  2. ``strict_rubric_constraints`` (20%): Strict section-ordering & negative-exclusion clauses.
  3. ``bounded_cot_csp`` (15%): Bounded-CoT early-commit CSP scheduling.
  4. ``repeated_entity_state_transitions`` (20%, R21): Multi-lap repeated-entity logs featuring:
       - double-update querying the FIRST old value (anti-recency bias),
       - A->B->A rollback restoration across two entities queried jointly,
       - mixed ISO-8601, Unix-epoch seconds, and relative ("yesterday", "2 hours ago") timestamps,
       - binary-jump CoT lookup supervision (no frame-by-frame enumeration).
  5. ``single_unique_recall`` (10%, R21 guardrail): Single-occurrence event lookup tracked
     separately to guard against ~97% retention regression during temporal-binding training.
  6. ``early_and_dynamic_tool_call`` (10%, R01): Turn 0-1 early tool invocation + mid-thread
     dynamic tool-schema updates with explicit ``pinned_full_kv_spans`` character/token markers.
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


def _format_mixed_timestamp(rng: random.Random, base_epoch: int, offset_sec: int, style: str) -> str:
    """Render mixed ISO-8601, Unix-epoch, and relative timestamps to prevent format overfitting."""
    ts = base_epoch + offset_sec
    if style == "iso":
        hh = (offset_sec // 3600) % 24
        mm = (offset_sec // 60) % 60
        ss = offset_sec % 60
        return f"2026-11-14T{hh:02d}:{mm:02d}:{ss:02d}Z"
    if style == "unix":
        return f"epoch={ts}"
    mins = max(1, offset_sec // 60)
    if mins >= 1440:
        return "yesterday"
    if mins >= 60:
        return f"{mins // 60} hours ago"
    return f"{mins} minutes ago"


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
        f'Output a single JSON object: {{"subsidiary": ..., "delta": <int>}}.'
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
    """R21: Multi-lap repeated-entity binding with anti-recency probes (double-update + A->B->A rollback)."""
    entities = ["Table_Alpha", "Table_Bravo", "Table_Cedar", "Table_Delta"]
    items_pool = [
        "ceramic mug", "copper wrench", "green notebook", "silver stapler",
        "brass compass", "blue headset", "glass bottle", "red thermos",
        "amber vial", "steel scissors", "canvas pouch", "quartz watch",
    ]
    base_epoch = 1794614400 + idx * 100
    styles = ["iso", "unix", "relative"]
    log_lines: List[str] = []
    intermediate_transitions: List[Dict] = []
    entity_history: Dict[str, List[Dict]] = {e: [] for e in entities}

    probe_type = ("double_update_query_first_old", "aba_rollback_dual_entity", "before_after_transition")[idx % 3]

    # Inject structured A->B->A rollback pattern on Table_Alpha & Table_Bravo when selected
    alpha_orig = rng.sample(items_pool, 3)
    alpha_mid = rng.sample([x for x in items_pool if x not in alpha_orig], 3)
    bravo_updated = rng.sample(items_pool, 3)

    t_sec = 60
    for lap in range(1, n_laps + 1):
        for ent in entities:
            style = styles[(lap + entities.index(ent) + idx) % len(styles)]
            ts_str = _format_mixed_timestamp(rng, base_epoch, t_sec, style)
            if probe_type == "aba_rollback_dual_entity" and ent == "Table_Alpha":
                if lap == 2:
                    curr = list(alpha_orig)
                elif lap == 4:
                    curr = list(alpha_mid)
                elif lap == 7:
                    curr = list(alpha_orig)  # Explicit A -> B -> A rollback restoration!
                else:
                    curr = rng.sample(items_pool, 3)
            elif probe_type == "aba_rollback_dual_entity" and ent == "Table_Bravo" and lap == 6:
                curr = list(bravo_updated)
            else:
                curr = rng.sample(items_pool, 3)

            log_lines.append(f"[{ts_str} | Lap {lap}] {ent}: {', '.join(curr)}")
            rec = {"lap": lap, "ts": ts_str, "style": style, "value": curr}
            if entity_history[ent]:
                prev = entity_history[ent][-1]
                intermediate_transitions.append(
                    {
                        "entity": ent,
                        "prev_lap": prev["lap"],
                        "prev_ts": prev["ts"],
                        "prev_value": prev["value"],
                        "curr_lap": lap,
                        "curr_ts": ts_str,
                        "curr_value": curr,
                    }
                )
            entity_history[ent].append(rec)
            t_sec += rng.randint(55, 95)

    if probe_type == "double_update_query_first_old":
        # Entity updated multiple times, explicitly query the FIRST old value (anti-recency-bias!)
        ent = "Table_Cedar"
        first_rec = entity_history[ent][0]
        latest_rec = entity_history[ent][-1]
        prompt = (
            "Mixed-timestamp multi-lap inspection log:\n"
            + "\n".join(log_lines)
            + f"\n\nQuery (anti-recency check): {ent} changed across {n_laps} laps. Using binary timestamp jump "
            f"(do NOT enumerate all frames linearly), report the FIRST original value at {first_rec['ts']} (Lap 1) "
            f"and contrast it with the final Lap {n_laps} value. Output JSON with keys "
            "entity, first_ts, first_old_value, latest_value."
        )
        reference = json.dumps(
            {
                "entity": ent,
                "first_ts": first_rec["ts"],
                "first_old_value": first_rec["value"],
                "latest_value": latest_rec["value"],
            }
        )
    elif probe_type == "aba_rollback_dual_entity":
        # A->B->A rollback on Table_Alpha interleaved with Table_Bravo update, query BOTH jointly!
        a_l2 = entity_history["Table_Alpha"][1]
        a_l4 = entity_history["Table_Alpha"][3]
        a_l7 = entity_history["Table_Alpha"][6]
        b_l6 = entity_history["Table_Bravo"][5]
        prompt = (
            "Mixed-timestamp multi-lap inspection log:\n"
            + "\n".join(log_lines)
            + "\n\nQuery (A->B->A rollback + dual-entity check): Using binary jump lookup (no frame-by-frame scan), "
            f"verify whether Table_Alpha at Lap 7 ({a_l7['ts']}) rolled back to its Lap 2 state ({a_l2['ts']}) "
            f"after changing at Lap 4 ({a_l4['ts']}), AND report Table_Bravo's state at Lap 6 ({b_l6['ts']}). "
            "Output JSON with keys alpha_mid_lap4, alpha_restored_lap7, alpha_matches_lap2, bravo_lap6."
        )
        reference = json.dumps(
            {
                "alpha_mid_lap4": a_l4["value"],
                "alpha_restored_lap7": a_l7["value"],
                "alpha_matches_lap2": a_l7["value"] == a_l2["value"],
                "bravo_lap6": b_l6["value"],
            }
        )
    else:
        target = rng.choice(intermediate_transitions[len(entities) :])
        prompt = (
            "Mixed-timestamp multi-lap inspection log:\n"
            + "\n".join(log_lines)
            + f"\n\nQuery: Using binary timestamp lookup (no frame-by-frame enumeration), "
            f"report BOTH the previous state (before) and updated state (after) for {target['entity']} "
            f"at {target['curr_ts']} (Lap {target['curr_lap']}). Output JSON with keys "
            "entity, prev_ts, before_items, curr_ts, after_items."
        )
        reference = json.dumps(
            {
                "entity": target["entity"],
                "prev_ts": target["prev_ts"],
                "before_items": target["prev_value"],
                "curr_ts": target["curr_ts"],
                "after_items": target["curr_value"],
            }
        )

    return {
        "id": f"r21_{probe_type}_{idx:05d}",
        "category": "repeated_entity_state_transitions",
        "sub_probe": probe_type,
        "prompt": prompt,
        "reference_answer": reference,
        "intermediate_transitions": intermediate_transitions,
        "checks": {
            "n_laps": n_laps,
            "probe_type": probe_type,
            "timestamp_styles": ["iso", "unix", "relative"],
            "binary_jump_cot": True,
            "n_intermediate_supervision_signals": len(intermediate_transitions),
        },
    }


def _make_single_unique_recall_guardrail(rng: random.Random, idx: int) -> Dict:
    """R21 guardrail: single-occurrence event lookup tracked separately (~97% retention floor)."""
    unique_item = f"titanium-caliper-{idx:04d}"
    target_bay = f"Bay-{rng.randint(10, 99)}"
    lines = []
    insert_at = rng.randint(6, 20)
    for step in range(28):
        if step == insert_at:
            lines.append(f"[step={step:03d}] Inspector logged unique artifact {unique_item} stored at {target_bay}.")
        else:
            lines.append(
                f"[step={step:03d}] Routine corridor scan passed near sector {rng.choice(_CITIES)} "
                f"(ticket #{rng.randint(1000, 9999)})."
            )
    prompt = (
        "Single-pass warehouse log:\n"
        + "\n".join(lines)
        + f"\n\nWhere is {unique_item} located? Reply with JSON {{\"location\": \"...\"}}."
    )
    return {
        "id": f"r21_unique_guard_{idx:05d}",
        "category": "single_unique_recall",
        "prompt": prompt,
        "reference_answer": json.dumps({"location": target_bay}),
        "checks": {
            "guardrail_metric": "single_unique_recall",
            "expected_location": target_bay,
        },
    }


def _make_early_and_dynamic_tool_sample(rng: random.Random, idx: int) -> Dict:
    """R01: Turn 0-1 early tool-call + mid-thread dynamic tool schema injection (BFCL gap fix)."""
    repo = f"org/service-{rng.randint(10, 99)}"
    ticket = f"INC-{rng.randint(1000, 9999)}"
    new_tool = f"fetch_audit_trail_{idx % 5}"
    tool_header = (
        "<tools>\n"
        '[{"name": "get_service_status", "parameters": {"repo": "string"}},\n'
        ' {"name": "list_open_incidents", "parameters": {"repo": "string"}}]\n'
        "</tools>"
    )
    injected_tool_block = (
        "<tools>\n"
        f'[{{"name": "{new_tool}", "parameters": {{"ticket_id": "string", "include_diff": "boolean"}}}}]\n'
        "</tools>"
    )
    prompt = (
        f"System:\n{tool_header}\n\n"
        f"User (Turn 0): Check status for {repo} immediately using the registered tool.\n"
        f'Assistant (Turn 0): <tool_call>{{"name": "get_service_status", "arguments": {{"repo": "{repo}"}}}}</tool_call>\n'
        f'Tool (Turn 0): {{"repo": "{repo}", "healthy": false, "active_ticket": "{ticket}"}}\n\n'
        f"System (Turn 1 dynamic schema update):\n{injected_tool_block}\n"
        f"User (Turn 1): A new tool `{new_tool}` was just enabled. Call it for `{ticket}` with `include_diff=true`."
    )
    reference = json.dumps({"name": new_tool, "arguments": {"ticket_id": ticket, "include_diff": True}})
    span0_start = prompt.index(tool_header)
    span1_start = prompt.index(injected_tool_block)
    return {
        "id": f"r01_dynamic_tool_{idx:05d}",
        "category": "early_and_dynamic_tool_call",
        "prompt": prompt,
        "reference_answer": reference,
        "checks": {
            "turn0_tool_called": "get_service_status",
            "turn1_dynamic_tool": new_tool,
            "pinned_char_spans": [
                [span0_start, span0_start + len(tool_header)],
                [span1_start, span1_start + len(injected_tool_block)],
            ],
        },
    }


def build_targeted_mix(num_samples: int = 120, seed: int = 42, distractor_paras: int = 8) -> List[Dict]:
    """Generate the combined R12 + R21 + R01 targeted retrofit dataset with deterministic ratios."""
    rng = random.Random(seed)
    n_multihop = max(1, int(round(num_samples * 0.25)))
    n_rubric = max(1, int(round(num_samples * 0.20)))
    n_csp = max(1, int(round(num_samples * 0.15)))
    n_trans = max(3, int(round(num_samples * 0.20)))
    n_unique = max(1, int(round(num_samples * 0.10)))
    n_tools = max(1, num_samples - n_multihop - n_rubric - n_csp - n_trans - n_unique)

    samples: List[Dict] = []
    for i in range(n_multihop):
        samples.append(_make_multihop_table_sample(rng, i, distractor_paras=distractor_paras))
    for i in range(n_rubric):
        samples.append(_make_strict_rubric_sample(rng, i))
    for i in range(n_csp):
        samples.append(_make_bounded_cot_csp_sample(rng, i))
    for i in range(n_trans):
        samples.append(_make_repeated_entity_transition_sample(rng, i))
    for i in range(n_unique):
        samples.append(_make_single_unique_recall_guardrail(rng, i))
    for i in range(n_tools):
        samples.append(_make_early_and_dynamic_tool_sample(rng, i))

    rng.shuffle(samples)
    return samples[:num_samples]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build R12+R21+R01 targeted retrofit mix.")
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
    print(f"Wrote {len(samples)} R12+R21+R01 retrofit samples to {args.out_jsonl}: {counts}")


if __name__ == "__main__":
    main()
