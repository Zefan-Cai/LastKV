#!/usr/bin/env python3
"""Build open-source long-context + needle + multi-turn dynamic-tool JSONLs for LastKV-Qwen3.5 training."""

from __future__ import annotations

import argparse
import json
import os
import random
from typing import List

from huggingface_hub import HfApi, hf_hub_download
from transformers import AutoTokenizer


WORDS = [
    "aurora", "cobalt", "meridian", "quartz", "solstice", "zephyr", "obsidian", "vermilion",
    "halcyon", "kestrel", "saffron", "cascade", "prism", "velvet", "zenith", "granite",
    "cygnus", "terracotta", "indigo", "mariner", "phosphor", "citadel", "nebula", "labyrinth",
]

BASE_TOOLS = [
    {
        "name": "get_account_profile",
        "description": "Look up customer profile by user_id.",
        "parameters": {"type": "object", "properties": {"user_id": {"type": "string"}}, "required": ["user_id"]},
    },
    {
        "name": "list_recent_orders",
        "description": "List recent orders for a customer.",
        "parameters": {
            "type": "object",
            "properties": {"user_id": {"type": "string"}, "limit": {"type": "integer"}},
            "required": ["user_id"],
        },
    },
    {
        "name": "search_audit_logs",
        "description": "Search operational logs by service and date.",
        "parameters": {
            "type": "object",
            "properties": {"service": {"type": "string"}, "date": {"type": "string"}},
            "required": ["service", "date"],
        },
    },
]

DYNAMIC_TOOLS = [
    ("issue_prorated_refund", "Issue a prorated refund for an order item.", {"order_id": "string", "amount_cents": "integer", "reason_code": "string"}),
    ("rotate_service_credential", "Rotate an API credential with grace window.", {"service_name": "string", "key_id": "string", "grace_minutes": "integer"}),
    ("update_warehouse_routing", "Override fulfillment warehouse for a shipment.", {"shipment_id": "string", "warehouse_code": "string", "priority": "string"}),
    ("schedule_shard_rebalance", "Schedule a live database shard rebalance.", {"cluster_id": "string", "source_shard": "integer", "target_shard": "integer"}),
    ("grant_temporary_entitlement", "Grant time-boxed access entitlement to a user.", {"user_id": "string", "role_name": "string", "ttl_hours": "integer"}),
    ("reconcile_invoice_ledger", "Post an automated ledger reconciliation adjustment.", {"invoice_id": "string", "delta_cents": "integer", "cost_center": "string"}),
]

STATIONS = [
    "Table_Alpha", "Table_Bravo", "Table_Cedar", "Table_Delta", "Table_Echo", "Table_Frost",
    "Table_Grove", "Table_Harbor", "Table_Ivory", "Table_Jade", "Table_Kilo", "Table_Lumen",
]

OBJECTS = [
    "ceramic mug", "copper wrench", "green notebook", "silver stapler", "brass compass",
    "blue headset", "glass bottle", "wooden ruler", "red thermos", "black caliper",
    "amber vial", "steel scissors", "white timer", "canvas pouch", "rubber mallet",
    "purple marker", "metal clipboard", "linen towel", "plastic funnel", "orange tape",
    "folded map", "leather gloves", "quartz watch", "tin whistle", "acrylic prism",
    "graphite pencil", "velvet case", "chrome flashlight", "bamboo brush", "cobalt keycard",
]


def _format_messages(msgs: list) -> str:
    parts: List[str] = []
    for m in msgs or []:
        role = m.get("role", "user")
        content = (m.get("content") or "").strip()
        if content:
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")
    return "\n".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build open-source long-context datasets for Qwen3.5 LastKV training")
    ap.add_argument("--model-path", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--seed", type=int, default=20261231)
    ap.add_argument("--only-lengths", type=str, default="", help="Optional comma-separated lengths (e.g. 65536)")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model_path)
    os.makedirs(args.out_dir, exist_ok=True)
    docs: List[str] = []

    try:
        import pyarrow.parquet as pq

        api = HfApi()
        fw_files = [
            f
            for f in api.list_repo_files("HuggingFaceFW/fineweb-edu", repo_type="dataset")
            if "sample/10BT/" in f and f.endswith(".parquet")
        ]
        if fw_files:
            p = hf_hub_download("HuggingFaceFW/fineweb-edu", fw_files[0], repo_type="dataset")
            tbl = pq.read_table(p, columns=["text"])
            for t in tbl.column("text").to_pylist():
                if t and len(t) >= 2000:
                    docs.append(t.strip())
                if len(docs) >= 2500:
                    break
            print(f"Loaded {len(docs)} fineweb-edu docs from {fw_files[0]}", flush=True)

        try:
            la_files = [
                f
                for f in api.list_repo_files("THUDM/LongAlign-10k", repo_type="dataset")
                if f.endswith(".jsonl") or f.endswith(".parquet")
            ]
            if la_files:
                lp = hf_hub_download("THUDM/LongAlign-10k", la_files[0], repo_type="dataset")
                c_la = 0
                if lp.endswith(".jsonl"):
                    with open(lp, "r", encoding="utf-8") as fh:
                        for line in fh:
                            obj = json.loads(line)
                            txt = _format_messages(obj.get("messages") or [])
                            if len(txt) >= 6000:
                                docs.append(txt)
                                c_la += 1
                            if c_la >= 600:
                                break
                else:
                    lt = pq.read_table(lp)
                    if "messages" in lt.column_names:
                        for msgs in lt.column("messages").to_pylist():
                            txt = _format_messages(msgs or [])
                            if len(txt) >= 6000:
                                docs.append(txt)
                                c_la += 1
                            if c_la >= 600:
                                break
                print(f"Loaded {c_la} LongAlign-10k docs", flush=True)
        except Exception as e2:
            print(f"LongAlign optional skip: {e2}", flush=True)
    except Exception as e:
        print(f"Parquet fetch note: {e}", flush=True)

    if len(docs) < 100:
        for root in (os.path.dirname(os.path.dirname(os.path.abspath(__file__))), args.model_path):
            for dp, _, fns in os.walk(root):
                for fn in fns:
                    if fn.endswith((".py", ".md", ".txt")):
                        try:
                            t = open(os.path.join(dp, fn), "r", errors="ignore").read()
                            if len(t) > 1000:
                                docs.append(t)
                        except Exception:
                            pass

    rng = random.Random(args.seed)
    rng.shuffle(docs)
    tok_docs: List[List[int]] = []
    for d in docs:
        ids = tok.encode(d[:120000], add_special_tokens=False)
        if len(ids) >= 256:
            tok_docs.append(ids)
    print(f"Tokenized {len(tok_docs)} docs, total tokens={sum(len(t) for t in tok_docs) / 1e6:.2f}M", flush=True)

    def sample_filler(n_toks: int) -> List[int]:
        out: List[int] = []
        while len(out) < n_toks:
            d = rng.choice(tok_docs)
            need = n_toks - len(out)
            if len(d) > need + 64:
                st = rng.randint(0, len(d) - need)
                out.extend(d[st : st + need])
            else:
                out.extend(d)
        return out[:n_toks]

    def make_needle(seq_len: int) -> List[int]:
        n_needles = rng.randint(3, 6)
        keys = rng.sample(WORDS, n_needles)
        vals = [f"{rng.randint(100000, 999999)}-{rng.choice(WORDS)[:3].upper()}" for _ in range(n_needles)]
        chain_vars = [f"VAR_{chr(65 + i)}" for i in range(4)]
        chain_val = str(rng.randint(10000, 99999))
        facts = [f"\n[MEMO #{i + 1}] The secret passcode for project {k} is {v}.\n" for i, (k, v) in enumerate(zip(keys, vals))]
        facts.append(f"\n[TRACE] Assign {chain_vars[0]} = {chain_val}. ")
        for i in range(1, len(chain_vars)):
            facts.append(f"\n[TRACE] Copy {chain_vars[i]} = {chain_vars[i - 1]}. ")

        qa_lines = ["<|im_start|>user\nAnswer every question precisely using the earlier memos and traces:\n"]
        ans_lines = ["<|im_start|>assistant\n"]
        for k, v in zip(keys, vals):
            qa_lines.append(f"- What is the secret passcode for project {k}?\n")
            ans_lines.append(f"- Project {k}: {v}\n")
        qa_lines.append(f"- What is the final numeric value of {chain_vars[-1]}?\n<|im_end|>\n")
        ans_lines.append(f"- {chain_vars[-1]} = {chain_val}\n<|im_end|>")
        tail_ids = tok.encode("".join(qa_lines) + "".join(ans_lines), add_special_tokens=False)

        budget = seq_len - len(tail_ids)
        fact_toks = [tok.encode(f, add_special_tokens=False) for f in facts]
        filler_budget = max(256, budget - sum(len(ft) for ft in fact_toks))
        cuts = sorted(rng.randint(0, filler_budget) for _ in range(len(fact_toks)))
        gap_lens = [cuts[0]] + [cuts[i] - cuts[i - 1] for i in range(1, len(cuts))] + [filler_budget - cuts[-1]]

        seq: List[int] = []
        for i, ft in enumerate(fact_toks):
            seq.extend(sample_filler(gap_lens[i]))
            seq.extend(ft)
        seq.extend(sample_filler(gap_lens[-1]))
        seq.extend(tail_ids)
        return seq[:seq_len]

    def make_dynamic_tool(seq_len: int) -> List[int]:
        uid = f"usr_{rng.randint(10000, 99999)}"
        oid = f"ord_{rng.randint(100000, 999999)}"
        svc = rng.choice(["billing-api", "auth-gateway", "fulfillment-core", "ledger-sync"])
        t_name, t_desc, t_params = rng.choice(DYNAMIC_TOOLS)
        new_tool_schema = {
            "type": "function",
            "function": {
                "name": t_name,
                "description": t_desc,
                "parameters": {
                    "type": "object",
                    "properties": {k: {"type": v} for k, v in t_params.items()},
                    "required": list(t_params.keys()),
                },
            },
        }
        args_val = {}
        for k, v in t_params.items():
            if v == "integer":
                args_val[k] = rng.randint(10, 9500)
            elif "user" in k:
                args_val[k] = uid
            elif "order" in k or "shipment" in k or "invoice" in k:
                args_val[k] = oid
            elif "service" in k or "cluster" in k:
                args_val[k] = svc
            else:
                args_val[k] = f"{rng.choice(WORDS)}_{rng.randint(10, 99)}"

        call1 = json.dumps({"name": "list_recent_orders", "arguments": {"user_id": uid, "limit": 10}})
        call2 = json.dumps({"name": t_name, "arguments": args_val})
        base_tools_s = json.dumps(BASE_TOOLS)
        new_tools_s = json.dumps([new_tool_schema])
        params_s = ", ".join(f"{k}={v}" for k, v in args_val.items())

        header = (
            "<|im_start|>system\nYou are a reliable function-calling assistant. Always inspect any newly provided <tools> definitions and invoke matching tools via <tool_call>.\n"
            f"<tools>\n{base_tools_s}\n</tools><|im_end|>\n"
            f"<|im_start|>user\nPlease inspect account {uid} and recent logs for {svc} around order {oid}.<|im_end|>\n"
            f"<|im_start|>assistant\n<tool_call>\n{call1}\n</tool_call><|im_end|>\n"
            "<|im_start|>tool\n"
        )
        mid_a = (
            "\n<|im_end|>\n"
            f"<|im_start|>system\nTool registry updated. New available tool:\n<tools>\n{new_tools_s}\n</tools><|im_end|>\n"
            "<|im_start|>user\nHere is the supplementary audit log before executing:\n"
        )
        mid_b = (
            f"\nNow call the newly registered tool with exact parameters: {params_s}.<|im_end|>\n"
            f"<|im_start|>assistant\n<tool_call>\n{call2}\n</tool_call><|im_end|>"
        )
        head_ids = tok.encode(header, add_special_tokens=False)
        ma_ids = tok.encode(mid_a, add_special_tokens=False)
        mb_ids = tok.encode(mid_b, add_special_tokens=False)
        rem = max(512, seq_len - len(head_ids) - len(ma_ids) - len(mb_ids))
        f1 = int(rem * 0.55)
        f2 = rem - f1
        return (head_ids + sample_filler(f1) + ma_ids + sample_filler(f2) + mb_ids)[:seq_len]

    def make_repeated_entity_temporal(seq_len: int) -> tuple[List[int], List[List[int]]]:
        """R21: 8-lap repeated-entity temporal binding with explicit before->after
        intermediate state-transition supervision spans + binary-jump CoT."""
        n_laps = 8
        n_stations = rng.randint(10, 12)
        stations = STATIONS[:n_stations]
        total_visits = n_laps * n_stations
        step_sec = max(15, int(2850 // total_visits))
        events: List[tuple[int, int, str, List[str], tuple[int, int, List[str]] | None]] = []
        last_seen: dict[str, tuple[int, int, List[str]]] = {}
        t_sec = rng.randint(5, 25)
        for lap in range(1, n_laps + 1):
            for st in stations:
                items = rng.sample(OBJECTS, 3)
                prev = last_seen.get(st)
                events.append((t_sec, lap, st, items, prev))
                last_seen[st] = (t_sec, lap, items)
                t_sec += step_sec + rng.randint(-4, 4)

        def _fmt_ts(sec: int) -> str:
            return f"{sec // 60:02d}:{sec % 60:02d}"

        # Pick 2 distinct query events on repeated stations from different laps
        q_idxs = sorted(rng.sample(range(n_stations, len(events)), 2))
        q1_t, q1_lap, q1_st, q1_items, q1_prev = events[q_idxs[0]]
        q2_t, q2_lap, q2_st, q2_items, q2_prev = events[q_idxs[1]]
        mid_ev = events[len(events) // 2]

        # Build explicit before->after state-transition supervision tokens at every revisit
        event_chunks: List[tuple[List[int], List[int]]] = []
        for ts, lap, st, its, prev in events:
            obs_s = f"\n[LOG {_fmt_ts(ts)} | Lap {lap}] Inspecting {st}: items present = {', '.join(its)}.\n"
            obs_ids = tok.encode(obs_s, add_special_tokens=False)
            if prev is not None:
                p_ts, p_lap, p_its = prev
                delta_s = (
                    f"[STATE_TRANSITION {_fmt_ts(ts)} | {st}] "
                    f"before@{_fmt_ts(p_ts)} (Lap {p_lap}): {', '.join(p_its)} -> "
                    f"after@{_fmt_ts(ts)} (Lap {lap}): {', '.join(its)}.\n"
                )
                delta_ids = tok.encode(delta_s, add_special_tokens=False)
            else:
                delta_ids = []
            event_chunks.append((obs_ids, delta_ids))

        # Concise jump-search / binary-timestamp-localization CoT + explicit before/after recall
        q1_prev_s = f"{', '.join(q1_prev[2])} (at {_fmt_ts(q1_prev[0])})" if q1_prev else "none"
        q2_prev_s = f"{', '.join(q2_prev[2])} (at {_fmt_ts(q2_prev[0])})" if q2_prev else "none"
        qa_tail = (
            "<|im_start|>user\n"
            "Based strictly on the timestamped patrol log above:\n"
            f"1) At {_fmt_ts(q1_t)}, what changed on {q1_st} (state BEFORE vs AFTER)?\n"
            f"2) At {_fmt_ts(q2_t)}, what changed on {q2_st} (state BEFORE vs AFTER)?\n"
            "Jump directly to each target timestamp rather than listing every frame chronologically.<|im_end|>\n"
            "<|im_start|>assistant\n"
            "<think>\n"
            f"Use binary timestamp localization instead of enumerating all {len(events)} entries.\n"
            f"- Log spans {_fmt_ts(events[0][0])} to {_fmt_ts(events[-1][0])}, midpoint {_fmt_ts(mid_ev[0])} (Lap {mid_ev[1]}).\n"
            f"- Target 1 ({_fmt_ts(q1_t)}, {q1_st}, Lap {q1_lap}): before={q1_prev_s} -> after={', '.join(q1_items)}.\n"
            f"- Target 2 ({_fmt_ts(q2_t)}, {q2_st}, Lap {q2_lap}): before={q2_prev_s} -> after={', '.join(q2_items)}.\n"
            "</think>\n"
            f"1) At {_fmt_ts(q1_t)} (Lap {q1_lap}), {q1_st} transitioned from [{q1_prev_s}] to [{', '.join(q1_items)}].\n"
            f"2) At {_fmt_ts(q2_t)} (Lap {q2_lap}), {q2_st} transitioned from [{q2_prev_s}] to [{', '.join(q2_items)}].<|im_end|>"
        )
        tail_ids = tok.encode(qa_tail, add_special_tokens=False)
        total_ev_toks = sum(len(o) + len(d) for o, d in event_chunks)
        filler_budget = max(256, seq_len - len(tail_ids) - total_ev_toks)
        per_gap = filler_budget // (len(event_chunks) + 1)

        seq: List[int] = []
        transition_spans: List[List[int]] = []
        for obs_ids, delta_ids in event_chunks:
            if per_gap > 0:
                seq.extend(sample_filler(per_gap))
            seq.extend(obs_ids)
            if delta_ids:
                t_start = len(seq)
                seq.extend(delta_ids)
                t_end = min(len(seq), seq_len)
                if t_start < seq_len:
                    transition_spans.append([t_start, t_end])
        rem_fill = max(0, seq_len - len(seq) - len(tail_ids))
        if rem_fill > 0:
            seq.extend(sample_filler(rem_fill))
        tail_start = len(seq)
        seq.extend(tail_ids)
        if tail_start < seq_len:
            transition_spans.append([tail_start, min(len(seq), seq_len)])
        return seq[:seq_len], transition_spans

    def write_mix(filename: str, seq_len: int, n_total: int) -> None:
        if args.only_lengths:
            wanted = {int(x) for x in args.only_lengths.split(",") if x.strip()}
            if seq_len not in wanted:
                return
        path = os.path.join(args.out_dir, filename)
        n_doc = int(n_total * 0.35)
        n_temporal = int(n_total * 0.25)
        n_needle = int(n_total * 0.20)
        n_tool = n_total - n_doc - n_temporal - n_needle
        items = [{"kind": "doc", "input_ids": sample_filler(seq_len)} for _ in range(n_doc)]
        for _ in range(n_temporal):
            t_ids, t_spans = make_repeated_entity_temporal(seq_len)
            items.append({
                "kind": "repeated_entity_temporal",
                "input_ids": t_ids,
                "transition_spans": t_spans,
            })
        items += [{"kind": "needle", "input_ids": make_needle(seq_len)} for _ in range(n_needle)]
        items += [{"kind": "dynamic_tool", "input_ids": make_dynamic_tool(seq_len)} for _ in range(n_tool)]
        rng.shuffle(items)
        with open(path, "w", encoding="utf-8") as fh:
            for it in items:
                fh.write(json.dumps(it) + "\n")
        print(
            f"WROTE {path}: {len(items)} seqs x {seq_len} tok "
            f"(doc={n_doc}, temporal={n_temporal}, needle={n_needle}, tool={n_tool})",
            flush=True,
        )

    write_mix("qwen35_train_16k.jsonl", 16384, 320)
    write_mix("qwen35_train_32k.jsonl", 32768, 160)
    write_mix("qwen35_train_64k.jsonl", 65536, 80)
    print("ALL_DATASETS_READY", flush=True)


if __name__ == "__main__":
    main()
