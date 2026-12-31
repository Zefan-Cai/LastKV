#!/usr/bin/env python3
"""Symmetric Evaluation for LastKV-Qwen3.5-4B (8L -> 1L [L23]) vs Stock Qwen3.5-4B (8L).

Evaluates 3 core capabilities symmetrically using real KV-cache autoregressive generation:
  1. Multi-Needle RULER (4K, 16K, 32K, 64K) across Head/Mid/Tail depths.
  2. Multi-Turn Dynamic Tool-Calling (R01: mid-conversation tool registry injection).
  3. 8-Lap Repeated-Entity Temporal Binding (R21: distinguishing same table across 8 laps).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from typing import Any, Dict, List, Tuple

import torch
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

from lastkv.models.qwen3_5.retrofit_qwen3_5 import load_lastkv_qwen3_5

FILLER_SENTENCES = [
    "Quarterly telemetry across distributed warehouse hubs confirmed stable throughput and balanced inventory turnover.",
    "Regional engineering briefings documented routine calibration checks across optical sensors and cooling manifolds.",
    "Operational summaries reviewed network routing latency, automated backup verification, and scheduled maintenance windows.",
    "Logistics dispatch bulletins archived shipment manifests, transit durations, and customs clearance confirmations.",
]

STATIONS = [
    "Table_Alpha", "Table_Bravo", "Table_Cedar", "Table_Delta",
    "Table_Echo", "Table_Frost", "Table_Grove", "Table_Harbor",
    "Table_Ivory", "Table_Jade",
]

OBJECTS = [
    "ceramic mug", "copper wrench", "green notebook", "silver stapler", "brass compass",
    "blue headset", "glass bottle", "wooden ruler", "red thermos", "black caliper",
    "amber vial", "steel scissors", "white timer", "canvas pouch", "rubber mallet",
    "purple marker", "metal clipboard", "linen towel", "plastic funnel", "orange tape",
    "folded map", "leather gloves", "quartz watch", "tin whistle", "acrylic prism",
]


def _build_filler(rng: random.Random, tok: Any, n_tokens: int) -> List[int]:
    ids: List[int] = []
    while len(ids) < n_tokens:
        s = rng.choice(FILLER_SENTENCES) + " "
        ids.extend(tok.encode(s, add_special_tokens=False))
    return ids[:n_tokens]


def _make_ruler_case(rng: random.Random, tok: Any, ctx_len: int, depth: float) -> Tuple[List[int], str]:
    key = f"MK-{rng.randint(100000, 999999)}"
    tag = rng.choice(["AURORA", "COBALT", "MERIDIAN", "QUARTZ", "SOLSTICE", "ZEPHYR"])
    needle = f"\n[ARCHIVE CATALOG ENTRY] The document tracking code for project {tag} is {key}.\n"
    question = (
        f"<|im_start|>user\nWhat is the exact document tracking code for project {tag} from the document above? "
        f"Reply with only the code.\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n"
    )
    needle_ids = tok.encode(needle, add_special_tokens=False)
    q_ids = tok.encode(question, add_special_tokens=False)
    avail = max(256, ctx_len - len(needle_ids) - len(q_ids))
    pre = int(avail * depth)
    post = avail - pre
    prompt_ids = _build_filler(rng, tok, pre) + needle_ids + _build_filler(rng, tok, post) + q_ids
    return prompt_ids, key


def _make_dynamic_tool_case(rng: random.Random, tok: Any, ctx_len: int) -> Tuple[List[int], str, str, Tuple[int, int]]:
    uid = f"usr_{rng.randint(10000, 99999)}"
    oid = f"ord_{rng.randint(100000, 999999)}"
    amt = rng.randint(250, 9500)
    tool_name = "issue_prorated_refund"
    base_tools = json.dumps([{"name": "list_recent_orders", "parameters": {"user_id": "string"}}])
    new_tool = json.dumps([{
        "type": "function",
        "function": {
            "name": tool_name,
            "description": "Issue a prorated refund for an order.",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string"}, "amount_cents": {"type": "integer"}},
                "required": ["order_id", "amount_cents"],
            },
        },
    }])
    head = (
        "<|im_start|>system\nYou are a function-calling assistant. Use any newly registered tools via <tool_call>.\n"
        f"<tools>{base_tools}</tools><|im_end|>\n"
        f"<|im_start|>user\nInspect orders for {uid} and order {oid}.<|im_end|>\n"
        "<|im_start|>tool\n"
    )
    mid = (
        "\n<|im_end|>\n"
        f"<|im_start|>system\nTool registry updated. New tool available:\n<tools>\n{new_tool}\n</tools><|im_end|>\n"
        "<|im_start|>user\nReview the additional log below:\n"
    )
    tail = (
        f"\nNow invoke {tool_name} with order_id={oid} and amount_cents={amt}.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n<tool_call>\n"
    )
    h_ids = tok.encode(head, add_special_tokens=False)
    m_ids = tok.encode(mid, add_special_tokens=False)
    t_ids = tok.encode(tail, add_special_tokens=False)
    rem = max(512, ctx_len - len(h_ids) - len(m_ids) - len(t_ids))
    f1 = int(rem * 0.45)
    f2 = rem - f1
    tool_start = len(h_ids) + f1
    tool_end = tool_start + len(m_ids)
    prompt_ids = h_ids + _build_filler(rng, tok, f1) + m_ids + _build_filler(rng, tok, f2) + t_ids
    return prompt_ids, tool_name, str(amt), (tool_start, tool_end)


def _make_repeated_entity_case(rng: random.Random, tok: Any, ctx_len: int) -> Tuple[List[int], List[str]]:
    events: List[Tuple[str, int, str, List[str]]] = []
    t_sec = 15
    for lap in range(1, 9):
        for st in STATIONS[:8]:
            its = rng.sample(OBJECTS, 3)
            events.append((f"{t_sec // 60:02d}:{t_sec % 60:02d}", lap, st, its))
            t_sec += 44
    target = rng.choice(events[16:-8])
    ts, lap, st, target_items = target
    ev_toks = [
        tok.encode(f"\n[LOG {e_ts} | Lap {e_lap}] {e_st}: {', '.join(e_its)}.\n", add_special_tokens=False)
        for e_ts, e_lap, e_st, e_its in events
    ]
    q = (
        f"<|im_start|>user\nFrom the 8-lap patrol log above, what exact 3 items were on {st} at timestamp {ts} (Lap {lap})? "
        f"Jump directly to timestamp {ts} and list the 3 items separated by commas.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n"
    )
    q_ids = tok.encode(q, add_special_tokens=False)
    rem = max(256, ctx_len - sum(len(x) for x in ev_toks) - len(q_ids))
    gap = rem // (len(ev_toks) + 1)
    seq: List[int] = []
    for et in ev_toks:
        if gap > 0:
            seq.extend(_build_filler(rng, tok, gap))
        seq.extend(et)
    seq.extend(q_ids)
    return seq[:ctx_len], target_items


@torch.no_grad()
def _generate_text(
    model: Any,
    tok: Any,
    prompt_ids: List[int],
    *,
    is_lastkv: bool,
    max_new_tokens: int = 32,
    pinned_spans: Any = None,
) -> str:
    device = next(model.parameters()).device
    x = torch.tensor(prompt_ids, dtype=torch.long, device=device).unsqueeze(0)
    if is_lastkv:
        seq, _ = model.prefill_and_generate(
            x,
            max_new_tokens=max_new_tokens,
            pinned_full_kv_spans=pinned_spans,
            eos_token_id=tok.eos_token_id,
        )
    else:
        seq = model.generate(
            x,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=tok.eos_token_id,
        )
    gen_ids = seq[0, x.shape[1] :].tolist()
    return tok.decode(gen_ids, skip_special_tokens=True)


def run_eval(args: argparse.Namespace) -> Dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.lastkv_model)
    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]

    results: Dict[str, Any] = {
        "lastkv_model": args.lastkv_model,
        "stock_model": args.stock_model,
        "lengths": lengths,
        "runs": {},
    }

    for label, path, is_lkv in [
        ("lastkv_1L", args.lastkv_model, True),
        ("stock_8L", args.stock_model, False),
    ]:
        t0 = time.perf_counter()
        if is_lkv:
            model = load_lastkv_qwen3_5(path, device=device, dtype=torch.bfloat16).eval()
            mem_rep = model.cache_memory_report(1, 131072, dtype=torch.bfloat16)
        else:
            model = Qwen3_5ForConditionalGeneration.from_pretrained(path, dtype=torch.bfloat16).to(device).eval()
            mem_rep = None

        rng = random.Random(args.seed)
        ruler_res: Dict[str, Any] = {}
        for ctx_len in lengths:
            hits = 0
            depths = [0.15, 0.40, 0.65, 0.85]
            for d in depths[: args.n_ruler]:
                p_ids, key = _make_ruler_case(rng, tok, ctx_len, d)
                txt = _generate_text(model, tok, p_ids, is_lastkv=is_lkv, max_new_tokens=20)
                if key in txt:
                    hits += 1
            n_cases = min(len(depths), args.n_ruler)
            ruler_res[str(ctx_len)] = {"hits": hits, "total": n_cases, "acc": round(100.0 * hits / max(1, n_cases), 2)}
            print(f"[{label}] RULER@{ctx_len}: {hits}/{n_cases} ({ruler_res[str(ctx_len)]['acc']}%)", flush=True)

        # R01 Dynamic Tool-Calling (default & pinned for LastKV)
        tool_hits = 0
        tool_pin_hits = 0
        for _ in range(args.n_tool):
            p_ids, t_name, amt, span = _make_dynamic_tool_case(rng, tok, 16384)
            txt = _generate_text(model, tok, p_ids, is_lastkv=is_lkv, max_new_tokens=48)
            if t_name in txt and amt in txt:
                tool_hits += 1
            if is_lkv:
                txt_p = _generate_text(model, tok, p_ids, is_lastkv=True, max_new_tokens=48, pinned_spans=[span])
                if t_name in txt_p and amt in txt_p:
                    tool_pin_hits += 1

        # R21 8-Lap Repeated-Entity Temporal Binding
        temp_item_hits = 0
        temp_item_total = 0
        for _ in range(args.n_temporal):
            p_ids, target_items = _make_repeated_entity_case(rng, tok, 16384)
            txt = _generate_text(model, tok, p_ids, is_lastkv=is_lkv, max_new_tokens=96).lower()
            for it in target_items:
                temp_item_total += 1
                if it.lower() in txt:
                    temp_item_hits += 1

        results["runs"][label] = {
            "load_and_eval_s": round(time.perf_counter() - t0, 1),
            "cache_report_128k": mem_rep,
            "ruler": ruler_res,
            "dynamic_tool_16k": {
                "hits": tool_hits,
                "total": args.n_tool,
                "acc": round(100.0 * tool_hits / max(1, args.n_tool), 2),
                "pinned_hits": tool_pin_hits if is_lkv else None,
                "pinned_acc": round(100.0 * tool_pin_hits / max(1, args.n_tool), 2) if is_lkv else None,
            },
            "repeated_entity_8lap_16k": {
                "item_hits": temp_item_hits,
                "item_total": temp_item_total,
                "item_acc": round(100.0 * temp_item_hits / max(1, temp_item_total), 2),
            },
        }
        print(f"EVAL_SUMMARY[{label}]:", json.dumps(results["runs"][label]), flush=True)
        del model
        torch.cuda.empty_cache()

    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2)
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Symmetric LastKV-Qwen3.5-4B (1L) vs Stock (8L) Evaluator")
    ap.add_argument("--lastkv-model", type=str, required=True)
    ap.add_argument("--stock-model", type=str, required=True)
    ap.add_argument("--lengths", type=str, default="4096,16384,32768,65536")
    ap.add_argument("--n-ruler", type=int, default=4)
    ap.add_argument("--n-tool", type=int, default=6)
    ap.add_argument("--n-temporal", type=int, default=6)
    ap.add_argument("--seed", type=int, default=20260401)
    ap.add_argument("--out-json", type=str, default="")
    args = ap.parse_args()
    run_eval(args)


if __name__ == "__main__":
    main()
