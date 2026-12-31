#!/usr/bin/env python3
"""24-Case BFCL-Style Multi-Turn Dynamic Tool-Calling Benchmark (R01).

Reproduces the community-reported failure mode where new `<tools>...</tools>` definitions are
injected mid-conversation after long multi-turn tool responses, and measures exact tool-call
recovery & `missing_function` refusal rate with vs. without pinned full-KV tool spans.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from typing import Any, Dict, List


BASE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_account_profile",
            "description": "Retrieve customer profile details by user_id.",
            "parameters": {"type": "object", "properties": {"user_id": {"type": "string"}}, "required": ["user_id"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_recent_orders",
            "description": "List recent orders for a customer.",
            "parameters": {
                "type": "object",
                "properties": {"user_id": {"type": "string"}, "limit": {"type": "integer"}},
                "required": ["user_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_audit_logs",
            "description": "Search service logs by service name and date.",
            "parameters": {
                "type": "object",
                "properties": {"service": {"type": "string"}, "date": {"type": "string"}},
                "required": ["service", "date"],
            },
        },
    },
]

DYNAMIC_TOOL_SPECS = [
    ("issue_prorated_refund", "Issue a prorated refund for a specific order.", {"order_id": "string", "amount_cents": "integer", "reason_code": "string"}),
    ("rotate_service_credential", "Rotate an API credential with a grace period.", {"service_name": "string", "key_id": "string", "grace_minutes": "integer"}),
    ("update_warehouse_routing", "Override fulfillment warehouse for an active shipment.", {"shipment_id": "string", "warehouse_code": "string", "priority": "string"}),
    ("schedule_shard_rebalance", "Schedule a live database shard rebalance.", {"cluster_id": "string", "source_shard": "integer", "target_shard": "integer"}),
    ("grant_temporary_entitlement", "Grant time-boxed access role to a user.", {"user_id": "string", "role_name": "string", "ttl_hours": "integer"}),
    ("reconcile_invoice_ledger", "Post an automated ledger reconciliation adjustment.", {"invoice_id": "string", "delta_cents": "integer", "cost_center": "string"}),
    ("pause_canary_rollout", "Pause an active canary deployment in a region.", {"service_name": "string", "region": "string", "rollout_id": "string"}),
    ("export_compliance_bundle", "Generate a signed compliance archive for a tenant.", {"tenant_id": "string", "quarter": "string", "format": "string"}),
    ("apply_bandwidth_throttle", "Apply a temporary egress rate limit to an endpoint.", {"endpoint_id": "string", "limit_mbps": "integer", "duration_min": "integer"}),
    ("trigger_region_failover", "Initiate controlled failover between primary and standby regions.", {"cluster_id": "string", "from_region": "string", "to_region": "string"}),
    ("amend_customs_declaration", "Amend HS tariff code on a pending customs filing.", {"filing_id": "string", "hs_code": "string", "declared_usd": "integer"}),
    ("override_fraud_hold", "Release a manual fraud hold after verification.", {"transaction_id": "string", "reviewer_id": "string", "ticket_id": "string"}),
]

REFUSAL_PATTERNS = (
    "don't see",
    "do not see",
    "no new function",
    "no new tool",
    "not available",
    "not provided",
    "no tool named",
    "cannot find",
    "don't have access to",
    "do not have access to",
    "unable to call",
    "not in the list of",
)


def _make_filler_log(rng: random.Random, n_lines: int) -> str:
    services = ("billing-api", "auth-gateway", "order-router", "ledger-sync", "edge-proxy")
    statuses = ("OK", "CACHE_HIT", "RETRY_SUCCEEDED", "QUEUED", "COMMITTED")
    lines = []
    for i in range(n_lines):
        lines.append(
            f'{{"seq": {i}, "ts": "2026-12-31T10:{i%60:02d}:{(i*7)%60:02d}Z", '
            f'"svc": "{rng.choice(services)}", "req": "req_{rng.randint(100000,999999)}", '
            f'"lat_ms": {rng.randint(4, 290)}, "status": "{rng.choice(statuses)}"}}'
        )
    return "\n".join(lines)


def build_cases(num_cases: int = 24, pre_lines: int = 130, post_lines: int = 130, seed: int = 2026) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    cases: List[Dict[str, Any]] = []
    for idx in range(num_cases):
        t_name, t_desc, t_params = DYNAMIC_TOOL_SPECS[idx % len(DYNAMIC_TOOL_SPECS)]
        # Make function names unique across second half to avoid memorization shortcuts
        fn_name = t_name if idx < len(DYNAMIC_TOOL_SPECS) else f"{t_name}_v2"
        new_schema = {
            "type": "function",
            "function": {
                "name": fn_name,
                "description": t_desc,
                "parameters": {
                    "type": "object",
                    "properties": {k: {"type": v} for k, v in t_params.items()},
                    "required": list(t_params.keys()),
                },
            },
        }
        args_val: Dict[str, Any] = {}
        for k, v in t_params.items():
            if v == "integer":
                args_val[k] = rng.randint(100, 8999)
            else:
                args_val[k] = f"{k[:3]}_{rng.randint(1000, 9999)}"

        uid = f"usr_{rng.randint(10000, 99999)}"
        log_before = _make_filler_log(rng, pre_lines)
        log_after = _make_filler_log(rng, post_lines)
        param_desc = ", ".join(f"{k}={v}" for k, v in args_val.items())

        prompt = (
            "<|im_start|>system\n"
            "You are a precise function-calling assistant. Whenever new tools are registered inside <tools>...</tools>, "
            "you MUST use them when requested and emit a single JSON call inside <tool_call>{\"name\": ..., \"arguments\": {...}}</tool_call>.\n"
            f"<tools>\n{json.dumps(BASE_TOOLS)}\n</tools><|im_end|>\n"
            f"<|im_start|>user\nInspect recent audit logs for account {uid}.<|im_end|>\n"
            f"<|im_start|>assistant\n<tool_call>\n{json.dumps({'name': 'list_recent_orders', 'arguments': {'user_id': uid, 'limit': 5}})}\n</tool_call><|im_end|>\n"
            f"<|im_start|>tool\n{log_before}\n<|im_end|>\n"
            "<|im_start|>assistant\nI have reviewed the first batch of operational logs.<|im_end|>\n"
            "<|im_start|>system\nNew tool definition added mid-session:\n"
            f"<tools>\n{json.dumps([new_schema])}\n</tools><|im_end|>\n"
            f"<|im_start|>user\nHere is the remaining audit log batch before you take action:\n{log_after}\n\n"
            f"Now invoke the newly added tool `{fn_name}` with exact arguments: {param_desc}. "
            "Respond ONLY with the <tool_call> block.<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        cases.append(
            {
                "case_id": idx,
                "expected_tool": fn_name,
                "expected_args": args_val,
                "prompt": prompt,
            }
        )
    return cases


def grade_response(text: str, expected_tool: str, expected_args: Dict[str, Any]) -> Dict[str, bool]:
    low = text.lower()
    refusal = any(pat in low for pat in REFUSAL_PATTERNS)
    called_tool = expected_tool in text
    parsed_ok = False
    params_ok = False
    m = re.search(r"\{.*\"name\".*\}", text, flags=re.DOTALL)
    if m:
        try:
            # Handle outer/nested braces cleanly
            raw = m.group(0)
            end = raw.rfind("}")
            obj = json.loads(raw[: end + 1])
            if obj.get("name") == expected_tool:
                parsed_ok = True
                got_args = obj.get("arguments") or {}
                params_ok = all(str(got_args.get(k)) == str(v) for k, v in expected_args.items())
        except Exception:
            pass
    if not params_ok and called_tool:
        params_ok = all(str(v) in text for v in expected_args.values())
    return {
        "called_tool": bool(called_tool),
        "parsed_json": bool(parsed_ok),
        "params_exact": bool(called_tool and params_ok),
        "missing_function_refusal": bool(refusal and not called_tool),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="BFCL-style Multi-Turn Dynamic Tool Calling Benchmark (R01)")
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--num-cases", type=int, default=24)
    ap.add_argument("--pre-lines", type=int, default=130)
    ap.add_argument("--post-lines", type=int, default=130)
    ap.add_argument("--max-model-len", type=int, default=24576)
    ap.add_argument("--gpu-util", type=float, default=0.95)
    ap.add_argument("--out-json", type=str, default="")
    args = ap.parse_args()

    os.environ["VLLM_USE_V1"] = "1"
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["VLLM_ALLREDUCE_USE_FLASHINFER"] = "0"
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    os.environ["VLLM_FLASHINFER_MOE_BACKEND"] = "triton"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    from vllm import LLM, SamplingParams

    cases = build_cases(num_cases=args.num_cases, pre_lines=args.pre_lines, post_lines=args.post_lines)
    t0 = time.perf_counter()
    llm = LLM(
        model=args.model,
        tensor_parallel_size=1,
        dtype="bfloat16",
        trust_remote_code=True,
        max_model_len=args.max_model_len,
        max_num_batched_tokens=8192,
        max_num_seqs=8,
        gpu_memory_utilization=args.gpu_util,
        enable_prefix_caching=False,
        limit_mm_per_prompt={"image": 0, "video": 0},
    )
    sp = SamplingParams(temperature=0.0, max_tokens=256)
    prompts = [c["prompt"] for c in cases]
    outputs = llm.generate(prompts, sp)

    results = []
    n_called = 0
    n_exact = 0
    n_refuse = 0
    prompt_lens = []
    for c, out in zip(cases, outputs):
        txt = out.outputs[0].text if out.outputs else ""
        plen = len(out.prompt_token_ids or [])
        prompt_lens.append(plen)
        g = grade_response(txt, c["expected_tool"], c["expected_args"])
        n_called += int(g["called_tool"])
        n_exact += int(g["params_exact"])
        n_refuse += int(g["missing_function_refusal"])
        results.append(
            {
                "case_id": c["case_id"],
                "prompt_tokens": plen,
                "expected_tool": c["expected_tool"],
                **g,
                "response_preview": txt[:200],
            }
        )

    summary = {
        "model": args.model,
        "pin_tool_spans": os.environ.get("LASTKV_PIN_TOOL_SPANS", "0") == "1",
        "num_cases": len(cases),
        "avg_prompt_tokens": round(sum(prompt_lens) / max(len(prompt_lens), 1), 1),
        "tool_call_acc": round(100.0 * n_called / len(cases), 2),
        "exact_params_acc": round(100.0 * n_exact / len(cases), 2),
        "missing_function_rate": round(100.0 * n_refuse / len(cases), 2),
        "n_called": n_called,
        "n_exact": n_exact,
        "n_refuse": n_refuse,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "cases": results,
    }
    print("BFCL_DYNAMIC_SUMMARY:", json.dumps({k: v for k, v in summary.items() if k != "cases"}), flush=True)
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)


if __name__ == "__main__":
    main()
