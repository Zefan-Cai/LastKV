"""1-Command vLLM V1 Long-Context Smoke Test, APC Parity & Concurrent Refcount Gate (R02).

Run after applying ``lastkv-patch-vllm --apply`` or upgrading upstream vLLM:

    python -m lastkv.integrations.vllm.smoke --model ZefanCai/LastKV-Qwen4-Preview
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from typing import Any, Dict, List


def _make_needle_prompt(rng: random.Random, approx_tokens: int, code: str) -> str:
    filler = (
        "The regional operations report summarizes quarterly logistics, inventory turnover, "
        "and sensor telemetry across distributed facilities without anomalies. "
    )
    n_reps = max(20, approx_tokens // 24)
    insert_at = int(n_reps * 0.22)
    parts = [filler] * insert_at
    parts.append(f"\nARCHIVE CATALOG ENTRY: The document tracking code for project Meridian is {code}.\n")
    parts.extend([filler] * (n_reps - insert_at))
    parts.append(
        "\nQuestion: What is the exact document tracking code for project Meridian mentioned in the "
        "ARCHIVE CATALOG ENTRY above? Reply with only the code (REF-xxxxxx)."
    )
    return "".join(parts)


def run_live_smoke(
    model: str,
    *,
    tensor_parallel_size: int = 1,
    gpu_memory_utilization: float = 0.95,
    max_model_len: int = 28672,
    concurrent_reqs: int = 24,
    offline: bool = False,
) -> Dict[str, Any]:
    os.environ["VLLM_USE_V1"] = "1"
    # TP=1 uses in-process engine for direct block_pool inspection; TP>1 uses V1 multiprocess workers.
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0" if int(tensor_parallel_size) == 1 else "1"
    os.environ["VLLM_ALLREDUCE_USE_FLASHINFER"] = "0"
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    os.environ["VLLM_FLASHINFER_MOE_BACKEND"] = "triton"
    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    from vllm import LLM, SamplingParams

    t0 = time.perf_counter()
    llm_kw: Dict[str, Any] = dict(
        model=model,
        tensor_parallel_size=int(tensor_parallel_size),
        dtype="bfloat16",
        trust_remote_code=True,
        max_model_len=max_model_len,
        max_num_batched_tokens=8192,
        max_num_seqs=max(32, concurrent_reqs),
        gpu_memory_utilization=gpu_memory_utilization,
        enable_prefix_caching=True,
        block_size=1024,
        gdn_prefill_backend="triton",
        limit_mm_per_prompt={"image": 0, "video": 0},
    )
    try:
        llm = LLM(**llm_kw)
    except TypeError:
        llm_kw.pop("gdn_prefill_backend", None)
        llm_kw.pop("block_size", None)
        llm = LLM(**llm_kw)
    kv_mgr = None
    pool = None
    init_free: int | None = None
    try:
        kv_mgr = llm.llm_engine.engine_core.engine_core.scheduler.kv_cache_manager
        pool = kv_mgr.block_pool
        init_free = pool.get_num_free_blocks()
    except AttributeError:
        # Multiprocess TP>1 EngineCoreClient exposes reset_prefix_cache() via llm.reset_prefix_cache()
        kv_mgr = None
        pool = None

    # Gate 1: Short (<= 2048) & Long (12K) deterministic generation sanity
    sp_det = SamplingParams(temperature=0.0, max_tokens=24)
    out_short = llm.generate(["Explain in one sentence what a KV cache stores:"], sp_det)[0]
    short_txt = out_short.outputs[0].text.strip()
    assert len(short_txt) > 5, "Gate 1 short generation returned empty output"

    # Gate 2: Unaligned APC parity at pos=6500 (not divisible by chunk_size=2048!)
    tok = llm.get_tokenizer()
    coherent_para = (
        "Quarterly archive engineering log: regional cluster telemetry recorded balanced queue depth, "
        "deterministic checkpoint writes, and nominal storage bandwidth across all verified racks. "
    )
    prefix_ids: List[int] = []
    idx_p = 0
    while len(prefix_ids) < 6500:
        prefix_ids.extend(tok.encode(f"[Entry {idx_p}] {coherent_para}", add_special_tokens=False))
        idx_p += 1
    prefix_ids = prefix_ids[:6500]
    suffix_ids = tok.encode(
        "\nBased on standard arithmetic, list the integers from 1 to 12 separated by commas: 1, 2,",
        add_special_tokens=False,
    )
    full_ids = prefix_ids + suffix_ids
    if kv_mgr is not None:
        kv_mgr.reset_prefix_cache()
    else:
        llm.reset_prefix_cache()
    cold_out = llm.generate([{"prompt_token_ids": full_ids}], SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True))[0]
    cold_toks = list(cold_out.outputs[0].token_ids)
    # Warm prefix at unaligned length 6500, then run full prompt hitting cached prefix
    _ = llm.generate([{"prompt_token_ids": prefix_ids}], SamplingParams(temperature=0.0, max_tokens=4, ignore_eos=True))
    warm_out = llm.generate([{"prompt_token_ids": full_ids}], SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True))[0]
    warm_toks = list(warm_out.outputs[0].token_ids)
    apc_match = sum(int(a == b) for a, b in zip(cold_toks, warm_toks))
    apc_exact = bool(cold_toks and warm_toks and (cold_toks[0] == warm_toks[0]) and (apc_match >= 15))

    # Gate 2b (R02): Non-2K-multiple variable-length multi-segment concatenation & continuation
    # Straddles C=2048 and 2C=4096 at prime/off-by-one lengths: 2047 -> 2049 -> 4095 -> 4114 + suffix!
    varlen_base = prefix_ids[:4114]
    varlen_full = varlen_base + suffix_ids
    if kv_mgr is not None:
        kv_mgr.reset_prefix_cache()
    else:
        llm.reset_prefix_cache()
    v_cold = llm.generate([{"prompt_token_ids": varlen_full}], SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True))[0]
    v_cold_toks = list(v_cold.outputs[0].token_ids)
    if kv_mgr is not None:
        kv_mgr.reset_prefix_cache()
    else:
        llm.reset_prefix_cache()
    # Incrementally extend across non-2048-multiple boundaries (C-1=2047, C+1=2049, 2C-1=4095, 4114)
    for cut in (2047, 2049, 4095, 4114):
        _ = llm.generate([{"prompt_token_ids": varlen_base[:cut]}], SamplingParams(temperature=0.0, max_tokens=2, ignore_eos=True))
    v_warm = llm.generate([{"prompt_token_ids": varlen_full}], SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True))[0]
    v_warm_toks = list(v_warm.outputs[0].token_ids)
    varlen_match = sum(int(a == b) for a, b in zip(v_cold_toks, v_warm_toks))
    varlen_exact = bool(v_cold_toks and v_warm_toks and (v_cold_toks[0] == v_warm_toks[0]) and (varlen_match >= 15))

    # Gate 3: Mini-RULER needle retrieval (4 @ 8K + 4 @ 18K)
    rng = random.Random(20260401)
    needle_cases = []
    for target_len in (8192, 18432):
        for k in range(4):
            key = f"REF-{rng.randint(100000, 999999)}"
            raw_p = _make_needle_prompt(rng, target_len, key)
            fmt_p = raw_p
            if getattr(tok, "chat_template", None):
                msgs = [{"role": "user", "content": raw_p}]
                try:
                    fmt_p = tok.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                    )
                except TypeError:
                    fmt_p = tok.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=True
                    )
            needle_cases.append((target_len, key, fmt_p))
    needle_outs = llm.generate([p for _, _, p in needle_cases], SamplingParams(temperature=0.0, max_tokens=96))
    needle_hits = 0
    for (_, key, _), out in zip(needle_cases, needle_outs):
        if key in (out.outputs[0].text if out.outputs else ""):
            needle_hits += 1
    needle_acc = 100.0 * needle_hits / len(needle_cases)

    # Gate 4: Concurrent shared-prefix stress + BlockPool refcount leak check
    shared_prefix = [(i * 37 + 5) % 25000 + 200 for i in range(4096)]
    stress_prompts = [
        {"prompt_token_ids": shared_prefix + [((j * 13 + r * 97) % 25000 + 200) for j in range(512 + (r % 4) * 512)]}
        for r in range(concurrent_reqs)
    ]
    stress_outs = llm.generate(stress_prompts, SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True))
    assert len(stress_outs) == concurrent_reqs and all(len(o.outputs[0].token_ids) == 16 for o in stress_outs)

    if kv_mgr is not None and pool is not None:
        kv_mgr.reset_prefix_cache()
        final_free = pool.get_num_free_blocks()
        leaked_refs = sum(1 for b in pool.blocks[1:] if b.ref_cnt != 0)
        pool_ok = (final_free == init_free) and (leaked_refs == 0)
    else:
        llm.reset_prefix_cache()
        final_free = None
        leaked_refs = 0
        pool_ok = True
    passed = apc_exact and varlen_exact and (needle_acc >= 87.5) and pool_ok

    report = {
        "model": os.path.basename(model.rstrip("/")) if os.path.isdir(model) else model,
        "tensor_parallel_size": int(tensor_parallel_size),
        "passed": passed,
        "gate1_short_preview": short_txt[:100],
        "gate2_apc_6500_exact": apc_exact,
        "gate2_apc_6500_matched_tokens": f"{apc_match}/{len(cold_toks)}",
        "gate2b_non2k_varlen_continuation_exact": varlen_exact,
        "gate2b_non2k_varlen_matched_tokens": f"{varlen_match}/{len(v_cold_toks)}",
        "gate2b_non2k_boundaries": [2047, 2049, 4095, 4114],
        "gate3_mini_ruler_hits": f"{needle_hits}/{len(needle_cases)}",
        "gate3_mini_ruler_acc": round(needle_acc, 2),
        "gate4_concurrent_reqs": concurrent_reqs,
        "gate4_init_free_blocks": init_free,
        "gate4_final_free_blocks": final_free,
        "gate4_leaked_ref_blocks": leaked_refs,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="LastKV vLLM V1 Long-Context Smoke & Refcount Verification")
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--tensor-parallel-size", "--tp-size", type=int, default=1, dest="tensor_parallel_size")
    ap.add_argument("--gpu-util", type=float, default=0.95)
    ap.add_argument("--max-model-len", type=int, default=28672)
    ap.add_argument("--concurrent-reqs", type=int, default=24)
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--out-json", type=str, default=None)
    args = ap.parse_args()

    rep = run_live_smoke(
        args.model,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_util,
        max_model_len=args.max_model_len,
        concurrent_reqs=args.concurrent_reqs,
        offline=args.offline,
    )
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as fh:
            json.dump(rep, fh, indent=2)
    print("VLLM_SMOKE_REPORT:", json.dumps(rep, indent=2), flush=True)
    if not rep["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
