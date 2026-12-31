#!/usr/bin/env python3
"""Synchronous Steady-State Decode, p99 ITL, Iso-SLO, APC & B=1 1M Benchmark for vLLM V1 (R03).

Design invariants for exact, artifact-free H100/H200 benchmarking:
  1. Forces ``VLLM_ENABLE_V1_MULTIPROCESSING=0`` so ``engine.step()`` executes 100% synchronously
     in-process with direct inspection of ``sched.running`` and ``sched.waiting``, eliminating
     ZMQ async-buffering artifacts and capturing exact per-step ITL distributions (p50/p95/p99).
  2. Isolates each context length / suite in a fresh Python subprocess to guarantee zero residual
     GPU memory leak between runs.

Suites (`--suite`):
  - ``steady`` (default): original steady-state decode throughput & KV memory-wall sweep.
  - ``burst_itl``: streaming decode tail latency (p50/p95/p99 ITL) under burst tool-return prefills.
  - ``iso_slo``: max concurrency under identical p99 ITL SLOs (60 ms / 100 ms) at 128K / 256K.
  - ``apc_mixed``: Prefix Caching (APC) with 32K shared prefix + mixed 8K-64K suffixes.
  - ``b1_extreme``: B=1 latency, throughput & preemption-recovery from 128K up to 1M on 1x GPU.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import subprocess
import sys
import time
from typing import Any


def _configure_sync_vllm_env(offline: bool = False) -> None:
    os.environ["VLLM_USE_V1"] = "1"
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["VLLM_ALLREDUCE_USE_FLASHINFER"] = "0"
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    os.environ["VLLM_FLASHINFER_MOE_BACKEND"] = "triton"
    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil((p / 100.0) * len(s))) - 1))
    return round(float(s[idx]), 2)


def _itl_stats(step_ms_list: list[float]) -> dict[str, float]:
    if not step_ms_list:
        return {"p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "max_ms": 0.0, "mean_ms": 0.0}
    return {
        "p50_ms": _pct(step_ms_list, 50.0),
        "p95_ms": _pct(step_ms_list, 95.0),
        "p99_ms": _pct(step_ms_list, 99.0),
        "max_ms": round(max(step_ms_list), 2),
        "mean_ms": round(sum(step_ms_list) / len(step_ms_list), 2),
    }


def _get_sched_state(engine) -> tuple[int, int, int, bool]:
    sched = engine.engine_core.engine_core.scheduler
    running = list(sched.running)
    waiting = list(sched.waiting)
    n_run = len(running)
    n_wait = len(waiting)
    n_prefill = sum(1 for r in running if r.num_computed_tokens < r.num_prompt_tokens)
    is_pure_decode = (n_run > 0) and (n_prefill == 0)
    return n_run, n_wait, n_prefill, is_pure_decode


def _build_llm(args: argparse.Namespace, max_model_len: int, enable_prefix_caching: bool = False):
    from vllm import LLM

    kw: dict[str, Any] = dict(
        model=args.model,
        tensor_parallel_size=args.tp,
        dtype="bfloat16",
        load_format=args.load_format,
        skip_tokenizer_init=(args.load_format == "dummy"),
        trust_remote_code=True,
        max_model_len=max_model_len,
        max_num_batched_tokens=args.max_batched,
        max_num_seqs=args.max_num_seqs,
        gpu_memory_utilization=args.gpu_util,
        enable_prefix_caching=enable_prefix_caching,
        enforce_eager=False,
        limit_mm_per_prompt={"image": 0, "video": 0},
    )
    if args.block_size > 0:
        kw["block_size"] = args.block_size
    if args.extra_json:
        kw.update(json.loads(args.extra_json))
    return LLM(**kw)


def run_single_length(args: argparse.Namespace, prompt_len: int, collect_itl: bool = True) -> dict[str, Any]:
    _configure_sync_vllm_env(offline=args.offline)
    import torch
    from vllm import SamplingParams

    batches = [int(x) for x in args.batches.split(",") if x.strip()]
    max_model_len = prompt_len + args.max_gen_budget + 512

    t0 = time.perf_counter()
    llm = _build_llm(args, max_model_len=max_model_len, enable_prefix_caching=False)
    load_s = time.perf_counter() - t0
    cfg = llm.llm_engine.vllm_config

    _ = llm.generate(
        [{"prompt_token_ids": [(i * 19 + 42) % 30000 for i in range(2048)]}],
        SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True),
    )

    engine = llm.llm_engine
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_gen_budget, ignore_eos=True)
    added_ids: list[str] = []
    rows: list[dict[str, Any]] = []
    wall_hit_at: int | None = None

    def make_prompt(idx: int) -> dict[str, list[int]]:
        seed = (idx + 1) * 7919
        return {"prompt_token_ids": [((i * 37 + seed) % 40000) for i in range(prompt_len)]}

    try:
        for b_target in batches:
            if b_target > args.max_num_seqs or wall_hit_at is not None:
                continue
            while len(added_ids) < b_target:
                idx = len(added_ids)
                rid = f"req_{prompt_len}_{idx}"
                engine.add_request(rid, make_prompt(idx), sp)
                added_ids.append(rid)

            pure_streak = 0
            while True:
                engine.step()
                n_run, n_wait, _, is_pure = _get_sched_state(engine)
                if is_pure:
                    pure_streak += 1
                    if n_wait == 0 and n_run >= b_target:
                        break
                    if n_wait > 0 and pure_streak >= 4:
                        wall_hit_at = n_run
                        break

            for _ in range(args.warmup_steps):
                engine.step()

            step_ms_list: list[float] = []
            step_tokens = 0
            torch.cuda.synchronize()
            t_start = time.perf_counter()
            for _ in range(args.decode_steps):
                ts0 = time.perf_counter()
                outs = engine.step()
                if collect_itl:
                    torch.cuda.synchronize()
                    step_ms_list.append((time.perf_counter() - ts0) * 1000.0)
                step_tokens += sum(1 for o in outs if o.outputs)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t_start
            n_run, n_wait, _, _ = _get_sched_state(engine)

            row: dict[str, Any] = {
                "prompt_len": prompt_len,
                "b_requested": b_target,
                "b_active": n_run,
                "b_waiting": n_wait,
                "hit_kv_wall": wall_hit_at is not None,
                "decode_tok_per_s": round(step_tokens / max(elapsed, 1e-6), 2),
                "step_ms": round((elapsed / max(args.decode_steps, 1)) * 1000.0, 2),
            }
            if collect_itl:
                row["itl"] = _itl_stats(step_ms_list)
            rows.append(row)
            print(json.dumps(row), flush=True)
    finally:
        del llm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    max_b_slo60 = max((r["b_active"] for r in rows if r.get("itl", {}).get("p99_ms", 9999.0) <= 60.0), default=0)
    max_b_slo100 = max((r["b_active"] for r in rows if r.get("itl", {}).get("p99_ms", 9999.0) <= 100.0), default=0)
    return {
        "suite": "iso_slo" if args.suite == "iso_slo" else "steady",
        "model": args.model,
        "prompt_len": prompt_len,
        "load_s": round(load_s, 2),
        "kv_cache_tokens": getattr(cfg.cache_config, "kv_cache_size_tokens", None),
        "wall_hit_at": wall_hit_at,
        "max_concurrency_p99_le_60ms": max_b_slo60,
        "max_concurrency_p99_le_100ms": max_b_slo100,
        "rows": rows,
    }


def run_burst_itl(args: argparse.Namespace) -> dict[str, Any]:
    """Measure p50/p95/p99 ITL on streaming decode requests when burst tool-return prefills arrive."""
    _configure_sync_vllm_env(offline=args.offline)
    import torch
    from vllm import SamplingParams

    base_len = args.burst_context_len
    base_b = args.burst_base_batch
    n_burst = args.burst_prefills
    burst_len = args.burst_tool_len
    max_model_len = max(base_len, burst_len) + 1024

    llm = _build_llm(args, max_model_len=max_model_len, enable_prefix_caching=False)
    engine = llm.llm_engine
    sp_stream = SamplingParams(temperature=0.0, max_tokens=256, ignore_eos=True)
    sp_burst = SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True)

    _ = llm.generate(
        [{"prompt_token_ids": [(i * 19 + 42) % 30000 for i in range(2048)]}],
        SamplingParams(temperature=0.0, max_tokens=8, ignore_eos=True),
    )

    try:
        for i in range(base_b):
            seed = (i + 1) * 3571
            engine.add_request(
                f"stream_{i}",
                {"prompt_token_ids": [((j * 29 + seed) % 40000) for j in range(base_len)]},
                sp_stream,
            )
        # Drain prefill until steady decode (or KV wall)
        pure_streak = 0
        while True:
            engine.step()
            n_run, n_wait, _, is_pure = _get_sched_state(engine)
            if is_pure:
                pure_streak += 1
                if (n_wait == 0 and n_run >= base_b) or (n_wait > 0 and pure_streak >= 4):
                    break
        active_streams = n_run
        for _ in range(5):
            engine.step()

        # 1. Steady-state ITL baseline
        steady_itls: list[float] = []
        for _ in range(30):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            engine.step()
            torch.cuda.synchronize()
            steady_itls.append((time.perf_counter() - t0) * 1000.0)

        # 2. Inject burst of simultaneous tool-return prefills while streams decode
        for k in range(n_burst):
            seed = (k + 101) * 4999
            engine.add_request(
                f"burst_tool_{k}",
                {"prompt_token_ids": [((j * 41 + seed) % 40000) for j in range(burst_len)]},
                sp_burst,
            )
        burst_itls: list[float] = []
        for _ in range(60):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            engine.step()
            torch.cuda.synchronize()
            burst_itls.append((time.perf_counter() - t0) * 1000.0)
            _, _, n_pref, _ = _get_sched_state(engine)
            if len(burst_itls) >= 40 and n_pref == 0:
                break

        res = {
            "suite": "burst_itl",
            "model": args.model,
            "base_context_len": base_len,
            "requested_streams": base_b,
            "active_streams": active_streams,
            "burst_prefills": n_burst,
            "burst_tool_tokens": burst_len,
            "steady_itl": _itl_stats(steady_itls),
            "burst_itl": _itl_stats(burst_itls),
        }
        print("R03_BURST_ITL:", json.dumps(res), flush=True)
        return res
    finally:
        del llm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_apc_mixed(args: argparse.Namespace) -> dict[str, Any]:
    """Prefix Caching (APC) mixed-length benchmark: 32K shared prefix + 8K..64K suffixes."""
    _configure_sync_vllm_env(offline=args.offline)
    import torch
    from vllm import SamplingParams

    prefix_len = 32768
    suffix_lens = [4096, 16384, 32768, 65536]
    max_model_len = prefix_len + max(suffix_lens) + 512

    llm = _build_llm(args, max_model_len=max_model_len, enable_prefix_caching=True)
    engine = llm.llm_engine
    prefix_ids = [((i * 23 + 17) % 35000) + 100 for i in range(prefix_len)]
    sp = SamplingParams(temperature=0.0, max_tokens=32, ignore_eos=True)

    try:
        # Cold warmup of 32K shared prefix
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = llm.generate([{"prompt_token_ids": prefix_ids}], SamplingParams(temperature=0.0, max_tokens=4, ignore_eos=True))
        torch.cuda.synchronize()
        cold_prefix_ms = (time.perf_counter() - t0) * 1000.0

        rows = []
        for idx, slen in enumerate(suffix_lens):
            prompt = {"prompt_token_ids": prefix_ids + [((j * 31 + idx * 997) % 35000) + 100 for j in range(slen)]}
            rid = f"apc_mix_{idx}_{slen}"
            torch.cuda.synchronize()
            ts = time.perf_counter()
            engine.add_request(rid, prompt, sp)
            first_t = None
            dec_itls: list[float] = []
            while engine.has_unfinished_requests():
                st0 = time.perf_counter()
                outs = engine.step()
                torch.cuda.synchronize()
                st_ms = (time.perf_counter() - st0) * 1000.0
                if first_t is None:
                    for o in outs:
                        if o.outputs and len(o.outputs[0].token_ids) >= 1:
                            first_t = time.perf_counter()
                else:
                    dec_itls.append(st_ms)
            ttft_ms = ((first_t or time.perf_counter()) - ts) * 1000.0
            row = {
                "shared_prefix_len": prefix_len,
                "suffix_len": slen,
                "total_len": prefix_len + slen,
                "apc_ttft_ms": round(ttft_ms, 2),
                "decode_itl": _itl_stats(dec_itls),
                "decode_tok_s": round(1000.0 / max(_itl_stats(dec_itls)["mean_ms"], 1e-6), 2) if dec_itls else 0.0,
            }
            rows.append(row)
            print("R03_APC_ROW:", json.dumps(row), flush=True)

        return {
            "suite": "apc_mixed",
            "model": args.model,
            "shared_prefix_len": prefix_len,
            "cold_32k_prefix_ms": round(cold_prefix_ms, 2),
            "rows": rows,
        }
    finally:
        del llm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_b1_extreme_single(args: argparse.Namespace, prompt_len: int) -> dict[str, Any]:
    """B=1 ultra-long context (128K..1M) latency, throughput & preemption-recompute recovery."""
    _configure_sync_vllm_env(offline=args.offline)
    import torch
    from vllm import SamplingParams

    max_model_len = min(1048576, prompt_len + 256) if prompt_len <= 1048576 else (prompt_len + 256)
    try:
        llm = _build_llm(args, max_model_len=max_model_len, enable_prefix_caching=False)
    except Exception as exc:
        res = {
            "suite": "b1_extreme",
            "model": args.model,
            "prompt_len": prompt_len,
            "oom_or_unsupported": True,
            "error": str(exc)[:240],
        }
        print("R03_B1_EXTREME:", json.dumps(res), flush=True)
        return res

    engine = llm.llm_engine
    prompt = {"prompt_token_ids": [((i * 37 + 12345) % 40000) + 100 for i in range(prompt_len)]}
    sp = SamplingParams(temperature=0.0, max_tokens=32, ignore_eos=True)
    try:
        _ = llm.generate([{"prompt_token_ids": [(i * 17 + 9) % 30000 for i in range(1024)]}], SamplingParams(temperature=0.0, max_tokens=8, ignore_eos=True))

        def _time_one(rid: str):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            engine.add_request(rid, prompt, sp)
            first_t = None
            dec_itls: list[float] = []
            while engine.has_unfinished_requests():
                s0 = time.perf_counter()
                outs = engine.step()
                torch.cuda.synchronize()
                s_ms = (time.perf_counter() - s0) * 1000.0
                if first_t is None:
                    for o in outs:
                        if o.outputs and len(o.outputs[0].token_ids) >= 1:
                            first_t = time.perf_counter()
                else:
                    dec_itls.append(s_ms)
            ttft_s = (first_t - t0) if first_t else (time.perf_counter() - t0)
            return ttft_s, dec_itls

        ttft_s, dec_itls = _time_one(f"b1_cold_{prompt_len}")
        # Simulate preemption recompute recovery (re-prefill after eviction)
        rec_s, _ = _time_one(f"b1_recover_{prompt_len}")
        stats = _itl_stats(dec_itls)
        res = {
            "suite": "b1_extreme",
            "model": args.model,
            "prompt_len": prompt_len,
            "oom_or_unsupported": False,
            "ttft_s": round(ttft_s, 3),
            "preemption_recovery_s": round(rec_s, 3),
            "decode_itl": stats,
            "decode_tok_s": round(1000.0 / max(stats["mean_ms"], 1e-6), 2) if dec_itls else 0.0,
        }
        print("R03_B1_EXTREME:", json.dumps(res), flush=True)
        return res
    finally:
        del llm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="Synchronous vLLM V1 LastKV Throughput, ITL, Iso-SLO, APC & 1M Benchmark.")
    parser.add_argument("--model", type=str, required=True, help="HF repo ID or local model directory.")
    parser.add_argument("--suite", choices=["steady", "burst_itl", "iso_slo", "apc_mixed", "b1_extreme"], default="steady")
    parser.add_argument("--prompt-lens", type=str, default="131072,262144")
    parser.add_argument("--batches", type=str, default="1,4,8,12,16,24,32")
    parser.add_argument("--decode-steps", type=int, default=40)
    parser.add_argument("--warmup-steps", type=int, default=6)
    parser.add_argument("--max-gen-budget", type=int, default=512)
    parser.add_argument("--burst-context-len", type=int, default=65536)
    parser.add_argument("--burst-base-batch", type=int, default=16)
    parser.add_argument("--burst-prefills", type=int, default=8)
    parser.add_argument("--burst-tool-len", type=int, default=4096)
    parser.add_argument("--block-size", type=int, default=0)
    parser.add_argument("--max-batched", type=int, default=16384)
    parser.add_argument("--max-num-seqs", type=int, default=64)
    parser.add_argument("--gpu-util", type=float, default=0.95)
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--load-format", choices=["auto", "dummy"], default="auto")
    parser.add_argument("--extra-json", type=str, default="")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--out-json", type=str, default="")
    parser.add_argument("--single-length", type=int, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.suite == "burst_itl":
        out = run_burst_itl(args)
        if args.out_json:
            os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
            with open(args.out_json, "w", encoding="utf-8") as fh:
                json.dump(out, fh, indent=2)
        return

    if args.suite == "apc_mixed":
        out = run_apc_mixed(args)
        if args.out_json:
            os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
            with open(args.out_json, "w", encoding="utf-8") as fh:
                json.dump(out, fh, indent=2)
        return

    if args.single_length is not None:
        if args.suite == "b1_extreme":
            summary = run_b1_extreme_single(args, args.single_length)
        else:
            summary = run_single_length(args, args.single_length, collect_itl=True)
        print(json.dumps({"summary": summary}, indent=2), flush=True)
        if args.out_json:
            os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
            with open(args.out_json, "w", encoding="utf-8") as fh:
                json.dump(summary, fh, indent=2)
        return

    # Run each context length in an isolated subprocess to prevent residual GPU memory leaks.
    lens = [int(x) for x in args.prompt_lens.split(",") if x.strip()]
    collected = []
    for length in lens:
        sub_out = f"{args.out_json}.{length}.tmp.json" if args.out_json else ""
        cmd = [
            sys.executable,
            __file__,
            "--model", args.model,
            "--suite", args.suite,
            "--batches", args.batches,
            "--decode-steps", str(args.decode_steps),
            "--warmup-steps", str(args.warmup_steps),
            "--max-gen-budget", str(args.max_gen_budget),
            "--block-size", str(args.block_size),
            "--max-batched", str(args.max_batched),
            "--max-num-seqs", str(args.max_num_seqs),
            "--gpu-util", str(args.gpu_util),
            "--tp", str(args.tp),
            "--load-format", args.load_format,
            "--single-length", str(length),
        ]
        if args.extra_json:
            cmd.extend(["--extra-json", args.extra_json])
        if args.offline:
            cmd.append("--offline")
        if sub_out:
            cmd.extend(["--out-json", sub_out])
        try:
            subprocess.run(cmd, check=True)
            if sub_out and os.path.isfile(sub_out):
                with open(sub_out, "r", encoding="utf-8") as fh:
                    collected.append(json.load(fh))
                os.remove(sub_out)
        except subprocess.CalledProcessError as exc:
            row = {"suite": args.suite, "model": args.model, "prompt_len": length, "oom_or_unsupported": True, "returncode": exc.returncode}
            print("R03_OOM_OR_UNSUPPORTED:", json.dumps(row), flush=True)
            collected.append(row)
            if sub_out and os.path.isfile(sub_out):
                os.remove(sub_out)

    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as fh:
            json.dump({"suite": args.suite, "model": args.model, "results": collected}, fh, indent=2)


if __name__ == "__main__":
    main()
