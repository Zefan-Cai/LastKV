#!/usr/bin/env python3
"""Synchronous Steady-State Decode & KV Memory-Wall Benchmark for Frontier LLM/VLMs in vLLM V1.

Design invariants for exact, artifact-free H100/H200 benchmarking:
  1. Forces ``VLLM_ENABLE_V1_MULTIPROCESSING=0`` so ``engine.step()`` executes 100% synchronously
     in-process with direct inspection of ``sched.running`` and ``sched.waiting``, eliminating
     ZMQ async-buffering artifacts and timing pure steady-state decode steps (``max_q_len == 1``).
  2. Isolates each context length (e.g., 128K, 256K) in a fresh Python subprocess to guarantee
     zero residual GPU memory leak between lengths.
"""

from __future__ import annotations

import argparse
import gc
import json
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


def _get_sched_state(engine) -> tuple[int, int, int, bool]:
    sched = engine.engine_core.engine_core.scheduler
    running = list(sched.running)
    waiting = list(sched.waiting)
    n_run = len(running)
    n_wait = len(waiting)
    n_prefill = sum(1 for r in running if r.num_computed_tokens < r.num_prompt_tokens)
    is_pure_decode = (n_run > 0) and (n_prefill == 0)
    return n_run, n_wait, n_prefill, is_pure_decode


def run_single_length(args: argparse.Namespace, prompt_len: int) -> dict[str, Any]:
    _configure_sync_vllm_env(offline=args.offline)
    import torch
    from vllm import LLM, SamplingParams

    batches = [int(x) for x in args.batches.split(",") if x.strip()]
    max_model_len = prompt_len + args.max_gen_budget + 512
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
        enable_prefix_caching=False,
        enforce_eager=False,
        limit_mm_per_prompt={"image": 0, "video": 0},
    )
    if args.block_size > 0:
        kw["block_size"] = args.block_size
    if args.extra_json:
        kw.update(json.loads(args.extra_json))

    t0 = time.perf_counter()
    llm = LLM(**kw)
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

            torch.cuda.synchronize()
            t_start = time.perf_counter()
            step_tokens = 0
            for _ in range(args.decode_steps):
                outs = engine.step()
                step_tokens += sum(1 for o in outs if o.outputs)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t_start
            n_run, n_wait, _, _ = _get_sched_state(engine)

            row = {
                "prompt_len": prompt_len,
                "b_requested": b_target,
                "b_active": n_run,
                "b_waiting": n_wait,
                "hit_kv_wall": wall_hit_at is not None,
                "decode_tok_per_s": round(step_tokens / max(elapsed, 1e-6), 2),
                "step_ms": round((elapsed / max(args.decode_steps, 1)) * 1000.0, 2),
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
    finally:
        del llm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return {
        "model": args.model,
        "prompt_len": prompt_len,
        "load_s": round(load_s, 2),
        "kv_cache_tokens": getattr(cfg.cache_config, "kv_cache_size_tokens", None),
        "wall_hit_at": wall_hit_at,
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Synchronous vLLM V1 LastKV Decode & Memory-Wall Benchmark.")
    parser.add_argument("--model", type=str, required=True, help="HF repo ID or local model directory.")
    parser.add_argument("--prompt-lens", type=str, default="131072,262144")
    parser.add_argument("--batches", type=str, default="1,4,8,12,16,24,32")
    parser.add_argument("--decode-steps", type=int, default=40)
    parser.add_argument("--warmup-steps", type=int, default=6)
    parser.add_argument("--max-gen-budget", type=int, default=512)
    parser.add_argument("--block-size", type=int, default=0)
    parser.add_argument("--max-batched", type=int, default=16384)
    parser.add_argument("--max-num-seqs", type=int, default=64)
    parser.add_argument("--gpu-util", type=float, default=0.92)
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--load-format", choices=["auto", "dummy"], default="auto")
    parser.add_argument("--extra-json", type=str, default="")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--single-length", type=int, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.single_length is not None:
        summary = run_single_length(args, args.single_length)
        print(json.dumps({"summary": summary}, indent=2), flush=True)
        return

    # Run each context length in an isolated subprocess to prevent residual GPU memory leaks.
    lens = [int(x) for x in args.prompt_lens.split(",") if x.strip()]
    for length in lens:
        cmd = [
            sys.executable,
            __file__,
            "--model",
            args.model,
            "--batches",
            args.batches,
            "--decode-steps",
            str(args.decode_steps),
            "--warmup-steps",
            str(args.warmup_steps),
            "--max-gen-budget",
            str(args.max_gen_budget),
            "--block-size",
            str(args.block_size),
            "--max-batched",
            str(args.max_batched),
            "--max-num-seqs",
            str(args.max_num_seqs),
            "--gpu-util",
            str(args.gpu_util),
            "--tp",
            str(args.tp),
            "--load-format",
            args.load_format,
            "--single-length",
            str(length),
        ]
        if args.extra_json:
            cmd.extend(["--extra-json", args.extra_json])
        if args.offline:
            cmd.append("--offline")
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
