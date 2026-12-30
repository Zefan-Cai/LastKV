#!/usr/bin/env python3
"""H100 / Multi-GPU Tensor-Parallel Benchmark for Autoregressive Video LastKV-H3 (AKV-Local vs Full-KV).

Supports TP=1..8 via ``torchrun``::

    torchrun --nproc_per_node=2 benchmarks/bench_video_h3.py --mode akv_fast --chunks 7,20,40
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import time
from typing import Any

import torch
import torch.distributed as dist

from lastkv.models.video_h3 import (
    AKVHistory,
    LastKVH3Model,
    StaticKVBuffer,
    make_chunk_inputs,
)

NUM_FRAME_PER_BLOCK = 5
LATENT_H = 30
LATENT_W = 52
IN_CHANNELS = 24
RPC = NUM_FRAME_PER_BLOCK * (LATENT_H // 2) * (LATENT_W // 2)  # 1,950 tokens/chunk
RGB_PER_CHUNK = 17  # 17 RGB frames per 5-latent-frame chunk at 24fps
TEXT_LEN = 144


def init_dist_if_needed() -> tuple[int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", device_id=torch.device(f"cuda:{local_rank}"))
        return rank, world_size, torch.device(f"cuda:{local_rank}")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    return 0, 1, device


def sync_all(device: torch.device, world_size: int) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    if world_size > 1:
        dist.barrier()


def tensor_bytes(obj: Any) -> int:
    if isinstance(obj, torch.Tensor):
        return obj.numel() * obj.element_size()
    if isinstance(obj, AKVHistory):
        return tensor_bytes(obj.k) + tensor_bytes(obj.v) + tensor_bytes(obj.cos) + tensor_bytes(obj.sin)
    if isinstance(obj, StaticKVBuffer):
        return tensor_bytes(obj.k) + tensor_bytes(obj.v)
    if isinstance(obj, (list, tuple)):
        return sum(tensor_bytes(x) for x in obj)
    return 0


def build_exact_cache(
    model: LastKVH3Model,
    mode: str,
    batch_size: int,
    hist_chunks: int,
    device: torch.device,
    dtype: torch.dtype,
):
    if hist_chunks == 0:
        return None
    s_hist = hist_chunks * RPC
    H = model.transformer_blocks[0].attn.heads
    D = model.transformer_blocks[0].attn.head_dim
    L = model.num_layers

    if not model.is_akv:
        if mode in ("hf_fast", "hf_turbo"):
            max_s = s_hist + TEXT_LEN + RPC
            cache = []
            for _ in range(L):
                kb = torch.empty((batch_size, H, max_s, D), device=device, dtype=dtype)
                vb = torch.empty((batch_size, H, max_s, D), device=device, dtype=dtype)
                kb[:, :, :s_hist, :].normal_(0.0, 0.02)
                vb[:, :, :s_hist, :].normal_(0.0, 0.02)
                cache.append(StaticKVBuffer(kb, vb, length=s_hist))
            return cache
        return [
            (
                torch.randn((batch_size, s_hist, H, D), device=device, dtype=dtype) * 0.02,
                torch.randn((batch_size, s_hist, H, D), device=device, dtype=dtype) * 0.02,
            )
            for _ in range(L)
        ]

    cos_h = torch.full((s_hist, 96), 0.99, device=device, dtype=torch.float32)
    sin_h = torch.full((s_hist, 96), 0.14, device=device, dtype=torch.float32)

    if mode in ("akv_fast", "akv_turbo"):
        hist = AKVHistory(
            k=torch.randn((batch_size, H, s_hist, D), device=device, dtype=dtype) * 0.02,
            v=torch.randn((batch_size, H, s_hist, D), device=device, dtype=dtype) * 0.02,
            cos=cos_h,
            sin=sin_h,
            bhsd=True,
        )
        prev = [
            (
                torch.randn((batch_size, H, RPC, D), device=device, dtype=dtype) * 0.02,
                torch.randn((batch_size, H, RPC, D), device=device, dtype=dtype) * 0.02,
            )
            for _ in range(len(model.readers))
        ]
        return [hist, prev]

    hist = AKVHistory(
        k=torch.randn((batch_size, s_hist, H, D), device=device, dtype=dtype) * 0.02,
        v=torch.randn((batch_size, s_hist, H, D), device=device, dtype=dtype) * 0.02,
        cos=cos_h,
        sin=sin_h,
        bhsd=False,
    )
    prev = [
        (
            torch.randn((batch_size, RPC, H, D), device=device, dtype=dtype) * 0.02,
            torch.randn((batch_size, RPC, H, D), device=device, dtype=dtype) * 0.02,
        )
        for _ in range(len(model.readers))
    ]
    return [hist, prev]


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark LastKV-H3 AKV-Local vs Full-KV.")
    parser.add_argument(
        "--mode",
        choices=["akv_turbo", "akv_fast", "akv_ref", "hf_turbo", "hf_fast", "hf_ref"],
        default="akv_turbo",
    )
    parser.add_argument("--cudagraph", action="store_true", help="Enable CUDA Graph capture/replay in turbo modes.")
    parser.add_argument("--b-tile", type=int, default=None, help="Optional micro-batch tile size for turbo modes.")
    parser.add_argument("--tile-s", type=int, default=None, help="Optional KV sequence tile size for akv_turbo.")
    parser.add_argument("--chunks", type=str, default="7,20,40", help="Committed history chunk counts to benchmark.")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--weights-dir", type=str, default=None, help="Optional safetensors checkpoint directory or HF repo.")
    args = parser.parse_args()

    rank, world_size, device = init_dist_if_needed()
    is_akv = args.mode.startswith("akv")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    if args.weights_dir:
        model = LastKVH3Model.from_pretrained(
            args.weights_dir, is_akv=is_akv, device=device, tp_size=world_size, tp_rank=rank, dtype=dtype
        )
    else:
        model = LastKVH3Model.build_fast_on_device(
            device=device, is_akv=is_akv, tp_size=world_size, tp_rank=rank, dtype=dtype
        )

    text_hidden = torch.randn((args.batch_size, TEXT_LEN, model.config["text_dim"]), device=device, dtype=dtype)
    text_embeds = model.encode_text(text_hidden)

    for hist_chunks in [int(x) for x in args.chunks.split(",") if x.strip()]:
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        cache = None
        oom_local = 0
        try:
            cache = build_exact_cache(model, args.mode, args.batch_size, hist_chunks, device, dtype)
            kv_gib = tensor_bytes(cache) / (1024**3)
            inp = make_chunk_inputs(
                args.batch_size,
                chunk_idx=hist_chunks,
                text_embeds=text_embeds,
                sigma_val=0.5,
                device=device,
                dtype=dtype,
            )
        except torch.cuda.OutOfMemoryError:
            oom_local = 1
            cache = None
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        if world_size > 1:
            oom_t = torch.tensor([oom_local], device=device, dtype=torch.int32)
            dist.all_reduce(oom_t, op=dist.ReduceOp.MAX)
            oom_any = int(oom_t.item()) > 0
        else:
            oom_any = oom_local > 0

        if oom_any:
            del cache
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if rank == 0:
                print(
                    json.dumps(
                        {
                            "mode": args.mode,
                            "tp_size": world_size,
                            "batch_size": args.batch_size,
                            "hist_chunks": hist_chunks,
                            "hist_tokens": hist_chunks * RPC,
                            "oom": True,
                        }
                    ),
                    flush=True,
                )
            break

        try:
            fwd_kwargs = {
                "kv_cache": cache,
                "mode": args.mode,
                "cudagraph": args.cudagraph,
            }
            if args.b_tile is not None:
                fwd_kwargs["b_tile"] = args.b_tile
            if args.tile_s is not None:
                fwd_kwargs["tile_s"] = args.tile_s
            for _ in range(args.warmup):
                _ = model.forward_cached(**inp, **fwd_kwargs)
            sync_all(device, world_size)
            latencies = []
            for _ in range(args.iters):
                t0 = time.perf_counter()
                _ = model.forward_cached(**inp, **fwd_kwargs)
                sync_all(device, world_size)
                latencies.append((time.perf_counter() - t0) * 1000.0)
            peak_gib = (torch.cuda.max_memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0
            med_ms = statistics.median(latencies)
            if rank == 0:
                print(
                    json.dumps(
                        {
                            "mode": args.mode,
                            "tp_size": world_size,
                            "batch_size": args.batch_size,
                            "hist_chunks": hist_chunks,
                            "hist_tokens": hist_chunks * RPC,
                            "kv_gib_per_rank": round(kv_gib, 3),
                            "peak_gib_per_rank": round(peak_gib, 3),
                            "median_step_ms": round(med_ms, 2),
                            "video_tok_per_s": round((args.batch_size * RPC) / max(med_ms / 1000.0, 1e-9), 1),
                            "chunk_tok_per_s": round((args.batch_size * (TEXT_LEN + RPC)) / max(med_ms / 1000.0, 1e-9), 1),
                            "agg_rgb_fps_4steps": round((args.batch_size * RGB_PER_CHUNK) / max((5 * med_ms) / 1000.0, 1e-9), 2),
                            "agg_rgb_fps_50steps": round((args.batch_size * RGB_PER_CHUNK) / max((51 * med_ms) / 1000.0, 1e-9), 2),
                        }
                    ),
                    flush=True,
                )
        except torch.cuda.OutOfMemoryError:
            del cache
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if rank == 0:
                print(
                    json.dumps(
                        {
                            "mode": args.mode,
                            "tp_size": world_size,
                            "batch_size": args.batch_size,
                            "hist_chunks": hist_chunks,
                            "hist_tokens": hist_chunks * RPC,
                            "oom": True,
                        }
                    ),
                    flush=True,
                )
            break
        del cache

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
