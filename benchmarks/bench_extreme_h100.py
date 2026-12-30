#!/usr/bin/env python3
"""Physical-limit (79.18 GiB/GPU OOM cliff) apples-to-apples 1x-8x H100 80GB benchmark suite.

Compares symmetrically optimized Standard Transformer (Full-KV Turbo: ``hf_turbo`` / ``fullkv_turbo``)
against LastKV (LastKV Turbo: ``akv_turbo`` / ``lastkv_turbo``) across:
  1. ``video_tp``  (--tp-label tp1|tp2|tp4|tp8): OOM-cliff Max Horizon, Max Concurrency, step latency,
                   ``video_tok_per_s``, and 4-step / 50-step RGB FPS on ``LastKV-H3`` (33.12B, 50L -> 1L).
  2. ``nvs_1gpu``  : OOM-cliff 1xH100 Max Context Views (Objaverse 1024^2 & DL3DV 512^2) and
                     CUDA-Graph sub-view ray / patch query throughput (``queries/s`` & ``Mrays/s``).
  3. ``node_8gpu`` : Barrier-synchronized all-8-GPU simultaneous whole-node Video (8xTP1..1xTP8)
                     and 3D (1M / 2.1M-token) serving throughput.

Examples::

    torchrun --nproc_per_node=8 benchmarks/bench_extreme_h100.py video_tp --tp-label tp8 --out tp8.json
    python benchmarks/bench_extreme_h100.py nvs_1gpu --out nvs_1gpu.json
    torchrun --nproc_per_node=8 benchmarks/bench_extreme_h100.py node_8gpu --out node_8gpu.json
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

from lastkv.models.nvs_3d import NVSConfig, NVSTurboModel
from lastkv.models.video_h3 import AKVHistory, LastKVH3Model, StaticKVBuffer, make_chunk_inputs

NUM_FRAME_PER_BLOCK = 5
LATENT_H = 30
LATENT_W = 52
RPC = NUM_FRAME_PER_BLOCK * (LATENT_H // 2) * (LATENT_W // 2)  # 1,950 video tokens/chunk
RGB_PER_CHUNK = 17  # 17 RGB frames per 5-latent-frame chunk at 24fps
TEXT_LEN = 144


def init_dist_if_needed() -> tuple[int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        dev = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(dev)
        dist.init_process_group(backend="nccl", device_id=dev)
        return rank, world_size, dev
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    return 0, 1, dev


def sync_all(device: torch.device, world_size: int) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    if world_size > 1:
        dist.barrier()


def all_bool_min(flag: bool, device: torch.device, world_size: int) -> bool:
    if world_size == 1:
        return flag
    t = torch.tensor([1 if flag else 0], dtype=torch.int32, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.MIN)
    return bool(t.item() == 1)


def all_oom_any(flag: bool, device: torch.device, world_size: int) -> bool:
    if world_size == 1:
        return flag
    t = torch.tensor([1 if flag else 0], dtype=torch.int32, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return bool(t.item() > 0)


def _all_min_i64(val: int, device: torch.device, world_size: int) -> int:
    if world_size == 1:
        return val
    t = torch.tensor([val], device=device, dtype=torch.int64)
    dist.all_reduce(t, op=dist.ReduceOp.MIN)
    return int(t.item())


def make_dummy_cameras(b: int, v: int, size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    intr = torch.tensor([float(size), float(size), size / 2.0, size / 2.0], device=device, dtype=torch.float32)
    intr = intr.view(1, 1, 4).expand(b, v, 4).contiguous()
    c2w = torch.eye(4, device=device, dtype=torch.float32).view(1, 1, 4, 4).repeat(b, v, 1, 1)
    c2w[:, :, 0, 3] = torch.linspace(-0.2, 0.2, v, device=device, dtype=torch.float32).view(1, v)
    c2w[:, :, 2, 3] = -2.0
    return intr, c2w


def clear_cuda(model: NVSTurboModel | None = None) -> None:
    if model is not None:
        model.ws.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def build_hf_turbo_cache(
    model: LastKVH3Model,
    batch_size: int,
    hist_chunks: int,
    device: torch.device,
    pad_tail: bool = False,
    dtype: torch.dtype = torch.bfloat16,
):
    if hist_chunks == 0:
        return None
    s_hist = hist_chunks * RPC
    s_curr = TEXT_LEN + RPC
    H = model.transformer_blocks[0].attn.heads
    D = model.transformer_blocks[0].attn.head_dim
    out = []
    for _ in range(model.num_layers):
        if pad_tail:
            k = torch.zeros((batch_size, H, s_hist + s_curr, D), device=device, dtype=dtype)
            v = torch.zeros_like(k)
            k[:, :, :s_hist, :].fill_(0.01)
            v[:, :, :s_hist, :].fill_(0.01)
            out.append(StaticKVBuffer(k, v, length=s_hist))
        else:
            k = torch.full((batch_size, H, s_hist, D), 0.01, device=device, dtype=dtype)
            v = torch.full((batch_size, H, s_hist, D), 0.01, device=device, dtype=dtype)
            out.append((k, v))
    return out


def build_turbo_cache(
    model: LastKVH3Model,
    batch_size: int,
    hist_chunks: int,
    device: torch.device,
    pad_prev: bool = False,
    dtype: torch.dtype = torch.bfloat16,
):
    if hist_chunks == 0:
        return None
    s_hist = hist_chunks * RPC
    H = model.transformer_blocks[0].attn.heads
    D = model.transformer_blocks[0].attn.head_dim
    cos_h = torch.full((s_hist, 96), 0.99, device=device, dtype=torch.float32)
    sin_h = torch.full((s_hist, 96), 0.14, device=device, dtype=torch.float32)
    hist = AKVHistory(
        k=torch.full((batch_size, H, s_hist, D), 0.01, device=device, dtype=dtype),
        v=torch.full((batch_size, H, s_hist, D), 0.01, device=device, dtype=dtype),
        cos=cos_h,
        sin=sin_h,
        bhsd=True,
    )
    s_curr = TEXT_LEN + RPC
    prev = []
    for _ in range(len(model.readers)):
        if pad_prev:
            kp = torch.zeros((batch_size, H, RPC + s_curr, D), device=device, dtype=dtype)
            vp = torch.zeros_like(kp)
            kp[:, :, :RPC, :].fill_(0.01)
            vp[:, :, :RPC, :].fill_(0.01)
            prev.append((kp, vp, RPC))
        else:
            kp = torch.full((batch_size, H, RPC, D), 0.01, device=device, dtype=dtype)
            vp = torch.full((batch_size, H, RPC, D), 0.01, device=device, dtype=dtype)
            prev.append((kp, vp))
    return [hist, prev]


def persistent_kv_bytes(model: LastKVH3Model, mode: str, batch_size: int, hist_chunks: int) -> int:
    if hist_chunks == 0:
        return 0
    s_hist = hist_chunks * RPC
    H = model.transformer_blocks[0].attn.heads
    D = model.transformer_blocks[0].attn.head_dim
    if not model.is_akv:
        return model.num_layers * 2 * batch_size * H * s_hist * D * 2
    hist_b = 2 * batch_size * H * s_hist * D * 2 + s_hist * 96 * 4 * 2
    prev_b = len(model.readers) * 2 * batch_size * H * RPC * D * 2
    return hist_b + prev_b


def encode_text_microbatched(
    model: LastKVH3Model, batch_size: int, device: torch.device, dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    out = torch.empty((batch_size, TEXT_LEN, model.config["hidden_size"]), device=device, dtype=dtype)
    bt = min(batch_size, 8)
    for b0 in range(0, batch_size, bt):
        b1 = min(b0 + bt, batch_size)
        raw = torch.randn((b1 - b0, TEXT_LEN, model.config["text_dim"]), device=device, dtype=dtype) * 0.02
        out[b0:b1].copy_(model.encode_text(raw))
        del raw
    return out


def _oom_video_dict(mode: str, world_size: int, batch_size: int, hist_chunks: int, error: str = "OOM") -> dict[str, Any]:
    return {
        "mode": mode,
        "tp_size": world_size,
        "batch_size": batch_size,
        "hist_chunks": hist_chunks,
        "total_chunks": hist_chunks + 1,
        "latent_frames": (hist_chunks + 1) * 5,
        "rgb_frames": (hist_chunks + 1) * RGB_PER_CHUNK,
        "video_sec": round((hist_chunks + 1) * RGB_PER_CHUNK / 24.0, 2),
        "status": "OOM",
        "error": error,
    }


def precheck_and_warm_forward(
    model: LastKVH3Model,
    mode: str,
    batch_size: int,
    hist_chunks: int,
    b_tile_used: int,
    tile_s_used: int,
    used_pad: bool,
    device: torch.device,
    sync_world_size: int,
) -> bool:
    """Pre-warm all workspace & boundary buffers locally BEFORE entering forward_cached.

    Eliminates 1-rank asymmetric OOM mid-forward NCCL collective deadlocks at the OOM cliff.
    """
    local_ok = True
    tmp_h = tmp_out = tmp_guard = None
    try:
        ws = model.turbo_workspace
        S = TEXT_LEN + RPC
        D = int(model.config["hidden_size"])
        H_loc = model.transformer_blocks[0].attn.heads
        HD = model.transformer_blocks[0].attn.head_dim
        inner = H_loc * HD
        ff_local = model.transformer_blocks[0].ff.net[2].weight.shape[1]
        bt = min(batch_size, int(b_tile_used))
        dt = torch.bfloat16
        ws.norm_buf(bt, S, D, device, dt)
        ws.sub_buf(bt, S, D, device, dt)
        ws.qkv_buf(bt, S, 3 * inner, device, dt)
        ws.q_bhsd(bt, H_loc, S, HD, device, dt)
        ws.attn_bsd(bt, S, inner, device, dt)
        ws.ff_proj(bt, S, 2 * ff_local, device, dt)
        ws.ff_mid(bt, S, ff_local, device, dt)
        s_hist = hist_chunks * RPC
        if mode == "akv_turbo":
            if not used_pad:
                n_prev = RPC if hist_chunks > 0 else 0
                ws.k_loc(bt, H_loc, n_prev + S, HD, device, dt)
                ws.v_loc(bt, H_loc, n_prev + S, HD, device, dt)
            s_old = max(0, s_hist - RPC)
            if s_old > 0:
                t_len = min(s_old, int(tile_s_used))
                ws.k_tile(bt, H_loc, t_len, HD, device, dt)
                if s_hist * H_loc * HD >= (1 << 31) - 1 or (
                    bt > 1 and batch_size * s_hist * H_loc * HD >= (1 << 31) - 1
                ):
                    ws.v_tile(bt, H_loc, t_len, HD, device, dt)
        else:
            if not used_pad:
                ws.k_loc(bt, H_loc, s_hist + S, HD, device, dt)
                ws.v_loc(bt, H_loc, s_hist + S, HD, device, dt)

        tmp_h = torch.empty((batch_size, S, D), device=device, dtype=dt)
        tmp_out = torch.empty(
            (batch_size, RPC, model.proj_out.out_features),
            device=device,
            dtype=model.proj_out.weight.dtype,
        )
        tmp_guard = torch.empty((384 * 1024 * 1024,), device=device, dtype=torch.uint8)
    except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
        if "out of memory" in str(e).lower() or isinstance(e, torch.cuda.OutOfMemoryError):
            local_ok = False
        else:
            raise
    finally:
        del tmp_h, tmp_out, tmp_guard
        if not local_ok:
            model.turbo_workspace.clear()
            gc.collect()
            torch.cuda.empty_cache()

    return all_bool_min(local_ok, device, sync_world_size)


@torch.no_grad()
def measure_video_extreme(
    model: LastKVH3Model,
    mode: str,
    batch_size: int,
    hist_chunks: int,
    device: torch.device,
    world_size: int,
    *,
    warmup: int = 1,
    iters: int = 3,
    allow_cg: bool = True,
) -> dict[str, Any]:
    """Measure one (batch_size, hist_chunks) video point with symmetric zero-spike optimization."""
    model.akv_workspace.clear()
    model.turbo_workspace.clear()
    gc.collect()
    torch.cuda.empty_cache()
    sync_all(device, world_size)

    cache = inp = te = g = None
    oom_err = None
    default_ts = min(16384 * max(1, world_size), 131072)

    def _cleanup():
        nonlocal cache, inp, te, g
        del cache, inp, te, g
        cache = inp = te = g = None
        model.akv_workspace.clear()
        model.turbo_workspace.clear()
        gc.collect()
        torch.cuda.empty_cache()

    pre_ok = True
    try:
        te = encode_text_microbatched(model, batch_size, device)
        inp = make_chunk_inputs(
            batch_size, hist_chunks, text_embeds=te, sigma_val=0.5, device=device, dtype=torch.bfloat16
        )
    except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
        if "out of memory" in str(e).lower() or isinstance(e, torch.cuda.OutOfMemoryError):
            pre_ok = False
        else:
            raise
    if not all_bool_min(pre_ok, device, world_size):
        _cleanup()
        return _oom_video_dict(mode, world_size, batch_size, hist_chunks, "OOM_pre")

    H = model.transformer_blocks[0].attn.heads
    s_curr = TEXT_LEN + RPC
    kv_b = persistent_kv_bytes(model, mode, batch_size, hist_chunks)
    free_b, _ = torch.cuda.mem_get_info(device)

    if mode == "akv_turbo":
        pad_extra_b = len(model.readers) * 2 * batch_size * H * s_curr * 128 * 2
        want_pad = (
            hist_chunks > 0
            and ((world_size == 1 and batch_size == 1 and hist_chunks <= 83) or (world_size >= 2 and batch_size <= 8))
            and (kv_b + pad_extra_b + 2.5 * (1024**3) < free_b)
        )
    else:
        pad_extra_b = model.num_layers * 2 * batch_size * H * s_curr * 128 * 2
        want_pad = hist_chunks > 0 and (kv_b + pad_extra_b + 2.0 * (1024**3) < free_b)
    used_pad = all_bool_min(want_pad, device, world_size)

    alloc_ok = True
    try:
        if mode == "akv_turbo":
            cache = build_turbo_cache(model, batch_size, hist_chunks, device, pad_prev=used_pad)
        else:
            cache = build_hf_turbo_cache(model, batch_size, hist_chunks, device, pad_tail=used_pad)
    except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
        if "out of memory" in str(e).lower() or isinstance(e, torch.cuda.OutOfMemoryError):
            alloc_ok = False
        else:
            raise

    free_after_kv = torch.cuda.mem_get_info(device)[0] if alloc_ok else -1
    min_free_after_kv = _all_min_i64(free_after_kv, device, world_size)
    if min_free_after_kv < 0:
        _cleanup()
        return _oom_video_dict(mode, world_size, batch_size, hist_chunks, "OOM_cache_alloc")

    if min_free_after_kv < 2.2 * (1024**3):
        b_tile_used = 1
        tile_s_used = 16384 if (batch_size == 1 and world_size >= 2) else 2048
    elif min_free_after_kv < 4.0 * (1024**3):
        b_tile_used = min(batch_size, 1 if world_size == 1 else 2)
        tile_s_used = min(8192 * world_size, 16384)
    elif batch_size > 8:
        b_tile_used = min(batch_size, 2 if world_size == 1 else 8)
        tile_s_used = min(16384 * world_size, 32768)
    else:
        b_tile_used = min(batch_size, 2 if (world_size == 1 and batch_size > 2) else batch_size)
        tile_s_used = default_ts

    if not precheck_and_warm_forward(
        model, mode, batch_size, hist_chunks, b_tile_used, tile_s_used, used_pad, device, world_size
    ):
        _cleanup()
        return _oom_video_dict(mode, world_size, batch_size, hist_chunks, "OOM_workspace_precheck")

    used_cg = bool(
        allow_cg
        and (min_free_after_kv > 3.5 * (1024**3))
        and (hist_chunks <= 335)
        and (batch_size <= 16)
    )

    try:
        kv_bytes_local = persistent_kv_bytes(model, mode, batch_size, hist_chunks)
        sync_all(device, world_size)

        if used_cg:
            s = torch.cuda.Stream(device=device)
            s.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(s):
                for _ in range(3):
                    _ = model.forward_cached(
                        **inp, kv_cache=cache, keep_rows=None, mode=mode, b_tile=b_tile_used, tile_s=tile_s_used
                    )
            torch.cuda.current_stream(device).wait_stream(s)
            sync_all(device, world_size)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s):
                _out_cg = model.forward_cached(
                    **inp, kv_cache=cache, keep_rows=None, mode=mode, b_tile=b_tile_used, tile_s=tile_s_used
                )
            g.replay()
            sync_all(device, world_size)

            torch.cuda.reset_peak_memory_stats(device)
            step_times = []
            for _ in range(iters):
                sync_all(device, world_size)
                t0 = time.perf_counter()
                g.replay()
                sync_all(device, world_size)
                step_times.append((time.perf_counter() - t0) * 1000.0)
        else:
            for _ in range(warmup):
                _ = model.forward_cached(
                    **inp, kv_cache=cache, keep_rows=None, mode=mode, b_tile=b_tile_used, tile_s=tile_s_used
                )
            sync_all(device, world_size)
            torch.cuda.reset_peak_memory_stats(device)
            step_times = []
            for _ in range(iters):
                sync_all(device, world_size)
                t0 = time.perf_counter()
                out = model.forward_cached(
                    **inp, kv_cache=cache, keep_rows=None, mode=mode, b_tile=b_tile_used, tile_s=tile_s_used
                )
                sync_all(device, world_size)
                step_times.append((time.perf_counter() - t0) * 1000.0)
                del out

        peak_alloc_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
        kv_gib_local = kv_bytes_local / (1024**3)
    except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
        if "out of memory" in str(e).lower() or isinstance(e, torch.cuda.OutOfMemoryError):
            oom_err = f"OOM: {str(e).splitlines()[0][:140]}"
        else:
            raise
    finally:
        _cleanup()

    if all_oom_any(oom_err is not None, device, world_size):
        return _oom_video_dict(mode, world_size, batch_size, hist_chunks, oom_err or "peer_oom")

    med_ms = statistics.median(step_times)
    chunk_50_s = (51 * med_ms) / 1000.0
    chunk_4_s = (5 * med_ms) / 1000.0
    return {
        "mode": mode,
        "tp_size": world_size,
        "batch_size": batch_size,
        "hist_chunks": hist_chunks,
        "total_chunks": hist_chunks + 1,
        "latent_frames": (hist_chunks + 1) * 5,
        "rgb_frames": (hist_chunks + 1) * RGB_PER_CHUNK,
        "video_sec": round((hist_chunks + 1) * RGB_PER_CHUNK / 24.0, 2),
        "status": "OK",
        "step_ms_median": round(med_ms, 3),
        "video_tok_per_s": round((batch_size * RPC) / max(med_ms / 1000.0, 1e-9), 1),
        "kv_gib_per_gpu": round(kv_gib_local, 3),
        "kv_gib_total": round(kv_gib_local * world_size, 3),
        "peak_alloc_gib_per_gpu": round(peak_alloc_gib, 3),
        "agg_rgb_fps_50steps": round((batch_size * RGB_PER_CHUNK) / chunk_50_s, 3),
        "agg_rgb_fps_4steps": round((batch_size * RGB_PER_CHUNK) / chunk_4_s, 3),
        "used_cudagraph": used_cg,
        "used_pad_prev": used_pad,
        "b_tile": b_tile_used,
        "tile_s": tile_s_used,
    }


def binary_search_cliff(
    probe_fn, lo_ok: int, hi_oom: int, step_precision: int, rank: int, label: str
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, list[dict[str, Any]]]:
    records: list[dict[str, Any]] = []
    best_ok: dict[str, Any] | None = None
    first_oom: dict[str, Any] | None = None
    while hi_oom - lo_ok > step_precision:
        mid = (lo_ok + hi_oom) // 2
        if step_precision > 1:
            mid = max(lo_ok + step_precision, (mid // step_precision) * step_precision)
            if mid >= hi_oom:
                mid = lo_ok + step_precision
                if mid >= hi_oom:
                    break
        r = probe_fn(mid)
        records.append(r)
        if rank == 0:
            if r["status"] == "OK":
                print(
                    f"  [{label} mid={mid}] OK | pk={r['peak_alloc_gib_per_gpu']:.2f}G/gpu "
                    f"kv={r['kv_gib_total']:.2f}G step={r['step_ms_median']:.1f}ms",
                    flush=True,
                )
            else:
                print(f"  [{label} mid={mid}] OOM", flush=True)
        if r["status"] == "OK":
            lo_ok = mid
            best_ok = r
        else:
            hi_oom = mid
            first_oom = r
    return best_ok, first_oom, records


def run_video_tp(args: argparse.Namespace) -> None:
    rank, world_size, device = init_dist_if_needed()
    t0 = time.time()
    out_data: dict[str, Any] = {
        "tp_size": world_size,
        "tp_label": args.tp_label,
        "device_name": torch.cuda.get_device_name(device),
        "horizon_milestones": [],
        "horizon_cliffs": {},
        "concurrency_cliffs": {},
    }

    horizon_cfg = {
        1: {"hf_turbo": ([4, 5, 6, 7], 1), "akv_turbo": ([215, 240, 255, 270], 5)},
        2: {"hf_turbo": ([27, 33, 35, 37], 1), "akv_turbo": ([503, 1000, 1400, 1600, 1800], 25)},
        4: {"hf_turbo": ([83, 90, 94, 98], 1), "akv_turbo": ([671, 2000, 3500, 4200, 4800], 50)},
        8: {
            "hf_turbo": ([6, 13, 27, 41, 83, 125, 167, 203, 209, 215], 2),
            "akv_turbo": ([6, 13, 27, 41, 83, 125, 167, 203, 671, 2549, 5500, 8200, 8600, 9000], 100),
        },
    }[world_size]

    conc_cfg = {
        1: {"hf_turbo": [(6, 1, 2, 1)], "akv_turbo": [(6, 4, 8, 1), (13, 3, 7, 1), (41, 2, 6, 1), (83, 1, 5, 1)]},
        2: {
            "hf_turbo": [(6, 4, 8, 1), (13, 1, 5, 1), (27, 1, 3, 1)],
            "akv_turbo": [(6, 20, 40, 1), (13, 18, 36, 1), (41, 14, 28, 1), (83, 10, 20, 1)],
        },
        4: {
            "hf_turbo": [(6, 12, 20, 1), (13, 6, 12, 1), (41, 1, 5, 1), (83, 1, 3, 1)],
            "akv_turbo": [(6, 68, 100, 2), (13, 60, 92, 2), (41, 40, 68, 2), (83, 28, 48, 1)],
        },
        8: {
            "hf_turbo": [
                (6, 30, 42, 1), (13, 14, 20, 1), (27, 6, 10, 1), (41, 4, 8, 1),
                (83, 1, 4, 1), (125, 1, 3, 1), (167, 1, 3, 1), (209, 0, 2, 1),
            ],
            "akv_turbo": [
                (6, 144, 212, 2), (13, 128, 184, 2), (27, 96, 152, 2), (41, 96, 128, 2),
                (83, 68, 96, 2), (125, 52, 76, 2), (167, 40, 64, 2), (209, 34, 56, 2),
            ],
        },
    }[world_size]

    for mode in ("hf_turbo", "akv_turbo"):
        is_akv = mode == "akv_turbo"
        model = LastKVH3Model.build_fast_on_device(device, is_akv=is_akv, tp_size=world_size, tp_rank=rank, seed=42)
        model.prepare_turbo()
        sync_all(device, world_size)

        grid, h_prec = horizon_cfg[mode]
        lo_ok = 0
        hi_oom = best_ok = first_oom = None
        for k in grid:
            wm = 0 if k >= 2000 else 1
            its = 1 if k >= 2000 else (2 if k >= 500 else 4)
            r = measure_video_extreme(model, mode, 1, k, device, world_size, warmup=wm, iters=its, allow_cg=(k <= 335))
            out_data["horizon_milestones"].append(r)
            if r["status"] == "OK":
                lo_ok, best_ok = k, r
            else:
                hi_oom, first_oom = k, r
                break

        while hi_oom is None:
            nxt = int(lo_ok * 1.15) + h_prec
            r = measure_video_extreme(model, mode, 1, nxt, device, world_size, warmup=0, iters=1, allow_cg=False)
            out_data["horizon_milestones"].append(r)
            if r["status"] == "OK":
                lo_ok, best_ok = nxt, r
            else:
                hi_oom, first_oom = nxt, r

        b_ok, f_oom, _ = binary_search_cliff(
            lambda kk: measure_video_extreme(
                model, mode, 1, kk, device, world_size, warmup=0 if kk >= 1500 else 1, iters=1 if kk >= 1500 else 2, allow_cg=(kk <= 335)
            ),
            lo_ok, hi_oom, h_prec, rank, f"H-CLIFF {mode}",
        )
        out_data["horizon_cliffs"][mode] = {"max_ok": b_ok or best_ok, "first_oom": f_oom or first_oom}

        out_data["concurrency_cliffs"][mode] = {}
        for k, b_lo_guess, b_hi_guess, b_prec in conc_cfg[mode]:
            c_lo_ok = 0
            c_best_ok = c_hi_oom = c_first_oom = None
            if b_lo_guess > 0:
                r_lo = measure_video_extreme(model, mode, b_lo_guess, k, device, world_size, warmup=1, iters=2, allow_cg=False)
                if r_lo["status"] == "OK":
                    c_lo_ok, c_best_ok = b_lo_guess, r_lo
                else:
                    c_hi_oom, c_first_oom = b_lo_guess, r_lo
                    if b_lo_guess > 1:
                        r1 = measure_video_extreme(model, mode, 1, k, device, world_size, warmup=1, iters=2, allow_cg=False)
                        if r1["status"] == "OK":
                            c_lo_ok, c_best_ok = 1, r1
                        else:
                            c_hi_oom, c_first_oom = 1, r1
            else:
                r1 = measure_video_extreme(model, mode, 1, k, device, world_size, warmup=1, iters=2, allow_cg=False)
                if r1["status"] == "OK":
                    c_lo_ok, c_best_ok = 1, r1
                else:
                    c_hi_oom, c_first_oom = 1, r1

            if c_hi_oom is None:
                cur = max(b_hi_guess, c_lo_ok + b_prec)
                while True:
                    r_hi = measure_video_extreme(model, mode, cur, k, device, world_size, warmup=1, iters=2, allow_cg=False)
                    if r_hi["status"] == "OK":
                        c_lo_ok, c_best_ok = cur, r_hi
                        cur = int(cur * 1.25) + b_prec
                    else:
                        c_hi_oom, c_first_oom = cur, r_hi
                        break

            if c_lo_ok > 0 and c_hi_oom > c_lo_ok + b_prec:
                b_ok2, f_oom2, _ = binary_search_cliff(
                    lambda bb: measure_video_extreme(model, mode, bb, k, device, world_size, warmup=1, iters=2, allow_cg=False),
                    c_lo_ok, c_hi_oom, b_prec, rank, f"C-CLIFF {mode} k={k}",
                )
                c_best_ok = b_ok2 or c_best_ok
                c_first_oom = f_oom2 or c_first_oom

            out_data["concurrency_cliffs"][mode][str(k)] = {
                "max_B": 0 if c_best_ok is None else c_best_ok["batch_size"],
                "max_ok": c_best_ok,
                "first_oom": c_first_oom,
            }

        del model
        gc.collect()
        torch.cuda.empty_cache()
        sync_all(device, world_size)

    if rank == 0:
        out_data["wall_seconds"] = round(time.time() - t0, 2)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out_data, f, indent=2)
        print(f"DONE video_tp ({args.tp_label}) in {out_data['wall_seconds']}s -> {args.out}", flush=True)

    if world_size > 1:
        dist.destroy_process_group()


@torch.inference_mode()
def run_nvs_1gpu(args: argparse.Namespace) -> None:
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    t0 = time.time()
    out_data: dict[str, Any] = {
        "device_name": torch.cuda.get_device_name(dev),
        "max_context_views_1gpu": {},
        "subview_ray_queries_1gpu": [],
    }

    for dom, cfg_spec in [
        ("objaverse", {"fullkv_turbo": (60, 74, 2), "lastkv_turbo": (1400, 1720, 16)}),
        ("dl3dv", {"fullkv_turbo": (256, 296, 4), "lastkv_turbo": (5600, 6800, 64)}),
    ]:
        cfg = NVSConfig.for_domain(dom)
        sv = cfg.tokens_per_view
        m = NVSTurboModel(cfg, tp_size=1).to(dev, torch.bfloat16).eval().prepare_turbo()
        H = m.blocks[0].heads
        D = cfg.head_dim
        intr, c2w = make_dummy_cameras(1, 1, cfg.image_size, dev)
        out_data["max_context_views_1gpu"][dom] = {}

        for mode in ("fullkv_turbo", "lastkv_turbo"):
            lo_g, hi_g, prec = cfg_spec[mode]
            l_kv = 1 if mode == "lastkv_turbo" else cfg.layers

            def probe_views(v_ctx: int) -> dict[str, Any]:
                clear_cuda(m)
                sh = v_ctx * sv
                kb = vb = None
                try:
                    if mode == "lastkv_turbo":
                        kb = torch.empty((1, H, sh + sv, D), device=dev, dtype=torch.bfloat16)
                        vb = torch.empty((1, H, sh + sv, D), device=dev, dtype=torch.bfloat16)
                        tok = m.tokens_target_turbo(intr, c2w)
                        torch.cuda.reset_peak_memory_stats(dev)
                        t_s0 = time.perf_counter()
                        y = m.image_token_decoder(m.forward_lastkv_turbo(tok, kb, vb, pos=sh)).float()
                        torch.cuda.synchronize(dev)
                        dt_ms = (time.perf_counter() - t_s0) * 1000.0
                        del y, tok
                    else:
                        kb = [torch.empty((1, H, sh, D), device=dev, dtype=torch.bfloat16) for _ in range(cfg.layers)]
                        vb = [torch.empty((1, H, sh, D), device=dev, dtype=torch.bfloat16) for _ in range(cfg.layers)]
                        tok = m.tokens_target_turbo(intr, c2w)
                        torch.cuda.reset_peak_memory_stats(dev)
                        t_s0 = time.perf_counter()
                        y = m.image_token_decoder(
                            m.forward_fullkv_turbo(tok, kb, vb, pos=sh, compact_scratch=True)
                        ).float()
                        torch.cuda.synchronize(dev)
                        dt_ms = (time.perf_counter() - t_s0) * 1000.0
                        del y, tok
                    pk = torch.cuda.max_memory_allocated(dev) / (1024**3)
                    kv_gib = (l_kv * 2 * H * sh * D * 2) / (1024**3)
                    return {
                        "status": "OK",
                        "domain": dom,
                        "image_size": cfg.image_size,
                        "mode": mode,
                        "v_ctx": v_ctx,
                        "ctx_tokens": sh,
                        "kv_gib": round(kv_gib, 3),
                        "peak_alloc_gib_per_gpu": round(pk, 3),
                        "kv_gib_total": round(kv_gib, 3),
                        "step_ms_median": round(dt_ms, 2),
                    }
                except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
                    if "out of memory" in str(e).lower() or isinstance(e, torch.cuda.OutOfMemoryError):
                        return {"status": "OOM", "domain": dom, "mode": mode, "v_ctx": v_ctx, "ctx_tokens": sh}
                    raise
                finally:
                    del kb, vb
                    clear_cuda(m)

            lo_ok = 0
            best_ok = hi_oom = first_oom = None
            r_lo = probe_views(lo_g)
            if r_lo["status"] == "OK":
                lo_ok, best_ok = lo_g, r_lo
            else:
                hi_oom, first_oom = lo_g, r_lo
                lo_ok = max(prec, lo_g // 2)
                best_ok = probe_views(lo_ok)

            if hi_oom is None:
                cur = hi_g
                while True:
                    r_hi = probe_views(cur)
                    if r_hi["status"] == "OK":
                        lo_ok, best_ok = cur, r_hi
                        cur = int(cur * 1.15) + prec
                    else:
                        hi_oom, first_oom = cur, r_hi
                        break

            b_ok, f_oom, _ = binary_search_cliff(probe_views, lo_ok, hi_oom, prec, 0, f"NVS-{dom}-{mode}")
            out_data["max_context_views_1gpu"][dom][mode] = {"max_ok": b_ok or best_ok, "first_oom": f_oom or first_oom}

        # Interactive Sub-View Ray / Patch Queries (CUDAGraph on BOTH Full-KV & LastKV)
        v_list = [48, 256] if dom == "dl3dv" else [16, 64]
        for v_ctx in v_list:
            sh = v_ctx * sv
            for mode in ("fullkv_turbo", "lastkv_turbo"):
                clear_cuda(m)
                l_kv = 1 if mode == "lastkv_turbo" else cfg.layers
                try:
                    if mode == "lastkv_turbo":
                        kb = torch.randn((1, H, sh + sv, D), device=dev, dtype=torch.bfloat16) * 0.02
                        vb = torch.randn((1, H, sh + sv, D), device=dev, dtype=torch.bfloat16) * 0.02
                        use_comp = False
                    else:
                        free_b, _ = torch.cuda.mem_get_info(dev)
                        need_inpl = cfg.layers * 2 * H * (sh + sv) * D * 2
                        use_comp = need_inpl + 2.5 * (1024**3) > free_b
                        alloc_s = sh if use_comp else (sh + sv)
                        kb = [torch.randn((1, H, alloc_s, D), device=dev, dtype=torch.bfloat16) * 0.02 for _ in range(cfg.layers)]
                        vb = [torch.randn((1, H, alloc_s, D), device=dev, dtype=torch.bfloat16) * 0.02 for _ in range(cfg.layers)]
                except torch.cuda.OutOfMemoryError:
                    clear_cuda(m)
                    continue

                tok_full = m.tokens_target_turbo(intr, c2w)
                for sq in (64, 256, 1024, 4096):
                    if sq > sv:
                        continue
                    tok_sq = tok_full[:, :sq, :].contiguous()
                    free_now, _ = torch.cuda.mem_get_info(dev)
                    use_cg = free_now > 1.5 * (1024**3)
                    if use_cg:
                        s = torch.cuda.Stream(device=dev)
                        s.wait_stream(torch.cuda.current_stream(dev))
                        with torch.cuda.stream(s):
                            for _ in range(3):
                                _ = m.decode_patches_turbo(
                                    m.forward_lastkv_turbo(tok_sq, kb, vb, pos=sh)
                                    if mode == "lastkv_turbo"
                                    else m.forward_fullkv_turbo(tok_sq, kb, vb, pos=sh, compact_scratch=use_comp)
                                )
                        torch.cuda.current_stream(dev).wait_stream(s)
                        g = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g, stream=s):
                            _o = m.decode_patches_turbo(
                                m.forward_lastkv_turbo(tok_sq, kb, vb, pos=sh)
                                if mode == "lastkv_turbo"
                                else m.forward_fullkv_turbo(tok_sq, kb, vb, pos=sh, compact_scratch=use_comp)
                            )
                        g.replay()
                        torch.cuda.synchronize(dev)
                        its = 20 if sq <= 256 else 10
                        t_s0 = time.perf_counter()
                        for _ in range(its):
                            g.replay()
                        torch.cuda.synchronize(dev)
                        ms = (time.perf_counter() - t_s0) * 1000.0 / its
                        del g, _o
                    else:
                        for _ in range(2):
                            _ = m.decode_patches_turbo(
                                m.forward_lastkv_turbo(tok_sq, kb, vb, pos=sh)
                                if mode == "lastkv_turbo"
                                else m.forward_fullkv_turbo(tok_sq, kb, vb, pos=sh, compact_scratch=use_comp)
                            )
                        torch.cuda.synchronize(dev)
                        its = 6
                        t_s0 = time.perf_counter()
                        for _ in range(its):
                            _ = m.decode_patches_turbo(
                                m.forward_lastkv_turbo(tok_sq, kb, vb, pos=sh)
                                if mode == "lastkv_turbo"
                                else m.forward_fullkv_turbo(tok_sq, kb, vb, pos=sh, compact_scratch=use_comp)
                            )
                        torch.cuda.synchronize(dev)
                        ms = (time.perf_counter() - t_s0) * 1000.0 / its

                    out_data["subview_ray_queries_1gpu"].append(
                        {
                            "domain": dom,
                            "image_size": cfg.image_size,
                            "v_ctx": v_ctx,
                            "ctx_tokens": sh,
                            "mode": mode,
                            "s_q_patches": sq,
                            "rays_per_query": sq * 64,
                            "used_cudagraph": use_cg,
                            "ms_per_query": round(ms, 3),
                            "queries_per_s": round(1000.0 / ms, 2),
                            "mrays_per_s": round((sq * 64 / 1e6) * (1000.0 / ms), 3),
                            "kv_gib": round((l_kv * 2 * H * sh * D * 2) / (1024**3), 3),
                        }
                    )
                del kb, vb, tok_full
                clear_cuda(m)
        del m
        clear_cuda()

    out_data["wall_seconds"] = round(time.time() - t0, 2)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out_data, f, indent=2)
    print(f"DONE nvs_1gpu in {out_data['wall_seconds']}s -> {args.out}", flush=True)


@torch.inference_mode()
def _bench_3d_sim_point(
    model: NVSTurboModel,
    dom: str,
    mode: str,
    tp_deg: int,
    world_size: int,
    b_res: int,
    b_step: int,
    v_ctx: int,
    dev: torch.device,
    warmup: int = 2,
    iters: int = 4,
) -> dict[str, Any]:
    cfg = model.config
    sv = cfg.tokens_per_view
    sh = v_ctx * sv
    H = model.blocks[0].heads
    D = cfg.head_dim
    l_kv = 1 if mode == "lastkv_turbo" else cfg.layers
    num_replicas = world_size // tp_deg
    topo = f"{num_replicas}xTP{tp_deg}"
    clear_cuda(model)
    torch.cuda.synchronize(dev)
    dist.barrier()

    kb = vb = g = None
    alloc_ok = True
    try:
        kb_bytes = l_kv * 2 * b_res * H * sh * D * 2
        inpl_extra = l_kv * 2 * b_res * H * sv * D * 2
        comp_extra = 2 * b_step * H * (sh + sv) * D * 2
        free_b, _ = torch.cuda.mem_get_info(dev)
        want_inpl = (kb_bytes + inpl_extra + 1.2 * (1024**3) < free_b) or (inpl_extra <= comp_extra)
        use_tail = all_bool_min(want_inpl, dev, world_size)
        if mode == "lastkv_turbo":
            s_alloc = (sh + sv) if use_tail else sh
            kb = torch.full((b_res, H, s_alloc, D), 0.01, device=dev, dtype=torch.bfloat16)
            vb = torch.full((b_res, H, s_alloc, D), 0.01, device=dev, dtype=torch.bfloat16)
        else:
            s_alloc = (sh + sv) if use_tail else sh
            kb = [torch.full((b_res, H, s_alloc, D), 0.01, device=dev, dtype=torch.bfloat16) for _ in range(cfg.layers)]
            vb = [torch.full((b_res, H, s_alloc, D), 0.01, device=dev, dtype=torch.bfloat16) for _ in range(cfg.layers)]
    except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
        if "out of memory" in str(e).lower() or isinstance(e, torch.cuda.OutOfMemoryError):
            alloc_ok = False
        else:
            raise

    free_after = torch.cuda.mem_get_info(dev)[0] if alloc_ok else -1
    min_free = _all_min_i64(free_after, dev, world_size)
    if min_free < 0:
        del kb, vb
        clear_cuda(model)
        return {
            "domain": dom,
            "mode": mode,
            "topology": topo,
            "v_ctx": v_ctx,
            "node_resident_scenes": num_replicas * b_res,
            "status": "OOM",
        }

    intr, c2w = make_dummy_cameras(b_step, 1, cfg.image_size, dev)
    used_cg = bool(use_tail and (min_free > 2.0 * (1024**3)))

    def _step() -> torch.Tensor:
        tok = model.tokens_target_turbo(intr, c2w)
        if mode == "lastkv_turbo":
            if use_tail:
                out_t = model.forward_lastkv_turbo(tok, kb[:b_step], vb[:b_step], pos=sh)
            else:
                ks = model.ws._get("ks_c", (b_step, H, sh + sv, D), dev, torch.bfloat16)
                vs = model.ws._get("vs_c", (b_step, H, sh + sv, D), dev, torch.bfloat16)
                ks[:, :, :sh, :].copy_(kb[:b_step])
                vs[:, :, :sh, :].copy_(vb[:b_step])
                out_t = model.forward_lastkv_turbo(tok, ks, vs, pos=sh)
        else:
            out_t = model.forward_fullkv_turbo(tok, kb, vb, pos=sh, b0=0, b1=b_step, compact_scratch=(not use_tail))
        return model.image_token_decoder(out_t).float()

    oom_run = False
    try:
        if used_cg:
            s = torch.cuda.Stream(device=dev)
            s.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(s):
                for _ in range(3):
                    _ = _step()
            torch.cuda.current_stream(dev).wait_stream(s)
            torch.cuda.synchronize(dev)
            dist.barrier()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s):
                _o = _step()
            g.replay()
            torch.cuda.synchronize(dev)
            dist.barrier()
            torch.cuda.reset_peak_memory_stats(dev)
            dist.barrier()
            t0 = time.perf_counter()
            for _ in range(iters):
                g.replay()
            torch.cuda.synchronize(dev)
            dist.barrier()
            elapsed = time.perf_counter() - t0
        else:
            for _ in range(warmup):
                _ = _step()
            torch.cuda.synchronize(dev)
            dist.barrier()
            torch.cuda.reset_peak_memory_stats(dev)
            dist.barrier()
            t0 = time.perf_counter()
            for _ in range(iters):
                _ = _step()
            torch.cuda.synchronize(dev)
            dist.barrier()
            elapsed = time.perf_counter() - t0

        pk_t = torch.tensor([torch.cuda.max_memory_allocated(dev) / (1024**3)], device=dev, dtype=torch.float32)
        dist.all_reduce(pk_t, op=dist.ReduceOp.MAX)
        peak_max = float(pk_t.item())
    except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
        if "out of memory" in str(e).lower() or isinstance(e, torch.cuda.OutOfMemoryError):
            oom_run = True
        else:
            raise
    finally:
        del kb, vb, g
        clear_cuda(model)

    if all_oom_any(oom_run, dev, world_size):
        return {
            "domain": dom,
            "mode": mode,
            "topology": topo,
            "v_ctx": v_ctx,
            "node_resident_scenes": num_replicas * b_res,
            "status": "OOM",
        }

    step_s = elapsed / iters
    agg_vps = (num_replicas * b_step) / step_s
    return {
        "domain": dom,
        "mode": mode,
        "topology": topo,
        "tp_size": tp_deg,
        "v_ctx": v_ctx,
        "ctx_tokens": sh,
        "b_res_per_replica": b_res,
        "b_step_per_replica": b_step,
        "node_resident_scenes": num_replicas * b_res,
        "status": "OK",
        "step_ms_wall_all8": round(step_s * 1000.0, 3),
        "node_aggregate_views_per_s": round(agg_vps, 3),
        "node_aggregate_tok_per_s": round(agg_vps * sv, 1),
        "peak_alloc_gib_max_gpu": round(peak_max, 3),
        "used_cudagraph": used_cg,
    }


def run_node_8gpu(args: argparse.Namespace) -> None:
    """Barrier-synchronized all-8-GPU simultaneous whole-node Video & 3D extreme serving benchmark."""
    rank, world_size, dev = init_dist_if_needed()
    assert world_size == 8, f"node_8gpu requires world_size=8, got {world_size}"
    t0 = time.time()

    subgroups: dict[int, tuple[Any, int]] = {}
    for tp_deg in (1, 2, 4, 8):
        if tp_deg == 1:
            subgroups[1] = (None, 0)
        elif tp_deg == 8:
            subgroups[8] = (dist.group.WORLD, rank)
        else:
            my_grp = None
            for g_idx in range(world_size // tp_deg):
                ranks = list(range(g_idx * tp_deg, (g_idx + 1) * tp_deg))
                grp = dist.new_group(ranks=ranks)
                if rank in ranks:
                    my_grp = grp
            subgroups[tp_deg] = (my_grp, rank % tp_deg)

    video_sim: list[dict[str, Any]] = []
    nvs_sim: list[dict[str, Any]] = []

    @torch.no_grad()
    def run_sim_vid_point(model, mode, tp_deg, batch_size, hist_chunks, warmup=2, iters=5):
        model.akv_workspace.clear()
        model.turbo_workspace.clear()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(dev)
        dist.barrier()

        num_replicas = world_size // tp_deg
        cache = inp = te = g = None
        oom_err = None
        default_ts = min(16384 * max(1, tp_deg), 131072)

        def _cleanup_sim():
            nonlocal cache, inp, te, g
            del cache, inp, te, g
            cache = inp = te = g = None
            model.akv_workspace.clear()
            model.turbo_workspace.clear()
            gc.collect()
            torch.cuda.empty_cache()

        def _sim_oom_ret():
            return {
                "domain": "video",
                "mode": mode,
                "topology": f"{num_replicas}xTP{tp_deg}",
                "tp_size": tp_deg,
                "batch_per_replica": batch_size,
                "node_total_streams": num_replicas * batch_size,
                "hist_chunks": hist_chunks,
                "video_sec": round((hist_chunks + 1) * RGB_PER_CHUNK / 24.0, 2),
                "status": "OOM",
            }

        pre_ok = True
        try:
            te = encode_text_microbatched(model, batch_size, dev)
            inp = make_chunk_inputs(batch_size, hist_chunks, text_embeds=te, sigma_val=0.5, device=dev)
        except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
            if "out of memory" in str(e).lower() or isinstance(e, torch.cuda.OutOfMemoryError):
                pre_ok = False
            else:
                raise
        if not all_bool_min(pre_ok, dev, world_size):
            _cleanup_sim()
            return _sim_oom_ret()

        H = model.transformer_blocks[0].attn.heads
        s_curr = TEXT_LEN + RPC
        kv_b = persistent_kv_bytes(model, mode, batch_size, hist_chunks)
        free_b, _ = torch.cuda.mem_get_info(dev)

        if mode == "akv_turbo":
            pad_extra_b = len(model.readers) * 2 * batch_size * H * s_curr * 128 * 2
            want_pad = (
                hist_chunks > 0
                and ((tp_deg == 1 and batch_size == 1 and hist_chunks <= 83) or (tp_deg >= 2 and batch_size <= 8))
                and (kv_b + pad_extra_b + 2.5 * (1024**3) < free_b)
            )
        else:
            pad_extra_b = model.num_layers * 2 * batch_size * H * s_curr * 128 * 2
            want_pad = hist_chunks > 0 and (kv_b + pad_extra_b + 2.0 * (1024**3) < free_b)
        used_pad = all_bool_min(want_pad, dev, world_size)

        alloc_ok = True
        try:
            if mode == "akv_turbo":
                cache = build_turbo_cache(model, batch_size, hist_chunks, dev, pad_prev=used_pad)
            else:
                cache = build_hf_turbo_cache(model, batch_size, hist_chunks, dev, pad_tail=used_pad)
        except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
            if "out of memory" in str(e).lower() or isinstance(e, torch.cuda.OutOfMemoryError):
                alloc_ok = False
            else:
                raise

        free_after_kv = torch.cuda.mem_get_info(dev)[0] if alloc_ok else -1
        min_free_after_kv = _all_min_i64(free_after_kv, dev, world_size)
        if min_free_after_kv < 0:
            _cleanup_sim()
            return _sim_oom_ret()

        if min_free_after_kv < 2.2 * (1024**3):
            b_tile_used = 1
            tile_s_used = 16384 if (batch_size == 1 and tp_deg >= 2) else 2048
        elif min_free_after_kv < 4.0 * (1024**3):
            b_tile_used = min(batch_size, 1 if tp_deg == 1 else 2)
            tile_s_used = min(8192 * tp_deg, 16384)
        elif batch_size > 8:
            b_tile_used = min(batch_size, 2 if tp_deg == 1 else 8)
            tile_s_used = min(16384 * tp_deg, 32768)
        else:
            b_tile_used = min(batch_size, 2 if (tp_deg == 1 and batch_size > 2) else batch_size)
            tile_s_used = default_ts

        if not precheck_and_warm_forward(
            model, mode, batch_size, hist_chunks, b_tile_used, tile_s_used, used_pad, dev, world_size
        ):
            _cleanup_sim()
            return _sim_oom_ret()

        cg_min = 2.0 * (1024**3) if tp_deg == 1 else 3.5 * (1024**3)
        used_cg = bool((min_free_after_kv > cg_min) and (hist_chunks <= 335) and (batch_size <= 16))

        try:
            if used_cg:
                s = torch.cuda.Stream(device=dev)
                s.wait_stream(torch.cuda.current_stream(dev))
                with torch.cuda.stream(s):
                    for _ in range(3):
                        _ = model.forward_cached(**inp, kv_cache=cache, keep_rows=None, mode=mode, b_tile=b_tile_used, tile_s=tile_s_used)
                torch.cuda.current_stream(dev).wait_stream(s)
                torch.cuda.synchronize(dev)
                dist.barrier()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=s):
                    _o = model.forward_cached(**inp, kv_cache=cache, keep_rows=None, mode=mode, b_tile=b_tile_used, tile_s=tile_s_used)
                g.replay()
                torch.cuda.synchronize(dev)
                dist.barrier()
                torch.cuda.reset_peak_memory_stats(dev)
                dist.barrier()
                t_s0 = time.perf_counter()
                for _ in range(iters):
                    g.replay()
                torch.cuda.synchronize(dev)
                dist.barrier()
                elapsed = time.perf_counter() - t_s0
            else:
                for _ in range(warmup):
                    _ = model.forward_cached(**inp, kv_cache=cache, keep_rows=None, mode=mode, b_tile=b_tile_used, tile_s=tile_s_used)
                torch.cuda.synchronize(dev)
                dist.barrier()
                torch.cuda.reset_peak_memory_stats(dev)
                dist.barrier()
                t_s0 = time.perf_counter()
                for _ in range(iters):
                    _ = model.forward_cached(**inp, kv_cache=cache, keep_rows=None, mode=mode, b_tile=b_tile_used, tile_s=tile_s_used)
                torch.cuda.synchronize(dev)
                dist.barrier()
                elapsed = time.perf_counter() - t_s0

            step_ms = (elapsed * 1000.0) / iters
            pk_t = torch.tensor([torch.cuda.max_memory_allocated(dev) / (1024**3)], device=dev, dtype=torch.float32)
            dist.all_reduce(pk_t, op=dist.ReduceOp.MAX)
            peak_max = float(pk_t.item())
            kv_node = (kv_b * world_size) / (1024**3)
        except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
            if "out of memory" in str(e).lower() or isinstance(e, torch.cuda.OutOfMemoryError):
                oom_err = str(e).splitlines()[0][:140]
            else:
                raise
        finally:
            _cleanup_sim()

        if all_oom_any(oom_err is not None, dev, world_size):
            return _sim_oom_ret()

        tot_str = num_replicas * batch_size
        return {
            "domain": "video",
            "mode": mode,
            "topology": f"{num_replicas}xTP{tp_deg}",
            "tp_size": tp_deg,
            "batch_per_replica": batch_size,
            "node_total_streams": tot_str,
            "hist_chunks": hist_chunks,
            "video_sec": round((hist_chunks + 1) * RGB_PER_CHUNK / 24.0, 2),
            "status": "OK",
            "step_ms_wall_all8": round(step_ms, 3),
            "node_video_tok_per_s": round((tot_str * RPC) / (step_ms / 1000.0), 1),
            "node_rgb_fps_4steps": round((tot_str * RGB_PER_CHUNK) / ((5 * step_ms) / 1000.0), 3),
            "node_rgb_fps_50steps": round((tot_str * RGB_PER_CHUNK) / ((51 * step_ms) / 1000.0), 3),
            "kv_gib_node_total": round(kv_node, 3),
            "peak_alloc_gib_max_gpu": round(peak_max, 3),
            "used_cudagraph": used_cg,
            "used_pad": used_pad,
            "b_tile": b_tile_used,
            "tile_s": tile_s_used,
        }

    video_plan = [
        ("hf_turbo", 2, [(6, 3), (13, 2), (27, 1)]),
        ("hf_turbo", 4, [(6, 8), (13, 6), (27, 3), (41, 2), (83, 1)]),
        ("hf_turbo", 8, [(6, 16), (13, 12), (27, 6), (41, 4), (83, 2), (125, 1), (167, 1), (203, 1)]),
        ("akv_turbo", 1, [(6, 4), (13, 3), (27, 2), (41, 2), (83, 1), (125, 1), (167, 1), (203, 1)]),
        ("akv_turbo", 2, [(6, 8), (41, 8), (83, 8), (125, 4), (167, 4), (203, 4)]),
        ("akv_turbo", 4, [(83, 8), (125, 8), (167, 8), (203, 8)]),
        ("akv_turbo", 8, [(83, 16), (125, 16), (167, 16), (203, 1), (203, 16)]),
    ]
    for mode, tp_deg, pts in video_plan:
        grp, tp_r = subgroups[tp_deg]
        model = LastKVH3Model.build_fast_on_device(
            dev, is_akv=(mode == "akv_turbo"), tp_size=tp_deg, tp_rank=tp_r, tp_group=grp, seed=42
        )
        model.prepare_turbo()
        dist.barrier()
        for k, b_rep in pts:
            video_sim.append(run_sim_vid_point(model, mode, tp_deg, b_rep, k, warmup=2, iters=5 if k <= 83 else 3))
        del model
        gc.collect()
        torch.cuda.empty_cache()
        dist.barrier()

    nvs_plan = [
        ("dl3dv", 1, "fullkv_turbo", 256, 1, 1),
        ("dl3dv", 1, "fullkv_turbo", 512, 1, 1),
        ("dl3dv", 4, "fullkv_turbo", 512, 1, 1),
        ("dl3dv", 1, "lastkv_turbo", 256, 25, 1),
        ("dl3dv", 1, "lastkv_turbo", 256, 8, 8),
        ("dl3dv", 1, "lastkv_turbo", 512, 12, 1),
        ("dl3dv", 1, "lastkv_turbo", 512, 4, 4),
        ("objaverse", 1, "fullkv_turbo", 64, 1, 1),
        ("objaverse", 1, "fullkv_turbo", 128, 1, 1),
        ("objaverse", 4, "fullkv_turbo", 128, 1, 1),
        ("objaverse", 1, "lastkv_turbo", 64, 25, 1),
        ("objaverse", 1, "lastkv_turbo", 64, 8, 4),
        ("objaverse", 1, "lastkv_turbo", 128, 12, 1),
        ("objaverse", 1, "lastkv_turbo", 128, 4, 2),
    ]
    for dom, tp_deg, mode, v_ctx, b_res, b_step in nvs_plan:
        grp, tp_r = subgroups[tp_deg]
        cfg = NVSConfig.for_domain(dom)
        m = NVSTurboModel(cfg, tp_size=tp_deg, tp_rank=tp_r, tp_group=grp).to(dev, torch.bfloat16).eval().prepare_turbo()
        dist.barrier()
        nvs_sim.append(_bench_3d_sim_point(m, dom, mode, tp_deg, world_size, b_res, b_step, v_ctx, dev))
        del m
        clear_cuda()
        dist.barrier()

    if rank == 0:
        out = {
            "device_name": torch.cuda.get_device_name(dev),
            "world_size": world_size,
            "video_simultaneous_extreme": video_sim,
            "nvs_simultaneous_extreme": nvs_sim,
            "wall_seconds": round(time.time() - t0, 2),
        }
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(f"DONE node_8gpu in {out['wall_seconds']}s -> {args.out}", flush=True)

    dist.destroy_process_group()


def main() -> None:
    ap = argparse.ArgumentParser(description="Symmetric Full-KV Turbo vs LastKV Turbo H100 Extreme Benchmark Suite.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("video_tp", help="Exact OOM-cliff Video Horizon & Concurrency (TP=1..8).")
    p1.add_argument("--tp-label", required=True)
    p1.add_argument("--out", required=True)
    p2 = sub.add_parser("nvs_1gpu", help="1xH100 3D Max Context Views & Sub-View Ray Query Throughput.")
    p2.add_argument("--out", required=True)
    p3 = sub.add_parser("node_8gpu", help="All-8-GPU Simultaneous Whole-Node Video & 3D Serving.")
    p3.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.cmd == "video_tp":
        run_video_tp(args)
    elif args.cmd == "nvs_1gpu":
        run_nvs_1gpu(args)
    else:
        run_node_8gpu(args)


if __name__ == "__main__":
    main()
