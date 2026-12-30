#!/usr/bin/env python3
"""Benchmark & Exact Parity Verifier for 3D LastKV-NVS (24L -> 1L, 184.8M params).

Compares zero-copy ``StaticLastKVCache`` (``lastkv_fast``) against 24-layer Full-KV
(``fullkv_fast``) across view counts and resolutions (DL3DV 512^2 and Objaverse 1024^2).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from typing import Any

import torch
import torch.distributed as dist

from lastkv.models.nvs_3d import LastKVNVSModel, NVSConfig, NVSTurboModel


def make_dummy_cameras(b: int, v: int, size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    intr = torch.tensor([float(size), float(size), size / 2.0, size / 2.0], device=device, dtype=torch.float32)
    intr = intr.view(1, 1, 4).expand(b, v, 4).contiguous()
    c2w = torch.eye(4, device=device, dtype=torch.float32).view(1, 1, 4, 4).repeat(b, v, 1, 1)
    c2w[:, :, 0, 3] = torch.linspace(-0.3, 0.3, v, device=device, dtype=torch.float32).view(1, v)
    c2w[:, :, 2, 3] = -2.0
    return intr, c2w


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _clear(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


@torch.inference_mode()
def verify_equivalence(device: torch.device, domain: str = "dl3dv") -> dict[str, Any]:
    torch.manual_seed(42)
    cfg = NVSConfig.for_domain(domain)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = LastKVNVSModel(cfg).to(device=device, dtype=dtype).eval()
    n_tensors = len(model.state_dict())
    n_params = sum(p.numel() for p in model.parameters())
    assert n_tensors == 196, f"Expected 196 state_dict tensors, got {n_tensors}"
    assert n_params == 184_800_768, f"Expected 184,800,768 params, got {n_params}"

    b, v_ctx, v_tgt = 1, 3, 2
    ctx_imgs = torch.rand(b, v_ctx, 3, cfg.image_size, cfg.image_size, device=device, dtype=torch.float32)
    ctx_intr, ctx_c2w = make_dummy_cameras(b, v_ctx, cfg.image_size, device)
    tgt_intr, tgt_c2w = make_dummy_cameras(b, v_tgt, cfg.image_size, device)
    tgt_c2w[:, :, 1, 3] = 0.15

    cache_ref = model.encode_context_views(ctx_intr, ctx_c2w, ctx_imgs, fast=False)
    out_ref = model.render_target_views(tgt_intr, tgt_c2w, cache_ref, fast=False)

    cache_fast = model.allocate_cache(b, v_ctx + 1, device=device, dtype=dtype)
    model.encode_context_views(ctx_intr, ctx_c2w, ctx_imgs, cache=cache_fast, fast=True)
    out_fast = model.render_target_views(tgt_intr, tgt_c2w, cache_fast, fast=True, cudagraph=True)

    fk_ref_cache = model.encode_context_views_fullkv(ctx_intr, ctx_c2w, ctx_imgs, fast=False)
    fk_out_ref = model.render_target_views_fullkv(tgt_intr, tgt_c2w, fk_ref_cache, fast=False)

    fk_fast_cache = model.allocate_fullkv_cache(b, v_ctx + 1, device=device, dtype=dtype)
    model.encode_context_views_fullkv(ctx_intr, ctx_c2w, ctx_imgs, cache=fk_fast_cache, fast=True)
    fk_out_fast = model.render_target_views_fullkv(tgt_intr, tgt_c2w, fk_fast_cache, fast=True, cudagraph=True)

    diff = float((out_ref - out_fast).abs().max().item())
    fk_diff = float((fk_out_ref - fk_out_fast).abs().max().item())
    comp = cache_fast.compression_ratio(cfg.layers)
    return {
        "domain": domain,
        "n_params": n_params,
        "n_tensors": n_tensors,
        "kv_compression_ratio": comp,
        "lastkv_max_diff": diff,
        "fullkv_max_diff": fk_diff,
    }


@torch.inference_mode()
def bench_views(
    model: LastKVNVSModel,
    v_ctx: int,
    mode: str,
    device: torch.device,
    warmup: int = 1,
    iters: int = 3,
) -> dict[str, Any]:
    cfg = model.config
    dtype = model.image_tokenizer[1].weight.dtype
    b = 1
    s_view = cfg.tokens_per_view
    heads = cfg.num_heads

    ctx_imgs = torch.rand(b, v_ctx, 3, cfg.image_size, cfg.image_size, device=device, dtype=torch.float32)
    ctx_intr, ctx_c2w = make_dummy_cameras(b, v_ctx, cfg.image_size, device)
    tgt_intr, tgt_c2w = make_dummy_cameras(b, 1, cfg.image_size, device)
    tgt_c2w[:, :, 1, 3] = 0.15

    _clear(device)
    if mode == "lastkv_fast":
        cache = model.allocate_cache(b, v_ctx + 1, device=device, dtype=dtype)
        kv_bytes = cache.memory_bytes()
        model.encode_context_views(ctx_intr, ctx_c2w, ctx_imgs, cache=cache, fast=True)
        for _ in range(warmup):
            _ = model.render_target_views(tgt_intr, tgt_c2w, cache, fast=True)
        _sync(device)
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = model.render_target_views(tgt_intr, tgt_c2w, cache, fast=True)
        _sync(device)
        ms = (time.perf_counter() - t0) * 1000.0 / iters
    elif mode == "fullkv_fast":
        fk_cache = model.allocate_fullkv_cache(b, v_ctx + 1, device=device, dtype=dtype)
        kv_bytes = fk_cache.memory_bytes()
        model.encode_context_views_fullkv(ctx_intr, ctx_c2w, ctx_imgs, cache=fk_cache, fast=True)
        for _ in range(warmup):
            _ = model.render_target_views_fullkv(tgt_intr, tgt_c2w, fk_cache, fast=True, cudagraph=True)
        _sync(device)
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = model.render_target_views_fullkv(tgt_intr, tgt_c2w, fk_cache, fast=True, cudagraph=True)
        _sync(device)
        ms = (time.perf_counter() - t0) * 1000.0 / iters
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    peak_gb = (torch.cuda.max_memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0
    vps = 1000.0 / max(ms, 1e-6)
    return {
        "mode": mode,
        "v_ctx": v_ctx,
        "kv_mib": round(kv_bytes / (1024**2), 2),
        "peak_gib": round(peak_gb, 3),
        "render_ms": round(ms, 2),
        "views_per_sec": round(vps, 2),
        "tok_per_sec": round(vps * cfg.tokens_per_view, 1),
    }


def bench_views_turbo(
    model: NVSTurboModel,
    v_ctx: int,
    mode: str,
    device: torch.device,
    warmup: int = 2,
    iters: int = 5,
    use_cudagraph: bool = True,
) -> dict[str, Any]:
    _clear(device)
    cfg = model.config
    dtype = next(model.parameters()).dtype
    sv = cfg.tokens_per_view
    sh = v_ctx * sv
    h_loc = model.blocks[0].heads
    hd = cfg.head_dim
    intr, c2w = make_dummy_cameras(1, 1, cfg.image_size, device)

    if mode == "lastkv_turbo":
        kb = torch.zeros((1, h_loc, sh + sv, hd), device=device, dtype=dtype)
        vb = torch.zeros_like(kb)
        kb[:, :, :sh, :].fill_(0.01)
        vb[:, :, :sh, :].fill_(0.01)
        kv_bytes = 2 * (h_loc * model.tp_size) * sh * hd * kb.element_size()
    elif mode == "fullkv_turbo":
        kb = [torch.zeros((1, h_loc, sh + sv, hd), device=device, dtype=dtype) for _ in range(cfg.layers)]
        vb = [torch.zeros((1, h_loc, sh + sv, hd), device=device, dtype=dtype) for _ in range(cfg.layers)]
        for ki, vi in zip(kb, vb):
            ki[:, :, :sh, :].fill_(0.01)
            vi[:, :, :sh, :].fill_(0.01)
        kv_bytes = cfg.layers * 2 * (h_loc * model.tp_size) * sh * hd * kb[0].element_size()
    else:
        raise ValueError(f"Unsupported turbo mode: {mode}")

    used_cg = bool(use_cudagraph and device.type == "cuda")
    if used_cg:
        g, _, _, _ = model.capture_target_cudagraph(intr, c2w, kb, vb, pos=sh, mode=mode)
        for _ in range(warmup):
            g.replay()
        _sync(device)
        t0 = time.perf_counter()
        for _ in range(iters):
            g.replay()
        _sync(device)
        ms = (time.perf_counter() - t0) * 1000.0 / iters
    else:
        def _run():
            tok = model.tokens_target_turbo(intr, c2w)
            out_tok = (
                model.forward_lastkv_turbo(tok, kb, vb, pos=sh)
                if mode == "lastkv_turbo"
                else model.forward_fullkv_turbo(tok, kb, vb, pos=sh)
            )
            return model.image_token_decoder(out_tok).float()

        for _ in range(warmup):
            _ = _run()
        _sync(device)
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = _run()
        _sync(device)
        ms = (time.perf_counter() - t0) * 1000.0 / iters

    peak_gb = (torch.cuda.max_memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0
    vps = 1000.0 / max(ms, 1e-6)
    return {
        "mode": mode,
        "tp_size": model.tp_size,
        "v_ctx": v_ctx,
        "kv_mib_total": round(kv_bytes / (1024**2), 2),
        "peak_gib_per_rank": round(peak_gb, 3),
        "render_ms": round(ms, 2),
        "views_per_sec": round(vps, 2),
        "tok_per_sec": round(vps * cfg.tokens_per_view, 1),
        "used_cudagraph": used_cg,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark 3D LastKV-NVS vs Full-KV (TP=1..4).")
    parser.add_argument("--domain", choices=["dl3dv", "objaverse"], default="dl3dv")
    parser.add_argument("--views", type=str, default="4,8,16")
    parser.add_argument("--modes", type=str, default="lastkv_fast,fullkv_fast")
    parser.add_argument("--turbo", action="store_true", help="Benchmark fused-Triton NVSTurboModel (supports torchrun TP=1,2,4).")
    parser.add_argument("--weights", type=str, default=None, help="Optional HF repo ID or local safetensors path.")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    tp_rank, tp_size = 0, 1
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        tp_rank = int(os.environ["RANK"])
        tp_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", tp_rank))
        device = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(device)
        dist.init_process_group(backend="nccl", device_id=device)
    else:
        device = torch.device(args.device)

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    if args.turbo:
        cfg = NVSConfig.for_domain(args.domain)
        if args.weights:
            turbo_model = NVSTurboModel.from_pretrained(
                args.weights, config=cfg, device=device, dtype=dtype, tp_size=tp_size, tp_rank=tp_rank
            )
        else:
            turbo_model = NVSTurboModel(cfg, tp_size=tp_size, tp_rank=tp_rank).to(device=device, dtype=dtype).eval().prepare_turbo()
        turbo_modes = [m.strip() for m in args.modes.split(",") if m.strip()]
        if turbo_modes == ["lastkv_fast", "fullkv_fast"]:
            turbo_modes = ["lastkv_turbo", "fullkv_turbo"]
        for v_ctx in [int(x) for x in args.views.split(",") if x.strip()]:
            for mode in turbo_modes:
                try:
                    row = bench_views_turbo(turbo_model, v_ctx=v_ctx, mode=mode, device=device)
                except torch.cuda.OutOfMemoryError:
                    _clear(device)
                    row = {"mode": mode, "tp_size": tp_size, "v_ctx": v_ctx, "oom": True}
                if tp_rank == 0:
                    print(json.dumps(row), flush=True)
        if tp_size > 1:
            dist.destroy_process_group()
        return

    eq = verify_equivalence(device, domain=args.domain)
    print(json.dumps({"equivalence": eq}, indent=2))
    if args.verify_only:
        return

    if args.weights:
        model = LastKVNVSModel.from_pretrained(args.weights, domain=args.domain, device=device, dtype=dtype)
    else:
        model = LastKVNVSModel(NVSConfig.for_domain(args.domain)).to(device=device, dtype=dtype).eval()

    results = []
    for v_ctx in [int(x) for x in args.views.split(",") if x.strip()]:
        for mode in [m.strip() for m in args.modes.split(",") if m.strip()]:
            try:
                row = bench_views(model, v_ctx=v_ctx, mode=mode, device=device)
            except torch.cuda.OutOfMemoryError:
                _clear(device)
                row = {"mode": mode, "v_ctx": v_ctx, "oom": True}
            results.append(row)
            print(json.dumps(row))


if __name__ == "__main__":
    main()
