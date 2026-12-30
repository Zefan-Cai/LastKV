#!/usr/bin/env python3
"""End-to-end Video LastKV-H3 (50L -> 1L) Hybrid Forcing training, V-scale calibration & KV sampling.

Usage:
    python examples/train_video_h3.py --smoke-test
    python examples/train_video_h3.py --smoke-test --local-sink
    python examples/train_video_h3.py --pretrained ZefanCai/LastKV-H3 --steps 5
"""

from __future__ import annotations

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lastkv.cache import AKVWorkspace
from lastkv.models.video_h3 import (
    H3HybridForcingConfig,
    LastKVH3HybridForcingTrainer,
    LastKVH3Model,
    calibrate_h3_v_scale,
    sample_kv,
    sample_naive,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Hybrid Forcing training & KV-cached sampling for Video LastKV-H3.")
    ap.add_argument("--smoke-test", action="store_true", help="Run a fast miniature 4-layer CPU/CUDA smoke test.")
    ap.add_argument("--pretrained", type=str, default=None, help="Optional HF repo or local checkpoint dir.")
    ap.add_argument("--num-chunks", type=int, default=3)
    ap.add_argument("--num-frame-per-block", type=int, default=None)
    ap.add_argument("--num-clean-chunks", type=int, default=None)
    ap.add_argument("--local-sink", action="store_true", help="Enable persistent chunk-0 local KV sink for k >= 2.")
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--grad-ckpt", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(7)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.smoke_test else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    nfpb = args.num_frame_per_block if args.num_frame_per_block is not None else (1 if args.smoke_test else 5)
    n_clean = args.num_clean_chunks if args.num_clean_chunks is not None else (1 if args.smoke_test else 2)
    num_frames = args.num_chunks * nfpb

    if args.pretrained:
        model = LastKVH3Model.from_pretrained(
            args.pretrained,
            is_akv=True,
            local_prev=True,
            local_sink=args.local_sink,
            device=device,
            dtype=dtype,
        )
        cfg = model.config
        latent_h, latent_w, text_len = 8, 8, 8
    else:
        cfg = {
            "num_attention_heads": 2,
            "attention_head_dim": 128,
            "hidden_size": 256,
            "num_layers": 4,
            "num_refiner_layers": 1,
            "ffn_dim": 512,
            "in_channels": 8,
            "audio_in_channels": 8,
            "patch_size": [1, 2, 2],
            "text_dim": 128,
            "freq_dim": 64,
            "time_embed_hidden_dim": 256,
            "time_embed_dim": 128,
            "rope_freq_dim": 16,
            "rope_theta": 10000.0,
        }
        latent_h, latent_w, text_len = 4, 4, 4
        # 1. Calibrate per-(layer, head) V-scale from a base Full-KV model
        base_fullkv = LastKVH3Model.build_fast_on_device(
            device=device, is_akv=False, config=cfg, seed=7, dtype=dtype
        )
        calib_clips = [
            (
                torch.randn(num_frames, int(cfg["in_channels"]), latent_h, latent_w, device=device, dtype=torch.float32),
                torch.randn(text_len, int(cfg["text_dim"]), device=device, dtype=dtype),
            )
            for _ in range(2)
        ]
        calib = calibrate_h3_v_scale(
            base_fullkv,
            calib_clips,
            num_frame_per_block=nfpb,
            num_clean_chunks=n_clean,
            clean_t=0.999,
            shift=8.0,
        )
        print(f"[Video-H3 calib] log_scale shape={tuple(calib['log_scale'].shape)} rows={calib['total_video_rows']}")

        # 2. Initialize LastKV-H3 from Full-KV weights + calibrated V-scale
        model = LastKVH3Model.build_fast_on_device(
            device=device,
            is_akv=True,
            config=cfg,
            seed=7,
            dtype=dtype,
            local_prev=True,
            local_sink=args.local_sink,
        )
        model.load_state_dict(base_fullkv.state_dict(), strict=False)
        model.attach_v_scale(calib["log_scale"])
        model.akv_workspace = AKVWorkspace(tile_s=8)

    if args.grad_ckpt:
        model.gradient_checkpointing_enable()

    hf_cfg = H3HybridForcingConfig(
        num_train_timesteps=1000,
        timestep_shift=8.0,
        min_step=20,
        max_step=980,
        num_frame_per_block=nfpb,
        clean_mode="random",
        num_clean_chunks=n_clean,
        text_mode="chunk_copies",
        text_sigma="chunk",
        clean_t=0.999,
    )
    trainer = LastKVH3HybridForcingTrainer(model, config=hf_cfg)

    in_ch = int(cfg["in_channels"])
    text_dim = int(cfg["text_dim"])
    clean_latents = torch.randn(1, num_frames, in_ch, latent_h, latent_w, device=device, dtype=torch.float32)
    prompt_embeds = torch.randn(1, text_len, text_dim, device=device, dtype=dtype)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    model.train()
    for step in range(args.steps):
        opt.zero_grad(set_to_none=True)
        res = trainer.compute_loss(clean_latents, prompt_embeds, clip_seeds=[100 + step])
        res["loss"].backward()
        akv_grad_ok = all(
            (p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum().item() > 0)
            for name, p in model.named_parameters()
            if any(k in name for k in ("hist_v_log_scale", "hist_prev_alpha_logit"))
        )
        assert akv_grad_ok, "Expected nonzero finite gradients on all LastKV-H3 AKV parameters!"
        opt.step()
        print(
            f"[Video-H3 HF step {step + 1}/{args.steps}] loss={res['loss'].item():.5f} "
            f"clean_chunks={res['clean_chunk_masks'][0].tolist()} akv_grad_ok={akv_grad_ok}"
        )

    # 3. Deterministic held-out validation + KV-cached vs naive sampler parity
    model.eval()
    val_res = trainer.validation_loss(clean_latents, prompt_embeds, eval_timesteps=(150, 600), seed=42)
    lat_kv = sample_kv(
        model,
        prompt_embeds[0],
        num_frames=num_frames,
        latent_height=latent_h,
        latent_width=latent_w,
        in_channels=in_ch,
        num_frame_per_block=nfpb,
        steps=2,
        shift=5.0,
        clean_t=0.999,
        seed=1234,
        device=device,
        dtype=dtype,
    )
    lat_naive = sample_naive(
        model,
        prompt_embeds[0],
        num_frames=num_frames,
        latent_height=latent_h,
        latent_width=latent_w,
        in_channels=in_ch,
        num_frame_per_block=nfpb,
        steps=2,
        shift=5.0,
        clean_t=0.999,
        seed=1234,
        device=device,
        dtype=dtype,
    )
    max_diff = (lat_kv - lat_naive).abs().max().item()
    print(
        f"[Video-H3 eval] val_loss={val_res['mean_loss']:.5f} "
        f"sample_shape={tuple(lat_kv.shape)} sample_kv_vs_naive_max_diff={max_diff:.2e}"
    )


if __name__ == "__main__":
    main()
