#!/usr/bin/env python3
"""Minimal end-to-end 3D LastKV-NVS (24L -> 1L) training + zero-copy inference example.

Demonstrates both causal interleaved multi-view autoregressive training
(``forward_autoregressive_train``) and context-to-target fine-tuning (``forward_train``).

Usage:
    python examples/train_3d_nvs.py --smoke-test
    python examples/train_3d_nvs.py --pretrained ZefanCai/LastKV-NVS-DL3DV --steps 10
"""

from __future__ import annotations

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lastkv.models.nvs_3d import LastKVNVSModel, NVSConfig


def make_synthetic_views(
    cfg: NVSConfig,
    batch_size: int,
    num_views: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    f = float(cfg.image_size)
    c = float(cfg.image_size) / 2.0
    intr = (
        torch.tensor([f, f, c, c], device=device, dtype=torch.float32)
        .view(1, 1, 4)
        .expand(batch_size, num_views, 4)
        .contiguous()
    )
    c2w = torch.eye(4, device=device, dtype=torch.float32).view(1, 1, 4, 4).repeat(batch_size, num_views, 1, 1)
    c2w[:, :, 0, 3] = torch.linspace(-0.25, 0.25, num_views, device=device)
    c2w[:, :, 2, 3] = -2.0
    imgs = torch.rand(batch_size, num_views, 3, cfg.image_size, cfg.image_size, device=device, dtype=dtype)
    return intr, c2w, imgs


def main() -> None:
    ap = argparse.ArgumentParser(description="Train and evaluate 3D LastKV-NVS (24L -> 1L).")
    ap.add_argument("--smoke-test", action="store_true", help="Run a fast miniature 4-layer CPU/CUDA smoke test.")
    ap.add_argument("--pretrained", type=str, default=None, help="Optional HF repo or local checkpoint dir.")
    ap.add_argument("--domain", type=str, default="dl3dv", choices=["dl3dv", "objaverse"])
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--grad-ckpt", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.smoke_test else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    if args.pretrained:
        model = LastKVNVSModel.from_pretrained(args.pretrained, domain=args.domain, device=device, dtype=dtype)
        cfg = model.config
    elif args.smoke_test:
        cfg = NVSConfig(image_size=32, patch_size=8, dim=64, layers=4, head_dim=16, inter_multi=2)
        model = LastKVNVSModel(cfg).to(device=device, dtype=dtype)
    else:
        cfg = NVSConfig.for_domain(args.domain)
        model = LastKVNVSModel(cfg).to(device=device, dtype=dtype)

    if args.grad_ckpt:
        model.gradient_checkpointing_enable()

    seq_intr, seq_c2w, seq_imgs = make_synthetic_views(cfg, batch_size=1, num_views=4, device=device, dtype=dtype)
    ctx_intr, ctx_c2w, ctx_imgs = seq_intr[:, :3], seq_c2w[:, :3], seq_imgs[:, :3]
    tgt_intr, tgt_c2w, tgt_imgs = seq_intr[:, 2:], seq_c2w[:, 2:], seq_imgs[:, 2:]

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    model.train()

    # 1. Causal interleaved view-stream training (exact autoregressive NVS objective)
    for step in range(args.steps):
        opt.zero_grad(set_to_none=True)
        res = model.forward_autoregressive_train(seq_intr, seq_c2w, seq_imgs)
        res["loss"].backward()
        opt.step()
        print(
            f"[3D-NVS AR step {step + 1}/{args.steps}] "
            f"loss={res['loss'].item():.5f} l2={res['l2_loss'].item():.5f} psnr={res['psnr'].item():.2f} dB"
        )

    # 2. Context-to-target fine-tuning step
    opt.zero_grad(set_to_none=True)
    ft = model.forward_train(ctx_intr, ctx_c2w, ctx_imgs, tgt_intr, tgt_c2w, tgt_imgs)
    ft["loss"].backward()
    opt.step()
    print(f"[3D-NVS ctx->tgt] loss={ft['loss'].item():.5f} mse={ft['mse_loss'].item():.5f} l1={ft['l1_loss'].item():.5f}")

    # 3. Zero-copy 1-layer LastKV inference verification
    model.eval()
    with torch.no_grad():
        cache = model.allocate_cache(batch_size=1, max_views=4, device=device, dtype=dtype)
        model.encode_context_views(ctx_intr, ctx_c2w, ctx_imgs, cache=cache, fast=True)
        pred = model.render_target_views(tgt_intr, tgt_c2w, cache=cache, fast=True, cudagraph=False)
        ratio = cache.compression_ratio(cfg.layers)
    print(f"[3D-NVS eval] pred_shape={tuple(pred.shape)} kv_compression={ratio:.1f}x")


if __name__ == "__main__":
    main()
