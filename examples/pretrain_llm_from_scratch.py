#!/usr/bin/env python3
"""Minimal end-to-end From-Scratch LLM Pretraining + Fast Decode example (`RecurrentLastKV` + `FastRecurrentLastKV`).

Demonstrates:
  1. From-scratch pretraining in `sliding_1c` with Split-DAG / Layer-Major execution
     (`v_layer_abs < num_hidden_layers - 1`),
  2. Zero-leakage packed multi-document `varlen` (`cu_seqlens`) pretraining,
  3. O(1) ring-buffer incremental generation (`FastRecurrentLastKV.fast_generate`) on the exact
     same `state_dict`.

Usage:
    python examples/pretrain_llm_from_scratch.py --smoke-test
"""

from __future__ import annotations

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lastkv.models.llm_base import (
    FastRecurrentLastKV,
    RecurrentLastKVConfig,
    RecurrentLastKVForCausalLM,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="From-scratch RecurrentLastKV pretraining & fast decode.")
    ap.add_argument("--smoke-test", action="store_true", help="Run a fast miniature CPU/CUDA smoke test.")
    ap.add_argument("--scale", type=str, default="custom", choices=["smoke", "custom", "124m", "760m"])
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--mode", type=str, default="sliding_1c", choices=["blend", "replace_source", "sliding_1c", "sliding_1c_blend_1c"])
    args = ap.parse_args()

    torch.manual_seed(21)
    scale = "smoke" if args.smoke_test else args.scale
    device = torch.device("cuda" if torch.cuda.is_available() and scale != "smoke" else "cpu")

    if scale in ("124m", "760m"):
        cfg = RecurrentLastKVConfig.from_preset(
            scale,
            prev_chunk_mode=args.mode,
            use_gradient_checkpointing=False,
            fuse_norm=False,
            fuse_swiglu=False,
            fuse_cross_entropy=False,
        )
    else:
        cfg = RecurrentLastKVConfig(
            hidden_size=64 if scale == "smoke" else 512,
            num_hidden_layers=4 if scale == "smoke" else 12,
            num_heads=4 if scale == "smoke" else 8,
            num_kv_heads=2,
            intermediate_size=128 if scale == "smoke" else 1536,
            vocab_size=128 if scale == "smoke" else 32000,
            chunk_size=8 if scale == "smoke" else 1024,
            v_layer_abs=2 if scale == "smoke" else 8,
            prev_chunk_mode=args.mode,
            use_gradient_checkpointing=False,
            fuse_norm=False,
            fuse_swiglu=False,
            fuse_cross_entropy=False,
        )
    model = RecurrentLastKVForCausalLM(cfg).to(device)
    seq_len = cfg.chunk_size * 3
    tokens = torch.randint(0, cfg.vocab_size, (2, seq_len), device=device)

    if args.mode == "sliding_1c":
        accel = FastRecurrentLastKV(model, use_checkpointing=False, ce_chunk_tokens=16 if args.smoke_test else 2048)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
        model.train()
        for step in range(args.steps):
            opt.zero_grad(set_to_none=True)
            out = accel(tokens, labels=tokens)
            out["loss"].backward()
            opt.step()
            print(f"[LLM-Pretrain Split-DAG step {step + 1}/{args.steps}] loss={out['loss'].item():.5f}")

        # Packed multi-document varlen step
        opt.zero_grad(set_to_none=True)
        packed = tokens.reshape(1, -1)
        cu_seqlens = torch.tensor([0, seq_len, 2 * seq_len], device=device, dtype=torch.int32)
        out_v = accel(packed, labels=packed, cu_seqlens=cu_seqlens)
        out_v["loss"].backward()
        opt.step()
        print(f"[LLM-Pretrain varlen] packed_loss={out_v['loss'].item():.5f}")

        # O(1) ring-buffer generation on identical weights
        model.eval()
        gen, _ = accel.fast_generate(tokens[:1, : cfg.chunk_size + 2], max_new_tokens=6)
        print(f"[LLM-Pretrain decode] generated_shape={tuple(gen.shape)}")
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
        model.train()
        for step in range(args.steps):
            opt.zero_grad(set_to_none=True)
            out = model(input_ids=tokens, labels=tokens)
            out.loss.backward()
            opt.step()
            print(f"[LLM-Pretrain {args.mode} step {step + 1}/{args.steps}] loss={out.loss.item():.5f}")


if __name__ == "__main__":
    main()
