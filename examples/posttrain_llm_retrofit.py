#!/usr/bin/env python3
"""Minimal end-to-end Post-Training N -> 1L LLM Retrofit (SFT + Deep-Chunk KL + OPD-RL + Export + 1-KV Inference).

Converts any standard HuggingFace GQA CausalLM (Llama / Qwen2 / Qwen3 / Mistral) into a 1-KV
LastKV model, runs:
  1. Stage 1 — Position-weighted Deep-Chunk Forward KL + CE distillation (`Full-KV -> 1-KV`),
  2. Stage 2 — Zero-extra-VRAM Same-Weight Full-KV -> 1-KV On-Policy Distillation RL (`OPD-RL`),
  3. Portable export (`lastkv_alphas.safetensors` + relative `config.json`) & reload,
  4. Real `1-KV` inference generation with exact KV compression report.

Usage:
    python examples/posttrain_llm_retrofit.py --smoke-test
    python examples/posttrain_llm_retrofit.py --model Qwen/Qwen2.5-0.5B --donor-layer 17 --chunk-size 1024
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lastkv.models.hf_retrofit import (
    LastKVRetrofitConfig,
    load_lastkv_retrofitted,
    retrofit_hf_causal_lm,
)
from lastkv.train import (
    DeepChunkKLDistillLoss,
    same_weight_fullkv_to_lastkv_opd_rl_step,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Post-train any HF CausalLM into a 1-KV LastKV model.")
    ap.add_argument("--smoke-test", action="store_true", help="Run a miniature 4-layer LlamaForCausalLM smoke test.")
    ap.add_argument("--model", type=str, default=None, help="Optional pretrained HF model ID or local path.")
    ap.add_argument("--donor-layer", type=int, default=2)
    ap.add_argument("--chunk-size", type=int, default=8)
    ap.add_argument("--mode", type=str, default="sliding_1c", choices=["sliding_1c", "blend", "sliding_1c_blend_1c"])
    ap.add_argument("--out-dir", type=str, default=None)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.smoke_test else "cpu")

    if args.model:
        base_model = AutoModelForCausalLM.from_pretrained(args.model).to(device)
        donor = args.donor_layer
        chunk_size = args.chunk_size
        base_cls = AutoModelForCausalLM
    else:
        lcfg = LlamaConfig(
            vocab_size=128,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=256,
        )
        base_model = LlamaForCausalLM(lcfg).to(device)
        donor = min(args.donor_layer, lcfg.num_hidden_layers - 1)
        chunk_size = args.chunk_size
        base_cls = LlamaForCausalLM

    rcfg = LastKVRetrofitConfig(
        donor_layers=(donor,),
        chunk_size=chunk_size,
        prev_chunk_mode=args.mode,
        use_dual_subspace=True,
        cross_head=False,
        dyn_rank=8 if args.smoke_test else 64,
        gated_dyn=True,
        execution_mode="auto",
        ce_chunk_tokens=16 if args.smoke_test else 2048,
    )
    wrapped = retrofit_hf_causal_lm(base_model, rcfg)
    opt = torch.optim.AdamW([p for p in wrapped.parameters() if p.requires_grad], lr=2e-3)

    seq_len = chunk_size * 3
    vocab_size = int(base_model.config.vocab_size)
    input_ids = torch.randint(0, vocab_size, (2, seq_len), device=device)

    # Stage 1: Deep-Chunk Forward KL + CE Distillation (Full-KV Teacher -> 1-KV Student on SAME weights!)
    kl_loss_fn = DeepChunkKLDistillLoss(
        temperature=1.0,
        kl_weight=1.0,
        ce_weight=0.25,
        chunk_size=chunk_size,
        deep_chunk_weight=4.0,
    )
    wrapped.train()
    opt.zero_grad(set_to_none=True)
    with torch.no_grad():
        teacher_logits = wrapped(input_ids, force_full_kv=True, return_logits=True)["logits"]
    student_logits = wrapped(input_ids, force_full_kv=False, return_logits=True)["logits"]
    distill_out = kl_loss_fn(student_logits[:, :-1], teacher_logits[:, :-1], labels=input_ids[:, 1:])
    distill_out["loss"].backward()
    opt.step()
    print(
        f"[PostTrain Stage-1 KL+CE] loss={distill_out['loss'].item():.5f} "
        f"kl={distill_out['kl_loss'].item():.5f} ce={distill_out['ce_loss'].item():.5f}"
    )

    # Stage 2: Zero-Extra-VRAM Same-Weight Full-KV -> 1-KV OPD-RL Step
    opt.zero_grad(set_to_none=True)
    target_ids = input_ids[:, 1:].contiguous()
    old_lp = torch.full_like(target_ids, -2.0, dtype=torch.float32)
    advantages = torch.ones_like(target_ids, dtype=torch.float32) * 0.5
    opd_out = same_weight_fullkv_to_lastkv_opd_rl_step(
        forward_hidden_fn=lambda full_kv: wrapped.forward_hidden(input_ids, force_full_kv=full_kv)[:, :-1, :].contiguous(),
        lm_head_weight=wrapped.lm_head.weight,
        target_ids=target_ids,
        old_logprobs=old_lp,
        advantages=advantages,
        top_k=16,
        beta_opd=0.25,
        chunk_tokens=16 if args.smoke_test else 2048,
    )
    opd_out["loss"].backward()
    opt.step()
    print(
        f"[PostTrain Stage-2 OPD-RL] loss={opd_out['loss'].item():.5f} "
        f"pg={opd_out['pg_loss'].item():.5f} opd={opd_out['opd_loss'].item():.5f}"
    )

    # Stage 3: Portable Export, Reload & 1-KV Generation
    with tempfile.TemporaryDirectory() as tmpd:
        save_dir = args.out_dir or os.path.join(tmpd, "lastkv_retrofitted")
        wrapped.export_lastkv_checkpoint(save_dir)
        reloaded = load_lastkv_retrofitted(save_dir, base_model_cls=base_cls, device=device)
        reloaded.eval()
        gen_ids, mem_report = reloaded.prefill_and_generate(input_ids[:1, : chunk_size * 2], max_new_tokens=6)
        print(
            f"[PostTrain Export+Eval] gen_shape={tuple(gen_ids.shape)} "
            f"kv_compression_at_len_{gen_ids.shape[1]}={mem_report['compression_ratio']:.2f}x"
        )


if __name__ == "__main__":
    main()
