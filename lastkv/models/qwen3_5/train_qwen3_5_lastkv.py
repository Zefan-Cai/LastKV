"""Multi-GPU Same-Weight Deep-Chunk KL + CE Trainer for ``LastKV-Qwen3.5-4B`` (``8L -> 1L [L23]``).

Supports 3-stage retrofit training on 1..8 GPUs via ``torchrun``:
  - Stage 1 (``--stage adapters``): freeze backbone, warm up ``PartialRoPEDualSubspaceAdapter``
    across the 7 consumer full-attention layers.
  - Stage 2 (``--stage joint``): unfreeze adapters + all 8 full-attention Q/K/V/O + all 24 GDN
    token-mixers (and optionally MLPs via ``--unfreeze-mlp``), optimizing memory-bounded
    ``O(chunk * V)`` Deep-Chunk Top-K KL (``Full-KV Teacher -> 1-KV Student``) + CE anchor.
  - Stage 3 (``--stage longcal``): long-context (32K-128K) & multi-turn dynamic tool-schema
    calibration with ``--save-dir`` automatic export.

All datasets are read from standard JSONL files with ``{"input_ids": [...]}`` or ``{"text": "..."}``
(and optional ``{"pinned_spans": [[s, e], ...]}``).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from lastkv.models.qwen3_5.retrofit_qwen3_5 import (
    LastKVQwen3_5Config,
    LastKVQwen3_5Model,
    load_lastkv_qwen3_5,
    retrofit_qwen3_5,
)
from lastkv.train.losses_and_opd import extract_topk_teacher_logprobs_chunked


def _chunked_deep_topk_kl_and_ce(
    student_hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    target_ids: torch.Tensor,
    teacher_top_idx: torch.Tensor,
    teacher_top_lp: torch.Tensor,
    *,
    chunk_size: int = 2048,
    deep_chunk_weight: float = 4.0,
    ce_weight: float = 0.1,
    ce_chunk_tokens: int = 2048,
    ignore_index: int = -100,
) -> Dict[str, torch.Tensor]:
    """Memory-bounded ``O(chunk * V)`` exact (K+1)-bucket Deep-Chunk Forward KL + CE loss."""
    B, S, H = student_hidden.shape
    device = student_hidden.device
    pos = torch.arange(S, device=device, dtype=torch.long).unsqueeze(0).expand(B, S)
    pos_w = torch.where(
        pos >= 2 * int(chunk_size),
        torch.full((B, S), float(deep_chunk_weight), device=device, dtype=torch.float32),
        torch.ones((B, S), device=device, dtype=torch.float32),
    )
    valid = (target_ids != ignore_index).float()
    w_flat = (pos_w * valid).reshape(-1)
    denom = w_flat.sum().clamp_min(1.0)

    h_flat = student_hidden.reshape(-1, H)
    y_flat = target_ids.reshape(-1)
    ti_flat = teacher_top_idx.reshape(-1, teacher_top_idx.size(-1))
    tl_flat = teacher_top_lp.reshape(-1, teacher_top_lp.size(-1))
    N = h_flat.size(0)

    kl_parts: List[torch.Tensor] = []
    ce_parts: List[torch.Tensor] = []
    deep_kl_parts: List[torch.Tensor] = []
    deep_w_total = torch.where(pos >= 2 * int(chunk_size), valid, torch.zeros_like(valid)).sum().clamp_min(1.0)
    is_deep_flat = (pos >= 2 * int(chunk_size)).reshape(-1).float() * valid.reshape(-1)

    def _chunk_fn(hc, yc, wc, dc, tic, tlc, w_lm):
        logits = F.linear(hc, w_lm).float()
        lse = torch.logsumexp(logits, dim=-1)
        s_top_lp = logits.gather(-1, tic.long()) - lse.unsqueeze(-1)
        tl_f = tlc.float()
        p_t = torch.exp(tl_f)
        p_t_rest = (1.0 - p_t.sum(dim=-1)).clamp_min(0.0)
        lp_t_rest = torch.log(p_t_rest.clamp_min(1e-12))
        p_s = torch.exp(s_top_lp)
        p_s_rest = (1.0 - p_s.sum(dim=-1)).clamp_min(1e-12)
        lp_s_rest = torch.log(p_s_rest)
        kl_tok = ((p_t * (tl_f - s_top_lp)).sum(dim=-1) + p_t_rest * (lp_t_rest - lp_s_rest)).clamp_min(0.0)
        kl_sum = (kl_tok * wc).sum()
        deep_kl_sum = (kl_tok.detach() * dc).sum()
        if ce_weight > 0.0:
            safe_y = torch.where(yc != ignore_index, yc, torch.zeros_like(yc))
            ce_tok = -(logits.gather(-1, safe_y.unsqueeze(-1)).squeeze(-1) - lse)
            ce_sum = (ce_tok * wc).sum()
        else:
            ce_sum = kl_sum.new_zeros(())
        return kl_sum, ce_sum, deep_kl_sum

    for s in range(0, N, ce_chunk_tokens):
        e = min(s + ce_chunk_tokens, N)
        if torch.is_grad_enabled() and h_flat.requires_grad:
            ks, cs, dks = torch.utils.checkpoint.checkpoint(
                _chunk_fn,
                h_flat[s:e],
                y_flat[s:e],
                w_flat[s:e],
                is_deep_flat[s:e],
                ti_flat[s:e],
                tl_flat[s:e],
                lm_head_weight,
                use_reentrant=False,
            )
        else:
            ks, cs, dks = _chunk_fn(
                h_flat[s:e], y_flat[s:e], w_flat[s:e], is_deep_flat[s:e], ti_flat[s:e], tl_flat[s:e], lm_head_weight
            )
        kl_parts.append(ks)
        ce_parts.append(cs)
        deep_kl_parts.append(dks)

    kl_loss = torch.stack(kl_parts).sum() / denom
    ce_loss = torch.stack(ce_parts).sum() / denom
    deep_kl = torch.stack(deep_kl_parts).sum() / deep_w_total
    return {
        "loss": kl_loss + float(ce_weight) * ce_loss,
        "kl_loss": kl_loss.detach(),
        "deep_kl": deep_kl.detach(),
        "ce_loss": ce_loss.detach(),
    }


def _configure_trainable_params(model: LastKVQwen3_5Model, stage: str, unfreeze_mlp: bool = False) -> Tuple[int, int]:
    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.adapters.parameters():
        p.requires_grad_(True)

    if stage in ("joint", "longcal"):
        for l_idx, layer in enumerate(model.text_model.layers):
            if model.layer_types[l_idx] == "full_attention":
                for p in layer.self_attn.parameters():
                    p.requires_grad_(True)
            else:
                for p in layer.linear_attn.parameters():
                    p.requires_grad_(True)
            if unfreeze_mlp and hasattr(layer, "mlp"):
                for p in layer.mlp.parameters():
                    p.requires_grad_(True)

    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    return n_train, n_total


def _load_sequences(data_path: str, tokenizer: Any, seq_len: int, max_samples: int = 0) -> List[List[int]]:
    seqs: List[List[int]] = []
    with open(data_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if "input_ids" in obj:
                ids = [int(x) for x in obj["input_ids"]]
            elif "text" in obj:
                ids = tokenizer.encode(obj["text"], add_special_tokens=False)
            else:
                continue
            if len(ids) >= seq_len:
                seqs.append(ids[:seq_len])
            elif len(ids) >= seq_len // 2:
                # Tile/pad cleanly only if needed
                seqs.append(ids)
            if max_samples > 0 and len(seqs) >= max_samples:
                break
    return seqs


def main() -> None:
    ap = argparse.ArgumentParser(description="Train LastKV-Qwen3.5-4B (8L -> 1L [L23]) via Deep-Chunk Top-K KL")
    ap.add_argument("--model-path", type=str, required=True, help="Base Qwen3.5 or prior LastKV checkpoint path")
    ap.add_argument("--resume-lastkv", action="store_true", help="Load prior LastKV adapters from --model-path")
    ap.add_argument("--data-jsonl", type=str, required=True, help="JSONL training data (input_ids or text)")
    ap.add_argument("--save-dir", type=str, required=True, help="Output checkpoint directory")
    ap.add_argument("--stage", type=str, default="adapters", choices=("adapters", "joint", "longcal"))
    ap.add_argument("--unfreeze-mlp", action="store_true")
    ap.add_argument("--donor-layer", type=int, default=23)
    ap.add_argument("--chunk-size", type=int, default=2048)
    ap.add_argument("--sink-tokens", type=int, default=256)
    ap.add_argument("--dyn-rank", type=int, default=64)
    ap.add_argument("--seq-len", type=int, default=16384)
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--adapter-lr-mult", type=float, default=3.0)
    ap.add_argument("--warmup-steps", type=int, default=10)
    ap.add_argument("--top-k", type=int, default=64)
    ap.add_argument("--deep-chunk-weight", type=float, default=4.0)
    ap.add_argument("--ce-weight", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log-every", type=int, default=5)
    args = ap.parse_args()

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)

    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    if args.resume_lastkv:
        model = load_lastkv_qwen3_5(args.model_path, device=device, dtype=torch.bfloat16)
        model.retrofit_config.gradient_checkpointing = True
    else:
        base = Qwen3_5ForConditionalGeneration.from_pretrained(args.model_path, dtype=torch.bfloat16).to(device)
        rcfg = LastKVQwen3_5Config(
            donor_layers=(args.donor_layer,),
            chunk_size=args.chunk_size,
            sink_tokens=args.sink_tokens,
            dyn_rank=args.dyn_rank,
            gated_dyn=True,
            gradient_checkpointing=True,
        )
        model = retrofit_qwen3_5(base, rcfg)

    n_train, n_total = _configure_trainable_params(model, args.stage, unfreeze_mlp=args.unfreeze_mlp)
    if rank == 0:
        rep = model.cache_memory_report(1, 131072, dtype=torch.bfloat16)
        print(
            f"[LastKV-Qwen3.5] stage={args.stage} trainable={n_train/1e6:.2f}M/{n_total/1e6:.1f}M "
            f"donor={model.donor_layers} seq_len={args.seq_len} "
            f"128K_KV={rep['lastkv_bytes']/1024**2:.1f}MiB vs {rep['fullkv_bytes']/1024**2:.1f}MiB "
            f"({rep['kv_compression_ratio']:.2f}x)",
            flush=True,
        )

    seqs = _load_sequences(args.data_jsonl, tokenizer, args.seq_len)
    if not seqs:
        raise RuntimeError(f"No sequences >= {args.seq_len // 2} tokens found in {args.data_jsonl}")
    if rank == 0:
        print(f"[LastKV-Qwen3.5] loaded {len(seqs)} sequences from {args.data_jsonl}", flush=True)

    adapter_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("adapters.")]
    backbone_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("adapters.")]
    param_groups = []
    if adapter_params:
        param_groups.append({"params": adapter_params, "lr": args.lr * (args.adapter_lr_mult if backbone_params else 1.0)})
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": args.lr})
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), weight_decay=0.01)

    train_mod: nn.Module = model
    if world_size > 1:
        train_mod = DDP(model, device_ids=[local_rank], find_unused_parameters=False)

    def _lr_mult(step: int) -> float:
        if step < args.warmup_steps:
            return float(step + 1) / float(max(1, args.warmup_steps))
        prog = float(step - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    t0 = time.time()
    rng = random.Random(args.seed + rank * 1009)
    lm_head_w = model.lm_head.weight

    for step in range(args.steps):
        mult = _lr_mult(step)
        for pg_idx, pg in enumerate(optimizer.param_groups):
            base_lr = args.lr * (args.adapter_lr_mult if (pg_idx == 0 and backbone_params) else 1.0)
            pg["lr"] = base_lr * mult

        optimizer.zero_grad(set_to_none=True)
        kl_acc = 0.0
        deep_kl_acc = 0.0
        ce_acc = 0.0

        for micro in range(args.grad_accum):
            ids = rng.choice(seqs)
            if len(ids) > args.seq_len:
                st = rng.randint(0, len(ids) - args.seq_len)
                ids = ids[st : st + args.seq_len]
            x = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
            targets = x[:, 1:].contiguous()

            with torch.no_grad():
                model.eval()
                t_h = model.forward_hidden(x, force_full_kv=True)
                t_idx, t_lp = extract_topk_teacher_logprobs_chunked(
                    t_h[:, :-1, :],
                    lm_head_w,
                    top_k=args.top_k,
                    chunk_tokens=args.chunk_size,
                )
                del t_h
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            train_mod.train()
            # Use DDP sync only on final micro-step
            sync_ctx = train_mod.no_sync() if (world_size > 1 and micro < args.grad_accum - 1) else torch.enable_grad()
            with sync_ctx:
                if world_size > 1:
                    s_h = train_mod(x, return_logits=False)["hidden_states"]
                else:
                    s_h = model.forward_hidden(x, force_full_kv=False)
                losses = _chunked_deep_topk_kl_and_ce(
                    s_h[:, :-1, :],
                    lm_head_w,
                    targets,
                    t_idx,
                    t_lp,
                    chunk_size=args.chunk_size,
                    deep_chunk_weight=args.deep_chunk_weight,
                    ce_weight=args.ce_weight,
                    ce_chunk_tokens=args.chunk_size,
                )
                (losses["loss"] / float(args.grad_accum)).backward()

            kl_acc += float(losses["kl_loss"].item()) / args.grad_accum
            deep_kl_acc += float(losses["deep_kl"].item()) / args.grad_accum
            ce_acc += float(losses["ce_loss"].item()) / args.grad_accum
            del t_idx, t_lp, s_h, losses

        grad_norm = torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], max_norm=1.0
        )
        optimizer.step()

        if rank == 0 and ((step + 1) % args.log_every == 0 or step == 0 or step == args.steps - 1):
            dt = time.time() - t0
            print(
                f"[step {step+1:4d}/{args.steps}] kl={kl_acc:.4f} deep_kl={deep_kl_acc:.4f} "
                f"ce={ce_acc:.4f} gnorm={float(grad_norm):.3f} lr={optimizer.param_groups[-1]['lr']:.2e} "
                f"elapsed={dt:.1f}s",
                flush=True,
            )

    if world_size > 1:
        dist.barrier()
    if rank == 0:
        model.eval()
        model.export_lastkv_checkpoint(args.save_dir, tokenizer=tokenizer)
        print(f"[LastKV-Qwen3.5] SAVED checkpoint to {args.save_dir}", flush=True)
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
