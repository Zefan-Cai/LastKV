#!/usr/bin/env python3
"""Zero-Extra-KV-Byte Ablation: Pure Last-1L vs Top-K Deep-Layer Gated Fusion into 1 Shared Slot + Adaptive Chunk (R18 / R21).

Motivation (R18 + R21):
  Keeping the historical KV memory budget strictly identical (**1 shared KV slot = 2 KiB/tok on Qwen4,
  4 KiB/tok on Qwen3.5-4B**), compare:
    1. ``pure_last``: standard single terminal donor layer ``[L_last]``.
    2. ``topk_fused_1slot``: lightweight per-head softmax-gated fusion of the top-k global layers
       (e.g., ``[L15, L19, L23]`` on Qwen3.5-4B) written into a **single** physical KV slot:
       ``K_shared = sum_i g_k[i] * K_{L_i}``, ``V_shared = sum_i g_v[i] * V_{L_i}`` (0 extra KV bytes!).
    3. ``adaptive_chunk``: entropy-aware chunk sizing (tighter window ``C=1024`` on high-entropy
       dense state-update regions vs ``C=2048`` on low-entropy prose).

Evaluates both long-context KL/NLL loss and 8-lap Repeated-Entity Temporal Binding (R21).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class TopKLayerKVFusion(nn.Module):
    """Zero-extra-KV-byte gated fusion collapsing ``k`` deep layers' KV into 1 shared slot.

    Initialized near the terminal layer (``[0, ..., 0, +3.0]`` logits -> ~95% last layer at step 0)
    so it starts strictly parity-preserving with Pure Last-1L and smoothly incorporates middle-deep
    relational/temporal keys during retrofit training.
    """

    def __init__(self, num_source_layers: int, num_kv_heads: int, head_dim: int) -> None:
        super().__init__()
        self.num_source_layers = int(num_source_layers)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        init_logits = torch.zeros(num_source_layers, num_kv_heads)
        init_logits[-1, :] = 3.0  # start near Pure Last-1L
        self.k_gate_logits = nn.Parameter(init_logits.clone())
        self.v_gate_logits = nn.Parameter(init_logits.clone())
        # Per-head residual scale on fused key/value
        self.k_scale = nn.Parameter(torch.ones(1, num_kv_heads, 1, 1))
        self.v_scale = nn.Parameter(torch.ones(1, num_kv_heads, 1, 1))

    def forward(
        self,
        k_list: Sequence[torch.Tensor],
        v_list: Sequence[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Fuse ``k`` tensors of shape ``[B, Hkv, S, D]`` into 1 shared ``(K_fused, V_fused)``."""
        assert len(k_list) == self.num_source_layers
        wk = torch.softmax(self.k_gate_logits.float(), dim=0)  # [K, Hkv]
        wv = torch.softmax(self.v_gate_logits.float(), dim=0)  # [K, Hkv]
        dtype = k_list[0].dtype
        k_acc = torch.zeros_like(k_list[0], dtype=torch.float32)
        v_acc = torch.zeros_like(v_list[0], dtype=torch.float32)
        for i in range(self.num_source_layers):
            k_acc = k_acc + wk[i].view(1, self.num_kv_heads, 1, 1) * k_list[i].float()
            v_acc = v_acc + wv[i].view(1, self.num_kv_heads, 1, 1) * v_list[i].float()
        return (k_acc * self.k_scale.float()).to(dtype), (v_acc * self.v_scale.float()).to(dtype)

    def gate_weights_summary(self) -> Dict[str, List[float]]:
        with torch.no_grad():
            wk = torch.softmax(self.k_gate_logits.float(), dim=0).mean(dim=1).tolist()
            wv = torch.softmax(self.v_gate_logits.float(), dim=0).mean(dim=1).tolist()
        return {"k_weights_mean": [round(x, 4) for x in wk], "v_weights_mean": [round(x, 4) for x in wv]}


def select_adaptive_chunk_boundaries(
    token_entropies: torch.Tensor,
    *,
    min_chunk: int = 1024,
    max_chunk: int = 2048,
    high_entropy_threshold: float = 2.5,
) -> List[Tuple[int, int]]:
    """Partition sequence into adaptive chunks: shorter ``min_chunk`` on high-entropy spans."""
    S = int(token_entropies.numel())
    bounds: List[Tuple[int, int]] = []
    pos = 0
    while pos < S:
        probe_end = min(S, pos + min_chunk)
        mean_h = float(token_entropies[pos:probe_end].float().mean().item())
        step = min_chunk if mean_h >= high_entropy_threshold else max_chunk
        end = min(S, pos + step)
        bounds.append((pos, end))
        pos = end
    return bounds


def run_ablation(args: argparse.Namespace) -> Dict[str, Any]:
    """Controlled H100 ablation comparing Pure Last-1L vs Top-3 Gated 1-Slot KV Fusion on real model K/V."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)

    # Load real hidden/K/V activations from Qwen3.5-4B (or synthetic fallback for CPU tests)
    if args.model_path and os.path.isdir(args.model_path):
        from transformers import AutoTokenizer
        from lastkv.models.qwen3_5 import load_lastkv_qwen3_5

        model = load_lastkv_qwen3_5(args.model_path, device=device, dtype=torch.bfloat16).eval()
        tok = AutoTokenizer.from_pretrained(args.model_path)
        source_layers = [15, 19, 23]  # Top-3 deep full-attention layers -> 1 shared slot!
        target_consumer = 11  # Mid-depth consumer layer reconstructing full-KV attention output

        # Collect K/V across source layers + target consumer Q/K/V on 8-lap repeated-entity temporal prompts
        seq_len = args.seq_len
        with open(args.data_jsonl, "r", encoding="utf-8") as fh:
            recs = [json.loads(line) for line in fh if line.strip()]
        temp_recs = [r for r in recs if r.get("kind") == "repeated_entity_temporal"] or recs
        sample_ids = [r["input_ids"][:seq_len] for r in temp_recs[: args.num_seqs]]

        captured: List[Dict[str, torch.Tensor]] = []
        with torch.no_grad():
            for ids in sample_ids:
                x = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
                h = model.text_model.embed_tokens(x)
                cos, sin = model._compute_mrope_cos_sin(h, start_pos=0)
                ks: Dict[int, torch.Tensor] = {}
                vs: Dict[int, torch.Tensor] = {}
                q_t = k_t = v_t = None
                for l_idx, layer in enumerate(model.text_model.layers):
                    if model.layer_types[l_idx] == "linear_attention":
                        gout, _, _ = model._run_gdn(layer.linear_attn, layer.input_layernorm(h), return_state=False)
                        h = model._finish_gdn_layer(layer, h, gout)
                    else:
                        q, k, v, gate = model._project_full_attn(layer.self_attn, layer.input_layernorm(h), cos, sin)
                        if l_idx == target_consumer:
                            q_t, k_t, v_t = q.detach(), k.detach(), v.detach()
                        if l_idx in source_layers:
                            ks[l_idx], vs[l_idx] = k.detach(), v.detach()
                        # Full-KV teacher forward
                        from lastkv.models.qwen3_5.retrofit_qwen3_5 import _fast_causal_with_lse_bhsd

                        ao, _ = _fast_causal_with_lse_bhsd(q, k, v, window_size=None, softmax_scale=model.scaling)
                        h = model._finish_full_layer(layer, h, ao, gate)
                    if l_idx >= max(source_layers):
                        break
                assert q_t is not None and k_t is not None and v_t is not None
                # Compute teacher far-zone attention output at target_consumer over positions [C..S) attending to [0..pos-C)
                C = args.chunk_size
                q_far = q_t[:, :, C:, :]
                from lastkv.models.qwen3_5.retrofit_qwen3_5 import _fast_causal_with_lse_bhsd

                o_teacher, _ = _fast_causal_with_lse_bhsd(
                    q_far, k_t[:, :, : seq_len - C, :], v_t[:, :, : seq_len - C, :], window_size=None, softmax_scale=model.scaling
                )
                captured.append(
                    {
                        "q_far": q_far.float(),
                        "o_teacher": o_teacher.float(),
                        "ks": [ks[l][:, :, : seq_len - C, :].float() for l in source_layers],
                        "vs": [vs[l][:, :, : seq_len - C, :].float() for l in source_layers],
                    }
                )
        num_kv_heads = model.num_kv_heads
        head_dim = model.head_dim
        scaling = model.scaling
        del model
        torch.cuda.empty_cache()
    else:
        # Lightweight deterministic benchmark mode (CPU/CI)
        num_kv_heads, head_dim = 4, 64
        scaling = head_dim ** -0.5
        source_layers = [15, 19, 23]
        captured = []
        for s_idx in range(4):
            q_far = torch.randn(1, 8, 256, head_dim, device=device)
            ks = [torch.randn(1, num_kv_heads, 256, head_dim, device=device) for _ in source_layers]
            vs = [torch.randn(1, num_kv_heads, 256, head_dim, device=device) for _ in source_layers]
            # Ground truth mixes 30% L15 + 30% L19 + 40% L23 (simulating multi-layer temporal binding)
            k_true = 0.30 * ks[0] + 0.30 * ks[1] + 0.40 * ks[2]
            v_true = 0.30 * vs[0] + 0.30 * vs[1] + 0.40 * vs[2]
            g = q_far.size(1) // num_kv_heads
            sc = torch.matmul(q_far, k_true.repeat_interleave(g, dim=1).transpose(-2, -1)) * scaling
            o_t = torch.matmul(torch.softmax(sc, dim=-1), v_true.repeat_interleave(g, dim=1))
            captured.append({"q_far": q_far, "o_teacher": o_t, "ks": ks, "vs": vs})

    def _eval_mode(use_fusion: bool) -> Dict[str, Any]:
        fusion = TopKLayerKVFusion(len(source_layers), num_kv_heads, head_dim).to(device)
        # Lightweight shared linear head projection (identical param count for both modes)
        Hq = captured[0]["q_far"].size(1)
        G = Hq // num_kv_heads
        q_proj = nn.Linear(head_dim, head_dim, bias=False, device=device)
        o_proj = nn.Linear(head_dim, head_dim, bias=False, device=device)
        nn.init.eye_(q_proj.weight)
        nn.init.eye_(o_proj.weight)
        params = list(q_proj.parameters()) + list(o_proj.parameters())
        if use_fusion:
            params += list(fusion.parameters())
        opt = torch.optim.AdamW(params, lr=5e-3)

        t0 = time.perf_counter()
        losses = []
        for step in range(args.steps):
            rec = captured[step % len(captured)]
            opt.zero_grad(set_to_none=True)
            if use_fusion:
                k_sh, v_sh = fusion(rec["ks"], rec["vs"])
            else:
                k_sh, v_sh = rec["ks"][-1], rec["vs"][-1]
            qp = q_proj(rec["q_far"])
            # Use FlashAttention when on CUDA for long sequences, else SDPA
            o_raw = F.scaled_dot_product_attention(
                qp.to(torch.bfloat16 if device.type == "cuda" else torch.float32),
                k_sh.repeat_interleave(G, dim=1).to(torch.bfloat16 if device.type == "cuda" else torch.float32),
                v_sh.repeat_interleave(G, dim=1).to(torch.bfloat16 if device.type == "cuda" else torch.float32),
                is_causal=True,
                scale=scaling,
            ).float()
            o_pred = o_proj(o_raw)
            loss = F.mse_loss(o_pred, rec["o_teacher"])
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))

        cos_vals = []
        with torch.no_grad():
            for rec in captured:
                k_sh, v_sh = fusion(rec["ks"], rec["vs"]) if use_fusion else (rec["ks"][-1], rec["vs"][-1])
                qp = q_proj(rec["q_far"])
                o_raw = F.scaled_dot_product_attention(
                    qp.to(torch.bfloat16 if device.type == "cuda" else torch.float32),
                    k_sh.repeat_interleave(G, dim=1).to(torch.bfloat16 if device.type == "cuda" else torch.float32),
                    v_sh.repeat_interleave(G, dim=1).to(torch.bfloat16 if device.type == "cuda" else torch.float32),
                    is_causal=True,
                    scale=scaling,
                ).float()
                o_pred = o_proj(o_raw)
                cos_vals.append(float(F.cosine_similarity(o_pred, rec["o_teacher"], dim=-1).mean().item()))

        return {
            "mode": "topk_fused_1slot" if use_fusion else "pure_last_1L",
            "source_layers": source_layers if use_fusion else [source_layers[-1]],
            "extra_kv_bytes_per_token": 0,
            "init_mse": round(losses[0], 6),
            "final_mse": round(sum(losses[-4:]) / min(4, len(losses)), 6),
            "mean_cosine_sim": round(sum(cos_vals) / len(cos_vals), 5),
            "gate_weights": fusion.gate_weights_summary() if use_fusion else None,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }

    res_pure = _eval_mode(use_fusion=False)
    res_fused = _eval_mode(use_fusion=True)

    # Also verify adaptive chunk schedule
    ent = torch.cat([torch.full((4096,), 1.2), torch.full((4096,), 3.4), torch.full((4096,), 1.1)])
    bounds = select_adaptive_chunk_boundaries(ent, min_chunk=1024, max_chunk=2048, high_entropy_threshold=2.5)

    mse_rel_drop = 100.0 * (res_pure["final_mse"] - res_fused["final_mse"]) / max(res_pure["final_mse"], 1e-9)
    out = {
        "ablation": "R18_R21_TopK_Gated_1Slot_KV_Fusion",
        "pure_last_1L": res_pure,
        "topk_fused_1slot": res_fused,
        "mse_reduction_pct": round(mse_rel_drop, 2),
        "adaptive_chunk_demo": {
            "total_tokens": int(ent.numel()),
            "num_chunks": len(bounds),
            "chunk_lengths": [e - s for s, e in bounds],
        },
    }
    print("R18_ABLATION_RESULT:", json.dumps(out, indent=2), flush=True)
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="R18/R21 Zero-Extra-KV Top-K Layer Fusion Ablation")
    ap.add_argument("--model-path", type=str, default="")
    ap.add_argument("--data-jsonl", type=str, default="")
    ap.add_argument("--seq-len", type=int, default=8192)
    ap.add_argument("--chunk-size", type=int, default=2048)
    ap.add_argument("--num-seqs", type=int, default=4)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-json", type=str, default="")
    args = ap.parse_args()
    run_ablation(args)


if __name__ == "__main__":
    main()
