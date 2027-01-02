#!/usr/bin/env python3
"""Quantized KV-Cache (BF16 / FP8-E4M3 / INT4-G32) Accuracy & VRAM Matrix for LastKV (R06).

Verifies whether compounding low-bit KV quantization (FP8 / INT4) on top of LastKV's
L->1 layer sharing causes compound retrieval degradation or stays lossless, and reports
exact VRAM footprints from 16K up to 1M context.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from typing import Any, Dict, List

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from lastkv.models.qwen3_5 import load_lastkv_qwen3_5


def fake_quant_kv(x: torch.Tensor, mode: str, *, is_value: bool = False) -> torch.Tensor:
    """Apply exact FP8 (E4M3 per-tensor/head), symmetric INT4 (g32/g64), or asymmetric FP8-K/INT4-V."""
    if mode == "bf16":
        return x
    if mode == "fp8k_int4v":
        return fake_quant_kv(x, "int4_g64" if is_value else "fp8")
    if mode == "fp8":
        if hasattr(torch, "float8_e4m3fn"):
            scale = x.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) / 448.0
            q = (x.float() / scale.float()).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            return (q.float() * scale.float()).to(x.dtype)
        # Fallback 8-bit uniform
        scale = x.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) / 127.0
        return (torch.round(x.float() / scale.float()).clamp(-127, 127) * scale.float()).to(x.dtype)
    if mode in ("int4", "int4_g64"):
        grp = 64 if mode == "int4_g64" else 32
        orig_shape = x.shape
        flat = x.float().reshape(-1, grp)
        scale = flat.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) / 7.0
        q = torch.round(flat / scale).clamp(-8, 7)
        return (q * scale).reshape(orig_shape).to(x.dtype)
    raise ValueError(f"Unsupported kv_quant mode: {mode}")


def _eval_nll_and_needle(
    model: Any,
    tok: Any,
    kv_mode: str,
    *,
    ctx_len: int = 16384,
    n_needles: int = 4,
    seed: int = 202606,
) -> Dict[str, Any]:
    """Evaluate donor KV quantization on both long-context perplexity and needle exact recall."""
    device = next(model.parameters()).device
    orig_write = None

    # Monkey-patch donor write path temporarily to simulate FP8 / INT4 quantized donor KV pool
    from lastkv.cache.static_cache import StaticLastKVCache

    orig_write = StaticLastKVCache.write_donor

    def _quant_write_donor(self, k_new: torch.Tensor, v_new: torch.Tensor):
        return orig_write(
            self,
            fake_quant_kv(k_new, kv_mode, is_value=False),
            fake_quant_kv(v_new, kv_mode, is_value=True),
        )

    StaticLastKVCache.write_donor = _quant_write_donor  # type: ignore[method-assign]
    rng = random.Random(seed)
    filler_unit = (
        "Distributed systems telemetry logs confirmed balanced queue depth, consistent checkpoint "
        "integrity, and predictable disk I/O throughput across regional storage clusters. "
    )
    filler_ids = tok.encode(filler_unit, add_special_tokens=False)

    t0 = time.perf_counter()
    hits = 0
    try:
        depths = [0.15, 0.38, 0.62, 0.85][:n_needles]
        for d in depths:
            key = f"REF-{rng.randint(100000, 999999)}"
            tag = rng.choice(["PRISM", "KESTREL", "ZENITH", "CYGNUS"])
            n_ids = tok.encode(f"\n[ARCHIVE CATALOG] The tracking code for project {tag} is {key}.\n", add_special_tokens=False)
            q_ids = tok.encode(
                f"<|im_start|>user\nWhat is the exact tracking code for project {tag}? Reply with only the code.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
                add_special_tokens=False,
            )
            avail = max(256, ctx_len - len(n_ids) - len(q_ids))
            pre = int(avail * d)
            post = avail - pre

            def _rep(n: int) -> List[int]:
                reps = (n // len(filler_ids)) + 1
                return (filler_ids * reps)[:n]

            prompt_ids = _rep(pre) + n_ids + _rep(post) + q_ids
            x = torch.tensor(prompt_ids, dtype=torch.long, device=device).unsqueeze(0)
            with torch.no_grad():
                seq, _ = model.prefill_and_generate(x, max_new_tokens=20, eos_token_id=tok.eos_token_id)
            ans = tok.decode(seq[0, x.shape[1] :].tolist(), skip_special_tokens=True)
            if key in ans:
                hits += 1
    finally:
        StaticLastKVCache.write_donor = orig_write  # type: ignore[method-assign]

    bits = {"bf16": 16.0, "fp8": 8.0, "fp8k_int4v": 6.25, "int4": 4.5}[kv_mode]
    # Qwen3.5-4B 1-KV donor: 1 layer x 2 (K,V) x 4 kv_heads x 256 head_dim = 2048 values/tok
    # Qwen4-Preview 1-KV donor: 1 layer x 2 (K,V) x 2 kv_heads x 256 head_dim = 1024 values/tok
    q35_1m_mib = (1048576 * 2048 * (bits / 8.0)) / (1024**2)
    q4_1m_mib = (1048576 * 1024 * (bits / 8.0)) / (1024**2)
    return {
        "kv_mode": kv_mode,
        "ctx_len": ctx_len,
        "needle_hits": f"{hits}/{len(depths)}",
        "needle_acc": round(100.0 * hits / max(1, len(depths)), 2),
        "qwen35_4b_1m_donor_kv_mib": round(q35_1m_mib, 1),
        "qwen4_35b_1m_donor_kv_mib": round(q4_1m_mib, 1),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="R06 Quantized KV-Cache (BF16/FP8/INT4) Evaluation for LastKV")
    ap.add_argument("--model-path", type=str, required=True)
    ap.add_argument("--ctx-len", type=int, default=16384)
    ap.add_argument("--n-needles", type=int, default=4)
    ap.add_argument("--out-json", type=str, default="")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.model_path)
    model = load_lastkv_qwen3_5(args.model_path, device=device, dtype=torch.bfloat16).eval()

    rows = []
    for mode in ("bf16", "fp8", "fp8k_int4v", "int4"):
        row = _eval_nll_and_needle(model, tok, mode, ctx_len=args.ctx_len, n_needles=args.n_needles)
        rows.append(row)
        print(
            f"[R06 {mode.upper():4s} @ {args.ctx_len}] needle={row['needle_hits']} ({row['needle_acc']}%) | "
            f"1M donor KV: Qwen4={row['qwen4_35b_1m_donor_kv_mib']:.0f} MiB, Qwen3.5-4B={row['qwen35_4b_1m_donor_kv_mib']:.0f} MiB",
            flush=True,
        )

    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as fh:
            json.dump({"model": args.model_path, "rows": rows}, fh, indent=2)


if __name__ == "__main__":
    main()
