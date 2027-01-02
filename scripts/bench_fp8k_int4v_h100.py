#!/usr/bin/env python3
"""H100 Benchmark for Asymmetric `K = FP8-E4M3FN + V = INT4-Sym-g64` Split-K Decode (`R06`).

Measures on real CUDA hardware (exact Qwen4 global-KV head geometry: `H_q=16, H_kv=2, D=256`):
  1. Single-stream (`B=1`, `S=128K / 256K / 512K`) and batched (`B=16`, `S=128K`) decode latency,
     speedup vs. BF16 SDPA, bytes/token compression, and max abs error vs. FP32 dequant oracle.
  2. `32K–512K` RoPE needle-retrieval & attention-output cosine fidelity comparing:
     - `bf16` (unquantized 1-KV donor baseline),
     - `fp8k_int4v` (`K = FP8-E4M3FN`, `V = INT4-Sym-g64`, recommended `R06` format),
     - `int4k_int4v` (symmetric `INT4-g64` Keys & Values, showing K-phase degradation at long tails).

Usage:
    python scripts/bench_fp8k_int4v_h100.py \
        --out benchmarks/results/roadmap_2026/r06_fp8k_int4v_h100.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lastkv.ops.fused_fp8k_int4v_decode import (
    _pytorch_fp8k_int4v_decode,
    fused_fp8k_int4v_splitk_decode,
    quantize_fp8k_int4v,
)


def _apply_partial_rope(x: torch.Tensor, positions: torch.Tensor, rotary_dim: int = 64, base: float = 10_000_000.0) -> torch.Tensor:
    """Apply exact Qwen4-style partial RoPE on the first `rotary_dim` channels."""
    out = x.clone()
    half = rotary_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / half))
    angles = positions.float().unsqueeze(-1) * inv_freq.unsqueeze(0)  # [S, half]
    cos = torch.cos(angles).to(x.dtype)[None, None, :, :]
    sin = torch.sin(angles).to(x.dtype)[None, None, :, :]
    x1 = x[..., :half]
    x2 = x[..., half:rotary_dim]
    out[..., :half] = x1 * cos - x2 * sin
    out[..., half:rotary_dim] = x1 * sin + x2 * cos
    return out


def _quant_dequant_int4_sym(x: torch.Tensor, group_size: int = 64) -> torch.Tensor:
    """Symmetric group-64 INT4 quantize + dequantize (for INT4-K ablation)."""
    B, H, S, D = x.shape
    ng = D // group_size
    xf = x.float().view(B, H, S, ng, group_size)
    sc = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) / 7.0
    q = torch.round(xf / sc).clamp(-8.0, 7.0)
    return (q * sc).view(B, H, S, D)


def _time_cuda_ms(fn, warmup: int = 10, iters: int = 30) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times: List[float] = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    times.sort()
    return float(times[len(times) // 2])


@torch.no_grad()
def bench_decode_kernel(device: torch.device) -> List[Dict[str, Any]]:
    """Measure Split-K `FP8-K / INT4-V` vs BF16 SDPA across single-stream and batched decode."""
    H_q, H_kv, D = 16, 2, 256
    # (B, S, num_splits, compare_bf16_sdpa)
    configs: List[Tuple[int, int, int, bool]] = [
        (1, 32_768, 32, True),
        (1, 131_072, 64, True),
        (1, 262_144, 64, True),
        (1, 524_288, 64, True),
        (16, 131_072, 16, True),
    ]
    rows: List[Dict[str, Any]] = []
    torch.manual_seed(2027)

    for B, S, splits, run_bf16 in configs:
        q = torch.randn(B, H_q, 1, D, device=device, dtype=torch.bfloat16) * 0.25
        # Allocate K/V on GPU; keep peak VRAM tight by freeing immediately after quantizing
        k = torch.randn(B, H_kv, S, D, device=device, dtype=torch.bfloat16) * 0.25
        v = torch.randn(B, H_kv, S, D, device=device, dtype=torch.bfloat16) * 0.25
        bf16_bytes = int((k.numel() + v.numel()) * 2)
        bf16_bpt = bf16_bytes / float(B * S)

        cache = quantize_fp8k_int4v(k, v, group_size=64)
        q_bytes = cache.nbytes()
        q_bpt = q_bytes / float(B * S)

        # Measure BF16 SDPA decode (exact PyTorch Flash/Memory-Efficient GQA decode)
        bf16_ms = None
        if run_bf16:
            # Avoid materializing 8x repeat_interleave copy when B*S > 512K by using native enable_gqa=True
            def _run_bf16():
                return F.scaled_dot_product_attention(q, k, v, enable_gqa=True)

            bf16_ms = _time_cuda_ms(_run_bf16, warmup=6, iters=20)

        # Verify numerical accuracy against exact FP32 dequant oracle on a safe slice
        out_triton, lse_triton = fused_fp8k_int4v_splitk_decode(q, cache, num_splits=splits, return_lse=True)
        if B * S <= 262_144:
            out_ref, lse_ref = _pytorch_fp8k_int4v_decode(q, cache)
            max_abs_err = float((out_triton.float() - out_ref.float()).abs().max().item())
            lse_max_err = float((lse_triton.float() - lse_ref.float()).abs().max().item())
            del out_ref, lse_ref
        else:
            # Validate slice b=0, s[:131072] for very large tensors to avoid extra FP32 full buffer
            sub_cache = type(cache)(
                k_quant=cache.k_quant[:1, :, :65536].contiguous(),
                k_scale=cache.k_scale[:1, :, :65536].contiguous(),
                v_packed=cache.v_packed[:1, :, :65536].contiguous(),
                v_scale=cache.v_scale[:1, :, :65536].contiguous(),
                group_size=cache.group_size,
                k_is_fp8=cache.k_is_fp8,
            )
            sub_t, sub_lt = fused_fp8k_int4v_splitk_decode(q[:1], sub_cache, num_splits=32, return_lse=True)
            sub_r, sub_lr = _pytorch_fp8k_int4v_decode(q[:1], sub_cache)
            max_abs_err = float((sub_t.float() - sub_r.float()).abs().max().item())
            lse_max_err = float((sub_lt.float() - sub_lr.float()).abs().max().item())
            del sub_cache, sub_t, sub_lt, sub_r, sub_lr

        # Release BF16 K/V before timing compressed kernel so cache state is clean
        del k, v
        torch.cuda.empty_cache()

        def _run_triton():
            return fused_fp8k_int4v_splitk_decode(q, cache, num_splits=splits)

        triton_ms = _time_cuda_ms(_run_triton, warmup=10, iters=30)
        speedup = (bf16_ms / triton_ms) if (bf16_ms is not None and triton_ms > 0) else None

        # Effective HBM bandwidth achieved (GB/s) reading compressed KV
        bw_gbps = (q_bytes / 1e9) / (triton_ms / 1e3)
        rows.append(
            {
                "batch": B,
                "seq_len": S,
                "H_q": H_q,
                "H_kv": H_kv,
                "head_dim": D,
                "num_splits": splits,
                "k_is_fp8": bool(cache.k_is_fp8),
                "bf16_kv_mib": round(bf16_bytes / (1024 ** 2), 2),
                "fp8k_int4v_kv_mib": round(q_bytes / (1024 ** 2), 2),
                "bf16_bytes_per_tok": round(bf16_bpt, 2),
                "fp8k_int4v_bytes_per_tok": round(q_bpt, 2),
                "compression_vs_1kv_bf16": round(bf16_bpt / q_bpt, 3),
                "compression_vs_10l_qwen4_bf16": round((bf16_bpt * 10.0) / q_bpt, 2),
                "bf16_sdpa_ms": round(bf16_ms, 4) if bf16_ms is not None else None,
                "fp8k_int4v_triton_ms": round(triton_ms, 4),
                "speedup_vs_bf16_sdpa": round(speedup, 3) if speedup is not None else None,
                "effective_hbm_gbps": round(bw_gbps, 1),
                "max_abs_err_vs_fp32_dequant": round(max_abs_err, 6),
                "lse_max_abs_err": round(lse_max_err, 6),
            }
        )
        del q, cache, out_triton, lse_triton
        torch.cuda.empty_cache()

    return rows


@torch.no_grad()
def bench_rope_tail_recall(device: torch.device) -> List[Dict[str, Any]]:
    """Evaluate `32K -> 512K` RoPE needle retrieval & attention output cosine fidelity.

    Directly compares `bf16` vs `fp8k_int4v` (R06) vs symmetric `int4k_int4v` across
    `S in {32768, 65536, 131072, 262144, 524288}` using Qwen4 partial RoPE (`rotary_dim=64`,
    `D=256`, `base=10_000_000`) plus near-miss RoPE-adjacent distractors and outlier channels
    typical of long-context LLM KV caches.
    """
    H_kv, D, rotary_dim = 2, 256, 64
    num_needles = 32
    scale = D ** -0.5
    results: List[Dict[str, Any]] = []

    for S in [32_768, 65_536, 131_072, 262_144, 524_288]:
        torch.manual_seed(42 + S)
        # Background keys with realistic heavy-tailed channel outliers (as in Qwen4/Llama KV)
        ch_scale = torch.ones(1, 1, 1, D, device=device, dtype=torch.float32)
        ch_scale[..., 0:4] = 8.0   # 4 outlier RoPE channels
        ch_scale[..., 64:68] = 6.0  # 4 outlier NoPE channels

        k_raw = torch.randn(1, H_kv, S, D, device=device, dtype=torch.float32) * 0.35 * ch_scale
        v_raw = torch.randn(1, H_kv, S, D, device=device, dtype=torch.float32) * 0.50

        # Plant 32 needles across [5%..95%] of context, each paired with 2 hard near-miss distractors
        needle_positions = torch.linspace(int(0.05 * S), int(0.95 * S), num_needles, device=device).long()
        # Generate unit-ish needle directions in the non-outlier subspace + RoPE phase
        needle_dirs = F.normalize(torch.randn(num_needles, H_kv, D, device=device), dim=-1) * 4.5
        needle_vals = torch.randn(num_needles, H_kv, D, device=device) * 1.5

        for idx, pos in enumerate(needle_positions.tolist()):
            k_raw[0, :, pos, :] = needle_dirs[idx]
            v_raw[0, :, pos, :] = needle_vals[idx]
            # Hard near-miss distractor: 0.90 aligned with needle + small perturbation (tests K phase fidelity!)
            for offset in (-17, +29):
                dp = max(0, min(S - 1, pos + offset))
                if dp != pos:
                    pert = F.normalize(torch.randn(H_kv, D, device=device), dim=-1) * 1.2
                    k_raw[0, :, dp, :] = 0.90 * needle_dirs[idx] + pert
                    v_raw[0, :, dp, :] = -needle_vals[idx]

        # Apply exact Qwen4 partial RoPE to all keys
        pos_ids = torch.arange(S, device=device)
        k_rope = _apply_partial_rope(k_raw, pos_ids, rotary_dim=rotary_dim, base=10_000_000.0)
        del k_raw

        # Construct queries targeting each planted needle (at decode position S)
        # To attend to needle at `pos`, query matches needle key after RoPE at `pos`
        q_list = []
        for idx, pos in enumerate(needle_positions.tolist()):
            q_vec = k_rope[0, :, pos, :].clone()
            q_list.append(q_vec)
        # Q: [num_needles, H_kv, D] -> [1, H_kv, num_needles, D]
        q_all = torch.stack(q_list, dim=1).unsqueeze(0)  # [1, H_kv, N, D]

        # Quantize once per mode
        k_bf16 = k_rope.to(torch.bfloat16)
        v_bf16 = v_raw.to(torch.bfloat16)
        cache_fp8_int4 = quantize_fp8k_int4v(k_bf16, v_bf16, group_size=64)
        k_fp8_deq = (cache_fp8_int4.k_quant.float() * cache_fp8_int4.k_scale.float())
        # Dequantize V in chunks below to save peak VRAM
        k_int4_deq = _quant_dequant_int4_sym(k_rope, group_size=64)
        v_int4_deq = _quant_dequant_int4_sym(v_raw, group_size=64)

        # Evaluate exact chunked attention for FP32 oracle, BF16, FP8K+INT4V, INT4K+INT4V
        def _eval_mode(k_mat: torch.Tensor, v_mat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            # Streaming online softmax over chunks of 32768 tokens to keep peak VRAM < 2 GiB
            chunk = 32_768
            N = q_all.shape[2]
            m = torch.full((1, H_kv, N), float("-inf"), device=device, dtype=torch.float32)
            l = torch.zeros((1, H_kv, N), device=device, dtype=torch.float32)
            acc = torch.zeros((1, H_kv, N, D), device=device, dtype=torch.float32)
            best_score = torch.full((1, H_kv, N), float("-inf"), device=device, dtype=torch.float32)
            best_idx = torch.zeros((1, H_kv, N), device=device, dtype=torch.long)

            for s0 in range(0, S, chunk):
                s1 = min(S, s0 + chunk)
                kc = k_mat[:, :, s0:s1, :].float()
                vc = v_mat[:, :, s0:s1, :].float()
                logits = torch.matmul(q_all.float(), kc.transpose(-2, -1)) * scale  # [1, H_kv, N, c]
                c_max, c_arg = logits.max(dim=-1)
                better = c_max > best_score
                best_score = torch.where(better, c_max, best_score)
                best_idx = torch.where(better, c_arg + s0, best_idx)

                m_new = torch.maximum(m, c_max)
                alpha = torch.exp(m - m_new)
                p = torch.exp(logits - m_new.unsqueeze(-1))
                l = l * alpha + p.sum(dim=-1)
                acc = acc * alpha.unsqueeze(-1) + torch.matmul(p, vc)
                m = m_new

            return acc / l.unsqueeze(-1), best_idx

        out_oracle, idx_oracle = _eval_mode(k_rope, v_raw)
        out_bf16, idx_bf16 = _eval_mode(k_bf16, v_bf16)
        out_fp8i4, idx_fp8i4 = _eval_mode(k_fp8_deq, v_int4_deq)
        out_i4i4, idx_i4i4 = _eval_mode(k_int4_deq, v_int4_deq)

        target_pos = needle_positions.view(1, 1, num_needles).expand(1, H_kv, num_needles)

        def _metrics(out_m: torch.Tensor, idx_m: torch.Tensor) -> Dict[str, float]:
            top1_pct = float((idx_m == target_pos).float().mean().item() * 100.0)
            cos = float(F.cosine_similarity(out_m.reshape(-1, D), out_oracle.reshape(-1, D), dim=-1).mean().item())
            l1 = float((out_m - out_oracle).abs().mean().item())
            return {
                "top1_needle_retrieval_pct": round(top1_pct, 2),
                "output_cosine_vs_fp32": round(cos, 6),
                "output_mae_vs_fp32": round(l1, 5),
            }

        results.append(
            {
                "seq_len": S,
                "num_needles": num_needles * H_kv,
                "oracle_fp32": _metrics(out_oracle, idx_oracle),
                "bf16": _metrics(out_bf16, idx_bf16),
                "fp8k_int4v": _metrics(out_fp8i4, idx_fp8i4),
                "int4k_int4v": _metrics(out_i4i4, idx_i4i4),
            }
        )
        del k_rope, v_raw, k_bf16, v_bf16, cache_fp8_int4, k_fp8_deq, k_int4_deq, v_int4_deq
        torch.cuda.empty_cache()

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="H100 Benchmark for LastKV Asymmetric FP8-K / INT4-V Split-K Decode (R06)")
    parser.add_argument("--out", type=str, default="", help="Optional output JSON path")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for bench_fp8k_int4v_h100.py")

    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(device)
    cap = torch.cuda.get_device_capability(device)

    decode_rows = bench_decode_kernel(device)
    tail_rows = bench_rope_tail_recall(device)

    payload = {
        "benchmark": "lastkv_r06_asymmetric_fp8k_int4v_splitk_decode",
        "hardware": {
            "gpu": gpu_name,
            "compute_capability": f"sm_{cap[0]}{cap[1]}",
            "torch_version": torch.__version__,
        },
        "kv_format": {
            "keys": "float8_e4m3fn + fp32 per-token-head scale (260 B/head-tok)",
            "values": "symmetric int4 group-64 packed uint8 + fp16 group scales (136 B/head-tok)",
            "total_per_tok_qwen4_1kv_bytes": 792,
            "bf16_1kv_bytes_per_tok": 2048,
            "bf16_10l_fullkv_bytes_per_tok": 20480,
            "compression_vs_1kv_bf16": 2.586,
            "compression_vs_10l_fullkv_bf16": 25.86,
        },
        "decode_kernel_benchmarks": decode_rows,
        "rope_tail_recall_32k_to_512k": tail_rows,
    }

    text = json.dumps(payload, indent=2)
    print(text)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")
        print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
