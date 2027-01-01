#!/usr/bin/env python3
"""Dump reproducible golden boundary traces & deep-zone parity metrics for ``LastKV-Qwen4-Preview``.

Produces machine-readable reference fixtures for third-party inference engines
(vLLM V1, llama.cpp/GGUF, MLX, Basalt, xe-serve, etc.) verifying:
  1. Exact shift-invariant ``sliding_1c`` per-token KV source-layer routing at
     ``q = 3070..3075`` (donor onset ``C + sink = 2048 + 1024 = 3072``) and
     ``q = 5118..5121`` (no chunk-boundary reset at ``5120``), plus ``C=1536`` vs ``C=2048``.
  2. Exact ``lastkv_alphas.safetensors`` tensor schema and sorted consumer-layer row mapping.
  3. Live vLLM V1 top-10 logprobs + argmax at aligned (``S=6144``) and unaligned (``S=5317``)
     boundary query positions, 16-token greedy continuations, and chunked-prefill / APC parity.
  4. Deep-zone (``pos >= 3072`` across ``16K`` tokens) Mean KL, Top-1 agreement %, and
     PPL ratio comparing ``NoSharing (10L BF16)`` vs ``LastKV (1L BF16)`` vs ``LastKV (1L FP8 KV)``.

Usage:
    python scripts/dump_qwen4_preview_boundary_trace.py \\
        --model /path/to/LastKV-Qwen4-Preview \\
        --nosharing-model /path/to/LastKV-Qwen4-NoSharing \\
        --out tests/golden_parity/qwen4_preview_vllm_boundary_traces.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple


def compute_sliding_1c_source_layer(
    q_pos: int,
    k_pos: int,
    *,
    consumer_layer: int,
    donor_layer: int,
    chunk_size: int = 2048,
    sink_tokens: int = 1024,
) -> Optional[int]:
    """Return the exact KV source layer attended by query ``q_pos`` at key ``k_pos`` under ``sliding_1c``."""
    if k_pos > q_pos:
        return None
    # Local own window: [max(0, q_pos - C + 1), q_pos]
    if k_pos >= q_pos - chunk_size + 1:
        return consumer_layer
    # Pinned sink tokens: [0, sink_tokens) always stay in consumer's own KV
    if k_pos < sink_tokens:
        return consumer_layer
    # Far history: [sink_tokens, q_pos - C] read from shared donor layer (with adapter)
    return donor_layer


def build_routing_spec(
    *,
    consumer_layer: int = 3,
    donor_layer: int = 27,
    chunk_size: int = 2048,
    sink_tokens: int = 1024,
) -> Dict[str, Any]:
    """Build exact per-token source-layer routing tables around boundary transitions."""
    onset = chunk_size + sink_tokens
    onset_q = list(range(onset - 2, onset + 4))
    onset_t = list(range(sink_tokens - 2, sink_tokens + 6))
    onset_rows = {
        f"q={q}": {
            "t_range": [onset_t[0], onset_t[-1]],
            "source_layers": [
                compute_sliding_1c_source_layer(
                    q, t, consumer_layer=consumer_layer, donor_layer=donor_layer,
                    chunk_size=chunk_size, sink_tokens=sink_tokens,
                )
                for t in onset_t
            ],
            "donor_key_interval": [sink_tokens, q - chunk_size] if q >= onset else None,
            "own_window_interval": [max(0, q - chunk_size + 1), q],
            "own_sink_interval": [0, min(sink_tokens - 1, q - chunk_size)] if q >= chunk_size else None,
        }
        for q in onset_q
    }

    second_boundary = onset + chunk_size
    sec_q = list(range(second_boundary - 2, second_boundary + 2))
    sec_t = list(range(second_boundary - chunk_size - 2, second_boundary - chunk_size + 4))
    sec_rows = {
        f"q={q}": {
            "t_range": [sec_t[0], sec_t[-1]],
            "source_layers": [
                compute_sliding_1c_source_layer(
                    q, t, consumer_layer=consumer_layer, donor_layer=donor_layer,
                    chunk_size=chunk_size, sink_tokens=sink_tokens,
                )
                for t in sec_t
            ],
            "donor_key_interval": [sink_tokens, q - chunk_size],
            "own_window_interval": [q - chunk_size + 1, q],
        }
        for q in sec_q
    }

    return {
        "mode": "sliding_1c",
        "consumer_layer_example": consumer_layer,
        "donor_layer": donor_layer,
        "chunk_size": chunk_size,
        "sink_tokens": sink_tokens,
        "first_donor_query_pos": onset,
        "rule": (
            "For causal key t <= q: own consumer KV if (t < sink_tokens) or (t >= q - chunk_size + 1); "
            "shared donor KV (via consumer adapter) if (sink_tokens <= t <= q - chunk_size). "
            "Strictly shift-invariant: no chunk-boundary reset at multiples of chunk_size."
        ),
        "around_first_donor_onset": onset_rows,
        "around_second_chunk_boundary": sec_rows,
    }


def inspect_alphas_schema(model_dir: str) -> Dict[str, Any]:
    """Read exact tensor shapes, dtypes, and consumer-layer row mapping from lastkv_alphas.safetensors."""
    from safetensors import safe_open

    cfg_path = os.path.join(model_dir, "config.json")
    cfg = json.load(open(cfg_path, "r", encoding="utf-8"))
    tcfg = cfg.get("text_config", cfg)
    donor_layers = sorted(int(x) for x in tcfg.get("lastkv_donor_layers", [27]))
    num_layers = int(tcfg.get("num_hidden_layers", 40))
    layer_types = tcfg.get("layer_types", [])
    full_layers = [
        i for i in range(num_layers)
        if (not layer_types) or layer_types[i] == "full_attention"
    ]
    consumers = sorted(i for i in full_layers if i not in set(donor_layers))

    alphas_path = os.path.join(model_dir, "lastkv_alphas.safetensors")
    tensors: Dict[str, Dict[str, Any]] = {}
    if os.path.isfile(alphas_path):
        with safe_open(alphas_path, framework="pt", device="cpu") as f:
            for k in sorted(f.keys()):
                sl = f.get_slice(k)
                tensors[k] = {
                    "shape": list(sl.get_shape()),
                    "dtype": str(sl.get_dtype()),
                }

    return {
        "full_attention_layers": full_layers,
        "donor_layers": donor_layers,
        "consumer_layers_sorted": consumers,
        "row_index_to_consumer_layer": {str(i): c for i, c in enumerate(consumers)},
        "consumer_layer_to_row_index": {str(c): i for i, c in enumerate(consumers)},
        "config_lastkv_fields": {
            k: v for k, v in sorted(tcfg.items()) if k.startswith("lastkv_")
        },
        "active_in_sliding_1c_1kv_L27": [
            "blend_params.mk_nope_hi",
            "blend_params.mk_rope_a_hi",
            "blend_params.mk_rope_b_hi",
            "blend_params.mv_hi",
            "blend_params.dynq_w1",
            "blend_params.dynq_w2",
            "blend_params.dynq_w3",
            "blend_params.dyno_w1",
            "blend_params.dyno_w2",
            "blend_params.dyno_wq",
        ],
        "reserved_dual_donor_lo_unused_in_1kv": [
            "blend_params.mk_nope_lo",
            "blend_params.mk_rope_a_lo",
            "blend_params.mk_rope_b_lo",
            "blend_params.mv_lo",
        ],
        "unused_legacy_blend_tensors_in_sliding_1c": [
            "blend_params.alpha_idx_logits",
            "blend_params.alpha_k_logits",
            "blend_params.alpha_v_logits",
        ],
        "adapter_hi_lo_notes": (
            "In LastKV-Qwen4-Preview (xhdual 1-KV, donor=L27, lastkv_lo_donor_layer_id=null), the *_hi tensors "
            "are the active cross-head FP32 projections for the single primary donor L27 across all 2 KV heads "
            "simultaneously: mk_nope_hi [9, 384, 384] maps 2*192=384 NoPE channels cross-head, "
            "mk_rope_{a,b}_hi [9, 2, 2, 32] maps 2x2 KV-head complex RoPE rotations over rotary_dim/2=32, "
            "and mv_hi [9, 512, 512] maps 2*256=512 value channels cross-head. "
            "The *_lo tensors are reserved for optional 2-donor configs (lastkv_lo_donor_layer_id != null) "
            "and are NOT loaded in 1-KV Preview inference. Likewise alpha_{idx,k,v}_logits are unused in sliding_1c."
        ),
        "tensors": tensors,
    }


def build_deterministic_prompt_ids(tokenizer: Any, total_len: int = 16384) -> List[int]:
    """Build a 100% deterministic, reproducible, public-safe synthetic long text token sequence."""
    paragraphs = []
    topics = [
        ("orbit", "telemetry", "equatorial", "beacon"),
        ("glacier", "hydrology", "moraine", "sensor"),
        ("harbor", "lighthouse", "barometer", "current"),
        ("botany", "canopy", "chlorophyll", "transect"),
        ("compiler", "scheduler", "register", "pipeline"),
        ("acoustics", "resonance", "harmonic", "chamber"),
        ("cartography", "meridian", "elevation", "contour"),
        ("metallurgy", "annealing", "lattice", "crystal"),
    ]
    for i in range(420):
        a, b, c, d = topics[i % len(topics)]
        code = 100000 + ((i * 7919 + 104729) % 899999)
        paragraphs.append(
            f"[Section {i:04d} | {a}/{b}] Field note {i}: the {c} {d} recorded calibration index {code} "
            f"under steady thermal equilibrium at station {i % 37:02d}. Secondary verification confirmed "
            f"checksum {(code * 31) % 9973:04d} with zero drift across consecutive observation windows.\n"
        )
    text = "".join(paragraphs)
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) < total_len:
        reps = (total_len // len(ids)) + 2
        ids = (ids * reps)[:total_len]
    else:
        ids = ids[:total_len]
    return [int(x) for x in ids]


def _extract_topk_entry(lp_dict: Optional[Dict[int, Any]], topk: int = 10) -> Dict[str, Any]:
    if not lp_dict:
        return {"top_token_ids": [], "top_logprobs": [], "argmax_token_id": None}
    items = sorted(lp_dict.items(), key=lambda kv: float(kv[1].logprob), reverse=True)
    top = items[:topk]
    return {
        "argmax_token_id": int(top[0][0]),
        "top_token_ids": [int(k) for k, _ in top],
        "top_logprobs": [round(float(v.logprob), 6) for _, v in top],
    }


def _collect_vllm_run(
    model_path: str,
    prompt_ids_16k: List[int],
    *,
    kv_cache_dtype: str = "auto",
    query_positions: List[int],
    max_logprobs: int = 20,
    block_size: int = 1024,
    max_model_len: int = 20480,
) -> Dict[str, Any]:
    """Run one clean vLLM V1 pass returning boundary top-k logprobs, greedy continuations, and 16K prompt logprobs."""
    import gc
    import torch
    from vllm import LLM, SamplingParams

    try:
        from vllm.config.engram import EngramConfig

        engram_cfg: Any = EngramConfig(cpu_offload=True)
    except Exception:
        engram_cfg = {"cpu_offload": True}

    llm_kwargs: Dict[str, Any] = dict(
        model=model_path,
        tensor_parallel_size=1,
        dtype="bfloat16",
        kv_cache_dtype=kv_cache_dtype,
        block_size=block_size,
        max_model_len=max_model_len,
        max_num_seqs=2,
        max_num_batched_tokens=4096,
        gpu_memory_utilization=0.92,
        enable_prefix_caching=True,
        trust_remote_code=True,
        enforce_eager=True,
        max_logprobs=max_logprobs,
        engram_config=engram_cfg,
        limit_mm_per_prompt={"image": 0},
    )
    llm = LLM(**llm_kwargs)
    try:
        # 1. Single 16K prefill with prompt_logprobs=max_logprobs
        # Note: in vLLM, prompt_logprobs[pos] is the logprob distribution predicting prompt_ids[pos]
        # from query position q = pos - 1!
        sp_prompt = SamplingParams(
            max_tokens=1,
            temperature=0.0,
            logprobs=10,
            prompt_logprobs=max_logprobs,
        )
        out_16k = llm.generate([{"prompt_token_ids": prompt_ids_16k}], sp_prompt)[0]
        p_lps = out_16k.prompt_logprobs  # list of length 16384; p_lps[pos] corresponds to query q = pos - 1

        boundary_traces: Dict[str, Any] = {}
        for q in query_positions:
            target_pos = q + 1
            if 0 < target_pos < len(p_lps):
                lp_dict = p_lps[target_pos]
                entry = _extract_topk_entry(lp_dict, topk=10)
                gt_tok = int(prompt_ids_16k[target_pos])
                gt_lp = float(lp_dict[gt_tok].logprob) if (lp_dict and gt_tok in lp_dict) else None
                entry["query_pos"] = q
                entry["target_pos"] = target_pos
                entry["ground_truth_next_token_id"] = gt_tok
                entry["ground_truth_logprob"] = None if gt_lp is None else round(gt_lp, 6)
                boundary_traces[f"q={q}"] = entry

        # Compact raw prompt_logprobs for deep-zone KL comparison (pos >= 3073 => q >= 3072)
        deep_lps: List[Tuple[int, Dict[int, float]]] = []
        for pos in range(3073, len(p_lps)):
            d = p_lps[pos]
            if d:
                deep_lps.append((pos, {int(k): float(v.logprob) for k, v in d.items()}))

        # 2. Exact greedy 16-token continuation at S=5317 (unaligned) and S=6144 (aligned)
        sp_gen = SamplingParams(max_tokens=16, temperature=0.0, logprobs=10)
        cont_results: Dict[str, Any] = {}
        for s_len, label in [(5317, "S5317_unaligned"), (6144, "S6144_aligned")]:
            seq = prompt_ids_16k[:s_len]
            res = llm.generate([{"prompt_token_ids": seq}], sp_gen)[0].outputs[0]
            first_step_lp = _extract_topk_entry(res.logprobs[0] if res.logprobs else None, topk=10)
            cont_results[label] = {
                "prompt_len": s_len,
                "last_query_pos": s_len - 1,
                "generated_token_ids": [int(t) for t in res.token_ids],
                "first_step_top10": first_step_lp,
            }

        # 3. Verify APC / chunked-prefill prefix-hit parity at unaligned S=5317:
        # Warm prefix S=4096, then run S=5317 (reusing cached blocks 0..3 = 4096 tokens + 1221 unaligned suffix)
        _ = llm.generate([{"prompt_token_ids": prompt_ids_16k[:4096]}], SamplingParams(max_tokens=1, temperature=0.0))
        res_apc = llm.generate([{"prompt_token_ids": prompt_ids_16k[:5317]}], sp_gen)[0].outputs[0]
        apc_gen = [int(t) for t in res_apc.token_ids]
        mono_gen = cont_results["S5317_unaligned"]["generated_token_ids"]
        cont_results["S5317_apc_prefix4096_parity"] = {
            "prefix_len": 4096,
            "suffix_len": 1221,
            "exact_16tok_match": apc_gen == mono_gen,
            "apc_generated_token_ids": apc_gen,
        }

        return {
            "kv_cache_dtype": kv_cache_dtype,
            "boundary_traces": boundary_traces,
            "continuations": cont_results,
            "_deep_lps": deep_lps,
        }
    finally:
        del llm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def compare_deep_distributions(
    ref_lps: List[Tuple[int, Dict[int, float]]],
    cand_lps: List[Tuple[int, Dict[int, float]]],
    prompt_ids_16k: List[int],
) -> Dict[str, Any]:
    """Compute deep-zone (q >= 3072) top-K+tail Forward KL(ref || cand), Top-1 agreement %, and exact ΔCE / PPL ratio."""
    ref_map = dict(ref_lps)
    cand_map = dict(cand_lps)
    common_pos = sorted(set(ref_map.keys()) & set(cand_map.keys()))

    kl_sum = 0.0
    n_kl = 0
    top1_hits = 0
    ref_nll_sum = 0.0
    cand_nll_sum = 0.0
    n_gt = 0
    max_abs_top1_lp_diff = 0.0

    for pos in common_pos:
        rd = ref_map[pos]
        cd = cand_map[pos]
        if not rd or not cd:
            continue
        r_top = max(rd.items(), key=lambda kv: kv[1])
        c_top = max(cd.items(), key=lambda kv: kv[1])
        if r_top[0] == c_top[0]:
            top1_hits += 1
            max_abs_top1_lp_diff = max(max_abs_top1_lp_diff, abs(r_top[1] - c_top[1]))

        gt = int(prompt_ids_16k[pos])
        if gt in rd and gt in cd:
            ref_nll_sum += -rd[gt]
            cand_nll_sum += -cd[gt]
            n_gt += 1

        # Forward KL(P_ref || P_cand) over top-K support + explicit probability-mass tail bucket
        # For any token in rd not in cd, bound its candidate logprob by min(cd.values()) - 1e-6
        c_min = min(cd.values())
        p_r_sum = 0.0
        p_c_sum = 0.0
        kl_pos = 0.0
        for tok, r_lp in rd.items():
            p_r = math.exp(r_lp)
            c_lp = cd.get(tok, c_min)
            p_r_sum += p_r
            if tok in cd:
                p_c_sum += math.exp(c_lp)
            kl_pos += p_r * (r_lp - c_lp)
        p_r_rest = max(0.0, 1.0 - p_r_sum)
        p_c_rest = max(1e-12, 1.0 - min(p_c_sum, 1.0 - 1e-12))
        if p_r_rest > 1e-12:
            kl_pos += p_r_rest * (math.log(p_r_rest) - math.log(p_c_rest))
        kl_sum += max(0.0, kl_pos)
        n_kl += 1

    mean_kl = kl_sum / max(1, n_kl)
    top1_pct = 100.0 * top1_hits / max(1, n_kl)
    ref_ce = ref_nll_sum / max(1, n_gt)
    cand_ce = cand_nll_sum / max(1, n_gt)
    delta_ce = cand_ce - ref_ce
    ppl_ratio = math.exp(delta_ce) if abs(delta_ce) < 20 else float("inf")
    return {
        "deep_zone_query_range": [3072, 16382],
        "num_positions": n_kl,
        "mean_kl_topk_tail": round(mean_kl, 5),
        "top1_agreement_pct": round(top1_pct, 2),
        "ref_mean_ce": round(ref_ce, 5),
        "cand_mean_ce": round(cand_ce, 5),
        "delta_ce": round(delta_ce, 5),
        "ppl_ratio": round(ppl_ratio, 5),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Dump LastKV-Qwen4-Preview vLLM V1 boundary traces & parity JSON")
    ap.add_argument("--model", type=str, required=True, help="Path to LastKV-Qwen4-Preview (1-KV)")
    ap.add_argument("--nosharing-model", type=str, default="", help="Optional path to LastKV-Qwen4-NoSharing (10-KV)")
    ap.add_argument("--run-fp8-kv", action="store_true", help="Also run LastKV-Qwen4-Preview with kv_cache_dtype=fp8")
    ap.add_argument("--out", type=str, required=True, help="Output JSON path")
    ap.add_argument("--max-logprobs", type=int, default=20)
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    prompt_ids_16k = build_deterministic_prompt_ids(tok, total_len=16384)
    prompt_sha256 = hashlib.sha256(json.dumps(prompt_ids_16k).encode("utf-8")).hexdigest()

    query_positions = [3070, 3071, 3072, 3073, 3074, 3075, 5118, 5119, 5120, 5121, 5316, 6143]

    payload: Dict[str, Any] = {
        "schema_version": "lastkv-qwen4-preview-boundary-v1",
        "model_name": "ZefanCai/LastKV-Qwen4-Preview",
        "engine": "vLLM V1 (sliding_1c, C=2048, sink=1024, donor=L27, TP=1, BF16, greedy temperature=0)",
        "prompt_spec": {
            "total_len": len(prompt_ids_16k),
            "sha256_json_ids": prompt_sha256,
            "aligned_len": 6144,
            "unaligned_len": 5317,
            "first_64_ids": prompt_ids_16k[:64],
            "ids_around_3072": prompt_ids_16k[3068:3080],
            "ids_around_5120": prompt_ids_16k[5116:5124],
            "ids_around_5317": prompt_ids_16k[5312:5320],
            "ids_around_6144": prompt_ids_16k[6140:6148],
            "reproduce_fn": "scripts/dump_qwen4_preview_boundary_trace.py::build_deterministic_prompt_ids",
        },
        "routing_spec_C2048": build_routing_spec(consumer_layer=3, donor_layer=27, chunk_size=2048, sink_tokens=1024),
        "routing_spec_C1536_comparison": build_routing_spec(consumer_layer=3, donor_layer=27, chunk_size=1536, sink_tokens=1024),
        "alphas_schema": inspect_alphas_schema(args.model),
    }

    print("[1/3] Running LastKV-Qwen4-Preview (1-KV BF16)...", flush=True)
    lkv_bf16 = _collect_vllm_run(
        args.model,
        prompt_ids_16k,
        kv_cache_dtype="auto",
        query_positions=query_positions,
        max_logprobs=args.max_logprobs,
    )
    deep_lkv_bf16 = lkv_bf16.pop("_deep_lps")
    payload["lastkv_preview_1kv_bf16"] = lkv_bf16

    comparisons: Dict[str, Any] = {}
    if args.nosharing_model:
        print("[2/3] Running LastKV-Qwen4-NoSharing (10-KV BF16)...", flush=True)
        ns_bf16 = _collect_vllm_run(
            args.nosharing_model,
            prompt_ids_16k,
            kv_cache_dtype="auto",
            query_positions=query_positions,
            max_logprobs=args.max_logprobs,
        )
        deep_ns_bf16 = ns_bf16.pop("_deep_lps")
        payload["nosharing_preview_10kv_bf16"] = ns_bf16
        comparisons["nosharing_10kv_bf16_vs_lastkv_1kv_bf16"] = compare_deep_distributions(
            deep_ns_bf16, deep_lkv_bf16, prompt_ids_16k
        )

    if args.run_fp8_kv:
        print("[3/3] Running LastKV-Qwen4-Preview (1-KV FP8 KV)...", flush=True)
        lkv_fp8 = _collect_vllm_run(
            args.model,
            prompt_ids_16k,
            kv_cache_dtype="fp8",
            query_positions=query_positions,
            max_logprobs=args.max_logprobs,
        )
        deep_lkv_fp8 = lkv_fp8.pop("_deep_lps")
        payload["lastkv_preview_1kv_fp8_kv"] = lkv_fp8
        comparisons["lastkv_1kv_bf16_vs_lastkv_1kv_fp8_kv"] = compare_deep_distributions(
            deep_lkv_bf16, deep_lkv_fp8, prompt_ids_16k
        )

    payload["deep_zone_comparisons"] = comparisons

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    print(f"[DONE] Saved golden boundary trace to {args.out}", flush=True)
    print(json.dumps(comparisons, indent=2), flush=True)


if __name__ == "__main__":
    main()
