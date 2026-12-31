"""Universal ``lastkv`` CLI (R14): topology auto-detection, memory budgeting & 1-command retrofit.

Usage examples::

    # Inspect any HF model (pure GQA/MHA or Hybrid GDN/Mamba/Sliding + Full Attention)
    lastkv retrofit --model Qwen/Qwen3.5-4B --chunk-size 2048 --inspect

    # Retrofit a local/HF model and export a LastKV checkpoint
    lastkv retrofit --model ./my-model --chunk-size 2048 --out-dir ./my-model-lastkv

    # Run the vLLM V1 overlay patcher or smoke test directly
    lastkv patch-vllm --status
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple


@dataclass
class DetectedTopology:
    """Auto-detected attention layer layout for any Hugging Face Transformer or Hybrid model."""

    model_type: str
    num_hidden_layers: int
    full_attention_layers: List[int]
    recurrent_or_local_layers: List[int]
    recommended_donor_layer: int
    consumer_layers: List[int]
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rotary_dim: int
    is_hybrid: bool
    recommended_adapter: str


def detect_model_topology(config: Dict[str, Any]) -> DetectedTopology:
    """Inspect an HF ``config.json`` dict and identify all global full-attention layers.

    Automatically handles:
      - Standard dense/MoE Transformers (Llama, Qwen2/3, Mistral, DeepSeek, Gemma)
      - Hybrid Linear/GDN + Full Attention models (Qwen3.5, Qwen4, Jamba, Zamba, MiniMax)
      - Hybrid Sliding-Window + Full Attention models (Gemma 2/3, Command-A, GPT-OSS)
    """
    tc = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    model_type = str(tc.get("model_type") or config.get("model_type") or "unknown")
    n_layers = int(tc.get("num_hidden_layers", 32))
    n_q = int(tc.get("num_attention_heads", 32))
    n_kv = int(tc.get("num_key_value_heads", n_q))
    hidden = int(tc.get("hidden_size", 4096))
    head_dim = int(tc.get("head_dim") or (hidden // max(1, n_q)))

    # Partial RoPE detection
    rope_params = tc.get("rope_parameters") or {}
    partial_rot = float(
        tc.get("partial_rotary_factor", rope_params.get("partial_rotary_factor", 1.0))
    )
    rotary_dim = int(round(head_dim * partial_rot))

    # 1. Explicit `layer_types` list (Qwen3.5 / Gemma / Qwen4)
    layer_types = tc.get("layer_types")
    full_layers: List[int] = []
    other_layers: List[int] = []

    if isinstance(layer_types, list) and len(layer_types) == n_layers:
        for i, lt in enumerate(layer_types):
            lts = str(lt).lower()
            if "full" in lts or lts in ("attention", "global_attention", "self_attention"):
                full_layers.append(i)
            else:
                other_layers.append(i)
    elif "full_attention_interval" in tc and int(tc["full_attention_interval"]) > 1:
        iv = int(tc["full_attention_interval"])
        for i in range(n_layers):
            if (i + 1) % iv == 0:
                full_layers.append(i)
            else:
                other_layers.append(i)
    elif "sliding_window_pattern" in tc and int(tc["sliding_window_pattern"]) > 1:
        iv = int(tc["sliding_window_pattern"])
        for i in range(n_layers):
            if (i + 1) % iv == 0:
                full_layers.append(i)
            else:
                other_layers.append(i)
    elif tc.get("use_sliding_window") and isinstance(tc.get("max_window_layers"), int):
        # e.g., Qwen2-style sliding window on upper layers
        mwl = int(tc["max_window_layers"])
        for i in range(n_layers):
            if i < mwl:
                full_layers.append(i)
            else:
                other_layers.append(i)
    else:
        full_layers = list(range(n_layers))

    if not full_layers:
        full_layers = [n_layers - 1]

    donor = full_layers[-1]
    consumers = [l for l in full_layers if l != donor]
    is_hybrid = len(other_layers) > 0
    adapter_kind = "partial_rope_dual_subspace" if rotary_dim < head_dim else "dual_subspace"

    return DetectedTopology(
        model_type=model_type,
        num_hidden_layers=n_layers,
        full_attention_layers=full_layers,
        recurrent_or_local_layers=other_layers,
        recommended_donor_layer=donor,
        consumer_layers=consumers,
        num_attention_heads=n_q,
        num_key_value_heads=n_kv,
        head_dim=head_dim,
        rotary_dim=rotary_dim,
        is_hybrid=is_hybrid,
        recommended_adapter=adapter_kind,
    )


def estimate_kv_budget(
    topo: DetectedTopology,
    *,
    chunk_size: int = 2048,
    sink_tokens: int = 256,
    dtype_bytes: int = 2,
    horizons: Sequence[int] = (32768, 131072, 262144, 1048576),
) -> Dict[str, Any]:
    """Compute exact per-token and horizon KV memory footprints for Full-KV vs LastKV."""
    n_full = len(topo.full_attention_layers)
    n_cons = len(topo.consumer_layers)
    per_tok_layer_bytes = 2 * topo.num_key_value_heads * topo.head_dim * dtype_bytes
    full_b_per_tok = n_full * per_tok_layer_bytes
    lastkv_b_per_tok = per_tok_layer_bytes
    cons_win = chunk_size - 1 + sink_tokens
    fixed_win_bytes = n_cons * cons_win * per_tok_layer_bytes

    rows = []
    for s in horizons:
        full_mib = (s * full_b_per_tok) / (1024**2)
        lkv_mib = (s * lastkv_b_per_tok + min(s, cons_win) * n_cons * per_tok_layer_bytes) / (1024**2)
        rows.append(
            {
                "context_tokens": int(s),
                "fullkv_mib": round(full_mib, 2),
                "lastkv_mib": round(lkv_mib, 2),
                "compression_x": round(full_mib / max(lkv_mib, 1e-6), 2),
            }
        )
    return {
        "fullkv_bytes_per_token": full_b_per_tok,
        "lastkv_asymptotic_bytes_per_token": lastkv_b_per_tok,
        "asymptotic_compression_x": round(float(n_full), 2),
        "consumer_window_fixed_mib": round(fixed_win_bytes / (1024**2), 2),
        "horizons": rows,
    }


def _load_config_dict(model_ref: str) -> Dict[str, Any]:
    local_cfg = os.path.join(model_ref, "config.json")
    if os.path.isfile(local_cfg):
        with open(local_cfg, "r", encoding="utf-8") as fh:
            return json.load(fh)
    if os.path.isfile(model_ref) and model_ref.endswith(".json"):
        with open(model_ref, "r", encoding="utf-8") as fh:
            return json.load(fh)
    from huggingface_hub import hf_hub_download

    cfg_path = hf_hub_download(model_ref, "config.json")
    with open(cfg_path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def cmd_retrofit(args: argparse.Namespace) -> int:
    cfg = _load_config_dict(args.model)
    topo = detect_model_topology(cfg)
    budget = estimate_kv_budget(
        topo,
        chunk_size=args.chunk_size,
        sink_tokens=args.sink_tokens,
        dtype_bytes=args.dtype_bytes,
    )
    donor = args.donor_layer if args.donor_layer is not None else topo.recommended_donor_layer

    report = {
        "model": args.model,
        "topology": asdict(topo),
        "selected_donor_layer": donor,
        "chunk_size": args.chunk_size,
        "sink_tokens": args.sink_tokens,
        "kv_budget": budget,
    }

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"=== LastKV Auto-Retrofit Topology: {args.model} ===")
        print(f"  model_type            : {topo.model_type} ({'Hybrid' if topo.is_hybrid else 'Standard Transformer'})")
        print(f"  total layers          : {topo.num_hidden_layers}")
        print(f"  full-attention layers : {topo.full_attention_layers} ({len(topo.full_attention_layers)}L -> 1L)")
        if topo.recurrent_or_local_layers:
            print(f"  recurrent/local layers: {len(topo.recurrent_or_local_layers)} (preserved untouched)")
        print(f"  selected donor layer  : L{donor}")
        print(f"  recommended adapter   : {topo.recommended_adapter} (head_dim={topo.head_dim}, rotary_dim={topo.rotary_dim})")
        print(f"  KV bytes/token (BF16) : {budget['fullkv_bytes_per_token']} B -> {budget['lastkv_asymptotic_bytes_per_token']} B ({budget['asymptotic_compression_x']:.1f}x asymptotic)")
        print(f"  consumer window fixed : {budget['consumer_window_fixed_mib']:.2f} MiB/seq (C={args.chunk_size}, sink={args.sink_tokens})")
        for row in budget["horizons"]:
            print(
                f"    @ {row['context_tokens']:>7d} tok: "
                f"Full-KV={row['fullkv_mib']:>8.1f} MiB -> LastKV={row['lastkv_mib']:>7.1f} MiB "
                f"({row['compression_x']:.2f}x)"
            )

    if args.inspect:
        return 0

    if not args.out_dir:
        print("\nPass --inspect for dry-run topology report, or --out-dir <path> to initialize/export a LastKV wrapper.")
        return 0

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.bfloat16 if args.dtype_bytes == 2 else torch.float32
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    tok = AutoTokenizer.from_pretrained(args.model)

    if "qwen3_5" in topo.model_type.lower():
        from transformers import Qwen3_5ForConditionalGeneration
        from lastkv.models.qwen3_5 import LastKVQwen3_5Config, retrofit_qwen3_5

        base = Qwen3_5ForConditionalGeneration.from_pretrained(args.model, dtype=dtype).to(device)
        wrapped = retrofit_qwen3_5(
            base,
            LastKVQwen3_5Config(
                donor_layers=(donor,),
                chunk_size=args.chunk_size,
                sink_tokens=args.sink_tokens,
                dyn_rank=args.dyn_rank,
                gated_dyn=True,
            ),
        )
    else:
        from lastkv.models.hf_retrofit import LastKVRetrofitConfig, retrofit_hf_causal_lm

        base = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device)
        wrapped = retrofit_hf_causal_lm(
            base,
            LastKVRetrofitConfig(
                donor_layers=(donor,),
                chunk_size=args.chunk_size,
                sink_tokens=args.sink_tokens,
                use_dual_subspace=True,
                dyn_rank=args.dyn_rank,
                gated_dyn=True,
            ),
        )

    wrapped.export_lastkv_checkpoint(args.out_dir, tokenizer=tok)
    print(f"Exported initialized LastKV checkpoint to: {args.out_dir}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="lastkv", description="LastKV unified CLI (retrofit, inspect, vLLM tools)")
    sub = ap.add_subparsers(dest="command", required=True)

    p_ret = sub.add_parser("retrofit", help="Auto-detect global attention layers and retrofit any HF model")
    p_ret.add_argument("--model", type=str, required=True, help="HF model ID, local model dir, or config.json path")
    p_ret.add_argument("--chunk-size", type=int, default=2048)
    p_ret.add_argument("--sink-tokens", type=int, default=256)
    p_ret.add_argument("--donor-layer", type=int, default=None, help="Override auto-detected terminal global layer")
    p_ret.add_argument("--dyn-rank", type=int, default=64)
    p_ret.add_argument("--dtype-bytes", type=int, default=2, choices=(1, 2, 4))
    p_ret.add_argument("--inspect", action="store_true", help="Inspect topology & KV memory savings without loading weights")
    p_ret.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    p_ret.add_argument("--out-dir", type=str, default="", help="Export retrofitted checkpoint to this directory")
    p_ret.add_argument("--cpu", action="store_true")
    p_ret.set_defaults(func=cmd_retrofit)

    p_vllm = sub.add_parser("patch-vllm", help="Delegate to lastkv.integrations.vllm.cli")
    p_vllm.add_argument("vllm_args", nargs=argparse.REMAINDER)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.command == "patch-vllm":
        from lastkv.integrations.vllm.cli import main as vllm_main

        return int(vllm_main(args.vllm_args) or 0)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
