#!/usr/bin/env python3
"""Prepare an Apple Silicon `mlx-lm` + LastKV Bundle (4-bit / 8-bit / BF16, `R07`).

Converts a LastKV Hugging Face checkpoint (or preset spec) into an MLX-ready output directory:
  1. Preserves/emits canonical ``lastkv`` topology metadata inside ``mlx_lastkv_config.json``
     (`donor_layer`, `chunk_size`, `sink_tokens`, `prev_chunk_mode`, `rotary_dim`, `consumer_layers`).
  2. Extracts and writes ``lastkv_adapters.safetensors`` (from ``lastkv_alphas.safetensors`` or
     checkpoint shards, or deterministic smoke-test adapters when ``--checkpoint-dir`` is omitted).
  3. Writes ``mlx_convert_command.sh`` with the exact ``mlx_lm.convert -q --q-bits <4|8>``
     invocation plus unified-memory headroom report for 16GB–128GB Apple Silicon Macs.

Usage:
    python scripts/convert_lastkv_to_mlx.py \
        --preset qwen3.5-4b \
        --q-bits 4 \
        --mac-ram-gb 16 \
        --out-dir ./mlx_lastkv_4b_4bit
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
from safetensors.numpy import load_file as st_load_file
from safetensors.numpy import save_file as st_save_file

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lastkv.integrations.mlx.memory_planner import plan_apple_silicon_memory


_PRESETS: Dict[str, Dict[str, Any]] = {
    "qwen3.5-4b": {
        "hf_model_id": "ZefanCai/LastKV-Qwen3.5-4B-Preview",
        "arch": "qwen3_5",
        "num_layers": 32,
        "donor_layer": 23,
        "consumer_layers": [3, 7, 11, 15, 19, 27, 31],
        "chunk_size": 2048,
        "sink_tokens": 256,
        "rotary_dim": 64,
        "head_dim": 256,
        "num_kv_heads": 4,
    },
    "qwen3.5-9b": {
        "hf_model_id": "Qwen/Qwen3.5-9B",
        "arch": "qwen3_5",
        "num_layers": 32,
        "donor_layer": 23,
        "consumer_layers": [3, 7, 11, 15, 19, 27, 31],
        "chunk_size": 2048,
        "sink_tokens": 256,
        "rotary_dim": 64,
        "head_dim": 256,
        "num_kv_heads": 4,
    },
    "dense-9b": {
        "hf_model_id": "Qwen/Qwen3-8B",
        "arch": "qwen3",
        "num_layers": 36,
        "donor_layer": 27,
        "consumer_layers": [i for i in range(36) if i != 27],
        "chunk_size": 2048,
        "sink_tokens": 256,
        "rotary_dim": 128,
        "head_dim": 128,
        "num_kv_heads": 8,
    },
    "qwen4-35b-a3b": {
        "hf_model_id": "ZefanCai/LastKV-Qwen4-Preview",
        "arch": "qwen3_5_moe",
        "num_layers": 40,
        "donor_layer": 27,
        "consumer_layers": [3, 7, 11, 15, 19, 23, 31, 35, 39],
        "chunk_size": 2048,
        "sink_tokens": 256,
        "rotary_dim": 64,
        "head_dim": 256,
        "num_kv_heads": 2,
    },
}


def build_mlx_bundle(
    *,
    preset: str,
    out_dir: str | Path,
    q_bits: int = 4,
    q_group_size: int = 64,
    mac_ram_gb: int = 16,
    kv_precision: str = "fp8",
    checkpoint_dir: str | Path | None = None,
) -> Dict[str, Any]:
    if preset not in _PRESETS:
        raise ValueError(f"Unknown preset '{preset}'. Choose from {sorted(_PRESETS)}")
    if q_bits not in (4, 8, 16):
        raise ValueError(f"q_bits must be 4, 8, or 16, got {q_bits}")

    meta = dict(_PRESETS[preset])
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Extract real LastKV adapter tensors if checkpoint_dir is provided (including lastkv_alphas.safetensors)
    tensors: Dict[str, np.ndarray] = {}
    if checkpoint_dir is not None:
        ckpt_path = Path(checkpoint_dir)
        for sf in sorted(ckpt_path.glob("*.safetensors")):
            for k, v in st_load_file(str(sf)).items():
                if sf.name == "lastkv_alphas.safetensors" or any(
                    tok in k for tok in ("lastkv", "kv_adapter", "mk_rope", "mk_nope", "mv_", "v_scale", "k_gain")
                ):
                    tensors[k] = np.asarray(v, dtype=np.float32)
        cfg_file = ckpt_path / "config.json"
        if cfg_file.exists():
            raw_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
            lcfg = raw_cfg.get("lastkv", {})
            for field in ("donor_layer", "chunk_size", "sink_tokens", "rotary_dim"):
                if field in lcfg:
                    meta[field] = int(lcfg[field])

    if not tensors:
        # Deterministic smoke-test adapter pack (identity init matching LastKV DualSubspaceAdapter)
        for il in meta["consumer_layers"]:
            tensors[f"model.layers.{il}.self_attn.lastkv_adapter.v_scale"] = np.ones((meta["num_kv_heads"],), dtype=np.float32)
            tensors[f"model.layers.{il}.self_attn.lastkv_adapter.k_gain"] = np.ones((meta["head_dim"],), dtype=np.float32)

    adapters_path = out_path / "lastkv_adapters.safetensors"
    st_save_file(tensors, str(adapters_path))

    w_label = {4: "q4", 8: "q8", 16: "bf16"}[q_bits]
    tier_map = {
        16: "16GB MacBook Air",
        24: "24GB MacBook Pro/Air",
        32: "32GB MacBook Pro / Studio",
        64: "64GB Mac Studio",
        128: "128GB Mac Studio",
    }
    mac_tier = tier_map.get(mac_ram_gb, "16GB MacBook Air")
    mem_plan = plan_apple_silicon_memory(
        mac_tier,
        preset,
        weight_quant=w_label,
        kv_quant=kv_precision,
    )

    src_arg = str(checkpoint_dir) if checkpoint_dir else meta["hf_model_id"]
    quant_flags = f"-q --q-bits {q_bits} --q-group-size {q_group_size}" if q_bits in (4, 8) else ""
    convert_cmd = (
        f"python -m mlx_lm.convert --hf-path {src_arg} --mlx-path {out_path / 'mlx_weights'} {quant_flags}".strip()
    )

    bundle_cfg = {
        "format": "mlx_lastkv_v1",
        "preset": preset,
        "source_model": src_arg,
        "quantization": {"bits": q_bits, "group_size": q_group_size},
        "lastkv": {
            "arch": meta["arch"],
            "num_layers": meta["num_layers"],
            "donor_layer": meta["donor_layer"],
            "consumer_layers": meta["consumer_layers"],
            "chunk_size": meta["chunk_size"],
            "sink_tokens": meta["sink_tokens"],
            "prev_chunk_mode": "sliding_1c",
            "rotary_dim": meta["rotary_dim"],
            "adapters_file": adapters_path.name,
            "num_adapter_tensors": len(tensors),
        },
        "apple_silicon_memory_plan": {
            "mac_tier": mem_plan.mac_tier,
            "unified_ram_gb": mem_plan.total_ram_gib,
            "weight_gib": round(mem_plan.weights_gib, 2),
            "kv_budget_gib": round(mem_plan.headroom_for_kv_gib, 2),
            "full_kv_max_ctx": mem_plan.full_kv_max_ctx_tokens,
            "lastkv_max_ctx": mem_plan.lastkv_max_ctx_tokens,
            "kv_256k_full_mib": round(mem_plan.full_kv_256k_kv_mib, 1),
            "kv_256k_lastkv_mib": round(mem_plan.lastkv_256k_kv_mib, 1),
            "cold_resume_io_speedup": round(mem_plan.cold_resume_io_speedup_x, 2),
        },
        "mlx_convert_command": convert_cmd,
    }
    cfg_out = out_path / "mlx_lastkv_config.json"
    cfg_out.write_text(json.dumps(bundle_cfg, indent=2) + "\n", encoding="utf-8")

    sh_out = out_path / "mlx_convert_command.sh"
    sh_out.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "# 1. Convert base model weights with mlx-lm (requires Apple Silicon + `pip install mlx-lm`)\n"
        f"{convert_cmd}\n"
        "# 2. Attach LastKV 1-layer shared cache + rollback-safe consumer window via:\n"
        "#    from lastkv.integrations.mlx import retrofit_mlx_lm_model, LastKVMLXConfig\n"
        f"#    Adapters stored at: {adapters_path.name} ({len(tensors)} tensors)\n",
        encoding="utf-8",
    )
    return bundle_cfg


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare an Apple Silicon mlx-lm + LastKV bundle (4-bit / 8-bit / BF16)")
    ap.add_argument("--preset", type=str, default="qwen3.5-4b", choices=sorted(_PRESETS))
    ap.add_argument("--checkpoint-dir", type=str, default=None, help="Optional local LastKV HF checkpoint directory")
    ap.add_argument("--q-bits", type=int, default=4, choices=[4, 8, 16])
    ap.add_argument("--q-group-size", type=int, default=64)
    ap.add_argument("--mac-ram-gb", type=int, default=16)
    ap.add_argument("--kv-precision", type=str, default="fp8", choices=["bf16", "fp8", "fp8k_int4v"])
    ap.add_argument("--out-dir", type=str, required=True)
    args = ap.parse_args()

    res = build_mlx_bundle(
        preset=args.preset,
        out_dir=args.out_dir,
        q_bits=args.q_bits,
        q_group_size=args.q_group_size,
        mac_ram_gb=args.mac_ram_gb,
        kv_precision=args.kv_precision,
        checkpoint_dir=args.checkpoint_dir,
    )
    print(f"Prepared MLX LastKV bundle in {args.out_dir}")
    print(f"  Adapters  : {res['lastkv']['adapters_file']} ({res['lastkv']['num_adapter_tensors']} tensors)")
    print(f"  Max Ctx   : Full-KV {res['apple_silicon_memory_plan']['full_kv_max_ctx']:,} -> LastKV {res['apple_silicon_memory_plan']['lastkv_max_ctx']:,} tok")
    print(f"  Command   : {res['mlx_convert_command']}")


if __name__ == "__main__":
    main()
