#!/usr/bin/env python3
"""Export LastKV GGUF v3 Adapter Metadata + Hardware-Tuned Ollama Modelfile Bundle.

Examples:
    # Generate a 16GB MacBook Air Ollama bundle + verified GGUF v3 metadata sidecar for Qwen3.5-4B
    python scripts/export_ollama_bundle.py --preset qwen3.5-4b --hardware 16gb-mac --out-dir /tmp/ollama_4b

    # Export real adapter weights from a LastKV HuggingFace checkpoint directory
    python scripts/export_ollama_bundle.py --checkpoint-dir /path/to/LastKV-Qwen4-Preview \
        --preset qwen4-35b-a3b --hardware 32gb-mac --out-dir /tmp/ollama_qwen4
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from lastkv.integrations.ollama import (  # noqa: E501, E402
    LastKVGGUFConfig,
    build_ollama_modelfile,
    export_lastkv_gguf,
    export_lastkv_gguf_from_checkpoint,
    inspect_gguf_file,
    recommend_ollama_num_ctx,
)

_PRESET_GGUF_CONFIGS: Dict[str, LastKVGGUFConfig] = {
    "qwen3.5-4b": LastKVGGUFConfig(
        arch="qwen3_5",
        model_name="LastKV-Qwen3.5-4B",
        donor_layer=23,
        consumer_layers=(3, 7, 11, 15, 19, 27, 31),
        chunk_size=2048,
        sink_tokens=256,
        rotary_dim=64,
        dyn_rank=64,
    ),
    "qwen3.5-9b": LastKVGGUFConfig(
        arch="qwen3_5",
        model_name="LastKV-Qwen3.5-9B",
        donor_layer=23,
        consumer_layers=(3, 7, 11, 15, 19, 27, 31),
        chunk_size=2048,
        sink_tokens=256,
        rotary_dim=64,
        dyn_rank=64,
    ),
    "dense-9b": LastKVGGUFConfig(
        arch="qwen3",
        model_name="LastKV-Dense-9B",
        donor_layer=27,
        consumer_layers=tuple(i for i in range(36) if i != 27),
        chunk_size=2048,
        sink_tokens=256,
        rotary_dim=64,
        dyn_rank=0,
    ),
    "qwen4-35b-a3b": LastKVGGUFConfig(
        arch="qwen4",
        model_name="LastKV-Qwen4-Preview",
        donor_layer=27,
        consumer_layers=(3, 7, 11, 15, 19, 23, 31, 35, 39),
        chunk_size=2048,
        sink_tokens=256,
        rotary_dim=64,
        dyn_rank=64,
    ),
}


def _build_identity_demo_tensors(cfg: LastKVGGUFConfig) -> Dict[str, np.ndarray]:
    """Build identity-initialized adapter tensors matching the canonical GGUF naming spec."""
    kv_heads = 2 if cfg.arch == "qwen4" else 4
    head_dim = 256 if cfg.arch in ("qwen4", "qwen3_5") else 128
    half_r = cfg.rotary_dim // 2
    nope_d = head_dim - cfg.rotary_dim
    tensors: Dict[str, np.ndarray] = {}
    for il in cfg.consumer_layers:
        tensors[f"blk.{il}.lastkv.mk_rope_a"] = np.ones((kv_heads, half_r), dtype=np.float16)
        tensors[f"blk.{il}.lastkv.mk_rope_b"] = np.zeros((kv_heads, half_r), dtype=np.float16)
        tensors[f"blk.{il}.lastkv.mk_nope"] = np.broadcast_to(
            np.eye(nope_d, dtype=np.float16), (kv_heads, nope_d, nope_d)
        ).copy()
        tensors[f"blk.{il}.lastkv.mv"] = np.broadcast_to(
            np.eye(head_dim, dtype=np.float16), (kv_heads, head_dim, head_dim)
        ).copy()
    return tensors


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preset", choices=list(_PRESET_GGUF_CONFIGS), default="qwen3.5-4b")
    ap.add_argument(
        "--hardware",
        choices=["16gb-mac", "24gb-mac", "32gb-mac", "64gb-mac", "128gb-mac", "24gb-gpu", "80gb-gpu"],
        default="16gb-mac",
    )
    ap.add_argument("--checkpoint-dir", type=str, default="", help="Optional LastKV HF checkpoint dir")
    ap.add_argument("--dtype", choices=["f16", "f32"], default="f16")
    ap.add_argument("--out-dir", type=str, required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gguf_path = out_dir / "lastkv-adapters.gguf"
    manifest_path = out_dir / "lastkv_gguf_manifest.json"
    modelfile_path = out_dir / "Modelfile"

    if args.checkpoint_dir:
        summary = export_lastkv_gguf_from_checkpoint(
            args.checkpoint_dir, gguf_path, dtype=args.dtype, manifest_path=manifest_path
        )
    else:
        cfg = _PRESET_GGUF_CONFIGS[args.preset]
        tensors = _build_identity_demo_tensors(cfg)
        summary = export_lastkv_gguf(gguf_path, cfg, tensors, dtype=args.dtype, manifest_path=manifest_path)

    # Round-trip verify binary GGUF v3 integrity immediately
    parsed = inspect_gguf_file(gguf_path, load_tensors=False)
    assert parsed["version"] == 3 and parsed["n_tensors"] == summary["tensor_count"]

    spec = recommend_ollama_num_ctx(args.preset, args.hardware)
    modelfile_path.write_text(build_ollama_modelfile(spec), encoding="utf-8")

    print(f"Exported GGUF v3 adapter : {gguf_path} ({summary['file_bytes']} bytes, {summary['tensor_count']} tensors)")
    print(f"Exported manifest        : {manifest_path}")
    print(f"Exported Ollama Modelfile: {modelfile_path} (num_ctx={spec.num_ctx}, kv_cache_type={spec.kv_cache_type})")
    print(f"Next step (with LastKV-enabled llama.cpp / Ollama runner):")
    print(f"  OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE={spec.kv_cache_type} ollama create lastkv-{args.preset} -f {modelfile_path}")


if __name__ == "__main__":
    main()
