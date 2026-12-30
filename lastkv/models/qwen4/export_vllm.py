"""Clean vLLM-compatible checkpoint exporter for post-trained ``LastKV-Qwen4-Preview`` checkpoints.

Writes only modified weight shards, symlinks untouched base shards, saves LastKV adapter
parameters to ``lastkv_alphas.safetensors``, and stamps portable **relative** ``lastkv_*``
metadata into ``config.json`` (no host-specific absolute paths).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from typing import Any, Dict, Optional

import torch
from safetensors.torch import load_file, save_file


def export_qwen4_lastkv_checkpoint(
    base_model_dir: str,
    delta_pt_path: str,
    out_dir: str,
    *,
    prev_chunk_mode: Optional[str] = None,
) -> Dict[str, Any]:
    """Export a post-trained Qwen4 LastKV delta checkpoint into a portable vLLM-serving directory."""
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    ckpt = torch.load(delta_pt_path, map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"]
    lastkv_cfg = ckpt.get("lastkv_cfg", {})
    donors = ckpt["donor_layers"]
    c2d = ckpt["consumer_to_donor"]

    idx_path = os.path.join(base_model_dir, "model.safetensors.index.json")
    with open(idx_path, "r", encoding="utf-8") as fh:
        weight_map = json.load(fh)["weight_map"]

    shard_updates: Dict[str, Dict[str, torch.Tensor]] = defaultdict(dict)
    alpha_tensors: Dict[str, torch.Tensor] = {}
    unmapped = []

    for k, v in sd.items():
        if k.startswith("blend_params."):
            alpha_tensors[k] = v.float().contiguous()
            continue
        hf_k = k[len("model.") :] if k.startswith("model.") else k
        if hf_k in weight_map:
            shard_updates[weight_map[hf_k]][hf_k] = v.to(torch.bfloat16).contiguous()
        else:
            unmapped.append((k, hf_k))

    if unmapped:
        raise RuntimeError(f"Unmapped checkpoint keys ({len(unmapped)}): {unmapped[:10]}")

    skip_copy = set(shard_updates.keys()) | {"config.json", "lastkv_alphas.safetensors"}
    for fn in sorted(os.listdir(base_model_dir)):
        if fn in skip_copy:
            continue
        src = os.path.realpath(os.path.join(base_model_dir, fn))
        dst = os.path.join(out_dir, fn)
        if os.path.lexists(dst):
            os.remove(dst)
        os.symlink(src, dst)

    for shard_name, updates in shard_updates.items():
        base_sd = load_file(os.path.join(base_model_dir, shard_name), device="cpu")
        base_sd.update(updates)
        save_file(base_sd, os.path.join(out_dir, shard_name))

    alphas_path = os.path.join(out_dir, "lastkv_alphas.safetensors")
    if alpha_tensors:
        save_file(alpha_tensors, alphas_path)

    with open(os.path.join(base_model_dir, "config.json"), "r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    text_cfg = cfg.get("text_config", cfg)
    eff_mode = prev_chunk_mode or lastkv_cfg.get("prev_chunk_mode", "sliding_1c")
    text_cfg.update(
        {
            "lastkv_chunk_size": int(lastkv_cfg.get("chunk_size", 2048)),
            "lastkv_kv_policy": str(lastkv_cfg.get("kv_policy", "custom")),
            "lastkv_donor_layers": [int(x) for x in donors],
            "lastkv_consumer_to_donor": {str(k): int(v) for k, v in c2d.items()},
            "lastkv_prev_chunk_mode": str(eff_mode),
            "lastkv_use_prev_chunk_blend": bool(eff_mode != "sliding_1c"),
            "lastkv_keep_own_indexer": bool(lastkv_cfg.get("keep_own_indexer", True)),
            "lastkv_sink_tokens": int(lastkv_cfg.get("sink_tokens", 0)),
            "lastkv_use_cross_head_dual_donor": bool(lastkv_cfg.get("use_cross_head_dual_donor", True)),
            "lastkv_use_dyn_adapter": bool(lastkv_cfg.get("use_dyn_adapter", True)),
            "lastkv_dyn_rank": int(lastkv_cfg.get("dyn_rank", 128)),
            "lastkv_use_kv_adapter": bool(lastkv_cfg.get("use_kv_adapter", True)),
            "lastkv_alphas_path": "lastkv_alphas.safetensors",
        }
    )
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=2)

    return {
        "out_dir": out_dir,
        "updated_shards": len(shard_updates),
        "updated_tensors": sum(len(v) for v in shard_updates.values()),
        "alpha_tensors": len(alpha_tensors),
        "elapsed_s": round(time.time() - t0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Export post-trained Qwen4 LastKV delta checkpoint for vLLM serving.")
    ap.add_argument("--base-model-dir", required=True, help="Base Qwen4 model directory.")
    ap.add_argument("--delta-pt", required=True, help="Trained LastKV delta checkpoint (.pt).")
    ap.add_argument("--out-dir", required=True, help="Output directory for exported checkpoint.")
    ap.add_argument("--prev-chunk-mode", default=None, choices=["blend", "sliding_1c", "sliding_1c_blend_1c"])
    args = ap.parse_args()
    res = export_qwen4_lastkv_checkpoint(
        args.base_model_dir,
        args.delta_pt,
        args.out_dir,
        prev_chunk_mode=args.prev_chunk_mode,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
