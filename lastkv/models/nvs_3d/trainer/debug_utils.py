"""Local-only activation telemetry helpers for ``lastkv/models/nvs_3d/trainer``."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Tuple

import torch

log_status = False


@torch.no_grad()
def sketch_tensor(tensor: torch.Tensor) -> Dict[str, float]:
    """Return lightweight summary statistics for an activation tensor."""
    t = tensor.detach().float()
    return {
        "mean": float(t.mean().item()),
        "std": float(t.std().item()),
        "max_abs": float(t.abs().max().item()),
    }


def log_op2block2info(op2block2info: Any, exp_name: str, step: int) -> Tuple[Dict[str, float], str]:
    """Persist optional activation telemetry JSON under ``$OUT_ROOT``."""
    out_root = os.environ.get("OUT_ROOT", "./outputs")
    local_dir = os.path.join(out_root, exp_name, f"activations_step{step:08d}")
    os.makedirs(local_dir, exist_ok=True)
    summary_path = os.path.join(local_dir, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(op2block2info, f, default=str)
    return {}, summary_path
