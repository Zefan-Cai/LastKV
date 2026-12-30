"""Opt-in vLLM V1 serving plugin for Qwen4 / ``LastKV-Qwen4-Preview`` LLMs & VLMs.

Serves:
  - ``LastKV-Qwen4-Preview`` / ``Qwen4-35B-A3B`` (TRUE 1-KV ``[L27]`` sparse QSA + 3-mode
    ``blend`` / ``sliding_1c`` / ``sliding_1c_blend_1c`` + RoPE-equivariant ``(M_k, M_v)``)

Apply or revert cleanly via CLI::

    lastkv-patch-vllm --apply
    lastkv-patch-vllm --status
    lastkv-patch-vllm --revert
"""

from lastkv.integrations.vllm.cli import (
    OVERLAY_VERSION,
    apply_vllm_patch,
    get_overlay_dir,
    list_overlay_files,
    revert_vllm_patch,
    vllm_patch_status,
)

__all__ = [
    "OVERLAY_VERSION",
    "get_overlay_dir",
    "list_overlay_files",
    "apply_vllm_patch",
    "revert_vllm_patch",
    "vllm_patch_status",
]
