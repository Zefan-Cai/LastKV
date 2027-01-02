"""Ollama & GGUF v3 Integration for LastKV (`llama.cpp` / Ollama / 16GB–128GB Macs).

Provides:
  - ``export_lastkv_gguf`` & ``inspect_gguf_file``: Pure-Python GGUF v3 writer & round-trip verifier
    emitting canonical ``<arch>.lastkv.*`` metadata keys and ``blk.<il>.lastkv.*`` adapter tensors.
  - ``build_ollama_modelfile`` & ``recommend_ollama_num_ctx``: Hardware-aware Ollama ``Modelfile``
    generator tuned for 16GB–128GB Apple Silicon Macs and 24GB–80GB GPUs.
"""

from lastkv.integrations.ollama.gguf_export import (
    GGUF_MAGIC,
    GGUF_VERSION,
    GGUFTensorSummary,
    LastKVGGUFConfig,
    export_lastkv_gguf,
    export_lastkv_gguf_from_checkpoint,
    inspect_gguf_file,
)
from lastkv.integrations.ollama.modelfile import (
    HARDWARE_PROFILES,
    OllamaBundleSpec,
    build_ollama_modelfile,
    recommend_ollama_num_ctx,
)

__all__ = [
    "GGUF_MAGIC",
    "GGUF_VERSION",
    "GGUFTensorSummary",
    "HARDWARE_PROFILES",
    "LastKVGGUFConfig",
    "OllamaBundleSpec",
    "build_ollama_modelfile",
    "export_lastkv_gguf",
    "export_lastkv_gguf_from_checkpoint",
    "inspect_gguf_file",
    "recommend_ollama_num_ctx",
]
