"""LastKV: Unified 1-Layer KV Cache Sharing for 3D, Video Generation, and LLMs/VLMs.

Core architecture:
  - ``lastkv.config``: Unified cross-modality ``LastKVConfig``
  - ``lastkv.nn``: Shared inference & training adapter/gate modules (identical state_dict keys)
  - ``lastkv.cache``: Zero-copy ``StaticLastKVCache``, ``AKVWorkspace``, HF cache, and differentiable ``CacheAppend``
  - ``lastkv.ops``: Unified Online-Softmax LSE Merge, RoPE+Gain fusion, multi-zone FA, varlen, and paged kernels
  - ``lastkv.models``: 3D NVS, Video H3-33B, From-Scratch Recurrent LLM, Universal HF Post-Train Retrofit, and Qwen4 Post-Train
  - ``lastkv.integrations.vllm``: Opt-in vLLM V1 plugin for 1M-context ``LastKV-Qwen4-Preview`` serving
  - ``lastkv.train``: Training autograd kernels, gate annealing, deep-chunk KL distillation, and OPD-RL losses
"""

from lastkv.config import LastKVConfig

__version__ = "0.3.0"

__all__ = [
    "__version__",
    "LastKVConfig",
]
