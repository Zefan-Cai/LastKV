"""Hardware-Tuned Ollama Modelfile Generator & `num_ctx` Auto-Tuner for LastKV."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

from lastkv.integrations.mlx.memory_planner import plan_apple_silicon_memory

HARDWARE_PROFILES: Dict[str, Dict[str, object]] = {
    "16gb-mac": {"mac_tier": "16GB MacBook Air", "default_quant": "q4", "kv_quant": "fp8", "gguf_quant_tag": "Q4_K_M"},
    "24gb-mac": {"mac_tier": "24GB MacBook Pro/Air", "default_quant": "q4", "kv_quant": "bf16", "gguf_quant_tag": "Q4_K_M"},
    "32gb-mac": {"mac_tier": "32GB MacBook Pro / Studio", "default_quant": "q4", "kv_quant": "fp8", "gguf_quant_tag": "Q4_K_M"},
    "64gb-mac": {"mac_tier": "64GB Mac Studio", "default_quant": "q8", "kv_quant": "bf16", "gguf_quant_tag": "Q8_0"},
    "128gb-mac": {"mac_tier": "128GB Mac Studio", "default_quant": "bf16", "kv_quant": "bf16", "gguf_quant_tag": "BF16"},
    "24gb-gpu": {"mac_tier": "24GB MacBook Pro/Air", "default_quant": "q4", "kv_quant": "fp8", "gguf_quant_tag": "Q4_K_M"},
    "80gb-gpu": {"mac_tier": "64GB Mac Studio", "default_quant": "q8", "kv_quant": "bf16", "gguf_quant_tag": "Q8_0"},
}


@dataclass(frozen=True)
class OllamaBundleSpec:
    model_key: str
    hardware: str
    base_gguf: str
    adapter_gguf: Optional[str]
    num_ctx: int
    num_batch: int
    temperature: float
    top_p: float
    kv_cache_type: str
    notes: str


def recommend_ollama_num_ctx(
    model_key: str,
    hardware: str = "16gb-mac",
    *,
    max_cap: int = 262_144,
) -> OllamaBundleSpec:
    """Compute a safe, swap-free Ollama ``num_ctx`` recommendation using LastKV memory bounds."""
    if hardware not in HARDWARE_PROFILES:
        raise ValueError(f"Unknown hardware={hardware!r}; choices={list(HARDWARE_PROFILES)}")
    hp = HARDWARE_PROFILES[hardware]
    plan = plan_apple_silicon_memory(
        str(hp["mac_tier"]),
        model_key,
        weight_quant=str(hp["default_quant"]),
        kv_quant=str(hp["kv_quant"]),
    )
    if not plan.fits_model:
        raise ValueError(
            f"Model {model_key!r} ({hp['gguf_quant_tag']}) does not fit comfortably in {hardware!r} "
            f"(weights={plan.weights_gib} GiB + OS/fixed reserve exceeds {plan.total_ram_gib} GiB)."
        )
    # Round down to power-of-two / 32K friendly step and cap safely for responsive local TTFT
    safe_raw = int(plan.lastkv_max_ctx_tokens * 0.85)
    safe_ctx = max(8192, min(max_cap, (safe_raw // 8192) * 8192))
    kv_type = "q8_0" if hp["kv_quant"] == "fp8" else "f16"
    qtag = str(hp["gguf_quant_tag"])
    return OllamaBundleSpec(
        model_key=model_key,
        hardware=hardware,
        base_gguf=f"./{model_key}-lastkv-{qtag.lower()}.gguf",
        adapter_gguf="./lastkv-adapters.gguf",
        num_ctx=safe_ctx,
        num_batch=2048,
        temperature=0.6,
        top_p=0.95,
        kv_cache_type=kv_type,
        notes=(
            f"Hardware={hardware} ({plan.total_ram_gib:.0f} GiB unified/VRAM, {plan.headroom_for_kv_gib:.2f} GiB KV headroom). "
            f"LastKV expands max context from {plan.full_kv_max_ctx_tokens // 1024}K (Full-KV) -> "
            f"{plan.lastkv_max_ctx_tokens // 1024}K ({plan.kv_compression_x:.0f}x global KV reduction)."
        ),
    )


def build_ollama_modelfile(
    spec: OllamaBundleSpec,
    *,
    embed_adapter_in_base: bool = False,
) -> str:
    """Render a clean Ollama ``Modelfile`` configured for LastKV long-context serving."""
    lines = [
        f"# Auto-generated LastKV Ollama Modelfile ({spec.model_key} @ {spec.hardware})",
        f"# {spec.notes}",
        f"# Recommended environment: OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE={spec.kv_cache_type}",
        f"FROM {spec.base_gguf}",
    ]
    if spec.adapter_gguf and not embed_adapter_in_base:
        lines.append(f"ADAPTER {spec.adapter_gguf}")
    lines.extend(
        [
            "",
            f"PARAMETER num_ctx {spec.num_ctx}",
            f"PARAMETER num_batch {spec.num_batch}",
            f"PARAMETER temperature {spec.temperature}",
            f"PARAMETER top_p {spec.top_p}",
            'PARAMETER stop "<|im_end|>"',
            'PARAMETER stop "<|endoftext|>"',
            "",
            'TEMPLATE """{{- if .System }}<|im_start|>system\n{{ .System }}<|im_end|>\n{{- end }}',
            '{{- range .Messages }}<|im_start|>{{ .Role }}\n{{ .Content }}<|im_end|>\n{{- end }}<|im_start|>assistant\n"""',
            "",
        ]
    )
    return "\n".join(lines)
