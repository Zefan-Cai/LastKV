"""Unit tests for universal `lastkv retrofit` CLI topology detection & memory budgeting (R14)."""

from __future__ import annotations

import json
import os
import tempfile

from lastkv.cli import detect_model_topology, estimate_kv_budget, main


def test_detect_topology_hybrid_qwen35_gemma_and_standard_llama() -> None:
    # 1. Qwen3.5-4B Hybrid (24 GDN + 8 Full, partial RoPE 0.25)
    qwen35_cfg = {
        "text_config": {
            "model_type": "qwen3_5_text",
            "num_hidden_layers": 32,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "partial_rotary_factor": 0.25,
            "layer_types": [
                "full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(32)
            ],
        }
    }
    t1 = detect_model_topology(qwen35_cfg)
    assert t1.is_hybrid is True
    assert t1.full_attention_layers == [3, 7, 11, 15, 19, 23, 27, 31]
    assert len(t1.recurrent_or_local_layers) == 24
    assert t1.recommended_donor_layer == 31
    assert t1.rotary_dim == 64
    assert t1.recommended_adapter == "partial_rope_dual_subspace"
    b1 = estimate_kv_budget(t1, chunk_size=2048, sink_tokens=256)
    assert b1["asymptotic_compression_x"] == 8.0

    # 2. Gemma-style Sliding Window + Global every 6 layers
    gemma_cfg = {
        "model_type": "gemma3_text",
        "num_hidden_layers": 24,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 256,
        "sliding_window_pattern": 6,
    }
    t2 = detect_model_topology(gemma_cfg)
    assert t2.is_hybrid is True
    assert t2.full_attention_layers == [5, 11, 17, 23]
    assert t2.recommended_donor_layer == 23

    # 3. Standard Dense Llama-3 8B (32 full layers)
    llama_cfg = {
        "model_type": "llama",
        "num_hidden_layers": 32,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "hidden_size": 4096,
    }
    t3 = detect_model_topology(llama_cfg)
    assert t3.is_hybrid is False
    assert len(t3.full_attention_layers) == 32
    assert t3.recommended_donor_layer == 31
    assert t3.recommended_adapter == "dual_subspace"

    # 4. End-to-end CLI `--inspect --json` on a temp config.json
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "config.json")
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(qwen35_cfg, fh)
        rc = main(["retrofit", "--model", td, "--chunk-size", "2048", "--inspect", "--json"])
        assert rc == 0
