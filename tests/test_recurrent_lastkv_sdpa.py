"""Regression tests for `RecurrentLastKVForCausalLM._supports_sdpa = True` on CPU SDPA."""

from __future__ import annotations

import torch

from lastkv.models.llm_base import (
    RecurrentLastKVConfig,
    RecurrentLastKVForCausalLM,
    RecurrentLastKVModel,
    RecurrentLastKVPreTrainedModel,
)


def test_recurrent_lastkv_cpu_sdpa_support():
    assert RecurrentLastKVPreTrainedModel._supports_sdpa is True
    assert RecurrentLastKVModel._supports_sdpa is True
    assert RecurrentLastKVForCausalLM._supports_sdpa is True

    cfg = RecurrentLastKVConfig(
        hidden_size=64,
        num_hidden_layers=3,
        num_heads=4,
        num_kv_heads=2,
        chunk_size=8,
        max_position_embeddings=64,
        vocab_size=128,
        prev_chunk_mode="sliding_1c",
        attn_implementation="sdpa",
    )
    model = RecurrentLastKVForCausalLM(cfg).eval()
    # Multi-chunk forward (> 2 * chunk_size) on CPU with SDPA
    input_ids = torch.randint(0, cfg.vocab_size, (1, 24), dtype=torch.long)
    with torch.no_grad():
        out = model(input_ids=input_ids, use_cache=False)
    assert out.logits.shape == (1, 24, cfg.vocab_size)
    assert torch.isfinite(out.logits).all()
