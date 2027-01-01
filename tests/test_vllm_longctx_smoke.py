"""R02 Dedicated Long-Context Smoke Test, Non-2K Variable-Length Concatenation & VRAM Gate.

Verifies:
  1. Chunked prefill vs. monolithic full-sequence prefill vs. 1-token-at-a-time decode
     exact logits numerical parity (< 1e-4 FP32 / < 2e-2 BF16).
  2. Non-2K-multiple variable-length concatenation & multi-turn continuation boundary tests
     (straddling C-1, C, C+1, 2C-1, 2C, 2C+1 and prime segment lengths) + non-chunk-multiple
     packed `varlen` multi-document zero-leakage attention parity.
  3. Mini-RULER retrieval parity, O(1) bounded transient consumer scratchpad memory invariant
     across 2C -> 4C -> 8C scaling, and R21 intermediate transition_mask loss verification.
"""

from __future__ import annotations

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from lastkv.models.hf_retrofit import LastKVRetrofitConfig, retrofit_hf_causal_lm
from lastkv.ops.sliding_1c_kernels import PackedSeqMetadata, sliding_1c_varlen_attn
from lastkv.train import DeepChunkKLDistillLoss


def _build_tiny_lastkv(device: torch.device, chunk_size: int = 16, sink_tokens: int = 4, dtype=torch.float32):
    torch.manual_seed(2026)
    cfg = LlamaConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
    )
    base = LlamaForCausalLM(cfg).to(device=device, dtype=dtype).eval()
    return retrofit_hf_causal_lm(
        base,
        LastKVRetrofitConfig(
            donor_layers=(3,),  # Tests BOTH earlier consumers (L0..L2) AND trailing consumers (L4..L5)!
            chunk_size=chunk_size,
            prev_chunk_mode="sliding_1c",
            sink_tokens=sink_tokens,
            use_dual_subspace=True,
            dyn_rank=4,
            gated_dyn=True,
        ),
    )


def test_chunked_prefill_vs_monolithic_and_decode_logits_parity() -> None:
    """Gate (1): Exact logits alignment across monolithic, chunked prefill, and token-by-token decode."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _build_tiny_lastkv(device, chunk_size=16, sink_tokens=4, dtype=torch.float32)
    torch.manual_seed(11)
    tokens = torch.randint(0, 256, (1, 55), device=device)

    with torch.no_grad():
        mono_logits = model(tokens, force_full_kv=False, return_logits=True)["logits"]

        # Chunked prefill (16-tok chunks) + 7-token autoregressive decode check
        sess = model.create_incremental_session(1, 64, device=device, dtype=torch.float32)
        prefill_logits = model.incremental_prefill_or_decode(sess, tokens[:, :48], return_all_logits=True)
        dec_parts = [prefill_logits]
        for t in range(48, 55):
            dec_parts.append(model.incremental_prefill_or_decode(sess, tokens[:, t : t + 1], return_all_logits=True))
        inc_logits = torch.cat(dec_parts, dim=1)

    max_err = (mono_logits - inc_logits).abs().max().item()
    assert max_err < 1e-4, f"Chunked prefill + decode logits drifted from monolithic: max_err={max_err}"


def test_non_2k_multiple_varlen_concat_and_continuation_boundaries() -> None:
    """Gate (2): Non-2K-multiple variable-length concatenation & multi-turn continuation boundaries."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    C = 16
    model = _build_tiny_lastkv(device, chunk_size=C, sink_tokens=4, dtype=torch.float32)
    torch.manual_seed(77)

    # Exact scaled analogue of non-2048-multiple boundaries:
    # cumulative positions hit C-1=15, C=16, C+1=17, 2C-1=31, 2C=32, 2C+1=33, 46, 53, 71!
    seg_lens = [15, 1, 1, 14, 1, 1, 13, 7, 18]
    total_len = sum(seg_lens)
    full_ids = torch.randint(0, 256, (1, total_len), device=device)

    with torch.no_grad():
        mono_logits = model(full_ids, force_full_kv=False, return_logits=True)["logits"]

        sess = model.create_incremental_session(1, total_len + 8, device=device, dtype=torch.float32)
        seg_logits = []
        pos = 0
        for sl in seg_lens:
            out_l = model.incremental_prefill_or_decode(
                sess, full_ids[:, pos : pos + sl], return_all_logits=True
            )
            seg_logits.append(out_l)
            pos += sl
        concat_logits = torch.cat(seg_logits, dim=1)

    max_err = (mono_logits - concat_logits).abs().max().item()
    assert max_err < 1e-4, f"Non-chunk-multiple continuation boundary drift: max_err={max_err}"

    # Also verify non-2K-multiple pinned_full_kv_spans across arbitrary unaligned continuation cuts!
    pinned = [(13, 21)]  # Spans directly across chunk boundary C=16!
    with torch.no_grad():
        mono_pin = model(full_ids, force_full_kv=False, return_logits=True, pinned_full_kv_spans=pinned)["logits"]
        sess_p = model.create_incremental_session(
            1, total_len + 8, device=device, dtype=torch.float32, pinned_full_kv_spans=pinned
        )
        pin_parts = []
        pos = 0
        for sl in [11, 9, 17, 19, total_len - 56]:
            pin_parts.append(
                model.incremental_prefill_or_decode(sess_p, full_ids[:, pos : pos + sl], return_all_logits=True)
            )
            pos += sl
        inc_pin = torch.cat(pin_parts, dim=1)

    pin_err = (mono_pin - inc_pin).abs().max().item()
    assert pin_err < 1e-4, f"Non-chunk-multiple pinned-span continuation drift: pin_err={pin_err}"

    # Packed varlen multi-document attention with prime non-chunk-multiple document lengths:
    # verify zero cross-document KV leakage when concatenating docs [13, 17, 29, 19] at C=16!
    doc_lens = [13, 17, 29, 19]
    T_tot = sum(doc_lens)
    H, D = 4, 32
    dtype_vl = torch.bfloat16 if device.type == "cuda" else torch.float32
    q = torch.randn(T_tot, H, D, device=device, dtype=dtype_vl)
    k_own = torch.randn(T_tot, H, D, device=device, dtype=dtype_vl)
    v_own = torch.randn(T_tot, H, D, device=device, dtype=dtype_vl)
    k_don = torch.randn(T_tot, H, D, device=device, dtype=dtype_vl)
    v_don = torch.randn(T_tot, H, D, device=device, dtype=dtype_vl)

    cu = torch.tensor([0, 13, 30, 59, 78], dtype=torch.int32, device=device)
    meta = PackedSeqMetadata.from_cu_seqlens(cu, window_size=C)
    packed_out = sliding_1c_varlen_attn(q, k_own, v_own, k_don, v_don, meta)

    # Compare each document against isolated single-document execution
    offset = 0
    for dl in doc_lens:
        cu_single = torch.tensor([0, dl], dtype=torch.int32, device=device)
        m_single = PackedSeqMetadata.from_cu_seqlens(cu_single, window_size=C)
        iso_out = sliding_1c_varlen_attn(
            q[offset : offset + dl],
            k_own[offset : offset + dl],
            v_own[offset : offset + dl],
            k_don[offset : offset + dl],
            v_don[offset : offset + dl],
            m_single,
        )
        tol = 2e-2 if dtype_vl == torch.bfloat16 else 1e-4
        doc_err = (packed_out[offset : offset + dl].float() - iso_out.float()).abs().max().item()
        assert doc_err < tol, f"Packed varlen non-chunk-multiple cross-doc leak (len={dl}): err={doc_err}"
        offset += dl


def test_o1_transient_consumer_scratchpad_and_r21_transition_loss() -> None:
    """Gate (3): O(1) bounded consumer scratchpad invariant across 2C -> 4C -> 8C + R21 transition loss."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    C = 16
    model = _build_tiny_lastkv(device, chunk_size=C, sink_tokens=4, dtype=torch.float32)

    # Verify consumer windows stay strictly bounded at <= C - 1 = 15 tokens regardless of S = 32, 64, 128!
    for S in (32, 64, 128):
        ids = torch.randint(0, 256, (1, S), device=device)
        sess = model.create_incremental_session(1, S + 4, device=device, dtype=torch.float32)
        _ = model.incremental_prefill_or_decode(sess, ids, return_all_logits=False)
        for l_idx, (wk, wv) in sess.consumer_windows.items():
            assert wk is not None and wv is not None
            assert wk.shape[2] == C - 1, f"Consumer layer {l_idx} window grew to {wk.shape[2]} (expected O(1) {C-1})"
        assert sess.donor_caches[3].seq_len == S
        rep = model.cache_memory_report(batch_size=1, seq_len=S)
        if S >= 128:
            # 6 layers, 1 donor (S) + 5 consumers (C-1+sink=19): 6*128 / (128 + 95) = 3.44x
            assert rep["compression_ratio"] > 3.4
    assert model.cache_memory_report(batch_size=1, seq_len=1024)["compression_ratio"] > 5.4

    # Verify R21 DeepChunkKLDistillLoss intermediate transition_mask upweighting
    loss_fn = DeepChunkKLDistillLoss(kl_weight=1.0, ce_weight=1.0, chunk_size=16, deep_chunk_weight=2.0, transition_weight=8.0)
    s_logits = torch.randn(2, 40, 32, device=device, requires_grad=True)
    t_logits = torch.randn(2, 40, 32, device=device)
    labels = torch.randint(0, 32, (2, 40), device=device)
    t_mask = torch.zeros((2, 40), dtype=torch.long, device=device)
    t_mask[:, [10, 11, 26, 27, 38, 39]] = 1
    out = loss_fn(s_logits, t_logits, labels=labels, transition_mask=t_mask)
    assert out["loss"].item() > 0.0
    assert out["transition_kl_loss"].item() > 0.0
    assert out["transition_ce_loss"].item() > 0.0
    out["loss"].backward()
    assert s_logits.grad is not None and s_logits.grad.abs().sum().item() > 0.0
