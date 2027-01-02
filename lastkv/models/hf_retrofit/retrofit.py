"""Universal HuggingFace CausalLM ``N -> 1L`` LastKV Retrofit (Post-Training & Inference).

Converts any standard GQA HuggingFace CausalLM (e.g., Llama, Qwen2, Qwen3, Mistral) into a
1-layer (or K-layer) LastKV model in one call without copying backbone weights:
  - **Modes**: ``"sliding_1c"`` (shift-invariant 1C own + far donor), ``"blend"`` (chunk-aligned
    ``t-1`` blend + far donor), and ``"sliding_1c_blend_1c"`` (1C own + 1C blend + far donor).
  - **Split-DAG Execution**: layers ``0 .. max_donor`` run chunk-streaming to populate shared
    donor KV without future leakage; trailing consumer layers ``max_donor+1 .. L-1`` run
    full-sequence Layer-Major via ``sliding_1c_fullseq_attn``.
  - **Zero-Extra-VRAM Self-Distillation**: pass ``force_full_kv=True`` on the exact same model
    instance to extract Full-KV teacher logits/hidden states for ``DeepChunkKLDistillLoss`` or
    ``same_weight_fullkv_to_lastkv_opd_rl_step``.
  - **Real ``1-KV`` Inference**: ``prefill_and_generate`` allocates full-horizon ``StaticLastKVCache``
    strictly on donor layer(s) and bounded local windows on consumer layers.
  - **Export**: ``export_lastkv_checkpoint`` writes weights, ``lastkv_alphas.safetensors``, and
    relative ``lastkv_*`` config metadata.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from lastkv.cache.static_cache import StaticLastKVCache
from lastkv.models.hf_retrofit.pinned_spans import (
    SpansInput,
    normalize_batch_pinned_spans,
    pinned_spans_to_mask,
)
from lastkv.nn.adapters import DualSubspaceAdapter
from lastkv.nn.gates import ChunkBlendGate
from lastkv.ops.lse_merge import merge_lse_2way
from lastkv.ops.multi_zone_attn import sdpa_with_lse
from lastkv.ops.sliding_1c_kernels import chunked_linear_ce_and_logprobs, sliding_1c_fullseq_attn


VALID_RETROFIT_MODES = ("sliding_1c", "blend", "sliding_1c_blend_1c")


@dataclass
class LastKVRetrofitConfig:
    """Configuration for retrofitting a pretrained HuggingFace CausalLM to LastKV."""

    donor_layers: Tuple[int, ...] = ()
    chunk_size: int = 1024
    prev_chunk_mode: str = "sliding_1c"
    sink_tokens: int = 0
    use_dual_subspace: bool = True
    cross_head: bool = False
    dyn_rank: int = 0
    gated_dyn: bool = False
    execution_mode: str = "auto"  # "auto" (Split-DAG) | "chunk_major"
    freeze_backbone_mlp: bool = False
    ce_chunk_tokens: int = 2048

    def __post_init__(self) -> None:
        if self.prev_chunk_mode not in VALID_RETROFIT_MODES:
            raise ValueError(
                f"prev_chunk_mode must be one of {VALID_RETROFIT_MODES}, got {self.prev_chunk_mode!r}"
            )
        if self.chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {self.chunk_size}")
        self.donor_layers = tuple(sorted(set(int(i) for i in self.donor_layers)))


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    d2 = x.shape[-1] // 2
    return torch.cat((-x[..., d2:], x[..., :d2]), dim=-1)


def _apply_rope_bhsd(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    # cos, sin: [B, S, D] -> [B, 1, S, D]
    c = cos.unsqueeze(1).to(q.dtype)
    s = sin.unsqueeze(1).to(q.dtype)
    return (q * c) + (_rotate_half(q) * s), (k * c) + (_rotate_half(k) * s)


def _compute_rotary_cos_sin(
    rotary_emb: Optional[nn.Module],
    hidden_states: torch.Tensor,
    position_ids: torch.Tensor,
    head_dim: int,
    rope_theta: float = 10000.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if rotary_emb is not None:
        try:
            out = rotary_emb(hidden_states, position_ids)
            if isinstance(out, tuple) and len(out) == 2:
                return out[0], out[1]
        except Exception:
            pass
    inv_freq = 1.0 / (
        float(rope_theta)
        ** (torch.arange(0, head_dim, 2, device=hidden_states.device, dtype=torch.float32) / head_dim)
    )
    freqs = torch.einsum("bs,d->bsd", position_ids.float(), inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(hidden_states.dtype), emb.sin().to(hidden_states.dtype)


def _project_layer_qkv(
    attn: nn.Module,
    hidden_states: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, S, _ = hidden_states.shape
    q = attn.q_proj(hidden_states).view(B, S, num_q_heads, head_dim)
    k = attn.k_proj(hidden_states).view(B, S, num_kv_heads, head_dim)
    v = attn.v_proj(hidden_states).view(B, S, num_kv_heads, head_dim)
    if getattr(attn, "q_norm", None) is not None:
        q = attn.q_norm(q)
    if getattr(attn, "k_norm", None) is not None:
        k = attn.k_norm(k)
    q = q.transpose(1, 2)  # [B, Hq, S, D]
    k = k.transpose(1, 2)  # [B, Hkv, S, D]
    v = v.transpose(1, 2)  # [B, Hkv, S, D]
    q, k = _apply_rope_bhsd(q, k, cos, sin)
    return q, k, v


def _sdpa_causal_with_prefix(
    q: torch.Tensor,
    k_hist: Optional[torch.Tensor],
    v_hist: Optional[torch.Tensor],
    k_curr: torch.Tensor,
    v_curr: torch.Tensor,
) -> torch.Tensor:
    B, Hq, Sq, D = q.shape
    Hkv = k_curr.shape[1]
    groups = Hq // Hkv
    if k_hist is not None and k_hist.shape[2] > 0:
        k_all = torch.cat([k_hist, k_curr], dim=2)
        v_all = torch.cat([v_hist, v_curr], dim=2)
        s_hist = k_hist.shape[2]
    else:
        k_all, v_all = k_curr, v_curr
        s_hist = 0
    if groups > 1:
        k_all = k_all.repeat_interleave(groups, dim=1)
        v_all = v_all.repeat_interleave(groups, dim=1)
    Sk = k_all.shape[2]
    if Sq == 1:
        return F.scaled_dot_product_attention(q, k_all, v_all, is_causal=False)
    q_idx = torch.arange(Sq, device=q.device).unsqueeze(1) + s_hist
    k_idx = torch.arange(Sk, device=q.device).unsqueeze(0)
    mask = k_idx <= q_idx
    return F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=mask)


def _dual_zone_causal_attn(
    q_bhsd: torch.Tensor,
    k_own: torch.Tensor,
    v_own: torch.Tensor,
    k_donor: Optional[torch.Tensor],
    v_donor: Optional[torch.Tensor],
    *,
    adapter: Optional[DualSubspaceAdapter] = None,
    own_mask: Optional[torch.Tensor] = None,
    donor_mask: Optional[torch.Tensor] = None,
    is_causal_own: bool = True,
) -> torch.Tensor:
    """Exact 2-zone online-softmax LSE merge combining Own KV and DualSubspace-adapted Donor KV."""
    o_own, lse_own = sdpa_with_lse(
        q_bhsd, k_own, v_own, attn_mask=own_mask, is_causal=(is_causal_own and own_mask is None)
    )
    if k_donor is None or v_donor is None or k_donor.shape[2] == 0:
        return o_own
    q_past = adapter.project_query(q_bhsd) if adapter is not None else q_bhsd
    o_don, lse_don = sdpa_with_lse(
        q_past, k_donor, v_donor, attn_mask=donor_mask, is_causal=False
    )
    if adapter is not None:
        o_don = adapter.project_donor_output(o_don, q_raw_bhsd=q_bhsd)
    o_tot, _ = merge_lse_2way(o_don, lse_don, o_own, lse_own, layout="bhsd")
    return o_tot


@dataclass
class LastKVIncrementalSession:
    """Stateful 1-KV incremental prefill / continuation / decode session."""

    batch_size: int
    max_seq_len: int
    device: torch.device
    dtype: torch.dtype
    donor_caches: Dict[int, StaticLastKVCache]
    consumer_windows: Dict[int, Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]]
    consumer_pins: Dict[int, List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]
    pin_mask_total: Optional[torch.Tensor] = None
    cur_pos: int = 0


class LastKVRetrofittedCausalLM(nn.Module):
    """Wraps a standard HuggingFace GQA CausalLM for ``N -> 1L`` LastKV post-training & inference."""

    def __init__(self, base_model: nn.Module, retrofit_config: LastKVRetrofitConfig) -> None:
        super().__init__()
        self.base_model = base_model
        self.retrofit_config = retrofit_config

        backbone = getattr(base_model, "model", None)
        if backbone is None or not hasattr(backbone, "layers"):
            raise ValueError("Expected a HuggingFace CausalLM with `.model.layers` (e.g., Llama/Qwen2/Qwen3/Mistral).")
        self.backbone = backbone
        self.lm_head = getattr(base_model, "lm_head", None)
        self.hf_config = base_model.config

        self.num_layers = len(self.backbone.layers)
        self.num_q_heads = int(getattr(self.hf_config, "num_attention_heads"))
        self.num_kv_heads = int(getattr(self.hf_config, "num_key_value_heads", self.num_q_heads))
        self.head_dim = int(
            getattr(self.hf_config, "head_dim", None)
            or (int(self.hf_config.hidden_size) // self.num_q_heads)
        )
        self.rope_theta = float(getattr(self.hf_config, "rope_theta", 10000.0))

        donors = retrofit_config.donor_layers
        if not donors:
            donors = (self.num_layers - 1,)
        for d in donors:
            if not (0 <= d < self.num_layers):
                raise ValueError(f"Donor layer index {d} out of range [0, {self.num_layers - 1}]")
        self.donor_layers: Tuple[int, ...] = tuple(sorted(set(donors)))
        self.donor_set = set(self.donor_layers)
        self.consumer_to_donor: Dict[int, int] = {}
        for l_idx in range(self.num_layers):
            if l_idx in self.donor_set:
                continue
            # Assign nearest donor >= l_idx if available, else last donor
            higher = [d for d in self.donor_layers if d >= l_idx]
            self.consumer_to_donor[l_idx] = higher[0] if higher else self.donor_layers[-1]

        self.adapters = nn.ModuleDict()
        self.blend_gates = nn.ModuleDict()
        ref_param = next(base_model.parameters())
        for l_idx in sorted(self.consumer_to_donor.keys()):
            if retrofit_config.use_dual_subspace:
                self.adapters[str(l_idx)] = DualSubspaceAdapter(
                    num_kv_heads=self.num_kv_heads,
                    num_q_heads=self.num_q_heads,
                    head_dim=self.head_dim,
                    cross_head=retrofit_config.cross_head,
                    dyn_rank=retrofit_config.dyn_rank,
                    gated_dyn=retrofit_config.gated_dyn,
                ).to(device=ref_param.device, dtype=torch.float32)
            if retrofit_config.prev_chunk_mode in ("blend", "sliding_1c_blend_1c"):
                self.blend_gates[str(l_idx)] = ChunkBlendGate(
                    num_heads=self.num_kv_heads,
                    init_logit=0.0,
                    separate_kv=True,
                ).to(device=ref_param.device, dtype=torch.float32)

        if retrofit_config.freeze_backbone_mlp:
            for layer in self.backbone.layers:
                if hasattr(layer, "mlp"):
                    for p in layer.mlp.parameters():
                        p.requires_grad_(False)

    def _run_decoder_layer_with_attn_out(
        self,
        layer: nn.Module,
        hidden: torch.Tensor,
        attn_out_bhsd: torch.Tensor,
    ) -> torch.Tensor:
        B, Hq, S, D = attn_out_bhsd.shape
        o_in = attn_out_bhsd.transpose(1, 2).contiguous().view(B, S, Hq * D).to(hidden.dtype)
        h = hidden + layer.self_attn.o_proj(o_in)
        h = h + layer.mlp(layer.post_attention_layernorm(h))
        return h

    def _forward_full_kv_hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        B, S = input_ids.shape
        hidden = self.backbone.embed_tokens(input_ids)
        pos_ids = torch.arange(S, device=input_ids.device, dtype=torch.long).unsqueeze(0).expand(B, S)
        cos, sin = _compute_rotary_cos_sin(
            getattr(self.backbone, "rotary_emb", None), hidden, pos_ids, self.head_dim, self.rope_theta
        )
        for layer in self.backbone.layers:
            norm_h = layer.input_layernorm(hidden)
            q, k, v = _project_layer_qkv(
                layer.self_attn, norm_h, cos, sin, self.num_q_heads, self.num_kv_heads, self.head_dim
            )
            attn_out = _sdpa_causal_with_prefix(q, None, None, k, v)
            hidden = self._run_decoder_layer_with_attn_out(layer, hidden, attn_out)
        return self.backbone.norm(hidden)

    def _run_trailing_layer_major_sliding_1c(
        self,
        hidden_full: torch.Tensor,
        cos_full: torch.Tensor,
        sin_full: torch.Tensor,
        donor_kv_full: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
        start_layer: int,
        pin_mask_global: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Split-DAG Layer-Major acceleration for consumer layers strictly after ``max(donor_layers)``."""
        B, S, _ = hidden_full.shape
        C = self.retrofit_config.chunk_size
        sink = self.retrofit_config.sink_tokens
        hidden = hidden_full
        for l_idx in range(start_layer, self.num_layers):
            layer = self.backbone.layers[l_idx]
            norm_h = layer.input_layernorm(hidden)
            q, k_own, v_own = _project_layer_qkv(
                layer.self_attn, norm_h, cos_full, sin_full, self.num_q_heads, self.num_kv_heads, self.head_dim
            )
            d_id = self.consumer_to_donor[l_idx]
            k_don, v_don = donor_kv_full[d_id]
            adapter = self.adapters[str(l_idx)] if str(l_idx) in self.adapters else None

            if adapter is None and sink == 0 and pin_mask_global is None:
                # Direct 1-shot full-sequence sliding_1c kernel (zero chunk loop!)
                attn_out = sliding_1c_fullseq_attn(
                    q.transpose(1, 2),
                    k_own.transpose(1, 2),
                    v_own.transpose(1, 2),
                    k_don.transpose(1, 2),
                    v_don.transpose(1, 2),
                    window_size=C,
                ).transpose(1, 2)
            else:
                q_idx = torch.arange(S, device=q.device).unsqueeze(1)
                k_idx = torch.arange(S, device=q.device).unsqueeze(0)
                own_mask = ((k_idx <= q_idx) & (q_idx - k_idx < C)) | ((k_idx < sink) & (k_idx <= q_idx))
                if pin_mask_global is not None:
                    own_mask = own_mask | ((k_idx <= q_idx) & pin_mask_global.to(q.device).unsqueeze(0))
                don_mask = (k_idx <= q_idx) & (~own_mask)
                if don_mask.any():
                    attn_out = _dual_zone_causal_attn(
                        q,
                        k_own,
                        v_own,
                        k_don,
                        v_don,
                        adapter=adapter,
                        own_mask=own_mask,
                        donor_mask=don_mask,
                        is_causal_own=False,
                    )
                else:
                    attn_out, _ = sdpa_with_lse(q, k_own, v_own, attn_mask=own_mask, is_causal=False)
            hidden = self._run_decoder_layer_with_attn_out(layer, hidden, attn_out)
        return hidden

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        *,
        force_full_kv: bool = False,
        pinned_full_kv_spans: SpansInput = None,
    ) -> torch.Tensor:
        """Compute final normalized hidden states under LastKV (or Full-KV when ``force_full_kv=True``)."""
        B, S = input_ids.shape
        C = self.retrofit_config.chunk_size
        # Zero-overhead R04 short-context bypass: for S <= C, every token resides in chunk 0 (no donor read!)
        if force_full_kv or S <= C:
            return self._forward_full_kv_hidden(input_ids)

        mode = self.retrofit_config.prev_chunk_mode
        sink = self.retrofit_config.sink_tokens
        max_donor = max(self.donor_layers)
        use_split_dag = (
            self.retrofit_config.execution_mode == "auto"
            and mode == "sliding_1c"
            and max_donor < self.num_layers - 1
        )
        chunk_end_layer = (max_donor + 1) if use_split_dag else self.num_layers

        norm_spans = normalize_batch_pinned_spans(pinned_full_kv_spans, B, seq_len=S)
        pin_mask_global: Optional[torch.Tensor] = None
        if norm_spans is not None:
            m = torch.zeros(S, dtype=torch.bool, device=input_ids.device)
            for sp_list in norm_spans:
                m |= pinned_spans_to_mask(sp_list, S, device=input_ids.device)
            if m.any():
                pin_mask_global = m

        hidden_in = self.backbone.embed_tokens(input_ids)
        pos_ids = torch.arange(S, device=input_ids.device, dtype=torch.long).unsqueeze(0).expand(B, S)
        cos_full, sin_full = _compute_rotary_cos_sin(
            getattr(self.backbone, "rotary_emb", None), hidden_in, pos_ids, self.head_dim, self.rope_theta
        )

        # Donor KV histories accumulated across chunks: donor_id -> list of (k_chunk, v_chunk)
        donor_hist: Dict[int, List[Tuple[torch.Tensor, torch.Tensor]]] = {d: [] for d in self.donor_layers}
        # Consumer local bounded own history (last <= 2 chunks) and sink/pinned spans
        consumer_prev: Dict[int, List[Tuple[torch.Tensor, torch.Tensor]]] = {
            l_idx: [] for l_idx in range(chunk_end_layer) if l_idx not in self.donor_set
        }
        consumer_pin_kv: Dict[int, List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = {
            l_idx: [] for l_idx in range(chunk_end_layer) if l_idx not in self.donor_set
        }

        chunk_outputs: List[torch.Tensor] = []
        for c_start in range(0, S, C):
            c_end = min(c_start + C, S)
            h_chunk = hidden_in[:, c_start:c_end, :]
            cos_c = cos_full[:, c_start:c_end, :]
            sin_c = sin_full[:, c_start:c_end, :]
            q_len = c_end - c_start

            for l_idx in range(chunk_end_layer):
                layer = self.backbone.layers[l_idx]
                norm_h = layer.input_layernorm(h_chunk)
                q, k_curr, v_curr = _project_layer_qkv(
                    layer.self_attn, norm_h, cos_c, sin_c, self.num_q_heads, self.num_kv_heads, self.head_dim
                )

                if l_idx in self.donor_set:
                    if donor_hist[l_idx]:
                        k_h = torch.cat([x[0] for x in donor_hist[l_idx]], dim=2)
                        v_h = torch.cat([x[1] for x in donor_hist[l_idx]], dim=2)
                    else:
                        k_h = v_h = None
                    attn_out = _sdpa_causal_with_prefix(q, k_h, v_h, k_curr, v_curr)
                    donor_hist[l_idx].append((k_curr, v_curr))
                else:
                    d_id = self.consumer_to_donor[l_idx]
                    adapter = self.adapters[str(l_idx)] if str(l_idx) in self.adapters else None
                    # Past donor chunks available strictly before this chunk (or including current if donor < l_idx)
                    d_chunks = donor_hist[d_id]
                    n_completed_prev_chunks = c_start // C
                    # Local own history chunks (at most 1 for sliding_1c/blend, 2 for sliding_1c_blend_1c)
                    prev_own = consumer_prev[l_idx]

                    if n_completed_prev_chunks == 0:
                        attn_out = _sdpa_causal_with_prefix(q, None, None, k_curr, v_curr)
                    else:
                        # Build local own KV (previous chunk(s) + current chunk) and far donor KV
                        if mode == "sliding_1c":
                            k_loc = torch.cat([prev_own[-1][0], k_curr], dim=2)
                            v_loc = torch.cat([prev_own[-1][1], v_curr], dim=2)
                            # Exact shift-invariant sliding window [i - C + 1, i] within local 2-chunk window
                            s_prev = prev_own[-1][0].shape[2]
                            q_pos = torch.arange(q_len, device=q.device).unsqueeze(1) + s_prev
                            k_pos = torch.arange(s_prev + q_len, device=q.device).unsqueeze(0)
                            own_mask = (k_pos <= q_pos) & (q_pos - k_pos < C)
                            # Far donor: all donor chunks strictly before current chunk, masked to j <= i - C
                            d_past = d_chunks[:n_completed_prev_chunks]
                            if consumer_pin_kv[l_idx]:
                                k_pin = torch.cat([x[0] for x in consumer_pin_kv[l_idx]], dim=2)
                                v_pin = torch.cat([x[1] for x in consumer_pin_kv[l_idx]], dim=2)
                                p_pos = torch.cat([x[2] for x in consumer_pin_kv[l_idx]], dim=0)
                                q_abs = torch.arange(c_start, c_end, device=q.device).unsqueeze(1)
                                pin_m = p_pos.unsqueeze(0) <= (q_abs - C)
                                if pin_m.any():
                                    k_loc = torch.cat([k_pin, k_loc], dim=2)
                                    v_loc = torch.cat([v_pin, v_loc], dim=2)
                                    own_mask = torch.cat([pin_m, own_mask], dim=1)
                            if d_past:
                                k_don_all = torch.cat([x[0] for x in d_past], dim=2)
                                v_don_all = torch.cat([x[1] for x in d_past], dim=2)
                                s_don = k_don_all.shape[2]
                                q_abs = torch.arange(c_start, c_end, device=q.device).unsqueeze(1)
                                d_abs = torch.arange(s_don, device=q.device).unsqueeze(0)
                                don_mask = (d_abs >= sink) & (d_abs <= q_abs - C)
                                if pin_mask_global is not None:
                                    don_mask = don_mask & (~pin_mask_global[:s_don].to(q.device).unsqueeze(0))
                                if don_mask.any():
                                    attn_out = _dual_zone_causal_attn(
                                        q,
                                        k_loc,
                                        v_loc,
                                        k_don_all,
                                        v_don_all,
                                        adapter=adapter,
                                        own_mask=own_mask,
                                        donor_mask=don_mask,
                                        is_causal_own=False,
                                    )
                                else:
                                    attn_out, _ = sdpa_with_lse(q, k_loc, v_loc, attn_mask=own_mask, is_causal=False)
                            else:
                                attn_out, _ = sdpa_with_lse(q, k_loc, v_loc, attn_mask=own_mask, is_causal=False)
                        elif mode == "sliding_1c_blend_1c":
                            # 1C unblended own (t-1) + 1C blended (t-2 via ChunkBlendGate) + far donor (0..t-3)
                            gate = self.blend_gates[str(l_idx)]
                            d_past = d_chunks[:n_completed_prev_chunks]
                            k_t1_own, v_t1_own = prev_own[-1]
                            if len(prev_own) >= 2 and len(d_past) >= 2:
                                k_t2_own, v_t2_own = prev_own[-2]
                                k_t2_don, v_t2_don = d_past[-2]
                                k_t2_blend, v_t2_blend = gate.blend(
                                    k_t2_don, v_t2_don, k_t2_own, v_t2_own, head_dim_axis=1
                                )
                                k_loc = torch.cat([k_t2_blend, k_t1_own, k_curr], dim=2)
                                v_loc = torch.cat([v_t2_blend, v_t1_own, v_curr], dim=2)
                            else:
                                k_loc = torch.cat([k_t1_own, k_curr], dim=2)
                                v_loc = torch.cat([v_t1_own, v_curr], dim=2)
                            s_prev = k_loc.shape[2] - q_len
                            q_pos = torch.arange(q_len, device=q.device).unsqueeze(1) + s_prev
                            k_pos = torch.arange(s_prev + q_len, device=q.device).unsqueeze(0)
                            own_mask = k_pos <= q_pos
                            if len(d_past) > 2:
                                k_far = torch.cat([x[0] for x in d_past[:-2]], dim=2)
                                v_far = torch.cat([x[1] for x in d_past[:-2]], dim=2)
                                attn_out = _dual_zone_causal_attn(
                                    q,
                                    k_loc,
                                    v_loc,
                                    k_far,
                                    v_far,
                                    adapter=adapter,
                                    own_mask=own_mask,
                                    donor_mask=None,
                                    is_causal_own=False,
                                )
                            else:
                                attn_out, _ = sdpa_with_lse(q, k_loc, v_loc, attn_mask=own_mask, is_causal=False)
                        else:
                            # "blend": blend t-1 with donor using ChunkBlendGate + far donor (0..t-2)
                            gate = self.blend_gates[str(l_idx)]
                            d_past = d_chunks[:n_completed_prev_chunks]
                            k_p_own, v_p_own = prev_own[-1]
                            if d_past:
                                k_p_don, v_p_don = d_past[-1]
                                k_p_blend, v_p_blend = gate.blend(k_p_don, v_p_don, k_p_own, v_p_own, head_dim_axis=1)
                            else:
                                k_p_blend, v_p_blend = k_p_own, v_p_own
                            k_loc = torch.cat([k_p_blend, k_curr], dim=2)
                            v_loc = torch.cat([v_p_blend, v_curr], dim=2)
                            s_prev = k_p_blend.shape[2]
                            q_pos = torch.arange(q_len, device=q.device).unsqueeze(1) + s_prev
                            k_pos = torch.arange(s_prev + q_len, device=q.device).unsqueeze(0)
                            own_mask = k_pos <= q_pos
                            if len(d_past) > 1:
                                k_far = torch.cat([x[0] for x in d_past[:-1]], dim=2)
                                v_far = torch.cat([x[1] for x in d_past[:-1]], dim=2)
                                attn_out = _dual_zone_causal_attn(
                                    q,
                                    k_loc,
                                    v_loc,
                                    k_far,
                                    v_far,
                                    adapter=adapter,
                                    own_mask=own_mask,
                                    donor_mask=None,
                                    is_causal_own=False,
                                )
                            else:
                                attn_out, _ = sdpa_with_lse(q, k_loc, v_loc, attn_mask=own_mask, is_causal=False)

                    keep_local = torch.zeros(q_len, dtype=torch.bool, device=q.device)
                    if sink > 0 and c_start < sink:
                        keep_local[: min(q_len, sink - c_start)] = True
                    if pin_mask_global is not None:
                        keep_local |= pin_mask_global[c_start:c_end]
                    if keep_local.any():
                        idx_loc = torch.nonzero(keep_local, as_tuple=False).squeeze(-1)
                        consumer_pin_kv[l_idx].append(
                            (k_curr[:, :, idx_loc, :], v_curr[:, :, idx_loc, :], idx_loc + c_start)
                        )
                    # Retain bounded recent consumer chunks only
                    max_keep = 2 if mode == "sliding_1c_blend_1c" else 1
                    consumer_prev[l_idx].append((k_curr, v_curr))
                    if len(consumer_prev[l_idx]) > max_keep:
                        consumer_prev[l_idx].pop(0)

                h_chunk = self._run_decoder_layer_with_attn_out(layer, h_chunk, attn_out)

            chunk_outputs.append(h_chunk)

        hidden_mid = torch.cat(chunk_outputs, dim=1)
        if use_split_dag:
            donor_kv_full = {
                d: (torch.cat([x[0] for x in donor_hist[d]], dim=2), torch.cat([x[1] for x in donor_hist[d]], dim=2))
                for d in self.donor_layers
            }
            hidden_mid = self._run_trailing_layer_major_sliding_1c(
                hidden_mid,
                cos_full,
                sin_full,
                donor_kv_full,
                start_layer=chunk_end_layer,
                pin_mask_global=pin_mask_global,
            )
        return self.backbone.norm(hidden_mid)

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        *,
        force_full_kv: bool = False,
        return_logits: Optional[bool] = None,
        pinned_full_kv_spans: SpansInput = None,
    ) -> Dict[str, Any]:
        """Unified forward supporting memory-bounded chunked CE training and full-logit inference/KL distillation."""
        hidden = self.forward_hidden(
            input_ids,
            force_full_kv=force_full_kv,
            pinned_full_kv_spans=pinned_full_kv_spans,
        )
        want_logits = (labels is None) if return_logits is None else bool(return_logits)
        out: Dict[str, Any] = {"hidden_states": hidden}

        if labels is not None and not want_logits and self.lm_head is not None:
            shift_h = hidden[:, :-1, :].contiguous()
            shift_y = labels[:, 1:].contiguous()
            loss = chunked_linear_ce_and_logprobs(
                shift_h,
                self.lm_head.weight,
                shift_y,
                lm_head_bias=getattr(self.lm_head, "bias", None),
                chunk_tokens=self.retrofit_config.ce_chunk_tokens,
            )
            out["loss"] = loss
            out["logits"] = None
            return out

        if not want_logits and labels is None:
            out["logits"] = None
            return out

        logits = self.lm_head(hidden) if self.lm_head is not None else hidden
        out["logits"] = logits
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            out["loss"] = F.cross_entropy(
                shift_logits.float().view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
        return out

    def cache_memory_report(self, batch_size: int, seq_len: int, dtype: torch.dtype = torch.bfloat16) -> Dict[str, Any]:
        """Compute exact KV-cache memory for LastKV (donor full-horizon + consumer bounded window) vs Full-KV."""
        elem = torch.tensor([], dtype=dtype).element_size()
        per_tok_layer = 2 * self.num_kv_heads * self.head_dim * elem
        fullkv_bytes = batch_size * self.num_layers * seq_len * per_tok_layer
        n_donors = len(self.donor_layers)
        n_consumers = self.num_layers - n_donors
        cons_win = min(seq_len, self.retrofit_config.chunk_size - 1 + self.retrofit_config.sink_tokens)
        lastkv_bytes = batch_size * (n_donors * seq_len + n_consumers * cons_win) * per_tok_layer
        return {
            "num_layers": self.num_layers,
            "num_donor_layers": n_donors,
            "donor_layers": self.donor_layers,
            "fullkv_bytes": fullkv_bytes,
            "lastkv_bytes": lastkv_bytes,
            "compression_ratio": float(fullkv_bytes) / max(float(lastkv_bytes), 1.0),
        }

    @torch.no_grad()
    def create_incremental_session(
        self,
        batch_size: int,
        max_seq_len: int,
        *,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
        pinned_full_kv_spans: SpansInput = None,
    ) -> LastKVIncrementalSession:
        """Allocate a zero-copy stateful 1-KV session for arbitrary-length continuation & decode."""
        dev = self.backbone.embed_tokens.weight.device if device is None else device
        dt = self.backbone.embed_tokens.weight.dtype if dtype is None else dtype
        norm_spans = normalize_batch_pinned_spans(pinned_full_kv_spans, batch_size, seq_len=max_seq_len)
        pin_mask_total: Optional[torch.Tensor] = None
        if norm_spans is not None:
            m = torch.zeros(max_seq_len, dtype=torch.bool, device=dev)
            for sp_list in norm_spans:
                m |= pinned_spans_to_mask(sp_list, max_seq_len, device=dev)
            if m.any():
                pin_mask_total = m

        donor_caches: Dict[int, StaticLastKVCache] = {
            d: StaticLastKVCache(batch_size, self.num_kv_heads, max_seq_len, self.head_dim, device=dev, dtype=dt)
            for d in self.donor_layers
        }
        consumer_windows: Dict[int, Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]] = {
            l_idx: (None, None) for l_idx in self.consumer_to_donor
        }
        consumer_pins: Dict[int, List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = {
            l_idx: [] for l_idx in self.consumer_to_donor
        }
        return LastKVIncrementalSession(
            batch_size=batch_size,
            max_seq_len=max_seq_len,
            device=dev,
            dtype=dt,
            donor_caches=donor_caches,
            consumer_windows=consumer_windows,
            consumer_pins=consumer_pins,
            pin_mask_total=pin_mask_total,
            cur_pos=0,
        )

    @torch.no_grad()
    def incremental_prefill_or_decode(
        self,
        session: LastKVIncrementalSession,
        token_ids: torch.Tensor,
        *,
        return_all_logits: bool = False,
    ) -> torch.Tensor:
        """Advance a stateful 1-KV session by an arbitrary variable-length token segment.

        Supports any non-chunk-multiple segment length (e.g. ``C-1``, ``1``, ``C+1``,
        prime lengths) by internally sub-slicing steps to ``<= chunk_size`` so every
        query position ``i`` always sees all required donor keys ``<= i - C``.
        """
        B, total_new = token_ids.shape
        if B != session.batch_size:
            raise ValueError(f"Batch size mismatch: got {B}, expected {session.batch_size}")
        if session.cur_pos + total_new > session.max_seq_len:
            raise ValueError(
                f"Session max_seq_len={session.max_seq_len} exceeded ({session.cur_pos + total_new})"
            )
        device = session.device
        C = self.retrofit_config.chunk_size
        sink = self.retrofit_config.sink_tokens
        pin_mask_total = session.pin_mask_total
        donor_caches = session.donor_caches
        consumer_windows = session.consumer_windows
        consumer_pins = session.consumer_pins

        def _step_sub(sub_ids: torch.Tensor, start_pos: int) -> torch.Tensor:
            cur_len = sub_ids.shape[1]
            h = self.backbone.embed_tokens(sub_ids)
            pos_ids = (
                torch.arange(start_pos, start_pos + cur_len, device=device, dtype=torch.long)
                .unsqueeze(0)
                .expand(B, cur_len)
            )
            cos, sin = _compute_rotary_cos_sin(
                getattr(self.backbone, "rotary_emb", None), h, pos_ids, self.head_dim, self.rope_theta
            )
            for l_idx, layer in enumerate(self.backbone.layers):
                norm_h = layer.input_layernorm(h)
                q, k_new, v_new = _project_layer_qkv(
                    layer.self_attn, norm_h, cos, sin, self.num_q_heads, self.num_kv_heads, self.head_dim
                )
                if l_idx in self.donor_set:
                    dc = donor_caches[l_idx]
                    k_prev, v_prev = dc.get_donor()
                    attn_out = _sdpa_causal_with_prefix(q, k_prev, v_prev, k_new, v_new)
                    dc.write_donor(k_new, v_new)
                else:
                    d_id = self.consumer_to_donor[l_idx]
                    adapter = self.adapters[str(l_idx)] if str(l_idx) in self.adapters else None
                    wk, wv = consumer_windows[l_idx]
                    k_loc = torch.cat([wk, k_new], dim=2) if wk is not None else k_new
                    v_loc = torch.cat([wv, v_new], dim=2) if wv is not None else v_new
                    s_loc = k_loc.shape[2]
                    dc = donor_caches[d_id]
                    don_len = dc.seq_len
                    far_end = max(0, start_pos + cur_len - C)
                    far_n = min(don_len, far_end)
                    if far_n > 0:
                        k_don = dc.k_buf[:, :, :far_n, :]
                        v_don = dc.v_buf[:, :, :far_n, :]
                    else:
                        k_don = v_don = None

                    q_abs = torch.arange(start_pos, start_pos + cur_len, device=device).unsqueeze(1)
                    if cur_len == 1:
                        own_mask = torch.ones((1, s_loc), device=device, dtype=torch.bool)
                    else:
                        s_old = s_loc - cur_len
                        q_p = torch.arange(cur_len, device=device).unsqueeze(1) + s_old
                        k_p = torch.arange(s_loc, device=device).unsqueeze(0)
                        own_mask = (k_p <= q_p) & (q_p - k_p < C)

                    if consumer_pins[l_idx]:
                        k_pin = torch.cat([x[0] for x in consumer_pins[l_idx]], dim=2)
                        v_pin = torch.cat([x[1] for x in consumer_pins[l_idx]], dim=2)
                        p_pos = torch.cat([x[2] for x in consumer_pins[l_idx]], dim=0)
                        pin_m = p_pos.unsqueeze(0) <= (q_abs - C)
                        if pin_m.any():
                            k_loc_use = torch.cat([k_pin, k_loc], dim=2)
                            v_loc_use = torch.cat([v_pin, v_loc], dim=2)
                            own_mask_use = torch.cat([pin_m, own_mask], dim=1)
                        else:
                            k_loc_use, v_loc_use, own_mask_use = k_loc, v_loc, own_mask
                    else:
                        k_loc_use, v_loc_use, own_mask_use = k_loc, v_loc, own_mask

                    if k_don is not None:
                        d_abs = torch.arange(far_n, device=device).unsqueeze(0)
                        don_mask = (d_abs >= sink) & (d_abs <= (q_abs - C))
                        if pin_mask_total is not None:
                            don_mask = don_mask & (~pin_mask_total[:far_n].unsqueeze(0))
                    else:
                        don_mask = None

                    if k_don is not None and don_mask is not None and don_mask.any():
                        attn_out = _dual_zone_causal_attn(
                            q,
                            k_loc_use,
                            v_loc_use,
                            k_don,
                            v_don,
                            adapter=adapter,
                            own_mask=own_mask_use,
                            donor_mask=don_mask,
                            is_causal_own=False,
                        )
                    else:
                        attn_out, _ = sdpa_with_lse(
                            q, k_loc_use, v_loc_use, attn_mask=own_mask_use, is_causal=False
                        )

                    keep_local = torch.zeros(cur_len, dtype=torch.bool, device=device)
                    if sink > 0 and start_pos < sink:
                        keep_local[: min(cur_len, sink - start_pos)] = True
                    if pin_mask_total is not None:
                        keep_local |= pin_mask_total[start_pos : start_pos + cur_len]
                    if keep_local.any():
                        idx_loc = torch.nonzero(keep_local, as_tuple=False).squeeze(-1)
                        consumer_pins[l_idx].append(
                            (k_new[:, :, idx_loc, :], v_new[:, :, idx_loc, :], idx_loc + start_pos)
                        )
                    drop = s_loc - (C - 1)
                    if drop > 0:
                        k_loc = k_loc[:, :, drop:, :].contiguous()
                        v_loc = v_loc[:, :, drop:, :].contiguous()
                    consumer_windows[l_idx] = (k_loc, v_loc)
                h = self._run_decoder_layer_with_attn_out(layer, h, attn_out)
            h = self.backbone.norm(h)
            if return_all_logits:
                return self.lm_head(h) if self.lm_head is not None else h
            return self.lm_head(h[:, -1:, :]) if self.lm_head is not None else h[:, -1:, :]

        chunks_out: List[torch.Tensor] = []
        offset = 0
        while offset < total_new:
            sub_len = min(C, total_new - offset)
            sub_logits = _step_sub(token_ids[:, offset : offset + sub_len], session.cur_pos)
            session.cur_pos += sub_len
            offset += sub_len
            if return_all_logits:
                chunks_out.append(sub_logits)
            else:
                chunks_out = [sub_logits]
        return torch.cat(chunks_out, dim=1) if return_all_logits else chunks_out[-1]

    @torch.no_grad()
    def prefill_and_generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 16,
        *,
        pinned_full_kv_spans: SpansInput = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Greedy autoregressive generation using real ``1-KV`` donor ``StaticLastKVCache`` + bounded consumer windows."""
        B, S_prompt = input_ids.shape
        total_max = S_prompt + int(max_new_tokens)
        dtype = self.backbone.embed_tokens.weight.dtype
        session = self.create_incremental_session(
            B,
            total_max,
            device=input_ids.device,
            dtype=dtype,
            pinned_full_kv_spans=pinned_full_kv_spans,
        )
        last_logits = self.incremental_prefill_or_decode(session, input_ids, return_all_logits=False)

        generated = [input_ids]
        for _ in range(int(max_new_tokens)):
            next_tok = last_logits.argmax(dim=-1)
            generated.append(next_tok)
            last_logits = self.incremental_prefill_or_decode(session, next_tok, return_all_logits=False)

        seq = torch.cat(generated, dim=1)
        report = self.cache_memory_report(B, seq.shape[1], dtype=dtype)
        return seq, report

    def export_lastkv_checkpoint(self, save_dir: str, tokenizer: Optional[Any] = None) -> str:
        """Export backbone weights, optional tokenizer, ``lastkv_alphas.safetensors``, and relative ``lastkv_*`` config metadata."""
        os.makedirs(save_dir, exist_ok=True)
        # 1. Save base HF model weights + config.json (and optional tokenizer)
        if hasattr(self.base_model, "save_pretrained"):
            self.base_model.save_pretrained(save_dir, safe_serialization=True)
        else:
            save_file(
                {k: v.detach().cpu().contiguous() for k, v in self.base_model.state_dict().items()},
                os.path.join(save_dir, "model.safetensors"),
            )
        if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
            tokenizer.save_pretrained(save_dir)

        # 2. Save LastKV adapters & gates into relative `lastkv_alphas.safetensors`
        alpha_sd: Dict[str, torch.Tensor] = {}
        alpha_k_cfg: Dict[str, List[float]] = {}
        alpha_v_cfg: Dict[str, List[float]] = {}
        for l_str, ad in self.adapters.items():
            alpha_sd.update(ad.export_state(prefix=f"adapter.{l_str}"))
        for l_str, gate in self.blend_gates.items():
            ak, av = gate.get_alpha()
            alpha_k_cfg[l_str] = [float(x) for x in ak.detach().float().cpu().reshape(-1).tolist()]
            alpha_v_cfg[l_str] = [float(x) for x in av.detach().float().cpu().reshape(-1).tolist()]
            for pn, pv in gate.named_parameters():
                alpha_sd[f"gate.{l_str}.{pn}"] = pv.detach().float().cpu().contiguous()
        save_file(alpha_sd, os.path.join(save_dir, "lastkv_alphas.safetensors"))

        # 3. Stamp portable relative `lastkv_*` metadata into config.json (zero host paths!)
        cfg_path = os.path.join(save_dir, "config.json")
        cfg_dict: Dict[str, Any] = {}
        if os.path.isfile(cfg_path):
            with open(cfg_path, "r", encoding="utf-8") as fh:
                cfg_dict = json.load(fh)
        cfg_dict.update(
            {
                "lastkv_chunk_size": int(self.retrofit_config.chunk_size),
                "lastkv_prev_chunk_mode": str(self.retrofit_config.prev_chunk_mode),
                "lastkv_donor_layers": list(self.donor_layers),
                "lastkv_consumer_to_donor": {str(k): int(v) for k, v in self.consumer_to_donor.items()},
                "lastkv_sink_tokens": int(self.retrofit_config.sink_tokens),
                "lastkv_use_kv_adapter": bool(self.retrofit_config.use_dual_subspace),
                "lastkv_use_cross_head_dual_donor": bool(self.retrofit_config.cross_head),
                "lastkv_use_dyn_adapter": bool(self.retrofit_config.dyn_rank > 0),
                "lastkv_dyn_rank": int(self.retrofit_config.dyn_rank),
                "lastkv_gated_dyn": bool(self.retrofit_config.gated_dyn),
                "lastkv_alphas_path": "lastkv_alphas.safetensors",
            }
        )
        if alpha_k_cfg:
            cfg_dict["lastkv_alpha_k"] = alpha_k_cfg
            cfg_dict["lastkv_alpha_v"] = alpha_v_cfg
        with open(cfg_path, "w", encoding="utf-8") as fh:
            json.dump(cfg_dict, fh, indent=2)
        return save_dir


def retrofit_hf_causal_lm(
    base_model: nn.Module,
    config: Optional[LastKVRetrofitConfig] = None,
    **kwargs: Any,
) -> LastKVRetrofittedCausalLM:
    """One-call retrofit turning any standard HuggingFace GQA CausalLM into a LastKV model."""
    cfg = config if config is not None else LastKVRetrofitConfig(**kwargs)
    return LastKVRetrofittedCausalLM(base_model, cfg)


def load_lastkv_retrofitted(
    ckpt_dir: str,
    base_model_cls: Any = None,
    *,
    device: str | torch.device = "cpu",
    dtype: Optional[torch.dtype] = None,
) -> LastKVRetrofittedCausalLM:
    """Reload a retrofitted checkpoint exported by :meth:`LastKVRetrofittedCausalLM.export_lastkv_checkpoint`."""
    if base_model_cls is None:
        from transformers import AutoModelForCausalLM

        base_model_cls = AutoModelForCausalLM
    with open(os.path.join(ckpt_dir, "config.json"), "r", encoding="utf-8") as fh:
        cfg_dict = json.load(fh)
    load_kwargs: Dict[str, Any] = {}
    if dtype is not None:
        load_kwargs["torch_dtype"] = dtype
    base_model = base_model_cls.from_pretrained(ckpt_dir, **load_kwargs).to(device)

    rcfg = LastKVRetrofitConfig(
        donor_layers=tuple(int(x) for x in cfg_dict.get("lastkv_donor_layers", [])),
        chunk_size=int(cfg_dict.get("lastkv_chunk_size", 1024)),
        prev_chunk_mode=str(cfg_dict.get("lastkv_prev_chunk_mode", "sliding_1c")),
        sink_tokens=int(cfg_dict.get("lastkv_sink_tokens", 0)),
        use_dual_subspace=bool(cfg_dict.get("lastkv_use_kv_adapter", True)),
        cross_head=bool(cfg_dict.get("lastkv_use_cross_head_dual_donor", False)),
        dyn_rank=int(cfg_dict.get("lastkv_dyn_rank", 0)),
        gated_dyn=bool(cfg_dict.get("lastkv_gated_dyn", False)),
    )
    wrapped = LastKVRetrofittedCausalLM(base_model, rcfg)
    alpha_rel = str(cfg_dict.get("lastkv_alphas_path", "lastkv_alphas.safetensors") or "lastkv_alphas.safetensors")
    alpha_path = alpha_rel if os.path.isabs(alpha_rel) and os.path.isfile(alpha_rel) else os.path.join(ckpt_dir, os.path.basename(alpha_rel))
    if os.path.isfile(alpha_path):
        alpha_sd = load_file(alpha_path, device="cpu")
        for l_str, ad in wrapped.adapters.items():
            if f"adapter.{l_str}.m_k" in alpha_sd:
                ad.load_exported_state(alpha_sd, prefix=f"adapter.{l_str}")
        with torch.no_grad():
            for l_str, gate in wrapped.blend_gates.items():
                for pn, pv in gate.named_parameters():
                    key = f"gate.{l_str}.{pn}"
                    if key in alpha_sd:
                        pv.copy_(alpha_sd[key].to(device=pv.device, dtype=pv.dtype))
    return wrapped
