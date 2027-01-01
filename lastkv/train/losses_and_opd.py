"""Long-context post-training distillation, OPD-RL losses, router policies, and in-place weight sync."""

from __future__ import annotations

import hashlib
import time
from typing import Any, Callable, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class DeepChunkKLDistillLoss(nn.Module):
    """Position-weighted forward KL + optional CE loss emphasizing deep shared-KV chunks.

    During ``Full-KV -> 1-KV`` post-training distillation, tokens at positions ``>= 2 * chunk_size``
    depend directly on the shared donor layer's KV cache. Up-weighting those deep-context positions
    (default ``deep_chunk_weight=4.0``) preserves long-horizon coding, agentic, and retrieval accuracy.
    """

    def __init__(
        self,
        temperature: float = 1.0,
        kl_weight: float = 1.0,
        ce_weight: float = 0.0,
        chunk_size: int = 2048,
        deep_chunk_weight: float = 4.0,
        transition_weight: float = 8.0,
        ignore_index: int = -100,
    ) -> None:
        super().__init__()
        self.temperature = float(temperature)
        self.kl_weight = float(kl_weight)
        self.ce_weight = float(ce_weight)
        self.chunk_size = int(chunk_size)
        self.deep_chunk_weight = float(deep_chunk_weight)
        self.transition_weight = float(transition_weight)
        self.ignore_index = int(ignore_index)

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        *,
        labels: Optional[torch.Tensor] = None,
        positions: Optional[torch.Tensor] = None,
        transition_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        B, S, V = student_logits.shape
        device = student_logits.device
        t = self.temperature

        if positions is None:
            pos = torch.arange(S, device=device, dtype=torch.long).unsqueeze(0).expand(B, S)
        else:
            pos = positions.to(device=device, dtype=torch.long)

        pos_w = torch.where(
            pos >= 2 * self.chunk_size,
            torch.full((B, S), self.deep_chunk_weight, device=device, dtype=torch.float32),
            torch.ones((B, S), device=device, dtype=torch.float32),
        )
        t_mask_f: Optional[torch.Tensor] = None
        if transition_mask is not None:
            t_mask_f = (transition_mask.to(device=device) > 0).float()
            pos_w = torch.where(
                t_mask_f > 0.0,
                pos_w * self.transition_weight,
                pos_w,
            )
        if labels is not None:
            valid = (labels != self.ignore_index).float()
            pos_w = pos_w * valid
            if t_mask_f is not None:
                t_mask_f = t_mask_f * valid
        denom = pos_w.sum().clamp_min(1.0)

        s_logp = F.log_softmax(student_logits.float() / t, dim=-1)
        t_logp = F.log_softmax(teacher_logits.detach().float() / t, dim=-1)
        t_prob = t_logp.exp()
        kl_tok = (t_prob * (t_logp - s_logp)).sum(dim=-1) * (t * t)
        kl_loss = (kl_tok * pos_w).sum() / denom

        loss = self.kl_weight * kl_loss
        ce_loss = kl_loss.new_zeros(())
        transition_kl = kl_loss.new_zeros(())
        transition_ce = kl_loss.new_zeros(())
        if t_mask_f is not None and t_mask_f.sum().item() > 0.0:
            transition_kl = (kl_tok * t_mask_f).sum() / t_mask_f.sum().clamp_min(1.0)

        if self.ce_weight > 0.0 and labels is not None:
            ce_tok = F.cross_entropy(
                student_logits.float().reshape(-1, V),
                labels.reshape(-1),
                ignore_index=self.ignore_index,
                reduction="none",
            ).view(B, S)
            ce_loss = (ce_tok * pos_w).sum() / denom
            loss = loss + self.ce_weight * ce_loss
            if t_mask_f is not None and t_mask_f.sum().item() > 0.0:
                transition_ce = (ce_tok * t_mask_f).sum() / t_mask_f.sum().clamp_min(1.0)

        return {
            "loss": loss,
            "kl_loss": kl_loss.detach(),
            "ce_loss": ce_loss.detach(),
            "transition_kl_loss": transition_kl.detach(),
            "transition_ce_loss": transition_ce.detach(),
        }


def set_moe_router_trainable(model: nn.Module, trainable: bool, fp32_weights: bool = False) -> int:
    """Toggle trainability of MoE router gates (unfreeze during SFT; freeze during On-Policy RL)."""
    count = 0
    for name, p in model.named_parameters():
        lname = name.lower()
        if (
            "router" in lname
            or ".gate.weight" in lname
            or lname == "gate.weight"
            or "shared_expert_gate" in lname
            or "e_score_correction_bias" in lname
        ):
            if fp32_weights and p.dtype != torch.float32:
                p.data = p.data.float()
            p.requires_grad_(bool(trainable))
            count += 1
    return count


@torch.no_grad()
def extract_topk_teacher_logprobs_chunked(
    hidden_states: torch.Tensor,
    lm_head_weight: Any,
    *,
    lm_head_bias: Optional[torch.Tensor] = None,
    top_k: int = 32,
    chunk_tokens: int = 2048,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract compact Full-KV teacher top-K ``(indices [B,S,K] int32, logprobs [B,S,K] bf16)`` in ``O(chunk*V)`` VRAM."""
    B, S, H = hidden_states.shape
    h_flat = hidden_states.reshape(-1, H)
    N = h_flat.size(0)
    lm_is_mod = isinstance(lm_head_weight, nn.Module)
    idx_chunks = []
    lp_chunks = []
    for s in range(0, N, chunk_tokens):
        e = min(s + chunk_tokens, N)
        logits = (
            lm_head_weight(h_flat[s:e]) if lm_is_mod else F.linear(h_flat[s:e], lm_head_weight, lm_head_bias)
        ).float()
        lse = torch.logsumexp(logits, dim=-1, keepdim=True)
        k_eff = min(int(top_k), logits.size(-1))
        top_vals, top_idx = torch.topk(logits, k=k_eff, dim=-1)
        idx_chunks.append(top_idx.to(torch.int32))
        lp_chunks.append((top_vals - lse).to(torch.bfloat16))
    k_out = idx_chunks[0].size(-1)
    return (
        torch.cat(idx_chunks, dim=0).view(B, S, k_out),
        torch.cat(lp_chunks, dim=0).view(B, S, k_out),
    )


def chunked_stable_reinforce_plus_opd_loss(
    student_hidden: torch.Tensor,
    lm_head_weight: Any,
    target_ids: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    *,
    teacher_top_idx: Optional[torch.Tensor] = None,
    teacher_top_lp: Optional[torch.Tensor] = None,
    beta_opd: float = 0.25,
    beta_kl_ref: float = 0.0,
    lm_head_bias: Optional[torch.Tensor] = None,
    chunk_tokens: int = 2048,
    ignore_index: int = -100,
) -> Dict[str, torch.Tensor]:
    """Chunked FP32 StableReinforce + Exact ``(K+1)``-Bucket On-Policy Distillation (OPD) Loss in ``O(chunk*V)`` VRAM.

    Never materializes ``[B, S, V]`` logits; checkpoints per chunk so large-vocab long-context RL
    stays memory-bounded.
    """
    B, S, H = student_hidden.shape
    h_flat = student_hidden.reshape(-1, H)
    y_flat = target_ids.reshape(-1)
    old_flat = old_logprobs.reshape(-1).float()
    adv_flat = advantages.reshape(-1).float()
    has_opd = (teacher_top_idx is not None) and (teacher_top_lp is not None) and (beta_opd > 0.0)
    t_idx_flat = teacher_top_idx.reshape(-1, teacher_top_idx.size(-1)) if has_opd else None
    t_lp_flat = teacher_top_lp.reshape(-1, teacher_top_lp.size(-1)) if has_opd else None
    lm_is_mod = isinstance(lm_head_weight, nn.Module)
    lm_req_grad = (
        any(p.requires_grad for p in lm_head_weight.parameters())
        if lm_is_mod
        else bool(lm_head_weight.requires_grad)
    )

    N = h_flat.size(0)
    valid_total = (y_flat != ignore_index).float().sum().clamp_min(1.0)

    pg_terms = []
    opd_terms = []
    kl_k3_terms = []
    ratio_terms = []

    def _chunk_core(hc, yc, old_c, adv_c, w, ti, tl):
        logits = (lm_head_weight(hc) if lm_is_mod else F.linear(hc, w, lm_head_bias)).float()
        lse = torch.logsumexp(logits, dim=-1)
        valid = yc != ignore_index
        vf = valid.float()
        safe_y = torch.where(valid, yc, torch.zeros_like(yc))
        lp_new = logits.gather(-1, safe_y.unsqueeze(-1)).squeeze(-1) - lse

        log_ratio = (lp_new - old_c).clamp(-10.0, 10.0)
        ratio = torch.exp(log_ratio)
        kl_k3 = (torch.exp(-log_ratio) - 1.0) + log_ratio
        pg = -(ratio.detach() * adv_c * lp_new)
        if beta_kl_ref > 0.0:
            pg = pg + beta_kl_ref * kl_k3

        pg_sum = (pg * vf).sum()
        kl_sum = (kl_k3.detach() * vf).sum()
        rat_sum = (ratio.detach() * vf).sum()

        if ti is not None and tl is not None:
            s_top_lp = logits.gather(-1, ti.long()) - lse.unsqueeze(-1)
            tl_f = tl.float()
            p_t = torch.exp(tl_f)
            p_t_rest = (1.0 - p_t.sum(dim=-1)).clamp_min(0.0)
            lp_t_rest = torch.log(p_t_rest.clamp_min(1e-12))
            p_s = torch.exp(s_top_lp)
            p_s_rest = (1.0 - p_s.sum(dim=-1)).clamp_min(1e-12)
            lp_s_rest = torch.log(p_s_rest)
            opd_tok = (p_t * (tl_f - s_top_lp)).sum(dim=-1) + p_t_rest * (lp_t_rest - lp_s_rest)
            opd_sum = (opd_tok.clamp_min(0.0) * vf).sum()
        else:
            opd_sum = pg_sum.new_zeros(())
        return pg_sum, opd_sum, kl_sum, rat_sum

    w_arg = None if lm_is_mod else lm_head_weight
    for s in range(0, N, chunk_tokens):
        e = min(s + chunk_tokens, N)
        ti_c = t_idx_flat[s:e] if has_opd else None
        tl_c = t_lp_flat[s:e] if has_opd else None
        if torch.is_grad_enabled() and (h_flat.requires_grad or lm_req_grad):
            pg_s, opd_s, kl_s, rat_s = torch.utils.checkpoint.checkpoint(
                _chunk_core,
                h_flat[s:e],
                y_flat[s:e],
                old_flat[s:e],
                adv_flat[s:e],
                w_arg,
                ti_c,
                tl_c,
                use_reentrant=False,
            )
        else:
            pg_s, opd_s, kl_s, rat_s = _chunk_core(
                h_flat[s:e], y_flat[s:e], old_flat[s:e], adv_flat[s:e], w_arg, ti_c, tl_c
            )
        pg_terms.append(pg_s)
        opd_terms.append(opd_s)
        kl_k3_terms.append(kl_s)
        ratio_terms.append(rat_s)

    pg_loss = torch.stack(pg_terms).sum() / valid_total
    opd_loss = torch.stack(opd_terms).sum() / valid_total
    total_loss = pg_loss + float(beta_opd) * opd_loss
    return {
        "loss": total_loss,
        "pg_loss": pg_loss.detach(),
        "opd_loss": opd_loss.detach(),
        "kl_k3": (torch.stack(kl_k3_terms).sum() / valid_total).detach(),
        "mean_ratio": (torch.stack(ratio_terms).sum() / valid_total).detach(),
    }


def same_weight_fullkv_to_lastkv_opd_rl_step(
    forward_hidden_fn: Callable[[bool], torch.Tensor],
    lm_head_weight: Any,
    target_ids: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    *,
    lm_head_bias: Optional[torch.Tensor] = None,
    top_k: int = 32,
    beta_opd: float = 0.25,
    chunk_tokens: int = 2048,
    ignore_index: int = -100,
) -> Dict[str, torch.Tensor]:
    """Zero-Extra-VRAM Same-Weight Full-KV Teacher -> LastKV Student OPD-RL step.

    ``forward_hidden_fn(force_full_kv: bool) -> hidden [B, S, H]``:
      1. Runs ``force_full_kv=True`` under ``torch.no_grad()`` to extract compact top-K teacher logprobs.
      2. Runs ``force_full_kv=False`` (LastKV) with gradients enabled and computes chunked
         ``StableReinforce + beta_opd * KL_topK(FullKV || LastKV)``.
    """
    with torch.no_grad():
        teacher_h = forward_hidden_fn(True)
        t_idx, t_lp = extract_topk_teacher_logprobs_chunked(
            teacher_h,
            lm_head_weight,
            lm_head_bias=lm_head_bias,
            top_k=top_k,
            chunk_tokens=chunk_tokens,
        )
        del teacher_h

    student_h = forward_hidden_fn(False)
    return chunked_stable_reinforce_plus_opd_loss(
        student_h,
        lm_head_weight,
        target_ids,
        old_logprobs,
        advantages,
        teacher_top_idx=t_idx,
        teacher_top_lp=t_lp,
        beta_opd=beta_opd,
        lm_head_bias=lm_head_bias,
        chunk_tokens=chunk_tokens,
        ignore_index=ignore_index,
    )


_LASTKV_ADAPTER_KEYS = (
    "lastkv_mk",
    "lastkv_mv",
    "lastkv_dynq",
    "lastkv_dyno",
    "lastkv_sink_delta",
    "mk_rope_a",
    "mk_rope_b",
    "mk_nope",
    "mv_hi",
    "mv_lo",
    "k_norm_gain",
    "dynq_w1",
    "dynq_w3",
    "dynq_w2",
    "dyno_w1",
    "dyno_wq",
    "dyno_w2",
    "m_k",
    "m_v",
)


def _tensor_checksum64(t: torch.Tensor) -> str:
    flat = t.detach().contiguous().view(torch.uint8).reshape(-1)
    n = flat.numel()
    if n > 65536:
        idx = torch.linspace(0, n - 1, 65536, dtype=torch.float64, device=flat.device).long().clamp_(0, n - 1)
        sample = flat.index_select(0, idx).cpu().numpy().tobytes()
    else:
        sample = flat.cpu().numpy().tobytes()
    return hashlib.blake2b(sample, digest_size=8).hexdigest()


@torch.no_grad()
def sync_lastkv_weights_inplace(
    trainer_params: Dict[str, torch.Tensor],
    rollout_buffers: Dict[str, torch.Tensor],
    *,
    verify_checksum: bool = True,
) -> Dict[str, Any]:
    """Stream backbone + LastKV adapter tensors in-place via ``.copy_()`` preserving ``data_ptr()``."""
    t0 = time.perf_counter()
    synced_backbone = 0
    synced_adapters = 0
    total_bytes = 0
    ptr_preserved = True
    checksum_mismatches = 0

    for name, dst in rollout_buffers.items():
        if name not in trainer_params:
            continue
        src = trainer_params[name]
        ptr_before = dst.data_ptr()
        if src.dtype != dst.dtype or src.device != dst.device:
            dst.copy_(src.to(device=dst.device, dtype=dst.dtype), non_blocking=True)
        else:
            dst.copy_(src, non_blocking=True)
        if dst.data_ptr() != ptr_before:
            ptr_preserved = False
        total_bytes += dst.numel() * dst.element_size()
        if any(k in name for k in _LASTKV_ADAPTER_KEYS):
            synced_adapters += 1
        else:
            synced_backbone += 1

    if any(t.is_cuda for t in rollout_buffers.values()):
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if verify_checksum:
        for name, dst in rollout_buffers.items():
            if name not in trainer_params:
                continue
            src_cmp = trainer_params[name].to(device=dst.device, dtype=dst.dtype)
            if _tensor_checksum64(src_cmp) != _tensor_checksum64(dst):
                checksum_mismatches += 1

    gb_s = (total_bytes / 1e9) / max(elapsed_ms / 1000.0, 1e-9)
    return {
        "synced_backbone_tensors": synced_backbone,
        "synced_adapter_tensors": synced_adapters,
        "total_bytes": total_bytes,
        "elapsed_ms": elapsed_ms,
        "effective_gb_s": gb_s,
        "data_ptr_100pct_preserved": ptr_preserved,
        "checksum_mismatches": checksum_mismatches,
    }


__all__ = [
    "DeepChunkKLDistillLoss",
    "set_moe_router_trainable",
    "extract_topk_teacher_logprobs_chunked",
    "chunked_stable_reinforce_plus_opd_loss",
    "same_weight_fullkv_to_lastkv_opd_rl_step",
    "_tensor_checksum64",
    "sync_lastkv_weights_inplace",
]
