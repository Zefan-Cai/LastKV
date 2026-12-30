"""Progressive distillation schedulers and subspace alignment losses for LastKV post-training."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from lastkv.nn.gates import ChunkBlendGate


@dataclass
class ProgressiveGateScheduler:
    """Smoothly anneals consumer layers from Full-KV (alpha=0) to LastKV (alpha -> learned / 1.0).

    Used during post-training progressive 1-KV distillation (e.g. Full-KV -> 50% -> 1-KV):
      - During ``step < warmup_steps``: linearly ramps ``override_alpha`` from ``start_alpha`` to
        ``target_alpha`` (or anneals ``ChunkBlendGate.temperature``).
      - Once ``step >= warmup_steps``: releases override (``None``) so learned ``ChunkBlendGate``
        parameters govern blending directly.
    """

    warmup_steps: int = 500
    start_alpha: float = 0.0
    end_alpha: float = 1.0
    release_after_warmup: bool = True
    schedule: str = "cosine"  # "linear" or "cosine"

    def progress(self, step: int) -> float:
        if self.warmup_steps <= 0:
            return 1.0
        p = max(0.0, min(1.0, float(step) / float(self.warmup_steps)))
        if self.schedule == "cosine":
            return 0.5 * (1.0 - math.cos(math.pi * p))
        return p

    def current_alpha(self, step: int) -> float | None:
        if step >= self.warmup_steps and self.release_after_warmup:
            return None
        p = self.progress(step)
        return self.start_alpha + p * (self.end_alpha - self.start_alpha)

    def apply_to_model(self, model: nn.Module, step: int, temperature: float | None = None) -> float | None:
        """Optionally update ``temperature`` on all ``ChunkBlendGate`` modules and return current override."""
        if temperature is not None:
            for module in model.modules():
                if isinstance(module, ChunkBlendGate):
                    module.temperature = float(temperature)
        return self.current_alpha(step)


class SubspaceDistillLoss(nn.Module):
    """Combined logit KL-divergence + optional attention-output MSE loss for LastKV distillation.

    Designed for training ``DualSubspaceAdapter (M_k, M_v)``, ``KeyRegainAdapter``, and
    ``ChunkBlendGate`` parameters while keeping the base backbone frozen or lightly unfrozen.
    """

    def __init__(
        self,
        temperature: float = 1.0,
        kl_weight: float = 1.0,
        ce_weight: float = 0.0,
        attn_mse_weight: float = 0.0,
    ) -> None:
        super().__init__()
        self.temperature = float(temperature)
        self.kl_weight = float(kl_weight)
        self.ce_weight = float(ce_weight)
        self.attn_mse_weight = float(attn_mse_weight)

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        *,
        labels: torch.Tensor | None = None,
        student_attn_outs: list[torch.Tensor] | None = None,
        teacher_attn_outs: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        t = self.temperature
        s_log_prob = F.log_softmax(student_logits.float() / t, dim=-1)
        t_prob = F.softmax(teacher_logits.detach().float() / t, dim=-1)
        kl = F.kl_div(s_log_prob, t_prob, reduction="batchmean") * (t * t)
        loss = self.kl_weight * kl

        if self.ce_weight > 0.0 and labels is not None:
            ce = F.cross_entropy(
                student_logits.view(-1, student_logits.size(-1)),
                labels.view(-1),
                ignore_index=-100,
            )
            loss = loss + self.ce_weight * ce

        if (
            self.attn_mse_weight > 0.0
            and student_attn_outs is not None
            and teacher_attn_outs is not None
        ):
            mse_total = student_logits.new_zeros((), dtype=torch.float32)
            for s_out, t_out in zip(student_attn_outs, teacher_attn_outs):
                mse_total = mse_total + F.mse_loss(s_out.float(), t_out.detach().float())
            loss = loss + self.attn_mse_weight * (mse_total / max(len(student_attn_outs), 1))

        return loss
