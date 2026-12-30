"""Zero-KV-overhead subspace and key-regain adapters shared across inference and training."""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class DualSubspaceAdapter(nn.Module):
    """Exact dual linear subspace adapter ``(M_k, M_v)`` with ZERO extra KV cache bytes.

    Mathematically exact dual of transforming every cached donor token ``(K_d @ M_k, V_d @ M_v)``
    without mutating or copying the shared donor KV cache (100% immutable APC-compatible):
      - Pre-attention:  ``Q_past = Q @ M_k^T``  (``O(S_q)`` instead of ``O(S_donor)``)
      - Attention:      attend ``Q_past`` against immutable ``(K_donor, V_donor)`` -> ``(O_donor, LSE_donor)``
      - Post-attention: ``O_donor_proj = O_donor @ M_v`` before online-softmax LSE merge with ``(O_own, LSE_own)``

    Supports:
      - Per-KV-head mode (``cross_head=False``): ``M_k, M_v`` of shape ``[H_kv, D, D]`` via batched ``torch.bmm``.
      - Cross-head mode  (``cross_head=True``):  ``M_k, M_v`` of shape ``[H_kv * D, H_kv * D]`` (joint across all KV heads).
      - Optional low-rank dynamic residual (``dyn_rank > 0``):
        * Linear mode (``gated_dyn=False``): ``dyn_q, dyn_o`` of shape ``[H_q, D, R]`` / ``[H_q, R, D]``.
        * Gated SwiGLU mode (``gated_dyn=True``): per-head RMSNorm + SwiGLU ``dynq_w1/w3/w2`` & ``dyno_w1/wq/w2``
          matching ``LastKV-Qwen4-Preview`` dynamic adapters.
    """

    def __init__(
        self,
        num_kv_heads: int,
        num_q_heads: int,
        head_dim: int,
        cross_head: bool = False,
        dyn_rank: int = 0,
        gated_dyn: bool = False,
    ) -> None:
        super().__init__()
        if num_q_heads % num_kv_heads != 0:
            raise ValueError(f"num_q_heads ({num_q_heads}) must be divisible by num_kv_heads ({num_kv_heads})")
        self.num_kv_heads = int(num_kv_heads)
        self.num_q_heads = int(num_q_heads)
        self.num_groups = self.num_q_heads // self.num_kv_heads
        self.head_dim = int(head_dim)
        self.cross_head = bool(cross_head)
        self.dyn_rank = int(dyn_rank)
        self.gated_dyn = bool(gated_dyn)

        if self.cross_head:
            d_tot = self.num_kv_heads * self.head_dim
            self.m_k = nn.Parameter(torch.eye(d_tot))
            self.m_v = nn.Parameter(torch.eye(d_tot))
        else:
            eye = torch.eye(self.head_dim).unsqueeze(0).expand(self.num_kv_heads, -1, -1).clone()
            self.m_k = nn.Parameter(eye)
            self.m_v = nn.Parameter(eye.clone())

        if self.dyn_rank > 0 and not self.gated_dyn:
            self.dyn_q = nn.Parameter(torch.zeros(self.num_q_heads, self.head_dim, self.dyn_rank))
            self.dyn_o = nn.Parameter(torch.zeros(self.num_q_heads, self.dyn_rank, self.head_dim))
            self.register_parameter("dynq_w1", None)
            self.register_parameter("dynq_w3", None)
            self.register_parameter("dynq_w2", None)
            self.register_parameter("dyno_w1", None)
            self.register_parameter("dyno_wq", None)
            self.register_parameter("dyno_w2", None)
        elif self.dyn_rank > 0 and self.gated_dyn:
            self.register_parameter("dyn_q", None)
            self.register_parameter("dyn_o", None)
            scale = 0.02
            self.dynq_w1 = nn.Parameter(torch.randn(self.num_q_heads, self.head_dim, self.dyn_rank) * scale)
            self.dynq_w3 = nn.Parameter(torch.randn(self.num_q_heads, self.head_dim, self.dyn_rank) * scale)
            self.dynq_w2 = nn.Parameter(torch.zeros(self.num_q_heads, self.dyn_rank, self.head_dim))
            self.dyno_w1 = nn.Parameter(torch.randn(self.num_q_heads, self.head_dim, self.dyn_rank) * scale)
            self.dyno_wq = nn.Parameter(torch.randn(self.num_q_heads, self.head_dim, self.dyn_rank) * scale)
            self.dyno_w2 = nn.Parameter(torch.zeros(self.num_q_heads, self.dyn_rank, self.head_dim))
        else:
            self.register_parameter("dyn_q", None)
            self.register_parameter("dyn_o", None)
            self.register_parameter("dynq_w1", None)
            self.register_parameter("dynq_w3", None)
            self.register_parameter("dynq_w2", None)
            self.register_parameter("dyno_w1", None)
            self.register_parameter("dyno_wq", None)
            self.register_parameter("dyno_w2", None)

    @staticmethod
    def _rms_norm_last(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype)

    def project_query(self, q_bhsd: torch.Tensor) -> torch.Tensor:
        """Transform ``q`` of shape ``[B, H_q, Sq, D]`` into ``Q_past = Q @ M_k^T`` using dtype-native BMM."""
        B, H_q, Sq, D = q_bhsd.shape
        dtype = q_bhsd.dtype
        if self.cross_head:
            q_g = q_bhsd.view(B, self.num_kv_heads, self.num_groups, Sq, D)
            q_flat = q_g.permute(0, 2, 3, 1, 4).reshape(B * self.num_groups * Sq, self.num_kv_heads * D)
            q_past_flat = torch.matmul(q_flat, self.m_k.to(dtype).t())
            q_past = (
                q_past_flat.view(B, self.num_groups, Sq, self.num_kv_heads, D)
                .permute(0, 3, 1, 2, 4)
                .reshape(B, H_q, Sq, D)
            )
        else:
            # Batched [H_kv, B*G*Sq, D] @ [H_kv, D, D] -> Hopper TensorCore BMM path
            q_h = (
                q_bhsd.view(B, self.num_kv_heads, self.num_groups, Sq, D)
                .permute(1, 0, 2, 3, 4)
                .reshape(self.num_kv_heads, B * self.num_groups * Sq, D)
            )
            mk_t = self.m_k.to(dtype).transpose(-1, -2)
            q_past = (
                torch.bmm(q_h, mk_t)
                .view(self.num_kv_heads, B, self.num_groups, Sq, D)
                .permute(1, 0, 2, 3, 4)
                .reshape(B, H_q, Sq, D)
            )

        if self.gated_dyn and self.dynq_w2 is not None:
            qn = self._rms_norm_last(q_bhsd).permute(1, 0, 2, 3).reshape(H_q, B * Sq, D)
            h1 = torch.bmm(qn, self.dynq_w1.to(dtype))
            h3 = torch.bmm(qn, self.dynq_w3.to(dtype))
            dq = torch.bmm(F.silu(h1) * h3, self.dynq_w2.to(dtype))
            q_past = q_past + dq.view(H_q, B, Sq, D).permute(1, 0, 2, 3)
        return q_past

    def project_donor_output(
        self,
        o_donor_bhsd: torch.Tensor,
        q_raw_bhsd: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Transform donor attention output ``[B, H_q, Sq, D]`` via ``O_donor @ M_v`` using dtype-native BMM."""
        B, H_q, Sq, D = o_donor_bhsd.shape
        dtype = o_donor_bhsd.dtype
        if self.cross_head:
            o_g = o_donor_bhsd.view(B, self.num_kv_heads, self.num_groups, Sq, D)
            o_flat = o_g.permute(0, 2, 3, 1, 4).reshape(B * self.num_groups * Sq, self.num_kv_heads * D)
            out_flat = torch.matmul(o_flat, self.m_v.to(dtype))
            out = (
                out_flat.view(B, self.num_groups, Sq, self.num_kv_heads, D)
                .permute(0, 3, 1, 2, 4)
                .reshape(B, H_q, Sq, D)
            )
        else:
            o_h = (
                o_donor_bhsd.view(B, self.num_kv_heads, self.num_groups, Sq, D)
                .permute(1, 0, 2, 3, 4)
                .reshape(self.num_kv_heads, B * self.num_groups * Sq, D)
            )
            out = (
                torch.bmm(o_h, self.m_v.to(dtype))
                .view(self.num_kv_heads, B, self.num_groups, Sq, D)
                .permute(1, 0, 2, 3, 4)
                .reshape(B, H_q, Sq, D)
            )

        if self.dyn_q is not None and self.dyn_o is not None:
            oh = o_donor_bhsd.permute(1, 0, 2, 3).reshape(H_q, B * Sq, D)
            res = torch.bmm(oh, self.dyn_q.to(dtype))
            delta = torch.bmm(res, self.dyn_o.to(dtype)).view(H_q, B, Sq, D).permute(1, 0, 2, 3)
            out = out + delta
        elif self.gated_dyn and self.dyno_w2 is not None:
            on = self._rms_norm_last(o_donor_bhsd).permute(1, 0, 2, 3).reshape(H_q, B * Sq, D)
            q_src = q_raw_bhsd if q_raw_bhsd is not None else o_donor_bhsd
            qn = self._rms_norm_last(q_src).permute(1, 0, 2, 3).reshape(H_q, B * Sq, D)
            g1 = torch.bmm(on, self.dyno_w1.to(dtype))
            gq = torch.bmm(qn, self.dyno_wq.to(dtype))
            delta = torch.bmm(F.silu(g1) * gq, self.dyno_w2.to(dtype)).view(H_q, B, Sq, D).permute(1, 0, 2, 3)
            out = out + delta
        return out

    def export_state(self, prefix: str = "") -> Dict[str, torch.Tensor]:
        """Export adapter parameters as contiguous CPU float32/bfloat16 tensors for ``lastkv_alphas.safetensors``."""
        p = f"{prefix}." if prefix else ""
        out: Dict[str, torch.Tensor] = {
            f"{p}m_k": self.m_k.detach().float().cpu().contiguous(),
            f"{p}m_v": self.m_v.detach().float().cpu().contiguous(),
        }
        for name in ("dyn_q", "dyn_o", "dynq_w1", "dynq_w3", "dynq_w2", "dyno_w1", "dyno_wq", "dyno_w2"):
            param = getattr(self, name, None)
            if param is not None:
                out[f"{p}{name}"] = param.detach().bfloat16().cpu().contiguous()
        return out

    @torch.no_grad()
    def load_exported_state(self, state: Dict[str, torch.Tensor], prefix: str = "") -> None:
        """Load adapter parameters exported by :meth:`export_state`."""
        p = f"{prefix}." if prefix else ""
        self.m_k.copy_(state[f"{p}m_k"].to(device=self.m_k.device, dtype=self.m_k.dtype))
        self.m_v.copy_(state[f"{p}m_v"].to(device=self.m_v.device, dtype=self.m_v.dtype))
        for name in ("dyn_q", "dyn_o", "dynq_w1", "dynq_w3", "dynq_w2", "dyno_w1", "dyno_wq", "dyno_w2"):
            param = getattr(self, name, None)
            key = f"{p}{name}"
            if param is not None and key in state:
                param.copy_(state[key].to(device=param.device, dtype=param.dtype))


class KeyRegainAdapter(nn.Module):
    """Lightweight per-layer key-norm gain + per-head V scale + local blend logit.

    Matches the exact parameter layout of Video ``LastKV-H3`` AKV-Local consumer blocks
    (50L -> 1L shared history with 3-axis RoPE re-application).
    """

    def __init__(self, head_dim: int = 128, num_heads: int = 56, init_alpha_logit: float = -4.0) -> None:
        super().__init__()
        self.head_dim = int(head_dim)
        self.num_heads = int(num_heads)
        self.gain = nn.Parameter(torch.ones(self.head_dim))
        self.akv_v_log_scale = nn.Parameter(torch.zeros(self.num_heads))
        self.akv_local_alpha_logit = nn.Parameter(torch.full((self.num_heads,), float(init_alpha_logit)))

    @property
    def v_scale(self) -> torch.Tensor:
        return self.akv_v_log_scale.float().exp()

    @property
    def alpha(self) -> torch.Tensor:
        return torch.sigmoid(self.akv_local_alpha_logit.float())
