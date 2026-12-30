"""Zero-approximation fused Triton kernel suite & Tensor-Parallel (TP=1..4) Turbo model for 3D LastKV-NVS.

Exact released architecture (``ZefanCai/LastKV-NVS-Objaverse`` 1024^2 & ``ZefanCai/LastKV-NVS-DL3DV`` 512^2):
  24 layers, dim=768, head_dim=64 (12 heads), patch_size=8, inter_multi=3 (2304 SwiGLU),
  196 state_dict tensors, 184,800,768 parameters.

Symmetric zero-approximation Turbo optimizations (for both 1-layer LastKV and 24-layer Full-KV):
  1. Zero-RGB patch-order Plucker-ray target tokenizer (skips zero RGB channels & 7D permute; 25% less GEMM)
  2. Packed ``w_qkv`` and ``w_gu`` linear weights with zero extra VRAM (reversible via ``unprepare_turbo``)
  3. Six fused Triton kernels (with exact PyTorch fallbacks on CPU / non-Triton / FP32):
     - ``triton_nvs_rmsnorm`` & ``triton_nvs_res_rmsnorm`` (fuses attn residual + ``ln_mlp``)
     - ``triton_nvs_qkv_tail`` (splits QKV directly into ``q_bhsd`` and in-place tail slot)
     - ``triton_nvs_bhsd_to_bsd`` (coalesced post-attention transpose)
     - ``triton_nvs_swiglu`` (fuses ``silu(gate) * up`` directly from packed gate/up GEMM)
     - ``_sdpa_large_ctx_bhsd`` (exact LSE-tiled Hopper cuDNN FA for >1M-token / 64-bit-stride contexts)
  4. Native Tensor Parallelism (``tp_size=1, 2, 4``) + CUDA Graph capture/replay helper.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F

from lastkv.models.nvs_3d.modeling_nvs import (
    LastKVNVSModel,
    NVSConfig,
    _Patchify,
    _Unpatchify,
    compute_rays,
)

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # pragma: no cover
    triton = None
    tl = None
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _nvs_rmsnorm_kernel(X_ptr, W_ptr, Out_ptr, D: tl.constexpr, EPS: tl.constexpr, BLOCK_D: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_D).to(tl.int64)
        mask = offs < D
        x = tl.load(X_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(x * x, axis=0) / D + EPS)
        w = tl.load(W_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(Out_ptr + row * D + offs, (x * rstd * w).to(Out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _nvs_res_rmsnorm_kernel(
        X_ptr, Sub_ptr, W_ptr, NormOut_ptr, D: tl.constexpr, EPS: tl.constexpr, BLOCK_D: tl.constexpr
    ):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_D).to(tl.int64)
        mask = offs < D
        x = tl.load(X_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
        sub = tl.load(Sub_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
        h = x + sub
        tl.store(X_ptr + row * D + offs, h.to(X_ptr.dtype.element_ty), mask=mask)
        rstd = tl.rsqrt(tl.sum(h * h, axis=0) / D + EPS)
        w = tl.load(W_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(NormOut_ptr + row * D + offs, (h * rstd * w).to(NormOut_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _nvs_qkv_to_bhsd_tail_kernel(
        QKV_ptr,
        Q_out_ptr,
        K_buf_ptr,
        V_buf_ptr,
        sqkv_r,
        sq_b,
        sq_h,
        sq_s,
        sk_b,
        sk_h,
        sk_s,
        sv_b,
        sv_h,
        sv_s,
        S,
        H,
        pos,
        HEAD_DIM: tl.constexpr,
    ):
        pid_bs = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        b = pid_bs // S
        s = pid_bs % S
        inner = H * HEAD_DIM
        o = tl.arange(0, HEAD_DIM).to(tl.int64)

        row_ptr = QKV_ptr + pid_bs * sqkv_r
        q = tl.load(row_ptr + h * HEAD_DIM + o)
        k = tl.load(row_ptr + inner + h * HEAD_DIM + o)
        v = tl.load(row_ptr + 2 * inner + h * HEAD_DIM + o)

        s_dst = pos.to(tl.int64) + s
        tl.store(Q_out_ptr + b * sq_b + h * sq_h + s * sq_s + o, q)
        tl.store(K_buf_ptr + b * sk_b + h * sk_h + s_dst * sk_s + o, k)
        tl.store(V_buf_ptr + b * sv_b + h * sv_h + s_dst * sv_s + o, v)

    @triton.jit
    def _nvs_bhsd_to_bsd_kernel(In_ptr, Out_ptr, N_rows, H, S, HEAD_DIM: tl.constexpr, BLOCK_R: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        rows = pid * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
        mask_r = rows < N_rows
        o = tl.arange(0, HEAD_DIM).to(tl.int64)
        hs = H * S
        b = rows // hs
        rem = rows - b * hs
        h = rem // S
        s = rem - h * S
        val = tl.load(In_ptr + rows[:, None] * HEAD_DIM + o[None, :], mask=mask_r[:, None], other=0.0)
        dst = (b * S + s) * H + h
        tl.store(Out_ptr + dst[:, None] * HEAD_DIM + o[None, :], val, mask=mask_r[:, None])

    @triton.jit
    def _nvs_swiglu_kernel(In_ptr, Out_ptr, M, BLOCK_M: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        pid_m = tl.program_id(1).to(tl.int64)
        offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        mask = offs < M
        base = In_ptr + row * (2 * M)
        g = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(base + M + offs, mask=mask, other=0.0).to(tl.float32)
        out = (g * tl.sigmoid(g)) * u
        tl.store(Out_ptr + row * M + offs, out.to(Out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _nvs_merge_lse_inplace_kernel(
        O_acc_ptr,
        LSE_acc_ptr,
        O_new_ptr,
        LSE_new_ptr,
        N_rows,
        HEAD_DIM: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        rows = pid * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
        mask_r = rows < N_rows
        offs_d = tl.arange(0, HEAD_DIM).to(tl.int64)

        lse1 = tl.load(LSE_acc_ptr + rows, mask=mask_r, other=float("-inf")).to(tl.float32)
        lse2 = tl.load(LSE_new_ptr + rows, mask=mask_r, other=float("-inf")).to(tl.float32)
        m = tl.maximum(lse1, lse2)
        w1_raw = tl.exp(lse1 - m)
        w2_raw = tl.exp(lse2 - m)
        z = tl.maximum(w1_raw + w2_raw, 1e-30)
        inv_z = 1.0 / z
        tl.store(LSE_acc_ptr + rows, m + tl.log(z), mask=mask_r)

        w1 = w1_raw * inv_z
        w2 = w2_raw * inv_z
        o1 = tl.load(O_acc_ptr + rows[:, None] * HEAD_DIM + offs_d[None, :], mask=mask_r[:, None], other=0.0).to(
            tl.float32
        )
        o2 = tl.load(O_new_ptr + rows[:, None] * HEAD_DIM + offs_d[None, :], mask=mask_r[:, None], other=0.0).to(
            tl.float32
        )
        out = (w1[:, None] * o1 + w2[:, None] * o2).to(O_acc_ptr.dtype.element_ty)
        tl.store(O_acc_ptr + rows[:, None] * HEAD_DIM + offs_d[None, :], out, mask=mask_r[:, None])


def triton_nvs_rmsnorm(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    if HAS_TRITON and x.is_cuda:
        n_rows = x.numel() // x.shape[-1]
        d = x.shape[-1]
        _nvs_rmsnorm_kernel[(n_rows,)](x, w, out, D=d, EPS=eps, BLOCK_D=triton.next_power_of_2(d), num_warps=4)
        return out
    xf = x.float()
    rstd = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps)
    out.copy_((xf * rstd * w.float()).to(out.dtype))
    return out


def triton_nvs_res_rmsnorm(
    x_inplace: torch.Tensor, sub: torch.Tensor, w: torch.Tensor, out: torch.Tensor, eps: float = 1e-5
) -> torch.Tensor:
    if HAS_TRITON and x_inplace.is_cuda:
        n_rows = x_inplace.numel() // x_inplace.shape[-1]
        d = x_inplace.shape[-1]
        _nvs_res_rmsnorm_kernel[(n_rows,)](
            x_inplace, sub, w, out, D=d, EPS=eps, BLOCK_D=triton.next_power_of_2(d), num_warps=4
        )
        return out
    h = x_inplace.float() + sub.float()
    x_inplace.copy_(h.to(x_inplace.dtype))
    rstd = torch.rsqrt((h * h).mean(dim=-1, keepdim=True) + eps)
    out.copy_((h * rstd * w.float()).to(out.dtype))
    return out


def triton_nvs_qkv_tail(
    qkv: torch.Tensor, q_out: torch.Tensor, k_buf: torch.Tensor, v_buf: torch.Tensor, pos: int
) -> None:
    B, S, three_inner = qkv.shape
    H = q_out.shape[1]
    D = q_out.shape[3]
    if HAS_TRITON and qkv.is_cuda and (D & (D - 1)) == 0:
        _nvs_qkv_to_bhsd_tail_kernel[(B * S, H)](
            qkv,
            q_out,
            k_buf,
            v_buf,
            three_inner,
            q_out.stride(0),
            q_out.stride(1),
            q_out.stride(2),
            k_buf.stride(0),
            k_buf.stride(1),
            k_buf.stride(2),
            v_buf.stride(0),
            v_buf.stride(1),
            v_buf.stride(2),
            S,
            H,
            pos,
            HEAD_DIM=D,
            num_warps=2,
        )
        return
    q_raw, k_raw, v_raw = qkv.chunk(3, dim=-1)
    q_out.copy_(q_raw.unflatten(-1, (H, D)).transpose(1, 2))
    k_buf[:, :, pos : pos + S, :].copy_(k_raw.unflatten(-1, (H, D)).transpose(1, 2))
    v_buf[:, :, pos : pos + S, :].copy_(v_raw.unflatten(-1, (H, D)).transpose(1, 2))


def triton_nvs_bhsd_to_bsd(x_bhsd: torch.Tensor, out_bsd: torch.Tensor) -> torch.Tensor:
    B, H, S, D = x_bhsd.shape
    if HAS_TRITON and x_bhsd.is_cuda and (D & (D - 1)) == 0:
        n_rows = B * H * S
        _nvs_bhsd_to_bsd_kernel[(triton.cdiv(n_rows, 32),)](
            x_bhsd, out_bsd, n_rows, H, S, HEAD_DIM=D, BLOCK_R=32, num_warps=4
        )
        return out_bsd
    out_bsd.copy_(x_bhsd.transpose(1, 2).reshape(B, S, H * D).to(out_bsd.dtype))
    return out_bsd


def triton_nvs_swiglu(gu: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    if HAS_TRITON and gu.is_cuda:
        n_rows = gu.numel() // gu.shape[-1]
        m = gu.shape[-1] // 2
        _nvs_swiglu_kernel[(n_rows, triton.cdiv(m, 256))](gu, out, m, BLOCK_M=256, num_warps=4)
        return out
    g, u = gu.chunk(2, dim=-1)
    out.copy_((F.silu(g.float()) * u.float()).to(out.dtype))
    return out


class NVSTurboWorkspace:
    """Zero-allocation reusable scratchpad for 3D LastKV-NVS Turbo inference."""

    def __init__(self) -> None:
        self._bufs: dict[str, torch.Tensor] = {}

    def _get(self, key: str, shape: tuple[int, ...], dev: torch.device, dt: torch.dtype) -> torch.Tensor:
        t = self._bufs.get(key)
        need = 1
        for d in shape:
            need *= d
        if t is None or t.device != dev or t.dtype != dt or t.numel() < need:
            t = torch.empty(shape, device=dev, dtype=dt)
            self._bufs[key] = t
            return t
        return t.view(-1)[:need].view(shape)

    def clear(self) -> None:
        self._bufs.clear()


def _sdpa_large_ctx_bhsd(
    q_bhsd: torch.Tensor,
    k_view: torch.Tensor,
    v_view: torch.Tensor,
    ws: NVSTurboWorkspace,
    tile_kv: int = 262144,
) -> torch.Tensor:
    """Exact symmetric attention supporting >1M-token / 64-bit-stride 3D contexts."""
    B, H, S_q, HD = q_bhsd.shape
    S_kv = k_view.shape[2]
    need_tiled = (S_kv > 1_048_576) or (k_view.stride(0) >= (1 << 31) - 1) or (v_view.stride(0) >= (1 << 31) - 1)
    if not need_tiled:
        return F.scaled_dot_product_attention(q_bhsd, k_view, v_view, dropout_p=0.0)

    o_acc = None
    lse_acc = None
    need_copy_tile = (k_view.stride(0) >= (1 << 31) - 1) or (v_view.stride(0) >= (1 << 31) - 1)
    n_rows = B * H * S_q
    BLOCK_R = 16
    for start in range(0, S_kv, tile_kv):
        end = min(start + tile_kv, S_kv)
        t_len = end - start
        kt = k_view[:, :, start:end, :]
        vt = v_view[:, :, start:end, :]
        if need_copy_tile:
            kt_buf = ws._get("nvs_kt", (B, H, t_len, HD), q_bhsd.device, q_bhsd.dtype)
            vt_buf = ws._get("nvs_vt", (B, H, t_len, HD), q_bhsd.device, q_bhsd.dtype)
            kt_buf.copy_(kt)
            vt_buf.copy_(vt)
            kt, vt = kt_buf, vt_buf
        if q_bhsd.is_cuda and q_bhsd.dtype in (torch.bfloat16, torch.float16):
            o_t, lse_t, *_ = torch.ops.aten._scaled_dot_product_cudnn_attention(
                q_bhsd,
                kt,
                vt,
                attn_bias=None,
                compute_log_sumexp=True,
                dropout_p=0.0,
                is_causal=False,
            )
            lse_t = lse_t.squeeze(-1).contiguous()
        else:
            scale = 1.0 / math.sqrt(HD)
            scores = torch.matmul(q_bhsd.float(), kt.float().transpose(-2, -1)) * scale
            lse_t = torch.logsumexp(scores, dim=-1).contiguous()
            o_t = torch.matmul(torch.exp(scores - lse_t.unsqueeze(-1)), vt.float()).to(q_bhsd.dtype)

        if o_acc is None:
            o_acc, lse_acc = o_t, lse_t
        elif HAS_TRITON and q_bhsd.is_cuda:
            _nvs_merge_lse_inplace_kernel[(triton.cdiv(n_rows, BLOCK_R),)](
                o_acc, lse_acc, o_t, lse_t, n_rows, HEAD_DIM=HD, BLOCK_R=BLOCK_R, num_warps=4
            )
        else:
            m = torch.maximum(lse_acc, lse_t)
            w1 = torch.exp(lse_acc - m)
            w2 = torch.exp(lse_t - m)
            z = (w1 + w2).clamp_min(1e-30)
            lse_acc.copy_(m + torch.log(z))
            o_acc.copy_(((w1 / z).unsqueeze(-1) * o_acc.float() + (w2 / z).unsqueeze(-1) * o_t.float()).to(o_acc.dtype))
    return o_acc


class _NVSTurboBlock(nn.Module):
    def __init__(self, config: NVSConfig, tp_size: int = 1, tp_group=None) -> None:
        super().__init__()
        d = config.dim
        total_heads = d // config.head_dim
        if total_heads % tp_size != 0:
            raise ValueError(f"num_heads ({total_heads}) must be divisible by tp_size ({tp_size})")
        if (d * config.inter_multi) % tp_size != 0:
            raise ValueError(f"mlp_hidden ({d * config.inter_multi}) must be divisible by tp_size ({tp_size})")
        self.tp_size = tp_size
        self.tp_group = tp_group
        self.head_dim = config.head_dim
        self.heads = total_heads // tp_size
        self.inner = self.heads * self.head_dim
        hidden = (d * config.inter_multi) // tp_size

        self.ln_attn = nn.RMSNorm(d, eps=1e-5)
        self.to_q = nn.Linear(d, self.inner, bias=False)
        self.to_kv = nn.Linear(d, 2 * self.inner, bias=False)
        self.to_out = nn.Linear(self.inner, d, bias=False)
        self.ln_mlp = nn.RMSNorm(d, eps=1e-5)
        self.gate = nn.Linear(d, hidden, bias=False)
        self.up = nn.Linear(d, hidden, bias=False)
        self.down = nn.Linear(hidden, d, bias=False)

        self.w_qkv: torch.Tensor | None = None
        self.w_gu: torch.Tensor | None = None

    @torch.no_grad()
    def pack_turbo(self) -> None:
        if self.w_qkv is None:
            self.w_qkv = torch.cat([self.to_q.weight.data, self.to_kv.weight.data], dim=0).contiguous()
            self.to_q.weight = nn.Parameter(self.w_qkv[: self.inner], requires_grad=False)
            self.to_kv.weight = nn.Parameter(self.w_qkv[self.inner :], requires_grad=False)
        if self.w_gu is None:
            h = self.gate.weight.shape[0]
            self.w_gu = torch.cat([self.gate.weight.data, self.up.weight.data], dim=0).contiguous()
            self.gate.weight = nn.Parameter(self.w_gu[:h], requires_grad=False)
            self.up.weight = nn.Parameter(self.w_gu[h:], requires_grad=False)

    @torch.no_grad()
    def unpack_turbo(self) -> None:
        if self.w_qkv is not None:
            self.to_q.weight = nn.Parameter(self.to_q.weight.detach().clone(), requires_grad=True)
            self.to_kv.weight = nn.Parameter(self.to_kv.weight.detach().clone(), requires_grad=True)
            self.w_qkv = None
        if self.w_gu is not None:
            self.gate.weight = nn.Parameter(self.gate.weight.detach().clone(), requires_grad=True)
            self.up.weight = nn.Parameter(self.up.weight.detach().clone(), requires_grad=True)
            self.w_gu = None


class NVSTurboModel(nn.Module):
    """High-throughput 3D LastKV-NVS inference engine supporting TP=1, 2, 4, Triton kernels, and CUDA Graphs."""

    def __init__(self, config: NVSConfig, tp_size: int = 1, tp_rank: int = 0, tp_group=None) -> None:
        super().__init__()
        self.config = config
        self.tp_size = int(tp_size)
        self.tp_rank = int(tp_rank)
        self.tp_group = tp_group
        c = config
        self.image_tokenizer = nn.Sequential(
            _Patchify(c.patch_size), nn.Linear(12 * c.patch_size**2, c.dim, bias=False)
        )
        self.transformer_input_layernorm = nn.LayerNorm(c.dim, bias=False)
        self.blocks = nn.ModuleList(
            [_NVSTurboBlock(c, tp_size=self.tp_size, tp_group=tp_group) for _ in range(c.layers)]
        )
        self.image_token_decoder = nn.Sequential(
            nn.LayerNorm(c.dim, bias=False),
            nn.Linear(c.dim, c.patch_size**2 * 3, bias=False),
            _Unpatchify(c.image_size, c.patch_size),
            nn.Sigmoid(),
        )
        self.ws = NVSTurboWorkspace()
        self._turbo_prepared: bool = False
        self._w_tok_ray: torch.Tensor | None = None
        self._patch_grid_xy: tuple[torch.Tensor, torch.Tensor] | None = None

    @torch.no_grad()
    def prepare_turbo(self) -> "NVSTurboModel":
        dev = next(self.parameters()).device
        size = self.config.image_size
        p = self.config.patch_size
        for blk in self.blocks:
            blk.pack_turbo()
        idx = [pix * 12 + ch for pix in range(p * p) for ch in range(9)]
        idx_t = torch.tensor(idx, device=dev, dtype=torch.long)
        self._w_tok_ray = self.image_tokenizer[1].weight.data.index_select(1, idx_t).contiguous()
        y, x = torch.meshgrid(
            torch.arange(size, device=dev, dtype=torch.float32),
            torch.arange(size, device=dev, dtype=torch.float32),
            indexing="ij",
        )
        g = size // p
        xp = (x + 0.5).reshape(g, p, g, p).permute(0, 2, 1, 3).reshape(1, g * g * p * p).contiguous()
        yp = (y + 0.5).reshape(g, p, g, p).permute(0, 2, 1, 3).reshape(1, g * g * p * p).contiguous()
        self._patch_grid_xy = (xp, yp)
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        self._turbo_prepared = True
        return self

    @torch.no_grad()
    def unprepare_turbo(self) -> "NVSTurboModel":
        for blk in self.blocks:
            blk.unpack_turbo()
        self._w_tok_ray = None
        self._patch_grid_xy = None
        self.ws.clear()
        self._turbo_prepared = False
        return self

    def train(self, mode: bool = True) -> "NVSTurboModel":
        if mode and self._turbo_prepared:
            self.unprepare_turbo()
        return super().train(mode)

    @classmethod
    @torch.no_grad()
    def from_nvs_model(
        cls,
        nvs_model: LastKVNVSModel,
        *,
        tp_size: int = 1,
        tp_rank: int = 0,
        tp_group=None,
    ) -> "NVSTurboModel":
        """Create a (potentially TP-sharded) ``NVSTurboModel`` from an existing ``LastKVNVSModel``."""
        param = nvs_model.image_tokenizer[1].weight
        turbo = cls(nvs_model.config, tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group).to(
            device=param.device, dtype=param.dtype
        )
        turbo.image_tokenizer[1].weight.copy_(nvs_model.image_tokenizer[1].weight)
        turbo.transformer_input_layernorm.weight.copy_(nvs_model.transformer_input_layernorm.weight)
        turbo.image_token_decoder[0].weight.copy_(nvs_model.image_token_decoder[0].weight)
        turbo.image_token_decoder[1].weight.copy_(nvs_model.image_token_decoder[1].weight)

        for dst_blk, src_blk in zip(turbo.blocks, nvs_model.transformer_blocks.blocks):
            dst_blk.ln_attn.weight.copy_(src_blk.ln_attn.weight)
            dst_blk.ln_mlp.weight.copy_(src_blk.ln_mlp.weight)
            if tp_size == 1:
                dst_blk.to_q.weight.copy_(src_blk.self_attention.to_q.weight)
                dst_blk.to_kv.weight.copy_(src_blk.self_attention.to_kv.weight)
                dst_blk.to_out.weight.copy_(src_blk.self_attention.to_out.weight)
                dst_blk.gate.weight.copy_(src_blk.mlp.gate.weight)
                dst_blk.up.weight.copy_(src_blk.mlp.up.weight)
                dst_blk.down.weight.copy_(src_blk.mlp.down.weight)
            else:
                q_c = src_blk.self_attention.to_q.weight.shape[0] // tp_size
                dst_blk.to_q.weight.copy_(src_blk.self_attention.to_q.weight[tp_rank * q_c : (tp_rank + 1) * q_c])
                k_full, v_full = src_blk.self_attention.to_kv.weight.chunk(2, dim=0)
                kv_c = k_full.shape[0] // tp_size
                dst_blk.to_kv.weight.copy_(
                    torch.cat(
                        [k_full[tp_rank * kv_c : (tp_rank + 1) * kv_c], v_full[tp_rank * kv_c : (tp_rank + 1) * kv_c]],
                        dim=0,
                    )
                )
                o_c = src_blk.self_attention.to_out.weight.shape[1] // tp_size
                dst_blk.to_out.weight.copy_(src_blk.self_attention.to_out.weight[:, tp_rank * o_c : (tp_rank + 1) * o_c])

                m_c = src_blk.mlp.gate.weight.shape[0] // tp_size
                dst_blk.gate.weight.copy_(src_blk.mlp.gate.weight[tp_rank * m_c : (tp_rank + 1) * m_c])
                dst_blk.up.weight.copy_(src_blk.mlp.up.weight[tp_rank * m_c : (tp_rank + 1) * m_c])
                dst_blk.down.weight.copy_(src_blk.mlp.down.weight[:, tp_rank * m_c : (tp_rank + 1) * m_c])
        return turbo.eval()

    @classmethod
    def from_pretrained(
        cls,
        repo_or_dir: str,
        *,
        config: NVSConfig | None = None,
        domain: str | None = None,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.bfloat16,
        tp_size: int = 1,
        tp_rank: int = 0,
        tp_group=None,
    ) -> "NVSTurboModel":
        base = LastKVNVSModel.from_pretrained(
            repo_or_dir, config=config, domain=domain, device=device, dtype=dtype
        )
        turbo = cls.from_nvs_model(base, tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group)
        del base
        return turbo.prepare_turbo()

    def tokens_ref(self, intrinsics: torch.Tensor, c2w: torch.Tensor, image: torch.Tensor | None = None) -> torch.Tensor:
        size = self.config.image_size
        origins, directions = compute_rays(intrinsics, c2w, size, size)
        rgb = torch.zeros_like(origins) if image is None else image * 2.0 - 1.0
        posed = torch.cat((origins, directions, torch.cross(origins, directions, dim=2), rgb), dim=2)
        dtype = self.image_tokenizer[1].weight.dtype
        return self.transformer_input_layernorm(self.image_tokenizer(posed.to(dtype)))

    def tokens_target_turbo(self, intrinsics: torch.Tensor, c2w: torch.Tensor) -> torch.Tensor:
        """Exact zero-RGB target Plucker-ray tokenizer directly in patch order (0 7D permute, 25% less GEMM)."""
        if not self._turbo_prepared:
            self.prepare_turbo()
        B = intrinsics.shape[0]
        intr = intrinsics.reshape(B, 4)
        c2w_f = c2w.reshape(B, 4, 4)
        xp, yp = self._patch_grid_xy
        x = (xp - intr[:, 2:3]) / intr[:, 0:1]
        y = (yp - intr[:, 3:4]) / intr[:, 1:2]
        dirs = c2w_f[:, :3, :3] @ torch.stack((x, y, torch.ones_like(x)), dim=1)
        dirs = dirs / dirs.norm(dim=1, keepdim=True)
        orig = c2w_f[:, :3, 3:4].expand_as(dirs)
        cross = torch.cross(orig, dirs, dim=1)
        g = self.config.image_size // self.config.patch_size
        p = self.config.patch_size
        rays9 = torch.cat((orig, dirs, cross), dim=1).transpose(1, 2).reshape(B, g * g, p * p * 9)
        dt = self._w_tok_ray.dtype
        return self.transformer_input_layernorm(F.linear(rays9.to(dt), self._w_tok_ray))

    @torch.no_grad()
    def forward_lastkv_ref(self, tok: torch.Tensor, cache: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        x = tok
        for blk in self.blocks:
            mem = blk.ln_attn(x)
            q = blk.to_q(mem).unflatten(-1, (blk.heads, blk.head_dim)).transpose(1, 2)
            kv = blk.to_kv(mem).unflatten(-1, (2, blk.heads, blk.head_dim))
            k, v = kv.unbind(dim=2)
            k = torch.cat((cache[0], k.transpose(1, 2)), dim=2)
            v = torch.cat((cache[1], v.transpose(1, 2)), dim=2)
            o = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
            o = blk.to_out(o.transpose(1, 2).flatten(-2))
            if self.tp_size > 1:
                dist.all_reduce(o, op=dist.ReduceOp.SUM, group=self.tp_group)
            x = x + o
            m = blk.ln_mlp(x)
            m = blk.down(F.silu(blk.gate(m)) * blk.up(m))
            if self.tp_size > 1:
                dist.all_reduce(m, op=dist.ReduceOp.SUM, group=self.tp_group)
            x = x + m
        return x

    @torch.no_grad()
    def decode_patches_turbo(self, x: torch.Tensor) -> torch.Tensor:
        """Decode arbitrary S_q target patch tokens ``(B, S_q, D)`` -> RGB patches ``(B, S_q, p*p*3)``."""
        return torch.sigmoid(self.image_token_decoder[1](self.image_token_decoder[0](x)))

    @torch.no_grad()
    def forward_lastkv_turbo(
        self, tok: torch.Tensor, k_buf: torch.Tensor, v_buf: torch.Tensor, pos: int
    ) -> torch.Tensor:
        if not self._turbo_prepared:
            self.prepare_turbo()
        B, S, D = tok.shape
        dev, dt = tok.device, tok.dtype
        ws = self.ws
        H = self.blocks[0].heads
        HD = self.blocks[0].head_dim
        inner = H * HD
        mlp_h = self.blocks[0].down.weight.shape[1]

        x = tok.clone()
        norm_buf = ws._get("norm", (B, S, D), dev, dt)
        qkv_buf = ws._get("qkv", (B, S, 3 * inner), dev, dt)
        q_bhsd = ws._get("qb", (B, H, S, HD), dev, dt)
        attn_bsd = ws._get("absd", (B, S, inner), dev, dt)
        sub_buf = ws._get("sub", (B, S, D), dev, dt)
        gu_buf = ws._get("gu", (B, S, 2 * mlp_h), dev, dt)
        mid_buf = ws._get("mid", (B, S, mlp_h), dev, dt)

        k_view = k_buf[:, :, : pos + S, :]
        v_view = v_buf[:, :, : pos + S, :]

        for blk in self.blocks:
            triton_nvs_rmsnorm(x, blk.ln_attn.weight, norm_buf)
            torch.matmul(norm_buf, blk.w_qkv.t(), out=qkv_buf)
            triton_nvs_qkv_tail(qkv_buf, q_bhsd, k_buf, v_buf, pos)
            o_bhsd = _sdpa_large_ctx_bhsd(q_bhsd, k_view, v_view, ws)
            triton_nvs_bhsd_to_bsd(o_bhsd, attn_bsd)
            torch.matmul(attn_bsd, blk.to_out.weight.t(), out=sub_buf)
            if self.tp_size > 1:
                dist.all_reduce(sub_buf, op=dist.ReduceOp.SUM, group=self.tp_group)
            triton_nvs_res_rmsnorm(x, sub_buf, blk.ln_mlp.weight, norm_buf)
            torch.matmul(norm_buf, blk.w_gu.t(), out=gu_buf)
            triton_nvs_swiglu(gu_buf, mid_buf)
            torch.matmul(mid_buf, blk.down.weight.t(), out=sub_buf)
            if self.tp_size > 1:
                dist.all_reduce(sub_buf, op=dist.ReduceOp.SUM, group=self.tp_group)
            x.add_(sub_buf)
        return x

    @torch.no_grad()
    def forward_fullkv_ref(
        self, tok: torch.Tensor, caches: list[tuple[torch.Tensor, torch.Tensor]]
    ) -> torch.Tensor:
        x = tok
        for i, blk in enumerate(self.blocks):
            mem = blk.ln_attn(x)
            q = blk.to_q(mem).unflatten(-1, (blk.heads, blk.head_dim)).transpose(1, 2)
            kv = blk.to_kv(mem).unflatten(-1, (2, blk.heads, blk.head_dim))
            k, v = kv.unbind(dim=2)
            k = torch.cat((caches[i][0], k.transpose(1, 2)), dim=2)
            v = torch.cat((caches[i][1], v.transpose(1, 2)), dim=2)
            o = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
            o = blk.to_out(o.transpose(1, 2).flatten(-2))
            if self.tp_size > 1:
                dist.all_reduce(o, op=dist.ReduceOp.SUM, group=self.tp_group)
            x = x + o
            m = blk.ln_mlp(x)
            m = blk.down(F.silu(blk.gate(m)) * blk.up(m))
            if self.tp_size > 1:
                dist.all_reduce(m, op=dist.ReduceOp.SUM, group=self.tp_group)
            x = x + m
        return x

    @torch.no_grad()
    def forward_fullkv_turbo(
        self,
        tok: torch.Tensor,
        k_bufs: list[torch.Tensor],
        v_bufs: list[torch.Tensor],
        pos: int,
        *,
        b0: int = 0,
        b1: int | None = None,
        compact_scratch: bool = False,
    ) -> torch.Tensor:
        """Exact symmetric 24-layer Full-KV Turbo using identical fused Triton kernels & packed GEMMs."""
        if not self._turbo_prepared:
            self.prepare_turbo()
        B, S, D = tok.shape
        dev, dt = tok.device, tok.dtype
        ws = self.ws
        H = self.blocks[0].heads
        HD = self.blocks[0].head_dim
        inner = H * HD
        mlp_h = self.blocks[0].down.weight.shape[1]
        if b1 is None:
            b1 = b0 + B

        x = tok.clone()
        norm_buf = ws._get("norm", (B, S, D), dev, dt)
        qkv_buf = ws._get("qkv", (B, S, 3 * inner), dev, dt)
        q_bhsd = ws._get("qb", (B, H, S, HD), dev, dt)
        attn_bsd = ws._get("absd", (B, S, inner), dev, dt)
        sub_buf = ws._get("sub", (B, S, D), dev, dt)
        gu_buf = ws._get("gu", (B, S, 2 * mlp_h), dev, dt)
        mid_buf = ws._get("mid", (B, S, mlp_h), dev, dt)

        ks = ws._get("ks_fcomp", (B, H, pos + S, HD), dev, dt) if compact_scratch else None
        vs = ws._get("vs_fcomp", (B, H, pos + S, HD), dev, dt) if compact_scratch else None

        for i, blk in enumerate(self.blocks):
            triton_nvs_rmsnorm(x, blk.ln_attn.weight, norm_buf)
            torch.matmul(norm_buf, blk.w_qkv.t(), out=qkv_buf)
            if compact_scratch:
                ks[:, :, :pos, :].copy_(k_bufs[i][b0:b1, :, :pos, :])
                vs[:, :, :pos, :].copy_(v_bufs[i][b0:b1, :, :pos, :])
                triton_nvs_qkv_tail(qkv_buf, q_bhsd, ks, vs, pos)
                o_bhsd = _sdpa_large_ctx_bhsd(q_bhsd, ks, vs, ws)
            else:
                kb_i = k_bufs[i][b0:b1]
                vb_i = v_bufs[i][b0:b1]
                triton_nvs_qkv_tail(qkv_buf, q_bhsd, kb_i, vb_i, pos)
                o_bhsd = _sdpa_large_ctx_bhsd(q_bhsd, kb_i[:, :, : pos + S, :], vb_i[:, :, : pos + S, :], ws)
            triton_nvs_bhsd_to_bsd(o_bhsd, attn_bsd)
            torch.matmul(attn_bsd, blk.to_out.weight.t(), out=sub_buf)
            if self.tp_size > 1:
                dist.all_reduce(sub_buf, op=dist.ReduceOp.SUM, group=self.tp_group)
            triton_nvs_res_rmsnorm(x, sub_buf, blk.ln_mlp.weight, norm_buf)
            torch.matmul(norm_buf, blk.w_gu.t(), out=gu_buf)
            triton_nvs_swiglu(gu_buf, mid_buf)
            torch.matmul(mid_buf, blk.down.weight.t(), out=sub_buf)
            if self.tp_size > 1:
                dist.all_reduce(sub_buf, op=dist.ReduceOp.SUM, group=self.tp_group)
            x.add_(sub_buf)
        return x

    @torch.no_grad()
    def capture_target_cudagraph(
        self,
        intrinsics: torch.Tensor,
        c2w: torch.Tensor,
        k_buf: Any,
        v_buf: Any,
        pos: int,
        *,
        mode: str = "lastkv_turbo",
    ) -> tuple[torch.cuda.CUDAGraph, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Capture a full 24-layer CUDA Graph for target-view rendering (TP=1..4)."""
        if not self._turbo_prepared:
            self.prepare_turbo()
        dev = intrinsics.device
        s_intr = intrinsics.clone()
        s_c2w = c2w.clone()

        def _step() -> torch.Tensor:
            tok = self.tokens_target_turbo(s_intr, s_c2w)
            if mode == "lastkv_turbo":
                out_tok = self.forward_lastkv_turbo(tok, k_buf, v_buf, pos=pos)
            else:
                out_tok = self.forward_fullkv_turbo(tok, k_buf, v_buf, pos=pos)
            return self.image_token_decoder(out_tok).float()

        stream = torch.cuda.Stream(device=dev)
        stream.wait_stream(torch.cuda.current_stream(device=dev))
        with torch.cuda.stream(stream):
            for _ in range(3):
                _ = _step()
        torch.cuda.current_stream(device=dev).wait_stream(stream)
        if self.tp_size > 1:
            dist.barrier(group=self.tp_group)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            s_out = _step()
        g.replay()
        torch.cuda.synchronize(device=dev)
        return g, s_intr, s_c2w, s_out
