"""Multi-GPU Frozen-Teacher Deep-Chunk KL + Attn-MSE + CE Trainer for ``LastKV-Qwen3.5-4B`` (``8L -> 1L [L23]``).

Supports full-scale multi-node ``torchrun`` training (1..64 GPUs) with:
  - **100% Frozen Official Stock Teacher** (``--teacher-model-path``) so the Full-KV distillation
    target never drifts across stages.
  - **Inline FP32 Master-Weight AdamW** (``--fp32-master-opt``) eliminating BF16 mantissa underflow
    at conservative backbone learning rates (``3e-6 .. 2.5e-5``).
  - **Closed-Form Complex-RoPE + Real-NoPE/V Ridge-OLS Initialization** (``--ols-init``) aligning
    every consumer layer's ``PartialRoPEDualSubspaceAdapter`` to the donor ``L23`` subspace with
    variance-preserving Key-RMS restoration before step 1.
  - **Donor-Aware Two-Phase Continuous Annealing** (``--two-phase-anneal``): Phase 1 anneals
    earlier consumers (``L3..L19``) ``0 -> 1`` while holding trailing consumers (``L27, L31``) exact;
    Phase 2 anneals trailing consumers ``0 -> 1``; Phase 3 trains pure ``1-KV``.
  - **Per-Consumer-Layer Deep-Zone Attention-Output Alignment MSE** (``--attn-loss-weight``) +
    memory-bounded ``O(chunk * V)`` exact ``(K+1)``-bucket Deep-Chunk Forward KL + CE anchor.
  - **Streaming Multi-Source Long-Context Corpus**: Arrow shards (``--arrow-dir``), pre-tokenized
    or text JSONL corpora (``--jsonl-glob`` / ``--data-jsonl``, supporting ``ids``, ``input_ids``,
    or ``text``), and on-the-fly pure-donor cross-chunk recall synthesis (``--recall-mix-ratio``:
    MK/MV/MQ NIAH, 4-hop Variable Tracking, and mid-turn dynamic tool-schema injection).
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from lastkv.models.qwen3_5.retrofit_qwen3_5 import (
    LastKVQwen3_5Config,
    LastKVQwen3_5Model,
    load_lastkv_qwen3_5,
    retrofit_qwen3_5,
)
from lastkv.train.losses_and_opd import extract_topk_teacher_logprobs_chunked

try:
    import pyarrow.ipc as pa_ipc
except Exception:
    pa_ipc = None


class FP32MasterAdamW:
    """Zero-spike rank-sharded FP32 master-weight AdamW for BF16 params (eliminates BF16 update underflow).

    When ``world_size > 1`` and ``torch.distributed`` is initialized, partitions FP32 master weights
    and Adam moments round-robin across ranks (``param_idx % world_size == rank``), reducing per-GPU
    optimizer memory by ``world_size``x (e.g. 48 GiB -> 6 GiB on 8 GPUs) and broadcasting updated
    parameters from each owner rank after ``step()``.
    """

    def __init__(
        self,
        param_groups: List[dict],
        betas: Tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        *,
        rank: int = 0,
        world_size: int = 1,
    ):
        self.betas = betas
        self.eps = eps
        self.rank = int(rank)
        self.world_size = max(1, int(world_size))
        self._step = 0
        self.param_groups: List[dict] = [dict(g) for g in param_groups]
        self._state: Dict[int, Dict[str, torch.Tensor]] = {}
        self._owner: Dict[int, int] = {}
        p_idx = 0
        for g in self.param_groups:
            for p in g["params"]:
                self._owner[id(p)] = p_idx % self.world_size
                p_idx += 1
        self._bf16_count = sum(
            1 for g in self.param_groups for p in g["params"] if p.dtype != torch.float32
        )
        self._owned_count = sum(
            1 for g in self.param_groups for p in g["params"] if self._owner[id(p)] == self.rank
        )

    def zero_grad(self, set_to_none: bool = True) -> None:
        for g in self.param_groups:
            for p in g["params"]:
                if set_to_none:
                    p.grad = None
                elif p.grad is not None:
                    p.grad.zero_()

    @torch.no_grad()
    def step(self) -> None:
        self._step += 1
        b1, b2 = self.betas
        bc1 = 1.0 - (b1 ** self._step)
        bc2 = 1.0 - (b2 ** self._step)
        inv_sqrt_bc2 = 1.0 / math.sqrt(bc2)
        use_dist = self.world_size > 1 and dist.is_initialized()
        for g in self.param_groups:
            lr = float(g["lr"])
            wd = float(g.get("weight_decay", 0.0))
            step_size = lr / bc1
            for p in g["params"]:
                pid = id(p)
                owner = self._owner.get(pid, 0)
                if p.grad is None:
                    continue
                if owner != self.rank:
                    p.grad = None
                    continue
                loc = p.data
                grad_f = p.grad.float()
                p.grad = None
                st = self._state.get(pid)
                if st is None:
                    st = {
                        "m": torch.zeros_like(loc, dtype=torch.float32),
                        "v": torch.zeros_like(loc, dtype=torch.float32),
                    }
                    if loc.dtype != torch.float32:
                        st["master"] = loc.detach().float().clone()
                    self._state[pid] = st
                w = st["master"] if "master" in st else loc
                m, v = st["m"], st["v"]
                if wd != 0.0:
                    w.mul_(1.0 - lr * wd)
                m.mul_(b1).add_(grad_f, alpha=1.0 - b1)
                v.mul_(b2).addcmul_(grad_f, grad_f, value=1.0 - b2)
                denom = v.sqrt().mul_(inv_sqrt_bc2).add_(self.eps)
                w.addcdiv_(m, denom, value=-step_size)
                if "master" in st:
                    loc.copy_(w.to(loc.dtype))
                del grad_f, denom
        if use_dist:
            for g in self.param_groups:
                for p in g["params"]:
                    dist.broadcast(p.data, src=self._owner.get(id(p), 0))


def _chunked_deep_topk_kl_and_ce(
    student_hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    target_ids: torch.Tensor,
    teacher_top_idx: torch.Tensor,
    teacher_top_lp: torch.Tensor,
    *,
    chunk_size: int = 2048,
    deep_chunk_weight: float = 4.0,
    ce_weight: float = 0.15,
    ce_chunk_tokens: int = 2048,
    token_weights: Optional[torch.Tensor] = None,
    ce_token_weights: Optional[torch.Tensor] = None,
    ignore_index: int = -100,
) -> Dict[str, torch.Tensor]:
    """Memory-bounded ``O(chunk * V)`` exact (K+1)-bucket Deep-Chunk Forward KL + masked CE loss."""
    B, S, H = student_hidden.shape
    device = student_hidden.device
    pos = torch.arange(S, device=device, dtype=torch.long).unsqueeze(0).expand(B, S)
    pos_w = torch.where(
        pos >= 2 * int(chunk_size),
        torch.full((B, S), float(deep_chunk_weight), device=device, dtype=torch.float32),
        torch.ones((B, S), device=device, dtype=torch.float32),
    )
    if token_weights is not None:
        pos_w = pos_w * token_weights.to(device=device, dtype=torch.float32)
    valid = (target_ids != ignore_index).float()
    w_flat = (pos_w * valid).reshape(-1)
    denom = w_flat.sum().clamp_min(1.0)

    if ce_token_weights is not None:
        cw_flat = (ce_token_weights.to(device=device, dtype=torch.float32) * valid).reshape(-1)
        ce_denom = cw_flat.sum().clamp_min(1.0)
        run_ce = bool(ce_weight > 0.0 and float(cw_flat.sum().item()) > 0.0)
    else:
        cw_flat = w_flat
        ce_denom = denom
        run_ce = bool(ce_weight > 0.0)

    h_flat = student_hidden.reshape(-1, H)
    y_flat = target_ids.reshape(-1)
    ti_flat = teacher_top_idx.reshape(-1, teacher_top_idx.size(-1))
    tl_flat = teacher_top_lp.reshape(-1, teacher_top_lp.size(-1))
    N = h_flat.size(0)

    kl_parts: List[torch.Tensor] = []
    ce_parts: List[torch.Tensor] = []
    deep_kl_parts: List[torch.Tensor] = []
    deep_w_total = torch.where(pos >= 2 * int(chunk_size), valid, torch.zeros_like(valid)).sum().clamp_min(1.0)
    is_deep_flat = (pos >= 2 * int(chunk_size)).reshape(-1).float() * valid.reshape(-1)

    def _chunk_fn(hc, yc, wc, cwc, dc, tic, tlc, w_lm):
        logits = F.linear(hc, w_lm).float()
        lse = torch.logsumexp(logits, dim=-1)
        s_top_lp = logits.gather(-1, tic.long()) - lse.unsqueeze(-1)
        tl_f = tlc.float()
        p_t = torch.exp(tl_f)
        p_t_rest = (1.0 - p_t.sum(dim=-1)).clamp_min(0.0)
        lp_t_rest = torch.log(p_t_rest.clamp_min(1e-12))
        p_s = torch.exp(s_top_lp)
        p_s_rest = (1.0 - p_s.sum(dim=-1)).clamp_min(1e-12)
        lp_s_rest = torch.log(p_s_rest)
        kl_tok = ((p_t * (tl_f - s_top_lp)).sum(dim=-1) + p_t_rest * (lp_t_rest - lp_s_rest)).clamp_min(0.0)
        kl_sum = (kl_tok * wc).sum()
        deep_kl_sum = (kl_tok.detach() * dc).sum()
        if run_ce:
            safe_y = torch.where(yc != ignore_index, yc, torch.zeros_like(yc))
            ce_tok = -(logits.gather(-1, safe_y.unsqueeze(-1)).squeeze(-1) - lse)
            ce_sum = (ce_tok * cwc).sum()
        else:
            ce_sum = kl_sum.new_zeros(())
        return kl_sum, ce_sum, deep_kl_sum

    for s in range(0, N, ce_chunk_tokens):
        e = min(s + ce_chunk_tokens, N)
        if torch.is_grad_enabled() and h_flat.requires_grad:
            ks, cs, dks = torch.utils.checkpoint.checkpoint(
                _chunk_fn,
                h_flat[s:e],
                y_flat[s:e],
                w_flat[s:e],
                cw_flat[s:e],
                is_deep_flat[s:e],
                ti_flat[s:e],
                tl_flat[s:e],
                lm_head_weight,
                use_reentrant=False,
            )
        else:
            ks, cs, dks = _chunk_fn(
                h_flat[s:e], y_flat[s:e], w_flat[s:e], cw_flat[s:e], is_deep_flat[s:e], ti_flat[s:e], tl_flat[s:e], lm_head_weight
            )
        kl_parts.append(ks)
        ce_parts.append(cs)
        deep_kl_parts.append(dks)

    kl_loss = torch.stack(kl_parts).sum() / denom
    ce_loss = torch.stack(ce_parts).sum() / ce_denom if run_ce else kl_loss.new_zeros(())
    deep_kl = torch.stack(deep_kl_parts).sum() / deep_w_total
    return {
        "loss": kl_loss + (float(ce_weight) * ce_loss if run_ce else 0.0),
        "kl_loss": kl_loss.detach(),
        "deep_kl": deep_kl.detach(),
        "ce_loss": ce_loss.detach(),
    }


def _configure_param_groups(
    model: LastKVQwen3_5Model,
    *,
    stage: str,
    unfreeze_mlp: bool = False,
    lr: float = 1.5e-5,
    adapter_lr_mult: float = 3.0,
    mkmv_lr: Optional[float] = None,
    dyn_lr: Optional[float] = None,
    donor_write_lr: Optional[float] = None,
    gdn_lr: Optional[float] = None,
    mlp_lr: Optional[float] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, int], int, int]:
    """Configure frozen/trainable modules with separate LRs (embed, lm_head, visual stay frozen)."""
    for p in model.parameters():
        p.requires_grad_(False)

    mkmv_params: List[torch.Tensor] = []
    dyn_params: List[torch.Tensor] = []
    donor_write_params: List[torch.Tensor] = []
    full_attn_params: List[torch.Tensor] = []
    gdn_params: List[torch.Tensor] = []
    mlp_params: List[torch.Tensor] = []

    for n, p in model.adapters.named_parameters():
        p.requires_grad_(True)
        if "dynq_" in n or "dyno_" in n:
            dyn_params.append(p)
        else:
            mkmv_params.append(p)

    if stage == "bus_only":
        for l_idx in model.donor_layers:
            layer = model.text_model.layers[l_idx]
            for sn, p in layer.self_attn.named_parameters():
                if any(k in sn for k in ("k_proj", "v_proj", "k_norm")):
                    p.requires_grad_(True)
                    donor_write_params.append(p)
    elif stage == "attn_bus":
        if donor_write_lr is None or float(donor_write_lr) > 0.0:
            for l_idx in model.donor_layers:
                layer = model.text_model.layers[l_idx]
                for sn, p in layer.self_attn.named_parameters():
                    if any(k in sn for k in ("k_proj", "v_proj", "k_norm")):
                        p.requires_grad_(True)
                        donor_write_params.append(p)
        for l_idx in sorted(model.consumer_to_donor.keys()):
            layer = model.text_model.layers[l_idx]
            for sn, p in layer.self_attn.named_parameters():
                if any(k in sn for k in ("q_proj", "q_norm", "o_proj")):
                    p.requires_grad_(True)
                    full_attn_params.append(p)
    elif stage in ("joint", "longcal"):
        for l_idx, layer in enumerate(model.text_model.layers):
            if model.layer_types[l_idx] == "full_attention":
                for sn, p in layer.self_attn.named_parameters():
                    p.requires_grad_(True)
                    if (
                        donor_write_lr is not None
                        and l_idx in model.donor_set
                        and any(k in sn for k in ("k_proj", "v_proj", "k_norm"))
                    ):
                        donor_write_params.append(p)
                    else:
                        full_attn_params.append(p)
            else:
                for p in layer.linear_attn.parameters():
                    p.requires_grad_(True)
                    gdn_params.append(p)
            if unfreeze_mlp and hasattr(layer, "mlp"):
                for p in layer.mlp.parameters():
                    p.requires_grad_(True)
                    mlp_params.append(p)

    # Explicitly assert visual tower, embed_tokens, and lm_head remain 100% frozen
    for n, p in model.named_parameters():
        if p.requires_grad and (".visual." in n or "embed_tokens" in n or "lm_head" in n):
            raise AssertionError(f"Frozen module leaked requires_grad=True: {n}")

    eff_mkmv_lr = float(mkmv_lr) if mkmv_lr is not None else float(lr * (adapter_lr_mult if stage not in ("adapters", "bus_only", "attn_bus") else 1.0))
    eff_dyn_lr = float(dyn_lr) if dyn_lr is not None else eff_mkmv_lr * 0.5
    eff_dw_lr = float(donor_write_lr) if donor_write_lr is not None else float(lr)
    eff_gdn_lr = float(gdn_lr) if gdn_lr is not None else float(lr)

    groups: List[Dict[str, Any]] = []
    if mkmv_params:
        groups.append({"params": mkmv_params, "lr": eff_mkmv_lr, "weight_decay": 0.0, "name": "mkmv"})
    if dyn_params:
        groups.append({"params": dyn_params, "lr": eff_dyn_lr, "weight_decay": 0.01, "name": "dyn_adapter"})
    if donor_write_params:
        groups.append({"params": donor_write_params, "lr": eff_dw_lr, "weight_decay": 0.0, "name": "donor_write_bus"})
    if full_attn_params:
        groups.append({"params": full_attn_params, "lr": float(lr), "weight_decay": 0.0, "name": "full_attn"})
    if gdn_params:
        groups.append({"params": gdn_params, "lr": eff_gdn_lr, "weight_decay": 0.0, "name": "gdn_attn"})
    if mlp_params:
        eff_mlp_lr = float(mlp_lr) if mlp_lr is not None else float(lr) * 0.5
        groups.append({"params": mlp_params, "lr": eff_mlp_lr, "weight_decay": 0.0, "name": "mlp"})

    counts = {g["name"]: sum(p.numel() for p in g["params"]) for g in groups}
    n_train = sum(counts.values())
    n_total = sum(p.numel() for p in model.parameters())
    return groups, counts, n_train, n_total


class MultiSourceLongDataStreamer:
    """Streams real Arrow shards + pre-tokenized/text JSONL trajectories + pure-donor recall synthesis."""

    def __init__(
        self,
        tokenizer: Any,
        *,
        seq_len: int,
        seed: int,
        arrow_dir: str = "",
        jsonl_glob: str = "",
        data_jsonl: str = "",
        eos_id: int = 248044,
    ) -> None:
        self.tok = tokenizer
        self.seq_len = int(seq_len)
        self.rng = random.Random(seed)
        self.eos_id = int(eos_id)
        self.arrow_files: List[str] = sorted(glob.glob(os.path.join(arrow_dir, "*.arrow"))) if arrow_dir else []

        jsonl_files: List[str] = []
        if jsonl_glob:
            for pat in jsonl_glob.split(","):
                pat = pat.strip()
                if pat:
                    jsonl_files.extend(sorted(glob.glob(pat)))
        if data_jsonl and os.path.isfile(data_jsonl):
            jsonl_files.append(data_jsonl)
        self.jsonl_files = sorted(set(jsonl_files))

        # Index byte offsets of JSONL lines so multi-GB JSONLs take <20 MB RAM and stream O(1)!
        self._jsonl_index: List[Tuple[str, int]] = []
        for fp in self.jsonl_files:
            with open(fp, "rb") as fh:
                while True:
                    off = fh.tell()
                    raw = fh.readline()
                    if not raw:
                        break
                    if raw.strip():
                        self._jsonl_index.append((fp, off))

        self._general_buf: List[int] = []
        self._im_start_id = self._safe_tok_id("<|im_start|>", 248045)
        self._im_end_id = self._safe_tok_id("<|im_end|>", 248046)
        self._think_start_id = self._safe_tok_id("<think>", 248068)
        self._think_end_id = self._safe_tok_id("</think>", 248069)
        asst_ids = self.tok.encode("assistant", add_special_tokens=False)
        self._asst_id = int(asst_ids[0]) if asst_ids else 77091

    def _safe_tok_id(self, tok_str: str, fallback: int) -> int:
        try:
            tid = self.tok.convert_tokens_to_ids(tok_str)
            if isinstance(tid, int) and tid >= 0:
                return tid
        except Exception:
            pass
        return fallback

    def _read_arrow_text(self) -> str:
        if not self.arrow_files or pa_ipc is None:
            return ""
        for _ in range(10):
            f = self.rng.choice(self.arrow_files)
            try:
                with pa_ipc.open_stream(f) as reader:
                    batches = list(reader)
                if not batches:
                    continue
                b = self.rng.choice(batches)
                col = "text" if "text" in b.schema.names else b.schema.names[0]
                s = str(b.column(col)[self.rng.randrange(b.num_rows)].as_py() or "")
                if len(s) > 1500:
                    return s
            except Exception:
                try:
                    with pa_ipc.open_file(f) as reader:
                        b = reader.get_batch(self.rng.randrange(reader.num_record_batches))
                    col = "text" if "text" in b.schema.names else b.schema.names[0]
                    s = str(b.column(col)[self.rng.randrange(b.num_rows)].as_py() or "")
                    if len(s) > 1500:
                        return s
                except Exception:
                    continue
        return ""

    def _read_jsonl_record(self) -> Tuple[List[int], Optional[List[float]]]:
        if not self._jsonl_index:
            return [], None
        for _ in range(24):
            fp, off = self.rng.choice(self._jsonl_index)
            try:
                with open(fp, "rb") as fh:
                    fh.seek(off)
                    obj = json.loads(fh.readline().decode("utf-8", errors="ignore"))
                # Filter out negative/failed trajectories when reward metadata is present
                if "reward" in obj and obj["reward"] is not None:
                    try:
                        if float(obj["reward"]) < 0.99:
                            continue
                    except Exception:
                        pass
                if "ids" in obj and isinstance(obj["ids"], list):
                    ids = [int(x) for x in obj["ids"]]
                elif "input_ids" in obj and isinstance(obj["input_ids"], list):
                    ids = [int(x) for x in obj["input_ids"]]
                elif "text" in obj and isinstance(obj["text"], str):
                    ids = self.tok.encode(obj["text"], add_special_tokens=False)
                else:
                    continue
                if len(ids) < 512:
                    continue
                raw_w = obj.get("weights")
                ws: Optional[List[float]] = None
                if isinstance(raw_w, list) and len(raw_w) in (len(ids) - 1, len(ids)):
                    ws = [float(v) for v in (raw_w[1:] if len(raw_w) == len(ids) else raw_w)]
                return ids, ws
            except Exception:
                continue
        return [], None

    def _read_jsonl_ids(self) -> List[int]:
        ids, _ = self._read_jsonl_record()
        return ids

    def _fill_general_ids(self, target_len: int) -> List[int]:
        out: List[int] = []
        while len(out) < target_len:
            if len(self._general_buf) < target_len:
                txt = self._read_arrow_text()
                if txt:
                    ids = self.tok.encode(txt[: target_len * 8], add_special_tokens=False)
                    if len(ids) > target_len:
                        max_off = len(ids) - target_len
                        off = max_off if self.rng.random() < 0.35 else self.rng.randint(0, max_off)
                        ids = ids[off : off + target_len]
                    self._general_buf.extend(ids)
                    self._general_buf.append(self.eos_id)
                else:
                    ids = self._read_jsonl_ids()
                    if not ids:
                        raise RuntimeError("No readable training records in --arrow-dir / --jsonl-glob / --data-jsonl")
                    self._general_buf.extend(ids)
                    self._general_buf.append(self.eos_id)
            take = min(target_len - len(out), len(self._general_buf))
            out.extend(self._general_buf[:take])
            del self._general_buf[:take]
        return out[:target_len]

    def _assistant_token_weights_and_ce(
        self,
        ids: List[int],
        ctx_weight: float,
        *,
        asst_weight: float = 1.0,
        think_boost_tokens: int = 0,
        think_boost_weight: float = 8.0,
        think_close_tokens: int = 0,
        think_close_weight: float = 12.0,
        answer_boost_weight: float = 1.0,
        onpolicy_answer_ce: bool = False,
    ) -> Tuple[List[float], List[float]]:
        """Weight assistant tokens, opening ``<think>`` tokens, closing ``</think>`` transition, and final answers.

        When ``onpolicy_answer_ce=True``, returns a CE mask that is ``1.0`` strictly on
        ``[</think> .. <|im_end|>]`` inside assistant turns that opened ``<think>``, and ``0.0``
        everywhere else (including inside ``<think>`` reasoning body, which stays 100% pure Forward KL).
        """
        n = len(ids)
        w = [float(ctx_weight)] * n
        ce = [0.0] * n
        in_asst = False
        asst_tok_pos = 0
        turn_start_idx = 0
        seen_think_start = False
        after_think_end = False
        eff_ans_w = max(float(asst_weight), float(answer_boost_weight))
        i = 0
        while i < n:
            tok_i = ids[i]
            if tok_i == self._im_start_id:
                in_asst = (i + 1 < n and ids[i + 1] == self._asst_id)
                asst_tok_pos = 0
                turn_start_idx = i
                seen_think_start = False
                after_think_end = False
            if in_asst:
                if tok_i == self._think_start_id:
                    seen_think_start = True
                if tok_i == self._think_end_id:
                    after_think_end = True
                    if think_close_tokens > 0 and seen_think_start:
                        lo_c = max(turn_start_idx + 2, i - int(think_close_tokens))
                        cw = float(think_close_weight)
                        for j in range(lo_c, i + 1):
                            if cw > w[j]:
                                w[j] = cw
                if asst_tok_pos < 2:
                    w[i] = float(ctx_weight)
                elif after_think_end:
                    w[i] = max(w[i], eff_ans_w)
                    if onpolicy_answer_ce and seen_think_start:
                        ce[i] = 1.0
                elif think_boost_tokens > 0 and 2 <= asst_tok_pos < 2 + think_boost_tokens:
                    w[i] = max(w[i], float(think_boost_weight))
                else:
                    w[i] = max(w[i], float(asst_weight))
                asst_tok_pos += 1
            if tok_i == self._im_end_id:
                in_asst = False
                seen_think_start = False
                after_think_end = False
            i += 1
        # Target at t+1 determines weight for logit at t
        w_next = w[1:]
        ce_next = ce[1:]
        if sum(1 for x in w_next if x > float(ctx_weight) + 1e-6) < 32:
            return [1.0] * (n - 1), [0.0] * (n - 1)
        return w_next, ce_next

    def _assistant_token_weights(
        self,
        ids: List[int],
        ctx_weight: float,
        *,
        asst_weight: float = 1.0,
        think_boost_tokens: int = 0,
        think_boost_weight: float = 8.0,
        answer_boost_weight: float = 1.0,
    ) -> List[float]:
        w_next, _ = self._assistant_token_weights_and_ce(
            ids,
            ctx_weight,
            asst_weight=asst_weight,
            think_boost_tokens=think_boost_tokens,
            think_boost_weight=think_boost_weight,
            answer_boost_weight=answer_boost_weight,
            onpolicy_answer_ce=False,
        )
        return w_next

    def _slice_preserve_head_and_asst_tail(self, ids: List[int], max_len: int) -> List[int]:
        """Middle-truncate long conversations while preserving sink head [0..1024) and final assistant turn."""
        if len(ids) <= max_len:
            return ids
        last_asst = -1
        for j in range(len(ids) - 2, -1, -1):
            if ids[j] == self._im_start_id and ids[j + 1] == self._asst_id:
                last_asst = j
                break
        if last_asst > 0:
            tail_len = len(ids) - last_asst
            if tail_len < max_len - 2048:
                ctx_budget = max_len - tail_len
                head_budget = max(1024, ctx_budget // 2)
                tail_ctx_budget = ctx_budget - head_budget
                if head_budget + tail_ctx_budget <= last_asst:
                    return ids[:head_budget] + ids[last_asst - tail_ctx_budget : last_asst] + ids[last_asst:]
        return ids[-max_len:]

    def _sample_pure_donor_recall(
        self,
        sink_tokens: int,
        chunk_size: int,
        recall_weight: float,
        *,
        think_boost_tokens: int = 0,
        think_boost_weight: float = 8.0,
    ) -> Tuple[List[int], List[float], List[float], str]:
        """Synthesize 6-task RULER + dynamic tool-schema pure-donor recall (100% bounded-thinking when think_boost_tokens > 0)."""
        L = self.seq_len
        base_ids = self._fill_general_ids(L)
        lo = sink_tokens + 64
        hi = max(lo + 512, L - chunk_size - 512)
        mode = self.rng.random()
        use_think = (self.rng.random() < 0.50)

        if mode < 0.28:
            # Mode A: Multi-Key / Multi-Query NIAH (14 needles including decoys across full donor depth)
            n_needles = self.rng.randint(10, 16)
            span = max(64, (hi - lo) // n_needles)
            needles: List[Tuple[str, str, str]] = []
            for ni in range(n_needles):
                adj = self.rng.choice(["amber", "cobalt", "crimson", "emerald", "ivory", "quartz", "silver", "velvet", "zealous", "topaz"])
                noun = self.rng.choice(["anchor", "beacon", "compass", "falcon", "harbor", "lantern", "meadow", "prism", "summit", "timber"])
                tag = f"{adj}-{noun}-{self.rng.randint(100,999)}"
                val = str(self.rng.randint(1000000, 9999999))
                snip = f"\nOne of the special magic numbers for {tag} is: {val}.\n"
                needles.append((tag, val, snip))
            ask_order = list(needles)
            self.rng.shuffle(ask_order)
            ask_order = ask_order[: self.rng.randint(1, 4)]
            if len(ask_order) == 1:
                t0, v0, _ = ask_order[0]
                q_body = f"What is the special magic number for {t0} mentioned in the provided text? Reply with ONLY the exact number."
                ans_final = v0
                think_body = f"Locate the magic number for {t0} in the text: found {v0}."
            else:
                q_body = (
                    "What are the special magic numbers for the following keys mentioned in the provided text: "
                    + ", ".join(t for t, _, _ in ask_order)
                    + "? Reply with ONLY the numbers in order, separated by commas."
                )
                ans_final = ", ".join(v for _, v, _ in ask_order)
                think_body = "Locate each requested key: " + "; ".join(f"{t}={v}" for t, v, _ in ask_order) + "."
            th = f"<think>\n{think_body}\n</think>\n" if use_think else "<think>\n</think>\n"
            q_str = f"\n<|im_start|>user\n{q_body}<|im_end|>\n<|im_start|>assistant\n"
            q_ids = self.tok.encode(q_str, add_special_tokens=False)
            th_ids = self.tok.encode(th, add_special_tokens=False)
            ans_payload_ids = self.tok.encode(f"{ans_final}<|im_end|>\n", add_special_tokens=False)
            a_ids = th_ids + ans_payload_ids
            tail = q_ids + a_ids
            seq = list(base_ids[: max(L - len(tail), 1)])
            for ni, (_, _, snip) in enumerate(needles):
                ins = self.tok.encode(snip, add_special_tokens=False)
                pos = min(lo + ni * span + self.rng.randint(0, max(span // 2, 1)), len(seq) - len(ins) - 1)
                if pos > 0:
                    seq[pos : pos + len(ins)] = ins
            tag_name = "RCL-MKMQ"
        elif mode < 0.44:
            # Mode B: Multi-Value NIAH (4 distinct values for the same key at 4 separated donor depths)
            key_name = f"{self.rng.choice(['solar','lunar','frost','coral','obsidian'])}-{self.rng.choice(['ridge','crest','grove','spire'])}-{self.rng.randint(100,999)}"
            vals = [str(self.rng.randint(1000000, 9999999)) for _ in range(4)]
            decoy_key = f"decoy-vault-{self.rng.randint(100,999)}"
            snips = [f"\nOne of the special magic numbers for {key_name} is: {v}.\n" for v in vals]
            snips.insert(2, f"\nOne of the special magic numbers for {decoy_key} is: {self.rng.randint(1000000,9999999)}.\n")
            span = max(64, (hi - lo) // len(snips))
            q_body = f"What are ALL the special magic numbers for {key_name} mentioned in the provided text? Reply with ONLY the numbers separated by commas."
            ans_final = ", ".join(vals)
            th = f"<think>\nCollect all four numbers for {key_name}: {ans_final}.\n</think>\n" if use_think else "<think>\n</think>\n"
            q_str = f"\n<|im_start|>user\n{q_body}<|im_end|>\n<|im_start|>assistant\n"
            q_ids = self.tok.encode(q_str, add_special_tokens=False)
            th_ids = self.tok.encode(th, add_special_tokens=False)
            ans_payload_ids = self.tok.encode(f"{ans_final}<|im_end|>\n", add_special_tokens=False)
            a_ids = th_ids + ans_payload_ids
            tail = q_ids + a_ids
            seq = list(base_ids[: max(L - len(tail), 1)])
            for si, snip in enumerate(snips):
                ins = self.tok.encode(snip, add_special_tokens=False)
                pos = min(lo + si * span + self.rng.randint(0, max(span // 3, 1)), len(seq) - len(ins) - 1)
                if pos > 0:
                    seq[pos : pos + len(ins)] = ins
            tag_name = "RCL-MV"
        elif mode < 0.72:
            # Mode C: 4-Hop Variable Tracking (RULER exact VAR XX## format + 6 decoy chains)
            val = str(self.rng.randint(10000, 99999))
            used = set()
            def _mk_var() -> str:
                while True:
                    v = f"{chr(self.rng.randint(65,90))}{chr(self.rng.randint(65,90))}{self.rng.randint(10,99)}"
                    if v not in used:
                        used.add(v)
                        return v
            chain = [_mk_var() for _ in range(4)]
            events: List[str] = [
                f"\nVAR {chain[0]} = {val}\n",
                f"\nVAR {chain[1]} = VAR {chain[0]}\n",
                f"\nVAR {chain[2]} = VAR {chain[1]}\n",
                f"\nVAR {chain[3]} = VAR {chain[2]}\n",
            ]
            for _ in range(6):
                dv = str(self.rng.randint(10000, 99999))
                if dv == val:
                    dv = str(int(val) + 1)
                d0, d1 = _mk_var(), _mk_var()
                events.insert(self.rng.randint(0, len(events)), f"\nVAR {d0} = {dv}\n")
                events.insert(self.rng.randint(0, len(events)), f"\nVAR {d1} = VAR {d0}\n")
            span = max(64, (hi - lo) // len(events))
            q_body = f"Find all variables that are assigned the value {val} in the text above. Reply with ONLY the variable names (e.g. VAR XX00) separated by commas."
            ans_final = ", ".join(f"VAR {v}" for v in chain)
            th = (
                f"<think>\nTrace {val}: VAR {chain[0]}={val} -> VAR {chain[1]} -> VAR {chain[2]} -> VAR {chain[3]}.\n</think>\n"
                if use_think else "<think>\n</think>\n"
            )
            q_str = f"\n<|im_start|>user\n{q_body}<|im_end|>\n<|im_start|>assistant\n"
            q_ids = self.tok.encode(q_str, add_special_tokens=False)
            th_ids = self.tok.encode(th, add_special_tokens=False)
            ans_payload_ids = self.tok.encode(f"{ans_final}<|im_end|>\n", add_special_tokens=False)
            a_ids = th_ids + ans_payload_ids
            tail = q_ids + a_ids
            seq = list(base_ids[: max(L - len(tail), 1)])
            for ei, snip in enumerate(events):
                ins = self.tok.encode(snip, add_special_tokens=False)
                pos = min(lo + ei * span + self.rng.randint(0, max(span // 3, 1)), len(seq) - len(ins) - 1)
                if pos > 0:
                    seq[pos : pos + len(ins)] = ins
            tag_name = "RCL-VT4"
        elif mode < 0.86:
            # Mode D: Common Word Frequency Extraction (CWE: 3 target words x 24 vs 20 distractors x 3)
            pool = [
                "albatross", "basilisk", "cinnabar", "diadem", "epilogue", "gossamer", "hyacinth", "indigo",
                "jonquil", "lichen", "madrigal", "nectar", "origami", "parapet", "quiver", "rosette",
                "safflower", "talisman", "umbrella", "vesper", "wisteria", "zeppelin", "anemone", "brigantine",
                "chalice", "dolphin", "estuary", "flamingo", "glacier", "halcyon",
            ]
            self.rng.shuffle(pool)
            targets = pool[:3]
            distractors = pool[3:23]
            occs = [w for w in targets for _ in range(24)] + [w for w in distractors for _ in range(3)]
            self.rng.shuffle(occs)
            span = max(32, (hi - lo) // len(occs))
            q_body = "What are the 3 most common special tag words appearing in [WORD: ...] markers in the text above? Reply with ONLY the 3 words separated by commas."
            ans_final = ", ".join(targets)
            th = f"<think>\nMost frequent marker words are {ans_final}.\n</think>\n" if use_think else "<think>\n</think>\n"
            q_str = f"\n<|im_start|>user\n{q_body}<|im_end|>\n<|im_start|>assistant\n"
            q_ids = self.tok.encode(q_str, add_special_tokens=False)
            th_ids = self.tok.encode(th, add_special_tokens=False)
            ans_payload_ids = self.tok.encode(f"{ans_final}<|im_end|>\n", add_special_tokens=False)
            a_ids = th_ids + ans_payload_ids
            tail = q_ids + a_ids
            seq = list(base_ids[: max(L - len(tail), 1)])
            for oi, w_str in enumerate(occs):
                ins = self.tok.encode(f" [WORD: {w_str}] ", add_special_tokens=False)
                pos = min(lo + oi * span + self.rng.randint(0, max(span // 2, 1)), len(seq) - len(ins) - 1)
                if pos > 0:
                    seq[pos : pos + len(ins)] = ins
            tag_name = "RCL-CWE"
        else:
            # Mode E: Mid-turn Dynamic Tool-Schema Injection (R01 BFCL multi-turn tool recall)
            t_name = f"dispatch_{self.rng.choice(['ledger','inventory','telemetry','audit','shipping'])}_{self.rng.randint(10,99)}"
            arg1 = self.rng.choice(["account_id", "batch_code", "cluster_key", "invoice_ref"])
            arg2 = self.rng.choice(["priority", "region", "mode"])
            v1 = f"ID-{self.rng.randint(1000,9999)}"
            v2 = self.rng.choice(["high", "eu-west", "strict", "fast"])
            schema_snip = (
                f"\n<|im_start|>user\nNew tool unlocked mid-session:\n<tools>\n"
                + json.dumps(
                    {
                        "type": "function",
                        "function": {
                            "name": t_name,
                            "description": f"Execute {t_name} with {arg1} and {arg2}.",
                            "parameters": {
                                "type": "object",
                                "properties": {arg1: {"type": "string"}, arg2: {"type": "string"}},
                                "required": [arg1, arg2],
                            },
                        },
                    }
                )
                + "\n</tools>\nPlease acknowledge and continue.<|im_end|>\n<|im_start|>assistant\nAcknowledged.<|im_end|>\n"
            )
            q_str = (
                f"\n<|im_start|>user\nNow invoke the newly unlocked tool `{t_name}` with {arg1}={v1} and {arg2}={v2}.<|im_end|>\n"
                f"<|im_start|>assistant\n"
            )
            th = f"<think>\nInvoke {t_name} with {arg1}={v1}, {arg2}={v2}.\n</think>\n" if use_think else "<think>\n</think>\n"
            q_ids = self.tok.encode(q_str, add_special_tokens=False)
            th_ids = self.tok.encode(th, add_special_tokens=False)
            ans_payload_ids = self.tok.encode(
                f"<tool_call>\n{json.dumps({'name': t_name, 'arguments': {arg1: v1, arg2: v2}})}\n</tool_call><|im_end|>\n",
                add_special_tokens=False,
            )
            a_ids = th_ids + ans_payload_ids
            tail = q_ids + a_ids
            seq = list(base_ids[: max(L - len(tail), 1)])
            ins = self.tok.encode(schema_snip, add_special_tokens=False)
            pos = self.rng.randint(lo, max(lo + 1, min(hi, len(seq) - len(ins) - 1)))
            if pos > 0 and pos + len(ins) < len(seq):
                seq[pos : pos + len(ins)] = ins
            tag_name = "RCL-TOOL"

        seq = (seq + tail)[:L]
        if len(seq) < L:
            seq.extend([self.eos_id] * (L - len(seq)))
        kl_w = [0.50] * (L - 1)
        ce_w = [0.0] * (L - 1)
        th_start = max(len(seq) - len(a_ids) - 1, 0)
        payload_start = max(len(seq) - len(ans_payload_ids) - 1, th_start)
        th_kl_w = float(think_boost_weight) if think_boost_tokens > 0 else 1.0
        for idx in range(th_start, payload_start):
            kl_w[idx] = th_kl_w
        for idx in range(payload_start, L - 1):
            kl_w[idx] = float(recall_weight)
            ce_w[idx] = 1.0
        return seq, kl_w, ce_w, tag_name

    def sample(
        self,
        *,
        device: torch.device,
        sink_tokens: int,
        chunk_size: int,
        recall_mix_ratio: float = 0.25,
        recall_weight: float = 6.0,
        agentic_ratio: float = 0.40,
        ctx_weight: float = 0.15,
        asst_think_weight: float = 3.0,
        think_boost_tokens: int = 0,
        think_boost_weight: float = 8.0,
        think_close_tokens: int = 0,
        think_close_weight: float = 12.0,
        answer_boost_weight: float = 1.0,
        rcl_only_ce: bool = False,
        onpolicy_answer_ce: bool = False,
        single_turn_long_agt: bool = False,
        align_agt_at_zero: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], str]:
        if recall_mix_ratio > 0.0 and self.rng.random() < recall_mix_ratio:
            seq, kl_w, ce_w, tag = self._sample_pure_donor_recall(
                sink_tokens,
                chunk_size,
                recall_weight,
                think_boost_tokens=think_boost_tokens,
                think_boost_weight=think_boost_weight,
            )
            return (
                torch.tensor([seq], dtype=torch.long, device=device),
                torch.tensor([kl_w], dtype=torch.float32, device=device),
                torch.tensor([ce_w], dtype=torch.float32, device=device),
                tag,
            )

        has_arrow = bool(self.arrow_files and pa_ipc is not None)
        has_jsonl = bool(self._jsonl_index)
        use_jsonl = has_jsonl and ((not has_arrow) or (self.rng.random() < agentic_ratio))

        if use_jsonl:
            ids0, raw_w0 = self._read_jsonl_record()
            if single_turn_long_agt and self.seq_len >= 65536:
                min_long = min(self.seq_len // 2, 49152)
                if len(ids0) < min_long:
                    best_ids, best_w = ids0, raw_w0
                    for _ in range(32):
                        cand_ids, cand_w = self._read_jsonl_record()
                        if len(cand_ids) > len(best_ids):
                            best_ids, best_w = cand_ids, cand_w
                        if len(best_ids) >= min_long:
                            break
                    ids0, raw_w0 = best_ids, best_w
            seq: List[int] = []
            ce_mask: List[float] = []
            valid_prefix_len: Optional[int] = None
            if ids0 and len(ids0) >= self.seq_len:
                # Preserve sink header [0..1024) + end of context + full assistant <think>...</think>answer tail!
                seq = self._slice_preserve_head_and_asst_tail(ids0, self.seq_len)
                ce_mask = [0.0] * (self.seq_len - 1)
            elif ids0 and (align_agt_at_zero or single_turn_long_agt or len(ids0) >= max(self.seq_len // 3, 8192)):
                pad_n = self.seq_len - len(ids0) - 1
                if align_agt_at_zero:
                    # Place trajectory at position 0 (real prompt inside sink [0..1024), clean GDN_state == 0)
                    # and zero-mask all trailing filler tokens so DDP seq_len stays uniform with zero gradient noise.
                    valid_prefix_len = len(ids0)
                    if pad_n > 0:
                        seq = ids0 + [self.eos_id] + self._fill_general_ids(pad_n)
                    else:
                        seq = ids0[: self.seq_len]
                else:
                    # Legacy behavior: prepend contiguous Arrow prefix
                    if pad_n > 0:
                        seq = self._fill_general_ids(pad_n) + [self.eos_id] + ids0
                    else:
                        seq = ids0[: self.seq_len]
                ce_mask = [0.0] * (self.seq_len - 1)
            else:
                # Pack complete shorter trajectories; prepend Arrow prefix if short so final assistant turn lands deep.
                packed_recs: List[Tuple[List[int], Optional[List[float]]]] = []
                tot_len = 0
                if ids0:
                    packed_recs.append((ids0, raw_w0))
                    tot_len += len(ids0) + 1
                while tot_len < self.seq_len:
                    ids_n, raw_wn = self._read_jsonl_record()
                    if not ids_n:
                        break
                    if tot_len + len(ids_n) + 1 > self.seq_len and packed_recs:
                        # Stop before overflowing unless we need to fill space; prepend Arrow prefix to land deep!
                        break
                    if len(ids_n) > self.seq_len:
                        ids_n = self._slice_preserve_head_and_asst_tail(ids_n, self.seq_len)
                        raw_wn = None
                    packed_recs.append((ids_n, raw_wn))
                    tot_len += len(ids_n) + 1
                if tot_len < self.seq_len and packed_recs:
                    pad_n = self.seq_len - tot_len
                    seq.extend(self._fill_general_ids(pad_n))
                    ce_mask.extend([0.0] * pad_n)
                for ids_r, raw_wr in packed_recs:
                    if raw_wr is None:
                        raw_wr = [1.0 if x > 0.5 else 0.0 for x in self._assistant_token_weights(ids_r, ctx_weight=0.0)]
                    seq.extend(ids_r)
                    ce_mask.extend(raw_wr)
                    seq.append(self.eos_id)
                    ce_mask.extend([0.0, 0.0])
                if len(seq) < self.seq_len:
                    pad_n = self.seq_len - len(seq)
                    seq.extend(self._fill_general_ids(pad_n))
                    ce_mask.extend([0.0] * pad_n)
            seq = seq[: self.seq_len]
            ce_mask = (ce_mask + [0.0] * (self.seq_len - 1))[: self.seq_len - 1]
            if onpolicy_answer_ce or answer_boost_weight > 1.0 or think_boost_tokens > 0 or think_close_tokens > 0:
                kl_w, ans_ce_mask = self._assistant_token_weights_and_ce(
                    seq,
                    ctx_weight=ctx_weight,
                    asst_weight=float(asst_think_weight) if onpolicy_answer_ce else 2.0,
                    think_boost_tokens=think_boost_tokens,
                    think_boost_weight=think_boost_weight,
                    think_close_tokens=think_close_tokens,
                    think_close_weight=think_close_weight,
                    answer_boost_weight=answer_boost_weight,
                    onpolicy_answer_ce=onpolicy_answer_ce,
                )
                if rcl_only_ce:
                    ce_mask = [0.0] * (self.seq_len - 1)
                elif onpolicy_answer_ce:
                    ce_mask = ans_ce_mask
            else:
                kl_w = [1.0 if cm > 0.0 else float(ctx_weight) for cm in ce_mask]
                if sum(1 for cm in ce_mask if cm > 0.0) < 32:
                    kl_w = self._assistant_token_weights(seq, ctx_weight=ctx_weight)
                if rcl_only_ce:
                    ce_mask = [0.0] * (self.seq_len - 1)
            if valid_prefix_len is not None and valid_prefix_len < self.seq_len:
                cut = max(0, valid_prefix_len - 1)
                for j in range(cut, len(kl_w)):
                    kl_w[j] = 0.0
                    ce_mask[j] = 0.0
            return (
                torch.tensor([seq], dtype=torch.long, device=device),
                torch.tensor([kl_w], dtype=torch.float32, device=device),
                torch.tensor([ce_mask], dtype=torch.float32, device=device),
                "AGT",
            )

        seq = self._fill_general_ids(self.seq_len)
        return torch.tensor([seq], dtype=torch.long, device=device), None, None, "GEN"


@torch.no_grad()
def _run_ols_init(
    student: LastKVQwen3_5Model,
    teacher: LastKVQwen3_5Model,
    streamer: MultiSourceLongDataStreamer,
    device: torch.device,
    rank: int,
    world_size: int,
    *,
    n_seqs: int = 4,
    ols_seq_len: int = 4096,
    ridge: float = 5e-2,
) -> None:
    """Closed-form Complex-RoPE + Real-NoPE/V Ridge-OLS alignment of consumer adapters to donor L23."""
    consumers = sorted(student.consumer_to_donor.keys())
    if not consumers or not student.adapters:
        return
    need_layers = set(consumers) | set(student.donor_layers)
    use_xh = bool(student.retrofit_config.use_cross_head)
    eff_n_seqs = 6 if use_xh else int(n_seqs)
    eff_ridge = 1.0 if use_xh else float(ridge)

    if rank == 0:
        cap_k_chunks: Dict[int, List[torch.Tensor]] = {li: [] for li in need_layers}
        cap_v_chunks: Dict[int, List[torch.Tensor]] = {li: [] for li in need_layers}
        hooks = []
        for li in sorted(need_layers):
            a_mod = teacher.text_model.layers[li].self_attn

            def _mk_khk(l_id: int):
                def _hk(_m, _inp, out):
                    # out: [B, S, H_kv, D] (post-k_norm, pre-RoPE!)
                    cap_k_chunks[l_id].append(out.detach().reshape(-1, student.num_kv_heads, student.head_dim))
                return _hk

            def _mk_vhk(l_id: int):
                def _hk(_m, _inp, out):
                    # out: [B, S, H_kv * D]
                    cap_v_chunks[l_id].append(out.detach().reshape(-1, student.num_kv_heads, student.head_dim))
                return _hk

            hooks.append(a_mod.k_norm.register_forward_hook(_mk_khk(li)))
            hooks.append(a_mod.v_proj.register_forward_hook(_mk_vhk(li)))

        teacher.eval()
        for _ in range(eff_n_seqs):
            ids = streamer._fill_general_ids(ols_seq_len)
            x = torch.tensor([ids], dtype=torch.long, device=device)
            teacher.forward_hidden(x, force_full_kv=True)

        for hk in hooks:
            hk.remove()

        cap_k = {li: torch.cat(v, dim=0) for li, v in cap_k_chunks.items() if v}  # [N, H_kv, D]
        cap_v = {li: torch.cat(v, dim=0) for li, v in cap_v_chunks.items() if v}  # [N, H_kv, D]
        rot_d = student.rotary_dim
        half_r = rot_d // 2
        nope_d = student.head_dim - rot_d
        n_h = student.num_kv_heads
        head_d = student.head_dim

        print(
            f"[LastKV-OLS] Solved on N={next(iter(cap_k.values())).shape[0]} tokens "
            f"(cross_head={use_xh}, ridge={eff_ridge})",
            flush=True,
        )
        for c in consumers:
            d = student.consumer_to_donor[c]
            ad = student.adapters[str(c)]
            kc, kd = cap_k[c].float(), cap_k[d].float()
            vc, vd = cap_v[c].float(), cap_v[d].float()

            if use_xh:
                # 1) Cross-Head Complex 4x4 Ridge-OLS per frequency f on RoPE slice [0:rot_d]
                r2_rope = 0.0
                g_rope_mean = 1.0
                if half_r > 0 and ad.xh_rope_a is not None and ad.xh_rope_b is not None:
                    zc = torch.complex(kc[:, :, :half_r], kc[:, :, half_r:rot_d])  # [N, H_kv, half_r]
                    zd = torch.complex(kd[:, :, :half_r], kd[:, :, half_r:rot_d])
                    eye_h = torch.eye(n_h, device=device, dtype=torch.complex64)
                    w_list = []
                    for fi in range(half_r):
                        xf = zd[:, :, fi]  # [N, H_don]
                        yf = zc[:, :, fi]  # [N, H_cons]
                        wf = torch.linalg.solve(xf.mH @ xf + eff_ridge * eye_h, xf.mH @ yf)  # [H_don, H_cons]
                        w_list.append(wf)
                    w_all = torch.stack(w_list, dim=0)  # [half_r, H_don, H_cons]
                    zhat = torch.einsum("ndf,fdc->ncf", zd, w_all)
                    r2_rope = 1.0 - (zc - zhat).abs().pow(2).sum().item() / (zc.abs().pow(2).sum().item() + 1e-8)
                    rms_c = zc.abs().pow(2).mean(dim=(0, 2)).sqrt()
                    rms_p = zhat.abs().pow(2).mean(dim=(0, 2)).sqrt()
                    g_r = (rms_c / rms_p.clamp_min(1e-6)).clamp(1.0, 1.6)
                    w_scaled = w_all * g_r.view(1, 1, n_h)
                    ad.xh_rope_a.copy_(w_scaled.real.to(ad.xh_rope_a.dtype))
                    ad.xh_rope_b.copy_(w_scaled.imag.to(ad.xh_rope_b.dtype))
                    g_rope_mean = float(g_r.mean().item())

                # 2) Cross-Head Real (H_kv * nope_dim) x (H_kv * nope_dim) Ridge-OLS on NoPE slice
                r2_nope = 0.0
                g_nope_mean = 1.0
                if nope_d > 0 and ad.xh_nope is not None:
                    nd_tot = n_h * nope_d
                    X = kd[:, :, rot_d:].reshape(-1, nd_tot)
                    Y = kc[:, :, rot_d:].reshape(-1, nd_tot)
                    eye_n = torch.eye(nd_tot, device=device, dtype=torch.float32)
                    W = torch.linalg.solve(X.T @ X + eff_ridge * eye_n, X.T @ Y)
                    P = X @ W
                    r2_nope = 1.0 - (Y - P).pow(2).sum().item() / ((Y - Y.mean(0, keepdim=True)).pow(2).sum().item() + 1e-8)
                    Y4 = Y.view(-1, n_h, nope_d)
                    P4 = P.view(-1, n_h, nope_d)
                    g_n = (
                        Y4.pow(2).mean(dim=(0, 2)).sqrt() / P4.pow(2).mean(dim=(0, 2)).sqrt().clamp_min(1e-6)
                    ).clamp(1.0, 1.6)
                    W_scaled = (W.view(nd_tot, n_h, nope_d) * g_n.view(1, n_h, 1)).reshape(nd_tot, nd_tot)
                    ad.xh_nope.copy_(W_scaled.to(ad.xh_nope.dtype))
                    g_nope_mean = float(g_n.mean().item())

                # 3) Cross-Head Real (H_kv * head_dim) x (H_kv * head_dim) Ridge-OLS on V
                vd_tot = n_h * head_d
                Xv = vd.reshape(-1, vd_tot)
                Yv = vc.reshape(-1, vd_tot)
                eye_v = torch.eye(vd_tot, device=device, dtype=torch.float32)
                Wv = torch.linalg.solve(Xv.T @ Xv + eff_ridge * eye_v, Xv.T @ Yv)
                Pv = Xv @ Wv
                r2_v = 1.0 - (Yv - Pv).pow(2).sum().item() / ((Yv - Yv.mean(0, keepdim=True)).pow(2).sum().item() + 1e-8)
                ad.xh_mv.copy_(Wv.to(ad.xh_mv.dtype))
                print(
                    f"[LastKV-XH-OLS] L{c:2d} <- L{d:2d}: RoPE_R2={r2_rope:.3f}(g={g_rope_mean:.2f}x) "
                    f"NoPE_R2={r2_nope:.3f}(g={g_nope_mean:.2f}x) V_R2={r2_v:.3f}",
                    flush=True,
                )
                continue

            # 1) Complex Ridge-OLS on RoPE slice [0:rot_d] shrinking toward 1+0i
            # project_query uses z_r = conj(w) * z_q => Re(z_r * conj(z_d)) = Re(z_q * conj(w * z_d))
            # so we fit w * z_d ≈ z_c per (KV head h, freq m)
            r2_rope = 0.0
            g_rope_mean = 1.0
            if half_r > 0 and ad.mk_rope_a is not None and ad.mk_rope_b is not None:
                zc = torch.complex(kc[:, :, :half_r], kc[:, :, half_r:rot_d])  # [N, H_kv, half_r]
                zd = torch.complex(kd[:, :, :half_r], kd[:, :, half_r:rot_d])
                num = (zd.conj() * zc).sum(dim=0)
                den = (zd.abs().pow(2)).sum(dim=0) + eff_ridge
                w_c = num / den  # [H_kv, half_r]
                zhat = zd * w_c.unsqueeze(0)
                r2_rope = 1.0 - (zc - zhat).abs().pow(2).sum().item() / (zc.abs().pow(2).sum().item() + 1e-8)
                rms_c = zc.abs().pow(2).mean(dim=(0, 2)).sqrt()
                rms_p = zhat.abs().pow(2).mean(dim=(0, 2)).sqrt()
                g_r = (rms_c / rms_p.clamp_min(1e-6)).clamp(1.0, 1.8)
                w_scaled = w_c * g_r.unsqueeze(-1)
                ad.mk_rope_a.copy_(w_scaled.real.to(ad.mk_rope_a.dtype))
                ad.mk_rope_b.copy_(w_scaled.imag.to(ad.mk_rope_b.dtype))
                g_rope_mean = float(g_r.mean().item())

            # 2) Real Ridge-OLS on NoPE slice [rot_d:head_d] per KV head h:
            # project_query computes q_n @ mk_nope.T => k_d_n @ mk_nope ≈ k_c_n
            r2_nope = 0.0
            g_nope_mean = 1.0
            if nope_d > 0 and ad.mk_nope is not None:
                eye_n = torch.eye(nope_d, device=device, dtype=torch.float32)
                r2s, gs = [], []
                for h_i in range(n_h):
                    X = kd[:, h_i, rot_d:]  # [N, nope_d]
                    Y = kc[:, h_i, rot_d:]
                    W = torch.linalg.solve(X.T @ X + eff_ridge * eye_n, X.T @ Y)
                    P = X @ W
                    r2 = 1.0 - (Y - P).pow(2).sum().item() / ((Y - Y.mean(0, keepdim=True)).pow(2).sum().item() + 1e-8)
                    g = float((Y.pow(2).mean().sqrt() / P.pow(2).mean().sqrt().clamp_min(1e-6)).clamp(1.0, 1.8).item())
                    ad.mk_nope[h_i].copy_((W * g).to(ad.mk_nope.dtype))
                    r2s.append(r2)
                    gs.append(g)
                r2_nope = sum(r2s) / len(r2s)
                g_nope_mean = sum(gs) / len(gs)

            # 3) Real Ridge-OLS on V per KV head h:
            # project_donor_output computes O_don @ mv = P @ (V_don @ mv) => V_don @ mv ≈ V_cons
            eye_v = torch.eye(head_d, device=device, dtype=torch.float32)
            r2_vs = []
            for h_i in range(n_h):
                X = vd[:, h_i, :]
                Y = vc[:, h_i, :]
                W = torch.linalg.solve(X.T @ X + eff_ridge * eye_v, X.T @ Y)
                P = X @ W
                r2 = 1.0 - (Y - P).pow(2).sum().item() / ((Y - Y.mean(0, keepdim=True)).pow(2).sum().item() + 1e-8)
                ad.mv[h_i].copy_(W.to(ad.mv.dtype))
                r2_vs.append(r2)
            r2_v = sum(r2_vs) / len(r2_vs)
            print(
                f"[LastKV-OLS] L{c:2d} <- L{d:2d}: RoPE_R2={r2_rope:.3f}(g={g_rope_mean:.2f}x) "
                f"NoPE_R2={r2_nope:.3f}(g={g_nope_mean:.2f}x) V_R2={r2_v:.3f}",
                flush=True,
            )
        del cap_k, cap_v
        torch.cuda.empty_cache()

    if world_size > 1:
        for p in student.adapters.parameters():
            dist.broadcast(p.data, src=0)
        dist.barrier()


@torch.no_grad()
def _run_heldout_eval(
    student: LastKVQwen3_5Model,
    teacher: LastKVQwen3_5Model,
    eval_ids: torch.Tensor,
    step: int,
    rank: int,
) -> Tuple[float, float, float]:
    """Compute deep-zone (pos >= 4096) Teacher-Student KL, dCE, and top-1 agreement %."""
    kl = dce = top1 = -1.0
    if rank == 0:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        student.eval()
        teacher.eval()
        t_h = teacher.forward_hidden(eval_ids, force_full_kv=True)
        s_h = student.forward_hidden(eval_ids, force_full_kv=False)
        lm_w = teacher.lm_head.weight
        short_end = min(2048, eval_ids.size(1) - 1)
        skl_s = st1_s = 0.0
        tl_sh = F.linear(t_h[0, :short_end], lm_w).float()
        sl_sh = F.linear(s_h[0, :short_end], lm_w).float()
        t_lp_sh = F.log_softmax(tl_sh, dim=-1)
        s_lp_sh = F.log_softmax(sl_sh, dim=-1)
        skl_s = float((t_lp_sh.exp() * (t_lp_sh - s_lp_sh)).sum(dim=-1).mean().item())
        st1_s = float((tl_sh.argmax(-1) == sl_sh.argmax(-1)).float().mean().item()) * 100.0
        del tl_sh, sl_sh, t_lp_sh, s_lp_sh

        start = min(4096, eval_ids.size(1) // 2)
        L = eval_ids.size(1) - 1 - start
        kl_s = dce_s = t1_s = 0.0
        for s in range(start, eval_ids.size(1) - 1, 2048):
            e = min(s + 2048, eval_ids.size(1) - 1)
            tl = F.linear(t_h[0, s:e], lm_w).float()
            sl = F.linear(s_h[0, s:e], lm_w).float()
            tgt = eval_ids[0, s + 1 : e + 1]
            t_lp = F.log_softmax(tl, dim=-1)
            s_lp = F.log_softmax(sl, dim=-1)
            kl_s += float((t_lp.exp() * (t_lp - s_lp)).sum(dim=-1).sum().item())
            dce_s += float((F.nll_loss(s_lp, tgt, reduction="sum") - F.nll_loss(t_lp, tgt, reduction="sum")).item())
            t1_s += float((tl.argmax(-1) == sl.argmax(-1)).float().sum().item())
        kl = kl_s / max(L, 1)
        dce = dce_s / max(L, 1)
        top1 = t1_s / max(L, 1) * 100.0
        peak = torch.cuda.max_memory_allocated(eval_ids.device) / 1e9 if torch.cuda.is_available() else 0.0
        print(
            f"\n=== [EVAL step {step:4d}] short[0..{short_end}]: KL={skl_s:.4f} top1={st1_s:.2f}% | "
            f"deep[{start}..{eval_ids.size(1)}]: KL={kl:.4f} dCE={dce:+.4f} top1={top1:.2f}% peak={peak:.1f}GB ===\n",
            flush=True,
        )
        del t_h, s_h
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if dist.is_initialized():
        dist.barrier()
    return kl, dce, top1


def main() -> None:
    ap = argparse.ArgumentParser(description="Train LastKV-Qwen3.5-4B (8L -> 1L [L23]) with Frozen Teacher")
    ap.add_argument("--model-path", type=str, required=True, help="Base Qwen3.5 or prior LastKV checkpoint path")
    ap.add_argument("--teacher-model-path", type=str, default="", help="Frozen Official Stock teacher path (defaults to --model-path)")
    ap.add_argument("--resume-lastkv", action="store_true", help="Load prior LastKV adapters from --model-path")
    ap.add_argument("--data-jsonl", type=str, default="", help="Single JSONL training data (ids, input_ids, or text)")
    ap.add_argument("--jsonl-glob", type=str, default="", help="Comma-separated JSONL globs for multi-domain long trajectories")
    ap.add_argument("--arrow-dir", type=str, default="", help="Directory of *.arrow shards for general long-text streaming")
    ap.add_argument("--eval-text-file", type=str, default="", help="Optional held-out long text file for periodic KL eval")
    ap.add_argument("--eval-every", type=int, default=40)
    ap.add_argument("--save-dir", type=str, required=True, help="Output checkpoint directory")
    ap.add_argument("--save-every", type=int, default=0)
    ap.add_argument("--stage", type=str, default="joint", choices=("adapters", "bus_only", "attn_bus", "joint", "longcal"))
    ap.add_argument("--cross-head-adapter", action="store_true", help="Enable CrossHeadPartialRoPEAdapter (1024-dim cross-head donor bus)")
    ap.add_argument("--detach-donor-kv", action="store_true", help="Detach donor KV at consumer reads (skips bwd_dv/bwd_dk when L23 is frozen)")
    ap.add_argument("--unfreeze-mlp", action="store_true")
    ap.add_argument("--donor-layer", type=int, default=23)
    ap.add_argument("--chunk-size", type=int, default=2048)
    ap.add_argument("--sink-tokens", type=int, default=256)
    ap.add_argument("--dyn-rank", type=int, default=64)
    ap.add_argument("--seq-len", type=int, default=32768)
    ap.add_argument("--steps", type=int, default=240)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--adapter-lr-mult", type=float, default=3.0)
    ap.add_argument("--mkmv-lr", type=float, default=None)
    ap.add_argument("--dyn-lr", type=float, default=None)
    ap.add_argument("--donor-write-lr", type=float, default=None)
    ap.add_argument("--gdn-lr", type=float, default=None)
    ap.add_argument("--mlp-lr", type=float, default=None)
    ap.add_argument("--fp32-master-opt", action="store_true")
    ap.add_argument("--ols-init", action="store_true")
    ap.add_argument("--two-phase-anneal", action="store_true")
    ap.add_argument("--phase1-steps", type=int, default=60)
    ap.add_argument("--phase2-steps", type=int, default=60)
    ap.add_argument("--warmup-steps", type=int, default=15)
    ap.add_argument("--top-k", type=int, default=64)
    ap.add_argument("--deep-chunk-weight", type=float, default=4.0)
    ap.add_argument("--attn-loss-weight", type=float, default=1.0)
    ap.add_argument("--ce-weight", type=float, default=0.15)
    ap.add_argument("--agentic-ce-weight", type=float, default=0.0, help="Assistant-masked CE weight on verified reward=1.0 trajectories & recall answers")
    ap.add_argument("--recall-mix-ratio", type=float, default=0.25)
    ap.add_argument("--recall-weight", type=float, default=6.0)
    ap.add_argument("--agentic-ratio", type=float, default=0.40)
    ap.add_argument("--ctx-weight", type=float, default=0.15)
    ap.add_argument("--asst-think-weight", type=float, default=3.0, help="KL weight multiplier across the assistant <think> body")
    ap.add_argument("--single-turn-long-agt", action="store_true", help="Prefer long trajectories and avoid packing multiple EOS-separated conversations at >=64K")
    ap.add_argument("--align-agt-at-zero", action="store_true", help="Place single-turn AGT trajectories at token index 0 (sink-aligned, clean GDN state) and mask trailing padding")
    ap.add_argument("--think-boost-tokens", type=int, default=0, help="Boost KL weight on first N tokens after <|im_start|>assistant and disable empty <think> in RCL")
    ap.add_argument("--think-boost-weight", type=float, default=8.0, help="KL weight multiplier on <think> initiation tokens")
    ap.add_argument("--think-close-tokens", type=int, default=0, help="Boost KL weight on the final N reasoning tokens leading directly into </think>")
    ap.add_argument("--think-close-weight", type=float, default=12.0, help="KL weight multiplier on the </think> closing transition window")
    ap.add_argument("--answer-boost-weight", type=float, default=1.0, help="KL weight multiplier on </think> and post-</think> answer/tool tokens")
    ap.add_argument("--rcl-only-ce", action="store_true", help="Restrict agentic_ce_weight strictly to RCL post-</think> answer payloads (0 CE on AGT/GEN)")
    ap.add_argument("--onpolicy-answer-ce", action="store_true", help="Restrict AGT agentic_ce_weight strictly to [</think> .. <|im_end|>] of on-policy <think> trajectories")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log-every", type=int, default=5)
    args = ap.parse_args()

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)

    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    teacher_path = args.teacher_model_path or args.model_path
    if args.resume_lastkv and not args.teacher_model_path and rank == 0:
        print("[WARN] --resume-lastkv without --teacher-model-path: teacher will initialize from resumed weights!", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(teacher_path)

    # 1. Load 100% Frozen Official Stock Teacher (~9.1 GB BF16)
    t_base = Qwen3_5ForConditionalGeneration.from_pretrained(teacher_path, dtype=torch.bfloat16).to(device)
    t_rcfg = LastKVQwen3_5Config(
        donor_layers=(args.donor_layer,),
        chunk_size=args.chunk_size,
        sink_tokens=args.sink_tokens,
        dyn_rank=0,
        gated_dyn=False,
        use_dual_subspace=False,
        gradient_checkpointing=False,
    )
    teacher = retrofit_qwen3_5(t_base, t_rcfg)
    for p in teacher.parameters():
        p.requires_grad_(False)
    teacher.eval()

    # 2. Load Student
    if args.resume_lastkv:
        model = load_lastkv_qwen3_5(args.model_path, device=device, dtype=torch.bfloat16)
        model.retrofit_config.gradient_checkpointing = True
        model.retrofit_config.detach_donor_kv = bool(args.detach_donor_kv)
    else:
        s_base = Qwen3_5ForConditionalGeneration.from_pretrained(args.model_path, dtype=torch.bfloat16).to(device)
        s_rcfg = LastKVQwen3_5Config(
            donor_layers=(args.donor_layer,),
            chunk_size=args.chunk_size,
            sink_tokens=args.sink_tokens,
            use_cross_head=args.cross_head_adapter,
            dyn_rank=args.dyn_rank,
            gated_dyn=True,
            gradient_checkpointing=True,
            detach_donor_kv=bool(args.detach_donor_kv),
        )
        model = retrofit_qwen3_5(s_base, s_rcfg)

    param_groups, counts, n_train, n_total = _configure_param_groups(
        model,
        stage=args.stage,
        unfreeze_mlp=args.unfreeze_mlp,
        lr=args.lr,
        adapter_lr_mult=args.adapter_lr_mult,
        mkmv_lr=args.mkmv_lr,
        dyn_lr=args.dyn_lr,
        donor_write_lr=args.donor_write_lr,
        gdn_lr=args.gdn_lr,
        mlp_lr=args.mlp_lr,
    )

    streamer = MultiSourceLongDataStreamer(
        tokenizer,
        seq_len=args.seq_len,
        seed=args.seed + rank * 1009,
        arrow_dir=args.arrow_dir,
        jsonl_glob=args.jsonl_glob,
        data_jsonl=args.data_jsonl,
        eos_id=int(getattr(tokenizer, "eos_token_id", 248044) or 248044),
    )

    if rank == 0:
        rep = model.cache_memory_report(1, 131072, dtype=torch.bfloat16)
        print(
            f"[LastKV-Qwen3.5] world={world_size} stage={args.stage} trainable={n_train/1e6:.2f}M/{n_total/1e6:.1f}M "
            f"groups={ {k: round(v/1e6, 2) for k, v in counts.items()} } donor={model.donor_layers} seq_len={args.seq_len} "
            f"128K_KV={rep['lastkv_bytes']/1024**2:.1f}MiB vs {rep['fullkv_bytes']/1024**2:.1f}MiB ({rep['kv_compression_ratio']:.2f}x)",
            flush=True,
        )
        print(
            f"[LastKV-Data] arrow_shards={len(streamer.arrow_files)} jsonl_records={len(streamer._jsonl_index)} "
            f"recall_mix={args.recall_mix_ratio:.2f} teacher={teacher_path}",
            flush=True,
        )

    # 3. Closed-Form Complex-RoPE + Real-NoPE/V Ridge-OLS Initialization (before DDP wrap!)
    if args.ols_init and not args.resume_lastkv:
        _run_ols_init(model, teacher, streamer, device, rank, world_size)

    eval_ids: Optional[torch.Tensor] = None
    if args.eval_text_file and os.path.isfile(args.eval_text_file):
        ev_txt = open(args.eval_text_file, "r", encoding="utf-8", errors="ignore").read()
        ev_toks = tokenizer.encode(ev_txt, add_special_tokens=False)[:16384]
        if len(ev_toks) >= 8192:
            eval_ids = torch.tensor([ev_toks], dtype=torch.long, device=device)

    if eval_ids is not None:
        _run_heldout_eval(model, teacher, eval_ids, 0, rank)

    base_lrs = [float(g["lr"]) for g in param_groups]
    if args.fp32_master_opt:
        optimizer: Any = FP32MasterAdamW(param_groups, betas=(0.9, 0.95), rank=rank, world_size=world_size)
        if rank == 0:
            print(
                f"[LastKV-Opt] Rank-Sharded FP32MasterAdamW ENABLED "
                f"(world={world_size}, owned={optimizer._owned_count}/{len(optimizer._owner)} tensors, {optimizer._bf16_count} BF16 masters)",
                flush=True,
            )
    else:
        optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), weight_decay=0.01)

    train_mod: nn.Module = model
    if world_size > 1:
        train_mod = DDP(model, device_ids=[local_rank], find_unused_parameters=False)

    all_consumers = sorted(model.consumer_to_donor.keys())
    max_donor = max(model.donor_layers)
    lower_consumers = [c for c in all_consumers if c < max_donor]
    upper_consumers = [c for c in all_consumers if c > max_donor]
    if args.two_phase_anneal and rank == 0:
        print(
            f"[LastKV-Anneal] Two-Phase Continuous Annealing: P1(1..{args.phase1_steps}) lower={lower_consumers} 0->1, "
            f"upper={upper_consumers}=0.0 | P2({args.phase1_steps+1}..{args.phase1_steps+args.phase2_steps}) upper 0->1 | P3: PURE 1-KV",
            flush=True,
        )

    def _lr_mult(step_idx: int) -> float:
        if step_idx < args.warmup_steps:
            return float(step_idx + 1) / float(max(1, args.warmup_steps))
        prog = float(step_idx - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    t0 = time.time()
    lm_head_w = teacher.lm_head.weight
    trainable_params = [p for g in param_groups for p in g["params"]]

    for step in range(args.steps):
        step_1 = step + 1
        mult = _lr_mult(step)
        for pg, blr in zip(optimizer.param_groups, base_lrs):
            pg["lr"] = blr * mult

        anneal_map: Optional[Dict[int, float]] = None
        lam_tag = "1KV"
        if args.two_phase_anneal:
            p1, p2 = max(args.phase1_steps, 0), max(args.phase2_steps, 0)
            if p1 > 0 and step_1 <= p1:
                lam_lo = min(1.0, float(step_1) / float(p1))
                anneal_map = {c: lam_lo for c in lower_consumers}
                for uc in upper_consumers:
                    anneal_map[uc] = 0.0
                lam_tag = f"P1:{lam_lo:.2f}"
            elif p2 > 0 and step_1 <= p1 + p2:
                lam_hi = min(1.0, float(step_1 - p1) / float(p2))
                if lam_hi < 1.0:
                    anneal_map = {uc: lam_hi for uc in upper_consumers}
                    lam_tag = f"P2:{lam_hi:.2f}"

        optimizer.zero_grad(set_to_none=True)
        kl_acc = deep_kl_acc = ce_acc = attn_acc = 0.0
        last_tag = ""

        for micro in range(args.grad_accum):
            x, tok_w, ce_w_mask, mod_tag = streamer.sample(
                device=device,
                sink_tokens=args.sink_tokens,
                chunk_size=args.chunk_size,
                recall_mix_ratio=args.recall_mix_ratio,
                recall_weight=args.recall_weight,
                agentic_ratio=args.agentic_ratio,
                ctx_weight=args.ctx_weight,
                asst_think_weight=args.asst_think_weight,
                think_boost_tokens=args.think_boost_tokens,
                think_boost_weight=args.think_boost_weight,
                think_close_tokens=args.think_close_tokens,
                think_close_weight=args.think_close_weight,
                answer_boost_weight=args.answer_boost_weight,
                rcl_only_ce=args.rcl_only_ce,
                onpolicy_answer_ce=args.onpolicy_answer_ce,
                single_turn_long_agt=args.single_turn_long_agt,
                align_agt_at_zero=args.align_agt_at_zero,
            )
            last_tag = mod_tag
            targets = x[:, 1:].contiguous()

            t_aux: Optional[Dict[str, Any]] = {"collect_attn_out": True} if args.attn_loss_weight > 0.0 else None
            with torch.no_grad():
                t_h = teacher.forward_hidden(x, force_full_kv=True, aux_collector=t_aux)
                t_idx, t_lp = extract_topk_teacher_logprobs_chunked(
                    t_h[:, :-1, :],
                    lm_head_w,
                    top_k=args.top_k,
                    chunk_tokens=args.chunk_size,
                )
                del t_h
                if x.size(1) >= 98304 and torch.cuda.is_available():
                    torch.cuda.empty_cache()

            eff_ce_weight = float(args.agentic_ce_weight) if (ce_w_mask is not None and args.agentic_ce_weight > 0.0) else float(args.ce_weight)
            eff_ce_mask = ce_w_mask if (ce_w_mask is not None and args.agentic_ce_weight > 0.0) else None

            train_mod.train()
            sync_ctx = train_mod.no_sync() if (world_size > 1 and micro < args.grad_accum - 1) else torch.enable_grad()
            with sync_ctx:
                if world_size > 1:
                    s_h = train_mod(
                        x,
                        return_logits=False,
                        anneal_lambda_map=anneal_map,
                        teacher_aux=t_aux,
                    )["hidden_states"]
                else:
                    s_h = model.forward_hidden(
                        x,
                        force_full_kv=False,
                        anneal_lambda_map=anneal_map,
                        teacher_aux=t_aux,
                    )
                losses = _chunked_deep_topk_kl_and_ce(
                    s_h[:, :-1, :],
                    lm_head_w,
                    targets,
                    t_idx,
                    t_lp,
                    chunk_size=args.chunk_size,
                    deep_chunk_weight=args.deep_chunk_weight,
                    ce_weight=eff_ce_weight,
                    ce_chunk_tokens=args.chunk_size,
                    token_weights=tok_w,
                    ce_token_weights=eff_ce_mask,
                )
                total_loss = losses["loss"]
                a_val = 0.0
                if t_aux is not None and t_aux.get("attn_losses") and args.attn_loss_weight > 0.0:
                    a_loss = torch.stack(t_aux["attn_losses"]).mean()
                    a_val = float(a_loss.detach().item())
                    total_loss = total_loss + float(args.attn_loss_weight) * a_loss
                (total_loss / float(args.grad_accum)).backward()

            kl_acc += float(losses["kl_loss"].item()) / args.grad_accum
            deep_kl_acc += float(losses["deep_kl"].item()) / args.grad_accum
            ce_acc += float(losses["ce_loss"].item()) / args.grad_accum
            attn_acc += a_val / args.grad_accum
            del t_idx, t_lp, s_h, losses, t_aux

        grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
        if math.isfinite(float(grad_norm)):
            optimizer.step()
        elif rank == 0:
            print(f"[WARN step {step_1}] non-finite grad_norm={grad_norm}, skipping optimizer.step()", flush=True)

        if rank == 0 and (step_1 % args.log_every == 0 or step == 0 or step_1 == args.steps):
            dt = time.time() - t0
            tok_done = step_1 * world_size * args.grad_accum * args.seq_len / 1e6
            print(
                f"[step {step_1:4d}/{args.steps}] {lam_tag:7s} {last_tag:8s} kl={kl_acc:.4f} deep_kl={deep_kl_acc:.4f} "
                f"attn={attn_acc:.4f} ce={ce_acc:.4f} gnorm={float(grad_norm):.3f} "
                f"lr_mkmv={optimizer.param_groups[0]['lr']:.2e} tok={tok_done:.1f}M elapsed={dt:.1f}s",
                flush=True,
            )

        if eval_ids is not None and args.eval_every > 0 and (step_1 % args.eval_every == 0 or step_1 == args.steps):
            _run_heldout_eval(model, teacher, eval_ids, step_1, rank)

        if args.save_every > 0 and step_1 % args.save_every == 0 and step_1 < args.steps:
            if world_size > 1:
                dist.barrier()
            if rank == 0:
                mid_dir = os.path.join(args.save_dir, f"step_{step_1}")
                model.eval()
                model.export_lastkv_checkpoint(mid_dir, tokenizer=tokenizer, source_model_dir=teacher_path)
                print(f"[LastKV-Qwen3.5] SAVED intermediate checkpoint to {mid_dir}", flush=True)
            if world_size > 1:
                dist.barrier()

    if world_size > 1:
        dist.barrier()
    if rank == 0:
        model.eval()
        model.export_lastkv_checkpoint(args.save_dir, tokenizer=tokenizer, source_model_dir=teacher_path)
        print(f"[LastKV-Qwen3.5] SAVED final checkpoint to {args.save_dir}", flush=True)
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
