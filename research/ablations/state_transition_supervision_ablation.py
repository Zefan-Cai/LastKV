#!/usr/bin/env python3
"""R21 Ablation on Real Pretrained Qwen3.5-4B (8L -> 1L [L23]):
Explicit Intermediate Before->After State-Transition Supervision vs Final-Answer-Only.

Tests the exact walk46 repeated-entity temporal-binding failure mode on a real
pretrained Hybrid GDN + Full-Attention model (`Qwen3.5-4B`, 24 GDN + 8 Full -> 1L [L23]):
  - Builds 8-lap repeated-entity natural-language logs padded to 4,096 tokens
    (`chunk_size = 512`, `8` full chunks so Laps 1..6 live strictly in shared donor KV `[L23]`
    outside the `512`-token consumer local window).
  - Freezes 100% of backbone weights and retrofits fresh zero-initialized
    `PartialRoPEDualSubspaceAdapter` modules (`12.04M` params) under two regimes:
      1. ``final_answer_only``: DeepChunk KL + CE supervised ONLY on the final query answer.
      2. ``intermediate_before_after_transitions``: DeepChunk KL + CE with ``transition_mask``
         (``transition_weight=8.0``) explicitly supervising EVERY intermediate
         ``[TRANSITION Lap k | Station] before=<prev> -> after=<curr>`` span across all 8 laps
         in addition to the final query.
  - Evaluates held-out Full-KV Teacher (8L), Zero-Shot 1-KV (unadapted), Final-Answer-Only 1-KV,
    and Intermediate-Transition 1-KV on exact before/after recall, teacher KL divergence on
    donor-zone queries, and same-entity cross-lap aliasing error rate.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import time
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from lastkv.models.qwen3_5 import LastKVQwen3_5Config, retrofit_qwen3_5
from lastkv.train import DeepChunkKLDistillLoss

STATIONS = ["Alpha", "Bravo", "Cedar", "Delta"]
CODE_WORDS = [
    "amber", "copper", "silver", "indigo", "marble", "cedar", "apple", "river",
    "stone", "forest", "bridge", "hammer", "bottle", "candle", "mirror", "jacket",
    "ladder", "orange", "pencil", "rocket", "ticket", "window", "anchor", "basket",
    "carpet", "engine", "garden", "helmet", "island", "jungle", "kettle", "market",
    "needle", "palace", "ribbon", "shadow", "temple", "valley", "winter", "yellow",
]
FILLER_SENTENCES = [
    "Routine corridor telemetry confirmed stable ambient temperature and nominal power draw across bay sensors.",
    "Automated shift handover archived maintenance tickets without unresolved safety alerts on the floor.",
    "Inventory scanners synchronized pallet manifests across regional storage aisles with zero packet loss.",
    "Facility audit logs recorded steady ventilation flow and verified badge access checkpoints.",
]


def _load_qwen35_base(model_path: str, device: torch.device, dtype: torch.dtype):
    with open(os.path.join(model_path, "config.json"), "r", encoding="utf-8") as fh:
        cfg_dict = json.load(fh)
    archs = cfg_dict.get("architectures") or []
    if "Qwen3_5ForConditionalGeneration" in archs:
        from transformers import Qwen3_5ForConditionalGeneration

        cls = Qwen3_5ForConditionalGeneration
    else:
        from transformers import AutoModelForCausalLM

        cls = AutoModelForCausalLM
    return cls.from_pretrained(model_path, dtype=dtype).to(device)


def _select_single_token_codes(tok) -> List[Tuple[str, int]]:
    """Select distinct space-prefixed words that encode to a single token ID."""
    out: List[Tuple[str, int]] = []
    seen = set()
    for w in CODE_WORDS:
        ids = tok.encode(" " + w, add_special_tokens=False)
        if len(ids) == 1 and ids[0] not in seen:
            out.append((w, ids[0]))
            seen.add(ids[0])
    # Fallback to numeric 2-digit tokens if needed
    for n in range(10, 99):
        if len(out) >= 20:
            break
        s = str(n)
        ids = tok.encode(" " + s, add_special_tokens=False)
        if len(ids) == 1 and ids[0] not in seen:
            out.append((s, ids[0]))
            seen.add(ids[0])
    assert len(out) >= 16, f"Need >=16 single-token code words, found {len(out)}"
    return out


def build_8lap_sample(
    tok,
    code_pool: List[Tuple[str, int]],
    *,
    seq_len: int = 4096,
    seed: int = 0,
    device: torch.device,
) -> Dict[str, Any]:
    """Build one 4,096-token 8-lap repeated-entity sequence with exact token-level masks."""
    rng = random.Random(seed)
    n_laps = 8
    # Each station gets 8 distinct codes across the 8 laps
    station_history: Dict[str, List[Tuple[str, int]]] = {
        st: rng.sample(code_pool, n_laps) for st in STATIONS
    }

    # Pick a donor-zone query target in Laps 2..5 (strictly >= 2 chunks before final query!)
    q_lap = rng.randint(2, 5)
    q_st = rng.choice(STATIONS)
    gold_prev_w, gold_prev_id = station_history[q_st][q_lap - 2]  # 0-indexed lap-2 = previous lap
    gold_curr_w, gold_curr_id = station_history[q_st][q_lap - 1]  # 0-indexed lap-1 = target lap

    # Build event blocks + exact intermediate before->after transition spans
    blocks: List[Tuple[List[int], List[int], List[int]]] = []
    # Each block = (prefix_ids, prev_target_ids, suffix_ids)
    # where prev_target_ids is the single-token deterministic recall of `before` at Lap >= 2!
    for lap in range(1, n_laps + 1):
        for st in STATIONS:
            curr_w, _ = station_history[st][lap - 1]
            obs = f"\n[LOG Lap {lap} | Station {st}] Observed code: {curr_w}."
            if lap >= 2:
                prev_w, prev_id = station_history[st][lap - 2]
                pre = f"{obs}\n[TRANSITION Lap {lap} | Station {st}] before:"
                suf = f" -> after: {curr_w}.\n"
                blocks.append((
                    tok.encode(pre, add_special_tokens=False),
                    [prev_id],
                    tok.encode(suf, add_special_tokens=False),
                ))
            else:
                blocks.append((tok.encode(obs + "\n", add_special_tokens=False), [], []))

    # Final query block:
    #   "Query: For Station <q_st> at Lap <q_lap>, state BEFORE was:" <gold_prev_id>
    #   " and state AFTER became:" <gold_curr_id> "."
    q_pre_1 = tok.encode(
        f"\nFinal Audit Query: Look up Station {q_st} at Lap {q_lap} in the log above.\n"
        f"Station {q_st} Lap {q_lap} BEFORE:",
        add_special_tokens=False,
    )
    q_mid = tok.encode(" | AFTER:", add_special_tokens=False)
    q_end = tok.encode(".\n", add_special_tokens=False)
    tail_len = len(q_pre_1) + 1 + len(q_mid) + 1 + len(q_end)

    header_ids = tok.encode(
        "Multi-Lap Facility Patrol Log (8 laps across Stations Alpha, Bravo, Cedar, Delta):\n",
        add_special_tokens=False,
    )
    filler_unit = tok.encode(" " + " ".join(FILLER_SENTENCES) + "\n", add_special_tokens=False)
    events_len = sum(len(a) + len(b) + len(c) for a, b, c in blocks)
    filler_budget = max(0, seq_len - len(header_ids) - events_len - tail_len)
    gap = filler_budget // (len(blocks) + 1)

    seq: List[int] = list(header_ids)
    tail_labels: List[int] = [-100] * len(seq)
    interm_labels: List[int] = [-100] * len(seq)
    trans_mask: List[int] = [0] * len(seq)

    def _append_filler(n_toks: int) -> None:
        nonlocal seq, tail_labels, interm_labels, trans_mask
        if n_toks <= 0:
            return
        buf: List[int] = []
        while len(buf) < n_toks:
            buf.extend(filler_unit)
        buf = buf[:n_toks]
        seq.extend(buf)
        tail_labels.extend([-100] * len(buf))
        interm_labels.extend([-100] * len(buf))
        trans_mask.extend([0] * len(buf))

    for pre_ids, prev_tids, suf_ids in blocks:
        _append_filler(gap)
        seq.extend(pre_ids)
        tail_labels.extend([-100] * len(pre_ids))
        interm_labels.extend([-100] * len(pre_ids))
        trans_mask.extend([0] * len(pre_ids))
        if prev_tids:
            seq.extend(prev_tids)
            tail_labels.extend([-100] * len(prev_tids))
            interm_labels.extend(prev_tids)
            trans_mask.extend([1] * len(prev_tids))
        if suf_ids:
            seq.extend(suf_ids)
            tail_labels.extend([-100] * len(suf_ids))
            # Also mark the explicit before->after transition arrow/value tokens for KL upweighting
            interm_labels.extend([-100] * len(suf_ids))
            trans_mask.extend([1] * len(suf_ids))

    # Pad remaining budget before tail so total length equals seq_len exactly
    rem = seq_len - len(seq) - tail_len
    if rem > 0:
        _append_filler(rem)
    elif rem < 0:
        # Trim early filler minimally if sequence slightly overshot
        seq = seq[: seq_len - tail_len]
        tail_labels = tail_labels[: seq_len - tail_len]
        interm_labels = interm_labels[: seq_len - tail_len]
        trans_mask = trans_mask[: seq_len - tail_len]

    # Append final query and record exact answer token indices
    seq.extend(q_pre_1)
    tail_labels.extend([-100] * len(q_pre_1))
    interm_labels.extend([-100] * len(q_pre_1))
    trans_mask.extend([0] * len(q_pre_1))

    before_tok_pos = len(seq)
    seq.append(gold_prev_id)
    tail_labels.append(gold_prev_id)
    interm_labels.append(gold_prev_id)
    trans_mask.append(1)

    seq.extend(q_mid)
    tail_labels.extend([-100] * len(q_mid))
    interm_labels.extend([-100] * len(q_mid))
    trans_mask.extend([0] * len(q_mid))

    after_tok_pos = len(seq)
    seq.append(gold_curr_id)
    tail_labels.append(gold_curr_id)
    interm_labels.append(gold_curr_id)
    trans_mask.append(1)

    seq.extend(q_end)
    tail_labels.extend([-100] * len(q_end))
    interm_labels.extend([-100] * len(q_end))
    trans_mask.extend([0] * len(q_end))

    return {
        "input_ids": torch.tensor([seq], dtype=torch.long, device=device),
        "tail_labels": torch.tensor([tail_labels], dtype=torch.long, device=device),
        "interm_labels": torch.tensor([interm_labels], dtype=torch.long, device=device),
        "trans_mask": torch.tensor([trans_mask], dtype=torch.long, device=device),
        "before_pos": before_tok_pos,
        "after_pos": after_tok_pos,
        "gold_prev_id": gold_prev_id,
        "gold_curr_id": gold_curr_id,
        "station_all_ids": [tid for _, tid in station_history[q_st]],
    }


@torch.no_grad()
def evaluate_model(
    wrapped,
    eval_samples: List[Dict[str, Any]],
    *,
    force_full_kv: bool = False,
    teacher_logits_cache: List[Tuple[torch.Tensor, torch.Tensor]] | None = None,
) -> Dict[str, float]:
    wrapped.eval()
    before_ok = 0
    after_ok = 0
    both_ok = 0
    alias_errs = 0
    total_after_errs = 0
    kl_vals: List[float] = []

    for idx, sample in enumerate(eval_samples):
        h = wrapped.forward_hidden(sample["input_ids"], force_full_kv=force_full_kv)
        bp = sample["before_pos"] - 1
        ap = sample["after_pos"] - 1
        # Compute logits ONLY at the 2 target positions (zero O(S*V) VRAM!)
        logits_pair = wrapped.lm_head(h[:, [bp, ap], :]).float()  # [1, 2, V]
        pred_b = int(logits_pair[0, 0].argmax().item())
        pred_a = int(logits_pair[0, 1].argmax().item())

        b_hit = pred_b == sample["gold_prev_id"]
        a_hit = pred_a == sample["gold_curr_id"]
        before_ok += int(b_hit)
        after_ok += int(a_hit)
        both_ok += int(b_hit and a_hit)
        if not a_hit:
            total_after_errs += 1
            if pred_a in sample["station_all_ids"]:
                alias_errs += 1

        if teacher_logits_cache is not None:
            t_b, t_a = teacher_logits_cache[idx]
            s_logp = F.log_softmax(logits_pair[0], dim=-1)
            t_logp = F.log_softmax(torch.stack([t_b, t_a], dim=0), dim=-1)
            kl = (t_logp.exp() * (t_logp - s_logp)).sum(dim=-1).mean().item()
            kl_vals.append(float(kl))

    n = len(eval_samples)
    return {
        "before_state_acc_pct": round(100.0 * before_ok / n, 2),
        "after_state_acc_pct": round(100.0 * after_ok / n, 2),
        "both_before_after_acc_pct": round(100.0 * both_ok / n, 2),
        "lap_aliasing_error_rate_pct": round(100.0 * alias_errs / n, 2),
        "query_kl_vs_teacher": round(sum(kl_vals) / len(kl_vals), 4) if kl_vals else 0.0,
    }


def _train_adapters(
    wrapped,
    init_adapter_sd: Dict[str, torch.Tensor],
    train_samples: List[Dict[str, Any]],
    *,
    use_intermediate_transitions: bool,
    steps: int,
    lr: float,
) -> Dict[str, Any]:
    wrapped.adapters.load_state_dict(init_adapter_sd)
    for p in wrapped.parameters():
        p.requires_grad_(False)
    for p in wrapped.adapters.parameters():
        p.requires_grad_(True)

    opt = torch.optim.AdamW(
        [p for p in wrapped.adapters.parameters() if p.requires_grad],
        lr=lr,
        betas=(0.9, 0.95),
        weight_decay=0.01,
    )
    loss_fn = DeepChunkKLDistillLoss(
        kl_weight=1.0,
        ce_weight=0.5,
        chunk_size=wrapped.retrofit_config.chunk_size,
        deep_chunk_weight=2.0,
        transition_weight=8.0 if use_intermediate_transitions else 1.0,
    )

    t0 = time.perf_counter()
    last_metrics: Dict[str, float] = {}
    for step in range(steps):
        sample = train_samples[step % len(train_samples)]
        ids = sample["input_ids"]
        with torch.no_grad():
            wrapped.eval()
            h_teacher = wrapped.forward_hidden(ids, force_full_kv=True).detach()

        wrapped.train()
        opt.zero_grad(set_to_none=True)
        h_student = wrapped.forward_hidden(ids, force_full_kv=False)

        if use_intermediate_transitions:
            # Supervise EVERY intermediate before->after transition span across all 8 laps + final query
            lbl = sample["interm_labels"][:, 1:]
            tmask = sample["trans_mask"][:, 1:]
            active_idx = torch.nonzero(tmask[0] > 0, as_tuple=False).squeeze(-1)
            # Compute logits ONLY on supervised transition + query positions (O(K*V) VRAM!)
            s_log = wrapped.lm_head(h_student[:, active_idx, :])
            with torch.no_grad():
                t_log = wrapped.lm_head(h_teacher[:, active_idx, :])
            out = loss_fn(
                s_log,
                t_log,
                labels=lbl[:, active_idx],
                positions=active_idx.unsqueeze(0),
                transition_mask=tmask[:, active_idx],
            )
            # Add lightweight deep-stream hidden cosine alignment across all donor-zone tokens
            c_cut = wrapped.retrofit_config.chunk_size
            deep_cos_loss = (
                1.0
                - F.cosine_similarity(
                    h_student[:, c_cut:, :].float(),
                    h_teacher[:, c_cut:, :].float(),
                    dim=-1,
                ).mean()
            )
            total_loss = out["loss"] + 2.0 * deep_cos_loss
        else:
            # Final-answer-only supervision: ONLY the 2 final query answer tokens get gradient!
            lbl = sample["tail_labels"][:, 1:]
            active_idx = torch.nonzero(lbl[0] != -100, as_tuple=False).squeeze(-1)
            s_log = wrapped.lm_head(h_student[:, active_idx, :])
            with torch.no_grad():
                t_log = wrapped.lm_head(h_teacher[:, active_idx, :])
            out = loss_fn(
                s_log,
                t_log,
                labels=lbl[:, active_idx],
                positions=active_idx.unsqueeze(0),
                transition_mask=None,
            )
            total_loss = out["loss"]

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(wrapped.adapters.parameters(), 1.0)
        opt.step()
        last_metrics = {k: round(float(v.item()), 5) for k, v in out.items()}

    return {
        "steps": steps,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "final_train_metrics": last_metrics,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="R21 real Qwen3.5-4B before->after transition supervision ablation.")
    ap.add_argument("--model-path", type=str, required=True)
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--chunk-size", type=int, default=512)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--eval-samples", type=int, default=24)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out-json", type=str, required=True)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.model_path)
    code_pool = _select_single_token_codes(tok)

    train_samples = [
        build_8lap_sample(tok, code_pool, seq_len=args.seq_len, seed=1000 + i, device=device)
        for i in range(max(args.steps, 40))
    ]
    eval_samples = [
        build_8lap_sample(tok, code_pool, seq_len=args.seq_len, seed=9000 + i, device=device)
        for i in range(args.eval_samples)
    ]

    base = _load_qwen35_base(args.model_path, device=device, dtype=torch.bfloat16)
    wrapped = retrofit_qwen3_5(
        base,
        LastKVQwen3_5Config(
            donor_layers=(23,),
            chunk_size=args.chunk_size,
            sink_tokens=64,
            prev_chunk_mode="sliding_1c",
            use_dual_subspace=True,
            dyn_rank=64,
            gated_dyn=True,
            gradient_checkpointing=True,
        ),
    )
    init_adapter_sd = copy.deepcopy(wrapped.adapters.state_dict())

    # Cache teacher logits at the 2 query positions on eval_samples
    teacher_cache: List[Tuple[torch.Tensor, torch.Tensor]] = []
    with torch.no_grad():
        wrapped.eval()
        for sample in eval_samples:
            h = wrapped.forward_hidden(sample["input_ids"], force_full_kv=True)
            lp = wrapped.lm_head(h[:, [sample["before_pos"] - 1, sample["after_pos"] - 1], :]).float()
            teacher_cache.append((lp[0, 0].detach(), lp[0, 1].detach()))

    teacher_eval = evaluate_model(wrapped, eval_samples, force_full_kv=True)
    zeroshot_eval = evaluate_model(wrapped, eval_samples, force_full_kv=False, teacher_logits_cache=teacher_cache)

    final_only_train = _train_adapters(
        wrapped, init_adapter_sd, train_samples, use_intermediate_transitions=False, steps=args.steps, lr=args.lr
    )
    final_only_eval = evaluate_model(wrapped, eval_samples, force_full_kv=False, teacher_logits_cache=teacher_cache)

    interm_train = _train_adapters(
        wrapped, init_adapter_sd, train_samples, use_intermediate_transitions=True, steps=args.steps, lr=args.lr
    )
    interm_eval = evaluate_model(wrapped, eval_samples, force_full_kv=False, teacher_logits_cache=teacher_cache)

    report = {
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "model": os.path.basename(args.model_path.rstrip("/")),
        "config": {
            "donor_layer": 23,
            "seq_len": args.seq_len,
            "chunk_size": args.chunk_size,
            "num_chunks": args.seq_len // args.chunk_size,
            "steps": args.steps,
            "eval_samples": args.eval_samples,
            "trainable_adapter_params": sum(p.numel() for p in wrapped.adapters.parameters()),
        },
        "full_kv_teacher_8L": teacher_eval,
        "zeroshot_1kv_unadapted": zeroshot_eval,
        "retrofit_final_answer_only": {**final_only_train, "heldout_eval": final_only_eval},
        "retrofit_intermediate_before_after_transitions": {**interm_train, "heldout_eval": interm_eval},
        "gain_intermediate_vs_final_only": {
            "before_state_acc_pp": round(interm_eval["before_state_acc_pct"] - final_only_eval["before_state_acc_pct"], 2),
            "after_state_acc_pp": round(interm_eval["after_state_acc_pct"] - final_only_eval["after_state_acc_pct"], 2),
            "both_before_after_acc_pp": round(
                interm_eval["both_before_after_acc_pct"] - final_only_eval["both_before_after_acc_pct"], 2
            ),
            "lap_aliasing_error_reduction_pp": round(
                final_only_eval["lap_aliasing_error_rate_pct"] - interm_eval["lap_aliasing_error_rate_pct"], 2
            ),
            "query_kl_reduction": round(
                final_only_eval["query_kl_vs_teacher"] - interm_eval["query_kl_vs_teacher"], 4
            ),
        },
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
