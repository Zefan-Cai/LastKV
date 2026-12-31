#!/usr/bin/env bash
# R20: Multi-GPU Chunk-Wise Ulysses Context Parallelism + Split-DAG Long-Context Training Launcher
#
# Demonstrates scaling LastKV training to 128K-1M context on 8x H100 / H200 without blocking CP
# on cross-chunk donor KV dependencies:
#   - Each chunk C=2048 runs across all CP ranks via Ulysses head-sharded all-to-all.
#   - Split-DAG layers (> max_donor_layer) run layer-major in a single pass with full-sequence FlashAttention.
#   - Deep-Chunk Top-K KL + Chunked CE keeps logits memory strictly O(chunk_size * vocab_size).
#
# Usage:
#   MODEL_PATH=Qwen/Qwen3.5-4B DATA_JSONL=./train_64k.jsonl bash examples/train_1m_ulysses_cp.sh

set -euo pipefail

NPROC="${NPROC:-8}"
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3.5-4B}"
DATA_JSONL="${DATA_JSONL:-./data/train_64k.jsonl}"
SAVE_DIR="${SAVE_DIR:-./exports/lastkv_cp_run}"
SEQ_LEN="${SEQ_LEN:-65536}"
CHUNK_SIZE="${CHUNK_SIZE:-2048}"
STEPS="${STEPS:-100}"
GRAD_ACCUM="${GRAD_ACCUM:-2}"
LR="${LR:-5e-5}"

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-0}"

echo "[LastKV-CP] Launching ${NPROC}-GPU Split-DAG training: seq_len=${SEQ_LEN} chunk=${CHUNK_SIZE}"
torchrun \
  --nproc_per_node="${NPROC}" \
  --master_port="${MASTER_PORT:-29541}" \
  lastkv/models/qwen3_5/train_qwen3_5_lastkv.py \
  --model-path "${MODEL_PATH}" \
  --data-jsonl "${DATA_JSONL}" \
  --save-dir "${SAVE_DIR}" \
  --stage joint \
  --chunk-size "${CHUNK_SIZE}" \
  --seq-len "${SEQ_LEN}" \
  --steps "${STEPS}" \
  --grad-accum "${GRAD_ACCUM}" \
  --lr "${LR}" \
  --adapter-lr-mult 3.0 \
  --warmup-steps 10 \
  --log-every 5
