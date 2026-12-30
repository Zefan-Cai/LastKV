#!/usr/bin/env bash
# Cluster-agnostic torchrun launcher for LastKV-NVS (24L d=768, 24L -> 1L).
# Run from lastkv/models/nvs_3d/trainer/:
#
#   CONFIG=configs/lastkv_nvs_dl3dv_128.yaml \
#     VGG19_MAT_PATH=/path/to/imagenet-vgg-verydeep-19.mat \
#     bash train.sh
#
# Check per-GPU batch size for your total GPU count before launching:
#   python3 tools/shape.py --all <total_gpu_count>
#
# Environment variables:
#   CONFIG         (required) path to stage YAML config
#   EXP_NAME       experiment/checkpoint directory name (default: config basename)
#   OUT_ROOT       output root directory (default: ./outputs)
#   NNODES / NODE_RANK / MASTER_ADDR / MASTER_PORT / GPUS_PER_NODE
#   LOAD_DIR       previous stage checkpoint directory (ONLY for stage hops; resumes auto-load OUT_ROOT/EXP_NAME)
#   PARENT_RESET   1 (default) = weights only, fresh optimizer/step/LR for stage hop; 0 = preserve state
#   BSZ            override training.batch_size_per_gpu
#   NUM_WORKERS    dataloader workers per rank (default: 4)
#   EXTRA          extra `-s key value` pairs passed to trainer.py
#   SMOKE          1 = 50 passes, compile off, print every step, wandb offline
#   WANDB_API_KEY  optional W&B key (if unset, runs with W&B offline)
#   WANDB_BASE_URL optional self-hosted W&B URL (defaults to public W&B)
#   WANDB_DIR_ROOT optional W&B local scratch dir (default: $OUT_ROOT/wandb)
#   VGG19_MAT_PATH path to imagenet-vgg-verydeep-19.mat (534,904,783 bytes; required when perceptual_loss_weight > 0)
#   LASTKV_SHARED_STORAGE  1 (default) = shared 1-layer KV storage ON
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

: "${CONFIG:?set CONFIG=configs/lastkv_nvs_<stage>.yaml}"
[ -f "${CONFIG}" ] || { echo "no such config: ${CONFIG}" >&2; exit 2; }
EXP_NAME="${EXP_NAME:-$(basename "${CONFIG}" .yaml)}"
export OUT_ROOT="${OUT_ROOT:-./outputs}"

NNODES="${NNODES:-1}"
NODE_RANK="${NODE_RANK:-0}"
MASTER_ADDR="${MASTER_ADDR:-localhost}"
MASTER_PORT="${MASTER_PORT:-12345}"
PY_BIN="${PY_BIN:-$(command -v python3 || command -v python || true)}"
[ -n "${PY_BIN}" ] || { echo "[FATAL] no python3/python on PATH (set PY_BIN)" >&2; exit 1; }
if [ -z "${GPUS_PER_NODE:-}" ]; then
  GPUS_PER_NODE="$("${PY_BIN}" -c 'import torch;print(torch.cuda.device_count())' 2>/dev/null || echo 0)"
  [ "${GPUS_PER_NODE}" != "0" ] || {
    echo "[FATAL] torch reports 0 visible GPUs. Set GPUS_PER_NODE explicitly or check CUDA_VISIBLE_DEVICES." >&2
    exit 1
  }
fi
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export LASTKV_SHARED_STORAGE="${LASTKV_SHARED_STORAGE:-1}"

if grep -qE '^\s*perceptual_loss_weight:\s*(0*[1-9][0-9]*|0?\.[0-9]*[1-9])' "${CONFIG}"; then
  : "${VGG19_MAT_PATH:?this config uses VGG19 perceptual loss -- set VGG19_MAT_PATH to imagenet-vgg-verydeep-19.mat}"
  sz=$(stat -c%s "${VGG19_MAT_PATH}" 2>/dev/null || echo 0)
  [ "${sz}" = "534904783" ] || { echo "[FATAL] VGG19 weights are ${sz} bytes, expected 534904783: ${VGG19_MAT_PATH}" >&2; exit 1; }
fi

export WANDB_DIR_ROOT="${WANDB_DIR_ROOT:-${OUT_ROOT}/wandb}"
mkdir -p "${WANDB_DIR_ROOT}" 2>/dev/null || true

declare -a OVERRIDES=(-s exp_name "${EXP_NAME}")
OVERRIDES+=(-s training.num_workers "${NUM_WORKERS:-4}")
[ -n "${BSZ:-}" ] && OVERRIDES+=(-s training.batch_size_per_gpu "${BSZ}")

OWN_DIR="${OUT_ROOT}/${EXP_NAME}"
declare -a LOAD_ARGS=()

if [ -n "${LOAD_DIR:-}" ]; then
  ls "${LOAD_DIR}"/ckpt_*.pt >/dev/null 2>&1 || {
    echo "[FATAL] LOAD_DIR=${LOAD_DIR} holds no ckpt_*.pt." >&2
    exit 1
  }
  if [ "$(readlink -f "${LOAD_DIR}" 2>/dev/null)" = "$(readlink -f "${OWN_DIR}" 2>/dev/null)" ]; then
    echo "[FATAL] LOAD_DIR equals this run's own output dir (${OWN_DIR}). Resumes need no LOAD_DIR." >&2
    exit 1
  fi
  if ls "${OWN_DIR}"/ckpt_*.pt >/dev/null 2>&1; then
    echo "[FATAL] LOAD_DIR is set for a stage hop, but ${OWN_DIR} already contains checkpoints." >&2
    exit 1
  fi
  LOAD_ARGS=(--load "${LOAD_DIR}")
  if [ "${PARENT_RESET:-1}" = "1" ]; then
    OVERRIDES+=(-s training.force_reset_training_state True -s training.wandb_resume never)
  else
    OVERRIDES+=(-s training.wandb_resume never)
  fi
elif ls "${OWN_DIR}"/ckpt_*.pt >/dev/null 2>&1; then
  latest="$(ls "${OWN_DIR}"/ckpt_*.pt | sort | tail -1)"
  echo "[INFO] resuming from ${latest} (preserving optimizer, LR schedule, and global step)"
  OVERRIDES+=(-s training.wandb_resume allow)
else
  echo "[INFO] no checkpoint in ${OWN_DIR} -- training from scratch"
fi

if [ "${SMOKE:-0}" = "1" ]; then
  OVERRIDES+=(
    -s training.max_fwdbwd_passes 50
    -s training.torch_compile False
    -s training.print_every 1
    -s training.checkpoint_every 25
    -s training.vis_every 25
    -s training.wandb_offline True
  )
fi

# shellcheck disable=SC2206
[ -n "${EXTRA:-}" ] && OVERRIDES+=(${EXTRA})

echo "=== torchrun: nnodes=${NNODES} node_rank=${NODE_RANK} gpus=${GPUS_PER_NODE} master=${MASTER_ADDR}:${MASTER_PORT} kv_shared=${LASTKV_SHARED_STORAGE} ==="
echo "=== config=${CONFIG} exp=${EXP_NAME} out=${OUT_ROOT} ==="
exec torchrun \
  --nproc_per_node="${GPUS_PER_NODE}" \
  --nnodes="${NNODES}" \
  --node_rank="${NODE_RANK}" \
  --rdzv-id="${RDZV_ID:-lastkv-nvs-${EXP_NAME}}" \
  --rdzv-backend=c10d \
  --rdzv-endpoint="${MASTER_ADDR}:${MASTER_PORT}" \
  trainer.py "${CONFIG}" "${OVERRIDES[@]}" "${LOAD_ARGS[@]}"
