#!/usr/bin/env bash
# Train CAT-Seg with RelevancyAggregator while freezing the original CLIP.
# Only the aggregator parameters are updated (CLIP_FINETUNE != attention/prompt/full).
#
# Examples:
#   ./run_relevancy_agg_freeze_CLIP.sh
#   CONFIG=configs/vitb_384_relevancy_aggregator.yaml GPUS=2 OUTPUT_DIR=outputs/my_run ./run_relevancy_agg_freeze_CLIP.sh
#   ./run_relevancy_agg_freeze_CLIP.sh MODEL.WEIGHTS /path/to/model_final.pth
#   ./run_relevancy_agg_freeze_CLIP.sh --resume
#
# Env:
#   CONFIG       YAML config (default: configs/vitb_384_relevancy_aggregator.yaml)
#   GPUS         number of GPUs (default: 4)
#   OUTPUT_DIR   OUTPUT_DIR for logs/checkpoints (default: outputs_endovis_agg_freeze_CLIP)
#   MODEL_WEIGHTS  if set, prepends MODEL.WEIGHTS "$MODEL_WEIGHTS" to the command
#   CONDA_ENV    optional conda environment to activate before training
#   CONDA_EXE    optional path to the conda executable (auto-detected if available)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

if [[ -n "${CONDA_ENV:-}" ]]; then
  if [[ -n "${CONDA_EXE:-}" ]]; then
    CONDA_BIN="${CONDA_EXE}"
  else
    CONDA_BIN="$(command -v conda || true)"
  fi
  if [[ -z "${CONDA_BIN}" || ! -x "${CONDA_BIN}" ]]; then
    echo "CONDA_ENV='${CONDA_ENV}' is set, but the conda executable was not found." >&2
    exit 1
  fi
  CONDA_BASE="$("${CONDA_BIN}" info --base)"
  source "${CONDA_BASE}/etc/profile.d/conda.sh"
  conda activate "${CONDA_ENV}"
fi

CONFIG="${CONFIG:-configs/vitb_384_relevancy_aggregator.yaml}"
GPUS="${GPUS:-4}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs_endovis_agg_freeze_CLIP}"
# Use all four physical GPUs (0-3), same as run_relevancy_agg.sh.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
echo "Using CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}, num-gpus=${GPUS}"

args=(
  python train_net.py
  --config-file "${CONFIG}"
  --num-gpus "${GPUS}"
  --dist-url auto
  OUTPUT_DIR "${OUTPUT_DIR}"
  MODEL.SEM_SEG_HEAD.CLIP_FINETUNE frozen
  MODEL.SEM_SEG_HEAD.NUM_CLASSES 12
  MODEL.SEM_SEG_HEAD.TRAIN_CLASS_JSON datasets/endovis.json
  MODEL.SEM_SEG_HEAD.TEST_CLASS_JSON datasets/endovis.json
)

if [[ -n "${MODEL_WEIGHTS:-}" ]]; then
  args+=(MODEL.WEIGHTS "${MODEL_WEIGHTS}")
fi

if [[ "$#" -gt 0 ]]; then
  args+=("$@")
fi

echo "Running: ${args[*]}"
exec "${args[@]}"
