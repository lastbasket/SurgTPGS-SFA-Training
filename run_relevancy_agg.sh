#!/usr/bin/env bash
# Train CAT-Seg with relevancy head + RelevancyAggregator (USE_MULTI_SCALE_AGGREGATION).
#
# Examples:
#   ./run_relevancy_agg.sh
#   CONFIG=configs/vitb_384_relevancy_aggregator.yaml GPUS=2 OUTPUT_DIR=outputs/my_run ./run_relevancy_agg.sh
#   ./run_relevancy_agg.sh MODEL.WEIGHTS /path/to/model_final.pth
#   ./run_relevancy_agg.sh --resume
#
# Env:
#   CONFIG       YAML config (default: configs/vitb_384_relevancy_aggregator.yaml)
#   GPUS         number of GPUs (default: 4)
#   OUTPUT_DIR   OUTPUT_DIR for logs/checkpoints (default: outputs_cholecseg_agg_new)
#   MODEL_WEIGHTS  if set, prepends MODEL.WEIGHTS "$MODEL_WEIGHTS" to the command

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

CONFIG="${CONFIG:-configs/vitb_384_relevancy_aggregator.yaml}"
GPUS="${GPUS:-4}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs_cholecseg_agg_new}"

args=(
  python train_net.py
  --config-file "${CONFIG}"
  --num-gpus "${GPUS}"
  --dist-url auto
  OUTPUT_DIR "${OUTPUT_DIR}"
)

if [[ -n "${MODEL_WEIGHTS:-}" ]]; then
  args+=(MODEL.WEIGHTS "${MODEL_WEIGHTS}")
fi

if [[ "$#" -gt 0 ]]; then
  args+=("$@")
fi

echo "Running: ${args[*]}"
exec "${args[@]}"
