#!/bin/sh
# Train CAT-Seg with the relevancy head (eval_fine-style, no transformer aggregator).
#
# Examples:
#   ./run_relevancy.sh
#   CONFIG=configs/vitb_384_relevancy.yaml GPUS=2 OUTPUT_DIR=outputs/relevancy ./run_relevancy.sh
#   ./run_relevancy.sh SOLVER.MAX_ITER 20000 DATASETS.TRAIN '("my_train",)'
#
# Env:
#   CONFIG       YAML config (default: configs/vitb_384_relevancy.yaml)
#   GPUS         number of GPUs (default: 4)
#   OUTPUT_DIR   output directory (default: outputs_cadis_relevancy)

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$SCRIPT_DIR"

CONFIG="${CONFIG:-configs/vitb_384_relevancy.yaml}"
GPUS="${GPUS:-4}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs_cadis_relevancy}"

python train_net.py \
    --config-file "$CONFIG" \
    --num-gpus "$GPUS" \
    --dist-url "auto" \
    --resume \
    OUTPUT_DIR "$OUTPUT_DIR" \
    "$@"
