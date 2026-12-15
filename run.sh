#!/bin/sh

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$SCRIPT_DIR"

CONFIG="${CONFIG:-configs/vitb_384.yaml}"
GPUS="${GPUS:-4}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs_cadis_agg}"

python train_net.py --config-file "$CONFIG" \
 --num-gpus "$GPUS" \
 --dist-url "auto" \
 --resume \
 OUTPUT_DIR "$OUTPUT_DIR" \
 "$@"
