#!/bin/sh
# Train CAT-Seg with the relevancy head (eval_fine-style, no transformer aggregator).
#
# Usage:
#   sh run_relevancy.sh NUM_GPUS OUTPUT_DIR [EXTRA train_net.py opts...]
#
# Config file defaults to configs/vitb_384_relevancy.yaml. Override with:
#   CATSEG_CONFIG=/path/to.yaml sh run_relevancy.sh 2 ./output/relevancy
#
# Examples:
#   sh run_relevancy.sh 2 ./output/relevancy_coco
#   sh run_relevancy.sh 1 ./out SOLVER.MAX_ITER 20000 DATASETS.TRAIN '("my_train",)'
#
# Note: set DATASETS / NUM_CLASSES / class JSON in the yaml or pass MODEL.SEM_SEG_HEAD.* here.

config=configs/vitb_384_relevancy.yaml
gpus=4
output=outputs_cadis_relevancy

shift 3
OPTS="$@"

python train_net.py \
    --config-file $config \
    --num-gpus $gpus \
    --dist-url "auto" \
    --resume \
    OUTPUT_DIR $output \
    $OPTS
