#!/bin/bash
# One command from conditions to the scored table for a whole dataset.
#   bash scripts/eval.sh --dataset egoexo4d      # seen (388) + unseen (100), the paper's Table 1
#   bash scripts/eval.sh --dataset egohumans     # transfer sets: egohumans | egobody | nymeria
# For every split of the dataset this
#   1. builds the synthesizer conditions that are missing (tools/precompute.py, sharded over GPUS),
#   2. generates the clips that are missing (infer.py, sharded over GPUS; nothing is regenerated),
#   3. scores the generated videos (eval.py eval) and writes results_<split>.txt + results_table.txt.
# If every clip is already generated, only step 3 runs.
# Outputs: results/lego/<split>/*.mp4, results/lego/results_<split>.{txt,json}, results/lego/results_table.txt
#
# Extra options are passed to `eval.py run`, e.g. --sets unseen, --metrics image,video, --out results/mine.
set -eu
cd "$(dirname "$0")/.."

GPUS=${GPUS:-$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd,)}   # default: every GPU; e.g. export GPUS=0,1,2,3

python eval.py run --gpus "$GPUS" "$@"
