#!/bin/bash
# Synthesizer conditions for one split, sharded over GPUs.
#   bash scripts/precompute.sh unseen                          # 100 clips, one GPU is enough
#   GPUS=0,1,2,3 bash scripts/precompute.sh seen               # 388 clips
#   bash scripts/precompute.sh egohumans                       # transfer sets work the same way
# Output: data/conditions/{grayconf,render,conf}/<split>/   (see tools/precompute.py)
set -eu
cd "$(dirname "$0")/.."
SPLIT=${1:?split (seen | unseen | egohumans | egobody | nymeria)}
GPUS=${GPUS:-$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd,)}   # default: every GPU; e.g. export GPUS=0,1,2,3
# fetch what is missing once, before the shards start (skipped when the weights are given explicitly)
case " ${*:2} " in *--f_ckpt*|*--vae_path*) ;; *) python -m core.weights synthesizer vae ;; esac
IFS=',' read -ra G <<< "$GPUS"
for i in "${!G[@]}"; do
  CUDA_VISIBLE_DEVICES=${G[$i]} python tools/precompute.py --split "$SPLIT" --shard "$i" --num_shards "${#G[@]}" "${@:2}" &
done
wait
