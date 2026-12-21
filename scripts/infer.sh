#!/bin/bash
# Generate every clip of a split with the released model, sharded over GPUs.
# Existing outputs are skipped, so the script can be re-run to fill in missing clips.
#   GPUS=0,1,2,3 bash scripts/infer.sh unseen results/lego [extra infer.py args]
set -eu
cd "$(dirname "$0")/.."
SPLIT=${1:?split (seen | unseen | egohumans | egobody | nymeria)}
OUT=${2:-results/lego}
GPUS=${GPUS:-$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd,)}   # default: every GPU; e.g. export GPUS=0,1,2,3
META=$(python -c "from core.datasets import split_dir; print(split_dir('$SPLIT') / 'meta_infer.json')")
[ -f "$META" ] || python eval.py infer-meta --set "$SPLIT"
N=$(python -c "import json;print(len(json.load(open('$META'))['test_datasets']))")
# fetch what is missing once, before the shards start (skipped when the weights are given explicitly)
case " ${*:3} " in *--model_path*|*--lora_path*) ;; *) python -m core.weights lora wan ;; esac
IFS=',' read -ra G <<< "$GPUS"; NG=${#G[@]}
mkdir -p "$OUT/$SPLIT"
for i in "${!G[@]}"; do
  IDX=$(seq -s, "$i" "$NG" $((N - 1)))          # round-robin over the GPUs
  [ -n "$IDX" ] || continue                     # more GPUs than clips
  CUDA_VISIBLE_DEVICES=${G[$i]} python infer.py --meta_data_file "$META" --split "$SPLIT" \
      --out "$OUT/$SPLIT" --idx_list "$IDX" "${@:3}" &
done
wait
echo "generated: $(ls "$OUT/$SPLIT"/*.mp4 | wc -l)/$N -> $OUT/$SPLIT"
