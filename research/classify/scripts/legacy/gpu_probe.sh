#!/bin/bash
# Fit probes (linear = Aug-Linear; mlp = the paper protocol, used only for the Luxical-Two baseline) on saved embeddings, one task per GPU at a time.
# Usage: gpu_probe.sh EMB "HEADS" "EXTRA ARGS" TASK [TASK...]
cd ~/misc/ilogs/research/classify
W=${NGPU:-8}
E=$1; HEADS=$2; EXTRA=$3; shift 3
i=0
for t in "$@"; do
  (for h in $HEADS; do CUDA_VISIBLE_DEVICES=$((i % W)) .venv/bin/python -m al.run_probe --emb $E --task $t --head $h --threads 8 $EXTRA 2>&1 | tail -1 | cut -c1-260; done) &
  i=$((i + 1))
  [ $((i % W)) -eq 0 ] && wait
done
wait
