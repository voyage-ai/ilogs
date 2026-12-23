#!/bin/bash
# Embed all available tasks with Luxical-Two on CPU (dev node) and fit the paper's MLP probe.
cd ~/misc/ilogs/research/classify
export CUDA_VISIBLE_DEVICES="" RAYON_NUM_THREADS=32 NUMBA_NUM_THREADS=32 OMP_NUM_THREADS=32 HF_HOME=/data20/chandan.singh/cache/aug-linear/hf_cache
for t in "$@"; do
  .venv/bin/python -m al.embed_luxical $t 2>&1 | grep '^{'
  .venv/bin/python -m al.run_probe --emb luxical-two --task $t --head mlp --threads 32 2>&1 | tail -1
done
