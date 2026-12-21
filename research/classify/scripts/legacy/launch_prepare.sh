#!/bin/bash
# Launch the luxical-repo benchmark preparation scripts in the background.
export HF_HOME=/data20/chandan.singh/cache/aug-linear/hf_cache
LOG=~/misc/ilogs/research/classify/logs
cd /data20/chandan.singh/cache/aug-linear/luxical_repo/projects/eval_luxical
for t in "$@"; do
  nohup ../../.venv/bin/python -m evaluations.$t.prepare > $LOG/prepare_$t.log 2>&1 &
done
