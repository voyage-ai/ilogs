#!/usr/bin/env bash
# v28q: submit il02_v28q_eval.sbatch for merged_step5000 / merged_step10000 when each appears (the final merge is the driver's POST).
cd /data/chandan.singh/misc/ilogs/research/compress; R=/data20/chandan.singh/runs/lp03_ft/v28q_heal
for s in 5000 10000; do
  until [ -f $R/merged_step$s/config.json ] && [ -f $R/merged_step$s/model.safetensors ]; do sleep 60; done; sleep 120
  echo "$(TZ=America/New_York date '+%F %T %Z') step $s eval job $(MERGED=$R/merged_step$s sbatch --parsable --job-name=il02-v28q-eval-$((s/1000))k slurm_scripts/il02_v28q_eval.sbatch)"
done
