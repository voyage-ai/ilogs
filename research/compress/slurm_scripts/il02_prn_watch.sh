#!/usr/bin/env bash
# il02-prn: submit il02_prn_post.sbatch (eval only) for each midpoint merge of ARM's heal when it appears (the final merge is the driver's POST).
# ARM=12 nohup bash slurm_scripts/il02_prn_watch.sh > slurm_scripts/slurm_logs/il02-prn12-watch.out 2>&1 &
cd /data/chandan.singh/misc/ilogs/research/compress; R=/data20/chandan.singh/runs/lp03_ft/${NAME:-prn${ARM:?}_heal}
ST=${STEPS:-30000}; ME=${MERGE_EVERY:-10000}
for s in $(seq $ME $ME $((ST - 1))); do
  until [ -f $R/merged_step$s/config.json ] && [ -f $R/merged_step$s/model.safetensors ]; do sleep 120; done; sleep 120
  echo "$(TZ=America/New_York date '+%F %T %Z') step $s eval job $(MERGED=$R/merged_step$s sbatch --parsable --job-name=il02-prn$ARM-eval-$((s/1000))k slurm_scripts/il02_prn_post.sbatch)"
done
