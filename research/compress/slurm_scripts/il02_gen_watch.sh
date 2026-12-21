#!/usr/bin/env bash
# il02-gen watcher (2026-12-13): every 5 min, submits il02_gen_panel.sbatch for each new merge dir (merged_step<N>, merged) of the
# mix v6 heals v6_13l / v6_12l once it is complete (model.safetensors.sha256 present, nothing written for 2 min). Submitted dirs
# are listed in $STATE. Stops when both final merges are submitted or at the deadline. Run: nohup bash il02_gen_watch.sh &
LC=/data/chandan.singh/misc/ilogs; R=/data20/chandan.singh/runs/lp03_ft
STATE=${STATE:-/data20/chandan.singh/results/gen_panel/watch_submitted.txt}; touch $STATE
DEADLINE=$(TZ=America/New_York date -d "${DEADLINE:-2026-12-13 10:00}" +%s)
while [ $(date +%s) -lt $DEADLINE ]; do
  for run in v6_13l v6_12l; do
    for d in $R/$run/merged_step* $R/$run/merged; do
      [ -f $d/model.safetensors.sha256 ] && [ -f $d/config.json ] || continue
      grep -qx "$d" $STATE && continue
      [ $(( $(date +%s) - $(stat -c %Y $(ls -t $d/* | head -1)) )) -gt 120 ] || continue
      b=$(basename $d); name=$run$([ "$b" = merged ] || echo _${b#merged_})
      j=$(cd $LC && MODEL=$d NAME=$name sbatch --parsable --job-name=il02-gen-$name slurm_scripts/il02_gen_panel.sbatch)
      echo "$d" >> $STATE; echo "$(TZ=America/New_York date '+%F %T ET') submitted $name job $j"
    done
  done
  grep -qx "$R/v6_13l/merged" $STATE && grep -qx "$R/v6_12l/merged" $STATE && break
  sleep 300
done
echo "$(TZ=America/New_York date '+%F %T ET') watcher done"
