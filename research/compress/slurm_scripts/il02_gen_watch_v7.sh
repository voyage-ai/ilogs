#!/usr/bin/env bash
# il02-gen v7 watcher (2026-12-13): every 5 min, submits il02_gen_panel.sbatch for each new complete merge dir (merged_step<N>,
# merged; model.safetensors.sha256 present, nothing written for 2 min) of the v7 round:
#   short (4K-event DEV panel + quality_diag Fig. 2a context): v7s_lr6 v7s_lr12 v7s_lr3
#   long (16K / 32K-event DEV panel, no Fig. 2a run):          v7l_lr3 v7l_lr6
# A final "merged" identical (sha256) to a scored merged_step<N> is not scored again. Submitted dirs go to $STATE.
# Run: nohup bash slurm_scripts/il02_gen_watch_v7.sh > /data20/chandan.singh/results/gen_panel/watch_v7.log 2>&1 &
LC=/data/chandan.singh/misc/ilogs; R=/data20/chandan.singh/runs/lp03_ft
STATE=${STATE:-/data20/chandan.singh/results/gen_panel/watch_v7_submitted.txt}; touch $STATE
SHORT=${SHORT:-"v7s_lr6 v7s_lr12 v7s_lr3"}; LONG=${LONG:-"v7l_lr3 v7l_lr6"}; SEGS_LONG=${SEGS_LONG:-"16384 32768"}
DEADLINE=$(TZ=America/New_York date -d "${DEADLINE:-2026-12-14 12:00}" +%s)
while [ $(date +%s) -lt $DEADLINE ]; do
  for run in $SHORT $LONG; do
    for d in $R/$run/merged_step* $R/$run/merged; do
      [ -f $d/model.safetensors.sha256 ] && [ -f $d/config.json ] || continue
      grep -qx "$d" $STATE && continue
      [ $(( $(date +%s) - $(stat -c %Y $(ls -t $d/* | head -1)) )) -gt 120 ] || continue
      b=$(basename $d); name=$run$([ "$b" = merged ] || echo _${b#merged_})
      dup=""; for x in $(grep "^$R/$run/merged_step" $STATE); do cmp -s $x/model.safetensors.sha256 $d/model.safetensors.sha256 && dup=$x; done
      if [ -n "$dup" ]; then echo "$d" >> $STATE; echo "$(TZ=America/New_York date '+%F %T ET') $name = $(basename $dup) (same sha256), not rescored"; continue; fi
      case " $LONG " in *" $run "*) segs=$SEGS_LONG; qd=0; t=01:30:00;; *) segs=""; qd=1; t=00:45:00;; esac
      j=$(cd $LC && MODEL=$d NAME=$name SEGS="$segs" QD=$qd sbatch --parsable --time=$t --job-name=il02-gen-$name slurm_scripts/il02_gen_panel.sbatch)
      echo "$d" >> $STATE; echo "$(TZ=America/New_York date '+%F %T ET') submitted $name job $j"
    done
  done
  n=0; for run in $SHORT $LONG; do grep -qx "$R/$run/merged" $STATE && n=$((n+1)); done
  [ $n -eq $(echo $SHORT $LONG | wc -w) ] && break
  sleep 300
done
echo "$(TZ=America/New_York date '+%F %T ET') watcher done"
