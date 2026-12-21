#!/usr/bin/env bash
# Submit one 1-GPU lphp02_sweep job per line of a sweep file: ilhp02_submit.sh research/hutter_prize/sweeps/s01.txt [time]
cd /data/chandan.singh/misc/ilogs/research/compress
T=${2:-02:30:00}
grep -v '^#' "$1" | cut -f1 | while read -r n; do
  [ -z "$n" ] && continue
  echo -n "$n "; SWEEP=$1 ONLY=$n sbatch --export=ALL --parsable --job-name=ilhp02-$n --gres=gpu:1 --cpus-per-task=10 --mem=110G --time=$T research/hutter_prize/scripts/ilhp02_sweep.sbatch
done
