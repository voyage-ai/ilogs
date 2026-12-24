#!/usr/bin/env bash
# Agent logs, round 5 (build_r7): results after the 10th, reading back and opening rows in turns with growing budgets, on the kept index fsx_alog_f3. CPU only.
#SBATCH -p P3
#SBATCH --gres=gpu:0
#SBATCH -c 128
#SBATCH -t 1:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH -o /data20/chandan.singh/fast-search/slurm_logs/%x-%j.out
set -euo pipefail
ROOT=/data20/chandan.singh/fast-search; FS=$HOME/misc/ilogs/research/search; PY=$ROOT/.venv/bin/python; K=$ROOT/index/fsx_alog_f3; W=/scratch/$USER/fast-search/devpg3; R=$FS/results/agent/pages3
[ -f "$K/.done" ]; mkdir -p "$W" "$R"; trap 'rm -rf "$W"' EXIT; cp -r "$K/prep" "$K/index_f3_1" "$W/"; I=$W/index_f3_1; sed -i "s#$K/prep#$W/prep#g" "$I/parts.txt"; $PY "$FS/scripts/bench_base.py" queries "$W"
export OMP_WAIT_POLICY=active ILOGS_SNIP_SCAN=4096 ILOGS_BUILD=build_r7; N="numactl --cpunodebind=0 --membind=0"
$N $PY "$FS/scripts/bench_pages.py" "$I" "$W" "$R/pages.json"
$N $PY "$FS/scripts/bench_base.py" ilogs "$I" "$W" "$R/events.json" | cut -c1-100
echo "all done $(TZ=America/New_York date)"
