#!/usr/bin/env bash
# Agent logs: results after the 10th of common strings (bench_pages.py) on the index of run_f2.sbatch, one segment. CPU only.
#SBATCH -p P3
#SBATCH --gres=gpu:0
#SBATCH -c 128
#SBATCH -t 1:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH -o /data20/chandan.singh/fast-search/slurm_logs/%x-%j.out
set -euo pipefail
ROOT=/data20/chandan.singh/fast-search; FS=$HOME/misc/ilogs/research/search; PY=$ROOT/.venv/bin/python; K=$ROOT/index/fsx_alog_f2; W=/scratch/$USER/fast-search/pages
[ -f "$K/.done" ]; mkdir -p "$W"; trap 'rm -rf "$W"' EXIT; cp -r "$K/prep" "$K/index_f2_1" "$W/"; sed -i "s#$K/prep#$W/prep#g" "$W/index_f2_1/parts.txt"; $PY "$FS/scripts/bench_base.py" queries "$W"
OMP_WAIT_POLICY=active FSX_BUILD=build_f3 numactl --cpunodebind=0 --membind=0 $PY "$FS/scripts/bench_pages.py" "$W/index_f2_1" "$W" "$FS/results/agent/pages.json"
echo "all done $(TZ=America/New_York date)"
