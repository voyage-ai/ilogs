#!/usr/bin/env bash
# Agent logs: query kinds beyond counting (bench_kinds.py) by class and number of matches, on the index of run_f1.sbatch, one segment, one thread.
#SBATCH -p P4
#SBATCH --gres=gpu:0
#SBATCH -c 128
#SBATCH -t 1:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH -o /data20/chandan.singh/fast-search/slurm_logs/%x-%j.out
set -euo pipefail
ROOT=/data20/chandan.singh/fast-search; FS=$HOME/misc/ilogs/research/search; PY=$ROOT/.venv/bin/python; K=$ROOT/index/fsx_alog_f1; W=/scratch/$USER/fast-search/kinds
[ -f "$K/.done" ] || exit 1
mkdir -p "$W"; trap 'rm -rf "$W"' EXIT; cp -r "$K/prep" "$K/index_f1_1" "$W/"; sed -i "s#$K/prep#$W/prep#g" "$W/index_f1_1/parts.txt"
FSX_BUILD=build_q1 numactl --cpunodebind=0 --membind=0 $PY "$FS/scripts/bench_kinds.py" "$W/index_f1_1" "$ROOT/data/alog/queries_report.json" "$FS/results/agent/kinds.json"
FSX_BUILD=build_q1 numactl --cpunodebind=0 --membind=0 $PY "$FS/scripts/bench_greps.py" "$W/index_f1_1" "$ROOT/data/alog/queries_grep.json" "$FS/results/agent/greps_bench.json"
echo "all done $(TZ=America/New_York date)"
