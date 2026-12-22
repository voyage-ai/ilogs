#!/usr/bin/env bash
# Agent logs: what higher thresholds of the heavy-string tree (T rows) and of the short-string table (q8) cost, on the index of run_small2.
#SBATCH -p P4
#SBATCH --gres=gpu:0
#SBATCH -c 128
#SBATCH -t 1:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH -o /data20/chandan.singh/fast-search/slurm_logs/%x-%j.out
set -euo pipefail
ROOT=/data20/chandan.singh/fast-search; FS=$HOME/misc/ilogs/research/search; PY=$ROOT/.venv/bin/python
D=$ROOT/data/alog; W=/scratch/$USER/fast-search/devtrim; R=$FS/results/agent; B=build_s3; X=$FS/fsx/$B
export OMP_WAIT_POLICY=active FSX_SNIP_SCAN=4096 FSX_BUILD=$B
mkdir -p "$W"; trap 'rm -rf "$W"' EXIT
cp -r "$ROOT/index/fsx_alog_rl/prep" "$ROOT/index/fsx_alog_s2/index_rl1" "$W/"; I=$W/index_rl1; sed -i "s#$ROOT/index/fsx_alog_rl/prep#$W/prep#g" "$I/parts.txt"
b() { echo "== $1 $(ls -l $I/q8.bin $I/ht.bin | awk '{print $5}' | tr '\n' ' ')"; numactl --cpunodebind=0 --membind=0 $PY "$FS/scripts/bench_agent.py" --engine fsx --index "$I" --queries "$D/queries_tune.json" --mode ram --out "$R/tune/$1.json"; }
b trim_ref
for T in 1024 4096; do rm "$I/q8.bin" "$I/q3.bin"; FSX_Q8_T=$T "$X/fsx_qtab" "$I" 128 >/dev/null; b trim_q$T; done
for T in 512 1024; do "$X/fsx_heavy" "$I" 128 $T 4096 write >/dev/null; b trim_h$T; done
b trim_last_again
echo "all done $(TZ=America/New_York date)"
