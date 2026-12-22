#!/usr/bin/env bash
# Agent logs: events, sessions and the newest 10 events stored in every node of the common-string tree (fsx_heavy: ev.bin) on the index of run_f1.
# The strings of run_base.sbatch, the searches of agents, and the counts of queries_tune.json against the code without it. CPU only.
#SBATCH -p P3
#SBATCH --gres=gpu:0
#SBATCH -c 128
#SBATCH -t 1:30:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH -o /data20/chandan.singh/fast-search/slurm_logs/%x-%j.out
set -euo pipefail
ROOT=/data20/chandan.singh/fast-search; FS=$HOME/misc/ilogs/research/search; PY=$ROOT/.venv/bin/python; K=$ROOT/index/fsx_alog_f1; W=/scratch/$USER/fast-search/devev; R=$FS/results/agent; D=$ROOT/data/alog
mkdir -p "$W" "$R/base" "$R/events"; trap 'rm -rf "$W"' EXIT; cp -r "$K/prep" "$K/index_f1_1" "$W/"; I=$W/index_f1_1; sed -i "s#$K/prep#$W/prep#g" "$I/parts.txt"; echo "copied $(hostname -s) $(TZ=America/New_York date)"
export OMP_WAIT_POLICY=active FSX_SNIP_SCAN=4096
c() { FSX_BUILD=$1 numactl --cpunodebind=0 --membind=0 $PY "$FS/scripts/bench_agent.py" --engine fsx --index "$I" --queries "$D/queries_tune.json" --mode ram --out "$R/events/$2.json" | sed "s/^/$2: /"; }
c build_f1 count_before
"$FS/fsx/build_ev/fsx_heavy" "$I" 128 256 4096 write | tee "$R/events/build.jsonl" | tail -n 2; ls -l "$I"/ht.bin "$I"/ev.bin | awk '{print $5,$9}'
FSX_BUILD=build_ev TEST_MMAP_ONLY=1 $PY "$FS/tests/test_fsx.py" "$I" 200 | tail -n 1
$PY "$FS/scripts/bench_base.py" queries "$W"
FSX_BUILD=build_ev numactl --cpunodebind=0 --membind=0 $PY "$FS/scripts/bench_base.py" fsx "$I" "$W" "$R/base/fsx_ev.json"
FSX_BUILD=build_ev numactl --cpunodebind=0 --membind=0 $PY "$FS/scripts/bench_greps.py" "$I" "$D/queries_grep.json" "$R/greps_bench_ev.json"
c build_ev count_after; c build_f1 count_before_again; c build_ev count_after_again
cp "$I/ht.bin" "$K/index_f1_1/ht.bin.tmp"; cp "$I/ev.bin" "$K/index_f1_1/ev.bin.tmp"; mv "$K/index_f1_1/ht.bin.tmp" "$K/index_f1_1/ht.bin"; mv "$K/index_f1_1/ev.bin.tmp" "$K/index_f1_1/ev.bin"
echo "all done $(TZ=America/New_York date)"
