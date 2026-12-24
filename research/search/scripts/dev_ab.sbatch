#!/usr/bin/env bash
# Agent logs: v6 and v7 in turns on one node, same index files (counts and events of the report); word lists with fewer page faults. CPU only.
#SBATCH -p P3
#SBATCH --gres=gpu:0
#SBATCH -c 128
#SBATCH -t 1:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH -o /data20/chandan.singh/fast-search/slurm_logs/%x-%j.out
set -euo pipefail
ROOT=/data20/chandan.singh/fast-search; FS=$HOME/misc/ilogs/research/search; PY=$ROOT/.venv/bin/python; K=$ROOT/index/fsx_alog_f3; W=/scratch/$USER/fast-search/ab; R=$FS/results/agent/v7/ab; D=$ROOT/data/alog
export OMP_WAIT_POLICY=active ILOGS_SNIP_SCAN=4096 ILOGS_SEG_THREADS=1; mkdir -p "$W/ilogs_search" "$R"; trap 'rm -rf "$W"' EXIT; cp -r "$FS/ilogs_search/build_r6" "$FS/ilogs_search/build_g13" "$W/ilogs_search/"; cp -r "$K/prep" "$K/index_f3_1" "$D/chunks" "$W/"; I=$W/index_f3_1; sed -i "s#$K/prep#$W/prep#g" "$I/parts.txt"; echo "copied $(hostname -s) $(TZ=America/New_York date)"
$PY "$FS/scripts/bench_base.py" queries "$W"
for i in 1 2 3; do for B in build_r6 build_g13; do echo "== $B $i"; ILOGS_BUILD=$B numactl --cpunodebind=0 --membind=0 $PY "$FS/scripts/bench_agent.py" --engine ilogs --index "$I" --queries "$D/queries_report.json" --mode ram --out "$R/$B.$i.json" | tail -n 1
    ILOGS_BUILD=$B numactl --cpunodebind=0 --membind=0 $PY "$FS/scripts/bench_base.py" ilogs "$I" "$W" "$R/$B.$i.agents.json" | tail -n 1; done; done
unset OMP_WAIT_POLICY; md5sum "$I/words.bin"
numactl --interleave=all "$W/ilogs_search/build_g13/ilogs_words" "$I" 128
MALLOC_ARENA_MAX=512 MALLOC_MMAP_THRESHOLD_=17179869184 MALLOC_TRIM_THRESHOLD_=17179869184 MALLOC_TOP_PAD_=67108864 numactl --interleave=all "$W/ilogs_search/build_g13/ilogs_words" "$I" 128; md5sum "$I/words.bin"
echo "all done $(TZ=America/New_York date)"
