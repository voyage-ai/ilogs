#!/usr/bin/env bash
# Report 02: 24-byte table on repetitive text (kept agent-log index): run ends by galloping instead of stepping, rare blocks
# searched beyond the 5th. Candidate cap and depth chosen on queries_tune.json (seed 1); old and new code then compared on
# queries_report.json (seed 2, used for nothing else). Usage: sbatch -J ilal02-dev-run scripts/old/dev_run.sbatch
#SBATCH -p P4
#SBATCH --gres=gpu:0
#SBATCH -c 128
#SBATCH -t 2:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH -o /data20/chandan.singh/fast-search/slurm_logs/%x-%j.out
set -euo pipefail
ROOT=/data20/chandan.singh/fast-search; FS=$HOME/misc/ilogs/research/search; PY=$ROOT/.venv/bin/python
D=$ROOT/data/alog; K=$ROOT/index/fsx_alog; W=/scratch/$USER/fast-search/devrun; R=$FS/results/agent
export OMP_WAIT_POLICY=active ILOGS_SNIP_SCAN=4096
mkdir -p "$W" "$R/tune"; trap 'rm -rf "$W"' EXIT
cp -r "$K/prep" "$K/index_alog" "$W/"; IDX=$W/index_alog
find "$IDX" -name parts.txt -exec sed -i "s#$K/prep#$W/prep#g" {} +
echo "copied $(hostname -s) $(TZ=America/New_York date)"
ILOGS_BUILD=build_run TEST_MMAP_ONLY=1 $PY "$FS/tests/test_text_index.py" "$IDX" 200 | tail -n 1
b() { local q=$1 out=$2 m=$3 bd=$4; shift 4; echo "== $out $*"; env "$@" ILOGS_BUILD=$bd numactl --cpunodebind=0 --membind=0 $PY "$FS/scripts/bench_agent.py" --engine ilogs \
    --index "$IDX" --queries "$D/$q.json" --mode $m --out "$R/$out.json" $([ $m = cold ] && echo --per 50); }
b queries_tune tune/old ram build_al X=1
for C in 256 1024 4096 16384; do b queries_tune tune/cap$C ram build_run ILOGS_KG_CAP=$C; done
b queries_tune tune/shallow ram build_run ILOGS_KG_DEEP=0
b queries_tune tune/nokg ram build_run ILOGS_KG=0
b queries_report report_old ram build_al X=1
b queries_report report_new ram build_run X=1
b queries_report report_old_cold cold build_al ILOGS_WILLNEED=1
b queries_report report_new_cold cold build_run ILOGS_WILLNEED=1
echo "all done $(TZ=America/New_York date)"
