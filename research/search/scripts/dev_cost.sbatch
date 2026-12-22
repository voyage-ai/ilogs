#!/usr/bin/env bash
# Agent logs: cost model of the 24-byte table (candidate check, FM step, probe), tuned on queries_tune.json. Follows dev_run.sbatch:
# searched beyond the 5th. Candidate cap and depth chosen on queries_tune.json (seed 1); old and new code then compared on
# queries_report.json (seed 2, used for nothing else). Usage: sbatch -J ilal02-dev-run scripts/dev_run.sbatch
#SBATCH -p P4
#SBATCH --gres=gpu:0
#SBATCH -c 128
#SBATCH -t 2:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH -o /data20/chandan.singh/fast-search/slurm_logs/%x-%j.out
set -euo pipefail
ROOT=/data20/chandan.singh/fast-search; FS=$HOME/misc/ilogs/research/search; PY=$ROOT/.venv/bin/python
D=$ROOT/data/alog; K=$ROOT/index/fsx_alog; W=/scratch/$USER/fast-search/devcost; R=$FS/results/agent
export OMP_WAIT_POLICY=active FSX_SNIP_SCAN=4096
mkdir -p "$W" "$R/tune"; trap 'rm -rf "$W"' EXIT
cp -r "$K/prep" "$K/index_alog" "$W/"; IDX=$W/index_alog
find "$IDX" -name parts.txt -exec sed -i "s#$K/prep#$W/prep#g" {} +
echo "copied $(hostname -s) $(TZ=America/New_York date)"
FSX_BUILD=build_cost TEST_MMAP_ONLY=1 $PY "$FS/tests/test_fsx.py" "$IDX" 200 | tail -n 1
b() { local q=$1 out=$2 m=$3 bd=$4; shift 4; echo "== $out $*"; env "$@" FSX_BUILD=$bd numactl --cpunodebind=0 --membind=0 $PY "$FS/scripts/bench_agent.py" --engine fsx \
    --index "$IDX" --queries "$D/$q.json" --mode $m --out "$R/$out.json" $([ $m = cold ] && echo --per 50); }
b queries_tune tune/run256 ram build_run FSX_KG_CAP=256
b queries_tune tune/cost ram build_cost X=1
for CV in 6 24; do b queries_tune tune/cost_cv$CV ram build_cost FSX_KG_CV=$CV; done
for CF in 15 60; do b queries_tune tune/cost_cf$CF ram build_cost FSX_KG_CF=$CF; done
for CP in 4 16; do b queries_tune tune/cost_cp$CP ram build_cost FSX_KG_CP=$CP; done
b queries_tune tune/nokg ram build_run FSX_KG=0
echo "all done $(TZ=America/New_York date)"
