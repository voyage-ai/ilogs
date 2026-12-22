#!/usr/bin/env bash
# infini-gram mini on the agent-log corpus of run_agent.sbatch (whose own attempt was preempted during the merge step):
# build from scratch (at most 3 h), then the held-out report queries, bound to one socket. CPU only.
#SBATCH -p P3
#SBATCH --gres=gpu:0
#SBATCH -c 128
#SBATCH -t 3:55:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH -o /data20/chandan.singh/fast-search/slurm_logs/%x-%j.out
set -euo pipefail
ROOT=/data20/chandan.singh/fast-search; FS=$HOME/misc/ilogs/research/search; R=$FS/results/agent; PY=$ROOT/.venv/bin/python
D=$ROOT/data/alog; W=/scratch/$USER/fast-search/alog_igm; G=$W/igm
export LD_LIBRARY_PATH=$ROOT/deps/gcc5/lib OMP_WAIT_POLICY=active CILK_NWORKERS=128
mkdir -p "$G"; trap 'rm -rf "$W"' EXIT
cp -r "$D/chunks" "$W/chunks"; echo "copied $(hostname -s) $(TZ=America/New_York date)"
t0=$(date +%s)
timeout 10800 $PY "$ROOT/src/infini-gram-mini/src/indexing.py" --data_dir "$W/chunks" --save_dir "$G" --mem 300 --cpus 128 --ulimit "$(ulimit -Hn)" > "$R/igm_build.log" 2>&1 \
    || { echo "igm build failed or passed 3 h after $(( $(date +%s) - t0 )) s"; tail -3 "$R/igm_build.log" | cut -c1-300; exit 0; }
echo "{\"igm_fit_s\": $(( $(date +%s) - t0 ))}" | tee "$R/igm_fit.json"
K=$ROOT/index/igm/alog; mkdir -p "$K"; cp "$G"/data.fm9 "$G"/meta.fm9 "$G"/data_offset "$G"/meta_offset "$K/"
for M in ram cold; do numactl --cpunodebind=0 --membind=0 $PY "$FS/scripts/bench_agent.py" --engine igm --index "$G" --queries "$D/queries_report.json" --mode $M \
    --out "$R/igm_$M.json" $([ $M = cold ] && echo --per 50); done
$PY - "$R" <<'PYEOF'
import json, sys
a, b = (json.load(open(f"{sys.argv[1]}/{e}.json"))["rows"] for e in ("igm_ram", "report_new"))
print("COUNTS compared", len(a), "differ", sum(x["count"] != y["count"] for x, y in zip(a, b)))
PYEOF
echo "all done $(TZ=America/New_York date)"
