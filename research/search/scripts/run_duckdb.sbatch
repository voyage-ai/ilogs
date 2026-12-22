#!/usr/bin/env bash
# Baseline: DuckDB in memory on 128 threads, over the agent logs as one event per line, files in the page cache; the first 100 strings of run_base.sbatch.
#SBATCH -p P3
#SBATCH --gres=gpu:0
#SBATCH -c 128
#SBATCH -t 2:30:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH -o /data20/chandan.singh/fast-search/slurm_logs/%x-%j.out
set -euo pipefail
ROOT=/data20/chandan.singh/fast-search; FS=$HOME/misc/ilogs/research/search; PY=$ROOT/.venv/bin/python; W=/scratch/$USER/fast-search/duck; R=$FS/results/agent/base
mkdir -p "$W/lines" "$R"; trap 'rm -rf "$W"' EXIT
$PY "$FS/scripts/bench_base.py" queries "$W"; $PY "$FS/scripts/bench_base.py" lines "$ROOT/index/fsx_alog_f1/prep" "$W/lines" 256
cat "$W"/lines/* > /dev/null; cat "$W"/lines/* > /dev/null; free -g | sed -n 2p
timeout 7200 $ROOT/.venv_base/bin/python "$FS/scripts/bench_base.py" duckdb "$W/lines" "$W" "$R/duckdb.json" 100
$PY -c "import json,sys; json.dump([x['set'] for x in json.load(open(sys.argv[1]))], open(sys.argv[2], 'w'))" "$W/q.json" "$R/sets.json"
echo "all done $(TZ=America/New_York date)"
