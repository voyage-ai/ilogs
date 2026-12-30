#!/usr/bin/env bash
# Baseline: GNU grep, one process, over the agent logs as one event per line, files in the page cache; the first 40 strings of run_base.sbatch.
#SBATCH -p P4
#SBATCH --gres=gpu:0
#SBATCH -c 16
#SBATCH --mem=120G
#SBATCH -t 2:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH -o /data20/chandan.singh/fast-search/slurm_logs/%x-%j.out
set -euo pipefail
ROOT=/data20/chandan.singh/fast-search; FS=$HOME/misc/ilogs/research/search; PY=$ROOT/.venv/bin/python; W=/scratch/$USER/fast-search/grep; R=$FS/results/agent/base
mkdir -p "$W/lines" "$R"; trap 'rm -rf "$W"' EXIT
$PY "$FS/scripts/bench_base.py" queries "$W"; $PY "$FS/scripts/bench_base.py" lines "$ROOT/index/fsx_alog_f3/prep" "$W/lines" 256
cat "$W"/lines/* > /dev/null; cat "$W"/lines/* > /dev/null; grep --version | head -1; free -g | sed -n 2p
$PY "$FS/scripts/bench_base.py" grep "$W/lines" "$W" "$R/grep.json" 40
$PY -c "import json,sys; json.dump([x['set'] for x in json.load(open(sys.argv[1]))], open(sys.argv[2], 'w'))" "$W/q.json" "$R/sets.json"
echo "all done $(TZ=America/New_York date)"
