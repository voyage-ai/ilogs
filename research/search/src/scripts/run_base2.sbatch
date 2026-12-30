#!/usr/bin/env bash
# Measurements that complete the one table of report 01: infini-gram mini finding events (100 strings, 20 s limit each) and counting the 2,000 strings;
# ripgrep, grep and tantivy from a cold disk (local NVMe); size of DuckDB's table. Same strings as run_base.sbatch. CPU only.
#SBATCH -p P3
#SBATCH --gres=gpu:0
#SBATCH -c 128
#SBATCH -t 3:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH -o /data20/chandan.singh/fast-search/slurm_logs/%x-%j.out
set -uo pipefail
ROOT=/data20/chandan.singh/fast-search; FS=$HOME/misc/ilogs/research/search; PY=$ROOT/.venv/bin/python; PB=$ROOT/.venv_base/bin/python; W=/scratch/$USER/fast-search/base2; R=$FS/results/agent/base
export PATH=$ROOT/bin:$PATH LD_LIBRARY_PATH=$ROOT/deps/gcc5/lib
mkdir -p "$W/lines" "$R"; trap 'rm -rf "$W"' EXIT; $PY "$FS/scripts/bench_base.py" queries "$W"
cp -rL "$ROOT/index/igm/alog" "$W/igm"; numactl --cpunodebind=0 --membind=0 $PY "$FS/scripts/bench_base.py" igm "$W/igm" "$W" "$R/igm.json" 100 || echo "igm failed"
$PY "$FS/scripts/bench_base.py" lines "$ROOT/index/fsx_alog_f3/prep" "$W/lines" 256
$PY "$FS/scripts/bench_base.py" cold "$W/lines" "$W" "$R/cold.json" || echo "cold failed"
timeout 3600 $PB "$FS/scripts/bench_base.py" tantivy "$W/lines" "$W" "$R/tantivy.json" "$W/tantivy" || echo "tantivy failed"
rm -rf "$W/tantivy"; timeout 3600 $PB "$FS/scripts/bench_base.py" duckdb "$W/lines" "$W" "$R/duckdb.json" 100 || echo "duckdb failed"
echo "all done $(TZ=America/New_York date)"
