#!/usr/bin/env bash
# Same-job comparison of infini-gram mini and fsx v3 on one dataset (CPU node, no GPU): copy the saved igm index to
# local scratch, prepare + CPU build of fsx v3 (libsais suffix arrays, shards up to 2.2 GB, text referenced in the
# prepare parts), then query latency (ram / mmap / cold) and batch counting throughput for both engines.
# Results are tagged _cmp (igm) and _c3 (fsx) so they sit next to the run_set.sbatch / run_v2.sbatch results.
# Usage: sbatch -J ilfs01-cmp-fw-46g scripts/run_cmp.sbatch SET DATA_DIR
#SBATCH -p P4
#SBATCH --gres=gpu:0
#SBATCH -c 128
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH -o /data20/chandan.singh/fast-search/slurm_logs/%x-%j.out
set -euo pipefail
SET=$1
DATA=$2
CPUS=${SLURM_CPUS_PER_TASK:-128}
ROOT=/data20/chandan.singh/fast-search
FS=$HOME/misc/ilogs/research/fast-search
PY=$ROOT/.venv/bin/python
W=/scratch/$USER/fast-search/cmp_$SET
export FSX_BUILD=${FSX_BUILD:-build_dev2} LD_LIBRARY_PATH=$ROOT/deps/gcc5/lib
mkdir -p "$W"
echo "host $(hostname -s) cpus $CPUS $(TZ=America/New_York date)"; lscpu | grep "Model name"; free -g | head -2; df -h /scratch | tail -1
cp -r "$ROOT/index/igm/$SET" "$W/igm"
$PY "$FS/scripts/fsx_build.py" --set "$SET" --data_dir "$DATA" --work "$W" --builder v2 --backend cpu --threads "$CPUS" \
    --concurrent 6 --chunk_bytes 1e9 --shard_bytes 2.2e9 --fsx_build_dir "$FSX_BUILD" --textref --tag _c3
$PY "$FS/tests/test_fsx.py" "$W/index_c3" 200
for MODE in ram mmap cold; do
    $PY "$FS/scripts/bench_query.py" --engine fsx --index "$W/index_c3" --set "$SET" --mode $MODE --tag _c3 --fast
    $PY "$FS/scripts/bench_query.py" --engine igm --index "$W/igm" --set "$SET" --mode $MODE --tag _cmp
done
for MODE in ram mmap; do
    $PY "$FS/scripts/bench_throughput.py" --engine fsx --index "$W/index_c3" --set "$SET" --mode $MODE --tag _c3 --threads 1 16 128
    $PY "$FS/scripts/bench_throughput.py" --engine igm --index "$W/igm" --set "$SET" --mode $MODE --tag _cmp --threads 1 16 128
done
du -sh "$W"/* || true
rm -rf "$W"
echo "all done $(TZ=America/New_York date)"
