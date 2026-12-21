#!/usr/bin/env bash
# FineWeb-Edu, CPU only: fsx index split by int_score (shards never mix labels; label.txt per shard), then
#   1. test, queries in 3 modes, throughput (as run_fwe.sbatch)
#   2. filtered search (bench_label.py: all shards vs only int_score >= 4 shards vs counts per label), ram and cold
#   3. compressed text store sweep (ztext_sweep.py: zstd blocks, level x block size x dictionary)
# Usage: sbatch -J ilfs02-fwe-split scripts/run_fwe_split.sbatch [SHARD_BYTES CONCURRENT]
#SBATCH -p P4
#SBATCH --gres=gpu:0
#SBATCH -c 128
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH -o /data20/chandan.singh/fast-search/slurm_logs/%x-%j.out
set -euo pipefail
SB=${1:-1e9}; CONC=${2:-16}; TAG=${TAG:-_lab1g}
SET=fwe; CPUS=${SLURM_CPUS_PER_TASK:-128}
ROOT=/data20/chandan.singh/fast-search
FS=$HOME/misc/ilogs/research/search
PY=$ROOT/.venv/bin/python
DATA=$ROOT/data/fwe_jsonl/chunks
Q=$FS/results/queries_$SET.json
W=/scratch/$USER/fast-search/${SET}_split
export FSX_BUILD=${FSX_BUILD:-build_dev5}
mkdir -p "$W"
echo "host $(hostname -s) cpus $CPUS $(TZ=America/New_York date)"; lscpu | grep "Model name"; free -g | head -2; df -h /scratch | tail -1
$PY "$FS/scripts/fsx_build.py" --set "$SET" --data_dir "$DATA" --work "$W/fsx" --builder v2 --backend cpu --threads "$CPUS" \
    --concurrent "$CONC" --chunk_bytes 2.5e8 --shard_bytes "$SB" --textref --split_key int_score --tag "$TAG" --fsx_build_dir "$FSX_BUILD"
I=$W/fsx/index$TAG
$PY "$FS/tests/test_fsx.py" "$I" 200
for MODE in ram mmap cold; do
    NQ=100; [ $MODE = cold ] && NQ=20
    $PY "$FS/scripts/bench_query.py" --engine fsx --index "$I" --set "$SET" --mode $MODE --tag "$TAG" --nq $NQ --queries "$Q" --fast
done
$PY "$FS/scripts/bench_throughput.py" --engine fsx --index "$I" --set "$SET" --mode ram --tag "$TAG" --threads 1 16 128 --src "$DATA/chunk_00_00.jsonl"
$PY "$FS/scripts/bench_label.py" --index "$I" --set "$SET" --tag "$TAG" --mode ram --queries "$Q"
$PY "$FS/scripts/bench_label.py" --index "$I" --set "$SET" --tag "$TAG" --mode cold --queries "$Q" --nq 20
echo "label done $(TZ=America/New_York date)"
$PY "$FS/scripts/ztext_sweep.py" --index "$I" --set "$SET" --tag "$TAG" --threads "$CPUS" --queries "$Q" --nq_cold 20 ${ZCONFIGS:+--configs $ZCONFIGS}
du -sh "$W"/* || true
rm -rf "$W"
echo "all done $(TZ=America/New_York date)"
