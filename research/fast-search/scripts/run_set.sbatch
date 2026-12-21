#!/usr/bin/env bash
# One dataset, both engines, same node and job (so build and query times are comparable):
#   1. infini-gram mini (authors' code): build, then queries in ram / mmap / cold modes      -> results/build|query/igm_*
#   2. fsx, for each config TAG:SHARD_CHUNKS:CONCURRENT: prepare + build, brute-force test, queries in 3 modes
#                                                                                              -> results/build|query/fsx<TAG>_*
# Everything on node-local /scratch NVMe, deleted at the end (the igm index is copied to /data20 for reuse).
# Usage: sbatch -J ilfs01-fw-1g -w NODE scripts/run_set.sbatch fw-1g "_s1:0:1"   (SKIP_IGM=1 to skip step 1)
#SBATCH -p P4
#SBATCH --gres=gpu:0
#SBATCH -c 128
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH -o /data20/chandan.singh/fast-search/slurm_logs/%x-%j.out
set -euo pipefail
SET=$1
CONFIGS=${2:-_s1:0:1}
CPUS=${SLURM_CPUS_PER_TASK:-128}
ROOT=/data20/chandan.singh/fast-search
FS=$HOME/misc/ilogs/research/fast-search
IGM=$ROOT/src/infini-gram-mini
PY=$ROOT/.venv/bin/python
DATA=$ROOT/data/fw10bt_jsonl/$SET
W=/scratch/$USER/fast-search/$SET
export LD_LIBRARY_PATH=$ROOT/deps/gcc5/lib CILK_NWORKERS=$CPUS
mkdir -p "$W" "$FS/results/build"
echo "host $(hostname -s) cpus $CPUS $(TZ=America/New_York date)"; lscpu | grep "Model name"; free -g | head -2
df -h /scratch | tail -1

if [ -z "${SKIP_IGM:-}" ]; then
    G=$W/igm; rm -rf "$G"; mkdir -p "$G"
    LOG=$FS/results/build/igm_${SET}.log
    # peak disk use of the index dir and the size of the concatenated text (text_data.sdsl, deleted at the end), every 5 s
    ( while true; do echo "$(date +%s) $(du -sb "$G" | cut -f1) $(stat -c %s "$G/text_data.sdsl" 2>/dev/null || echo 0)"; sleep 5; done ) > "$W/igm.du" &
    DU=$!
    /usr/bin/time -v -o "$W/igm.time" $PY "$IGM/src/indexing.py" --data_dir "$DATA" --save_dir "$G" \
        --mem "${IGM_MEM:-300}" --cpus "$CPUS" --ulimit "$(ulimit -Hn)" 2>&1 | tee "$LOG"
    kill $DU
    ls -la "$G" | tee -a "$LOG"
    $PY "$FS/scripts/parse_build.py" --engine igm --set "$SET" --log "$LOG" --time "$W/igm.time" --du "$W/igm.du" --index "$G" --cpus "$CPUS"
    for MODE in ram mmap cold; do
        $PY "$FS/scripts/bench_query.py" --engine igm --index "$G" --set "$SET" --mode $MODE
    done
    mkdir -p "$ROOT/index/igm/$SET" && cp "$G"/{data.fm9,meta.fm9,data_offset,meta_offset} "$ROOT/index/igm/$SET/"
    rm -rf "$G"
    echo "igm done $(TZ=America/New_York date)"
fi

for C in $CONFIGS; do
    IFS=: read -r TAG K J <<< "$C"
    $PY "$FS/scripts/fsx_build.py" --set "$SET" --data_dir "$DATA" --work "$W/fsx" --shard_chunks "$K" --concurrent "$J" \
        --threads "$CPUS" --tag "$TAG"
    $PY "$FS/tests/test_fsx.py" "$W/fsx/index$TAG" 200
    for MODE in ram mmap cold; do
        $PY "$FS/scripts/bench_query.py" --engine fsx --index "$W/fsx/index$TAG" --set "$SET" --mode $MODE --tag "$TAG"
    done
    rm -rf "$W/fsx/index$TAG"
    echo "fsx$TAG done $(TZ=America/New_York date)"
done
rm -rf "$W"
echo "all done $(TZ=America/New_York date)"
