#!/usr/bin/env bash
# FineWeb-Edu sample-10BT (the compression project's copy, read-only) on one CPU node, no GPU:
#   0. parquet -> ~1 GB jsonl chunks (once, kept in data_root/data/fwe_jsonl) and a query set cut from it
#   1. infini-gram mini: build, queries (ram / mmap / cold with the first NQ_COLD queries per length), throughput
#   2. fsx, CPU only: one prepare (0.25 GB parts), then for each config TAG:SHARD_BYTES:CONCURRENT a build with text read
#      in place, test, queries in 3 modes, throughput. Shard size and process count trade build time against query cost.
# Usage: sbatch -J ilfs02-fwe scripts/run_fwe.sbatch "_s2g:2.2e9:6 _s500m:0.5e9:32"   (SKIP_IGM=1 skips step 1)
#SBATCH -p P4
#SBATCH --gres=gpu:0
#SBATCH -c 128
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH -o /data20/chandan.singh/fast-search/slurm_logs/%x-%j.out
set -euo pipefail
CONFIGS=${1:-_s2g:2.2e9:6}
SET=${SET:-fwe}
CPUS=${SLURM_CPUS_PER_TASK:-128}
ROOT=/data20/chandan.singh/fast-search
FS=$HOME/misc/ilogs/research/search
IGM=$ROOT/src/infini-gram-mini
PY=$ROOT/.venv/bin/python
RAW=${RAW:-/data20/chandan.singh/data/agent_logs/raw/fineweb_edu/sample/10BT}
J=$ROOT/data/${SET}_jsonl
DATA=$J/chunks
Q=$FS/results/queries_$SET.json
NQC=${NQ_COLD:-20}
W=/scratch/$USER/fast-search/$SET
export LD_LIBRARY_PATH=$ROOT/deps/gcc5/lib CILK_NWORKERS=$CPUS FSX_BUILD=${FSX_BUILD:-build_dev4}
mkdir -p "$W" "$FS/results/build"
echo "host $(hostname -s) cpus $CPUS $(TZ=America/New_York date)"; lscpu | grep "Model name"; free -g | head -2; df -h /scratch | tail -1

[ -f "$J/stats.json" ] || { t=$(date +%s); $PY "$FS/scripts/make_jsonl.py" --raw "$RAW" --out "$J" --subsets all; echo "jsonl $(( $(date +%s) - t )) s"; }
[ -f "$Q" ] || $PY "$FS/scripts/make_queries.py" --src "$DATA/chunk_00_00.jsonl" --out "$Q"
QA=(--queries "$Q"); TA=(--src "$DATA/chunk_00_00.jsonl")
bench() {  # $1 engine, $2 index, $3 tag, [$4 --fast]
    for MODE in ram mmap cold; do
        NQ=100; [ $MODE = cold ] && NQ=$NQC
        $PY "$FS/scripts/bench_query.py" --engine $1 --index "$2" --set "$SET" --mode $MODE --tag "$3" --nq $NQ "${QA[@]}" ${4:-}
    done
    $PY "$FS/scripts/bench_throughput.py" --engine $1 --index "$2" --set "$SET" --mode ram --tag "$3" --threads 1 16 128 "${TA[@]}"
}

if [ -z "${SKIP_IGM:-}" ]; then
    G=$W/igm; rm -rf "$G"; mkdir -p "$G"
    LOG=$FS/results/build/igm_${SET}.log
    ( while true; do echo "$(date +%s) $(du -sb "$G" | cut -f1) $(stat -c %s "$G/text_data.sdsl" 2>/dev/null || echo 0)"; sleep 5; done ) > "$W/igm.du" &
    DU=$!
    /usr/bin/time -v -o "$W/igm.time" $PY "$IGM/src/indexing.py" --data_dir "$DATA" --save_dir "$G" \
        --mem "${IGM_MEM:-300}" --cpus "$CPUS" --ulimit "$(ulimit -Hn)" 2>&1 | tee "$LOG"
    kill $DU
    $PY "$FS/scripts/parse_build.py" --engine igm --set "$SET" --log "$LOG" --time "$W/igm.time" --du "$W/igm.du" --index "$G" --cpus "$CPUS"
    bench igm "$G" ""
    mkdir -p "$ROOT/index/igm/$SET" && cp "$G"/{data.fm9,meta.fm9,data_offset,meta_offset} "$ROOT/index/igm/$SET/"
    rm -rf "$G"
    echo "igm done $(TZ=America/New_York date)"
fi

for C in $CONFIGS; do
    IFS=: read -r TAG SB CONC <<< "$C"
    $PY "$FS/scripts/fsx_build.py" --set "$SET" --data_dir "$DATA" --work "$W/fsx" --builder v2 --backend cpu \
        --threads "$CPUS" --concurrent "$CONC" --chunk_bytes 2.5e8 --shard_bytes "$SB" --textref --tag "$TAG"
    $PY "$FS/tests/test_fsx.py" "$W/fsx/index$TAG" 200
    bench fsx "$W/fsx/index$TAG" "$TAG" --fast
    rm -rf "$W/fsx/index$TAG"
    echo "fsx$TAG done $(TZ=America/New_York date)"
done
du -sh "$W"/* || true
rm -rf "$W"
echo "all done $(TZ=America/New_York date)"
