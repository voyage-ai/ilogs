#!/usr/bin/env bash
# fsx v3 on one dataset, run as three phases on the same node (scratch is node-local), so GPUs are held only while
# the GPU build runs:
#   PHASE=old    (CPU job) test + query/throughput benches with the v3 query code (interleaved counting) on the v2
#                index a run_v2.sbatch job left in $W/index_g2, then delete $W
#   PHASE=build  (GPU job) v3 build: GPU suffix arrays, shards reference the prepare parts (--textref) instead of
#                copying text and metadata; reuses $W/prep when present (prepare skips existing parts), else prepares
#   PHASE=bench  (CPU job) test + query/throughput benches on the v3 index, then delete $W
# FRESH=1 (build phase) deletes $W first; CHAIN_BENCH=1 (build phase) submits the bench phase on the same node. RAM=0 skips the ram mode (index larger than memory). NQ_COLD=N: cold mode uses the first N queries per length.
# Usage: sbatch -J ilfs01-v3-fw-1t-old -w NODE --gres=gpu:0 --export=ALL,PHASE=old scripts/run_v3.sbatch SET DATA_DIR
#SBATCH -p P4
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
W=/scratch/$USER/fast-search/v2_$SET
export FSX_BUILD=${FSX_BUILD:-build_dev2}
MODES="mmap cold"; [ "${RAM:-1}" = 1 ] && MODES="ram mmap cold"
TPMODE=ram; [ "${RAM:-1}" = 1 ] || { TPMODE=mmap; export TEST_MMAP_ONLY=1; }
mkdir -p "$W"
echo "phase $PHASE host $(hostname -s) cpus $CPUS $(TZ=America/New_York date)"; free -g | head -2; df -h /scratch | tail -1
bench() {  # $1 index dir, $2 tag
    $PY "$FS/tests/test_fsx.py" "$1" 200
    for MODE in $MODES; do
        NQ=100; [ $MODE = cold ] && NQ=${NQ_COLD:-100}
        $PY "$FS/scripts/bench_query.py" --engine fsx --index "$1" --set "$SET" --mode $MODE --tag "$2" --fast --nq $NQ
    done
    $PY "$FS/scripts/bench_throughput.py" --engine fsx --index "$1" --set "$SET" --mode $TPMODE --tag "$2" --threads ${TP_THREADS:-1 16 128}
}
case $PHASE in
old)
    bench "$W/index_g2" _g2v3
    du -sh "$W"/* || true
    rm -rf "$W"
    ;;
build)
    [ "${FRESH:-0}" = 1 ] && rm -rf "$W"/*  # FRESH=1: prepare again from the parquet files
    AVAIL=$(df --output=avail -B1G /scratch | tail -1)
    [ "$AVAIL" -ge "${NEED_GB:-2500}" ] || { echo "only $AVAIL GB free on /scratch"; exit 1; }
    nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 1 > "$W/gpu_util_g3.csv" &
    SMI=$!
    $PY "$FS/scripts/fsx_build.py" --set "$SET" --data_dir "$DATA" --work "$W" --builder v2 --threads "$CPUS" \
        --chunk_bytes 1e9 --shard_bytes 2.2e9 ${PREP_PROCS:+--prep_procs $PREP_PROCS} --fsx_build_dir "$FSX_BUILD" \
        --backend gpu --gpus "${SLURM_GPUS_ON_NODE:-8}" --textref --tag _g3
    kill $SMI
    $PY - "$W/gpu_util_g3.csv" "$FS/results/build/fsx_g3_${SET}.json" <<'EOF'
import csv, json, sys
rows = [r for r in csv.reader(open(sys.argv[1])) if r and r[0] != "timestamp"]
u = [float(r[2].strip().split()[0]) for r in rows]
d = json.load(open(sys.argv[2])); d["gpu_util_mean_pct"] = sum(u) / max(1, len(u)); d["gpu_util_samples"] = len(u)
json.dump(d, open(sys.argv[2], "w"), indent=1); print("gpu util mean %", d["gpu_util_mean_pct"])
EOF
    if [ "${CHAIN_BENCH:-0}" = 1 ]; then  # bench on this node (scratch is local) in a CPU-only job, GPUs released
        sbatch -p P3 -J "ilfs01-v3-$SET-bench" -w "$(hostname -s)" -c 64 --gres=gpu:0 -t 4:00:00 \
            --export="ALL,PHASE=bench,TP_THREADS=1 16 64" "$FS/scripts/run_v3.sbatch" "$SET" "$DATA"
    fi
    ;;
bench)
    bench "$W/index_g3" _g3
    $PY "$FS/scripts/bench_query.py" --engine fsx --index "$W/index_g3" --set "$SET" --mode mmap --tag _g3plain
    du -sh "$W"/* || true
    rm -rf "$W"
    ;;
esac
echo "phase $PHASE done $(TZ=America/New_York date)"
