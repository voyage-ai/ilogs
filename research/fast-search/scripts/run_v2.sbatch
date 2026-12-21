#!/usr/bin/env bash
# fsx v2 on one dataset, GPU node: prepare (~1 GB parts) + GPU build (libcubwt suffix arrays, one process per GPU,
# shards up to 2.2 GB), brute/consistency test, queries (early verification --fast, and plain) in ram/mmap/cold modes,
# batch counting throughput. Optional, same job: the same shards built with the CPU backend (CPU_TOO=1), and
# infini-gram mini's throughput on its saved index (IGM_TP=1). RAM=0 skips the ram mode (index larger than memory).
# Usage: sbatch -J ilfs01-v2-fw-46g -w NODE scripts/run_v2.sbatch SET DATA_DIR
#SBATCH -p P4
#SBATCH --gres=gpu:8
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
export FSX_BUILD=${FSX_BUILD:-build_dev}
MODES="mmap cold"; [ "${RAM:-1}" = 1 ] && MODES="ram mmap cold"
mkdir -p "$W"
echo "host $(hostname -s) cpus $CPUS $(TZ=America/New_York date)"; lscpu | grep "Model name"; free -g | head -2; df -h /scratch | tail -1
nvidia-smi --query-gpu=index,name,memory.used --format=csv
COMMON=(--set "$SET" --data_dir "$DATA" --work "$W" --builder v2 --threads "$CPUS" --chunk_bytes 1e9 --shard_bytes 2.2e9
        ${PREP_LIMIT:+--prep_limit $PREP_LIMIT} ${PREP_PROCS:+--prep_procs $PREP_PROCS})
# GPU utilization sampled every second during the build
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 1 > "$W/gpu_util.csv" &
SMI=$!
$PY "$FS/scripts/fsx_build.py" "${COMMON[@]}" --backend gpu --gpus "${SLURM_GPUS_ON_NODE:-8}" --tag _g2
kill $SMI
$PY - "$W/gpu_util.csv" "$FS/results/build/fsx_g2_${SET}.json" <<'EOF'
import csv, json, sys
rows = [r for r in csv.reader(open(sys.argv[1])) if r and r[0] != "timestamp"]
u = [float(r[2].strip().split()[0]) for r in rows]
d = json.load(open(sys.argv[2])); d["gpu_util_mean_pct"] = sum(u) / max(1, len(u)); d["gpu_util_samples"] = len(u)
json.dump(d, open(sys.argv[2], "w"), indent=1); print("gpu util mean %", d["gpu_util_mean_pct"])
EOF
$PY "$FS/tests/test_fsx.py" "$W/index_g2" 200
for MODE in $MODES; do
    $PY "$FS/scripts/bench_query.py" --engine fsx --index "$W/index_g2" --set "$SET" --mode $MODE --tag _g2 --fast
done
$PY "$FS/scripts/bench_query.py" --engine fsx --index "$W/index_g2" --set "$SET" --mode mmap --tag _g2plain
TPMODE=ram; [ "${RAM:-1}" = 1 ] || TPMODE=mmap
$PY "$FS/scripts/bench_throughput.py" --engine fsx --index "$W/index_g2" --set "$SET" --mode $TPMODE --tag _g2 --threads 1 16 128
if [ -n "${IGM_TP:-}" ]; then
    $PY "$FS/scripts/bench_throughput.py" --engine igm --index "$ROOT/index/igm/$SET" --set "$SET" --mode ram --threads 1 16 128
fi
if [ -n "${CPU_TOO:-}" ]; then
    $PY "$FS/scripts/fsx_build.py" "${COMMON[@]}" --backend cpu --concurrent "${SLURM_GPUS_ON_NODE:-8}" --tag _c2
    for s in $(ls "$W/index_g2" | head -3); do
        cmp "$W/index_g2/$s/wt.bin" "$W/index_c2/$s/wt.bin" && cmp "$W/index_g2/$s/samp.bin" "$W/index_c2/$s/samp.bin" && echo "$s gpu == cpu"
    done
fi
du -sh "$W"/* || true
rm -rf "$W"
echo "all done $(TZ=America/New_York date)"
