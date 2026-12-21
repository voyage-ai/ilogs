#!/usr/bin/env bash
# Report 01 iteration 6 (dev): chunked search of long patterns on the it5 index (one 46 GB shard, 4-ary tree, text-order
# samples, q3.bin). Builds the index once (kept at $KEEP for later dev jobs; copied to local scratch when it exists), then
# sweeps fsx.set_param configurations in RAM and cold with scripts/dev_sweep.py (fresh query set per configuration).
# CPU only. Usage: sbatch -J ilfs01-dev-chunk scripts/dev_chunk.sbatch
#SBATCH -p P4
#SBATCH --gres=gpu:0
#SBATCH -c 128
#SBATCH -t 4:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH -o /data20/chandan.singh/fast-search/slurm_logs/%x-%j.out
set -euo pipefail
SET=fwe; CPUS=${SLURM_CPUS_PER_TASK:-128}
ROOT=/data20/chandan.singh/fast-search
FS=$HOME/misc/ilogs/research/search
PY=$ROOT/.venv/bin/python
DATA=$ROOT/data/fwe_jsonl/chunks
KEEP=$ROOT/index/fsx_it5_fwe
W=/scratch/$USER/fast-search/dev
B=${FSX_BUILD:-build_chunk}
RAM_CFGS=${RAM_CFGS:-"chunk=0 chunk=8 chunk=12 chunk=16 chunk=24 chunk=12,chunk_rmax=8 chunk=12,chunk_rmax=128 chunk=12,chunk_max=4 chunk=12,chunk_max=16"}
COLD_CFGS=${COLD_CFGS:-"chunk=0 chunk=12 chunk=16"}
export OMP_WAIT_POLICY=active
mkdir -p "$W" "$FS/results/dev"
trap 'rm -rf "$W"' EXIT
echo "host $(hostname -s) cpus $CPUS $(TZ=America/New_York date)"
IDX=$W/fsx/index_dev6
# the index refers to its text by absolute paths of the prepare parts (parts.txt): rewrite them after a copy
repath() { find "$1" -name parts.txt -exec sed -i "s#$2#$3#g" {} +; }
if [ -f "$KEEP/.done" ]; then
    mkdir -p "$W/fsx"; cp -r "$KEEP/prep" "$KEEP/index_dev6" "$W/fsx/"; repath "$IDX" "$KEEP/prep" "$W/fsx/prep"
    echo "copied index $(TZ=America/New_York date)"
else
    FSX_BUILD=$B $PY "$FS/scripts/fsx_build.py" --set $SET --data_dir "$DATA" --work "$W/fsx" --builder v2 --backend cpu --threads $CPUS \
        --concurrent 1 --chunk_bytes 2.5e8 --shard_bytes 6e10 --textref --mode 1 --sample 32 --arity 4 --tag _dev6 --fsx_build_dir $B | tail -n 3
    "$FS/fsx/$B/fsx_qtab" "$IDX" $CPUS
    echo "built $(TZ=America/New_York date)"
    ( mkdir -p "$KEEP" && cp -r "$W/fsx/prep" "$IDX" "$KEEP/" && repath "$KEEP/index_dev6" "$W/fsx/prep" "$KEEP/prep" && touch "$KEEP/.done" ) &
    CP=$!
fi
FSX_BUILD=$B TEST_MMAP_ONLY=1 FSX_CHUNK=12 $PY "$FS/tests/test_fsx.py" "$IDX" 200 | tail -n 1
FSX_BUILD=$B $PY "$FS/scripts/dev_sweep.py" "$IDX" --qdir $ROOT/tmp/devq --mode ram --nq 100 --seed0 10 --configs $RAM_CFGS \
    --out "$FS/results/dev/chunk_ram.json"
echo "ram done $(TZ=America/New_York date)"
FSX_BUILD=$B $PY "$FS/scripts/dev_sweep.py" "$IDX" --qdir $ROOT/tmp/devq --mode cold --nq 20 --seed0 20 --configs $COLD_CFGS \
    --out "$FS/results/dev/chunk_cold.json"
echo "cold done $(TZ=America/New_York date)"
[ -n "${CP:-}" ] && wait $CP
echo "all done $(TZ=America/New_York date)"
