#!/usr/bin/env bash
# Report 01 dev: threshold of the skip table q8.bin (fsx_qtab FSX_Q8_T: 4- to 8-byte strings with at least T rows) on the
# kept it7 index; short queries (5-20 bytes) in RAM (one socket) and cold, each T on its own fresh query sets. CPU only.
#SBATCH -p P4
#SBATCH --gres=gpu:0
#SBATCH -c 128
#SBATCH -t 2:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH -o /data20/chandan.singh/fast-search/slurm_logs/%x-%j.out
set -euo pipefail
ROOT=/data20/chandan.singh/fast-search
FS=$HOME/misc/ilogs/research/search
PY=$ROOT/.venv/bin/python
KEEP=$ROOT/index/fsx_it7_fwe
W=/scratch/$USER/fast-search/q8t
B=build_kg3
export OMP_WAIT_POLICY=active
mkdir -p "$W/fsx" "$FS/results/dev"
trap 'rm -rf "$W"' EXIT
repath() { find "$1" -name parts.txt -exec sed -i "s#$2#$3#g" {} +; }
cp -r "$KEEP/prep" "$KEEP/index_it7" "$W/fsx/"; repath "$W/fsx/index_it7" "$KEEP/prep" "$W/fsx/prep"
IDX=$W/fsx/index_it7; rm -f "$IDX/kg.bin"
S=10
for T in ${TS:-65536 8192 1024 256}; do
    FSX_Q8_T=$T "$FS/fsx/$B/fsx_qtab" "$IDX" 128 | tee -a "$FS/results/dev/q8t_build.jsonl"
    ls -l "$IDX/q8.bin"
    FSX_BUILD=$B numactl --cpunodebind=0 --membind=0 $PY "$FS/scripts/dev_sweep.py" "$IDX" --qdir $ROOT/tmp/devq --mode ram --nq 100 \
        --seed0 $S --configs q8=1 q8=0 --lens 5 10 20 50 --out "$FS/results/dev/q8t_${T}_ram.json"
    FSX_BUILD=$B FSX_WILLNEED=1 numactl --cpunodebind=0 --membind=0 $PY "$FS/scripts/dev_sweep.py" "$IDX" --qdir $ROOT/tmp/devq --mode cold --nq 20 \
        --seed0 $((S + 10)) --configs q8=1 q8=0 --lens 5 10 20 50 --out "$FS/results/dev/q8t_${T}_cold.json"
    S=$((S + 2))
done
echo "all done $(TZ=America/New_York date)"
