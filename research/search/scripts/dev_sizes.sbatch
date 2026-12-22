#!/usr/bin/env bash
# Agent logs: how small the parts of the index could get (fsx_sizes): BWT blocks with their own code, zstd text blocks, duplicate chunks.
#SBATCH -p P4
#SBATCH --gres=gpu:0
#SBATCH -c 128
#SBATCH -t 1:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH -o /data20/chandan.singh/fast-search/slurm_logs/%x-%j.out
set -euo pipefail
ROOT=/data20/chandan.singh/fast-search; FS=$HOME/misc/ilogs/research/search; K=$ROOT/index/fsx_alog; W=/scratch/$USER/fast-search/sizes
mkdir -p "$W"; trap 'rm -rf "$W"' EXIT
cp -r "$K/prep" "$K/index_alog" "$W/"; find "$W/index_alog" -name parts.txt -exec sed -i "s#$K/prep#$W/prep#g" {} +
numactl --interleave=all "$FS/fsx/build_sz/fsx_sizes" "$W/index_alog" 128 | tee "$FS/results/agent/sizes.jsonl"
echo "all done $(TZ=America/New_York date)"
