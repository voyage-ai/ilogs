#!/usr/bin/env bash
# Size of the heavy-string tree on the kept agent-log index: right-maximal strings with at least T rows (fsx_heavy).
#SBATCH -p P4
#SBATCH --gres=gpu:0
#SBATCH -c 128
#SBATCH -t 1:30:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH -o /data20/chandan.singh/fast-search/slurm_logs/%x-%j.out
set -euo pipefail
ROOT=/data20/chandan.singh/fast-search; FS=$HOME/misc/ilogs/research/search; K=$ROOT/index/fsx_alog; W=/scratch/$USER/fast-search/heavy
mkdir -p "$W"; trap 'rm -rf "$W"' EXIT
cp -r "$K/prep" "$K/index_alog" "$W/"; find "$W/index_alog" -name parts.txt -exec sed -i "s#$K/prep#$W/prep#g" {} +
echo "copied $(hostname -s) $(TZ=America/New_York date)"
for T in 65536 4096 1024 256; do timeout 1500 numactl --interleave=all "$FS/fsx/build_run/fsx_heavy" "$W/index_alog" 128 $T 4096 | tee -a "$FS/results/agent/heavy_nodes.jsonl"; done
echo "all done $(TZ=America/New_York date)"
