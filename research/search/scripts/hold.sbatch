#!/usr/bin/env bash
# One CPU node with the kept index of the agent logs on local disk and in memory, for experiments with: srun --overlap --jobid ID ...
#SBATCH -p P3
#SBATCH --gres=gpu:0
#SBATCH -c 96
#SBATCH -t 4:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH -o /data20/chandan.singh/fast-search/slurm_logs/%x-%j.out
set -euo pipefail
K=/data20/chandan.singh/fast-search/index/fsx_alog_f3; W=/scratch/$USER/fast-search/hold; rm -rf "$W"; mkdir -p "$W"; trap 'rm -rf "$W"' EXIT
cp -r "$K/prep" "$K/index_f3_1" "$W/"; sed -i "s#$K/prep#$W/prep#g" "$W/index_f3_1/parts.txt"; cat "$W"/prep/*.text "$W"/index_f3_1/* > /dev/null; echo "ready $(hostname -s) $(TZ=America/New_York date)"; sleep 4h
