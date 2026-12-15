#!/bin/bash
#SBATCH --partition=P4
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-8,voyage-gpu-41
#SBATCH --output=/data20/chandan.singh/runs/cpucheck/logs/%x_%j.log
# CPU engine gate (ilogs/mac/cpu.py): the per-pass zip / unzip seconds of the API self-test on 16 CPU cores (cpu_selftest_times.py).
# usage: sbatch -J il03-cputm-v21 cpu_selftest_times.sbatch ilogs-gpu-v21.1
cd /data/chandan.singh/misc/ilogs
export OMP_NUM_THREADS=16 OMP_WAIT_POLICY=PASSIVE PYTHONUNBUFFERED=1 ILOGS_MAC_CACHE=/data20/chandan.singh/runs/cpucheck/cache_$SLURM_JOB_ID
lscpu | grep -E "Model name|^CPU\(s\)"
.venv/bin/python research/compress_v1/xplat/cpu_selftest_times.py "$1" /data20/chandan.singh/runs/cpucheck/times_$1.json 2>&1 | grep -v "Token indices"
