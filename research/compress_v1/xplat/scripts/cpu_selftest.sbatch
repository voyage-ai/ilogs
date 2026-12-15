#!/bin/bash
#SBATCH --partition=P4
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-8,voyage-gpu-41
#SBATCH --output=/data20/chandan.singh/runs/cpucheck/logs/%x_%j.log
# CPU engine gate (ilogs/mac/cpu.py): the API self-test archives (ilogs.api.SELFTEST) of one released coder on 32 CPU cores.
# usage: sbatch -J il03-cpust-v21 cpu_selftest.sbatch ilogs-gpu-v21.1
cd /data/chandan.singh/misc/ilogs
export OMP_NUM_THREADS=32 OMP_WAIT_POLICY=PASSIVE PYTHONUNBUFFERED=1 ILOGS_MAC_CACHE=/data20/chandan.singh/runs/cpucheck/cache_$SLURM_JOB_ID
lscpu | grep -E "Model name|^CPU\(s\)"
.venv/bin/python research/compress_v1/xplat/cpu_selftest.py "$1" 2>&1 | grep -v "Token indices"
