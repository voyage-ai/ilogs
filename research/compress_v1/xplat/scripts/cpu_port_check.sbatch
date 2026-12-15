#!/bin/bash
#SBATCH --partition=P4
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=16:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-8,voyage-gpu-41
#SBATCH --output=/data20/chandan.singh/runs/cpucheck/logs/%x_%j.log
# CPU engine release check (ilogs/mac/cpu.py): one mac_port_check.py case (1 MB API-config reference of the release code,
# runs/relref) through gb.compress_archive / decompress_archive with MacCoder(device="cpu") on 32 CPU cores.
# usage: sbatch -J il03-cpupc-x1 cpu_port_check.sbatch v21_api_x1_code
cd /data/chandan.singh/misc/ilogs/research/compress_v1/xplat
export OMP_NUM_THREADS=32 OMP_WAIT_POLICY=PASSIVE PYTHONUNBUFFERED=1 ILOGS_MAC_CACHE=/data20/chandan.singh/runs/cpucheck/cache_$SLURM_JOB_ID
R=/data20/chandan.singh/runs/cpucheck
lscpu | grep -E "Model name"
../../../.venv/bin/python mac_port_check.py --device cpu --root $R --inputs $R/inputs --out $R/port_$1.json --cases $1 2>&1 | grep -v "Token indices"
