#!/bin/bash
# Zip GPU profile (data/benchmarks/zip_gpu_prof.py) of ilogs-gpu-v19.7 at 8K on the 64 MB rate sets; TAG and extra env from argv.
#SBATCH -p P4
#SBATCH --qos=p4_qos
#SBATCH --gres=gpu:1
#SBATCH -N1 -n1 -c16 --mem=240G
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-5,voyage-gpu-6,voyage-gpu-8,voyage-gpu-11,voyage-gpu-34,voyage-gpu-41
#SBATCH -o slurm_scripts/slurm_logs/%x_%j.out
#SBATCH --time=0:40:00
cd /data/chandan.singh/misc/ilogs/research/compress
TAG=${TAG:-base}
for s in ${SETS:-rate_pairlogs rate_enwik8}; do
  GB_VERSION=ilogs-gpu-v19.7 GB_SEGMENT=8192 /data/chandan.singh/misc/ilogs/.venv/bin/python data/benchmarks/zip_gpu_prof.py $s 64 $TAG
done
