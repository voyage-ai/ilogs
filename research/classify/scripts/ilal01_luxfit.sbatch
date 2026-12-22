#!/bin/bash
#SBATCH --job-name=ilal01-luxfit
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=01:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-13,voyage-gpu-19,voyage-gpu-31,voyage-gpu-41,voyage-gpu-42
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
# Luxical-Two's fit time per task on 12 physical cores, no GPU, whole node (other jobs slowed a shared run up to 10x) (al/time_luxical_fit.py). Submit from research/classify.
cd ~/misc/ilogs/research/classify
C12=$(python3 -c "
import os
seen=set(); out=[]
for c in sorted(os.sched_getaffinity(0)):
    k=open(f'/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list').read()
    if k not in seen: seen.add(k); out.append(c)
print(','.join(map(str,out[:12])))")
echo "cores: $C12"
export HF_HOME=/data20/chandan.singh/cache/aug-linear/hf_cache CUDA_VISIBLE_DEVICES=
export RAYON_NUM_THREADS=1 NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=12
taskset -c $C12 .venv/bin/python -m al.time_luxical_fit
