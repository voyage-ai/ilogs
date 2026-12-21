#!/usr/bin/env bash
# Holds one CPU node (no GPU) for interactive iteration: run steps on it with
#   srun --jobid=JOB --overlap -c 128 bash -c '...'
# The work dir /scratch/$USER/fast-search/dev is deleted when the job ends. Cancel it as soon as the work is done.
#SBATCH -p P4
#SBATCH --gres=gpu:0
#SBATCH -c 128
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH -o /data20/chandan.singh/fast-search/slurm_logs/%x-%j.out
W=/scratch/$USER/fast-search/dev
mkdir -p $W
trap "rm -rf $W" EXIT
echo "host $(hostname -s) $(TZ=America/New_York date)"
sleep ${HOLD:-14400}
