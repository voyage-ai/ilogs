#!/usr/bin/env bash
# Seven nodes build three 50 GB segments each (1 TB of agent logs), then keep them for the searches until STOP exists. CPU only.
#SBATCH -p P4
#SBATCH --gres=gpu:0
#SBATCH -c 112
#SBATCH -t 10:00:00
#SBATCH -a 0-6
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH -J ilal02-tb
#SBATCH -o /data20/chandan.singh/fast-search/exp/tb/out/node_%a.txt
H=/data20/chandan.singh/fast-search/exp/tb; i=$SLURM_ARRAY_TASK_ID; B=/scratch/$USER/fast-search/tb
trap 'rm -rf "$B"' EXIT
bash $H/node.sh $((3 * i)) $((3 * i + 1)) $((3 * i + 2))
hostname -s > $H/out/ready_$i
until [ -e $H/STOP ]; do sleep 20; done
