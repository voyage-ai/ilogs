#!/bin/bash
#SBATCH -p P4 --gres=gpu:1 -c 8 --mem=96G -t 3:00:00 -J ratio_score2
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-8,voyage-gpu-41
#SBATCH -o /data20/chandan.singh/runs/ratio_proto/score2_%j.log
/data/chandan.singh/misc/ilogs/.venv/bin/python /data20/chandan.singh/runs/ratio_proto/score2.py 0 "" /data20/chandan.singh/runs/ratio_proto/real
