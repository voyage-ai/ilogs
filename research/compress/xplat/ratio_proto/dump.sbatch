#!/bin/bash
#SBATCH -p P4 --gres=gpu:1 -c 16 --mem=128G -t 1:00:00 -J ratio_dump
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-8,voyage-gpu-41
#SBATCH -o /data20/chandan.singh/runs/ratio_proto/dump_%j.log
cd /data20/chandan.singh/runs/ratio_proto && ILOGS_HOME=/data20/chandan.singh/runs/ratio_proto/home /data/chandan.singh/misc/ilogs/.venv/bin/python dump_segs.py 2>&1 | grep -v "Token indices"
