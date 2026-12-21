#!/bin/bash
# Fable follow-up kernel levers (2026-12-12): runs $CMD (from the submitting shell's environment) in il01_unzip_step.sh's
# HEAD snapshot, on ilogs-gpu-v19.9. E.g. CMD='$PY data/benchmarks/loc_pv_bench.py' sbatch -J il01-fk-x slurm_scripts/il01_fable_k.sh
#SBATCH -p P4
#SBATCH --qos=p4_qos
#SBATCH --gres=gpu:1
#SBATCH -N1 -n1 -c16 --mem=240G
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-5,voyage-gpu-6,voyage-gpu-8,voyage-gpu-11,voyage-gpu-34,voyage-gpu-41
#SBATCH -o slurm_scripts/slurm_logs/%x_%j.out
#SBATCH --time=1:00:00
export GB_VERSION=${GB_VERSION:-ilogs-gpu-v19.9} MODE=cmd
[ -n "$CMD" ] || { echo "no CMD"; exit 1; }
bash /data/chandan.singh/misc/ilogs/research/compress/slurm_scripts/il01_unzip_step.sh
