#!/bin/bash
# Fable probe C (2026-12-12): head_windows zip launches at ILOGS_IZ_HW_STAGES=3 vs the default 2, ilogs-gpu-v19.9 at 8K, GB_FMT0=1,
# rate_pairlogs / rate_enwik8 64 MB, two ABAB rounds, from il01_unzip_step.sh's HEAD snapshot (the live gb_archive.py is mid-edit).
#SBATCH -p P4
#SBATCH --qos=p4_qos
#SBATCH --gres=gpu:1
#SBATCH -N1 -n1 -c16 --mem=240G
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-5,voyage-gpu-6,voyage-gpu-8,voyage-gpu-11,voyage-gpu-34,voyage-gpu-41
#SBATCH -o slurm_scripts/slurm_logs/%x_%j.out
#SBATCH --time=0:50:00
export GB_VERSION=ilogs-gpu-v19.9 MODE=cmd
export CMD='for s in rate_pairlogs rate_enwik8; do for r in 1 2; do
  GB_SEGMENT=8192 GB_FMT0=1 GB_TAG=base $PY data/benchmarks/gb_archive_bench.py $s 64 48/128/mk --no-base
  GB_SEGMENT=8192 GB_FMT0=1 GB_TAG=zs3 ILOGS_IZ_HW_STAGES=3 $PY data/benchmarks/gb_archive_bench.py $s 64 48/128/mk --no-base
done; done'
bash /data/chandan.singh/misc/ilogs/research/compress/slurm_scripts/il01_unzip_step.sh
