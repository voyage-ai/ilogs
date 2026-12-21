#!/usr/bin/env bash
# paq8px -8 (no LSTM) as a classical point of Figs. 1 and 2d (data/benchmarks/paq8px8.py): one set per job, 8 single-thread
# inputs at once as the classical rows. Submit from research/compress, one job per set:
#   for s in t1_enwik8 t1_pairlogs t1_loghub rate_enwik8 rate_pairlogs rate_loghub; do
#     sbatch --job-name=il01-paq8-$s --export=ALL,SET=$s slurm_scripts/il01_paq8px8.sbatch; done
#SBATCH --partition=P4
#SBATCH --qos=p4_qos
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=03:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-5,voyage-gpu-6,voyage-gpu-8,voyage-gpu-11,voyage-gpu-34,voyage-gpu-41
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
set -euo pipefail
cd /data/chandan.singh/misc/ilogs
echo "start $(TZ=America/New_York date) on $(hostname) SET=$SET"
grep -m1 "model name" /proc/cpuinfo
.venv/bin/python data/benchmarks/paq8px8.py --set "$SET" --workers 8
echo "end $(TZ=America/New_York date)"
