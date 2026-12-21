#!/usr/bin/env bash
# Classical compressors on 16 logical CPUs (8 physical cores), the CPU share of the ilogs GPU jobs, so Figs. 1 and 2 compare like
# with like (the first runs had 8 logical CPUs). 16 single-thread processes at once; inputs are repeated (--fill) when a set has
# fewer than 16, so every worker is busy, and per-GB times are the summed per-byte cost / 16. Results go to *_c16 directories.
# Submit from research/compress, one job per step:
#   for s in enwik8 pairlogs loghub paq_enwik8 paq_pairlogs paq_loghub; do
#     sbatch --job-name=il01-c16-$s --export=ALL,STEP=$s slurm_scripts/il01_classical16.sbatch; done
#SBATCH --partition=P4
#SBATCH --qos=p4_qos
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-5,voyage-gpu-6,voyage-gpu-8,voyage-gpu-11,voyage-gpu-34,voyage-gpu-41
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
set -euo pipefail
cd /data/chandan.singh/misc/ilogs
R=data/benchmarks/results
echo "start $(TZ=America/New_York date) on $(hostname) STEP=$STEP cpus=$(nproc)"
grep -m1 "model name" /proc/cpuinfo
case "$STEP" in
  enwik8|pairlogs) .venv/bin/python data/benchmarks/long_bench.py --part $STEP --config classical --size 1m --workers 16 --fill --outdir $R/long_bench_1m_c16 ;;
  loghub) .venv/bin/python data/loghub/classical.py --set t1 --workers 16 --fill --outdir $R/long_bench_loghub_c16 ;;
  paq_enwik8|paq_pairlogs) .venv/bin/python data/benchmarks/paq8px8.py --set rate_${STEP#paq_} --workers 16 --outdir $R/long_bench_1m_c16 ;;
  paq_loghub) .venv/bin/python data/benchmarks/paq8px8.py --set rate_loghub --workers 16 --outdir $R/long_bench_loghub_c16 ;;
esac
echo "end $(TZ=America/New_York date)"
