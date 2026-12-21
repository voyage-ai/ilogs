#!/bin/bash
# ngram-mix probe (report 01b): exact per-event code lengths of ilogs-gpu-v19.9's GB zip (data/benchmarks/ngram_mix_dump.py),
# one set after another on one GPU. Submit: SETS="rate_pairlogs rate_enwik8 rate_loghub" MB=64 sbatch slurm_scripts/il01b_ngram_mix.sbatch
# (SEGMENT=4096 in the environment: the coder at 4K segments)
#SBATCH --job-name=il01b-ngmix
#SBATCH --partition=P4
#SBATCH --qos=p4_qos
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=01:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-5,voyage-gpu-6,voyage-gpu-8,voyage-gpu-11,voyage-gpu-34,voyage-gpu-41
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
set -uo pipefail
cd /data/chandan.singh/misc/ilogs
export PYTHONPATH=$PWD HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
       TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton/job_$SLURM_JOB_ID TORCHINDUCTOR_CACHE_DIR=/data20/chandan.singh/cache/inductor/job_$SLURM_JOB_ID
echo "start $(TZ=America/New_York date) on $(hostname)"
for S in ${SETS:-rate_pairlogs rate_enwik8 rate_loghub}; do
  .venv/bin/python data/benchmarks/ngram_mix_dump.py $S ${MB:-64} 2>&1 | grep -vE "Warn|warn|Token indices|cutlass|^\s+from" | tail -20
done
echo "end $(TZ=America/New_York date)"
