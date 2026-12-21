#!/bin/bash
# ngram-mix exact design (report 01b): per-row (lo, hi) dumps of ilogs-gpu-v19.9's GB zip for the weight fit and the 16 MB check
# (data/benchmarks/ngram_mix2_dump.py). Submit: SETS="heldout_agent ..." MB=16 SEGS="8192 4096" sbatch slurm_scripts/il01b_nmix_dump.sbatch
#SBATCH --job-name=il01b-nmixd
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
for SG in ${SEGS:-8192 4096}; do for S in ${SETS:-heldout_agent heldout_syslog train_fineweb_edu rate_pairlogs}; do
  SEGMENT=$SG .venv/bin/python data/benchmarks/ngram_mix2_dump.py $S ${MB:-16} 2>&1 | grep -vE "Warn|warn|Token indices|cutlass|^\s+from" | tail -5
done; done
echo "end $(TZ=America/New_York date)"
