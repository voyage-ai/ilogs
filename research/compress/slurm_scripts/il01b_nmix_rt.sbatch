#!/bin/bash
# ngram-mix exact design (report 01b): round trip, determinism and zip-kernel reference check (data/benchmarks/ngram_mix_rt.py).
# Submit: SETS="t1_pairlogs t1_enwik8" MB=64 SEGS="8192 4096" TABLE=<table json> sbatch slurm_scripts/il01b_nmix_rt.sbatch
#SBATCH --job-name=il01b-nmixrt
#SBATCH --partition=P4
#SBATCH --qos=p4_qos
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=01:30:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-5,voyage-gpu-6,voyage-gpu-8,voyage-gpu-11,voyage-gpu-34,voyage-gpu-41
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
set -uo pipefail
cd /data/chandan.singh/misc/ilogs
export PYTHONPATH=$PWD HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
       TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton/job_$SLURM_JOB_ID TORCHINDUCTOR_CACHE_DIR=/data20/chandan.singh/cache/inductor/job_$SLURM_JOB_ID \
       ILOGS_NMIX_TABLE=${TABLE:-} NMIX=${NMIX:-0}
echo "start $(TZ=America/New_York date) on $(hostname)"
for SG in ${SEGS:-8192}; do for S in ${SETS:-t1_pairlogs}; do
  SEGMENT=$SG .venv/bin/python data/benchmarks/ngram_mix_rt.py $S ${MB:-64} ${VERSION:-ilogs-gpu-v19.10} 2>&1 | grep -vE "Warn|warn|Token indices|cutlass|^\s+from" | tail -30
done; done
echo "end $(TZ=America/New_York date)"
