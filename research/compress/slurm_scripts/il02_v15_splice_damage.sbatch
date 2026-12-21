#!/usr/bin/env bash
# v15 splice damage (data/benchmarks/splice_damage.py): bits after GB-dedup holes on heldout_agent / heldout_syslog at S 8K / 32K.
# Submit from research/compress: MODEL=<merged dir> NAME=<tag> MARKER=A|B [EXTRA="--tail 16"] sbatch --job-name=il02-v15-dmg-<tag> slurm_scripts/il02_v15_splice_damage.sbatch
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-41
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
set -uo pipefail
LC=/data/chandan.singh/misc/ilogs; PY=$LC/.venv/bin/python
export PYTHONPATH=$LC TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton/job_$SLURM_JOB_ID TORCHINDUCTOR_CACHE_DIR=/data20/chandan.singh/cache/inductor/job_$SLURM_JOB_ID \
       HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCHINDUCTOR_COMPILE_THREADS=1
cd $LC; echo "start $(TZ=America/New_York date) on $(hostname)"
$PY data/benchmarks/splice_damage.py --model $MODEL --name $NAME --marker ${MARKER:-A} ${EXTRA:-} 2>&1 | grep -vE "Token indices|Warning|warn|^\s+from|cutlass" | tail -20
echo "end $(TZ=America/New_York date)"
