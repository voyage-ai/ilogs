#!/bin/bash
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=96
#SBATCH --mem=900G
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-13,voyage-gpu-19,voyage-gpu-31,voyage-gpu-41,voyage-gpu-42
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
# Aug-Linear end to end through the imodelsX API (al.run_api), one task per GPU, all in parallel.
# Env: TASKS="t1 t2 ..." MODEL=qwen3-emb-0.6b OUT=<results name> EXTRA="--ft-lr 5e-5 ..."
# Example: TASKS="goemotions book_genres" MODEL=qwen3-emb-0.6b OUT=qwen3-emb-0.6b-bag-api sbatch -J ilal01-api scripts/ilal01_api.sbatch
cd ~/misc/ilogs/research/classify
export HF_HOME=/data20/chandan.singh/cache/aug-linear/hf_cache IMODELSX_CACHE=/data20/chandan.singh/cache/imodelsx PYTHONPATH=.
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p /data20/chandan.singh/runs/aug-linear/api
i=0
for t in $TASKS; do
  CUDA_VISIBLE_DEVICES=$i OMP_NUM_THREADS=12 NUMBA_NUM_THREADS=12 .venv/bin/python -m al.run_api --task $t --model $MODEL --out $OUT $EXTRA \
    > /data20/chandan.singh/runs/aug-linear/api/${OUT}_$t.log 2>&1 &
  i=$((i+1))
done
wait
grep -h '"refit_9_linear_sec"' /data20/chandan.singh/runs/aug-linear/api/${OUT}_*.log | cut -c1-300
echo "=== done $(TZ=America/New_York date)"
