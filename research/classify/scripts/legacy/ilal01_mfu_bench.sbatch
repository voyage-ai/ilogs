#!/bin/bash
#SBATCH --job-name=ilal01-mfu-bench
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=01:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-13,voyage-gpu-19,voyage-gpu-31,voyage-gpu-41,voyage-gpu-42
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
# MFU tuning for n-gram embedding: 1/8 of arXiv's unique 1-2-grams (~1.05M) per model and token budget.
# Submit from research/classify:  sbatch scripts/legacy/ilal01_mfu_bench.sbatch
cd ~/misc/ilogs/research/classify
export HF_HOME=/data20/chandan.singh/cache/aug-linear/hf_cache TOKENIZERS_PARALLELISM=true
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv
for m in qwen3-emb-0.6b voyage-4-nano; do
  for tb in 32768 131072 524288; do
    echo "== $m token_budget=$tb"
    .venv/bin/python -m al.legacy.embed_ngrams --task arxiv_subject --model $m --out bench --rank 0 --world 8 --token-budget $tb --bench 2>&1 | grep -E '^\{|Error|error' | tail -3
  done
done
