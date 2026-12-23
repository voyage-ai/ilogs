#!/bin/bash
#SBATCH --job-name=ilal01-base
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=96
#SBATCH --mem=900G
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-13,voyage-gpu-19,voyage-gpu-31,voyage-gpu-41,voyage-gpu-42
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
# Baselines of Luxical 2.0 Table 2, timed (report 01, train times): per task, one GPU embeds the documents with
# Qwen3-Embedding-0.6B and fits the MLP probe, then sklearn TF-IDF and fastText train on 12 CPU cores (al.baselines).
# STEPS (default "qwen tfidf fasttext") picks which; CPU-only runs: STEPS=fasttext sbatch --gres=gpu:0 ...
# Submit from research/classify:  sbatch scripts/ilal01_baselines.sbatch
cd ~/misc/ilogs/research/classify
export HF_HOME=/data20/chandan.singh/cache/aug-linear/hf_cache PYTHONPATH=. TOKENIZERS_PARALLELISM=true
L=/data20/chandan.singh/runs/aug-linear/baselines; mkdir -p $L
# 12-core sets from the CPUs slurm gave this job (its cgroup), one set per task
mapfile -t SETS < <(python3 -c "import os; c=sorted(os.sched_getaffinity(0)); print('\n'.join(','.join(map(str, c[i:i + 12])) for i in range(0, len(c) - 11, 12)))")
STEPS=${STEPS:-qwen tfidf fasttext}  # which baselines to run
mkdir -p /scratch/$USER
i=0
for t in ${TASKS:-fineweb_edu amazon_products arxiv_subject language_id programming_language_id book_genres goemotions stackoverflow_tags}; do
  ( export CUDA_VISIBLE_DEVICES=$i OMP_NUM_THREADS=12
    C=${SETS[$i]}
    if [[ " $STEPS " == *" qwen "* ]]; then
      taskset -c $C .venv/bin/python -m al.embed_docs --task $t > $L/qwen_$t.log 2>&1
      taskset -c $C .venv/bin/python -m al.run_probe --emb qwen3-emb-0.6b-docs --task $t --head mlp --std 0 --threads 12 >> $L/qwen_$t.log 2>&1
    fi
    [[ " $STEPS " == *" tfidf "* ]] && taskset -c $C .venv/bin/python -m al.baselines --task $t --threads 12 > $L/tfidf_$t.log 2>&1
    [[ " $STEPS " == *" fasttext "* ]] && TMPDIR=/scratch/$USER taskset -c $C .venv/bin/python -m al.baselines --task $t --method fasttext --threads 12 > $L/fasttext_$t.log 2>&1
    true ) &
  i=$((i + 1))
done
wait
echo "=== done $(TZ=America/New_York date)"
