#!/bin/bash
# LLM-coding baselines with their authors' code on one H100 (data/benchmarks/{llmzip,adams,yan}_bench.py, README in
# data/benchmarks/results/llm_baselines_README.md). METHOD=llmzip|adams|yan; ARGS: one or more runs separated by ';'
# (e.g. ARGS="--part enwik8;--part pairlogs"). Each method runs in its own venv under /data20/chandan.singh/baselines/<method>.
# sbatch -J il01-llmb-<method> -p P4 --qos=p4_qos --gres=gpu:1 -N1 -n1 -c8 --mem=120G --time=.. \
#   --exclude=voyage-gpu-[1-2],voyage-gpu-5,voyage-gpu-6,voyage-gpu-8,voyage-gpu-11,voyage-gpu-34,voyage-gpu-41 \
#   -o slurm_scripts/slurm_logs/%x_%j.out --export=ALL,METHOD=yan,ARGS="..." slurm_scripts/il01_llmbase.sh
set -eu
cd /data/chandan.singh/misc/ilogs/research/compress
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export TRITON_CACHE_DIR=/scratch/$USER/triton_$SLURM_JOB_ID NUMBA_CACHE_DIR=/scratch/$USER/numba_$SLURM_JOB_ID
echo "start $(TZ=America/New_York date) on $(hostname) METHOD=$METHOD ARGS=$ARGS"
nvidia-smi --query-gpu=name,memory.free --format=csv,noheader
IFS=';' read -ra RUNS <<< "$ARGS"
for r in "${RUNS[@]}"; do
  echo "== $r $(TZ=America/New_York date +%T)"
  /data20/chandan.singh/baselines/$METHOD/venv/bin/python data/benchmarks/${METHOD}_bench.py $r
done
echo "end $(TZ=America/New_York date)"
