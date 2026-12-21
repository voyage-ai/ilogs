#!/bin/bash
# FineZip baseline (arXiv:2409.17141) on Qwen3-0.6B-Base, one H100: data/benchmarks/finezip_bench.py with $ARGS, one line per run
# separated by ';' (e.g. ARGS="--part enwik8 --ctx 512;--part pairlogs --ctx 512"). Results: data/benchmarks/results/finezip/.
# sbatch -J il01-finezip -p P4 --qos=p4_qos --gres=gpu:1 -N1 -n1 -c8 --mem=120G --time=01:00:00 \
#   --exclude=voyage-gpu-[1-2],voyage-gpu-5,voyage-gpu-6,voyage-gpu-8,voyage-gpu-11,voyage-gpu-34,voyage-gpu-41 \
#   -o slurm_scripts/slurm_logs/%x_%j.out --export=ALL,ARGS="..." slurm_scripts/il01_finezip.sh
set -eu
cd /data/chandan.singh/misc/ilogs/research/compress
export HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=true
echo "start $(TZ=America/New_York date) on $(hostname) ARGS=$ARGS"
IFS=';' read -ra RUNS <<< "$ARGS"
for r in "${RUNS[@]}"; do
  echo "== $r $(TZ=America/New_York date +%T)"
  /data/chandan.singh/misc/ilogs/.venv/bin/python data/benchmarks/finezip_bench.py $r 2>&1 | grep -v Warning
done
echo "end $(TZ=America/New_York date)"
