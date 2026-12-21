#!/bin/bash
# Nacrith (arXiv 2602.19626) baseline for report 01 Fig. 1 / Table 1, official code on one H100 (data/benchmarks/nacrith_bench.py).
# PART=enwik8|pairlogs; ARGS: extra flags (e.g. "--files 1 --max-bytes 100000 --tag smoke").
# sbatch -J il01-nacrith -p P4 --qos=p4_qos --gres=gpu:1 -N1 -n1 -c16 --mem=64G --time=.. --exclude=.. \
#   -o slurm_scripts/slurm_logs/%x_%j.out --export=ALL,PART=enwik8,ARGS= slurm_scripts/il01_nacrith.sh
set -eu
cd /data/chandan.singh/misc/ilogs/research/compress
echo "start $(TZ=America/New_York date) on $(hostname) PART=$PART ARGS=${ARGS:-}"
nvidia-smi --query-gpu=name,memory.free --format=csv,noheader
export TOKENIZERS_PARALLELISM=false
/data20/chandan.singh/baselines/nacrith/venv/bin/python data/benchmarks/nacrith_bench.py --part $PART ${ARGS:-}
echo "end $(TZ=America/New_York date)"
