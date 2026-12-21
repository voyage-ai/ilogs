#!/bin/bash
# cmix / NNCP / ts_zip baselines for report 01 Table 1 and Loghub (data/benchmarks/bellard_bench.py).
# TOOL=cmix|nncp|ts_zip SET=enwik8|pairlogs|loghub (or several, space-separated: run one after another, one result file each); ARGS: extra flags (e.g. "--workers 8", "--files 1 --max-bytes 20000 --tag smoke").
# GPU tools: sbatch -J il01-nncp -p P4 --qos=p4_qos --gres=gpu:1 -N1 -n1 -c16 --mem=64G --time=.. --exclude=.. \
#   -o slurm_scripts/slurm_logs/%x_%j.out --export=ALL,TOOL=nncp,SET=enwik8,ARGS= slurm_scripts/il01_bellard.sh
# cmix (CPU only): -c8 --mem=320G, no --gres, ARGS="--workers 8"
set -eu
cd /data/chandan.singh/misc/ilogs/research/compress
echo "start $(TZ=America/New_York date) on $(hostname) TOOL=$TOOL SET=$SET ARGS=${ARGS:-}"
nvidia-smi --query-gpu=name,memory.free --format=csv,noheader 2>/dev/null || true
for S in $SET; do /data/chandan.singh/misc/ilogs/.venv/bin/python data/benchmarks/bellard_bench.py --tool $TOOL --set $S ${ARGS:-}; done
echo "end $(TZ=America/New_York date)"
