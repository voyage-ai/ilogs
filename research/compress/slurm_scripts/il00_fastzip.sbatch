#!/usr/bin/env bash
# Fast zip (ilogs/cpu/parallel.py), report 00: zip / unzip time, size and model forwards for GPT-2 and SmolLM2-135M,
# sequential vs induction lookup K=16 vs chunk=16/32/64 on the 8 KB inputs (data/benchmarks/timing.py --set fastzip), then
# the row-invariance premise sweep over 27 architectures with transformers' default experts and with ilogs_tiled
# (data/benchmarks/row_invariance.py). One CPU job, one method at a time; no GPU (the codec is CPU-only).
#   sbatch slurm_scripts/il00_fastzip.sbatch
#SBATCH --job-name=il00-fastzip
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=05:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
set -euo pipefail
cd /data/chandan.singh/misc/ilogs
export HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset HF_HUB_CACHE
R=data/benchmarks/results
echo "start $(TZ=America/New_York date) on $(hostname)"
.venv/bin/python data/benchmarks/timing.py --set fastzip --threads 4 --out $R/timing_fastzip.json
echo "timing done $(TZ=America/New_York date)"
.venv/bin/python data/benchmarks/row_invariance.py --threads 4 --out $R/row_invariance_eager.json
.venv/bin/python data/benchmarks/row_invariance.py --threads 4 --experts ilogs_tiled --out $R/row_invariance_tiled.json
echo "end $(TZ=America/New_York date)"
