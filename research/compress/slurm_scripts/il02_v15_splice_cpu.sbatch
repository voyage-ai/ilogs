#!/usr/bin/env bash
# v15 splice-robust heal prep (ilogs/finetune/splice.py), CPU checks: the marker id never occurs in the token shards of the v14.1
# data-cache entry, and the data cache built with --splice B is byte-identical to the stored v14.1 entry (data_cache_check.py).
# Submit from research/compress: sbatch slurm_scripts/il02_v15_splice_cpu.sbatch
#SBATCH --job-name=il02-v15-splice-cpu
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=01:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-41
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
set -uo pipefail
LC=/data/chandan.singh/misc/ilogs; PY=$LC/.venv/bin/python
export PYTHONPATH=$LC HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cd $LC; echo "start $(TZ=America/New_York date) on $(hostname)"
R=/data20/chandan.singh/runs/lp03_ft
$PY -m ilogs.finetune.splice check-marker --cache $R/data_cache/cbd0e5ef8fb9a20b.pkl --procs 32 --out data/benchmarks/results/v15_splice/marker_check.json | tail -5
$PY -m ilogs.finetune.splice stats --cache $R/data_cache/cbd0e5ef8fb9a20b.pkl --rows 2000 --out data/benchmarks/results/v15_splice/train_splice_stats.json
$PY data/benchmarks/data_cache_check.py --args-json $R/v141_heal/args.json --scratch /data20/chandan.singh/tmp/splice_cache_check --tag v15_splice_B -- --splice B --splice-rate 0.5 2>&1 | grep -v "^{'fn'" | tail -3
echo "end $(TZ=America/New_York date)"
