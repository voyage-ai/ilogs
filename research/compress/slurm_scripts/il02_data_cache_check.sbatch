#!/usr/bin/env bash
# Profile / verify a --data-cache build (data/benchmarks/data_cache_check.py) against a stored entry, into a scratch dir.
#   RUN=<run dir with args.json> TAG=<name> [PROFILE=1] [EXTRA="--data-procs 64"] sbatch -c 32 slurm_scripts/il02_data_cache_check.sbatch
#SBATCH --job-name=il02-dcache-check
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:0
#SBATCH --mem=200G
#SBATCH --time=01:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-41
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
set -euo pipefail
LC=/data/chandan.singh/misc/ilogs; PY=$LC/.venv/bin/python
export PYTHONPATH=$LC HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=
cd $LC; echo "start $(TZ=America/New_York date) on $(hostname) cpus $(nproc)"
S=/data20/chandan.singh/tmp/dcache_check/${TAG}_$SLURM_JOB_ID
$PY data/benchmarks/data_cache_check.py --args-json $RUN/args.json --scratch $S --tag $TAG ${PROFILE:+--profile} -- ${EXTRA:-}
rm -rf $S
echo "end $(TZ=America/New_York date)"
