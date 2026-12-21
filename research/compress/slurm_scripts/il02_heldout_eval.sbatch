#!/usr/bin/env bash
# Report 02 Sec. 7: held-out evaluation of coder models (ilogs/finetune/heldout_eval.py): bits per byte on agent traces of
# tokenizer-only sources, system / security logs and FineWeb-Edu validation pages (frozen sample in
# data/agent_logs/results/heldout_sets.json), plus enwik8 and PairLogsLong as secondary. One JSON per model in
# data/agent_logs/results/heldout/. The sets must already be frozen (run `heldout_eval --build-only` on the login node).
# EXTRA="--main-only --kl-ref DIR" adds KL to a reference model; name=DIR@keep.json scores a pruned, unhealed model.
# Submit from research/compress:  MODELS="name=DIR DIR2 ..." sbatch --job-name=il02-heldout-<name> slurm_scripts/il02_heldout_eval.sbatch
#SBATCH --job-name=il02-heldout
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=00:45:00
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
set -uo pipefail
LC=/data/chandan.singh/misc/ilogs; PY=$LC/.venv/bin/python
export PYTHONPATH=$LC TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton TORCHINDUCTOR_CACHE_DIR=/data20/chandan.singh/cache/inductor \
       HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false TRITON_DEFAULT_FP_FUSION=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
       TORCHINDUCTOR_COMPILE_THREADS=1   # in-process compile (flex for --stride); the worker pool fails with "closed pool"
cd $LC; echo "start $(TZ=America/New_York date) on $(hostname)"
$PY -m ilogs.finetune.heldout_eval --models ${MODELS:?MODELS="name=DIR ..."} ${EXTRA:-} 2>&1 | grep -vE "Token indices|^\s*$" | tail -40
echo "end $(TZ=America/New_York date)"
