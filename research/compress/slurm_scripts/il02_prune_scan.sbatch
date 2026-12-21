#!/usr/bin/env bash
# Report 02 Sec. 6: greedy whole-layer pruning scan of the round 3 pilot coder (ilogs/finetune/prune_scan.py), no retraining.
# Submit from research/compress:  sbatch slurm_scripts/il02_prune_scan.sbatch   (ROUNDS, TOKENS, GTOKENS, NPROC override)
# Scan from the base weights on the multi-domain mix (report 02 Sec. 7):  MULTI=1 MODEL=<base> ROUNDS=12 sbatch --time=1:00:00 ...
#SBATCH --job-name=il02-prune-scan
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=400G
#SBATCH --time=02:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-41
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
set -uo pipefail
LC=/data/chandan.singh/misc/ilogs; PY=$LC/.venv/bin/python
export PYTHONPATH=$LC TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton TORCHINDUCTOR_CACHE_DIR=/data20/chandan.singh/cache/inductor \
       HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false TORCHINDUCTOR_COMPILE_THREADS=1
cd $LC; echo "start $(TZ=America/New_York date) on $(hostname)"
MODEL=${MODEL:-/data20/chandan.singh/runs/lp03_ft/pilot_2656665/merged}
OUT=${OUT:-/data20/chandan.singh/runs/lp03_ft/prune_scan_$SLURM_JOB_ID}
$PY -m torch.distributed.run --standalone --nproc_per_node ${NPROC:-8} -m ilogs.finetune.prune_scan --model $MODEL --out $OUT \
  --rounds ${ROUNDS:-16} --tokens ${TOKENS:-150000} --general-tokens ${GTOKENS:-1500000} \
  ${MULTI:+--multi-domain --domain-tokens ${DTOKENS:-1000000}} ${FORCE_KEEP:+--force-keep $FORCE_KEEP} ${DOMAINS:+--domains $DOMAINS} \
  --tok-root ${TOK_ROOT:-qwen3_min}   # TOK_ROOT=qwen3_zip: validation text as the coder feeds it (report 02 Sec. 7)
echo "end $(TZ=America/New_York date)"
