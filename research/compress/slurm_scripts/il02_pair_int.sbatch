#!/bin/bash
# Token pairs: int packaging of a pair checkpoint (intv3_ref.py 1b: pair.in / pair.out rows, logits over V + n). Build with the
# v24w flags (--vocab 151669 --input-rows 151669), test vector with packed rows (short / long / wrap, cpu + cuda), then the
# engine checks: pairs_engine_check.py (IntV3Engine under pairs.full_pack, rule file) and intv3_check.py (IntV3Fast without
# set_engine: fails on pair ids by design; recorded, not fatal).
# Compositional model (rule c1): PAIR_DICT=<dir with pairs.npy> (e.g. a held-out set's top 4096) names the dictionary.
# Submit: SRC=<merged> TAG=<tag> sbatch --job-name=il02-pair-int-<tag> slurm_scripts/il02_pair_int.sbatch
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=01:30:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-41,voyage-gpu-8
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
set -uo pipefail
cd /data/chandan.singh/misc/ilogs
export PYTHONPATH=$PWD HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
       TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton/job_$SLURM_JOB_ID TORCHINDUCTOR_CACHE_DIR=/data20/chandan.singh/cache/inductor/job_$SLURM_JOB_ID
PY=.venv/bin/python; O=/data20/chandan.singh/models/ilogs-int-v3-$TAG; RES=data/benchmarks/results/pair_pack/int; mkdir -p $RES
echo "start $(TZ=America/New_York date) on $(hostname)"
$PY -m ilogs.finetune.intv3_ref build --src $SRC --out $O --vocab 151669 --input-rows 151669 --note "token pairs ($TAG): $(basename $(dirname $SRC))"${PAIR_DICT:+ --pair-dict $PAIR_DICT} 2>&1 | grep -vE "Warn|warn" | tail -3 || exit 1
$PY -m ilogs.finetune.intv3_ref vector --model $O/model.safetensors --out $RES/${TAG}_test_vector.json --devices cpu cuda 2>&1 | grep -vE "Warn|warn" | tail -8
if [ -n "${PAIR_DICT:-}" ]; then  # rule c1 (compositional): engine check with ROW_RULES["c1"] (pairs_engine_check.py under full_pack "c1")
  $PY data/benchmarks/pair_c1_engine_check.py $O/model.safetensors $SRC 2>&1 | grep -vE "Warn|warn|Token indices" | tail -25
  echo "end $(TZ=America/New_York date)"; exit 0
fi
$PY data/benchmarks/pairs_engine_check.py $O/model.safetensors $SRC 2>&1 | grep -vE "Warn|warn|Token indices" | tail -5  # rule "file" (ilogs-main's check)
$PY data/benchmarks/intv3_check.py --vec $RES/${TAG}_test_vector.json --out $RES/${TAG}_engine_check.json > $RES/${TAG}_engine_check.log 2>&1; echo "engine check exit $?"
tail -25 $RES/${TAG}_engine_check.log | grep -vE "Warn|warn"
echo "end $(TZ=America/New_York date)"
