#!/usr/bin/env bash
# il02-prn post (1 GPU, 2026-12-12): for MERGED (a prn13_heal / prn12_heal merge) (1) il02_kvw_eval.sbatch's eval: quality_diag score at
# 4,096 and 8,192 events + pair_eval ev4096, v28q_table.py (prn rows: % vs kvw16_B = v19 and v28q); (2) only for the final merge
# (or PKG=1): int packaging as il02_pair_int.sbatch (intv3_ref build --vocab 151669 --input-rows 151669, test vector cpu + cuda,
# pairs_engine_check rule file, intv3_check) from a snapshot of committed code (ab.snapshot + git archive HEAD ilogs and
# data/benchmarks/*.py), so other sessions' uncommitted engine edits do not enter the check.
# Submit: MERGED=$R/prn12_heal/merged sbatch slurm_scripts/il02_prn_post.sbatch (il02_prn.sh POST= runs it on the final merge).
#SBATCH --job-name=il02-prn-post
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=02:30:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-41,voyage-gpu-8
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
set -uo pipefail
LC=/data/chandan.singh/misc/ilogs; cd $LC
SEGS="4096 8192" bash slurm_scripts/il02_kvw_eval.sbatch
B=$(basename $MERGED); RUNN=$(basename $(dirname $MERGED))
[ "$B" = merged ] || [ "${PKG:-0}" = 1 ] || exit 0
TAG=${RUNN%_heal}$([ "$B" = merged ] || echo _${B#merged_})
SNAP=$(.venv/bin/python -c "import sys;sys.path.insert(0,'data/benchmarks');import ab;print(ab.snapshot('prn_$TAG'))" | tail -1)
R=/data/chandan.singh/misc/ilogs; rm -rf $SNAP/ilogs $SNAP/ilogs_research; git -C $R archive HEAD ilogs | tar -x -C $SNAP; git -C $R archive HEAD:research/compress ilogs_research $(git ls-files ':(glob)data/benchmarks/*.py') | tar -x -C $SNAP
echo "snapshot $SNAP at $(git rev-parse --short HEAD)"; git status --short ilogs | head -20
cd $SNAP
export PYTHONPATH=$SNAP HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
       TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton/job_$SLURM_JOB_ID TORCHINDUCTOR_CACHE_DIR=/data20/chandan.singh/cache/inductor/job_$SLURM_JOB_ID
PY=$LC/.venv/bin/python; O=/data20/chandan.singh/models/ilogs-int-v3-$TAG; RES=data/benchmarks/results/pair_pack/int; mkdir -p $RES
$PY -m ilogs.finetune.intv3_ref build --src $MERGED --out $O --vocab 151669 --input-rows 151669 --note "token pairs ($TAG): $RUNN, v19 depth cut" 2>&1 | grep -vE "Warn|warn" | tail -3 || exit 1
$PY -m ilogs.finetune.intv3_ref vector --model $O/model.safetensors --out $RES/${TAG}_test_vector.json --devices cpu cuda 2>&1 | grep -vE "Warn|warn" | tail -8
$PY data/benchmarks/pairs_engine_check.py $O/model.safetensors $MERGED 2>&1 | grep -vE "Warn|warn|Token indices" | tail -5
$PY data/benchmarks/intv3_check.py --vec $RES/${TAG}_test_vector.json --out $RES/${TAG}_engine_check.json > $RES/${TAG}_engine_check.log 2>&1; echo "engine check exit $?"
tail -25 $RES/${TAG}_engine_check.log | grep -vE "Warn|warn"
echo "end $(TZ=America/New_York date)"
