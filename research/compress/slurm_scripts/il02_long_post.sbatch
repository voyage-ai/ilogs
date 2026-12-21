#!/usr/bin/env bash
# il02-long post (1 GPU, 2026-12-13): int packaging of a long-window model WITHOUT token pairs (v18wc_long family: 20 layers,
# windows 256 / 2048 / 1024 + two full layers), as ilogs-int-v3-v18wc_long was built (commit a96e9e4, model sha b3ba7da9):
#   intv3_ref build --vocab 151669 --input-rows 151669 --note   (no --pair-dict / --pair-n: a literal model)
#   intv3_ref vector --devices cpu cuda                         -> data/agent_logs/results/v11/int_v3_<TAG>_test_vector.json
#   data/benchmarks/intv3_check.py                              -> data/benchmarks/results/v14_int/intv3_<TAG>_check.json
#   intv3_ref eval (int vs QAT float on held-out docs)          -> data/agent_logs/results/v11/int_v3_<TAG>_heldout_subset.json
# Runs from a snapshot of committed code (ab.snapshot + git archive HEAD ilogs and data/benchmarks/*.py), as il02_prn_post.sbatch,
# so other sessions' uncommitted engine edits do not enter the check.
# Submit: MERGED=/data20/chandan.singh/runs/lp03_ft/v7l_lr3/merged [TAG=v7l_lr3] [NOTE="..."] sbatch slurm_scripts/il02_long_post.sbatch
#   TAG default: <run> (+ _step<N> for merged_step<N>); output /data20/chandan.singh/models/ilogs-int-v3-<TAG>.
# Dry run (MODE=rebuild): rebuild v18wc_long's int from its merge with its stored note into tmp_intv3_check/ and compare the sha256
#   with the shipped file (b3ba7da9...), then vector + check on the rebuild; nothing is written to models/ilogs-int-v3-*.
#SBATCH --job-name=il02-gen-long-post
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
PY=$LC/.venv/bin/python; MODE=${MODE:-final}
if [ "$MODE" = rebuild ]; then
  MERGED=/data20/chandan.singh/runs/lp03_ft/v18wc_long/merged; REF=/data20/chandan.singh/models/ilogs-int-v3-v18wc_long/model.safetensors
  TAG=v18wc_long_rebuild; O=/data20/chandan.singh/models/tmp_intv3_check/v18wc_long_rebuild
  NOTE=$($PY -c "import json,sys;from safetensors import safe_open;print(json.loads(safe_open(sys.argv[1],'np').metadata()['ilogs'])['note'])" $REF)
  VEC=/data20/chandan.singh/models/tmp_intv3_check/${TAG}_test_vector.json; CHK=/data20/chandan.singh/models/tmp_intv3_check/${TAG}_check.json
else
  B=$(basename $MERGED); RUNN=$(basename $(dirname $MERGED))
  TAG=${TAG:-$RUNN$([ "$B" = merged ] || echo _${B#merged_})}; O=/data20/chandan.singh/models/ilogs-int-v3-$TAG
  NOTE=${NOTE:-"long-window literal model ($TAG): $RUNN, from v18wc_long"}
  VEC=data/agent_logs/results/v11/int_v3_${TAG}_test_vector.json; CHK=data/benchmarks/results/v14_int/intv3_${TAG}_check.json
fi
SNAP=$($PY -c "import sys;sys.path.insert(0,'data/benchmarks');import ab;print(ab.snapshot('long_$TAG'))" | tail -1)
R=/data/chandan.singh/misc/ilogs; rm -rf $SNAP/ilogs $SNAP/ilogs_research; git -C $R archive HEAD ilogs | tar -x -C $SNAP; git -C $R archive HEAD:research/compress ilogs_research $(git ls-files ':(glob)data/benchmarks/*.py') | tar -x -C $SNAP
echo "start $(TZ=America/New_York date) on $(hostname); snapshot $SNAP at $(git rev-parse --short HEAD); MODE=$MODE TAG=$TAG"
cd $SNAP
export PYTHONPATH=$SNAP HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
       TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton/job_$SLURM_JOB_ID TORCHINDUCTOR_CACHE_DIR=/data20/chandan.singh/cache/inductor/job_$SLURM_JOB_ID
F="Warn|warn|Token indices"
$PY -m ilogs.finetune.intv3_ref build --src $MERGED --out $O --vocab 151669 --input-rows 151669 --note "$NOTE" 2>&1 | grep -vE "$F" | tail -3
[ -f $O/model.safetensors ] || { echo "build failed"; exit 1; }
echo "int sha256 $(cut -d' ' -f1 $O/model.safetensors.sha256)"
[ "$MODE" = rebuild ] && echo "shipped sha256 $(cut -d' ' -f1 ${REF}.sha256)  identical: $(cmp -s <(cut -d' ' -f1 $O/model.safetensors.sha256) <(cut -d' ' -f1 ${REF}.sha256) && echo yes || echo NO)"
$PY -m ilogs.finetune.intv3_ref vector --model $O/model.safetensors --out $VEC --devices cpu cuda 2>&1 | grep -vE "$F" | tail -6
$PY data/benchmarks/intv3_check.py --vec $VEC --out $CHK > ${CHK%.json}.log 2>&1; echo "engine check exit $?"; tail -15 ${CHK%.json}.log | grep -vE "$F"
[ "$MODE" = rebuild ] || $PY -m ilogs.finetune.intv3_ref eval --model $O/model.safetensors --src $MERGED \
    --sets $LC/data/agent_logs/results/heldout_sets.json --out data/agent_logs/results/v11/int_v3_${TAG}_heldout_subset.json 2>&1 | grep -vE "$F" | tail -6
echo "end $(TZ=America/New_York date)"
