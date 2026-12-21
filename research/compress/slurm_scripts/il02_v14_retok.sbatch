#!/usr/bin/env bash
# v14 heal data: retokenize the v2-mix token roots for the pruned vocabulary p1 (ilogs/finetune/retok.py; tokenizer
# /data20/chandan.singh/models/ilogs-tok-p1). CPU only, one node. Submit from research/compress:
#   sbatch -p P4 --gres=gpu:0 -c 96 --mem 400G slurm_scripts/il02_v14_retok.sbatch            (all three roots)
#   STAGES="tokonly" TOKONLY_SRC="rcaeval" sbatch ...   (one stage / some sources per job; jobs may share a root: shard locks)
#   PREFIX=p1smoke ZIP="worldcup_claude" MIN="struct_yaml" TOKONLY_SRC="logchunks" sbatch ...               (smoke test)
#SBATCH --job-name=il02-v14-retok
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-41
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
set -euo pipefail
LC=/data/chandan.singh/misc/ilogs; PY=$LC/.venv/bin/python
export PYTHONPATH=$LC HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cd $LC; echo "start $(TZ=America/New_York date) on $(hostname)"
eval "$($PY -m ilogs.finetune.mix --tokens 4.76e9 --version v2 2>/dev/null)"   # SOURCES, GENERAL, TOKONLY of the v2 mix
P=${PREFIX:-p1}; PROCS=${PROCS:-80}
ZIPS=${ZIP:-$(for s in $SOURCES; do [[ " $GENERAL $TOKONLY " == *" $s "* ]] || echo -n "$s "; done)}
STAGES=${STAGES:-zip min tokonly}
[[ " $STAGES " == *" zip "* ]] && $PY -m ilogs.finetune.retok --src qwen3_zip32 --dst ${P}_zip32 --sources $ZIPS --procs $PROCS
[[ " $STAGES " == *" min "* ]] && $PY -m ilogs.finetune.retok --src qwen3_min --dst ${P}_min --sources ${MIN:-$GENERAL} --procs $PROCS
[[ " $STAGES " == *" tokonly "* ]] && $PY -m ilogs.finetune.retok --src qwen3_min_tokonly --dst ${P}_min_tokonly --sources ${TOKONLY_SRC:-$TOKONLY} --procs $PROCS
echo "end $(TZ=America/New_York date)"
