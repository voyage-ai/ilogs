#!/bin/bash
# Report 00 Fig. 3 ablation A: the stock Qwen3-0.6B-Base (28 layers, all global, not fine-tuned) as an ilogs-int-v3 file in
# kvw16_B's integer format (QAT spec below, no training: qwen3.merge_and_save rounds the weights and the m63 head), static
# steps calibrated by research/compress/ilogs_research/finetune/static_steps.py, int file built by intv3_ref build (full vocabulary, no marker row, no
# pairs), then intv3_ref eval (integer vs float bits on the held-out sets). One H100, P4.
# Usage: sbatch -J il00-basemodel-build -p P4 --qos=p4_qos --gres=gpu:1 -N1 -n1 -c16 --mem=200G --time 1:30:00 \
#   --exclude=voyage-gpu-[1-2],voyage-gpu-41 -o slurm_scripts/slurm_logs/%x_%j.out slurm_scripts/il00_base_model_build.sh
set -ex
cd /data/chandan.singh/misc/ilogs/research/compress
PY=/data/chandan.singh/misc/ilogs/.venv/bin/python
BASE=/data20/chandan.singh/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base/snapshots/da87bfb608c14b7cf20ba1ce41287e8de496c0cd
SRC=/data20/chandan.singh/models/ilogs-merged-qwen3-0.6b-base
INT=/data20/chandan.singh/models/ilogs-int-v3-qwen3-0.6b-base
SPEC="k=c8,q=r8,v=s8,x=int8,w=int8,h=int8,e=m63,a=s8,n=s8,d=b128"  # = kvw16_B's ilogs_qat
if [ ! -f $SRC/model_int8.safetensors ]; then
  $PY - <<EOF
import torch
from ilogs_research.finetune import qwen3 as Q
m = Q.load("$BASE", 0, 0, torch.device("cuda"), attn="fa4")
Q.set_qat("$SPEC")
Q.merge_and_save(m, "$BASE", "$SRC")
print("wrote $SRC", len(m.layers), "layers")
EOF
  $PY -m ilogs_research.finetune.static_steps --model $SRC --dst $SRC
fi
grep -c ilogs_static_steps $SRC/config.json
[ -f $INT/model.safetensors ] || $PY -m ilogs_research.finetune.intv3_tools build --src $SRC --out $INT --vocab 151669 \
  --note "report 00 Fig. 3 ablation A: stock Qwen3-0.6B-Base, no training, kvw16_B's integer format"
$PY -m ilogs_research.finetune.intv3_tools eval --model $INT/model.safetensors --src $SRC --out $INT/eval_int_vs_float.json
# the same eval for kvw16_B (reference int cost, same sets and docs)
[ -f /data20/chandan.singh/models/ilogs-int-v3-kvw16_B/eval_int_vs_float.json ] || \
  $PY -m ilogs_research.finetune.intv3_tools eval --model /data20/chandan.singh/models/ilogs-int-v3-kvw16_B/model.safetensors \
  --src /data20/chandan.singh/runs/lp03_ft/kvw16_B/merged --out /data20/chandan.singh/models/ilogs-int-v3-kvw16_B/eval_int_vs_float.json
# smoke round trip (1 MB of t1_pairlogs): ablation A and A+B arms, peak GPU memory in the log
mkdir -p /scratch/$USER; nvidia-smi --query-gpu=memory.used --format=csv -l 5 > /scratch/$USER/il00_bm_mem_$SLURM_JOB_ID.csv &
SMI=$!
GB_VERSION=ilogs-gpu-v19.7-base-model GB_TAG=abl-basemodel-smoke $PY data/benchmarks/gb_archive_bench.py t1_pairlogs 1 48/128 --no-base
env GB_VERSION=ilogs-gpu-v19.7-base-model-no-engine GB_TAG=abl-basemodel-noengine-smoke GB_SPEC=0 ILOGS_CPU_DRAFT=0 ILOGS_PAR_HOIST=0 ILOGS_PREP_PROC=0 \
  ILOGS_FIELDS_PAR=0 ILOGS_PARSE_FAST=0 ILOGS_TOK_NATIVE=0 ILOGS_UNZIP_PIPE=0 ILOGS_DP_SPLIT=0 \
  $PY data/benchmarks/gb_archive_bench.py t1_pairlogs 1 1000000000/1000000000 --no-base
kill $SMI; echo "peak MiB: $(sort -n -t, -k1 /scratch/$USER/il00_bm_mem_$SLURM_JOB_ID.csv | grep -v mem | tail -1)"
