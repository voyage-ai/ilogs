#!/usr/bin/env bash
# Report 02 Sec. 4: MFU round 2 of the LoRA fine-tune. Parity check (FA4, FP8 against transformers and varlen), then
# 1-GPU variants side by side (each source capped at 300M tokens: packing all of forum_swarm in 8 processes ran the host out of memory) (one per GPU, 60 steps on real data; two of them profiled at step 40), then FA4 on 8 GPUs.
# Submit from research/compress:  sbatch slurm_scripts/il02_ft_mfu.sbatch     (VARIANTS / SRC override the defaults)
#SBATCH --job-name=il02-ft-mfu
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=96
#SBATCH --mem=800G
#SBATCH --time=01:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-41
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
set -uo pipefail
LC=/data/chandan.singh/misc/ilogs; PY=$LC/.venv/bin/python
export PYTHONPATH=$LC TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton TORCHINDUCTOR_CACHE_DIR=/data20/chandan.singh/cache/inductor \
       HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false TRITON_DEFAULT_FP_FUSION=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
       TORCHINDUCTOR_COMPILE_THREADS=1  # inductor's compile worker pool exits uncleanly on these nodes since 2026-12-05 ("Attempting to use a closed pool")
cd $LC; echo "start $(TZ=America/New_York date) on $(hostname)"
RUNS=/data20/chandan.singh/runs/lp03_ft/mfu_$SLURM_JOB_ID; mkdir -p $RUNS
CUDA_VISIBLE_DEVICES=0 $PY -m ilogs.finetune.check_model 2>&1 | grep -E "^CHECK|Error" | tail -3
SRC=${SRC:-"forum_swarm openresearcher"}
COMMON="--sources $SRC --caps {\"*\":300000000} --steps 60 --log-every 20 --eval-every 0 --save-every 0 --warmup 10"
declare -a V=(${VARIANTS:-
 "fa4_B3           --attn fa4 --B 3"
 "fa4_B3_fusedce   ENV:ILOGS_CE=fused --attn fa4 --B 3"
 "fa4_B3_cg        --attn fa4 --B 3 --compile-mode reduce-overhead"
 "fa4_B2           --attn fa4 --B 2"
 "fa4_B2_cg        --attn fa4 --B 2 --compile-mode reduce-overhead"
 "fa4_B3_prof      --attn fa4 --B 3 --profile 40"
})
for i in "${!V[@]}"; do
  set -- ${V[$i]}; name=$1; shift
  OLD=1; [[ $name == *_old* ]] && OLD=0   # _old: LoRA adds through autograd and RoPE tables inside the compiled graph (qwen3.py)
  ENVS=(); while [[ ${1:-} == ENV:* ]]; do ENVS+=("${1#ENV:}"); shift; done   # ENV:NAME=value tokens set per variant
  env "${ENVS[@]}" ILOGS_LORA_EPILOGUE=$OLD ILOGS_ROPE_OUTSIDE=$OLD CUDA_VISIBLE_DEVICES=$i $PY -m torch.distributed.run --standalone --master-port $((29500+i)) --nproc_per_node 1 \
    -m ilogs.finetune.train --out $RUNS/$name $COMMON "$@" > $RUNS/$name.out 2>&1 &
done
wait
for i in "${!V[@]}"; do set -- ${V[$i]}; echo "== $1"; grep -E '"step": 60|"profile"|Error|error' $RUNS/$1.out | tail -3; done
for cfg in "fa4_B3_8gpu --attn fa4 --B 3 --profile 50"; do
  set -- $cfg; name=$1; shift
  $PY -m torch.distributed.run --standalone --nproc_per_node 8 -m ilogs.finetune.train --out $RUNS/$name $COMMON "$@" > $RUNS/$name.out 2>&1
  echo "== $name"; grep -E '"step": (40|60)|"profile"|Error' $RUNS/$name.out | tail -3
done
echo "end $(TZ=America/New_York date)"
