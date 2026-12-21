#!/usr/bin/env bash
# Report 02 Sec. 4: parity check, then throughput / MFU variants of the LoRA fine-tune (ilogs/finetune/train.py),
# eight 1-GPU variants side by side (one per GPU), 60 steps each on real data, then the default on all 8 GPUs.
# Submit from research/compress:  sbatch slurm_scripts/il02_ft_bench.sbatch
#SBATCH --job-name=il02-ft-bench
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
       HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false TRITON_DEFAULT_FP_FUSION=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $LC; echo "start $(TZ=America/New_York date) on $(hostname)"
RUNS=/data20/chandan.singh/runs/lp03_ft/bench_$SLURM_JOB_ID; mkdir -p $RUNS
CUDA_VISIBLE_DEVICES=0 LP_FA4=1 $PY -m ilogs.finetune.check_model 2>&1 | grep -E "^CHECK|Error" | tail -3
SRC="hermes_traces swarmeval nemotron_search bcp_search"
COMMON="--sources $SRC --steps 60 --log-every 20 --eval-every 0 --save-every 0 --warmup 10"
declare -a V=(${VARIANTS:-
 "varlen_B3   --attn varlen --B 3"
 "fa4_B3      --attn varlen --fa4 --B 3"
 "fa4_B2      --attn varlen --fa4 --B 2"
 "fa4_B3_mat  --attn varlen --fa4 --B 3 --compile-mode max-autotune-no-cudagraphs"
})
for i in "${!V[@]}"; do
  set -- ${V[$i]}; name=$1; shift
  CUDA_VISIBLE_DEVICES=$i $PY -m torch.distributed.run --standalone --master-port $((29500+i)) --nproc_per_node 1 \
    -m ilogs.finetune.train --out $RUNS/$name $COMMON "$@" > $RUNS/$name.out 2>&1 &
done
wait
for i in "${!V[@]}"; do set -- ${V[$i]}; echo "== $1"; grep -E '"step": 60|Error|error' $RUNS/$1.out | tail -2; done
for cfg in "fa4_B3_8gpu --attn varlen --fa4 --B 3"; do
  set -- $cfg; name=$1; shift
  $PY -m torch.distributed.run --standalone --nproc_per_node 8 -m ilogs.finetune.train --out $RUNS/$name $COMMON "$@" > $RUNS/$name.out 2>&1
  echo "== $name"; grep -E '"step": (40|60)|Error' $RUNS/$name.out | tail -3
done
echo "end $(TZ=America/New_York date)"
