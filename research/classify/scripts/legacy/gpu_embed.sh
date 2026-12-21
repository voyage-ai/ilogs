#!/bin/bash
# Aug-Linear n-gram embedding on one node: for each task, $NGPU ranks (one per GPU, default 8) then merge.
# Usage: gpu_embed.sh MODEL OUTNAME CKPT_OR_- TASK [TASK...]   (CKPT "-" = base model; "auto[SUF]" = finetuned ckpt <M>__<task>[SUF])
cd ~/misc/ilogs/research/classify
W=${NGPU:-8}
M=$1; OUT=$2; CK=$3; shift 3
for t in "$@"; do
  [ -f /data20/chandan.singh/cache/aug-linear/emb/$OUT/$t/embed_stats.json ] && { echo "skip $OUT $t"; continue; }
  CKARG=""
  case "$CK" in
    -) ;;
    auto*) CKARG="--ckpt /data20/chandan.singh/models/aug-linear/${M}__${t}${CK#auto}" ;;  # auto_bag -> <M>__<t>_bag
    *) CKARG="--ckpt $CK" ;;
  esac
  # K virtual ranks per GPU (run sequentially) so each rank holds at most ~8M n-grams.
  V=$(python3 -c "import json;print(json.load(open('/data20/chandan.singh/cache/aug-linear/ngrams/${t}_n2/stats.json'))['vocab'])")
  K=$(( (V + W * 8000000 - 1) / (W * 8000000) ))
  WT=$((W * K))
  for g in $(seq 0 $((W - 1))); do
    (for k in $(seq 0 $((K - 1))); do r=$((g + k * W))
      CUDA_VISIBLE_DEVICES=$g .venv/bin/python -m al.legacy.embed_ngrams --task $t --model $M $CKARG --out $OUT --rank $r --world $WT \
        > /data20/chandan.singh/runs/slurm_logs/embed_${OUT}_${t}_r$r.log 2>&1
    done) &
  done
  wait
  grep -h '^{' /data20/chandan.singh/runs/slurm_logs/embed_${OUT}_${t}_r0.log
  .venv/bin/python -m al.legacy.embed_ngrams --task $t --out $OUT --merge --world $WT || tail -20 /data20/chandan.singh/runs/slurm_logs/embed_${OUT}_${t}_r*.log
done
