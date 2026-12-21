#!/bin/bash
# CPU-side prep on the dev node for each task: word 1-2-gram counts, then pre-tokenization per base model.
cd ~/misc/ilogs/research/classify
for t in "$@"; do
  [ -f /data20/chandan.singh/cache/aug-linear/ngrams/${t}_n2/stats.json ] || .venv/bin/python -m al.legacy.ngrams --task $t --n 2 --procs 48
  for m in qwen3-emb-0.6b voyage-4-nano; do
    .venv/bin/python -m al.legacy.pretokenize --task $t --model $m --procs 48 2>&1 | grep -v -i warn
  done
done
