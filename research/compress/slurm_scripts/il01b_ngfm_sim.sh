#!/bin/bash
# Offline acceptance of an infini-gram style index (count >= 1, longest match up to 128 tokens) vs the hash table ix_a1bg.
cd /data/chandan.singh/misc/ilogs/research/compress
P="/data/chandan.singh/misc/ilogs/.venv/bin/python -P data/benchmarks/specx/ngram_accept.py"
LONG=128/96/64/48/32/24/16/12/10/8/6/5/4/3/2
# done in job 2672666: NG_MODES=mixp,mix NG_SUFFIX=_ref $P a1bg 1,0 2,0 10,0
for C in a1bg_200m a1bg_330m; do
  NG_ORDERS=$LONG NG_MODES=mixp,mix,ix NG_SUFFIX=_inf $P $C 1,0
  NG_ORDERS=$LONG NG_MODES=mixp,mix,ix NG_SUFFIX=_o32 $P $C 1,0,32/24/16/12/10/8/6/5/4/3/2
  for T in 6 12 24; do NG_ORDERS=$LONG NG_HYBRID=a1bg,10,$T NG_MODES=mixp,mix NG_SUFFIX=_hyb$T $P $C 1,0; done
done
