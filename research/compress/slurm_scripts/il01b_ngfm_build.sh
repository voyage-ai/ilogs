#!/bin/bash
# FM-index drafter: build (reversed tokens, wavelet matrix) on 200M and 100M filtered tokens, match statistics, offline acceptance.
cd /data/chandan.singh/misc/ilogs/research/compress
P="/data/chandan.singh/misc/ilogs/.venv/bin/python -P data/benchmarks/specx/ngram_accept.py"
for C in a1bg_200m a1bg_100m; do /data/chandan.singh/misc/ilogs/.venv/bin/python -P data/benchmarks/specx/fm_stats.py $C; done
NG_FM=fm_a1bg_200m NG_MODES=mixp,mix,ix NG_SUFFIX=_fm200 $P a1bg 1,0 2,0
NG_FM=fm_a1bg_100m NG_MODES=mixp,mix NG_SUFFIX=_fm100 $P a1bg 1,0
NG_MODES=mixp,mix NG_SUFFIX=_h240 $P a1bg 18,0
for T in 4 8 16 32; do NG_FM=fm_a1bg_100m NG_HYBRID=a1bg,18,$T NG_MODES=mixp,mix NG_SUFFIX=_fm100h240_T$T $P a1bg 1,0; done
