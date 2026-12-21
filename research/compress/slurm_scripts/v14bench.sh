#!/bin/bash
# ilogs-gpu-v14 cut benchmark (report 01b): v13 and v14 in the same job on one benchmark part, at 32,768 and 8,192
# segments, both through EngineCoder's int_model path (the engine is chosen by the file's format). PART=... sbatch ...
set -x
cd /data/chandan.singh/misc/ilogs/research/compress
B='"dedup": 48, "dedup_near": 192, "hoist": 64, "dedup_cols": true, "frame2": true, "n3": 0.0, "spec_adapt": true, "zip_rows": 16384, "portable": true'
V13_INT=/data20/chandan.singh/models/ilogs-int-v2-l20h/model.safetensors; V13_FLT=/data20/chandan.singh/models/ilogs-lm-0.04h
V14_INT=/data20/chandan.singh/models/ilogs-int-v3-l20h-p1/model.safetensors; V14_FLT=/data20/chandan.singh/runs/lp03_ft/v14_heal/merged
OUT=data/benchmarks/results/v14_full
SZ=1m; case $PART in code|mongo) SZ=ho4m;; esac
for SEG in 32768 8192; do
/data/chandan.singh/misc/ilogs/.venv/bin/python data/benchmarks/engine_bench.py --model $V13_FLT --segment $SEG --size $SZ --parts $PART --minify --kv-gb 55 --spec 3 --opts "{$B, \"int_model\": \"$V13_INT\"}" --tag v13 --out $OUT
/data/chandan.singh/misc/ilogs/.venv/bin/python data/benchmarks/engine_bench.py --model $V14_FLT --segment $SEG --size $SZ --parts $PART --minify --kv-gb 55 --spec 3 --opts "{$B, \"int_model\": \"$V14_INT\"}" --tag v14 --out $OUT
done
