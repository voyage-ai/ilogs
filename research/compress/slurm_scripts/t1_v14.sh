#!/bin/bash
# Report 01 Table 1 / Figs. 1-2 block for ilogs-gpu-v13, v14 and v14.1: one part and one segment length per job, with the v8 plain
# anchor in the same job (long_bench_table.load_chained chains the times to v1). PART=.. SEG=.. sbatch ...
set -x
cd /data/chandan.singh/misc/ilogs/research/compress
OUT=data/benchmarks/results/v14_t1
B='"dedup": 48, "dedup_near": 192, "hoist": 64, "dedup_cols": true, "frame2": true'
I='"n3": 0.0, "spec_adapt": true, "zip_rows": 16384, "portable": true'
M=/data20/chandan.singh/models; R=/data20/chandan.singh/runs/lp03_ft
/data/chandan.singh/misc/ilogs/.venv/bin/python data/benchmarks/engine_bench.py --model $M/ilogs-lm-0.02 --segment $SEG --size 1m --parts $PART --minify --spec 0 --opts "{$B, \"kv\": \"fp8\", \"fuse\": true, \"split_gemm\": true}" --tag v8plain --out $OUT
/data/chandan.singh/misc/ilogs/.venv/bin/python data/benchmarks/engine_bench.py --model $M/ilogs-lm-0.04h --segment $SEG --size 1m --parts $PART --minify --kv-gb ${KVGB:-55} --spec 3 --opts "{$B, $I, \"int_model\": \"$M/ilogs-int-v2-l20h/model.safetensors\"}" --tag v13ad3 --out $OUT
/data/chandan.singh/misc/ilogs/.venv/bin/python data/benchmarks/engine_bench.py --model $R/v14_heal/merged --segment $SEG --size 1m --parts $PART --minify --kv-gb ${KVGB:-55} --spec 3 --opts "{$B, $I, \"int_model\": \"$M/ilogs-int-v3-l20h-p1/model.safetensors\"}" --tag v14ad3 --out $OUT
/data/chandan.singh/misc/ilogs/.venv/bin/python data/benchmarks/engine_bench.py --model $R/v141_heal/merged --segment $SEG --size 1m --parts $PART --minify --kv-gb ${KVGB:-55} --spec 3 --opts "{$B, $I, \"int_model\": \"$M/ilogs-int-v3-l20h-full/model.safetensors\"}" --tag v141ad3 --out $OUT
