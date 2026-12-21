#!/usr/bin/env bash
# GPU backend check: smoke correctness (2 small shards), then one 2-chunk (~2 GB) shard of fw-46g built by GPU and by CPU
set -euo pipefail
FS=$HOME/misc/ilogs/research/fast-search; ROOT=/data20/chandan.singh/fast-search; PY=$ROOT/.venv/bin/python
S=$ROOT/tmp/smoke; W=/scratch/$USER/fsx_gpu_smoke; rm -rf $W; mkdir -p $W
nvidia-smi --query-gpu=name,memory.used --format=csv
printf "$W/v2/shard_000 $S/prep/a\n$W/v2/shard_001 $S/prep/b\n" > $W/plan; mkdir -p $W/v2
$FS/fsx/build_dev/fsx_build2_gpu gpu 16 32 0 $W/plan
FSX_BUILD=build_dev $PY $FS/tests/test_fsx.py $W/v2 300
mkdir -p $W/in && for c in chunk_00_00 chunk_00_01; do ln -s $ROOT/data/fw10bt_jsonl/chunks/$c.jsonl $W/in/; done
$PY $FS/fsx/prepare.py --data_dir $W/in --out $W/prep --procs 2
echo "$W/g3 $W/prep/chunk_00_00 $W/prep/chunk_00_01" > $W/plan3
/usr/bin/time -f "wall %e s maxrss %M KB" $FS/fsx/build_dev/fsx_build2_gpu gpu 16 32 0 $W/plan3
FSX_BUILD=build_dev $PY $FS/tests/test_fsx.py $W/g3 100
echo "$W/c3 $W/prep/chunk_00_00 $W/prep/chunk_00_01" > $W/plan3c
/usr/bin/time -f "wall %e s maxrss %M KB" $FS/fsx/build_dev/fsx_build2 cpu 16 32 0 $W/plan3c
cmp $W/g3/wt.bin $W/c3/wt.bin && cmp $W/g3/samp.bin $W/c3/samp.bin && echo "gpu == cpu index bytes"
rm -rf $W
