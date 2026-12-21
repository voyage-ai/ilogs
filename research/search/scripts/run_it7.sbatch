#!/usr/bin/env bash
# Report 01 iteration 7: it6 with a 16-ary wavelet tree (FSX_ARITY=16: 4-bit digits in 256-byte blocks, about 1.2 tree
# levels per text byte instead of 2.4). One 46 GB shard, text-order samples every 32, q3.bin, kg.bin (24-grams); fit time =
# fsx_build + fsx_qtab + fsx_kgram. Queries as it6 (one NUMA node, sampled-row snippets, page-cache hints when cold). The
# index is kept at $KEEP for later dev jobs. CPU only. Usage: sbatch -J ilfs01-it7 scripts/run_it7.sbatch
#SBATCH -p P4
#SBATCH --gres=gpu:0
#SBATCH -c 128
#SBATCH -t 3:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH -o /data20/chandan.singh/fast-search/slurm_logs/%x-%j.out
set -euo pipefail
SET=fwe; CPUS=${SLURM_CPUS_PER_TASK:-128}
ROOT=/data20/chandan.singh/fast-search
FS=$HOME/misc/ilogs/research/search
PY=$ROOT/.venv/bin/python
DATA=$ROOT/data/fwe_jsonl/chunks
KEEP=$ROOT/index/fsx_it7_fwe
W=/scratch/$USER/fast-search/it7
B=build_16
TAG=${TAG:-_it7}; ARITY=${ARITY:-16}
Q=$FS/results/queries_$SET.json
QS=$FS/results/queries_${SET}_snip.json
export OMP_WAIT_POLICY=active
mkdir -p "$W"
trap 'rm -rf "$W"' EXIT
echo "host $(hostname -s) $(TZ=America/New_York date)"
FSX_BUILD=$B $PY "$FS/scripts/fsx_build.py" --set $SET --data_dir "$DATA" --work "$W/fsx" --builder v2 --backend cpu --threads $CPUS \
    --concurrent 1 --chunk_bytes 2.5e8 --shard_bytes 6e10 --textref --mode 1 --sample 32 --arity $ARITY --tag $TAG --fsx_build_dir $B | tail -n 3
IDX=$W/fsx/index$TAG
t0=$(date +%s.%N); "$FS/fsx/$B/fsx_qtab" "$IDX" $CPUS; t1=$(date +%s.%N)
"$FS/fsx/$B/fsx_kgram" "$IDX" $CPUS 24 | tee "$W/kg.json"
$PY - "$FS/results/build/fsx${TAG}_${SET}.json" "$W/kg.json" $t0 $t1 <<'PYEOF'
import json, sys
p = sys.argv[1]; d = json.load(open(p)); k = json.loads(open(sys.argv[2]).read().strip().splitlines()[-1])
q = float(sys.argv[4]) - float(sys.argv[3])
d.update(qtab=True, qtab_s=q, kgram_s=k["seconds"], kgram_k=24, kgram_bytes=k["bytes"], wall_s=d["wall_s"] + q + k["seconds"],
         build_s=d["build_s"] + q + k["seconds"])
json.dump(d, open(p, "w"), indent=1)
PYEOF
echo "built $(TZ=America/New_York date)"
( mkdir -p "$KEEP" && cp -r "$W/fsx/prep" "$IDX" "$KEEP/" && find "$KEEP" -name parts.txt -exec sed -i "s#$W/fsx/prep#$KEEP/prep#g" {} + && touch "$KEEP/.done" ) &
CP=$!
FSX_BUILD=$B TEST_MMAP_ONLY=1 FSX_SNIP_SCAN=4096 FSX_WILLNEED=1 $PY "$FS/tests/test_fsx.py" "$IDX" 200 | tail -n 1
wait $CP
for MODE in ram cold; do
    NQ=100; EXTRA="FSX_SNIP_SCAN=4096"; [ $MODE = cold ] && { NQ=20; EXTRA="$EXTRA FSX_WILLNEED=1"; }
    env FSX_BUILD=$B $EXTRA numactl --cpunodebind=0 --membind=0 $PY "$FS/scripts/bench_query.py" --engine fsx --index "$IDX" --set $SET \
        --mode $MODE --tag $TAG --nq $NQ --queries "$Q" --snip_queries "$QS" --fast
done
echo "all done $(TZ=America/New_York date)"
