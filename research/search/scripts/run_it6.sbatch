#!/usr/bin/env bash
# Report 01 iteration 6: the it5 index (one 46 GB shard, 4-ary tree, text-order samples, q3.bin; kept from the dev job,
# same settings and code as it5) + kg.bin, the sampled 24-gram table (fsx_kgram; its seconds are added to it5's fit time),
# queries bound to one NUMA node, snippets from sampled rows, document lookup by a per-MB table, page-cache hints (cold only).
# Same benchmark as every other row (bench_query.py, results/queries_fwe*.json). CPU only.
# Usage: sbatch -J ilfs01-it6 scripts/run_it6.sbatch
#SBATCH -p P4
#SBATCH --gres=gpu:0
#SBATCH -c 128
#SBATCH -t 2:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH -o /data20/chandan.singh/fast-search/slurm_logs/%x-%j.out
set -euo pipefail
SET=fwe
ROOT=/data20/chandan.singh/fast-search
FS=$HOME/misc/ilogs/research/search
PY=$ROOT/.venv/bin/python
KEEP=$ROOT/index/fsx_it5_fwe
W=/scratch/$USER/fast-search/it6
B=build_kg
K=${K:-24}
Q=$FS/results/queries_$SET.json
QS=$FS/results/queries_${SET}_snip.json
export OMP_WAIT_POLICY=active
mkdir -p "$W/fsx"
trap 'rm -rf "$W"' EXIT
echo "host $(hostname -s) $(TZ=America/New_York date)"
repath() { find "$1" -name parts.txt -exec sed -i "s#$2#$3#g" {} +; }
cp -r "$KEEP/prep" "$KEEP/index_dev6" "$W/fsx/"; repath "$W/fsx/index_dev6" "$KEEP/prep" "$W/fsx/prep"
IDX=$W/fsx/index_dev6
rm -f "$IDX/kg.bin"
"$FS/fsx/$B/fsx_kgram" "$IDX" 128 $K | tee "$W/kg.json"
$PY - "$FS/results/build/fsx_it5_${SET}.json" "$W/kg.json" "$FS/results/build/fsx_it6_${SET}.json" <<'PYEOF'
import json, sys
d = json.load(open(sys.argv[1])); k = json.loads(open(sys.argv[2]).read().strip().splitlines()[-1])
d.update(engine="fsx_it6", kgram_s=k["seconds"], kgram_k=24, kgram_bytes=k["bytes"], wall_s=d["wall_s"] + k["seconds"],
         build_s=d["build_s"] + k["seconds"]); d["files"]["kg.bin"] = k["bytes"]
json.dump(d, open(sys.argv[3], "w"), indent=1)
PYEOF
FSX_BUILD=$B TEST_MMAP_ONLY=1 FSX_SNIP_SCAN=4096 FSX_WILLNEED=1 $PY "$FS/tests/test_fsx.py" "$IDX" 200 | tail -n 1
for MODE in ram cold; do
    NQ=100; EXTRA="FSX_SNIP_SCAN=4096"; [ $MODE = cold ] && { NQ=20; EXTRA="$EXTRA FSX_WILLNEED=1"; }
    env FSX_BUILD=$B $EXTRA numactl --cpunodebind=0 --membind=0 $PY "$FS/scripts/bench_query.py" --engine fsx --index "$IDX" --set $SET \
        --mode $MODE --tag _it6 --nq $NQ --queries "$Q" --snip_queries "$QS" --fast
done
echo "all done $(TZ=America/New_York date)"
