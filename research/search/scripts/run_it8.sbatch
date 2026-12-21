#!/usr/bin/env bash
# Report 01 iteration 8: the kept it7 index (16-ary tree; same build) with fsx_qtab now also writing q8.bin (ranges of 4- to
# 8-byte strings with >= 65,536 rows: short queries skip their widest steps) and kg.bin in layout 2 (64 MB directory,
# entries sorted by 32 more hash bits: one interpolated line per probe). Fit = it7 fit - its table steps + the new ones.
# Queries as it7. CPU only. Usage: sbatch -J ilfs01-it8 scripts/run_it8.sbatch
#SBATCH -p P4
#SBATCH --gres=gpu:0
#SBATCH -c 128
#SBATCH -t 2:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH -o /data20/chandan.singh/fast-search/slurm_logs/%x-%j.out
set -euo pipefail
SET=fwe; CPUS=${SLURM_CPUS_PER_TASK:-128}
ROOT=/data20/chandan.singh/fast-search
FS=$HOME/misc/ilogs/research/search
PY=$ROOT/.venv/bin/python
KEEP=$ROOT/index/fsx_it7_fwe
W=/scratch/$USER/fast-search/it8
B=${FSX_BUILD:-build_kg2}
TAG=${TAG:-_it8}
Q=$FS/results/queries_$SET.json
QS=$FS/results/queries_${SET}_snip.json
export OMP_WAIT_POLICY=active
mkdir -p "$W/fsx"
trap 'rm -rf "$W"' EXIT
echo "host $(hostname -s) $(TZ=America/New_York date)"
repath() { find "$1" -name parts.txt -exec sed -i "s#$2#$3#g" {} +; }
cp -r "$KEEP/prep" "$KEEP/index_it7" "$W/fsx/"; repath "$W/fsx/index_it7" "$KEEP/prep" "$W/fsx/prep"
IDX=$W/fsx/index_it7
"$FS/fsx/$B/fsx_qtab" "$IDX" $CPUS | tee "$W/q.json"
"$FS/fsx/$B/fsx_kgram" "$IDX" $CPUS 24 | tee "$W/kg.json"
$PY - "$FS/results/build/fsx_it7_${SET}.json" "$W/q.json" "$W/kg.json" "$FS/results/build/fsx${TAG}_${SET}.json" <<'PYEOF'
import json, sys
d = json.load(open(sys.argv[1])); q = json.loads(open(sys.argv[2]).read().strip().splitlines()[-1])
k = json.loads(open(sys.argv[3]).read().strip().splitlines()[-1])
base = d["wall_s"] - d["qtab_s"] - d["kgram_s"]
d.update(engine="fsx" + __import__("os").path.basename(sys.argv[4])[3:].rsplit("_", 1)[0], qtab_s=q["seconds"], q8_entries=q["q8_entries"],
         kgram_s=k["seconds"], kgram_bytes=k["bytes"], kgram_layout=2, wall_s=base + q["seconds"] + k["seconds"])
d["build_s"] = d["wall_s"] - d.get("prepare_s", 0)
json.dump(d, open(sys.argv[4], "w"), indent=1)
PYEOF
FSX_BUILD=$B TEST_MMAP_ONLY=1 FSX_SNIP_SCAN=4096 FSX_WILLNEED=1 $PY "$FS/tests/test_fsx.py" "$IDX" 200 | tail -n 1
for MODE in ram cold; do
    NQ=100; EXTRA="FSX_SNIP_SCAN=4096"; [ $MODE = cold ] && { NQ=20; EXTRA="$EXTRA FSX_WILLNEED=1"; }
    env FSX_BUILD=$B $EXTRA numactl --cpunodebind=0 --membind=0 $PY "$FS/scripts/bench_query.py" --engine fsx --index "$IDX" --set $SET \
        --mode $MODE --tag $TAG --nq $NQ --queries "$Q" --snip_queries "$QS" --fast
done
echo "all done $(TZ=America/New_York date)"
