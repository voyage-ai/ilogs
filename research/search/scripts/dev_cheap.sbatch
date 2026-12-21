#!/usr/bin/env bash
# Report 01 iteration 7 (dev; dev_kg.sbatch: + KG=1 builds the sampled 32-gram table kg.bin first, kept with the index): cheap levers from the brainstorm (report 00, Sec. 4.3) on the kept it5 index (one 46 GB shard):
# NUMA binding, sampled-row snippets (snip_scan) with the per-MB document table, and page-cache hints on the cold path
# (willneed). Each step: scripts/dev_sweep.py MODE OP NUMA SEED0 CONFIGS... CPU only.
# Usage: sbatch -J ilfs01-dev-cheap scripts/dev_cheap.sbatch
#SBATCH -p P4
#SBATCH --gres=gpu:0
#SBATCH -c 128
#SBATCH -t 2:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH -o /data20/chandan.singh/fast-search/slurm_logs/%x-%j.out
set -euo pipefail
ROOT=/data20/chandan.singh/fast-search
FS=$HOME/misc/ilogs/research/search
PY=$ROOT/.venv/bin/python
KEEP=${KEEP:-$ROOT/index/fsx_it5_fwe}; IXN=${IXN:-index_dev6}
W=/scratch/$USER/fast-search/dev
B=${FSX_BUILD:-build_chunk2}
TAG=${TAG:-cheap}
export OMP_WAIT_POLICY=active
mkdir -p "$W/fsx" "$FS/results/dev"
trap 'rm -rf "$W"' EXIT
echo "host $(hostname -s) $(TZ=America/New_York date)"; numactl -H | head -3
repath() { find "$1" -name parts.txt -exec sed -i "s#$2#$3#g" {} +; }
cp -r "$KEEP/prep" "$KEEP/$IXN" "$W/fsx/"; repath "$W/fsx/$IXN" "$KEEP/prep" "$W/fsx/prep"
IDX=$W/fsx/$IXN
echo "copied $(TZ=America/New_York date)"
[ -n "${PRE:-}" ] && eval "$PRE"
if [ "${KG:-0}" = 1 ]; then
    if [ -f "$KEEP/index_dev6/kg.bin" ]; then cp "$KEEP/index_dev6/kg.bin" "$IDX/"
    else "$FS/fsx/$B/fsx_kgram" "$IDX" 128 32 | tee "$FS/results/dev/kgram_build.json"; cp "$IDX/kg.bin" "$KEEP/index_dev6/kg.bin.tmp" && mv "$KEEP/index_dev6/kg.bin.tmp" "$KEEP/index_dev6/kg.bin"; fi
fi
FSX_BUILD=$B TEST_MMAP_ONLY=1 FSX_SNIP_SCAN=4096 FSX_WILLNEED=1 $PY "$FS/tests/test_fsx.py" "$IDX" 200 | tail -n 1
STEPS=${STEPS:-"ram count_il none 10 chunk=0
ram count_il bind0 10 chunk=0
ram count_il inter 10 chunk=0
ram snippets none 11 snip_scan=0 snip_scan=4096
ram snippets bind0 11 snip_scan=0 snip_scan=4096
cold count_il none 20 willneed=0 willneed=1
cold snippets none 22 snip_scan=0 snip_scan=4096 snip_scan=4096,willneed=1"}
n=0
while read -r MODE OP NUMA S0 CFGS; do
    n=$((n + 1))
    case $NUMA in bind0) PRE="numactl --cpunodebind=0 --membind=0";; inter) PRE="numactl --interleave=all";; *) PRE="";; esac
    NQ=100; [ $MODE = cold ] && NQ=20
    echo "== step $n: $MODE $OP $NUMA $(TZ=America/New_York date)"
    FSX_BUILD=$B $PRE $PY "$FS/scripts/dev_sweep.py" "$IDX" --qdir $ROOT/tmp/devq --mode $MODE --op $OP --nq $NQ --seed0 $S0 \
        --configs $CFGS --out "$FS/results/dev/${TAG}_${n}_${MODE}_${OP}_${NUMA}.json"
done <<< "$STEPS"
echo "all done $(TZ=America/New_York date)"
