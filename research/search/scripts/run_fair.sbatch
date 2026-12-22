#!/usr/bin/env bash
# Report 01 fairness check: infini-gram mini and fsx v10 under the same conditions. v6-v10 were bound to one socket and
# infini-gram mini was not. (1) infini-gram mini, unbound and bound, on the report's queries; (2) both engines bound on
# held-out queries (another chunk, seeds never used for tuning; 100 per length in RAM, 50 cold); (3) near-miss strings (one
# letter of a held-out query changed; RAM). Then compares the counts of the two engines query by query. CPU only.
# Usage: sbatch -J ilfs01-fair scripts/run_fair.sbatch
#SBATCH -p P4
#SBATCH --gres=gpu:0
#SBATCH -c 128
#SBATCH -t 3:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH -o /data20/chandan.singh/fast-search/slurm_logs/%x-%j.out
set -euo pipefail
ROOT=/data20/chandan.singh/fast-search
FS=$HOME/misc/ilogs/research/search; R=$FS/results
PY=$ROOT/.venv/bin/python
KEEP=$ROOT/index/fsx_it7_fwe
W=/scratch/$USER/fast-search/fair
B=build_kg3
export LD_LIBRARY_PATH=$ROOT/deps/gcc5/lib OMP_WAIT_POLICY=active
BIND="numactl --cpunodebind=0 --membind=0"
mkdir -p "$W/fsx"; trap 'rm -rf "$W"' EXIT
echo "host $(hostname -s) $(TZ=America/New_York date)"
cp -rL "$ROOT/index/igm/fwe" "$W/igm"
cp -r "$KEEP/prep" "$KEEP/index_it7" "$W/fsx/"
IDX=$W/fsx/index_it7
find "$IDX" -name parts.txt -exec sed -i "s#$KEEP/prep#$W/fsx/prep#g" {} +
FSX_Q8_T=256 "$FS/fsx/$B/fsx_qtab" "$IDX" 128; "$FS/fsx/$B/fsx_kgram" "$IDX" 128 24
echo "ready $(TZ=America/New_York date)"
igm() { $2 $PY "$FS/scripts/bench_query.py" --engine igm --index "$W/igm" --set fwe --mode $3 --tag "$1" --nq $4 --queries "$5" --snip_queries "$6"; }
fsx() { local X="FSX_SNIP_SCAN=4096"; [ $2 = cold ] && X="$X FSX_WILLNEED=1"
    env FSX_BUILD=$B $X $BIND $PY "$FS/scripts/bench_query.py" --engine fsx --index "$IDX" --set fwe --mode $2 --tag "$1" --nq $3 --queries "$4" --snip_queries "$5" --fast; }
Q=$R/queries_fwe.json; QS=$R/queries_fwe_snip.json; H=$R/queries_fwe_heldout.json; HS=$R/queries_fwe_heldout_snip.json; N=$R/queries_fwe_nearmiss.json
igm _unbound "" ram 100 $Q $QS
igm _bound "$BIND" ram 100 $Q $QS
fsx _v10r ram 100 $Q $QS
igm _held "$BIND" ram 100 $H $HS
fsx _held ram 100 $H $HS
igm _miss "$BIND" ram 100 $N $HS
fsx _miss ram 100 $N $HS
igm _bound "$BIND" cold 20 $Q $QS
fsx _v10r cold 20 $Q $QS
igm _held "$BIND" cold 50 $H $HS
fsx _held cold 50 $H $HS
$PY - "$R/query" <<'PYEOF'
import json, sys
for a, b in (("igm_bound", "fsx_v10r"), ("igm_held", "fsx_held"), ("igm_miss", "fsx_miss")):
    x, y = (json.load(open(f"{sys.argv[1]}/{e}_fwe_ram.json"))["counts"] for e in (a, b))
    n = sum(len(v) for v in x.values()); bad = [(L, i, p, q) for L in x for i, (p, q) in enumerate(zip(x[L], y[L])) if p != q]
    print("COUNTS", a, b, "queries", n, "differ", len(bad), bad[:8], "zero counts", sum(v == 0 for L in y for v in y[L]))
PYEOF
echo "all done $(TZ=America/New_York date)"
