#!/usr/bin/env bash
# Agent logs, one node, second round (lazy anchors, list limits, prefetch of pointer blocks): anchor table (positions chosen by content, fsx_anchor K W) against the 24-byte table at every 24th position, on the
# run-length index (tree from 256 matches). Raw text unless "coded". queries_tune.json; the base first and last. CPU only.
#SBATCH -p P4
#SBATCH --gres=gpu:0
#SBATCH -c 128
#SBATCH -t 2:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH -o /data20/chandan.singh/fast-search/slurm_logs/%x-%j.out
set -euo pipefail
ROOT=/data20/chandan.singh/fast-search; FS=$HOME/misc/ilogs/research/search; PY=$ROOT/.venv/bin/python
D=$ROOT/data/alog; W=/scratch/$USER/fast-search/devan2; R=$FS/results/agent/anchor; X=$FS/fsx/build_an; P=$ROOT/index
export OMP_WAIT_POLICY=active FSX_SNIP_SCAN=4096
mkdir -p "$W" "$R"; trap 'rm -rf "$W"' EXIT
cp -r "$P/fsx_alog_rl/prep" "$P/fsx_alog_rl/index_rl1" "$W/"; cp "$P/fsx_alog_s2/index_rl1/text.tc" "$W/index_rl1/text.tc"
I=$W/index_rl1; sed -i "s#$P/fsx_alog_rl/prep#$W/prep#g" "$I/parts.txt"; echo "copied $(hostname -s) $(TZ=America/New_York date)"
"$FS/fsx/build_s5/fsx_kgram" "$I" 128 24 | cut -c1-60
b() { local n=$1 q=$2; shift 2; env "$@" FSX_BUILD=build_an numactl --cpunodebind=0 --membind=0 $PY "$FS/scripts/bench_agent.py" --engine fsx --index "$I" --queries "$D/$q.json" --mode ram --out "$R/$n.json" | sed "s/^/$n: /"; }
prof() { env "$@" FSX_BUILD=build_anpf numactl --cpunodebind=0 --membind=0 $PY "$FS/scripts/prof_agent.py" "$I" "$D/queries_tune.json" "$R/stages.json"; }
b base_a queries_tune FSX_RAW_TEXT=1
for LIM in 1024 8192; do
    N=an2_$LIM; FSX_AN_LIM=$LIM "$X/fsx_anchor" "$I" 128 24 24 | tee "$R/$N.build.json"
    for A in 64 128 512; do b ${N}_b$A queries_tune FSX_RAW_TEXT=1 FSX_AN_BYTES=$A; done
    b ${N}_coded queries_tune X=1; b ${N}_raw_again queries_tune FSX_RAW_TEXT=1; b ${N}_coded_again queries_tune X=1
    prof FSX_RAW_TEXT=1; prof X=1
done
$PY - "$R" <<'PYEOF'
import glob, json, sys
base = [r["count"] for r in json.load(open(sys.argv[1] + "/base_a.json"))["rows"]]
for f in sorted(glob.glob(sys.argv[1] + "/an2_*.json")):
    if not f.endswith(".build.json"): print("COUNTS", f.split("/")[-1], "differ", sum(a != b["count"] for a, b in zip(base, json.load(open(f))["rows"])))
PYEOF
echo "all done $(TZ=America/New_York date)"
