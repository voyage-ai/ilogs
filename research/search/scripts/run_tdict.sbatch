#!/usr/bin/env bash
# Agent logs: text as 2-byte codes of a 65,536-string dictionary (fsx_tdict) on the run-length index of run_small.sbatch. Dictionary with and
# without candidates from the heavy-string tree; then latency with coded and raw text on the same node. CPU only.
#SBATCH -p P4
#SBATCH --gres=gpu:0
#SBATCH -c 128
#SBATCH -t 2:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH -o /data20/chandan.singh/fast-search/slurm_logs/%x-%j.out
set -euo pipefail
ROOT=/data20/chandan.singh/fast-search; FS=$HOME/misc/ilogs/research/search; PY=$ROOT/.venv/bin/python
D=$ROOT/data/alog; K=$ROOT/index/fsx_alog_rl; N=index_rl1; W=/scratch/$USER/fast-search/runtc; R=$FS/results/agent; B=build_tc; X=$FS/fsx/$B
export OMP_WAIT_POLICY=active FSX_SNIP_SCAN=4096 FSX_BUILD=$B
[ -f "$K/.done" ] || { echo "no index at $K"; exit 1; }
mkdir -p "$W" "$R/tune"; trap 'rm -rf "$W"' EXIT
cp -r "$K/prep" "$K/$N" "$W/"; I=$W/$N; find "$I" -name parts.txt -exec sed -i "s#$K/prep#$W/prep#g" {} +
echo "copied $(hostname -s) $(TZ=America/New_York date)"
b() { local q=$1 out=$2 m=$3; shift 3; echo "== $out $* $(TZ=America/New_York date +%T)"; env "$@" numactl --cpunodebind=0 --membind=0 $PY "$FS/scripts/bench_agent.py" --engine fsx \
    --index "$I" --queries "$D/$q.json" --mode $m --out "$R/$out.json" $([ $m = cold ] && echo --per 50); }
b queries_tune tune/raw1 ram FSX_RAW_TEXT=1
echo "--- samples only"; "$X/fsx_tdict" "$I" 128 24 512 0 | tee "$R/tdict_noseed.json"
echo "--- with the tree's strings"; "$X/fsx_tdict" "$I" 128 24 512 1 | tee "$R/tdict_seed.json"
echo "--- more rounds"; "$X/fsx_tdict" "$I" 128 60 512 1 | tee "$R/tdict_seed60.json"
TEST_MMAP_ONLY=1 $PY "$FS/tests/test_fsx.py" "$I" 200 | tail -n 1
b queries_tune tune/tc1 ram X=1
b queries_report report_tc1 ram X=1
b queries_report report_tc1_cold cold FSX_HT=2 FSX_WILLNEED=1
$PY - "$R" <<'PYEOF'
import json, sys
a, b = (json.load(open(f"{sys.argv[1]}/{e}.json"))["rows"] for e in ("report_ht", "report_tc1"))
print("COUNTS compared", len(a), "differ", sum(x["count"] != y["count"] for x, y in zip(a, b)))
PYEOF
cp "$I/text.tc" "$K/$N/text.tc.tmp" && mv "$K/$N/text.tc.tmp" "$K/$N/text.tc"
echo "all done $(TZ=America/New_York date)"
