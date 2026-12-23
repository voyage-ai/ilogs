#!/usr/bin/env bash
# Agent logs: locating the matches of rare strings. build_f3 (before), build_r1 (block decoding with AVX-512, counts of the byte fetched ahead), build_r2 (also
# a loop of 32 walks at a time), on the index of run_f2.sbatch, one node, one socket, both orders; then counts, agents' searches and further results. CPU only.
#SBATCH -p P3
#SBATCH --gres=gpu:0
#SBATCH -c 128
#SBATCH -t 1:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH -o /data20/chandan.singh/fast-search/slurm_logs/%x-%j.out
set -euo pipefail
ROOT=/data20/chandan.singh/fast-search; FS=$HOME/misc/ilogs/research/search; PY=$ROOT/.venv/bin/python; K=$ROOT/index/fsx_alog_f2; W=/scratch/$USER/fast-search/devloc; R=$FS/results/agent/locate; D=$ROOT/data/alog
mkdir -p "$W" "$R"; trap 'rm -rf "$W"' EXIT; cp -r "$K/prep" "$K/index_f2_1" "$W/"; I=$W/index_f2_1; sed -i "s#$K/prep#$W/prep#g" "$I/parts.txt"; $PY "$FS/scripts/bench_base.py" queries "$W"; echo "copied $(hostname -s) $(TZ=America/New_York date)"
export OMP_WAIT_POLICY=active FSX_SNIP_SCAN=4096; N="numactl --cpunodebind=0 --membind=0"
for b in build_f3 build_r1 build_r2 build_r2 build_r1 build_f3; do FSX_BUILD=$b $N $PY "$FS/scripts/micro_locate.py" "$I" "$W"; done
FSX_BUILD=build_r2 TEST_MMAP_ONLY=1 $PY "$FS/tests/test_fsx.py" "$I" 200 | tail -n 1
n=0; for b in build_f3 build_r2 build_r2 build_f3; do n=$((n+1)); FSX_BUILD=$b $N $PY "$FS/scripts/bench_agent.py" --engine fsx --index "$I" --queries "$D/queries_tune.json" --mode ram --out "$R/count_$n.json" | sed "s/^/$b: /"
    FSX_BUILD=$b $N $PY "$FS/scripts/bench_base.py" fsx "$I" "$W" "$R/events_$n.json" | cut -c1-110 | sed "s/^/$b: /"; done
FSX_BUILD=build_r2 $N $PY "$FS/scripts/bench_pages.py" "$I" "$W" "$R/pages.json"
$PY - "$R" <<'PYEOF'
import json, sys
a, b = (json.load(open(f"{sys.argv[1]}/events_{i}.json"))["rows"] for i in (1, 2)); print("ANSWERS differ", sum((x["events"], x["top"]) != (y["events"], y["top"]) for x, y in zip(a, b)), "of", len(a))
S = json.load(open(sys.argv[1] + "/../base/sets.json")); q = lambda v, p: sorted(v)[int(p * len(v))] * 1e6
for i, n in ((1, "before"), (2, "after"), (3, "after"), (4, "before")): v = [x["events_s"] for x, s in zip(json.load(open(f"{sys.argv[1]}/events_{i}.json"))["rows"], S) if s == "agent searches"]; print(n, "agent searches: median %.1f p90 %.1f p99 %.1f us" % (q(v, .5), q(v, .9), q(v, .99)))
PYEOF
echo "all done $(TZ=America/New_York date)"
