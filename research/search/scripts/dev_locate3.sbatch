#!/usr/bin/env bash
# Agent logs, round 3 (build_r5): marks of the samples inside the blocks of the BWT (fsx_embed), samples every 32 or 16 bytes, threads only for work worth it. build_f3 (before), build_r1 (block decoding with AVX-512, counts of the byte fetched ahead), build_r2 (also
# a loop of 32 walks at a time), on the index of run_f2.sbatch, one node, one socket, both orders; then counts, agents' searches and further results. CPU only.
#SBATCH -p P3
#SBATCH --gres=gpu:0
#SBATCH -c 128
#SBATCH -t 1:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH -o /data20/chandan.singh/fast-search/slurm_logs/%x-%j.out
set -euo pipefail
ROOT=/data20/chandan.singh/fast-search; FS=$HOME/misc/ilogs/research/search; PY=$ROOT/.venv/bin/python; K=$ROOT/index/fsx_alog_f2; W=/scratch/$USER/fast-search/devloc3; R=$FS/results/agent/locate3; D=$ROOT/data/alog
mkdir -p "$W" "$R"; trap 'rm -rf "$W"' EXIT; cp -r "$K/prep" "$K/index_f2_1" "$W/"; I=$W/index_f2_1; sed -i "s#$K/prep#$W/prep#g" "$I/parts.txt"; $PY "$FS/scripts/bench_base.py" queries "$W"; echo "copied $(hostname -s) $(TZ=America/New_York date)"
export OMP_WAIT_POLICY=active FSX_SNIP_SCAN=4096; N="numactl --cpunodebind=0 --membind=0"
cp -r "$I" "$W/m32"; cp -r "$I" "$W/m16"; "$FS/fsx/build_r5/fsx_embed" "$W/m32" 128 32 | tee "$R/embed32.json"; "$FS/fsx/build_r5/fsx_embed" "$W/m16" 128 16 | tee "$R/embed16.json"
for x in m32 m16; do FSX_BUILD=build_r5 TEST_MMAP_ONLY=1 $PY "$FS/tests/test_fsx.py" "$W/$x" 200 | tail -n 1; done
ev() { FSX_BUILD=$1 $N $PY "$FS/scripts/bench_base.py" fsx "$2" "$W" "$R/events_$3.json" | cut -c1-100 | sed "s/^/$3: /"; }
for r in 1 2; do FSX_BUILD=build_r1 $N $PY "$FS/scripts/micro_locate.py" "$I" "$W"; for x in index_f2_1 m32 m16; do echo "$x: $(FSX_BUILD=build_r5 $N $PY "$FS/scripts/micro_locate.py" "$W/$x" "$W")"; done
    ev build_r1 "$I" old_$r; ev build_r5 "$I" r5_$r; ev build_r5 "$W/m32" m32_$r; ev build_r5 "$W/m16" m16_$r; done
for x in index_f2_1 m32 m16; do FSX_BUILD=build_r5 $N $PY "$FS/scripts/bench_agent.py" --engine fsx --index "$W/$x" --queries "$D/queries_tune.json" --mode ram --out "$R/count_$x.json" | sed "s/^/$x: /"; done
echo "alternatives"; FSX_BUILD=build_r5 $N $PY "$FS/scripts/bench_alts.py" "$W/m16" "$D/queries_grep.json" "$R/alts.json" 1 2 4 8
FSX_BUILD=build_r5 $N $PY "$FS/scripts/bench_pages.py" "$W/m16" "$W" "$R/pages.json"
$PY - "$R" <<'PYEOF'
import json, sys
S = json.load(open(sys.argv[1] + "/../base/sets.json")); q = lambda v, p: sorted(v)[int(p * len(v))] * 1e6; ref = None
for f in ("old_1", "old_2", "r5_1", "r5_2", "m32_1", "m32_2", "m16_1", "m16_2"):
    r = json.load(open(f"{sys.argv[1]}/events_{f}.json"))["rows"]; ref = ref or r; v = [x["events_s"] for x, s in zip(r, S) if s == "agent searches"]
    print(f"{f:6s} agent searches: median %.1f p90 %.1f p99 %.1f us; answers differ %d" % (q(v, .5), q(v, .9), q(v, .99), sum((a["events"], a["top"]) != (b["events"], b["top"]) for a, b in zip(ref, r))))
PYEOF
echo "all done $(TZ=America/New_York date)"
