#!/usr/bin/env bash
# Agent logs, round 4 (build_r6): results after the 10th from the newest document of every 64 rows (fsx_newest); samples every 16 bytes inside the blocks. build_f3 (before), build_r1 (block decoding with AVX-512, counts of the byte fetched ahead), build_r2 (also
# a loop of 32 walks at a time), on the index of run_f2.sbatch, one node, one socket, both orders; then counts, agents' searches and further results. CPU only.
#SBATCH -p P3
#SBATCH --gres=gpu:0
#SBATCH -c 128
#SBATCH -t 1:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH -o /data20/chandan.singh/fast-search/slurm_logs/%x-%j.out
set -euo pipefail
ROOT=/data20/chandan.singh/fast-search; FS=$HOME/misc/ilogs/research/search; PY=$ROOT/.venv/bin/python; K=$ROOT/index/fsx_alog_f2; W=/scratch/$USER/fast-search/devpg; R=$FS/results/agent/pages2; D=$ROOT/data/alog
mkdir -p "$W" "$R"; trap 'rm -rf "$W"' EXIT; cp -r "$K/prep" "$K/index_f2_1" "$W/"; I=$W/index_f2_1; sed -i "s#$K/prep#$W/prep#g" "$I/parts.txt"; $PY "$FS/scripts/bench_base.py" queries "$W"; echo "copied $(hostname -s) $(TZ=America/New_York date)"
export OMP_WAIT_POLICY=active FSX_SNIP_SCAN=4096; N="numactl --cpunodebind=0 --membind=0"
X=$FS/fsx/build_r6; "$X/fsx_newest" "$I" 128 | tee "$R/newest.json"; "$X/fsx_embed" "$I" 128 16 | tee "$R/embed.json"
FSX_BUILD=build_r6 TEST_MMAP_ONLY=1 $PY "$FS/tests/test_fsx.py" "$I" 200 | tail -n 1
for t in 1 2; do FSX_BUILD=build_r6 $N $PY "$FS/scripts/bench_base.py" fsx "$I" "$W" "$R/events_new_$t.json" | cut -c1-100; done
FSX_BUILD=build_r6 $N $PY "$FS/scripts/bench_pages.py" "$I" "$W" "$R/pages.json"
FSX_BUILD=build_r6 $N $PY "$FS/scripts/bench_agent.py" --engine fsx --index "$I" --queries "$D/queries_tune.json" --mode ram --out "$R/count.json"
K3=$ROOT/index/fsx_alog_f3; mkdir -p "$K3"; cp -r "$W/prep" "$I" "$K3/"; mv "$K3/index_f2_1" "$K3/index_f3_1"; sed -i "s#$W/prep#$K3/prep#g" "$K3/index_f3_1/parts.txt"; touch "$K3/.done"
$PY - "$R" <<'PYEOF'
import json, sys
a = json.load(open(sys.argv[1] + "/../base/fsx_f2_1.json"))["rows"]; b = json.load(open(sys.argv[1] + "/events_new_1.json"))["rows"]; print("ANSWERS differ from the previous version", sum((x["events"], x["top"]) != (y["events"], y["top"]) for x, y in zip(a, b)), "of", len(a))
PYEOF
echo "all done $(TZ=America/New_York date)"
