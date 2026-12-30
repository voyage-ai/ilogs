#!/usr/bin/env bash
# Baselines on 50 GB of agent logs, one node, data and indexes in memory: ilogs, scan with memmem, trigram index, suffix array (ilogs_base), ripgrep, DuckDB,
# tantivy (words). The same 2,000 strings; 100 for the engines that read everything. Answers are compared at the end. CPU only.
# ilogs answers a string with more than 1,000,000 matches with "not answered" (events = -1), the suffix array over 20,000,000.
# SMALL=1: a small run on the test index, for checking.
#SBATCH -p P3
#SBATCH --gres=gpu:0
#SBATCH -c 128
#SBATCH -t 3:30:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH -o /data20/chandan.singh/fast-search/slurm_logs/%x-%j.out
set -uo pipefail
ROOT=/data20/chandan.singh/fast-search; FS=$HOME/misc/ilogs/research/search; PY=$ROOT/.venv/bin/python; PB=$ROOT/.venv_base/bin/python; X=$FS/ilogs_search/build_ba/ilogs_base
if [ "${SMALL:-0}" = 1 ]; then IDX=$SMALL_INDEX; PREP=$SMALL_PREP; W=$SMALL_W; R=$W/out; TH=16; else K=$ROOT/index/fsx_alog_f3; W=/scratch/$USER/fast-search/base; R=$FS/results/agent/base; TH=128; fi
mkdir -p "$W" "$R" "$W/lines"; [ "${SMALL:-0}" = 1 ] || trap 'rm -rf "$W"' EXIT
if [ "${SMALL:-0}" != 1 ]; then cp -r "$K/prep" "$K/index_f3_1" "$W/"; sed -i "s#$K/prep#$W/prep#g" "$W/index_f3_1/parts.txt"; IDX=$W/index_f3_1; PREP=$W/prep; fi
$PY "$FS/scripts/bench_base.py" queries "$W"; echo "ready $(hostname -s) $(TZ=America/New_York date)"
BIND="numactl --interleave=all"
OMP_WAIT_POLICY=active ILOGS_BUILD=build_q1 numactl --cpunodebind=0 --membind=0 $PY "$FS/scripts/bench_base.py" ilogs "$IDX" "$W" "$R/fsx.json"
$BIND "$X" trigram "$IDX" $TH "$W/q.bin" "$R/trigram.jsonl" | tee "$R/trigram.build.json"
$BIND "$X" scan "$IDX" $TH "$W/q.bin" "$R/scan.jsonl" 100 | tee "$R/scan.build.json"
$BIND "$X" sa "$IDX" $TH "$W/q.bin" "$R/sa.jsonl" | tee "$R/sa.build.json"
echo "own baselines done $(TZ=America/New_York date)"
$PY "$FS/scripts/bench_base.py" lines "$PREP" "$W/lines" 256; cat "$W"/lines/* > /dev/null
$PB "$FS/scripts/bench_base.py" rg "$W/lines" "$W" "$R/rg.json" 100
timeout 3600 $PB "$FS/scripts/bench_base.py" tantivy "$W/lines" "$W" "$R/tantivy.json" "$W/tantivy" || echo "tantivy failed or passed 1 h"
rm -rf "$W/tantivy"; timeout 2400 $PB "$FS/scripts/bench_base.py" duckdb "$W/lines" "$W" "$R/duckdb.json" 100 || echo "duckdb failed or passed 40 min"
$PY - "$R" <<'PYEOF'
import json, os, sys
R = sys.argv[1]; f = json.load(open(R + "/fsx.json"))["rows"]
for e in ("trigram", "scan", "sa", "rg", "duckdb", "tantivy"):
    p = f"{R}/{e}.jsonl" if os.path.exists(f"{R}/{e}.jsonl") else f"{R}/{e}.json"
    if not os.path.exists(p): continue
    r = [json.loads(l) for l in open(p)] if p.endswith("l") else json.load(open(p))["rows"]
    c = [(a, b) for a, b in zip(f, r) if b["events"] is not None and b["events"] >= 0 and a["events"] >= 0]
    print("AGREE", e, "compared", len(c), "events differ", sum(a["events"] != b["events"] for a, b in c), "newest 10 differ", sum(a["top"] != b["top"] for a, b in c if "top" in b))
PYEOF
$PY -c "import json,sys; json.dump([x[\"set\"] for x in json.load(open(sys.argv[1]))], open(sys.argv[2], \"w\"))" "$W/q.json" "$R/sets.json"
echo "all done $(TZ=America/New_York date)"
