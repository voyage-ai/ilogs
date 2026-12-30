#!/usr/bin/env bash
# Agent logs, v11: the whole index built from the log files as one segment by ilogs_search/builders/add.py (seconds of every step), its
# size per file, counts and events of the report, cold counts, and the times of all query types; then the same times of the
# index and code before (OLD, OLD_CODE) on this node. CODE: the folder with the code; KEEP: where the index goes; INDEX: an
# index that is there already, so only the times; TIMES=0: only the build. CPU only.
#SBATCH -p P4
#SBATCH --gres=gpu:0
#SBATCH -c 128
#SBATCH -t 5:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH -o /data20/chandan.singh/fast-search/slurm_logs/%x-%j.out
set -euo pipefail
ROOT=/data20/chandan.singh/fast-search
FS=$HOME/misc/ilogs/research/search
PY=$ROOT/.venv/bin/python
D=$ROOT/data/alog
W=/scratch/$USER/fast-search/v11_$SLURM_JOB_ID
R=${RESULTS:-$FS/results/agent}  # where the times go
export PATH=$ROOT/bin:$PATH ILOGS_PCRE2=$ROOT/deps/pcre2/libpcre2-8.so.0 ILOGS_BUILD=build ILOGS_BIN=build
export ILOGS_HOME=$ROOT/ilogs_home ILOGS_PYTHON=$HOME/misc/ilogs/.venv/bin/python
now() { TZ=America/New_York date +%T; }

mkdir -p "$W" "$R/v11"
trap 'rm -rf "$W"; find /dev/shm -maxdepth 1 -user $USER -name "ilogs_da*" -newer "$0" -delete' EXIT
# a snapshot of the code: edits during the run must not reach it
rsync -a --exclude 'ilogs_search/build_*' --exclude reports --exclude results --exclude data_root --exclude slurm_logs --exclude .venv "${CODE:-$FS}/" "$W/code/"
C=$W/code
I=$W/index
if [ -z "${INDEX:-}" ]; then
cp -r "$D/chunks" "$W/chunks"
cat "$W"/chunks/* > /dev/null
echo "copied $(hostname -s) $(now)"

cd "$C"
$PY - "$W" "$I" "$R/v11/fit.json" <<'PYEOF'
import glob, json, sys
sys.path[:0] = ["ilogs_search"]
from add import build
work, index, out = sys.argv[1:]
scores = [x.split()[0] for x in open("/data20/chandan.singh/fast-search/data/alog/scores.txt") if x.strip()]
parts, took = build(sorted(glob.glob(work + "/chunks/*.jsonl")), index, 128, scores=scores)
json.dump(took, open(out, "w"), indent=1)
print(took)
PYEOF
echo "built $(now)"
rm -rf "$W/chunks" "$I.prep"  # the index needs neither
find "$I" -type f -printf "%f %s\n" | sort > "$R/v11/files.txt"
cat "$R/v11/files.txt" "$I"/* > /dev/null
[ -z "${KEEP:-}" ] || cp -r "$I" "$KEEP"  # where the index stays
else
    cp -r "$INDEX" "$I"
fi
[ "${TIMES:-1}" = 1 ] || exit 0

times() {  # times INDEX CODE PREFIX: counts and events of the report, cold counts, all query types
    cd "$2"
    bench() {  # bench MODE OUT [VAR=VALUE..]
        env ILOGS_SEG_THREADS=1 "${@:4}" numactl --cpunodebind=0 --membind=0 $PY scripts/bench_agent.py --engine ilogs \
            --index "$3" --queries "$D/queries_report.json" --mode $1 --out "$R/v11/$2.json" $([ $1 = cold ] && echo --per 50) | tail -n 2
    }
    cat "$1"/* > /dev/null
    bench ram ${3}report "$1"
    bench cold ${3}report_cold "$1" ILOGS_HT=2 ILOGS_WILLNEED=1
    $PY scripts/bench_base.py queries "$W"
    numactl --cpunodebind=0 --membind=0 $PY scripts/bench_base.py ilogs "$1" "$W" "$R/v11/${3}agents.json" | tail -n 1
    numactl --interleave=all $PY scripts/bench_types.py "$1" "$D/queries_grep.json" "$R/v11/${3}types.json" 300
}
mkdir -p "$W/old"
cp -r "${OLD_CODE:-$FS}/scripts" "${OLD_CODE:-$FS}"/*.py "${OLD_CODE:-$FS}/ilogs_search" "$W/old/"
cp -r "${OLD:-$ROOT/index/fsx_alog_f3/index_v10}" "$W/index_old"
times "$I" "$C" ""
echo "new timed $(now)"
times "$W/index_old" "$W/old" "v10_again_"
echo "old timed $(now)"
$PY - "$R" <<'PYEOF'
import json, sys
rows = lambda f: json.load(open(f"{sys.argv[1]}/{f}.json"))["rows"]
for f, k in (("report", "count"), ("agents", "events")):
    a, b = [x[k] for x in rows("v11/v10_again_" + f)], [x[k] for x in rows("v11/" + f)]
    print("same answers as v10:", f, sum(x == y for x, y in zip(a, b)), "of", len(a))
PYEOF
echo "all done $(now)"
