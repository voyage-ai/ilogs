#!/usr/bin/env bash
# Agent logs, v14 against v13 on one node, CPU only. 1. Whole builds of 50 GB in turns (new, old, new, old): seconds of every step,
# CPU seconds, memory. 2. The times of all searches, each version on its own index, ROUNDS rounds in turns; before every run the
# files are dropped from memory and read again into the memory of socket 0, so that both versions find them in the same place.
# CODE: the folder src of v14, OLD_CODE: research/search of a checkout of v13 (commit 24678cf5), both compiled; RESULTS: where the numbers go.
#SBATCH -p P4
#SBATCH --gres=gpu:0
#SBATCH -c 128
#SBATCH -t 5:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH -o /data20/chandan.singh/fast-search/slurm_logs/%x-%j.out
set -uo pipefail
ROOT=/data20/chandan.singh/fast-search
PY=$ROOT/.venv/bin/python
D=$ROOT/data/alog
W=/scratch/$USER/fast-search/v14_$SLURM_JOB_ID
R=$RESULTS
export PATH=$ROOT/bin:$PATH ILOGS_PCRE2=$ROOT/deps/pcre2/libpcre2-8.so.0 ILOGS_BUILD=build ILOGS_BIN=build
export ILOGS_HOME=$ROOT/ilogs_home ILOGS_PYTHON=$HOME/misc/ilogs/.venv/bin/python TMPDIR=$W/tmp
now() { TZ=America/New_York date +%T; }
mkdir -p "$W/chunks" "$W/tmp" "$R"
trap 'cd /; rm -rf "$W"; rm -f /dev/shm/ilogs_da*v14_${SLURM_JOB_ID}*' EXIT
trap 'exit 1' TERM
hostname -s; uptime; free -g | head -2
rsync -a --exclude .venv "$CODE/" "$W/new/"
rsync -a --exclude .venv "$OLD_CODE/" "$W/old/"
ln -sfn $ROOT/.venv "$W/new/.venv"; ln -sfn $ROOT/.venv "$W/old/.venv"
ls $D/chunks/* | xargs -P 16 -I{} cp {} "$W/chunks/"
for x in "new 1" "old 1" "new 2" "old 2"; do
    set -- $x
    cat "$W"/chunks/* > /dev/null
    rm -rf "$W/index_$1"
    echo "build $x $(now)"
    $PY "$W/new/scripts/build_watch.py" "$W/$1" "$W/chunks" "$W/index_$1" 128 "$R/build_$1$2.json" || exit 1
    rm -rf "$W/index_$1.prep"
done
find "$W/index_new" -type f -printf "%f %s\n" | sort > "$R/files.txt"
rm -rf "$W/chunks"

place() {  # place VERSION: only the files of this index in memory, all on socket 0
    $PY -c "
import glob, os
for f in glob.glob('$W/index_*/*'):
    d = os.open(f, os.O_RDONLY); os.posix_fadvise(d, 0, 0, os.POSIX_FADV_DONTNEED); os.close(d)"
    numactl --membind=0 cat "$W/index_$1"/* > /dev/null
}
bench() {  # bench VERSION MODE OUT [VAR=VALUE..]
    (cd "$W/$1"; env ILOGS_SEG_THREADS=1 "${@:4}" numactl --cpunodebind=0 --membind=0 $PY scripts/bench_agent.py --engine ilogs \
        --index "$W/index_$1" --queries "$D/queries_report.json" --mode $2 --out "$R/$3.json" $([ $2 = cold ] && echo --per 50) | tail -n 2)
}
(cd "$W/new"; $PY scripts/bench_base.py queries "$W")
for k in $(seq ${ROUNDS:-3}); do
    for v in $([ $((k % 2)) = 1 ] && echo old new || echo new old); do
        place $v
        echo "round $k $v $(now)"
        bench $v ram ${v}_report$k
        (cd "$W/$v"; numactl --cpunodebind=0 --membind=0 $PY scripts/bench_base.py ilogs "$W/index_$v" "$W" "$R/${v}_agents$k.json" | tail -n 1
        numactl --interleave=all $PY scripts/bench_types.py "$W/index_$v" "$D/queries_grep.json" "$R/${v}_types$k.json" 300 | tail -n 1 | cut -c1-200)
    done
done
for k in 1 2 3; do for v in $([ $((k % 2)) = 1 ] && echo old new || echo new old); do place $v; echo "expressions $k $v: $(ILOGS_SEG_THREADS=1 numactl --cpunodebind=0 --membind=0 $PY $W/new/scripts/bench_rx.py $W/index_$v $W/$v $R/${v}_rx$k.json)"; done; done
# not with ILOGS_HT=2 as in the scripts of older versions: that turns listed.bin off
for v in old new; do bench $v cold ${v}_report_cold ILOGS_WILLNEED=1; done
(cd "$W/new/scripts"; $PY bench_cold.py "$R/cold_kinds.json" 300 "$W/old" "$W/index_old" "$W/new" "$W/index_new")
$PY - "$R" <<'PYEOF'
import json, sys
rows = lambda f: json.load(open(f"{sys.argv[1]}/{f}.json"))["rows"]
for f, k in (("report", "count"), ("agents", "events")):
    a, b = [x[k] for x in rows(f"old_{f}1")], [x[k] for x in rows(f"new_{f}1")]
    print("same answers as v13:", f, sum(x == y for x, y in zip(a, b)), "of", len(a))
PYEOF
echo "all done $(now)"
