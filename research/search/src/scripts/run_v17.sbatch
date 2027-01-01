#!/usr/bin/env bash
# Agent logs, v17 against v16 on one node, CPU only. 1. Whole builds of 50 GB in turns (new, old, old, new): seconds of every step,
# CPU seconds, memory. 2. Two builds at a time, one per socket (segments.py), once for each version. 3. The times of all searches, each
# version on its own index, ROUNDS rounds (3) in turns, each in processes of its own; before every run the files are dropped from memory and read again into the memory of
# socket 0, so that both versions find them in the same place. 4. The same from a disk, with nothing in memory, and opening an index.
# INDEXES: a folder on the same disk with index_new and index_old of an earlier run: only the searches then, STEPS="memory disk".
# CODE: the folder src of v17, OLD_CODE: src of a checkout of v16, both compiled; RESULTS: where the numbers go. STEPS: some of "build sockets memory disk"
#SBATCH -p P4
#SBATCH --gres=gpu:0
#SBATCH -c 176
#SBATCH -t 4:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH -o /data20/chandan.singh/fast-search/slurm_logs/%x-%j.out
set -uo pipefail
umask 077
unset B ILOGS_EVENT_ARCHIVE ILOGS_MAPPED_EVENTS
ROOT=/data20/chandan.singh/fast-search
PY=$ROOT/.venv/bin/python
D=$ROOT/data/alog
W=/scratch/$USER/fast-search/v17_$SLURM_JOB_ID
R=${RESULTS:?}
STEPS=${STEPS:-build sockets memory disk}
INDEXES=${INDEXES:-}; T=${INDEXES:+_searches}
export PATH=$ROOT/bin:$PATH ILOGS_PCRE2=$ROOT/deps/pcre2/libpcre2-8.so.0 ILOGS_BUILD=build ILOGS_BIN=build
export ILOGS_HOME=$ROOT/ilogs_home ILOGS_PYTHON=$HOME/misc/ilogs/.venv/bin/python TMPDIR=$W/tmp
now() { TZ=America/New_York date +%T; }
load() {  # load WHAT: how many CPUs others use just before a measurement (nothing of this job runs then), into load.txt
    $PY - "$1" "$(now)" >> "$R/load$T.txt" <<'PYEOF'
import os, sys, time
def busy():
    v = [int(x) for x in open("/proc/stat").readline().split()[1:9]]
    return sum(v) - v[3] - v[4]
a, t = busy(), time.time(); time.sleep(3)
print(*sys.argv[1:], f"CPUs in use {(busy() - a) / os.sysconf('SC_CLK_TCK') / (time.time() - t):.1f} of {os.cpu_count()}, load {os.getloadavg()[0]:.1f}")
PYEOF
}
does() { [[ " $STEPS " == *" $1 "* ]]; }
mkdir -p "$W/chunks" "$W/tmp" "$R"
trap 'cd /; rm -rf "$W"; rm -f /dev/shm/ilogs_da*v17_${SLURM_JOB_ID}*' EXIT
trap 'exit 1' TERM
rm -f "$R/load$T.txt"
{ hostname -s; nproc; uptime; free -g | head -2; } | tee "$R/node$T.txt"
rsync -a --exclude .venv "${CODE:?}/" "$W/new/"
rsync -a --exclude .venv "${OLD_CODE:?}/" "$W/old/"
if [[ -n ${CHECK_MANIFESTS:-} ]]; then
  (cd "$W/new" && sha256sum --quiet -c "$CHECK_MANIFESTS/rc17.manifest") || exit 1
  (cd "$W/old" && sha256sum --quiet -c "$CHECK_MANIFESTS/pre16.manifest") || exit 1
fi
ln -sfn $ROOT/.venv "$W/new/.venv"; ln -sfn $ROOT/.venv "$W/old/.venv"
[ -n "$INDEXES" ] || ls $D/chunks/* | xargs -P 16 -I{} cp {} "$W/chunks/"
for v in ${INDEXES:+new old}; do cp -al "$INDEXES/index_$v" "$W/index_$v" || exit 1; done
for x in $([ -n "$INDEXES" ] && exit; does build && echo new1 old1 old2 new2 || echo new1 old1); do
    v=${x%?}
    cat "$W"/chunks/* > /dev/null
    rm -rf "$W/index_$v"
    load "build $x"
    echo "build $x $(now)"
    $PY "$W/new/scripts/build_watch.py" "$W/$v" "$W/chunks" "$W/index_$v" 128 "$R/build_$x.json" || exit 1
    rm -rf "$W/index_$v.prep"
    find "$W/index_$v" -type f -printf "%f %s\n" | sort > "$R/files_$v.txt"
done
if does sockets; then
    for v in new old; do
        for s in s1 s2; do echo "$s $W/chunks/*.jsonl"; done > "$W/list"
        cat "$W"/chunks/* > /dev/null
        load "sockets $v"; echo "sockets $v $(now)"; t=$(date +%s.%N)
        (cd "$W/$v"; $PY ilogs_search/builders/segments.py "$W/list" "$W/two" --scores "$(awk '{print $1}' $D/scores.txt | paste -sd,)" | tail -n 2 | cut -c1-200)
        $PY - "$W/two" "$R/sockets_$v.json" "$t" <<'PYEOF'
import json, sys, time
d, out, t = sys.argv[1:]
x = [json.load(open(f"{d}/s{i}.json")) for i in (1, 2)]
json.dump({"seconds_of_both": round(time.time() - float(t), 1), "builds": x}, open(out, "w"), indent=1)
print("both", round(time.time() - float(t)), "s; each", [(a["all"], a["cpu"]) for a in x])
PYEOF
        rm -rf "$W/two"
    done
fi
rm -rf "$W/chunks"; sync -f "$W"

drop() {
    $PY -c "
import glob, os
for f in glob.glob('$W/index_*/*'):
    d = os.open(f, os.O_RDONLY); os.posix_fadvise(d, 0, 0, os.POSIX_FADV_DONTNEED); os.close(d)"
}
place() {  # place VERSION: only the files of this index in memory, all on socket 0
    drop
    numactl --membind=0 cat "$W/index_$1"/* > /dev/null
}
bench() {  # bench VERSION MODE OUT [VAR=VALUE..]
    (cd "$W/$1"; env ILOGS_SEG_THREADS=1 "${@:4}" numactl --cpunodebind=0 --membind=0 $PY scripts/bench_agent.py --engine ilogs \
        --index "$W/index_$1" --queries "$D/queries_report.json" --mode $2 --out "$R/$3.json" $([ $2 = cold ] && echo --per 50) | tail -n 2)
}
turns() { [ $(($1 % 2)) = 1 ] && echo old new || echo new old; }
(cd "$W/new"; $PY scripts/bench_base.py queries "$W")
if does memory; then
    for k in $(seq ${ROUNDS:-3}); do
        for v in $(turns $k); do
            place $v
            load "round $k $v"
            echo "round $k $v $(now)"
            bench $v ram ${v}_report$k
            (cd "$W/$v"; numactl --cpunodebind=0 --membind=0 $PY scripts/bench_base.py ilogs "$W/index_$v" "$W" "$R/${v}_agents$k.json" | tail -n 1
            numactl --interleave=all $PY scripts/bench_types.py "$W/index_$v" "$D/queries_grep.json" "$R/${v}_types$k.json" 300 | tail -n 1 | cut -c1-200)
            echo "expressions $k $v: $(ILOGS_SEG_THREADS=1 numactl --cpunodebind=0 --membind=0 $PY $W/new/scripts/bench_rx.py $W/index_$v $W/$v $R/${v}_rx$k.json)"
        done
    done
fi
if does disk; then
    drop
    for k in 1 2; do for v in $(turns $k); do load "opening $k $v"; echo "opening $k $v: $($PY "$W/new/scripts/bench_open.py" "$W/$v" "$W/index_$v" "$R/${v}_open$k.json" 5)"; done; done
    for k in 1 2; do for v in $(turns $k); do load "cold $k $v"; bench $v cold ${v}_report_cold$k ILOGS_WILLNEED=1; done; done
    for k in 1 2; do load "cold kinds $k"; (cd "$W/new/scripts"; $PY bench_cold.py "$R/cold_kinds$k.json" 300 "$W/old" "$W/index_old" "$W/new" "$W/index_new"); done
fi
$PY - "$R" <<'PYEOF'
import json, os, sys
rows = lambda f: json.load(open(f"{sys.argv[1]}/{f}.json"))["rows"]
for f, k in (("report", "count"), ("agents", "events")):
    if os.path.exists(f"{sys.argv[1]}/new_{f}1.json"):
        a, b = [x[k] for x in rows(f"old_{f}1")], [x[k] for x in rows(f"new_{f}1")]
        print("same answers as v16:", f, sum(x == y for x, y in zip(a, b)), "of", len(a))
PYEOF
echo "all done $(now)"
