#!/usr/bin/env bash
# node.sh SEGMENT..: builds these segments one after the other on this node, /scratch/$USER/fast-search/tb/seg_K. MAX=bytes: a small try
set -uo pipefail
ROOT=/data20/chandan.singh/fast-search; H=$ROOT/exp/tb; PY=$ROOT/.venv/bin/python; B=/scratch/$USER/fast-search/${TB:-tb}; T=${THREADS:-112}
export PATH=$ROOT/bin:$PATH ILOGS_PCRE2=$ROOT/deps/pcre2/libpcre2-8.so.0 ILOGS_BUILD=build ILOGS_BIN=build ILOGS_HOME=$ROOT/ilogs_home ILOGS_PYTHON=$HOME/misc/ilogs/.venv/bin/python
mkdir -p "$B" "$H/out"; rsync -a "$H/code/" "$B/code/"; now() { TZ=America/New_York date +%T; }
echo "$(hostname -s) $(now) memory available $(free -g | awk 'NR==2{print $7}') GB, scratch free $(df -BG --output=avail /scratch | tail -1)"
for k in "$@"; do
    S=$B/seg_$k; [ -e "$S.ok" ] && { echo "segment $k is there"; continue; }; rm -rf "$S" "$S.chunks" "$S.prep"
    [ "$(df -BG --output=avail /scratch | tail -1 | tr -dc 0-9)" -gt "${NEED:-1000}" ] || { echo "too little disk for segment $k"; exit 1; }
    t=$(date +%s); if [ $k = 0 ]; then mkdir "$S.chunks"; cp $ROOT/data/alog/chunks/* "$S.chunks/"; else $PY $H/extract.py $k "$S.chunks" ${MAX:-} || exit 1; fi
    cat "$S.chunks"/* > /dev/null; echo "segment $k extracted in $(( $(date +%s) - t )) s $(now)"
    touch "$B/start_$k"
    ( cd "$B/code" && $PY - "$S" "$T" > "$H/out/${TB:-tb}_build_$k.log" 2>&1 <<'PY'
import glob, json, sys
sys.path[:0] = ["ilogs_search"]
from add import build
S, threads = sys.argv[1], int(sys.argv[2])
scores = [x.split()[0] for x in open("/data20/chandan.singh/fast-search/index/fsx_alog_f3/index_f3_1/scores.txt") if x.strip()]
parts, took = build(sorted(glob.glob(S + ".chunks/*.jsonl")), S, threads, scores=scores)
json.dump(took, open(S + ".fit.json", "w"))
PY
    ) || { echo "segment $k FAILED"; tail -5 "$H/out/${TB:-tb}_build_$k.log" | cut -c1-400; find /dev/shm -maxdepth 1 -user $USER -name "ilogs_da*" -newer "$B/start_$k" -delete; continue; }
    find /dev/shm -maxdepth 1 -user $USER -name "ilogs_da*" -newer "$B/start_$k" -delete
    $PY - "$S" $k "$H/out/${TB:-tb}_seg_$k.json" <<'PY'
import glob, json, os, sys
S, k, o = sys.argv[1:]; f = {os.path.basename(p): os.path.getsize(p) for p in glob.glob(S + "/*")}
st = json.load(open(S + ".chunks.json")) if k != "0" else json.load(open("/data/chandan.singh/misc/ilogs/research/search/results/agent/corpus.json"))
json.dump(dict(k=int(k), host=os.uname().nodename.split(".")[0], fit=json.load(open(S + ".fit.json")), files=f, size=sum(f.values()), bytes=st["bytes"], docs=st["docs"], sessions=st["sessions"], sources=st.get("sources") or {a: b["bytes"] for a, b in st["per_source"].items()}), open(o, "w"))
print("segment", k, "text %.1f GB events %.1f M index %.1f GB = %.2fx fit %.1f min" % (st["bytes"] / 1e9, st["docs"] / 1e6, sum(f.values()) / 1e9, sum(f.values()) / st["bytes"], json.load(open(S + ".fit.json"))["all"] / 60), flush=True)
PY
    rm -rf "$S.prep" "$S.plan"; touch "$S.ok"  # the raw text stays: ripgrep reads it later
done
echo "built $(now)"
