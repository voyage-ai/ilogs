#!/usr/bin/env bash
# Report 02: ilogs v10 and infini-gram mini on 46 GB of agent logs (scripts/agent_corpus.py), built from scratch in this job on
# one CPU node and queried under the same conditions (both bound to one socket; scripts/bench_agent.py). Also counts the
# repetition of the corpus: BWT runs (ilogs_build2) and distinct 24-byte blocks (ilogs_kgram).
# Usage: sbatch -J ilal02-agent scripts/run_agent.sbatch     (SCALE=0.003 TAG=_smoke CPUS=16 bash ... for a small local run)
#SBATCH -p P4
#SBATCH --gres=gpu:0
#SBATCH -c 128
#SBATCH -t 3:50:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH -o /data20/chandan.singh/fast-search/slurm_logs/%x-%j.out
set -euo pipefail
SCALE=${SCALE:-1.0}; TAG=${TAG:-}; CPUS=${CPUS:-${SLURM_CPUS_PER_TASK:-128}}; NQ=${NQ:-500}
ROOT=/data20/chandan.singh/fast-search
FS=$HOME/misc/ilogs/research/search; R=$FS/results/agent$TAG
PY=$ROOT/.venv/bin/python; IGM=$ROOT/src/infini-gram-mini; B=build_al
D=$ROOT/data/alog$TAG
W=/scratch/$USER/fast-search/alog$TAG
BIND="numactl --cpunodebind=0 --membind=0"
export LD_LIBRARY_PATH=$ROOT/deps/gcc5/lib OMP_WAIT_POLICY=active CILK_NWORKERS=$CPUS
now() { date +%s.%N; }
mkdir -p "$W" "$R" "$D"; trap 'rm -rf "$W"' EXIT
echo "host $(hostname -s) $(TZ=America/New_York date)"
[ -f "$D/stats.json" ] || $PY "$FS/scripts/agent_corpus.py" --out "$D/chunks" --scale $SCALE --procs 32
cp "$D/stats.json" "$R/corpus.json"
[ -f "$D/queries.json" ] || $PY "$FS/scripts/agent_queries.py" --chunks "$D/chunks" --out "$D/queries.json" --n $NQ
cp -r "$D/chunks" "$W/chunks"
echo "corpus ready $(TZ=America/New_York date)"

t0=$(now)
ILOGS_BUILD=$B $PY "$FS/scripts/build_text.py" --set alog --data_dir "$W/chunks" --work "$W/ilogs_search" --builder v2 --backend cpu --threads $CPUS \
    --concurrent 1 --chunk_bytes 2.5e8 --shard_bytes 6e10 --textref --mode 1 --sample 32 --arity 16 --tag _alog$TAG --build_dir $B > "$R/fsx_build.log"
IDX=$W/ilogs_search/index_alog$TAG
ILOGS_Q8_T=256 "$FS/ilogs_search/$B/ilogs_qtab" "$IDX" $CPUS | tee "$R/qtab.json"
"$FS/ilogs_search/$B/ilogs_kgram" "$IDX" $CPUS 24 | tee "$R/kgram.json"
t1=$(now); echo "{\"fsx_fit_s\": $(echo "$t1 - $t0" | bc)}" | tee "$R/fsx_fit.json"
mv "$FS/results/build/fsx_alog${TAG}_alog.json" "$R/fsx_build.json"
echo "ilogs built $(TZ=America/New_York date)"
ILOGS_BUILD=$B TEST_MMAP_ONLY=1 ILOGS_SNIP_SCAN=4096 ILOGS_WILLNEED=1 $PY "$FS/tests/test_text_index.py" "$IDX" 200 | tail -n 1
q() { local e=$1 i=$2 m=$3; shift 3; $BIND env "$@" ILOGS_BUILD=$B ILOGS_SNIP_SCAN=4096 $PY "$FS/scripts/bench_agent.py" --engine $e --index "$i" --queries "$D/queries.json" --mode $m \
    --out "$R/${e}_$m.json" $([ $m = cold ] && echo --per 50); }
q ilogs "$IDX" ram ILOGS_WILLNEED=0
q ilogs "$IDX" cold ILOGS_WILLNEED=1
echo "ilogs queried $(TZ=America/New_York date)"
if [ "$SCALE" = 1.0 ]; then K=$ROOT/index/fsx_alog; mkdir -p "$K"; cp -r "$W/ilogs_search/prep" "$IDX" "$K/"; find "$K" -name parts.txt -exec sed -i "s#$W/ilogs_search/prep#$K/prep#g" {} +; touch "$K/.done"; fi

G=$W/igm; mkdir -p "$G"; t0=$(now)
timeout 5400 $PY "$IGM/src/indexing.py" --data_dir "$W/chunks" --save_dir "$G" --mem 300 --cpus $CPUS --ulimit "$(ulimit -Hn)" > "$R/igm_build.log" 2>&1 \
    || { echo "igm build failed or passed 90 min"; tail -3 "$R/igm_build.log" | cut -c1-300; exit 0; }
t1=$(now); echo "{\"igm_fit_s\": $(echo "$t1 - $t0" | bc)}" | tee "$R/igm_fit.json"
q igm "$G" ram X=1
q igm "$G" cold X=1
$PY - "$R" <<'PYEOF'
import json, sys
a, b = (json.load(open(f"{sys.argv[1]}/{e}_ram.json"))["rows"] for e in ("igm", "ilogs"))
bad = [(x["cls"], x["len"], x["count"], y["count"]) for x, y in zip(a, b) if x["count"] != y["count"]]
print("COUNTS compared", len(a), "differ", len(bad), bad[:10])
PYEOF
echo "all done $(TZ=America/New_York date)"
