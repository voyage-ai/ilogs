#!/usr/bin/env bash
# Agent logs, segments and alternatives searched side by side (build_r3) on six segments and on one index. The index of run_f1.sbatch plus events, sessions and the newest 10 events in every node of the common-string tree, built from scratch as
# six segments and as one index. The document of every row is kept in memory from the suffix array to the tree (FSX_DA_DIR). Heavy-string tree from 256,
# marks, zstd metadata. queries_tune.json, then queries_report.json; events on the strings of run_base.sbatch. CPU only.
#SBATCH -p P3
#SBATCH --gres=gpu:0
#SBATCH -c 128
#SBATCH -t 1:30:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH -o /data20/chandan.singh/fast-search/slurm_logs/%x-%j.out
set -euo pipefail
ROOT=/data20/chandan.singh/fast-search; FS=$HOME/misc/ilogs/research/search; PY=$ROOT/.venv/bin/python
D=$ROOT/data/alog; W=/scratch/$USER/fast-search/devpar; R=$FS/results/agent; B=build_f2; X=$FS/fsx/$B; P0=$ROOT/index/fsx_alog
export OMP_WAIT_POLICY=active FSX_SNIP_SCAN=4096 FSX_DA_DIR=/dev/shm
mkdir -p "$W" "$R/tune"; trap 'rm -rf "$W"; find /dev/shm -maxdepth 1 -user $USER -name "fsx_da*" -delete' EXIT
sec() { date +%s.%N; }
b() { local bd=$1 i=$2 q=$3 out=$4 m=$5; shift 5; echo "== $out $* $(TZ=America/New_York date +%T)"; env "$@" FSX_BUILD=$bd numactl --cpunodebind=0 --membind=0 $PY "$FS/scripts/bench_agent.py" --engine fsx \
    --index "$i" --queries "$D/$q.json" --mode $m --out "$R/$out.json" $([ $m = cold ] && echo --per 50); }
tables() { local I=$1 N=$2 n=$((128 / $2)) P=() s; local L; [ $N = 1 ] && L=("$I") || L=("$I"/shard_*)
    for s in "${L[@]}"; do ( set -e; export OMP_WAIT_POLICY=passive; FSX_Q8_T=4096 "$X/fsx_qtab" "$s" $n; "$X/fsx_anchor" "$s" $n 24 24; "$X/fsx_heavy" "$s" $n 256 4096 write | tail -n 1
        "$X/fsx_compact" "$s" $n 32; "$X/fsx_ztext" "$s" 9 4096 0 $n meta ) > "$W/t.$(basename $s).log" & P+=($!); done
    for s in "${P[@]}"; do wait $s; done; cat "$W"/t.*.log; rm "$W"/t.*.log; }
cp -r "$D/chunks" "$W/chunks"; echo "copied $(hostname -s) $(TZ=America/New_York date)"
for C in 6:8.6e9; do
    N=${C%:*}; T=par_$N; rm -rf "$W/fsx"; t0=$(sec)
    FSX_BUILD=$B $PY "$FS/scripts/fsx_build.py" --set alog --data_dir "$W/chunks" --work "$W/fsx" --builder v2 --backend cpu --threads 128 --concurrent $N \
        --chunk_bytes 2.5e8 --shard_bytes ${C#*:} --textref --mode 1 --sample 32 --arity 1 --tag _$T --fsx_build_dir $B > "$R/${T}_build.log"
    I=$W/fsx/index_$T; t1=$(sec); tables "$I" $N > "$R/${T}_tables.jsonl"; t2=$(sec)
    echo "{\"index_s\": $(echo "$t1-$t0"|bc), \"tables_s\": $(echo "$t2-$t1"|bc), \"segments\": $N}" | tee "$R/${T}_fit.json"
    rm -f "$FS/results/build/fsx_${T}_alog.json"
    # sizes as run_f2
    find "$I" -type f | xargs ls -l | awk '{n=split($9,a,"/"); s[a[n]]+=$5} END{for(k in s) print k,s[k]}' | sort > "$R/${T}_files.txt"
done
$PY "$FS/scripts/bench_base.py" queries "$W"; K=$ROOT/index/fsx_alog_f2; cp -r "$K/prep" "$W/prep1"; cp -r "$K/index_f2_1" "$W/one"; sed -i "s#$K/prep#$W/prep1#g" "$W/one/parts.txt"
export FSX_BUILD=build_r3; NB="numactl --cpunodebind=0 --membind=0"
for t in 1 2 6 6 1; do echo "six segments, $t threads"; FSX_SEG_THREADS=$t $NB $PY "$FS/scripts/bench_base.py" fsx "$I" "$W" "$R/base/par6_t$t.json" | cut -c1-110; done
echo "one index"; $NB $PY "$FS/scripts/bench_base.py" fsx "$W/one" "$W" "$R/base/par1.json" | cut -c1-110
echo "alternatives, one index"; $NB $PY "$FS/scripts/bench_alts.py" "$W/one" "$D/queries_grep.json" "$R/alts_one.json" 1 2 4 8
echo "alternatives, six segments"; $NB $PY "$FS/scripts/bench_alts.py" "$I" "$D/queries_grep.json" "$R/alts_six.json" 1 6 16
$PY - "$R/base" <<'PYEOF'
import json, sys
r = {f: json.load(open(f"{sys.argv[1]}/{f}.json"))["rows"] for f in ("par1", "par6_t1", "par6_t6")}; S = json.load(open(sys.argv[1] + "/sets.json")); q = lambda v, p: sorted(v)[int(p * len(v))] * 1e6
for f in r: v = [x["events_s"] for x, s in zip(r[f], S) if s == "agent searches"]; print(f, "agent searches: median %.1f p90 %.1f p99 %.1f us; answers differ from one index: %d" % (q(v, .5), q(v, .9), q(v, .99), sum((a["events"], a["top"]) != (b["events"], b["top"]) for a, b in zip(r[f], r["par1"]))))
PYEOF
echo "all done $(TZ=America/New_York date)"
