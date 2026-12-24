#!/usr/bin/env bash
# Agent logs, speed first: the index of the ablations built from scratch as six segments and as one index: BWT as runs, raw text, anchor table
# (24-byte strings, windows of 24), heavy-string tree from 256 and short-string table from 4,096 occurrences, samples every 32 bytes with compact
# marks, zstd metadata. queries_tune.json, then queries_report.json; the previous version (index fsx_alog, code of report_ht) on the same node. CPU only.
#SBATCH -p P4
#SBATCH --gres=gpu:0
#SBATCH -c 128
#SBATCH -t 3:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH -o /data20/chandan.singh/fast-search/slurm_logs/%x-%j.out
set -euo pipefail
ROOT=/data20/chandan.singh/fast-search; FS=$HOME/misc/ilogs/research/search; PY=$ROOT/.venv/bin/python
D=$ROOT/data/alog; W=/scratch/$USER/fast-search/runf1; R=$FS/results/agent; B=build_f1; X=$FS/ilogs_search/$B; P0=$ROOT/index/fsx_alog
export OMP_WAIT_POLICY=active ILOGS_SNIP_SCAN=4096
mkdir -p "$W" "$R/tune"; trap 'rm -rf "$W"' EXIT
sec() { date +%s.%N; }
b() { local bd=$1 i=$2 q=$3 out=$4 m=$5; shift 5; echo "== $out $* $(TZ=America/New_York date +%T)"; env "$@" ILOGS_BUILD=$bd numactl --cpunodebind=0 --membind=0 $PY "$FS/scripts/bench_agent.py" --engine ilogs \
    --index "$i" --queries "$D/$q.json" --mode $m --out "$R/$out.json" $([ $m = cold ] && echo --per 50); }
tables() { local I=$1 N=$2 n=$((128 / $2)) P=() s; local L; [ $N = 1 ] && L=("$I") || L=("$I"/shard_*)
    for s in "${L[@]}"; do ( set -e; export OMP_WAIT_POLICY=passive; ILOGS_Q8_T=4096 "$X/ilogs_qtab" "$s" $n; "$X/ilogs_anchor" "$s" $n 24 24; "$X/ilogs_heavy" "$s" $n 256 4096 write | tail -n 1
        "$X/ilogs_compact" "$s" $n 32; "$X/ilogs_ztext" "$s" 9 4096 0 $n meta ) > "$W/t.$(basename $s).log" & P+=($!); done
    for s in "${P[@]}"; do wait $s; done; cat "$W"/t.*.log; rm "$W"/t.*.log; }
cp -r "$D/chunks" "$W/chunks"; echo "copied $(hostname -s) $(TZ=America/New_York date)"
for C in 6:8.6e9 1:6e10; do
    N=${C%:*}; T=f1_$N; rm -rf "$W/ilogs_search"; t0=$(sec)
    ILOGS_BUILD=$B $PY "$FS/scripts/build_text.py" --set alog --data_dir "$W/chunks" --work "$W/ilogs_search" --builder v2 --backend cpu --threads 128 --concurrent $N \
        --chunk_bytes 2.5e8 --shard_bytes ${C#*:} --textref --mode 1 --sample 32 --arity 1 --tag _$T --build_dir $B > "$R/${T}_build.log"
    I=$W/ilogs_search/index_$T; t1=$(sec); tables "$I" $N > "$R/${T}_tables.jsonl"; t2=$(sec)
    echo "{\"index_s\": $(echo "$t1-$t0"|bc), \"tables_s\": $(echo "$t2-$t1"|bc), \"segments\": $N}" | tee "$R/${T}_fit.json"
    rm -f "$FS/results/build/fsx_${T}_alog.json"
    find "$I" -type f | xargs ls -l | awk '{n=split($9,a,"/"); s[a[n]]+=$5} END{for(k in s) print k,s[k]}' | sort > "$R/${T}_files.txt"
    E="ILOGS_SEG_THREADS=$N"
    TEST_MMAP_ONLY=1 ILOGS_BUILD=$B env $E $PY "$FS/tests/test_text_index.py" "$I" 200 | tail -n 1
    b $B "$I" queries_tune tune/$T ram $E; b $B "$I" queries_report report_$T ram $E; b $B "$I" queries_report report_${T}_cold cold $E ILOGS_HT=2 ILOGS_WILLNEED=1
done
echo "--- throughput"; for h in interleave bind; do ILOGS_BUILD=$B numactl $([ $h = bind ] && echo --cpunodebind=0 --membind=0 || echo --interleave=all) $PY "$FS/scripts/bench_qps.py" "$I" "$D/queries_qps.json" "$R/f1_qps_$h.json" $([ $h = bind ] && echo 64 || echo 1 64 128); done
cp -r "$P0/index_alog" "$W/old"; find "$W/old" -name parts.txt -exec sed -i "s#$P0/prep#$W/ilogs_search/prep#g" {} +
b build_ht "$W/old" queries_report f1_old_same_node ram X=1; b $B "$I" queries_report f1_new_again ram X=1; b build_ht "$W/old" queries_report f1_old_same_node_again ram X=1
$PY - "$R" <<'PYEOF'
import json, sys
c = lambda f: [x["count"] for x in json.load(open(f"{sys.argv[1]}/{f}.json"))["rows"]]
a = c("report_ht")
for f in ("report_f1_1", "report_f1_6", "f1_old_same_node", "f1_new_again"): print("COUNTS", f, len(a), "differ", sum(x != y for x, y in zip(a, c(f))))
PYEOF
K2=$ROOT/index/fsx_alog_f1; mkdir -p "$K2"; cp -r "$W/ilogs_search/prep" "$I" "$K2/"; find "$K2" -name parts.txt -exec sed -i "s#$W/ilogs_search/prep#$K2/prep#g" {} +; touch "$K2/.done"
echo "all done $(TZ=America/New_York date)"
