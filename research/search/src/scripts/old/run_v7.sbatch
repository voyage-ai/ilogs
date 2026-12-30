#!/usr/bin/env bash
# Agent logs, v7 = the index of run_f3.sbatch with each record of newest events stored once, fields, word lists and classifier scores: time of the added build steps (text in memory),
# counts and events of the report, cold counts, and the query types named in ONLY. CPU only.
#SBATCH -p P3
#SBATCH --gres=gpu:0
#SBATCH -c 128
#SBATCH -t 2:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH -o /data20/chandan.singh/fast-search/slurm_logs/%x-%j.out
set -euo pipefail
ROOT=/data20/chandan.singh/fast-search; FS=$HOME/misc/ilogs/research/search; PY=$ROOT/.venv/bin/python; K=$ROOT/index/fsx_alog_f3; W=/scratch/$USER/fast-search/v7; R=$FS/results/agent; D=$ROOT/data/alog; B=build_g13
export PATH=$ROOT/bin:$PATH ILOGS_PCRE2=$ROOT/deps/pcre2/libpcre2-8.so.0 ILOGS_BUILD=$B OMP_WAIT_POLICY=active ILOGS_SNIP_SCAN=4096
mkdir -p "$W/code/ilogs_search" "$R/v7"; trap 'rm -rf "$W"' EXIT; cp -r "$FS/search.py" "$FS/scripts" "$W/code/"; cp -r "$FS/ilogs_search/$B" "$FS"/ilogs_search/*.py "$W/code/ilogs_search/"; C=$W/code; cp -r "$K/prep" "$K/index_f3_1" "$W/"; cp -r "$D/chunks" "$W/chunks"; I=$W/index_f3_1; sed -i "s#$K/prep#$W/prep#g" "$I/parts.txt"; echo "copied $(hostname -s) $(TZ=America/New_York date)"
find "$I" "$W/prep" -type f \( -path "*index_f3_1*" -o -name "*.text" \) -printf "%f %s\n" | awk '{split($1,a,"."); k=a[length(a)]=="text"?"text":$1; s[k]+=$2} END{for(k in s) print k,s[k]}' | sort > "$R/v7/files.txt"; cat "$R/v7/files.txt"
cat "$W"/prep/* "$I"/* > /dev/null; mkdir "$W/kept"; cp "$I"/words.bin "$I"/cols.* "$I"/scores.* "$W/kept/"; sec() { date +%s.%N; }
t0=$(sec); $PY "$C/ilogs_search/builders/fields.py" "$I" --procs 128 > /dev/null; t1=$(sec); numactl --interleave=all "$C/ilogs_search/$B/ilogs_words" "$I" 128; t2=$(sec); ILOGS_HOME=$ROOT/ilogs_home $HOME/misc/ilogs/.venv/bin/python "$C/ilogs_search/builders/scores.py" "$I" --procs 128 > /dev/null; t3=$(sec)
echo "{\"fields_s\": $(echo "$t1-$t0"|bc), \"words_s\": $(echo "$t2-$t1"|bc), \"scores_s\": $(echo "$t3-$t2"|bc)}" | tee "$R/v7/fit_added.json"; for f in words.bin cols.bin scores.bin; do cmp "$I/$f" "$W/kept/$f" && echo "$f same as kept"; done
if [ "${FIT:-0}" = 1 ]; then exit 0; fi  # only the build steps
b() { env "${@:3}" numactl --cpunodebind=0 --membind=0 $PY "$C/scripts/bench_agent.py" --engine ilogs --index "$I" --queries "$D/queries_report.json" --mode $1 --out "$R/v7/$2.json" $([ $1 = cold ] && echo --per 50) | tail -n 2; }
b ram report ILOGS_SEG_THREADS=1; b cold report_cold ILOGS_HT=2 ILOGS_WILLNEED=1 ILOGS_SEG_THREADS=1
$PY "$C/scripts/bench_base.py" queries "$W"; numactl --cpunodebind=0 --membind=0 $PY "$C/scripts/bench_base.py" ilogs "$I" "$W" "$R/v7/agents.json" | tail -n 1
ONLY=${ONLY:-typo} numactl --interleave=all $PY "$C/scripts/bench_types.py" "$I" "$D/queries_grep.json" "$R/types/types_part.json" 300
echo "all done $(TZ=America/New_York date)"
