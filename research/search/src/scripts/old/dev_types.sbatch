#!/usr/bin/env bash
# Agent logs: fields of the events (ilogs_search/builders/fields.py) and the query types of search.py (filters, several strings, regular expressions, counts, groups) on the kept
# index fsx_alog_f3; regular expressions checked against ripgrep. CPU only.
#SBATCH -p P3
#SBATCH --gres=gpu:0
#SBATCH -c 128
#SBATCH -t 2:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH -o /data20/chandan.singh/fast-search/slurm_logs/%x-%j.out
set -euo pipefail
ROOT=/data20/chandan.singh/fast-search; FS=$HOME/misc/ilogs/research/search; PY=$ROOT/.venv/bin/python; K=$ROOT/index/fsx_alog_f3; W=/scratch/$USER/fast-search/types; R=$FS/results/agent/types; Q=$ROOT/data/alog/queries_grep.json
export PATH=$ROOT/bin:$PATH ILOGS_PCRE2=$ROOT/deps/pcre2/libpcre2-8.so.0 ILOGS_BUILD=${B:-build_g13} OMP_WAIT_POLICY=active
mkdir -p "$W/lines" "$R"; mkdir -p "$W/code/ilogs_search"; cp -r "$FS/search.py" "$FS/scripts" "$W/code/"; cp -r "$FS/ilogs_search/$ILOGS_BUILD" "$FS"/ilogs_search/*.py "$W/code/ilogs_search/"; C=$W/code  # a snapshot: edits during the run must not reach it
trap 'rm -rf "$W"' EXIT; cp -r "$K/prep" "$K/index_f3_1" "$W/"; I=$W/index_f3_1; sed -i "s#$K/prep#$W/prep#g" "$I/parts.txt"; echo "copied $(hostname -s) $(TZ=America/New_York date)"
if [ ! -s "$I/cols.bin" ]; then /usr/bin/time -f "fields %e s, %M KB" $PY "$C/ilogs_search/builders/fields.py" "$I" --procs 96 | tee "$R/fields.json"; for f in cols.bin cols.txt cols.vals cols.json sessions.json; do cp "$I/$f" "$K/index_f3_1/"; done; fi
if [ ! -s "$I/scores.bin" ]; then ILOGS_HOME=$ROOT/ilogs_home $HOME/misc/ilogs/.venv/bin/python "$FS/ilogs_search/builders/scores.py" "$I" --procs 120 | tee "$R/scores.json"; cp "$I/scores.bin" "$I/scores.txt" "$K/index_f3_1/"; fi
if [ ! -s "$I/words.bin" ]; then numactl --interleave=all "$C/ilogs_search/$ILOGS_BUILD/ilogs_words" "$I" 128 | tee "$R/words.json"; cp "$I/words.bin" "$K/index_f3_1/"; fi
numactl --interleave=all $PY "$C/scripts/bench_types.py" "$I" "$Q" "$R/types.json" 300
$PY "$C/scripts/eval_typed.py" "$I" 3000 | tee "$R/typed.txt"
numactl --interleave=all $PY "$C/scripts/eval_concept.py" "$I" "$R/concept.json"
$PY "$C/scripts/bench_base.py" lines "$W/prep" "$W/lines" 256; cat "$W"/lines/* > /dev/null
numactl --interleave=all $PY "$C/scripts/rx_check.py" "$I" "$W/lines" "$Q" "$R/regex_rg.json" 60
$PY "$C/scripts/rx_referee.py" "$W/lines" "$Q"
echo "all done $(TZ=America/New_York date)"
