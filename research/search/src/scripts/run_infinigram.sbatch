#!/usr/bin/env bash
# infini-gram (the pip package 2.6.0 as it is: GPT-2 tokens, a suffix array over them, one shard) on 50 GB of agent logs: build from
# scratch, then the strings of the other baselines, bound to one socket. CPU only. SMALL=1: two chunks, to try it out.
#SBATCH -p P3
#SBATCH --gres=gpu:0
#SBATCH -c 128
#SBATCH --mem=700G
#SBATCH -t 6:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH -o /data20/chandan.singh/fast-search/slurm_logs/%x-%j.out
set -euo pipefail
ROOT=/data20/chandan.singh/fast-search; FS=$HOME/misc/ilogs/research/search; D=$ROOT/data/alog; PY=$ROOT/src/infini-gram/venv/bin/python
W=/scratch/$USER/fast-search/infinigram_$SLURM_JOB_ID; I=$W/index; R=$FS/results/agent; NQ=100; CPUS=$SLURM_CPUS_PER_TASK
if [ "${SMALL:-0}" = 1 ]; then R=$W/out; NQ=20; fi
export HF_HOME=/data20/chandan.singh/cache/hf HF_HUB_OFFLINE=1; mkdir -p "$W/chunks" "$W/tmp" "$I" "$R/base"; trap 'rm -rf "$W"' EXIT
if [ "${SMALL:-0}" = 1 ]; then cp $(ls "$D"/chunks/* | head -3) "$W/chunks/"; else cp "$D"/chunks/* "$W/chunks/"; fi
echo "copied $(hostname -s) $(TZ=America/New_York date)"; t0=$(date +%s)
$PY -m infini_gram.indexing --data_dir "$W/chunks" --temp_dir "$W/tmp" --save_dir "$I" --tokenizer gpt2 --cpus "$CPUS" --mem $((SLURM_MEM_PER_NODE / 1024 * 6 / 10)) \
    --ulimit "$(ulimit -Hn)" > "$R/infinigram_build.log" 2>&1 || { tail -c 1500 "$R/infinigram_build.log"; exit 1; }
echo "{\"infinigram_fit_s\": $(( $(date +%s) - t0 ))}" | tee "$R/infinigram_fit.json"; tr '\r' '\n' < "$R/infinigram_build.log" | grep -E "Took|Step" | tee "$W/log"; mv "$W/log" "$R/infinigram_build.log"
ls -l "$I"; rm -rf "$W/chunks" "$W/tmp"
B="numactl --cpunodebind=0 --membind=0"; [ "${SMALL:-0}" = 1 ] && B=""; $PY "$FS/scripts/bench_base.py" queries "$W"
for M in ram cold; do $B $PY "$FS/scripts/bench_agent.py" --engine infinigram --index "$I" --queries "$D/queries_report.json" --mode $M --out "$R/infinigram_$M.json" $([ $M = cold ] && echo --per 50); done
$B $PY "$FS/scripts/bench_base.py" infinigram "$I" "$W" "$R/base/infinigram.json" $NQ
echo "all done $(TZ=America/New_York date)"
