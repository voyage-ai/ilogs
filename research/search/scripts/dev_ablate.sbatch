#!/usr/bin/env bash
# Agent logs, one node, one index at a time, one socket: where a count spends its time, and what each size cut costs. Every setting is run
# twice, in both orders, on queries_tune.json. Base: run-length index of run_small.sbatch (1,024 rows per block, samples every 32, tree from 256
# matches, raw text) with the sorted 24-byte table and its filter.
#SBATCH -p P4
#SBATCH --gres=gpu:0
#SBATCH -c 128
#SBATCH -t 2:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH -o /data20/chandan.singh/fast-search/slurm_logs/%x-%j.out
set -euo pipefail
ROOT=/data20/chandan.singh/fast-search; FS=$HOME/misc/ilogs/research/search; PY=$ROOT/.venv/bin/python
D=$ROOT/data/alog; W=/scratch/$USER/fast-search/ablate; R=$FS/results/agent/ablate; X=$FS/fsx/build_s5
export OMP_WAIT_POLICY=active FSX_SNIP_SCAN=4096
mkdir -p "$W" "$R"; trap 'rm -rf "$W"' EXIT
P=$ROOT/index
cp -r "$P/fsx_alog_rl/prep" "$P/fsx_alog_rl/index_rl1" "$W/"; cp -r "$P/fsx_alog/index_alog" "$W/wt16"; cp -r "$P/fsx_alog_s2/index_rl1/text.tc" "$W/text.tc"
sed -i "s#$P/fsx_alog_rl/prep#$W/prep#g" "$W/index_rl1/parts.txt"; sed -i "s#$P/fsx_alog/prep#$W/prep#g" "$W/wt16/parts.txt"
I=$W/index_rl1; echo "copied $(hostname -s) $(TZ=America/New_York date)"
cp "$I/kg.bin" "$W/kg3.bin"; "$X/fsx_kgram" "$I" 128 24 | cut -c1-200; cp "$I/ht.bin" "$W/ht256.bin"; mv "$W/text.tc" "$I/text.tc"
"$X/fsx_heavy" "$I" 128 1024 4096 write | tail -n 1 | cut -c1-120; mv "$I/ht.bin" "$W/ht1024.bin"; cp "$W/ht256.bin" "$I/ht.bin"
b() { local i=$1 n=$2; shift 2; env "$@" FSX_BUILD=build_s5 numactl --cpunodebind=0 --membind=0 $PY "$FS/scripts/bench_agent.py" --engine fsx --index "$i" --queries "$D/queries_tune.json" --mode ram --out "$R/$n.json" | sed "s/^/$n: /"; }
round() { # suffix; order of the settings
    for s in $2; do case $s in
        base) b "$I" base$1 FSX_RAW_TEXT=1;;
        nofilter) b "$I" nofilter$1 FSX_RAW_TEXT=1 FSX_KG_FILTER=0;;
        wt16) b "$W/wt16" wt16$1 FSX_RAW_TEXT=1;;
        coded) b "$I" coded$1 X=1;;
        ht1024) cp "$W/ht1024.bin" "$I/ht.bin"; b "$I" ht1024$1 FSX_RAW_TEXT=1; cp "$W/ht256.bin" "$I/ht.bin";;
    esac; done; }
round _a "base nofilter wt16 coded ht1024"; round _b "ht1024 coded wt16 nofilter base"
for t in raw coded; do echo "--- stages, $t text"; env $([ $t = raw ] && echo FSX_RAW_TEXT=1 || echo X=1) FSX_BUILD=build_pf numactl --cpunodebind=0 --membind=0 $PY "$FS/scripts/prof_agent.py" "$I" "$D/queries_tune.json" "$R/stages_$t.json"; done
echo "all done $(TZ=America/New_York date)"
