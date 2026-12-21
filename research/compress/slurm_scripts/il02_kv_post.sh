#!/usr/bin/env bash
# KV-read cuts (data/benchmarks/kv_probes.py), after a heal: GB stream (splice_damage marker B, S 8K / 16K / 32K) and the int-v3 package
# (build, test vector cpu/cuda, IntV3Fast ring check, int eval; il02_v15g4_int.sbatch MODE=final), each on 1 GPU at P4.
#   MODEL=<merged> TAG=<tag> [INT=0] [S="4096 8192": the GB-stream lengths] bash slurm_scripts/il02_kv_post.sh
# The reference (v17w) gets the damage job only: MODEL=$R/v17w_heal/merged TAG=v17w INT=0 bash slurm_scripts/il02_kv_post.sh
set -euo pipefail
cd /data/chandan.singh/misc/ilogs/research/compress
MODEL=$MODEL NAME=$TAG MARKER=B EXTRA="--S ${S:-8192 16384 32768}" sbatch --parsable --time=00:45:00 --job-name=il02-kv-dmg-$TAG slurm_scripts/il02_v15_splice_damage.sbatch
[ "${INT:-1}" = 1 ] && MODE=final TAG=$TAG SRC=$MODEL NOTE="${NOTE:-$TAG: KV-read cut heal (kv_probes.py), windows $(/data/chandan.singh/misc/ilogs/.venv/bin/python -c "import json,sys; print(json.load(open(sys.argv[1]))['ilogs_windows'])" $MODEL/config.json)}" \
  sbatch --parsable --job-name=il02-kv-int-$TAG slurm_scripts/il02_v15g4_int.sbatch
true
