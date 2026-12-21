#!/usr/bin/env bash
# il02-gen-leak (CPU only, 2026-12-13): uncapped leak audit of the generalization panel (DEV data), data/benchmarks/gen_panel_leak_full.py.
# Submit: ARGS="scan --part I --nparts N --procs C" sbatch --cpus-per-task=C slurm_scripts/il02_gen_leak.sbatch
#   (probe: ARGS="time --source S --shards K --procs C"). At most one node per job.
#SBATCH --job-name=il02-gen-leak
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=01:30:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-41,voyage-gpu-8
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
set -uo pipefail
LC=/data/chandan.singh/misc/ilogs; cd $LC; export PYTHONPATH=$LC
echo "start $(TZ=America/New_York date) on $(hostname): $ARGS"
for a in "${ARGS}" ${ARGS2:+"$ARGS2"}; do $LC/.venv/bin/python data/benchmarks/gen_panel_leak_full.py $a 2>&1 | grep -vE "Warn|warn"; done
echo "end $(TZ=America/New_York date)"
