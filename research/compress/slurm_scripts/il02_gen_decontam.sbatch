#!/usr/bin/env bash
# il02-gen-decontam (CPU only, 2026-12-13): mix v7 decontamination dry run, data/agent_logs/decontam_v7.py targets + scan.
# Submit: sbatch slurm_scripts/il02_gen_decontam.sbatch (one job, 88 CPUs = half a node)
# Mix v7 build (il02-v7data, 2026-12-13): CMDS="build prune verify" sbatch --job-name=il02-v7data-build slurm_scripts/il02_gen_decontam.sbatch
#SBATCH --job-name=il02-gen-leak-decontam
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=88
#SBATCH --mem=480G
#SBATCH --time=01:30:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-41,voyage-gpu-8
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
set -uo pipefail
LC=/data/chandan.singh/misc/ilogs; cd $LC; export PYTHONPATH=$LC TOKENIZERS_PARALLELISM=false HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1
echo "start $(TZ=America/New_York date) on $(hostname)"
for c in ${CMDS:-targets scan}; do $LC/.venv/bin/python data/agent_logs/decontam_v7.py $c --procs ${PROCS:-80} 2>&1 | grep -vE "Warn|warn"; done
echo "end $(TZ=America/New_York date)"
