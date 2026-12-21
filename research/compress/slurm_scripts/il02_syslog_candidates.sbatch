#!/usr/bin/env bash
# System-log candidate audit (data/agent_logs/syslog_candidates.py; results/syslog_candidates.md). CPU only, one array task
# per candidate: inventory (members, raw bytes, sha1), Qwen3 bytes per token on a 32 MB sample, overlap of the sample with
# the report 01 eval files and the frozen heldout_syslog documents. Audit only: nothing is added to the training mix.
# Submit from research/compress:  sbatch slurm_scripts/il02_syslog_candidates.sbatch ; then --merge
#SBATCH --job-name=il02-syslog-cand
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --array=0-10
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-41
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%A_%a.out
set -euo pipefail
LC=/data/chandan.singh/misc/ilogs; PY=$LC/.venv/bin/python
export PYTHONPATH=$LC HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=
SRC=(clp_openstack clp_mongodb clp_hadoop_part1 pkgforge_logs nasa_http clarknet_http beats_fixtures ctu_hornet65 witfoo_syslog zeek_iscx2017 security_small)
S=${SRC[$SLURM_ARRAY_TASK_ID]}
cd $LC; echo "start $S $(TZ=America/New_York date) on $(hostname)"
$PY -I data/agent_logs/syslog_candidates.py --source $S
echo "done $S $(TZ=America/New_York date)"
