#!/usr/bin/env bash
# Round 7 syslog sources (data/agent_logs/results/syslog_candidates.md, approved by ilogs-main 2026-12-08), CPU only, one node:
#   1. regression: rebuild two existing sources (clp_spark_events, azure_sentinel_samples) with the changed build.py into a
#      scratch dir and compare (session_id, text sha1) with the stored shards (results/syslog_build/regression.json); stop on a change
#   2. build.py SRC (caps, strict eval filter: results/syslog_build/<src>.json), 3. prepare.py (full Qwen3, tokens/qwen3_min_tokonly)
#   4. mix v3 per-source budget for a 4B-token heal
# Submit from research/compress:  [SRC="cam_lds multisource_openstack" CHECK=0] sbatch slurm_scripts/il02_syslog_build.sbatch
#SBATCH --job-name=il02-syslog-build
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=96
#SBATCH --mem=400G
#SBATCH --time=04:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-41
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
set -euo pipefail
LC=/data/chandan.singh/misc/ilogs; PY=$LC/.venv/bin/python
export PYTHONPATH=$LC HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=
cd $LC; echo "start $(TZ=America/New_York date) on $(hostname)"
SRC=${SRC:-clp_openstack pkgforge_logs witfoo_syslog beats_fixtures}
if [ "${CHECK:-1}" = 1 ]; then
  CK=/data20/chandan.singh/tmp/build_check; rm -rf $CK; mkdir -p $CK
  ILOGS_BUILD_OUT=$CK $PY data/agent_logs/build.py clp_spark_events azure_sentinel_samples --procs 96
  for s in clp_spark_events azure_sentinel_samples; do
    $PY data/agent_logs/syslog_candidates.py --compare-build /data20/chandan.singh/data/agent_logs/sessions/$s $CK/$s | tee /dev/stderr | grep -q '"identical": true' \
      || { echo "REGRESSION: $s changed"; exit 1; }
  done
  rm -rf $CK; echo "regression ok $(TZ=America/New_York date)"
fi
$PY data/agent_logs/build.py $SRC --procs 96
echo "built $(TZ=America/New_York date)"
$PY -m ilogs.finetune.prepare --sources $SRC --procs 96 --keep-workers
echo "tokenized $(TZ=America/New_York date)"
$PY -m ilogs.finetune.mix --tokens 4e9 --version v3
echo "done $(TZ=America/New_York date)"
