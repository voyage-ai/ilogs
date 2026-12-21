#!/usr/bin/env bash
# CPU-only steps of the type panel (data/benchmarks/type_panel/): STEP=build (DEV panel), cand / leak_sessions / finalize (FINAL v1, per-session audited), leak (file-level fingerprints).
#   STEP=build [ARGS="--only json"] sbatch -c 16 slurm_scripts/il01b_type_panel_cpu.sbatch
#SBATCH --job-name=il01b-tpanel-cpu
#SBATCH --partition=P4
#SBATCH --qos=p4_qos
#SBATCH --nodes=1
#SBATCH --gres=gpu:0
#SBATCH --mem=200G
#SBATCH --time=04:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-5,voyage-gpu-6,voyage-gpu-8,voyage-gpu-11,voyage-gpu-34,voyage-gpu-41
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
set -euo pipefail
LC=/data/chandan.singh/misc/ilogs; PY=$LC/.venv/bin/python
export HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=
cd /tmp; echo "start $(TZ=America/New_York date) on $(hostname) cpus $(nproc) step $STEP"
case $STEP in
  build) $PY -I $LC/data/benchmarks/type_panel/build.py ${ARGS:-} ;;
  cand)  $PY -I $LC/data/benchmarks/final_eval_build.py cand ;;
  finalize) $PY -I $LC/data/benchmarks/final_eval_build.py finalize ;;
  leak_sessions) cd $LC; PYTHONPATH=$LC $PY data/benchmarks/type_panel/leak.py --procs $(nproc) --final-sessions ;;
  final_xz) cd $LC; PYTHONPATH=$LC $PY data/benchmarks/type_panel/final_look.py xz ;;
  leak)  cd $LC; PYTHONPATH=$LC $PY data/benchmarks/type_panel/leak.py --procs $(nproc) ${ARGS:-} ;;
esac
echo "end $(TZ=America/New_York date)"
