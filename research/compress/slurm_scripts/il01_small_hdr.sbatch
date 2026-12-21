#!/usr/bin/env bash
# il01-small-hdr (1 GPU, 2026-12-12): small-archive overhead probe, data/benchmarks/small_hdr_probe.py gpu (v19.7 archives of 1 / 10 / 64 MB,
# saved under /data20/chandan.singh/runs/small_hdr). SMALL_FMT=1: the compact archive format. Submit: [SMALL_FMT=1] sbatch slurm_scripts/il01_small_hdr.sbatch
#SBATCH --job-name=il01-small-hdr
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=01:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-41,voyage-gpu-8
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
set -uo pipefail
LC=/data/chandan.singh/misc/ilogs; PY=$LC/.venv/bin/python
export PYTHONPATH=$LC TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton/job_$SLURM_JOB_ID TORCHINDUCTOR_CACHE_DIR=/data20/chandan.singh/cache/inductor/job_$SLURM_JOB_ID \
       HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCHINDUCTOR_COMPILE_THREADS=1
cd $LC; echo "start $(TZ=America/New_York date) on $(hostname)"
# RUNS: "set:vsuper:reps[:vsuper_pairs[:fmt[:vfull_max_tokens[:compact_max_bytes[:prewarm]]]]] ..." (fmt default $SMALL_FMT; prewarm 0 = ILOGS_TOK_PREWARM=0) (one process each: fresh-process timing; the per-job Triton cache is warm after the first)
RUNS=${RUNS:-"pl1m_0:0:2 pl1m_1:0:1 pl1m_2:0:1 e81m_0:0:2 e81m_1:0:1 e81m_2:0:1 pl1m_0:151643:1 pl1m_1:151643:1 e81m_0:151643:1 e81m_1:151643:1 pl1m_0:65536:1 e81m_0:65536:1 pl10:0:2 e810:0:1 pl10:151643:1 e810:151643:1 pl64:0:1 e864:0:1"}
for r in $RUNS; do IFS=: read S VS REPS VP FM VF GT PW <<< "$r"
  echo "== $S vsuper=$VS reps=$REPS pairs=${VP:-0} fmt=${FM:-${SMALL_FMT:-0}} vfull=${VF:-} gate=${GT:-} prewarm=${PW:-1} $(TZ=America/New_York date +%T)"
  SMALL_FMT=${FM:-${SMALL_FMT:-0}} SMALL_VFULL=${VF:-} SMALL_GATE=${GT:-} ILOGS_TOK_PREWARM=${PW:-1} ILOGS_VSUPER=$VS ILOGS_VSUPER_PAIRS=${VP:-0} SMALL_REPS=$REPS $PY data/benchmarks/small_hdr_probe.py gpu $S 2>&1 | grep -vE "Token indices|Warning|warn|psm_|^Traceback|^\s" | cut -c1-300
done
echo "end $(TZ=America/New_York date)"
