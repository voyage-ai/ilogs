#!/usr/bin/env bash
# GB archive of one H100 bench set (rate_pairlogs_64 / rate_enwik8_64, whole files, already minified) with a version's full archive
# config (vmask thresholds, marker, gains) on the res64 engine (main >= 140a8b2), for the Mac decoder. Env: VER, SEG (or empty), SET, OUT.
#SBATCH --job-name=il03-iv3-h100eval
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-8,voyage-gpu-41
#SBATCH --output=/data/chandan.singh/misc/ilogs/research/compress/slurm_scripts/slurm_logs/%x_%j.out
set -uo pipefail
LC=/data/chandan.singh/misc/ilogs; X=/data20/chandan.singh/worktrees/ilogs-xplat; O=/data20/chandan.singh/runs/iv3/h100eval
export PYTHONPATH=${SNAP:-$LC} TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton TORCHINDUCTOR_CACHE_DIR=/data20/chandan.singh/cache/inductor \
       HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false ILOGS_GAINS_DROP_PCT=100  # keep gains always, as the H100 bench (1 GB case)
cd $LC; echo "start $(TZ=America/New_York date) on $(hostname) main $(git -C $LC rev-parse --short HEAD) code ${SNAP:-live tree} VER=$VER SEG=$SEG SET=$SET"
[ -n "${SNAP:-}" ] || git -C $LC merge-base --is-ancestor 140a8b2 HEAD || { echo "main lacks the res64 fix"; exit 1; }  # SNAP: frozen code (main history was squashed 2026-12-13, so 140a8b2 is no longer an ancestor)
$LC/.venv/bin/python $X/xplat/iv2_make_gb.py --version $VER ${SEG:+--segment $SEG} --archive-config ${NOGAINS:+--no-gains} ${GFROM:+--gains-from $GFROM} --kb 0 --set $SET \
    $( [ -d /data20/chandan.singh/data/h100eval/$SET ] && echo --files /data20/chandan.singh/data/h100eval/$SET/*.txt || echo --mb ${MB:-64} ) --out $O/$OUT 2>&1 | grep -vE "Token indices|^\s*$|arn" | tail -${TAIL:-2}
echo "end $(TZ=America/New_York date)"
