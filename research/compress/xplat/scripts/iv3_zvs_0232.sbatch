#!/usr/bin/env bash
# H100 zip vs spec (gains applied to both) on the 13 segments of rate_pairlogs_64/0232.txt, v17.0-l14-s4k (Mac decode failed on that file)
#SBATCH --job-name=il03-zvs-0232
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-8,voyage-gpu-41
#SBATCH --output=/data/chandan.singh/misc/ilogs/research/compress/slurm_scripts/slurm_logs/%x_%j.out
set -uo pipefail
LC=/data/chandan.singh/misc/ilogs; X=/data20/chandan.singh/worktrees/ilogs-xplat; O=/data20/chandan.singh/runs/iv3
export PYTHONPATH=$LC TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton TORCHINDUCTOR_CACHE_DIR=/data20/chandan.singh/cache/inductor \
       HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false ILOGS_GAINS_DROP_PCT=100
cd $LC; echo "start $(TZ=America/New_York date) on $(hostname) main $(git -C $LC rev-parse --short HEAD)"
$LC/.venv/bin/python $X/xplat/probes/gb_zip_vs_spec_gains.py --version ilogs-gpu-v17.0-l14-s4k --archive-config --kb 0 \
    --files $(ls /data20/chandan.singh/data/h100eval/rate_pairlogs_64/*.txt) --archive $O/h100eval/v19l14_8k_s4k_rate_pairlogs_64/archive.ilgb \
    --gains-from $O/h100eval/v19l14_8k_s4k_rate_pairlogs_64/archive.ilgb --bounds --check-segs $(seq 3735 3747) --segs-out $O/faildump/segs_v19l14_pairlogs_orig.npz --out $O/faildump/zvs_v19l14_pairlogs_0232_origgains.json 2>&1 | grep -vE "Token indices|^\s*$|arn" | tail -40
echo "end $(TZ=America/New_York date)"
