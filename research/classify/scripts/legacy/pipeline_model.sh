#!/bin/bash
# Full Aug-Linear (n-gram dictionary) pipeline for one base model on the GPUs of the current allocation:
# base n-gram embeddings -> probes; fine-tune on each task's train split -> fine-tuned n-gram embeddings -> probes.
# Usage: pipeline_model.sh MODEL LR TASK [TASK...]
cd ~/misc/ilogs/research/classify
M=$1; LR=$2; shift 2
echo "### base embed $(TZ=America/New_York date)"; scripts/legacy/gpu_embed.sh $M $M - "$@"
echo "### base probes $(TZ=America/New_York date)"; scripts/legacy/gpu_probe.sh $M linear "" "$@"
echo "### finetune $(TZ=America/New_York date)"; scripts/legacy/gpu_finetune.sh $M "--bs 128 --static --compile --lr $LR" "$@"
echo "### ft embed $(TZ=America/New_York date)"; scripts/legacy/gpu_embed.sh $M $M-ft auto "$@"
echo "### ft probes $(TZ=America/New_York date)"; scripts/legacy/gpu_probe.sh $M-ft linear "" "$@"
echo "### end $(TZ=America/New_York date)"
