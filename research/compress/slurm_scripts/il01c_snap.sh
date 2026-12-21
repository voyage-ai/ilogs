#!/bin/bash
# Frozen code snapshot for the 01c validation runs (freeze: data/benchmarks/results/freeze/v19_9_manifest.json):
# ilogs/ exactly at the frozen commit (git archive, no working-tree edits), data/benchmarks/*.py from the live checkout
# (set definitions and the bench), everything else symlinked (results land in the shared bench.jsonl).
# Usage: slurm_scripts/il01c_snap.sh COMMIT NAME   -> prints the snapshot dir
set -e
REPO=/data/chandan.singh/misc/ilogs; C=$1; SNAP=/data20/chandan.singh/runs/ab_snap/${2}_$(date +%Y%m%d_%H%M%S)
mkdir -p $SNAP/data/benchmarks
git -C $REPO archive $C ilogs | tar -x -C $SNAP
for x in $REPO/* $REPO/.venv $REPO/.git; do n=$(basename $x); [ "$n" = ilogs ] || [ "$n" = data ] || ln -s $x $SNAP/$n; done
for x in $REPO/data/*; do n=$(basename $x); [ "$n" = benchmarks ] || ln -s $x $SNAP/data/$n; done
for x in $REPO/data/benchmarks/*; do n=$(basename $x); case $n in *.py) cp -p $x $SNAP/data/benchmarks/;; __pycache__) ;; *) ln -s $x $SNAP/data/benchmarks/$n;; esac; done
echo "ilogs at $C; data/benchmarks/*.py live at $(git -C $REPO rev-parse HEAD)" > $SNAP/SNAPSHOT
git -C $REPO status --short data/benchmarks/*.py >> $SNAP/SNAPSHOT
echo $SNAP
