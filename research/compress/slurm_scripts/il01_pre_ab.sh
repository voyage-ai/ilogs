#!/bin/bash
# Preprocessing round 4 A/B (2026-12-12): ilogs-gpu-v19 at 16K segments, 64 MB per set, 48/128/mk, same job, one GPU.
# Arms: base (v19 fields auto+lnum2), ncol14 (+ numeric-column side stream, ilogs/archive/numcol.py, MIN_SIG 14), ncol10 (MIN_SIG 10).
# Usage: SNAP=<clean HEAD snapshot> sbatch ... slurm_scripts/il01_pre_ab.sh   (results land in $SNAP/data/benchmarks/results/v15_gb/bench.jsonl)
set -x
cd "$SNAP"
PY=/data/chandan.singh/misc/ilogs/.venv/bin/python
B="data/benchmarks/gb_archive_bench.py"
common="GB_VERSION=ilogs-gpu-v19 GB_SEGMENT=16384"
run() {  # set tag extra-env
    env $common GB_TAG=$2 $3 $PY $B $1 64 48/128/mk --no-base
}
for r in 1 2 3; do
    run heldout_syslog pre-base ""
    run heldout_syslog pre-ncol14 "GB_FIELDS=auto+lnum2+ncol ILOGS_NCOL_MIN_SIG=14"
    run heldout_syslog pre-ncol10 "GB_FIELDS=auto+lnum2+ncol ILOGS_NCOL_MIN_SIG=10"
done
for s in heldout_agent t1_pairlogs t1_enwik8 rate_pairlogs rate_enwik8; do
    run $s pre-base ""
    run $s pre-ncol14 "GB_FIELDS=auto+lnum2+ncol ILOGS_NCOL_MIN_SIG=14"
done
