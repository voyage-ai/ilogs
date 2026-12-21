#!/bin/bash
# Preprocessing round 4 A/B, part 2 (2026-12-12): dec10 (gb_fields hex literals of decimal digits as base-10 integers) alone and
# with ncol14, ilogs-gpu-v19 at 16K segments, 64 MB per set, 48/128/mk, same job, one GPU.
# Usage: SNAP=<clean HEAD snapshot> sbatch ... slurm_scripts/il01_pre_ab2.sh
set -x
cd "$SNAP"
PY=/data/chandan.singh/misc/ilogs/.venv/bin/python
B="data/benchmarks/gb_archive_bench.py"
common="GB_VERSION=ilogs-gpu-v19 GB_SEGMENT=16384"
run() { env $common GB_TAG=$2 $3 $PY $B $1 64 48/128/mk --no-base; }
for r in 1 2; do
    run heldout_syslog pre-base ""
    run heldout_syslog pre-dec10 "GB_FIELDS=auto+lnum2+dec10"
    run heldout_syslog pre-ncol14-dec10 "GB_FIELDS=auto+lnum2+ncol+dec10 ILOGS_NCOL_MIN_SIG=14"
done
run rate_pairlogs pre-base ""
run rate_pairlogs pre-ncol14-dec10 "GB_FIELDS=auto+lnum2+ncol+dec10 ILOGS_NCOL_MIN_SIG=14"
