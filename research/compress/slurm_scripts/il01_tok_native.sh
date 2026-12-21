#!/bin/bash
# Native zip tokenizer A/B (2026-12-12): ilogs-gpu-v19.4 at 16K, 48/128/mk, same job, one GPU, ABAB order.
# Arms: base (v19.4: tok_seg + HF tokenizer); nat (ILOGS_TOK_NATIVE=1, ilogs/tok/native.py). First: build ilogs._tok in the
# snapshot, CPU microbenchmark + id equality on the six post-field 64 MB sets (tok_native_bench.py), prep profile digests
# (prep_prof.py), 2 MB sha checks; then 64 MB x2, 256 MB enwik9 x2.
# Usage: SNAP=<clean HEAD snapshot> sbatch ... il01_tok_native.sh
set -x
cd "$SNAP"
taskset -pc $$
PY=/data/chandan.singh/misc/ilogs/.venv/bin/python
$PY setup.py build_ext --inplace 2>&1 | tail -2
B="data/benchmarks/gb_archive_bench.py"
common="GB_VERSION=ilogs-gpu-v19.4 GB_SEGMENT=16384"
run() { env $common GB_TAG=$2 $3 $PY $B $1 $4 48/128/mk --no-base; }
$PY -c "from ilogs import fields_scan as f; f.warm()"
for s in t1_pairlogs t1_enwik8 rate_pairlogs rate_enwik8 heldout_agent heldout_syslog; do
  env $common $PY data/benchmarks/tok_native_bench.py bench $s 64 --reps 2
done
for s in rate_pairlogs rate_enwik8; do
  for a in 0 1; do env $common PREP_TAG=toknat-$a ILOGS_TOK_NATIVE=$a $PY data/benchmarks/prep_prof.py $s 64 --reps 2; done
done
for s in rate_pairlogs rate_enwik8; do
  run $s tn-base "" 2
  run $s tn-nat "ILOGS_TOK_NATIVE=1" 2
done
for r in 1 2; do
  for s in rate_pairlogs rate_enwik8; do
    run $s tn-base "" 64
    run $s tn-nat "ILOGS_TOK_NATIVE=1" 64
  done
done
for r in 1 2; do
  run gb_enwik9 tn-base "" 256
  run gb_enwik9 tn-nat "ILOGS_TOK_NATIVE=1" 256
done
