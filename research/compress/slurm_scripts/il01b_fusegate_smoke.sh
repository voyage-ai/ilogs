#!/bin/bash
# Fused gated step smoke test (ilogs/engine/gate_fused.py): deterministic drafts (no CPU drafter) torch vs fused on 8 MB, then with the
# CPU drafter, then v17.1q-s4k (corpus index). Print only (FG_NOSAVE=1).
cd /data/chandan.singh/misc/ilogs/research/compress
export GB_SEGMENT=4096 FG_NOSAVE=1
F="grep -v -e psm_ -e resource_tracker -e cache.rtype -e ^Traceback -e USDT"
ILOGS_CPU_DRAFT=0 GB_VERSION=ilogs-gpu-v17.4-s4k /data/chandan.singh/misc/ilogs/.venv/bin/python data/benchmarks/fuse_gate_ab.py rate_pairlogs 4 1 2>&1 | $F
GB_VERSION=ilogs-gpu-v17.4-s4k /data/chandan.singh/misc/ilogs/.venv/bin/python data/benchmarks/fuse_gate_ab.py rate_pairlogs 4 1 2>&1 | $F
ILOGS_CPU_DRAFT=0 GB_VERSION=ilogs-gpu-v17.1q-s4k /data/chandan.singh/misc/ilogs/.venv/bin/python data/benchmarks/fuse_gate_ab.py rate_pairlogs 4 1 2>&1 | $F
