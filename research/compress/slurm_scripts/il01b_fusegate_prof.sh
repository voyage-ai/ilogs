#!/bin/bash
# Per-kernel unzip profile (gb_engine_prof, graph replays of chunks 4-6) of v17.4-s4k with the torch and the fused gated step, and
# the per-op launch profile of the fused step (gate_op_prof). rate_pairlogs 64 MB (op profile 16 MB), 4K segments.
cd /data/chandan.singh/misc/ilogs/research/compress
export GB_SEGMENT=4096
F="grep -v -e psm_ -e resource_tracker -e cache.rtype -e ^Traceback -e USDT -e UserWarning -e warn_once"
for A in 0 1; do
  ILOGS_FUSE_GATE=$A PROF_TAG=_fuse$A ILOGS_ENGINE_PROF=1 /data/chandan.singh/misc/ilogs/.venv/bin/python data/benchmarks/gb_engine_prof.py ilogs-gpu-v17.4-s4k rate_pairlogs 64 64/192/mk/g0 2>&1 | $F
done
ILOGS_FUSE_GATE=1 GB_TAG=_fused /data/chandan.singh/misc/ilogs/.venv/bin/python data/benchmarks/gate_op_prof.py ilogs-gpu-v17.4-s4k rate_pairlogs 16 2>&1 | $F
