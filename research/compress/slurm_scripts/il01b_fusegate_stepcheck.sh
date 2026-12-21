#!/bin/bash
# Step-level exactness of the fused gated step (data/benchmarks/gate_step_check.py): v17.4-s4k and v17.1q-s4k (corpus index).
cd /data/chandan.singh/misc/ilogs/research/compress
export GB_SEGMENT=4096
F="grep -v -e psm_ -e resource_tracker -e cache.rtype -e ^Traceback -e USDT -e UserWarning -e warn_once"
GB_VERSION=ilogs-gpu-v17.4-s4k /data/chandan.singh/misc/ilogs/.venv/bin/python data/benchmarks/gate_step_check.py rate_pairlogs ${MB:-4} ${EVERY:-37} 2>&1 | $F
GB_VERSION=ilogs-gpu-v17.1q-s4k /data/chandan.singh/misc/ilogs/.venv/bin/python data/benchmarks/gate_step_check.py rate_pairlogs ${MB:-4} ${EVERY:-37} 2>&1 | $F
