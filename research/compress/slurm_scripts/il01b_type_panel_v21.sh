#!/bin/bash
# v21 candidate arm of the DEV type panel with a same-job ilogs-gpu-v20.2 control (results <type>_v21.json). Uses
# ilogs-gpu-v21-cand-s30000 when its integer model exists at job start, else ilogs-gpu-v21-cand-s22500 (the file records which).
# Same submission as il01b_type_panel.sh, with TYPES.
set -eu
if [ -f /data20/chandan.singh/models/ilogs-int-v3-v6_13l/model.safetensors ]; then V21=ilogs-gpu-v21-cand-s30000; else V21=ilogs-gpu-v21-cand-s22500; fi
echo "v21 arm: $V21"
export ARMS="$V21 ilogs-gpu-v20.2" CLI_ARMS=0 TP_TAG=_v21
exec /data/chandan.singh/misc/ilogs/research/compress/slurm_scripts/il01b_type_panel.sh
