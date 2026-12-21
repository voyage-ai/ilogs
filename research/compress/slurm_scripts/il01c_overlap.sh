#!/bin/bash
# 01c overlap checks (CPU only): blind fresh cohort vs mix v4/v5 training sources, then the real 1 GB Loghub archive vs the
# system-log training sources (data/agent_logs/blind_overlap.py, data/loghub/overlap_check.py --sets gb/gb --tag gb).
cd /data/chandan.singh/misc/ilogs/research/compress
/data/chandan.singh/misc/ilogs/.venv/bin/python data/agent_logs/blind_overlap.py --procs 60
/data/chandan.singh/misc/ilogs/.venv/bin/python data/loghub/overlap_check.py --procs 60 --sets gb/gb --tag gb
