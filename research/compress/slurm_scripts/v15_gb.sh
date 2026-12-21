#!/bin/bash
# GB archive vs per-input containers (data/benchmarks/gb_archive_bench.py): SET MB [m_far m_near ...] [--no-base]
cd /data/chandan.singh/misc/ilogs/research/compress
/data/chandan.singh/misc/ilogs/.venv/bin/python data/benchmarks/gb_archive_bench.py "$@"
