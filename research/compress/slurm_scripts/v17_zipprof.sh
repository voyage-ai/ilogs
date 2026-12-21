#!/bin/bash
# Zip stage profile (data/benchmarks/zip_profile.py): SET then sizes in MB
cd /data/chandan.singh/misc/ilogs/research/compress
/data/chandan.singh/misc/ilogs/.venv/bin/python data/benchmarks/zip_profile.py "$@"
