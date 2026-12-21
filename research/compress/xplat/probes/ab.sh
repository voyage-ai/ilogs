#!/bin/zsh
cd ~/ilogs-xplat/ilogs
export ILOGS_INT_MODEL=~/ilogs-xplat/models/ilogs-int-v1
../venv/bin/python xplat/bench_xplat.py run --machine mac --device mps --sets loghub-10k pairlogs-10k --S 1024 --tag $1 2>&1 | grep "S=1024"
