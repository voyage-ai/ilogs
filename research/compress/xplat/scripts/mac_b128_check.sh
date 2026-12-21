#!/bin/bash
# int-v3 block-scaled MLP activations (meta d_block = 128, d_ecap = 20; ilogs/finetune/intv3_ref.py IntV3.down_block) on the
# Mac: xplat/iv3.py down_block (torch, MPS) and the Metal kernels gu_silub / res_norm8b with the down GEMM in 128-term chunks
# (xplat/iv2_metal.py, compiled with DBLK only for such models). Run from ~/ilogs-xplat/ilogs:
#   bash xplat/scripts/mac_b128_check.sh 2>&1 | tee xplat/results/iv3/b128/mac_b128.log
# Expects (copy from Linux /data20/chandan.singh/models/tmp_intv3_check/):
#   $A/intv3/b128_smoke/model.safetensors          the untrained d_block smoke int model (sha256 a56c7d882fd5d339...)
#   $A/intv3/b128_smoke/b128_smoke_vector.json     its spec vector (short + long rows, layer-0 block exponents)
#   $A/intv3/v18wd_long/model.safetensors + int_v3_v18wd_long_test_vector.json   regression (no d_block: source as before)
# Each: iv3.py on MPS (prefill; b128_smoke also the layer-0 exponents), then Metal rows mode (check_rows: E=4 rows per slot,
# 2 slots, drafts) by default, with IV_GROUP=0 and IV_TGS=0; b128_smoke also IV_GEMV_MAX=0 (gemv8 off for every GEMM; the
# block-scaled down GEMM never uses gemv8: it always runs on the fp16 tiles with Kc = 128).
set -u
A=${A:-$HOME/ilogs-xplat}
P=${P:-../venv/bin/python}
pass=0; fail=0
run() {   # run <label> <ok marker> <cmd...>
    local label=$1 mark=$2; shift 2
    echo "== $label"
    local out; out=$("$@" 2>&1); echo "$out"
    if echo "$out" | grep -q "$mark"; then pass=$((pass + 1)); echo "-- PASS $label"; else fail=$((fail + 1)); echo "-- FAIL $label"; fi
}
git log -1 --oneline
for name in b128_smoke v18wd_long; do
    M=$A/intv3/$name/model.safetensors
    if [ $name = b128_smoke ]; then V=$A/intv3/$name/b128_smoke_vector.json; else V=$A/intv3/$name/int_v3_${name}_test_vector.json; fi
    if [ ! -f "$M" ] || [ ! -f "$V" ]; then
        echo "missing $M or $V"; fail=$((fail + 1)); continue
    fi
    shasum -a 256 "$M" | cut -c1-16
    run "$name iv3 mps prefill" IV3_VECTOR_OK $P xplat/iv3.py --model "$M" --vector "$V" --device mps
    envs=("" "IV_GROUP=0" "IV_TGS=0")
    [ $name = b128_smoke ] && envs+=("IV_GEMV_MAX=0")
    for X in "${envs[@]}"; do
        run "$name metal rows ${X:-default}" IV2_ROWS_OK env $X $P xplat/iv2_metal.py "$M" "$V" rows
    done
done
echo "mac_b128: $pass passed, $fail failed"
[ $fail = 0 ] && echo MAC_B128_ALL_OK || echo MAC_B128_FAIL
