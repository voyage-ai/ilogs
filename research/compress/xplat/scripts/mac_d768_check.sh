#!/bin/bash
# Model shapes other than Qwen3-0.6B's on the Mac (hidden, query heads, KV heads, MLP width read from the weights; Metal
# libraries compiled per (KV heads, shape), xplat/iv2_metal.py lib). Run from ~/ilogs-xplat/ilogs:
#   bash xplat/scripts/mac_d768_check.sh 2>&1 | tee xplat/results/iv3/d768/mac_d768.log
# Models (each in $A/intv3/<name>/ with model.safetensors and its test vector):
#   synth-d768       hidden 768, 12 query heads, 6 KV heads, MLP 2304, 4 layers (windows 256, 0, 1024, 0): v18wc_long cut
#                    by xplat/probes/make_synth_d768.py; vector of the spec intv3_ref.py (H = 12, DM = 768) on CPU
#                    (copy of xplat/results/iv3/d768/int_v3_synth_d768_test_vector.json; model sha256 075008f6ee6c...)
#   mlp_smoke_h2048  hidden 1024, per-layer MLP 3072 / 2048 (two Metal libraries); optional (skipped when missing)
#   v18wc_long, v18wd_long  regressions (Qwen3-0.6B shape: the Metal source compiled as before)
# Each: iv3.py on MPS (torch port, prefill), then Metal rows mode (check_rows: E=4 rows per slot, 2 slots, drafts) by
# default and with IV_GROUP=0 (attn_s1 + attn_s2v) and IV_TGS=0; for synth-d768 also the other kernel families.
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
for name in synth-d768 mlp_smoke_h2048 v18wc_long v18wd_long; do
    M=$A/intv3/$name/model.safetensors
    V=$A/intv3/$name/int_v3_${name//-/_}_test_vector.json
    if [ ! -f "$M" ] || [ ! -f "$V" ]; then
        echo "missing $M or $V"
        [ $name = mlp_smoke_h2048 ] || fail=$((fail + 1))
        continue
    fi
    shasum -a 256 "$M" | cut -c1-16
    run "$name iv3 mps prefill" IV3_VECTOR_OK $P xplat/iv3.py --model "$M" --vector "$V" --device mps
    envs=("" "IV_GROUP=0" "IV_TGS=0")
    if [ $name = synth-d768 ]; then
        envs+=("IV_SPLIT_TG=1" "IV_SPLIT_MIN=256 IV_SPLIT_CHUNK=256" "IV_MMA=0" "IV_MMA=1" "IV_WS=1" "IV_GF32=1" "IV_SPARSE=0 IV_RSPARSE=0" "IV_GEMV_MAX=0")
    fi
    for X in "${envs[@]}"; do
        run "$name metal rows ${X:-default}" IV2_ROWS_OK env $X $P xplat/iv2_metal.py "$M" "$V" rows
    done
done
echo "mac_d768: $pass passed, $fail failed"
[ $fail = 0 ] && echo MAC_D768_ALL_OK || echo MAC_D768_FAIL
