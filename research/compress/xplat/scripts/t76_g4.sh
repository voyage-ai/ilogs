#!/bin/bash
# t76: per-layer key / value heads (v15g4-style files) on the Mac. Run from ~/ilogs-xplat/ilogs:
#   bash xplat/scripts/t76_g4.sh 2>&1 | tee xplat/results/iv3/g4/t76_mac.log
# Checks the synthetic g4 model (v15b with KV heads 0..3 only in the global layers 1, 6, 8, 14; vector made by
# ilogs/finetune/intv3_ref.py on CPU) and v15b (uniform 8: must still pass) on
#   - iv3.py on MPS (the torch reference port, prefill)
#   - Metal rows mode (iv2_metal check_rows: E=4 rows per slot, 2 slots, drafts) under kernel variants that route the
#     attention through each kernel family: default (grouped attn_s1g/s2g + attn_rv), IV_GROUP=0 (attn_s1 + attn_s2v),
#     IV_SPLIT_TG=1 (single block attn_rv), IV_SPLIT_MIN=256 IV_SPLIT_CHUNK=256 (long split-K branch), IV_MMA=0
#     (attn_r / attn_s2), IV_MMA=1 (attn_s2m), IV_WS=1 (attn_rw / attn_s1w), IV_GF32=1, IV_SPARSE=0 IV_RSPARSE=0, IV_TGS=0.
# Override model paths with G4=... V15B=... (default ~/ilogs-xplat/intv3/<name>/model.safetensors).
set -u
PY=${PY:-../venv/bin/python}
G4=${G4:-$HOME/ilogs-xplat/intv3/synth-g4/model.safetensors}
V15B=${V15B:-$HOME/ilogs-xplat/intv3/v15b/model.safetensors}
G4V=xplat/results/iv3/g4/int_v3_synth_g4_test_vector.json
V15BV=xplat/results/iv3/g4/int_v3_v15b_test_vector.json
pass=0; fail=0
run() {   # run <label> <ok marker> <cmd...>
    local label=$1 mark=$2; shift 2
    echo "== $label"
    local out; out=$("$@" 2>&1); echo "$out"
    if echo "$out" | grep -q "$mark"; then pass=$((pass + 1)); echo "-- PASS $label"; else fail=$((fail + 1)); echo "-- FAIL $label"; fi
}
git log -1 --oneline
for name in g4 v15b; do
    if [ $name = g4 ]; then M=$G4; V=$G4V; else M=$V15B; V=$V15BV; fi
    [ -f "$M" ] || { echo "missing $M"; fail=$((fail + 1)); continue; }
    shasum -a 256 "$M" | cut -c1-16
    run "$name iv3 mps prefill" IV3_VECTOR_OK $PY xplat/iv3.py --model "$M" --vector "$V" --device mps
    for envs in "" "IV_GROUP=0" "IV_SPLIT_TG=1" "IV_SPLIT_MIN=256 IV_SPLIT_CHUNK=256" "IV_MMA=0" "IV_MMA=1" "IV_WS=1" "IV_GF32=1" \
                "IV_SPARSE=0 IV_RSPARSE=0" "IV_TGS=0"; do
        run "$name metal rows ${envs:-default}" IV2_ROWS_OK env $envs $PY xplat/iv2_metal.py "$M" "$V" rows
    done
done
echo "t76: $pass passed, $fail failed"
[ $fail = 0 ] && echo T76_ALL_OK || echo T76_FAIL
