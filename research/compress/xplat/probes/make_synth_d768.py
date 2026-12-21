"""Synthetic small-width int-v3 file (a test model for the engines' shape handling, not a model that compresses well):
layers --layers of the int-v3 file --src (Qwen3-0.6B shape: hidden 1024, 16 query heads, 8 KV heads, MLP 3072) cut to
hidden --dm (the first dm channels of the residual: head.w / Gf / G1 / G2 columns, o / down rows, qkv / gu columns),
--nh query heads (heads 0 .. nh - 1: qkv rows, o columns), --hk KV heads (heads 0 .. hk - 1: qkv rows, ev rows) and per
layer MLP width --ff (gate / up rows 0 .. f - 1, down columns). Query head h reads KV head h // (nh / hk), as in the
source when nh / hk = 2. Per-layer windows from the source layers (meta "windows"). Meta as ilogs/finetune/intv3_ref.py
build writes for non-default shapes (num_key_value_heads, intermediate as per-layer lists) plus hidden_size and
num_attention_heads.

The test vector is that of the spec, ilogs/finetune/intv3_ref.py (int64 / fp64 on CPU), run with its module constants
H, DM set to this shape (its forward reads hk per layer and the MLP width from the weights), on the tokens of --src-vector;
xplat/iv3.py --model <out> --vector <vector> checks the torch port against it.

    python xplat/probes/make_synth_d768.py --src <v18wc_long model.safetensors> --src-vector <its test vector> \\
        --out <dir>/model.safetensors [--layers 0,6,11,14 --dm 768 --nh 12 --hk 6 --ff 2304]
"""
import argparse
import hashlib
import json
import os
import time

import torch
from safetensors import safe_open
from safetensors.torch import save_file

H0, HK0, HD, DM0, FF0 = 16, 8, 128, 1024, 3072


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--src-vector", required=True, help="test vector of --src: its token rows are reused")
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", default="0,6,11,14", help="source layers (v18wc_long: windows 256, 0, 1024, 0)")
    ap.add_argument("--dm", type=int, default=768)
    ap.add_argument("--nh", type=int, default=12)
    ap.add_argument("--hk", type=int, default=6)
    ap.add_argument("--ff", default="2304", help="MLP width, or one per layer (comma separated)")
    a = ap.parse_args()
    sel = [int(v) for v in a.layers.split(",")]
    L = len(sel)
    ffs = [int(v) for v in a.ff.split(",")]
    ffs = ffs * L if len(ffs) == 1 else ffs
    assert len(ffs) == L and all(0 < f <= FF0 and f % 128 == 0 for f in ffs), ffs
    assert a.dm % 128 == 0 and a.dm <= DM0 and a.nh <= H0 and a.hk <= HK0 and a.nh % a.hk == 0 and (a.nh // a.hk) % 2 == 0
    with safe_open(a.src, "pt") as f:
        meta = json.loads(f.metadata()["ilogs"])
        assert meta["format"] == "ilogs-int-v3" and meta.get("q") == "r8" and "num_key_value_heads" not in meta
        assert meta.get("windows"), "per-layer windows expected (v18wc_long)"
        g = f.get_tensor
        dm = a.dm
        out = {k: g(k) for k in ("rope.cos", "rope.sin", "tab.exp_cdf", "tab.sig", "head.m", "head.q")}
        out["head.w"] = g("head.w")[:, :dm].contiguous()
        out["Gf"] = g("Gf")[:dm].contiguous()
        q = list(range(a.nh * HD))
        k = list(range(H0 * HD, (H0 + a.hk) * HD))
        v = list(range((H0 + HK0) * HD, (H0 + HK0 + a.hk) * HD))
        for i, j in enumerate(sel):
            s, p, ff = f"l{j}.", f"l{i}.", ffs[i]
            gu = list(range(ff)) + list(range(FF0, FF0 + ff))
            for n in ("Gq", "Gk", "qk", "static", "n1", "n2", "sa", "sd"):
                out[p + n] = g(s + n)
            out[p + "G1"], out[p + "G2"] = g(s + "G1")[:dm].contiguous(), g(s + "G2")[:dm].contiguous()
            out[p + "ev"] = g(s + "ev")[:a.hk].contiguous()
            out[p + "qkv.w"] = g(s + "qkv.w")[q + k + v, :dm].contiguous()
            out[p + "o.w"] = g(s + "o.w")[:dm, :a.nh * HD].contiguous()
            out[p + "gu.w"] = g(s + "gu.w")[gu, :dm].contiguous()
            out[p + "down.w"] = g(s + "down.w")[:dm, :ff].contiguous()
            for n, rows in (("qkv", q + k + v), ("o", list(range(dm))), ("gu", gu), ("down", list(range(dm)))):
                out[p + n + ".m"] = g(s + n + ".m")[rows].contiguous()
                out[p + n + ".sh"] = g(s + n + ".sh")[rows].contiguous()
    ws = [int(meta["windows"][j]) for j in sel]
    stats = meta.get("stats")
    if isinstance(stats, list):
        stats = [dict(st, v=st["v"][:a.hk]) if "v" in st else st for st in (stats[j] for j in sel)]
    sl2 = meta.get("static_log2")
    if isinstance(sl2, dict):
        sl2 = {n: [x[j] for j in sel] for n, x in sl2.items()}
    meta.update(layers=L, kept_layers=[meta["kept_layers"][j] for j in sel] if meta.get("kept_layers") else None, windows=ws,
                hidden_size=dm, num_attention_heads=a.nh, num_key_value_heads=[a.hk] * L, intermediate=ffs,
                stats=stats, static_log2=sl2,
                note=(f"SYNTHETIC test model (does not compress well): {os.path.abspath(a.src)} layers {sel} cut to hidden {dm}, "
                      f"{a.nh} query heads, {a.hk} KV heads, MLP {ffs} (xplat/probes/make_synth_d768.py)"))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    save_file(out, a.out, metadata={"ilogs": json.dumps(meta)})
    h = hashlib.sha256()
    with open(a.out, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""):
            h.update(b)
    open(a.out + ".sha256", "w").write(h.hexdigest() + "  model.safetensors\n")
    print(json.dumps(dict(out=a.out, sha256=h.hexdigest(), layers=sel, windows=ws, dm=dm, nh=a.nh, hk=a.hk, ff=ffs)), flush=True)

    # test vector: the spec with its shape constants set to this model's
    from ilogs.finetune import intv3_ref as R
    R.H, R.DM = a.nh, dm
    sv = json.load(open(a.src_vector))
    m = R.IntV3(a.out, "cpu")
    assert [p["hk"] for p in m.layers] == [a.hk] * L
    vec = dict(model=os.path.abspath(a.out), model_sha256=h.hexdigest(), format=meta["format"], model_note=meta["note"],
               vocab=meta["vocab"], vocab_rows=meta["vocab_rows"], q=meta["q"], layers=L, windows=ws, window_sinks=meta.get("window_sinks"),
               hidden_size=dm, num_attention_heads=a.nh, num_key_value_heads=[a.hk] * L, intermediate=ffs,
               SH=[int(p["SH"]) for p in m.layers],
               note=f"hashes as in {os.path.basename(a.src_vector)} (residual [rows, T, {dm}]); computed by ilogs/finetune/intv3_ref.py "
                    f"one_vector on CPU with H = {a.nh}, DM = {dm} (xplat/probes/make_synth_d768.py); tokens of {os.path.basename(a.src_vector)}")
    for name in ("short", "long"):
        t0 = time.time()
        vec[name] = dict(tokens=sv[name]["tokens"], cpu=R.one_vector(m, sv[name]["tokens"]))
        print(name, f"{time.time() - t0:.0f} s", vec[name]["cpu"]["logits"][:16], vec[name]["cpu"]["logits_row0_first8"], flush=True)
    vp = os.path.join(os.path.dirname(os.path.abspath(a.out)), "int_v3_synth_d768_test_vector.json")
    json.dump(vec, open(vp, "w"), indent=1)
    print("vector", vp)


if __name__ == "__main__":
    main()
