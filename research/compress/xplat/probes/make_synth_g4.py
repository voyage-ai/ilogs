"""Synthetic per-layer KV-head int-v3 file (a test model for v15g4-style files, not a model that compresses well): the
int-v3 file --src with only key / value heads 0 .. hk - 1 kept in its global layers (window None): their rows of qkv.w /
qkv.m / qkv.sh, their rows of ev (and of meta stats v), and meta num_key_value_heads as the per-layer list that
ilogs/finetune/intv3_ref.py build writes when the heads are not uniform. Query head h of such a layer reads key head
h // (16 / hk).

    python xplat/probes/make_synth_g4.py --src <v15b model.safetensors> --out <dir>/model.safetensors [--hk 4]
"""
import argparse
import hashlib
import json
import os

from safetensors import safe_open
from safetensors.torch import save_file

H, HK, HD = 16, 8, 128


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hk", type=int, default=4)
    a = ap.parse_args()
    with safe_open(a.src, "pt") as f:
        meta = json.loads(f.metadata()["ilogs"])
        assert meta["format"] == "ilogs-int-v3" and "num_key_value_heads" not in meta and meta.get("q") == "r8"
        L = meta["layers"]
        w = meta.get("window") or None
        glob = [i for i in range(L) if not (w and i in w["windowed_layers"])]
        out = {k: f.get_tensor(k) for k in f.keys()}
    hks = [a.hk if i in glob else HK for i in range(L)]
    keep = list(range(H * HD)) + list(range(H * HD, (H + a.hk) * HD)) + list(range((H + HK) * HD, (H + HK + a.hk) * HD))
    for i in glob:
        p = f"l{i}."
        for n in ("qkv.w", "qkv.m", "qkv.sh"):
            assert out[p + n].shape[0] == (H + 2 * HK) * HD
            out[p + n] = out[p + n][keep].contiguous()
        assert out[p + "ev"].shape == (HK, HD)
        out[p + "ev"] = out[p + "ev"][:a.hk].contiguous()
        if meta.get("stats"):
            meta["stats"][i]["v"] = meta["stats"][i]["v"][:a.hk]
    meta["num_key_value_heads"] = hks
    meta["note"] = (f"SYNTHETIC test model (does not compress well): {os.path.abspath(a.src)} with key / value heads 0..{a.hk - 1} "
                    f"only in the global layers {glob} (xplat/probes/make_synth_g4.py)")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    save_file(out, a.out, metadata={"ilogs": json.dumps(meta)})
    h = hashlib.sha256()
    with open(a.out, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""):
            h.update(b)
    open(a.out + ".sha256", "w").write(h.hexdigest() + "  model.safetensors\n")
    print(json.dumps(dict(out=a.out, sha256=h.hexdigest(), global_layers=glob, num_key_value_heads=hks)))


if __name__ == "__main__":
    main()
