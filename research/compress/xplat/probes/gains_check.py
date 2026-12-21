"""Per-archive gains (v16, GB archive version 3) on the xplat side: the archive's gains blob decoded by gb_expand.gains_deserialize
equals ilogs/finetune/archive_gains.deserialize, and xplat's model with gb_expand.apply_gains gives the same per-position bounds
as the spec (intv3_ref.IntV3 + archive_gains.apply_ref) on a row of the archive's first input, both on the Linux CPU.

    PYTHONPATH=<xplat>:<main> <main>/.venv/bin/python xplat/probes/gains_check.py --blobs <archive dir> --int-model <model.safetensors> --T 512
"""
import argparse, json, os, sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blobs", required=True); ap.add_argument("--int-model", required=True)
    ap.add_argument("--T", type=int, default=512); ap.add_argument("--tokenizer", default="/data20/chandan.singh/runs/lp03_ft/v19l14_8k_heal/merged/tokenizer.json")
    a = ap.parse_args()
    import gb_expand, iv3
    from ilogs import dedup as D
    from ilogs.finetune import archive_gains as AG, intv3_ref as R
    idx = json.load(open(os.path.join(a.blobs, "index.json")))
    blob = open(os.path.join(a.blobs, idx["gb"]), "rb").read()
    gb = gb_expand.parse_gb(blob, D, 151669)
    assert gb["gains"], "archive has no gains"
    # the H100 decoder's own parse of the gains blob
    pos = 14
    fl = blob[13]
    if fl & 1:
        L, pos = gb_expand._varint(blob, pos); pos += L
    if fl & 2:
        _, pos = gb_expand._varint(blob, pos)
    L, pos = gb_expand._varint(blob, pos)
    ref = {n: v for n, v in AG.deserialize(bytes(blob[pos:pos + L])).items() if np.any(v)}
    same = sorted(ref) == sorted(gb["gains"]) and all(np.array_equal(ref[n], gb["gains"][n]) for n in ref)
    print("gains tensors", len(ref), "deserialize equal:", same, "max |delta|", max(int(np.abs(v).max()) for v in ref.values()), flush=True)
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tokenizer)
    text = open(os.path.join("/data20/chandan.singh/data/h100eval", idx["set"], idx["files"][0]["name"]), "rb").read().decode("utf-8", "replace")
    ids = [int(idx["start"])] + tok.encode(text).ids[:a.T - 1]
    row = torch.tensor([ids])
    nxt = torch.roll(row, -1, 1).reshape(-1)
    # spec with gains
    ms = R.IntV3(a.int_model, "cpu")
    AG.apply_ref(ms, ref)
    xs = ms.forward(row, [])
    lg = ms.logits(xs.reshape(-1, xs.shape[-1]))
    lo_s, hi_s = ms.bounds(lg, nxt)
    # xplat with gains (gb_expand.apply_gains), and without (to show the gains matter)
    mx = iv3.IntV3M(a.int_model, "cpu")
    c = mx.new_cache(1, len(ids))
    lgx = mx.logits(mx.forward(row, c, 0).reshape(-1, mx.dm))
    lo0, hi0 = mx.bounds(lgx, nxt)
    gb_expand.apply_gains(mx, gb["gains"])
    c = mx.new_cache(1, len(ids))
    lgx = mx.logits(mx.forward(row, c, 0).reshape(-1, mx.dm))
    lo_x, hi_x = mx.bounds(lgx, nxt)
    eq = bool(torch.equal(lo_s.cpu(), lo_x.cpu()) and torch.equal(hi_s.cpu(), hi_x.cpu()))
    diff0 = int(((lo0.cpu() != lo_s.cpu()) | (hi0.cpu() != hi_s.cpu())).sum())
    print(f"T={len(ids)}: xplat+gains bounds == spec+gains: {eq}; positions where no-gains bounds differ: {diff0}", flush=True)
    print("GAINS_CHECK_OK" if same and eq else "GAINS_CHECK_FAIL")


if __name__ == "__main__":
    main()
