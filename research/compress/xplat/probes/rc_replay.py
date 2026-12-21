"""Range-decoder replay: one segment of a GB archive, fed a given list of exact (lo, hi) intervals (e.g. the CPU reference's
bounds of the true tokens) one at a time through the native decoder (ilogs/native/range.c), printing the float64 window
(width, position) and b* (iv2_unzip.bstar) after each. Run with each platform's native build to compare the arithmetic.

    python xplat/probes/rc_replay.py --native <dir> --blobs <GB archive dir> --seg 837 --bounds <pos_bounds cpu json> --n 23 --out <json>
"""
import argparse, json, os, sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--native", required=True); ap.add_argument("--blobs", required=True)
    ap.add_argument("--seg", type=int, required=True); ap.add_argument("--bounds", required=True)
    ap.add_argument("--n", type=int, default=23); ap.add_argument("--V", type=int, default=151669)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.path.insert(0, a.native)
    from ilogs import _native as N, dedup as D
    import gb_expand
    import iv2_unzip as U
    idx = json.load(open(os.path.join(a.blobs, "index.json")))
    gb = gb_expand.parse_gb(open(os.path.join(a.blobs, idx["gb"]), "rb").read(), D, a.V)
    cs = [U.parse(U.MAGIC + gb["fp"] + b, idx["segment"], D, dedup=False) for b in gb["bodies"]]
    segs = [s for c in cs for s in c["segs"]]
    n, data, pad = segs[a.seg]
    B = json.load(open(a.bounds))
    dec = N.decoder_new(data, pad)
    win = np.zeros((1, 2), dtype=np.float64)
    rows = []
    for p in range(a.n):
        N.decoders_window([dec], win)
        b = int(U.bstar(win)[0])
        lo, hi = B["lo"][p], B["hi"][p]
        rows.append(dict(p=p, w=float(win[0, 0]).hex(), pos=float(win[0, 1]).hex(), bstar=b, lo=lo, hi=hi, inside=lo <= b < hi))
        one = np.ones(1, dtype=np.int32)
        N.decoders_accept([dec], one, np.array([lo], dtype=np.int64), np.array([hi], dtype=np.int64))
        rows[-1]["accepted"] = int(one[0])
    json.dump(dict(seg=a.seg, n=n, platform=sys.platform, rows=rows), open(a.out, "w"), indent=0)
    for r in rows[-4:]:
        print(r)


if __name__ == "__main__":
    main()
