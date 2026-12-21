"""ngram-mix (exact design, ilogs/engine/ngram_mix.py): fit the per-bucket weight table L16 on training / held-out dumps and score it.

Inputs: /data20/chandan.singh/runs/ngram_mix/<tag>.npz from ngram_mix_dump.py (y with markers, seg, f = hi - lo; approximate
cost: the true column's mixed width from f alone, within 1 count of the exact one) or ngram_mix2_dump.py (also lo and the packed
index x: the exact mixed bounds of ngram_mix.mixed_bounds_np). Drafts are ngram_mix.drafts_np over each segment's coded events
(markers dropped), exactly what the coder computes.
  fit:   .venv/bin/python data/benchmarks/ngram_mix_fit.py fit OUT_ID tag1 tag2 ...      -> results/ngram_mix/table_<OUT_ID>.json
  score: .venv/bin/python data/benchmarks/ngram_mix_fit.py score TABLE_ID tag ...        -> results/ngram_mix/score_<TABLE_ID>.json
  (TABLE_ID "oracle": per-tag in-sample best L per bucket, the sim's upper bound)
"""
import json, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ilogs.engine import ngram_mix as NM  # noqa: E402

RUN = Path("/data20/chandan.singh/runs/ngram_mix")
OUT = ROOT / "data/benchmarks/results/ngram_mix"
MARKER = 151669
LGRID = np.unique(np.r_[0, np.round(np.geomspace(16, 60000, 120)).astype(np.int64)])


def load(tag):
    z = np.load(RUN / f"{tag}.npz")
    info = json.loads(str(z["info"]))
    y, seg = z["y"].astype(np.int64), z["seg"].astype(np.int64)
    coded = y != MARKER
    yc, sc = y[coded], seg[coded]
    starts = np.flatnonzero(np.r_[True, sc[1:] != sc[:-1]])
    segs = np.split(yc, starts[1:])
    t = time.time()
    dr, oi, dist = NM.drafts_np(segs, info["segment"])
    P = int(info.get("P") or info.get("vocab_present") or 151936)
    d = dict(info=info, y=yc, dr=dr, oi=oi, dist=dist, Bq=NM.TOTAL - 2 * P, draft_s=time.time() - t)
    if "lo" in z.files:
        xm, xo = z["xmap"].astype(np.int64), z["xok"]
        di = np.clip(dr, 0, len(xm) - 1)
        d.update(lo=z["lo"].astype(np.int64)[coded], hi=z["hi"].astype(np.int64)[coded], x=z["x"].astype(np.int64)[coded],
                 dp=np.where((dr >= 0) & xo[di], xm[di], -1))
    else:
        d["f"] = z["f"].astype(np.int64)[coded]
    return d


def width(d, L):
    """mixed width of the true column per event under per-event L (0 = plain)"""
    hit = (d["dr"] == d["y"]) & (d["dr"] >= 0)
    if "lo" in d:
        lo, hi = NM.mixed_bounds_np(d["lo"], d["hi"], d["x"], d["dp"], L, d["Bq"])
        return hi - lo
    f, Bq = d["f"], d["Bq"]
    w = (f - 2) - (((f - 2) * L) >> 16) + 2
    return w + np.where(hit, (Bq * L) >> 16, 0)


def tables(d):
    """cost (bits) per bucket per grid L: [len(LGRID), NB], and the plain bits"""
    has = d["dr"] >= 0
    bk = np.where(has, NM.bucket_np(np.maximum(d["oi"], 0), d["dist"]), 0)
    base = 30 - np.log2(width(d, np.zeros(len(d["y"]), np.int64)).astype(np.float64))
    tab = np.zeros((len(LGRID), NM.NB))
    for li, L in enumerate(LGRID):
        c = 30 - np.log2(width(d, np.where(has, L, 0)).astype(np.float64))
        tab[li] = np.bincount(bk[has], weights=c[has], minlength=NM.NB)
    return tab, base.sum(), np.bincount(bk[has], minlength=NM.NB)


def main():
    mode, tid, tags = sys.argv[1], sys.argv[2], sys.argv[3:]
    OUT.mkdir(parents=True, exist_ok=True)
    if mode == "fit":
        tot, info = 0, {}
        for t in tags:
            d = load(t)
            tab, b0, cnt = tables(d)
            tot = tot + tab / b0  # each set weighted by its plain bits (relative saving)
            info[t] = dict(events=int(len(d["y"])), coverage=float((d["dr"] >= 0).mean()), hit=float(((d["dr"] == d["y"]) & (d["dr"] >= 0)).mean()))
            print(t, info[t], flush=True)
        L = LGRID[np.argmin(tot, 0)]
        res = dict(id=tid, tags=tags, lam16=[int(v) for v in L], buckets=dict(orders=NM.ORDERS, dcut=NM.DCUT), sets=info)
        json.dump(res, open(OUT / f"table_{tid}.json", "w"), indent=1)
        print("L16", L.tolist())
        return
    res = {}
    fn = OUT / f"score_{tid}.json"
    if fn.exists():
        res = json.load(open(fn))
    lam = None if tid == "oracle" else np.array(json.load(open(OUT / f"table_{tid}.json"))["lam16"], np.int64)
    for t in tags:
        d = load(t)
        tab, b0, cnt = tables(d)
        if lam is None:
            li = np.argmin(tab, 0)
        else:
            li = np.searchsorted(LGRID, lam)
            assert (LGRID[li] == lam).all()
        saved = tab[0] - tab[li, np.arange(NM.NB)]
        info = d["info"]
        model_b = b0 / 8
        hdr = info["archive_bytes"] - info.get("body_bytes", 0)
        new_arch = info["archive_bytes"] - saved.sum() / 8
        res[t] = dict(saved_pct_model_bits=round(100 * saved.sum() / b0, 3), ratio_gain_pct=round(100 * (info["archive_bytes"] / new_arch - 1), 3),
                      coverage=round(float((d["dr"] >= 0).mean()), 4), hit=round(float(((d["dr"] == d["y"]) & (d["dr"] >= 0)).mean()), 4),
                      per_bucket_pct=[round(100 * s / b0, 4) for s in saved], n=[int(c) for c in cnt],
                      exact="lo" in d, segment=info["segment"], model_bytes=round(model_b), hdr_bytes=hdr, draft_s=round(d["draft_s"], 2))
        print(t, {k: v for k, v in res[t].items() if k not in ("per_bucket_pct", "n")}, flush=True)
    json.dump(res, open(fn, "w"), indent=1)


if __name__ == "__main__":
    main()
