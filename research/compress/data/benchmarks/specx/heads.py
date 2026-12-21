"""specx task 5: what a draft head adds where the CPU tree misses (CPU only, from the dumps of dump.py).

For agent and syslog: run the CPU tree (context-keyed, lag LAG, B = 8 rows, research/compress/ilogs_research/specx/sim.run_keyed) with a per-slot-step
log (coded index g at the step start, accepted a). A step "misses" when a < its limit (draft budget and next hole): the
token at coded g + a was not in the tree. On the misses inside the first 128 segments (the head dump's range):
  head   ilogs-draft-v15b-l2 (v15b trunk, float hidden; row p, depth j predicts y[p + j]): top-1 / top-4 recall of the
         missed token (depth 1: row m - 1), and of the next two tokens given the missed one (depth 2, 3: rows m - 1)
  model  the v18wd_long int model's own top-1 / top-4 at the missed token (what a head that copies the target would get)
  calib  head top-1 accuracy by its top-1 probability (bins), at misses
Also the same recalls over all coded positions. Writes data/benchmarks/results/specx/heads.json.
Run: .venv/bin/python -P data/benchmarks/specx/heads.py
"""
import json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from ilogs_research.specx import sim, data as D  # noqa: E402

B, LAG = 8, 4


def main():
    out = dict(doc=__doc__, B=B, lag=LAG, sets={})
    for name in ("agent", "syslog"):
        st = D.stream(name)
        y, seg = st["y"], st["seg"]
        data = sim.load(name)
        tok, holes, nexth, offs, K = data
        n = len(tok)
        lg, la = np.zeros(n, np.int64), np.full(n, -1, np.int64)
        r = sim.simulate_keyed(data, Bmax=B, lag=LAG, log=(lg, la))
        ns = r["slot_steps"]
        g, a = lg[:ns], la[:ns]
        # coded -> stream index
        c2s = np.flatnonzero(y != sim.MARKER)
        segc = seg[c2s]
        cap = B - 1 - holes[g]
        loc = g - offs[np.searchsorted(offs, g, side="right") - 1]
        lim = np.minimum(nexth[g] - 1 - loc, (offs[np.searchsorted(offs, g, side="right")] - offs[np.searchsorted(offs, g, side="right") - 1]) - 1 - loc)
        miss = a < np.minimum(cap, lim)
        mg = g[miss] + a[miss]  # coded index of the missed token
        hz = np.load(D.RUN / "head" / f"{name}.npz")
        ht, hc = hz["top"], hz["conf"].astype(np.float32)
        nh = ht.shape[1]  # head rows = stream positions of the first segments
        mz = np.load(D.RUN / "model" / f"{name}.npz")
        mt = mz["top"]
        ms = c2s[mg]
        ms = ms[(ms >= 1) & (ms + 3 < nh)]
        ms = ms[seg[ms - 1] == seg[ms + 2]]

        def rec(pos):
            res = {}
            p = pos - 1
            okm = (y[pos] != sim.MARKER) & (y[pos + 1] != sim.MARKER) & (y[pos + 2] != sim.MARKER)
            p, pos = p[okm], pos[okm]
            c1 = ht[0, p] == y[pos][:, None]
            c2 = ht[1, p] == y[pos + 1][:, None]
            c3 = ht[2, p] == y[pos + 2][:, None]
            res["n"] = int(len(pos))
            for k in (1, 2, 4):
                h1, h2, h3 = c1[:, :k].any(1), c2[:, :k].any(1), c3[:, :k].any(1)
                res[f"head_top{k}"] = [round(float(h1.mean()), 4), round(float((h1 & h2).mean()), 4), round(float((h1 & h2 & h3).mean()), 4)]
                mk = (mt[pos, :k] == y[pos][:, None]).any(1)
                res[f"model_top{k}"] = round(float(mk.mean()), 4)
            conf = hc[0, p]
            bins = [0, 0.2, 0.4, 0.6, 0.8, 0.9, 1.01]
            res["head_calib"] = [dict(lo=lo, hi=hi, share=round(float(((conf >= lo) & (conf < hi)).mean()), 4),
                                      acc=round(float(c1[(conf >= lo) & (conf < hi), 0].mean()), 4) if ((conf >= lo) & (conf < hi)).any() else None)
                                 for lo, hi in zip(bins[:-1], bins[1:])]
            return res
        allpos = np.flatnonzero(y[:nh - 3] != sim.MARKER)
        allpos = allpos[allpos >= 1]
        allpos = allpos[seg[allpos - 1] == seg[allpos + 2]]
        out["sets"][name] = dict(sim={k: v for k, v in r.items() if k != "acc_hist"}, miss_share=round(float(miss.mean()), 4),
                                 at_misses=rec(ms), all_positions=rec(allpos))
        print(name, json.dumps(out["sets"][name]["at_misses"]), flush=True)
    (ROOT / "data/benchmarks/results/specx").mkdir(parents=True, exist_ok=True)
    json.dump(out, open(ROOT / "data/benchmarks/results/specx/heads.json", "w"), indent=1)


if __name__ == "__main__":
    main()
