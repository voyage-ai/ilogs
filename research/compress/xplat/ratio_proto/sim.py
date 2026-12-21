"""Ratio prototypes, pass 2: offline simulation on score.py's per-token dumps. Gains are relative to the plain-LM float code
length (lp1, T = 1); exact integer bits are reported for reference. All adaptive state resets at every segment (segments are
independent at decode). Prints one JSON row per set and idea."""
import sys, json, numpy as np
import os
OUT = os.environ.get("RP_DIR", "/data20/chandan.singh/runs/ratio_proto/full")
L2 = np.log(2)

def stretch(p): p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))

def bounds_of(d):
    sg = d["seg"]; c = np.flatnonzero(np.diff(sg)) + 1
    return list(zip(np.r_[0, c], np.r_[c, len(sg)]))

def apm_hit(d, seglen, ctxbits=2, rate=0.02, nb=33):
    """code flag h = (col == top1) with an APM on (stretch(p_top1) bucket, last ctxbits hit flags); hit: -log2 q,
    miss: -log2(1 - q) - log2(p_tok / (1 - p_top1)). Interpolated buckets, linear update (paq APM), reset per segment."""
    p1 = d["topp"][:, 0].astype(np.float64); hit = d["col"] == d["topc"][:, 0]
    lp = d["lp1"]; n = len(lp); cost = np.empty(n)
    s = (np.clip(stretch(p1), -8, 8) + 8) / 16 * (nb - 1)
    lo = np.floor(s).astype(int); fr = s - lo; hi = np.minimum(lo + 1, nb - 1)
    init = 1 / (1 + np.exp(-(np.arange(nb) / (nb - 1) * 16 - 8)))
    for st, en in bounds_of(d):
        T = np.tile(init, (1 << ctxbits, 1)); h = 0
        for i in range(st, en):
            c = h & ((1 << ctxbits) - 1)
            q = (1 - fr[i]) * T[c, lo[i]] + fr[i] * T[c, hi[i]]
            q = min(max(q, 1e-5), 1 - 1e-5)
            if hit[i]: cost[i] = -np.log2(q)
            else: cost[i] = -np.log2(1 - q) - (lp[i] / L2 - np.log2(max(1 - p1[i], 1e-12)))
            y = 1.0 if hit[i] else 0.0
            T[c, lo[i]] += rate * (1 - fr[i]) * (y - T[c, lo[i]]); T[c, hi[i]] += rate * fr[i] * (y - T[c, hi[i]])
            h = (h << 1) | int(hit[i])
    return cost

def cache_mix(d, seglen, w):
    """p' = (1 - w) p + w c(tok) / N, c = counts of events earlier in the segment (KT +0.5 over seen ids only, else 0)."""
    tok = d["tok"]; lp = d["lp1"]; n = len(lp); cost = np.empty(n)
    for st, en in bounds_of(d):
        cnt = {}; N = 0
        for i in range(st, en):
            c = cnt.get(int(tok[i]), 0)
            pc = c / N if N else 0.0
            cost[i] = -np.log2((1 - w) * np.exp(lp[i]) + w * pc)
            cnt[int(tok[i])] = c + 1; N += 1
    return cost

for name in sys.argv[1:] or ["code", "multiling", "enwik8", "pairlogs", "agent", "hdfs"]:
    d = dict(np.load(f"{OUT}/{name}.npz")); seg = int(d["seglen"]); nb = float(d["nbytes"])
    base = -d["lp1"].sum() / L2; exact = d["bits"].sum()
    row = {"set": name, "tokens": len(d["lp1"]), "segs": len(bounds_of(d)), "archive_ratio": round(nb / float(d["archive_bytes"]), 4),
           "lm_share": round(exact / 8 / float(d["archive_bytes"]), 4), "ratio_lm_only": round(nb * 8 / exact, 4), "float_vs_exact_pct": round((base / exact - 1) * 100, 3),
           "top1_hit": round(float((d["col"] == d["topc"][:, 0]).mean()), 4)}
    Ts = sorted(float(k[3:]) for k in d if k.startswith("lpT"))
    tb = {T: -d[f"lpT{T}"].sum() / L2 for T in Ts}; Tbest = min(tb, key=tb.get)
    row["temp_best"] = Tbest; row["temp_gain_pct"] = round((base - tb[Tbest] - 8) / base * 100, 3)
    for cb, r in ((0, 0.02), (2, 0.02), (2, 0.005)):
        c = apm_hit(d, seg, cb, r).sum(); row[f"apm_c{cb}_r{r}_gain_pct"] = round((base - c) / base * 100, 3)
    cg = {w: cache_mix(d, seg, w).sum() for w in (0.005, 0.01, 0.02, 0.05)}; wb = min(cg, key=cg.get)
    row["cache_w"] = wb; row["cache_gain_pct"] = round((base - cg[wb] - 8) / base * 100, 3)
    pos = np.concatenate([np.arange(e - a) for a, e in bounds_of(d)]); b = d["bits"]; mean = b.mean()
    for k in (64, 256, 1024):
        row[f"cold{k}_excess_pct"] = round(float((b[pos < k] - b[pos >= 2048].mean()).sum() / b.sum() * 100), 3)
    print(json.dumps(row), flush=True)
