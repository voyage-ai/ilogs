"""Ratio prototypes: adaptive / per-archive / confidence-conditioned n-gram mixture weights, offline on score.py dumps.
Drafts are the released ilogs.engine.ngram_mix.drafts_np (8K segments over the coded events); the mixture is simulated in float:
p' = (1 - L) p + L [tok == draft] (the integer CDF does the same up to quantization). Gains vs the plain LM and vs table 1."""
import sys, os, json, numpy as np
sys.path.insert(0, "/data/chandan.singh/misc/ilogs")
from ilogs.engine import ngram_mix as NM
OUT = os.environ.get("RP_DIR", "/data20/chandan.singh/runs/ratio_proto/full")
GRID = np.concatenate([[0.0], np.geomspace(1 / 4096, 0.97, 63)])

def cost(p, hit, L): return -np.log2((1 - L) * p + L * hit)

def fit(p, hit, idx, nbk):
    """per-bucket best L on the grid (in-sample), bits"""
    Ls = np.zeros(nbk); tot = 0.0
    for b in range(nbk):
        m = idx == b
        if not m.any(): continue
        c = np.array([cost(p[m], hit[m], L).sum() for L in GRID]); Ls[b] = GRID[c.argmin()]; tot += c.min()
    return Ls, tot

for name in sys.argv[1:] or ["code", "multiling", "enwik8", "pairlogs", "agent", "hdfs"]:
    d = dict(np.load(f"{OUT}/{name}.npz")); tok = d["tok"]; p = np.exp(d["lp1"])
    sg = d["seg"]; c = np.flatnonzero(np.diff(sg)) + 1; B = list(zip(np.r_[0, c], np.r_[c, len(sg)])); n = len(tok)
    segs = [tok[x:y] for x, y in B]
    dr, oi, dist = NM.drafts_np(segs, 8192)
    has = oi >= 0; hit = (dr == tok) & has
    bk = np.full(n, -1); bk[has] = NM.bucket_np(oi[has], dist[has])
    base = -np.log2(p).sum()
    L1 = np.zeros(n); L1[has] = np.asarray(NM.table(1), float)[bk[has]] / 65536
    t1 = cost(p, hit, L1).sum()
    row = {"set": name, "tokens": n, "draft_rate": round(float(has.mean()), 4), "draft_hit": round(float(hit.sum() / max(has.sum(), 1)), 4),
           "table1_gain_pct": round((base - t1) / base * 100, 3)}
    # per-archive refit of the 18 L (header: 18 x 2 bytes)
    _, tf = fit(p[has], hit[has], bk[has], NM.NB); tf += cost(p[~has], hit[~has], 0.0).sum() + 36 * 8
    row["refit18_vs_table1_pct"] = round((t1 - tf) / base * 100, 3)
    # confidence-conditioned: bucket x (draft == LM top1) x (p_top1 > 0.5), refit per archive (72 L, 144 header bytes)
    top = d["topc"][:, 0] == np.where(dr >= 0, np.where(dr >= 151936, 151669 + dr - 151936, dr), -1)
    conf = d["topp"][:, 0] > 0.5
    bc = bk * 4 + top * 2 + conf
    _, tc = fit(p[has], hit[has], bc[has], NM.NB * 4); tc += cost(p[~has], hit[~has], 0.0).sum() + 144 * 8
    row["conf72_vs_table1_pct"] = round((t1 - tc) / base * 100, 3)
    # online: per segment and bucket, L seeded at table 1, one log-loss gradient step per draft (dL = eta (hit - p) / q)
    T1 = np.asarray(NM.table(1), float) / 65536
    for eta, key in ((0.002, "online_sgd2e-3"), (0.01, "online_sgd1e-2")):
        Lo = np.zeros(n)
        for s0, s1 in B:
            Lb = T1.copy()
            for i in range(s0, s1):
                if not has[i]: continue
                b = bk[i]; Lo[i] = Lb[b]; q = (1 - Lb[b]) * p[i] + Lb[b] * hit[i]
                Lb[b] = min(max(Lb[b] + eta * (hit[i] - p[i]) / max(q, 1e-9), 0.0), 0.97)
        row[key + "_vs_table1_pct"] = round((t1 - cost(p, hit, Lo).sum()) / base * 100, 3)
    print(json.dumps(row), flush=True)
