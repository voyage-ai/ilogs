"""ngram-mix probe, CPU part: would mixing an n-gram draft into the coding distribution pay, p' = (1 - l) p + l onehot(draft)?
Reads the exact per-event code lengths of ngram_mix_dump.py (/data20/chandan.singh/runs/ngram_mix/<set>_<mb>_<S>.npz: event
ids y, true-event interval width f in the 2^30 integer CDF, segment index) and simulates the drafters deterministically, one
sequential pass in a fixed coding order (exact keys in direct-mapped tables; a colliding window overwrites, as the GPU table):
  chain G  the GPU drafter's rule (ilogs/engine/gpu_draft.py): orders 32, 16, 8, 4, 2, 1, longest window found, the event after its
           LAST occurrence; confidence = matched order.
  chain C  the CPU drafter's depth-1 rule (ilogs/engine/cpu_draft.py): orders 32, 16, 8, 6, 4, 3, 2, 1, the window's NOCC = 8
           most recent continuations, the most frequent one (ties: the most recent); confidence = order x (count, occurrences).
  chain GC C's draft, else G's; buckets add whether G agrees.
History policies (which events a draft may come from; always causal, only events already decoded in that order):
  own   the segment's own earlier events (what any decoder has, segments independent: the cheapest exact design)
  sync  own + every other segment's events at positions < p (segments decoded in lockstep; a barrier per position)
  wave4 own + all segments of earlier waves (4 waves of consecutive segments; waves decoded one after another)
  seq   own + all earlier segments of the archive (archive order; needs sequential segment waves: an upper bound)
Coding cost with the integer mixture: q'(x) = f(x) - floor(l' f(x)) (every frequency stays >= 1), the draft also gets the
freed mass D = sum_x floor(l' f(x)) >= l' T - P (P = present vocabulary columns): charged at that floor. bits = log2(T / q').
l is fit per (chain, bucket) on a grid: two-fold over segments (fit on even segments, score odd, and back; "heldout"), the
in-sample best per bucket ("oracle") and one l for all events with a draft ("global", also two-fold).
Also: coverage (events with a draft), hit rate, and the saved bits split by where the draft's newest source occurrence lies
(near: same segment, <= 256 events back, i.e. inside the reach of the model's local windows; far: anything else).
Writes data/benchmarks/results/ngram_mix/<set>.json (<set>_s<S>.json at other segment lengths).  Run: .venv/bin/python data/benchmarks/ngram_mix_sim.py <set>_<mb>_<S> [...]
"""
import json, sys, time
from pathlib import Path

import numba as nb
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUN = Path("/data20/chandan.singh/runs/ngram_mix")
OUT = ROOT / "data/benchmarks/results/ngram_mix"
MARKER = 151669
GORD = np.array([32, 16, 8, 4, 2, 1], np.int64)
CORD = np.array([32, 16, 8, 6, 4, 3, 2, 1], np.int64)
NOCC = 8
TB = 22
NEAR = 256
LAMS = np.unique(np.concatenate([np.geomspace(1e-3, 0.5, 30), 1 - np.geomspace(1e-5, 0.5, 40)]))


@nb.njit(cache=True)
def _mix(k):
    x = k ^ ((k >> np.int64(33)) & np.int64(2147483647))
    x = x * np.int64(-49064778989728563)
    x = x ^ ((x >> np.int64(33)) & np.int64(2147483647))
    return x


@nb.njit(cache=True)
def _key(H, s0, pw, i, m, sl, mul):
    key = H[i] - (H[i - m] if i - m > s0[i] else np.int64(0)) * pw[m]  # window y[i - m, i) (needs m <= i - s0[i])
    key = (key ^ sl) * mul + m
    return np.int64(1) if key == 0 else key


@nb.njit(cache=True)
def _ins(y, H, s0, pw, i, sl, gk, gt, gp, ck, ct, cn, cp, mask):
    L = i - s0[i]
    for oi in range(len(GORD)):
        m = GORD[oi]
        if m <= L:
            key = _key(H, s0, pw, i, m, sl, np.int64(31)); s = _mix(key) & mask
            gk[oi, s] = key; gt[oi, s] = y[i]; gp[oi, s] = i
    for oi in range(len(CORD)):
        m = CORD[oi]
        if m <= L:
            key = _key(H, s0, pw, i, m, sl, np.int64(37)); s = _mix(key) & mask
            if ck[oi, s] != key:
                ck[oi, s] = key; cn[oi, s] = 0
            ct[oi, s, cn[oi, s] % NOCC] = y[i]; cn[oi, s] += 1; cp[oi, s] = i


@nb.njit(cache=True)
def run(y, seg, s0, order, grp, mode, tb):
    """Visit events in `order` (grp: barrier groups, contiguous in order). Two tables: own (keys salted by segment) and shared.
    mode 0 own: own table only; 1 seq: shared, inserted at once; 2 sync / 3 wave: shared inserted at the end of the event's
    group (sync: group = position; wave: group = wave of segments), and in wave also the own table at once (looked up first).
    -> per event: G draft, G order, G near, C draft, C order, C count, C occurrences, C near."""
    n = len(y)
    T = 1 << tb
    mask = T - 1
    B = np.int64(1000003)
    H = np.zeros(n + 1, np.int64)  # prefix hash per position (restart at segment starts)
    for i in range(n):
        h0 = np.int64(0) if i == s0[i] else H[i]
        H[i + 1] = h0 * B + np.int64(y[i]) + np.int64(1)
    pw = np.ones(33, np.int64)
    for j in range(1, 33):
        pw[j] = pw[j - 1] * B
    OG, OC = len(GORD), len(CORD)
    NT = 2 if mode == 3 else 1  # table 0: own (salted) or shared; table 1: shared in wave mode
    gk = np.zeros((NT, OG, T), np.int64); gt = np.full((NT, OG, T), -1, np.int32); gp = np.zeros((NT, OG, T), np.int64)
    ck = np.zeros((NT, OC, T), np.int64); ct = np.full((NT, OC, T, NOCC), -1, np.int32); cn = np.zeros((NT, OC, T), np.int32)
    cp = np.zeros((NT, OC, T), np.int64)
    dG = np.full(n, -1, np.int32); oG = np.zeros(n, np.int8); nG = np.zeros(n, np.int8)
    dC = np.full(n, -1, np.int32); oC = np.zeros(n, np.int8); cC = np.zeros(n, np.int8); mC = np.zeros(n, np.int8); nC = np.zeros(n, np.int8)
    SALT = np.int64(0x1E3779B97F4A7C15)
    a = 0
    while a < n:
        b = a
        while b < n and grp[order[b]] == grp[order[a]]:
            b += 1
        for kk in range(a, b):
            i = order[kk]
            L = i - s0[i]
            for oi in range(OG):  # longest order first; per order the own table, then the shared one
                m = GORD[oi]
                if m > L or dG[i] >= 0:
                    continue
                for tt in range(NT):
                    sl = np.int64(seg[i]) * SALT if (mode == 0 or (mode == 3 and tt == 0)) else np.int64(0)
                    key = _key(H, s0, pw, i, m, sl, np.int64(31)); s = _mix(key) & mask
                    if gk[tt, oi, s] == key and gt[tt, oi, s] >= 0:
                        dG[i] = gt[tt, oi, s]; oG[i] = m
                        q = gp[tt, oi, s]
                        nG[i] = 1 if (seg[q] == seg[i] and i - q <= NEAR) else 0
                        break
            for oi in range(OC):
                m = CORD[oi]
                if m > L or dC[i] >= 0:
                    continue
                for tt in range(NT):
                    sl = np.int64(seg[i]) * SALT if (mode == 0 or (mode == 3 and tt == 0)) else np.int64(0)
                    key = _key(H, s0, pw, i, m, sl, np.int64(37)); s = _mix(key) & mask
                    if ck[tt, oi, s] == key and cn[tt, oi, s] > 0:
                        c = min(cn[tt, oi, s], NOCC)
                        best, bc = -1, 0
                        for j in range(c):  # j = 0 newest (ties keep the newer)
                            t = ct[tt, oi, s, (cn[tt, oi, s] - 1 - j) % NOCC]
                            k2 = 0
                            for j2 in range(c):
                                if ct[tt, oi, s, (cn[tt, oi, s] - 1 - j2) % NOCC] == t:
                                    k2 += 1
                            if k2 > bc:
                                best, bc = t, k2
                        dC[i] = best; oC[i] = m; cC[i] = bc; mC[i] = c
                        q = cp[tt, oi, s]
                        nC[i] = 1 if (seg[q] == seg[i] and i - q <= NEAR) else 0
                        break
            if mode == 0 or mode == 1 or mode == 3:  # at once: own (salted) or seq's shared table
                sl = np.int64(0) if mode == 1 else np.int64(seg[i]) * SALT
                _ins(y, H, s0, pw, i, sl, gk[0], gt[0], gp[0], ck[0], ct[0], cn[0], cp[0], mask)
        if mode >= 2:  # barrier: the group's events join the shared table
            tt = 0 if mode == 2 else 1
            for kk in range(a, b):
                _ins(y, H, s0, pw, order[kk], np.int64(0), gk[tt], gt[tt], gp[tt], ck[tt], ct[tt], cn[tt], cp[tt], mask)
        a = b
    return dG, oG, nG, dC, oC, cC, mC, nC


def cost(f, hit, lam, T, P):
    """bits of the true event under the integer mixture with weight lam (vectorized)."""
    q = f - np.floor(lam * f)
    q = q + hit * np.maximum(np.floor(lam * T) - P, 0)
    return np.log2(T / q)


def fit(f, hit, bk, nbk, T, P, idx_fit):
    """best lam index per bucket on events idx_fit: -> (lam idx [nbk], cost table [L, nbk] on all events)"""
    tab = np.zeros((len(LAMS) + 1, nbk))
    for li, lam in enumerate(np.r_[0.0, LAMS]):
        tab[li] = np.bincount(bk, weights=cost(f, hit, lam, T, P), minlength=nbk)
    return tab


def analyse(f, y, dr, bk, nbk, near, T, P, fold):
    """dr: draft per event (-1 none); bk: bucket (any value for no draft; masked). -> dict"""
    has = dr >= 0
    hit = (dr == y) & has
    base = np.log2(T / f)
    ff, hh, bb, nn, fo = f[has], hit[has].astype(np.float64), bk[has], near[has], fold[has]
    out = dict(coverage=float(has.mean()), hit_rate=float(hh.mean()) if len(hh) else 0.0, hit_frac=float(hit.mean()))
    tabs = [np.zeros((len(LAMS) + 1, nbk)) for _ in range(2)]
    for li, lam in enumerate(np.r_[0.0, LAMS]):
        c = cost(ff, hh, lam, T, P)
        for k in range(2):
            m = fo == k
            tabs[k][li] = np.bincount(bb[m], weights=c[m], minlength=nbk)
    tot = tabs[0] + tabs[1]
    b0 = base.sum()
    lam_all = np.r_[0.0, LAMS]
    # held-out: bucket lam fit on fold k, scored on fold 1-k
    ho = sum(tabs[1 - k][np.argmin(tabs[k], 0), np.arange(nbk)].sum() for k in range(2))
    orc_i = np.argmin(tot, 0)
    orc = tot[orc_i, np.arange(nbk)].sum()
    g = [t.sum(1) for t in tabs]
    glob = sum(g[1 - k][np.argmin(g[k])] for k in range(2))
    nodraft = base[has].sum()
    out.update(saved_pct_heldout=100 * (nodraft - ho) / b0, saved_pct_oracle=100 * (nodraft - orc) / b0,
               saved_pct_global=100 * (nodraft - glob) / b0, lam_global=float(lam_all[np.argmin(g[0] + g[1])]))
    # near / far split of the oracle saving
    cbest = np.zeros(len(ff))
    for k in range(nbk):
        m = bb == k
        if m.any():
            cbest[m] = cost(ff[m], hh[m], lam_all[orc_i[k]], T, P)
    sv = base[has] - cbest
    out.update(saved_pct_oracle_near=100 * sv[nn == 1].sum() / b0, saved_pct_oracle_far=100 * sv[nn == 0].sum() / b0,
               near_share_of_drafts=float((nn == 1).mean()) if len(nn) else 0.0)
    cnts = np.bincount(bb, minlength=nbk); hits = np.bincount(bb, weights=hh, minlength=nbk)
    out["buckets"] = [dict(b=int(k), n=int(cnts[k]), hit=round(float(hits[k] / cnts[k]), 4), lam=float(lam_all[orc_i[k]]),
                           saved_pct=round(100 * float(tot[0, k] - tot[orc_i[k], k]) / b0, 4)) for k in range(nbk) if cnts[k]]
    return out


def cbucket(o, c, m):
    """C confidence: order index (8) x {occ 1, all agree (occ >= 2), majority, minority} x {occ <= 3, occ >= 4}"""
    oi = np.searchsorted(-CORD, -o.astype(np.int64))
    fr = np.where(m <= 1, 0, np.where(c == m, 1, np.where(2 * c > m, 2, 3)))
    return (oi * 4 + fr) * 2 + (m >= 4)


def main(tag):
    z = np.load(RUN / f"{tag}.npz")
    info = json.loads(str(z["info"]))
    y, f, seg = z["y"].astype(np.int64), z["f"].astype(np.float64), z["seg"].astype(np.int64)
    T, P = float(info["total"]), float(info.get("vocab_present") or 160000)
    n = len(y)
    starts = np.flatnonzero(np.r_[True, seg[1:] != seg[:-1]])
    s0 = np.repeat(starts, np.diff(np.r_[starts, n]))
    pos = np.arange(n) - s0
    coded = y != MARKER
    fold = (seg % 2).astype(np.int64)
    res = dict(set=info["set"], info=info, policies={})
    base_bits = np.log2(T / np.maximum(f[coded], 1))
    res["baseline_bits_per_event"] = float(base_bits.mean())
    res["baseline_model_bytes"] = float(base_bits.sum() / 8)
    yy = y.astype(np.int32)
    nseg = int(seg.max()) + 1
    for pol in ("own", "wave4", "sync", "seq"):
        t0 = time.time()
        order = np.arange(n, dtype=np.int64); grp = np.arange(n, dtype=np.int64)
        if pol == "sync":
            order = np.lexsort((seg, pos)).astype(np.int64); grp = pos.astype(np.int64)
        elif pol == "wave4":  # 4 waves of consecutive segments; a wave sees its own segment and all earlier waves
            grp = (seg * 4 // nseg).astype(np.int64)
        mode = dict(own=0, seq=1, sync=2, wave4=3)[pol]
        dG, oG, nG, dC, oC, cC, mC, nC = run(yy, seg.astype(np.int64), s0.astype(np.int64), order, grp, mode, TB)
        ff, yc = np.maximum(f[coded], 1), y[coded]
        sel = lambda a: a[coded]  # noqa: E731
        gb = np.searchsorted(-GORD, -sel(oG).astype(np.int64)) * 2 + sel(nG)
        r = dict(G=analyse(ff, yc, sel(dG).astype(np.int64), gb, 2 * len(GORD), sel(nG), T, P, sel(fold)))
        cb = cbucket(sel(oC), sel(cC), sel(mC))
        r["C"] = analyse(ff, yc, sel(dC).astype(np.int64), cb, 64, sel(nC), T, P, sel(fold))
        useC = sel(dC) >= 0
        dgc = np.where(useC, sel(dC), sel(dG)).astype(np.int64)
        agree = (sel(dG) == sel(dC)) & useC
        gcb = np.where(useC, cb * 2 + agree, 128 + gb)
        r["GC"] = analyse(ff, yc, dgc, gcb, 128 + 2 * len(GORD), np.where(useC, sel(nC), sel(nG)), T, P, sel(fold))
        r["sim_s"] = round(time.time() - t0, 1)
        res["policies"][pol] = r
        print(tag, pol, {k: (round(v["saved_pct_heldout"], 3), round(v["saved_pct_oracle"], 3), round(v["coverage"], 3), round(v["hit_rate"], 3))
                         for k, v in r.items() if isinstance(v, dict)}, r["sim_s"], "s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    name = info["set"] + ("" if info["segment"] == 8192 else f"_s{info['segment']}")  # 8K = v19.9 as shipped
    json.dump(res, open(OUT / f"{name}.json", "w"), indent=1)


if __name__ == "__main__":
    for t in sys.argv[1:]:
        main(t)
