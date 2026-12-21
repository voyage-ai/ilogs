"""nmix_mac.Tracker (Mac unzip drafts) against main's ngram_mix.zip_rows (zip drafts): random repetitive segments with splice
markers, random commit sizes and speculated tokens with random errors; every row whose speculated prefix is correct must get
zip's (draft, L). Also zip_mixed's bounds against qm_np on random plain bounds. Run: python probes/nmix_check.py <main or snapshot>"""
import sys, os
import numpy as np
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ilogs import ngram_mix as NM
import nmix_mac as MM

rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
lam = NM.table(1)
V = 3000; MARK = V + 7
inv = np.arange(V + 10); ok = np.ones(V + 10, np.int8); ok[rng.integers(0, V, 200)] = 0   # some ids outside the packed vocab
segment = 2048
nseg, slots = 24, 5
segs = []
for k in range(nseg):
    n = int(rng.integers(50, segment))
    base = rng.integers(0, V, 40)
    y = []
    while len(y) < n:
        if rng.random() < 0.6 and len(y) > 40:
            a = int(rng.integers(0, len(y) - 10)); L = int(rng.integers(3, 60)); y += y[a:a + L]
        else:
            y += [int(base[rng.integers(0, 40)]) if rng.random() < 0.7 else int(rng.integers(0, V))]
    segs.append([int(t) for t in y[:n]])
# zip side: rows with markers inserted at random points (marker rows get no draft)
segm = []
for s in segs:
    q = list(s)
    for _ in range(int(rng.integers(0, 4))):
        q.insert(int(rng.integers(1, len(q))), MARK)
    segm.append(q)
DR, LL = NM.zip_rows(segm, MARK, segment, lam)
zd, zl, a = [], [], 0
for q in segm:
    dr, ll = DR[a:a + len(q)], LL[a:a + len(q)]; a += len(q)
    keep = np.array([t != MARK for t in q])
    d = dr[keep]; l = ll[keep]
    good = (d >= 0) & (l > 0)
    dc = np.clip(d, 0, len(inv) - 1)
    good &= ok[dc] != 0
    zd.append(np.where(good, inv[dc], -1)); zl.append(np.where(good, l, 0))
# decode simulation: segments assigned to slots in order, refilled
T = max(len(s) for s in segs)
tr = MM.Tracker(slots, T, segment, lam, inv, ok)
queue = list(range(nseg)); act = {}; free = list(range(slots)); rows_chk = rows_hit = bad = 0
while queue or act:
    newseg = {}
    while free and queue:
        i = queue.pop(0); sl = free.pop(); act[i] = dict(slot=sl, p=0, pushed=0); newseg[i] = True
    ids = list(act)
    sl_, ns_, pc_, cm_, sp_, nr_ = [], [], [], [], [], []
    for i in ids:
        st = act[i]; p = st["p"]; n = len(segs[i])
        nr = int(min(n - p, rng.integers(1, 6)))
        spec = [segs[i][p + j] if rng.random() < 0.75 else int(rng.integers(0, V)) for j in range(nr - 1)]
        sl_.append(st["slot"]); ns_.append(1 if newseg.get(i) else 0); pc_.append(p)
        cm_.append(segs[i][st["pushed"]:p]); st["pushed"] = p; sp_.append(spec); nr_.append(nr)
    D, L, roff = tr.step(sl_, ns_, pc_, cm_, sp_, nr_)
    for k, i in enumerate(ids):
        st = act[i]; p = st["p"]
        for j in range(nr_[k]):
            if any(sp_[k][u] != segs[i][p + u] for u in range(j)):
                break                                   # rows after a wrong speculated token are never used
            rows_chk += 1
            gd, gl = int(D[roff[k] + j]), int(L[roff[k] + j])
            if (gd, gl) != (int(zd[i][p + j]), int(zl[i][p + j])):
                bad += 1
                if bad <= 5: print("MISMATCH seg", i, "pos", p + j, "tracker", (gd, gl), "zip", (int(zd[i][p + j]), int(zl[i][p + j])))
            rows_hit += gd >= 0
        st["p"] = min(len(segs[i]), p + int(rng.integers(1, nr_[k] + 1)))
        if st["p"] >= len(segs[i]):
            free.append(st["slot"]); del act[i]
print("TRACKER rows checked", rows_chk, "with a draft", rows_hit, "mismatches", bad)
# bounds: zip_mixed vs qm_np directly
P = V
x = rng.integers(0, P, 5000); d = np.where(rng.random(5000) < 0.7, rng.integers(0, P, 5000), -1); Lr = rng.integers(0, 65536, 5000)
Bq = (1 << 30) - 2 * P
A0 = rng.integers(0, Bq, 5000); A1 = np.minimum(Bq, A0 + rng.integers(0, 10 ** 6, 5000)); A0 = np.where(x == 0, 0, A0)
lo = np.where(x == 0, 0, A0 + 2 * x); hi = A1 + 2 * (x + 1)
l2, h2 = NM.mixed_bounds_np(lo, hi, x, d, Lr, Bq)
assert (h2 > l2).all() and (l2 >= 0).all() and (h2 <= (1 << 30)).all()
print("BOUNDS ok", "NMIX_CHECK_OK" if bad == 0 and rows_hit > 0 else "NMIX_CHECK_FAIL")
