"""Hybrid drafters for speculative unzip of v15b GB streams: n-gram x the v15b draft head (no training, CPU simulation).

Inputs (GPU stage, research/compress/ilogs_research/finetune/draft_eval_v15b.py --dump --heldout-only, slurm_scripts/il02_draft_eval.sbatch):
/data20/chandan.singh/runs/draft_hybrid/<set>_<S>.npz for set in agent / syslog, S in 16K / 32K: the eval subset (first
128 x 8192 / S segments of the GB stream, test half of the alternate-file split), the head reading the INT engine's hidden
state (int residual through the float final norm): ok[j, p] = depth-(j+1) draft of the chain at stream position p equals
the true token (the chain's earlier drafts being the true tokens), conf[j, p] = the head's top-1 probability there,
trunk_ok[p] = int v15b argmax == true token.

Stepping (as draft_ceiling.py): all segments of a set decode in lockstep, one shared n-gram table; a step at coded index i
drafts D - 1 tokens if a hole precedes i (marker row), never a token at or past the next hole; tokens/step = accepted + 1.
The head's chain for the step at coded i starts at stream position s(i) - 1 (s = stream index of the coded token), so its
depth-j draft is ok[j - 1, s(i) - 1]; it never knows the n-gram's choice, but while drafts are accepted they equal the true
tokens, so per-depth mixing is exact.

Drafters (per step):
  ngram     GpuDrafter rule: orders 32/16/8/4/2/1 longest first, most recent occurrence in any segment's decoded tokens,
            draft = the D tokens after it (cut at that segment's decoded length)
  head      the head's greedy chain;   oracle  the int trunk's own argmax chain (ceiling)
  a<k>      n-gram if its matched order >= k (k = 4, 8, 16), else the head
  b<k>      per depth j: the n-gram's next token for the window ending at i + j (re-looked up with the accepted drafts
            appended) if it matches with order >= k and has a continuation, else the head's depth-j token
  c<t>      head if its depth-1 top-1 probability >= t (t = 0.5, 0.7, 0.9), else n-gram
Two n-gram tables:
  exact     collision-free dict (draft_ceiling.py)
  gpu       collision-faithful copy of ilogs/engine/gpu_draft.py: one direct-mapped table of 2^20 slots per order (ILOGS_DRAFT_TBITS),
            key = polynomial hash (x 1000003 + token + 1, int64 wrap, 0 -> 1), slot = draft.c mix() of the key & mask, a new
            window overwrites the slot (eviction), a lookup hits only if the stored 64-bit key equals the window's key.
            (Not modelled: concurrent insert / lookup races inside one GPU step.)
Also: the n-gram's longest matched order (teacher-forced, one token per step) at positions where the head's depth-1 draft is
wrong, with the n-gram's accuracy per order; and n-gram-only tokens/step on the FULL test streams (task 1's npz) for both
tables, where the table load is the engine's (thousands of windows per slot at 2^20).
Run: python draft_hybrid.py [out.json]   (CPU, multiprocessing)
     HYBRID_DUMP=<dir> HYBRID_RULES=head,ngram,oracle,a4,a8 python draft_hybrid.py out.json   (another head, some rules, no full-stream runs)
"""
import json, os, sys, time
from multiprocessing import Pool

import numpy as np

RUN = os.environ.get("HYBRID_DUMP", "/data20/chandan.singh/runs/draft_hybrid")  # another head's dump: HYBRID_DUMP=<dir>
CEIL = "/data20/chandan.singh/runs/draft_ceiling"
MARKER = 151669
ORDERS = (32, 16, 8, 4, 2, 1)
SPECS = (3, 5, 7)
TBITS = 20
HERE = os.path.dirname(os.path.abspath(__file__))
RULES = ["ngram", "head", "oracle", "a4", "a8", "a16", "b4", "b8", "b16", "c0.5", "c0.7", "c0.9"]
M64 = (1 << 64) - 1


def keys_slots(t):
    """{m: (keys, slots)} lists over coded index q (window t[q - m, q)); keys as gpu_draft._hash (uint64 view), slots as _slot."""
    n = len(t)
    B = np.uint64(1000003)
    out = {}
    with np.errstate(over="ignore"):
        Binv = np.uint64(pow(1000003, -1, 1 << 64))
        pw = np.concatenate([[np.uint64(1)], np.cumprod(np.full(n, B, np.uint64))])
        pinv = np.concatenate([[np.uint64(1)], np.cumprod(np.full(n, Binv, np.uint64))])
        G = np.concatenate([[np.uint64(0)], np.cumsum((t.astype(np.uint64) + np.uint64(1)) * pinv[1:n + 1], dtype=np.uint64)])
        for m in ORDERS:
            k = np.zeros(n + 1, np.uint64)
            if n >= m:
                k[m:] = (G[m:] - G[:n + 1 - m]) * pw[m:]
            k[k == 0] = np.uint64(1)
            x = k ^ ((k >> np.uint64(33)) & np.uint64(2147483647))
            x = x * np.uint64(0xff51afd7ed558ccd)
            x = x ^ ((x >> np.uint64(33)) & np.uint64(2147483647))
            out[m] = (k.tolist(), (x & np.uint64((1 << TBITS) - 1)).tolist())
    return out


class Seg:
    def __init__(self, ys, ok=None, conf=None, trunk_ok=None):
        code = ys != MARKER
        sidx = np.flatnonzero(code)
        t = ys[code].astype(np.int64)
        n = len(t)
        self.n, self.t = n, t.tolist()
        hole = np.concatenate([[False], ys[:-1] == MARKER])[code]
        self.hole = hole.tolist()
        idx = np.flatnonzero(hole)
        nh = np.full(n, n + 1, np.int64)
        j = np.searchsorted(idx, np.arange(n), side="right")
        has = j < len(idx); nh[has] = idx[j[has]]
        self.nexth = nh.tolist()
        self.ks = keys_slots(t)
        if ok is not None:
            p = sidx - 1
            v = p >= 0
            okc = np.zeros((ok.shape[0], n), bool); okc[:, v] = ok[:, p[v]]
            self.hmask = (okc * (1 << np.arange(ok.shape[0]))[:, None]).sum(0).tolist()  # bit j: depth j + 1 correct
            self.conf1 = np.where(v, conf[0, np.maximum(p, 0)].astype(np.float32), 0.0).tolist()
            self.tok_ok = trunk_ok[sidx].tolist()
            self.h1 = okc[0]


class Table:
    def __init__(self, gpu):
        self.gpu = gpu
        self.d = [dict() for _ in ORDERS]

    def put(self, o, key, slot, val):
        if self.gpu:
            self.d[o][slot] = (key, val)
        else:
            self.d[o][key] = val

    def get(self, o, key, slot):
        if self.gpu:
            e = self.d[o].get(slot)
            return e[1] if e is not None and e[0] == key else None
        return self.d[o].get(key)


def simulate(segs, D, rule, gpu):
    tab = Table(gpu)
    ns = len(segs)
    pos = [0] * ns; done = [0] * ns
    steps = toks = 0
    kmin = int(rule[1:]) if rule[0] in "ab" else 0
    thr = float(rule[1:]) if rule[0] == "c" else 0.0
    live = list(range(ns))

    def match(s, i, cap):
        """longest-order match for the window ending at coded i of segment s: (order, src, q, L) or None."""
        ks = segs[s].ks
        for o, m in enumerate(ORDERS):
            if m <= i:
                k, sl = ks[m][0][i], ks[m][1][i]
                v = tab.get(o, k, sl)
                if v is not None:
                    src, q = v >> 32, v & 4294967295
                    L = min(pos[src] - q, cap)
                    if L > 0:
                        return m, src, q, L
        return None

    while live:
        nxt = []
        for s in live:
            g = segs[s]
            i = pos[s]
            if rule not in ("head", "oracle"):
                for o, m in enumerate(ORDERS):
                    kk, ss = g.ks[m]
                    for q in range(max(done[s], m), i):
                        tab.put(o, kk[q], ss[q], s * 4294967296 + q)
                done[s] = i
            Deff = D - int(g.hole[i])
            lim = max(0, min(Deff, g.nexth[i] - 1 - i, g.n - 1 - i))
            a = 0
            if rule == "oracle":
                while a < lim and g.tok_ok[i + a]:
                    a += 1
            else:
                use_head = rule == "head"
                mt = None
                if rule[0] in ("n", "a", "c") and rule != "head":
                    mt = match(s, i, Deff)
                if rule[0] == "a":
                    use_head = mt is None or mt[0] < kmin
                elif rule[0] == "c":
                    use_head = g.conf1[i] >= thr
                if rule[0] == "b":
                    hm = g.hmask[i]
                    while a < lim:
                        j = i + a
                        mm = match(s, j, 1)
                        if mm is not None and mm[0] >= kmin:
                            tk = segs[mm[1]].t[mm[2]]
                            okj = tk == g.t[j]
                        else:
                            okj = bool(hm >> a & 1)
                        if not okj:
                            break
                        a += 1
                elif use_head:
                    hm = g.hmask[i]
                    while a < lim and hm >> a & 1:
                        a += 1
                elif mt is not None:
                    _, src, q, L = mt
                    st = segs[src].t
                    while a < min(L, lim) and st[q + a] == g.t[i + a]:
                        a += 1
            pos[s] = i + a + 1; toks += a + 1; steps += 1
            if pos[s] < g.n:
                nxt.append(s)
        live = nxt
    return toks / steps


def tf_orders(segs, gpu):
    """Teacher-forced: per coded position, the longest matched order (0: none) and whether the n-gram's token is right."""
    tab = Table(gpu)
    ns = len(segs)
    order = [np.zeros(g.n, np.int8) for g in segs]; cor = [np.zeros(g.n, bool) for g in segs]
    L = max(g.n for g in segs)
    for i in range(L):
        for s in range(ns):
            g = segs[s]
            if i >= g.n:
                continue
            if i >= 1:
                for o, m in enumerate(ORDERS):
                    if i - 1 >= m:
                        tab.put(o, g.ks[m][0][i - 1], g.ks[m][1][i - 1], s * 4294967296 + i - 1)
            for o, m in enumerate(ORDERS):
                if m <= i:
                    v = tab.get(o, g.ks[m][0][i], g.ks[m][1][i])
                    if v is not None:
                        src, q = v >> 32, v & 4294967295
                        if q < min(i, segs[src].n):
                            order[s][i] = m; cor[s][i] = segs[src].t[q] == g.t[i]
                            break
    return order, cor


def load(name, S):
    z = np.load(f"{RUN}/{name}_{S}.npz")
    y, seg, ok, conf, tok = z["y"], z["seg"], z["ok"], z["conf"], z["trunk_ok"]
    return [Seg(y[seg == s], ok[:, seg == s], conf[:, seg == s], tok[seg == s]) for s in range(seg.max() + 1)]


def load_full(name, S):
    z = np.load(f"{CEIL}/{name}_{S}.npz")
    y, seg = z["y"], z["seg"]
    return [Seg(y[seg == s]) for s in range(seg.max() + 1)]


_CACHE = {}


def job(args):
    kind, name, S, D, rule, gpu = args
    key = (kind, name, S)
    if key not in _CACHE:
        _CACHE[key] = load(name, S) if kind == "sub" else load_full(name, S)
    t0 = time.time()
    if rule == "orders":
        segs = _CACHE[key]
        order, cor = tf_orders(segs, gpu)
        order, cor = np.concatenate(order), np.concatenate(cor)
        hw = ~np.concatenate([g.h1 for g in segs])
        out = dict(head_wrong_share=round(float(hw.mean()), 4), dist={}, ngram_acc={})
        for m in (0,) + ORDERS[::-1]:
            sel = hw & (order == m)
            out["dist"][m] = round(float(sel.sum() / max(hw.sum(), 1)), 4)
            out["ngram_acc"][m] = round(float(cor[sel].mean()), 4) if sel.any() and m else None
        out["ngram_right_head_wrong"] = round(float((cor & hw).mean()), 4)
        return args, out, round(time.time() - t0, 1)
    return args, round(simulate(_CACHE[key], D, rule, gpu), 4), round(time.time() - t0, 1)


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else f"{HERE}/draft_hybrid.json"
    jobs = []
    for name in ("agent", "syslog"):
        for S in (16384, 32768):
            for D in SPECS:
                for rule in (os.environ["HYBRID_RULES"].split(",") if os.environ.get("HYBRID_RULES") else RULES):
                    for gpu in ((False,) if rule in ("head", "oracle") else (False, True)):
                        jobs.append(("sub", name, S, D, rule, gpu))
            for gpu in (False, True):
                jobs.append(("sub", name, S, 0, "orders", gpu))
        for S in (() if os.environ.get("HYBRID_RULES") else (8192, 16384, 32768)):
            for D in SPECS:
                for gpu in (False, True):
                    jobs.append(("full", name, S, D, "ngram", gpu))
    res = dict(doc=__doc__.split("Run:")[0], subset={}, orders={}, full_ngram={})
    with Pool(min(96, len(jobs))) as p:
        for (kind, name, S, D, rule, gpu), v, sec in p.imap_unordered(job, jobs):
            tb = "gpu" if gpu else "exact"
            if rule == "orders":
                res["orders"].setdefault(f"{name}_{S}", {})[tb] = v
            elif kind == "full":
                res["full_ngram"].setdefault(f"{name}_{S}", {}).setdefault(tb, {})[D] = v
            else:
                nm = rule if rule in ("head", "oracle") else f"{rule}/{tb}"
                res["subset"].setdefault(f"{name}_{S}", {}).setdefault(nm, {})[D] = v
            print(kind, name, S, D, rule, tb, v, f"{sec}s", flush=True)
    for k, r in res["subset"].items():  # ranking by spec 5 and 7
        res.setdefault("rank", {})[k] = {D: sorted(r, key=lambda n: -r[n].get(D, 0))[:8] for D in (5, 7)}
    json.dump(res, open(out, "w"), indent=1, sort_keys=True)


if __name__ == "__main__":
    main()
