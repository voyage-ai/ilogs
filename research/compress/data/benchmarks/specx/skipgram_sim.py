"""Skip-gram drafter, offline (CPU only): does a draft keyed on the context with the last w tokens skipped add coverage on top of
today's two chains? (follow-up of the speculation study, data/benchmarks/results/spec_study/)

Data: the specx held-out GB residual streams (research/compress/ilogs_research/specx/data.py; token ids only), 4K segments, 32 MB of rate_pairlogs /
rate_enwik8. All segments decode in lockstep in up to 2,449 slots (longest first, a freed slot takes the next segment), as the engine.
Every source looks only at tokens already decoded (any segment), through direct-mapped tables of 2^22 entries per key kind.
  G  today's GPU chain (gpu_draft.GpuDrafter): orders 32, 16, 8, 4, 2, 1 longest first, most recent occurrence, next 7 tokens
  C  stand-in for the CPU chain (specx/cpu_draft.py builds a trie over up to 16 occurrences): longest order of 32 .. 1 with a
     match, up to 16 occurrences through per-order previous-occurrence links; first draft = the most frequent next token (ties:
     most recent), the rest copied from the most recent occurrence with that first token
  S  skip-gram: context window tok[i-w-m, i-w) (the last w tokens skipped: a variable field such as an id, number or hash),
     (m, w) tried in the order (8,1) (8,2) (8,3) (6,1) (6,2) (4,1) (4,2); draft = the 7 tokens at the source occurrence's own
     position i (after its own w skipped tokens). It drafts the line template's continuation after a value seen nowhere else
Gate (as the engine's gate_k): every live slot verifies its token; K = round(k x live) extra rows (minus marker rows) go to the
drafts with the highest cumulative P(accept), P per (source, matched order or skip config, depth) learned online from every
candidate's truth (the same rule for the baseline and the skip-gram arm). Each slot uses its chain with the highest depth-1 P.
Arms: GC (today: G + C) and GCS (+ S). Outputs per set: first-draft coverage of each source and of the unions, tokens per
slot-step and steps at k = 0.25 (and k = 1), S's share of the chosen chains and its accepted share.
Run: .venv/bin/python -P data/benchmarks/specx/skipgram_sim.py [pairlogs enwik8]
   -> data/benchmarks/results/spec_study/skipgram_<set>.json
"""
import json
import sys
import time
from pathlib import Path

import numba as nb
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from ilogs_research.specx import data as D, sim  # noqa: E402

ORD = sim.ORDERS  # 32 16 8 6 4 3 2 1
GIDX = np.array([0, 1, 2, 4, 6, 7], np.int64)  # G's orders 32 16 8 4 2 1 within ORD
SKIP = np.array([[2, 1], [2, 2], [2, 3], [3, 1], [3, 2], [4, 1], [4, 2]], np.int64)  # (index of m in ORD, w)
DM = 7
TB = 22
NB = 8  # score buckets per source


@nb.njit(cache=True, inline="always")
def _h(key):
    return np.int64((key * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(64 - TB))


@nb.njit(cache=True)
def run(tok, holes, nexth, offs, K, gidx, skip, kf, slots_cap, use_s):
    n = len(tok); nseg = len(offs) - 1; no = K.shape[0]; ns = skip.shape[0]
    TBS = 1 << TB
    ek = np.zeros((no, TBS), np.uint64); ep = np.full((no, TBS), -1, np.int64)  # exact tables: key -> latest position
    prv = np.full((no, n), -1, np.int32)  # previous occurrence of the same window (exact keys)
    sk = np.zeros((ns, TBS), np.uint64); sp = np.full((ns, TBS), -1, np.int64)
    segof = np.zeros(n, np.int64)
    for s in range(nseg):
        segof[offs[s]:offs[s + 1]] = s
    lens = offs[1:] - offs[:-1]
    order = np.argsort(-lens, kind="mergesort")
    dec = np.zeros(nseg, np.int64); done = np.zeros(nseg, np.int64)
    slot_seg = np.full(slots_cap, -1, np.int64)
    ch = np.zeros((slots_cap, 3, DM), np.int64); chn = np.zeros((slots_cap, 3), np.int64); cb = np.zeros((slots_cap, 3), np.int64)
    tru = np.zeros((slots_cap, 3), np.int64)
    hit = np.ones((3, NB, DM)); tri = np.full((3, NB, DM), 2.0)  # (hits + 1) / (trials + 2)
    use = np.zeros(slots_cap, np.int64); capd = np.zeros(slots_cap, np.int64); dsel = np.zeros(slots_cap, np.int64)
    cand = np.zeros(slots_cap * DM); cslot = np.zeros(slots_cap * DM, np.int64)
    cnt_t = np.zeros(32, np.int64); cnt_p = np.zeros(32, np.int64)
    # stats: d1 right per source, unions, chosen source, accepted per chosen source
    st = np.zeros(16)
    q = 0; toks = 0; slot_steps = 0; steps = 0
    while True:
        for sl in range(slots_cap):
            if slot_seg[sl] < 0:
                while q < nseg and lens[order[q]] == 0:
                    q += 1
                if q < nseg:
                    slot_seg[sl] = order[q]; q += 1
        live = 0; nc = 0; mk = 0
        for sl in range(slots_cap):
            s = slot_seg[sl]
            if s < 0:
                continue
            live += 1
            a0 = offs[s]; i = dec[s]; L_ = lens[s]; g = a0 + i
            hole = holes[g]; mk += hole
            lim = min(nexth[g] - 1 - i, L_ - 1 - i)
            capd[sl] = max(min(DM - hole, lim), 0)
            for c in range(3):
                chn[sl, c] = 0; cb[sl, c] = 0
            # G
            for t in range(len(gidx)):
                o = gidx[t]
                key = K[o, g]
                if key == 0:
                    continue
                h = _h(key)
                if ek[o, h] != key:
                    continue
                p = ep[o, h]; ln = min(offs[segof[p]] + dec[segof[p]] - p, DM)
                if ln > 0:
                    for d in range(ln):
                        ch[sl, 0, d] = tok[p + d]
                    chn[sl, 0] = ln; cb[sl, 0] = t
                    break
            # C: longest order with a match, up to 16 occurrences, majority first token
            for o in range(no):
                key = K[o, g]
                if key == 0:
                    continue
                h = _h(key)
                if ek[o, h] != key:
                    continue
                p = ep[o, h]; m = 0; best = -1; bestc = 0; bestp = -1
                while p >= 0 and m < 16:
                    if offs[segof[p]] + dec[segof[p]] - p > 0:
                        cnt_t[m] = tok[p]; cnt_p[m] = p; m += 1
                    p = prv[o, p]
                for a in range(m):
                    c_ = 0
                    for b in range(m):
                        if cnt_t[b] == cnt_t[a]:
                            c_ += 1
                    if c_ > bestc:
                        bestc = c_; best = cnt_t[a]; bestp = cnt_p[a]
                if m > 0:
                    ln = min(offs[segof[bestp]] + dec[segof[bestp]] - bestp, DM)
                    for d in range(ln):
                        ch[sl, 1, d] = tok[bestp + d]
                    chn[sl, 1] = ln; cb[sl, 1] = min(o, 3) * 2 + (1 if bestc * 2 > m else 0)
                    break
            # S
            if use_s:
                for t in range(ns):
                    o = skip[t, 0]; w = skip[t, 1]
                    if i - w < 0:
                        continue
                    key = K[o, g - w]
                    if key == 0:
                        continue
                    h = _h(key)
                    if sk[t, h] != key:
                        continue
                    p = sp[t, h]; ln = min(offs[segof[p]] + dec[segof[p]] - p, DM)
                    if ln > 0:
                        for d in range(ln):
                            ch[sl, 2, d] = tok[p + d]
                        chn[sl, 2] = ln; cb[sl, 2] = t
                        break
            # truth, learning, d1 stats
            r = np.zeros(3, np.int64)
            for c in range(3):
                t_ = 0
                while t_ < chn[sl, c] and t_ < L_ - i and ch[sl, c, t_] == tok[g + t_]:
                    t_ += 1
                tru[sl, c] = t_
                r[c] = 1 if t_ > 0 else 0
                for d in range(min(chn[sl, c], L_ - i)):
                    tri[c, cb[sl, c], d] += 1.0
                    if d < t_:
                        hit[c, cb[sl, c], d] += 1.0
                    else:
                        break
            st[0] += r[0]; st[1] += r[1]; st[2] += r[2]
            st[3] += 1 if (r[0] + r[1]) > 0 else 0
            st[4] += 1 if (r[0] + r[1] + r[2]) > 0 else 0
            st[5] += 1 if (r[2] > 0 and r[0] + r[1] == 0) else 0
            st[13] += max(tru[sl, 0], tru[sl, 1]); st[14] += max(max(tru[sl, 0], tru[sl, 1]), tru[sl, 2])
            # chain choice: highest depth-1 P
            bp = -1.0; bc = -1
            for c in range(3):
                if chn[sl, c] > 0:
                    p1 = hit[c, cb[sl, c], 0] / tri[c, cb[sl, c], 0]
                    if p1 > bp:
                        bp = p1; bc = c
            use[sl] = bc; dsel[sl] = 0
            if bc >= 0:
                pp = 1.0
                for d in range(min(chn[sl, bc], capd[sl])):
                    pp *= hit[bc, cb[sl, bc], d] / tri[bc, cb[sl, bc], d]
                    cand[nc] = -pp + 1e-9 * d; cslot[nc] = sl; nc += 1
        if live == 0:
            break
        Kb = max(int(round(kf * live)) - mk, 0)
        take = min(Kb, nc)
        if take > 0:
            idx = np.argsort(cand[:nc])[:take]
            for k in range(take):
                dsel[cslot[idx[k]]] += 1
        for sl in range(slots_cap):
            s = slot_seg[sl]
            if s < 0:
                continue
            i = dec[s]; L_ = lens[s]
            acc = 0
            if use[sl] >= 0:
                acc = min(dsel[sl], tru[sl, use[sl]])
                st[6 + use[sl]] += 1; st[9 + use[sl]] += acc
            adv = min(acc + 1, L_ - i)
            dec[s] = i + adv; toks += adv; slot_steps += 1
        for sl in range(slots_cap):  # insert the newly decoded positions
            s = slot_seg[sl]
            if s < 0:
                continue
            a0 = offs[s]
            for qi in range(done[s], dec[s]):
                gq = a0 + qi
                for o in range(no):
                    key = K[o, gq]
                    if key == 0:
                        continue
                    h = _h(key)
                    if ek[o, h] == key:
                        prv[o, gq] = ep[o, h]
                    ek[o, h] = key; ep[o, h] = gq
                for t in range(ns):
                    w = skip[t, 1]
                    if qi - w < 0:
                        continue
                    key = K[skip[t, 0], gq - w]
                    if key == 0:
                        continue
                    h = _h(key)
                    sk[t, h] = key; sp[t, h] = gq
            done[s] = dec[s]
            if dec[s] >= L_:
                slot_seg[sl] = -1
        steps += 1
    return toks, slot_steps, steps, st


def main():
    sets = sys.argv[1:] or ["pairlogs", "enwik8"]
    out_dir = ROOT / "data/benchmarks/results/spec_study"
    for name in sets:
        z = D.stream(name, S=4096)
        tok, holes, nexth, offs = sim.prep(z["y"], z["seg"])
        K = sim.keys_all(tok, offs, ORD)
        res = dict(set=name, S=4096, tokens=int(len(tok)), segments=int(len(offs) - 1), slots=2449, doc=__doc__.split("\n")[0])
        for kf in (0.25, 1.0):
            for arm, us in (("GC", False), ("GCS", True)):
                t0 = time.time()
                tk, ss, steps, st = run(tok, holes, nexth, offs, K, GIDX, SKIP, kf, 2449, us)
                r = dict(tokens_per_slot_step=tk / ss, accepted_per_slot_step=tk / ss - 1, steps=int(steps), slot_steps=int(ss),
                         d1_right=dict(G=st[0] / ss, C=st[1] / ss, S=st[2] / ss, G_or_C=st[3] / ss, any=st[4] / ss, S_only=st[5] / ss),
                         L_best_GC=st[13] / ss, L_best_GCS=st[14] / ss,
                         chosen_share=dict(G=st[6] / ss, C=st[7] / ss, S=st[8] / ss),
                         accepted_by_chosen=dict(G=st[9] / ss, C=st[10] / ss, S=st[11] / ss), sim_s=round(time.time() - t0, 1))
                res[f"{arm} k{kf}"] = r
                print(name, arm, kf, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if not isinstance(v, dict)}),
                      {k: {a: round(b, 4) for a, b in v.items()} for k, v in r.items() if isinstance(v, dict)}, flush=True)
        json.dump(res, open(out_dir / f"skipgram_{name}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
