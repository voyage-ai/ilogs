"""Offline acceptance of corpus-index drafts (research/compress/ilogs_research/specx/ngram_index.py) next to today's in-archive GPU chain, under the
engine's global row budget (gate_k 1: R + K rows per step, K = live slots, top-K drafts by calibrated cumulative P(accept)).

Streams: specx.data held-out residual streams at 4,096-token segments (rate_pairlogs, rate_enwik8, first 32 MB each; coded
tokens, markers removed; a step never drafts at or past the next hole and the marker after a hole takes one row, as
sim.run_budget). Slots: SLOTS live at once (longest segment first, a freed slot takes the next segment).

Drafts per slot and step (a draft is accepted iff it equals the true token, as in the engine):
  gpu   gpu_draft rule (most recent occurrence of the longest matching order 32/16/8/4/2/1 in any segment's decoded tokens,
        <= 7 tokens, cut at that segment's decoded length); calibrated per (order, depth): conditional rate (hit+1)/(trial+2).
  ix    the index's greedy chain: at depth d the stored answer for the context ending at d (index lookup after appending the
        drafts so far; while drafts are accepted they equal the true tokens, so the per-position teacher-forced answer is
        exact); calibrated per feature f = (matched index order, top-1 share bucket, count bucket).
Modes:
  gpu   gpu chain only (today, minus the CPU drafter, which this simulation does not model)
  sep   per slot the chain whose depth-1 P is higher (the engine's usec rule for the CPU chain), cumulative P along it
  mix   per token: candidates gpu[d] (while the gpu chain agrees with the tokens chosen before it) and ix[d]; agreement and
        disagreement have their own calibration cells P[go, d, f] (go = gpu order or none); the higher-P candidate is taken,
        the chain's cumulative P is the product (a PPM-like blend of the in-context repeat and the corpus counts)
  ix    index chain only
Calibration is online (counts of every reachable draft against the truth, as the engine learns), starting at 0.5.
Model time per step: a + b x live + c x rows (specx/throughput.fit()); tokens per model second -> speedup vs mode gpu.
Run: .venv/bin/python -P data/benchmarks/specx/ngram_accept.py <corpus tag> [minc minp ...]
Writes data/benchmarks/results/ngram_index/accept_<tag>.json
"""
import json, os, sys, time
from pathlib import Path

import numpy as np
import numba as nb

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data/benchmarks/specx"))
from ilogs_research.specx import sim, ngram_index as NI  # noqa: E402
from ilogs_research.specx import data as SD  # noqa: E402
import throughput as TP  # noqa: E402

RES = ROOT / "data/benchmarks/results/ngram_index"
SETS = os.environ.get("NG_SETS", "pairlogs,enwik8").split(",")
S = 4096
SLOTS = 1536
GDM = 7
NCB, NSB = 4, 5  # count buckets (1, 2-3, 4-15, 16+), share buckets (<.3, .3-.5, .5-.7, .7-.9, >=.9)


def load(name):
    st = SD.stream(name, S=S)
    tok, holes, nexth, offs = sim.prep(st["y"], st["seg"])
    return tok, holes, nexth, offs


def ix_answer(top, cnt, tot, orders, minc, minp, max_order=32, keep=None):
    """Stored-table answer per position: the longest order with tot >= minc and share >= minp (<= max_order).
    Returns ix_tok (-1: none), ix_f (feature id), ix_o (order index; -1)."""
    O, n = top.shape
    it = np.full(n, -1, np.int32); io = np.full(n, -1, np.int32); ishare = np.zeros(n); icnt = np.zeros(n, np.int64)
    for o in range(O - 1, -1, -1):  # shortest first; longer orders overwrite
        if orders[o] > max_order or (keep is not None and int(orders[o]) not in keep):
            continue
        ok = (tot[o] >= minc) & (top[o] >= 0) & (cnt[o] >= minp * np.maximum(tot[o], 1))
        it[ok] = top[o][ok]; io[ok] = o; ishare[ok] = cnt[o][ok] / tot[o][ok]; icnt[ok] = tot[o][ok]
    sb = np.digitize(ishare, [0.3, 0.5, 0.7, 0.9])
    cb = np.digitize(icnt, [2, 4, 16])
    f = np.where(io >= 0, (io * NSB + sb) * NCB + cb + 1, 0).astype(np.int32)
    return it, f, io


@nb.njit(cache=True)
def run(tok, holes, nexth, offs, K, gorders, ix_tok, ix_f, NF, mode, kf, slots_cap, a_ms, b_ms, c_ms, ix_b):
    """mode 0 gpu, 1 sep, 2 mix, 3 ix, 4 mixp (mix with cells by the in-archive token's own P bucket: the engine's rule). Returns tokens, slot_steps, rows, steps, ms, src stats [accepted from gpu-only, ix-only, both]."""
    nseg = len(offs) - 1
    n_ord = len(gorders)
    TBS = 1 << sim.TB
    tkey = np.zeros((n_ord, TBS), np.uint64)
    tpos = np.full((n_ord, TBS), -1, np.int64)
    segof = np.zeros(len(tok), np.int64)
    for s in range(nseg):
        segof[offs[s]:offs[s + 1]] = s
    dec = np.zeros(nseg, np.int64); done = np.zeros(nseg, np.int64)
    # calibration cells: gpu [go+1, d]; ix [f]; mix agree / dis-gpu / dis-ix [go+1, d, f]
    gh = np.zeros((n_ord + 1, GDM)); gt = np.zeros((n_ord + 1, GDM))
    ih = np.zeros(NF); it_ = np.zeros(NF)
    ah = np.zeros((n_ord + 1, GDM, NF)); at = np.zeros((n_ord + 1, GDM, NF))
    dgh = np.zeros((n_ord + 1, GDM, NF)); dgt = np.zeros((n_ord + 1, GDM, NF))
    dih = np.zeros((n_ord + 1, GDM, NF)); dit = np.zeros((n_ord + 1, GDM, NF))
    # mode 4 (mixp, the engine's rule): cells by the in-archive token's own calibrated P bucket (8) instead of (order, depth)
    a2h = np.zeros((8, NF)); a2t = np.zeros((8, NF)); g2h = np.zeros((8, NF)); g2t = np.zeros((8, NF)); i2h = np.zeros((8, NF)); i2t = np.zeros((8, NF))
    lens = offs[1:] - offs[:-1]
    order = np.argsort(-lens, kind="mergesort")
    slot_seg = np.full(slots_cap, -1, np.int64)
    ch = np.zeros(GDM, np.int64)
    cht = np.zeros((slots_cap, GDM), np.int64)  # chosen chain tokens
    chn = np.zeros(slots_cap, np.int64)
    capd = np.zeros(slots_cap, np.int64); tru = np.zeros(slots_cap, np.int64); dsel = np.zeros(slots_cap, np.int64)
    srcg = np.zeros((slots_cap, GDM), np.int64)  # per chosen draft: 1 gpu only, 2 ix only, 3 both
    cand = np.zeros(slots_cap * GDM); cslot = np.zeros(slots_cap * GDM, np.int64)
    stats = np.zeros(4)
    byb = np.zeros((LB, 4))  # accepted drafts by the index answer's match-length bin (ix_b) and source (1 archive, 2 index, 3 both)
    srcb = np.zeros((slots_cap, GDM), np.int64)
    q = 0
    toks_total = 0; slot_steps = 0; rows_total = 0; steps = 0; ms = 0.0
    while True:
        for sl in range(slots_cap):
            if slot_seg[sl] < 0:
                while q < nseg and lens[order[q]] == 0:
                    q += 1
                if q < nseg:
                    slot_seg[sl] = order[q]; q += 1
        live = 0; nc = 0; mkrows = 0
        for sl in range(slots_cap):
            s = slot_seg[sl]
            if s < 0:
                continue
            live += 1
            a0 = offs[s]; i = dec[s]; n = lens[s]; g = a0 + i
            hole = holes[g]
            mkrows += hole
            lim = min(nexth[g] - 1 - i, n - 1 - i)
            if lim < 0:
                lim = 0
            capd[sl] = min(GDM - hole, lim)
            # gpu chain
            L = 0; go = -1
            for o in range(n_ord):
                m = gorders[o]
                if i < m:
                    continue
                key = K[o, g]
                h = sim._slot(key, sim.TB)
                if tkey[o, h] != key:
                    continue
                qq = tpos[o, h]
                ss = segof[qq]
                L = min(offs[ss] + dec[ss] - qq, GDM)
                if L > 0:
                    for d in range(L):
                        ch[d] = tok[qq + d]
                    go = o
                    break
                L = 0
            nmax = min(GDM, n - i)
            # learn (offline truth, every reachable draft) and build the chosen chain
            p = 1.0; chn[sl] = 0
            galive = True; t_ = 0; alive = True
            usegpu = True
            if mode == 1:  # sep: decide by depth-1 P
                pg = (gh[go + 1, 0] + 1) / (gt[go + 1, 0] + 2) if L > 0 else 0.0
                f0 = ix_f[g] if nmax > 0 else 0
                pi = (ih[f0] + 1) / (it_[f0] + 2) if (f0 > 0 and ix_tok[g] >= 0) else 0.0
                usegpu = pg >= pi
            for d in range(nmax):
                gd = ch[d] if (galive and d < L) else -1
                xd = ix_tok[g + d]
                fd = ix_f[g + d] if xd >= 0 else 0
                tt = tok[g + d]
                if gd >= 0:
                    gt[go + 1, d] += 1; gh[go + 1, d] += gd == tt
                if fd > 0:
                    it_[fd] += 1; ih[fd] += xd == tt
                pown = (gh[go + 1, d] + 1) / (gt[go + 1, d] + 2) if gd >= 0 else 0.0
                gb = min(int(pown * 8), 7)
                if gd >= 0 and fd > 0:
                    if gd == xd:
                        at[go + 1, d, fd] += 1; ah[go + 1, d, fd] += gd == tt
                        a2t[gb, fd] += 1; a2h[gb, fd] += gd == tt
                    else:
                        dgt[go + 1, d, fd] += 1; dgh[go + 1, d, fd] += gd == tt
                        dit[go + 1, d, fd] += 1; dih[go + 1, d, fd] += xd == tt
                        g2t[gb, fd] += 1; g2h[gb, fd] += gd == tt
                        i2t[gb, fd] += 1; i2h[gb, fd] += xd == tt
                # choice at depth d
                c = -1; pc = 0.0; sc = 0
                if mode == 0:
                    if gd >= 0:
                        c = gd; pc = (gh[go + 1, d] + 1) / (gt[go + 1, d] + 2); sc = 1
                elif mode == 3:
                    if fd > 0:
                        c = xd; pc = (ih[fd] + 1) / (it_[fd] + 2); sc = 2
                elif mode == 1:
                    if usegpu and gd >= 0:
                        c = gd; pc = (gh[go + 1, d] + 1) / (gt[go + 1, d] + 2); sc = 1
                    elif (not usegpu) and fd > 0:
                        c = xd; pc = (ih[fd] + 1) / (it_[fd] + 2); sc = 2
                elif mode == 4:
                    if gd >= 0 and fd > 0:
                        if gd == xd:
                            c = gd; pc = (a2h[gb, fd] + 1) / (a2t[gb, fd] + 2); sc = 3
                        else:
                            pg = (g2h[gb, fd] + 1) / (g2t[gb, fd] + 2)
                            pi = (i2h[gb, fd] + 1) / (i2t[gb, fd] + 2)
                            if pg >= pi:
                                c = gd; pc = pg; sc = 1
                            else:
                                c = xd; pc = pi; sc = 2
                    elif gd >= 0:
                        c = gd; pc = pown; sc = 1
                    elif fd > 0:
                        c = xd; pc = (ih[fd] + 1) / (it_[fd] + 2); sc = 2
                else:
                    if gd >= 0 and fd > 0:
                        if gd == xd:
                            c = gd; pc = (ah[go + 1, d, fd] + 1) / (at[go + 1, d, fd] + 2); sc = 3
                        else:
                            pg = (dgh[go + 1, d, fd] + 1) / (dgt[go + 1, d, fd] + 2)
                            pi = (dih[go + 1, d, fd] + 1) / (dit[go + 1, d, fd] + 2)
                            if pg >= pi:
                                c = gd; pc = pg; sc = 1
                            else:
                                c = xd; pc = pi; sc = 2
                    elif gd >= 0:
                        c = gd; pc = (gh[go + 1, d] + 1) / (gt[go + 1, d] + 2); sc = 1
                    elif fd > 0:
                        c = xd; pc = (ih[fd] + 1) / (it_[fd] + 2); sc = 2
                if c < 0 or not alive:
                    break
                if gd != tt:
                    galive = False
                p *= pc
                if d < capd[sl]:
                    cht[sl, d] = c; srcg[sl, d] = sc; chn[sl] = d + 1
                    srcb[sl, d] = ix_b[g + d] if fd > 0 else LB - 1
                    cand[nc] = -p + 1e-9 * d; cslot[nc] = sl; nc += 1
                if c == tt and alive:
                    t_ += 1
                else:
                    alive = False
                if not alive:
                    break
            tru[sl] = min(t_, chn[sl])
            dsel[sl] = 0
        if live == 0:
            break
        Kb = int(round(kf * live)) - mkrows
        take = min(max(Kb, 0), nc)
        if take > 0:
            idx = np.argsort(cand[:nc])[:take]
            for k in range(take):
                dsel[cslot[idx[k]]] += 1
        rows = live + int(round(kf * live))
        ms += a_ms + b_ms * live + c_ms * rows
        rows_total += rows
        for sl in range(slots_cap):
            s = slot_seg[sl]
            if s < 0:
                continue
            i = dec[s]; n = lens[s]
            acc = min(dsel[sl], tru[sl])
            for d in range(acc):
                stats[srcg[sl, d]] += 1
                byb[srcb[sl, d], srcg[sl, d]] += 1
            adv = acc + 1
            if i + adv > n:
                adv = n - i
            dec[s] = i + adv
            toks_total += adv; slot_steps += 1
        for sl in range(slots_cap):
            s = slot_seg[sl]
            if s < 0:
                continue
            a0 = offs[s]
            for qi in range(done[s], dec[s]):
                gq = a0 + qi
                for o in range(n_ord):
                    if qi < gorders[o]:
                        continue
                    key = K[o, gq]
                    h = sim._slot(key, sim.TB)
                    tkey[o, h] = key; tpos[o, h] = gq
            done[s] = dec[s]
            if dec[s] >= lens[s]:
                slot_seg[sl] = -1
        steps += 1
    return toks_total, slot_steps, rows_total, steps, ms, stats, byb


LBIN = [2, 3, 4, 5, 8, 12, 24, 48, 96]  # match-length bins: [2], [3], [4], [5-7], [8-11], [12-23], [24-47], [48-95], [96+]; last: no answer
LB = len(LBIN) + 1


def answer_bins(io_val):
    return np.where(io_val > 0, np.digitize(io_val, LBIN) - 1, LB - 1).astype(np.int64)


def main():
    tag = sys.argv[1]
    # policies: "minc,minp[,o1/o2/...]" (orders kept; default all); NG_MODES: modes to run (default gpu,sep,mix,ix)
    pol = []
    for a in sys.argv[2:] or ["1,0", "2,0.3", "4,0.5"]:
        f = a.split(",")
        pol.append((int(f[0]), float(f[1]), tuple(int(x) for x in f[2].split("/")) if len(f) > 2 else None))
    modes = os.environ.get("NG_MODES", "gpu,sep,mix,ix").split(",")
    suffix = os.environ.get("NG_SUFFIX", "")
    fit = TP.fit()
    corp = NI.sample(tag, 0)  # must exist
    meta = json.load(open(NI.WORK / f"corpus_{tag}.json"))
    D = {n: load(n) for n in SETS}
    ORD = np.array([int(x) for x in os.environ["NG_ORDERS"].split("/")], np.int64) if os.environ.get("NG_ORDERS") else NI.ORACLE_ORDERS
    fm = os.environ.get("NG_FM")  # an FM index name: its answers replace the oracle's (the corpus tag only names the output)
    if fm:
        ORD = np.array(LBIN, np.int64)  # feature ids by length bin
    ans = oracle_answers(tag, NI.ORACLE_ORDERS if fm else ORD, D, corp)
    # NG_HYBRID=tag2,minc2,T: below match length T the answer of <tag2>'s table (orders <= 32, >= minc2 occurrences) is used
    hyb = os.environ.get("NG_HYBRID")
    if hyb:
        tag2, minc2, T = hyb.split(","); minc2, T = int(minc2), int(T)
        ans2 = oracle_answers(tag2, NI.ORACLE_ORDERS, D, None)
    out = dict(doc=__doc__, corpus=meta, segment=S, slots=SLOTS, fit=fit, oracle_orders=ORD.tolist(), hybrid=hyb, length_bins=LBIN, sets={})
    NF = (len(ORD) + (len(NI.ORACLE_ORDERS) if hyb else 0)) * NSB * NCB + 1
    for si, (n, (top, cnt, tot)) in enumerate(zip(SETS, ans)):
        tok, holes, nexth, offs = D[n]
        Kg = sim.keys_all(tok, offs, sim.GPU_ORDERS)
        r = dict(positions=int(len(tok)))
        # coverage / overlap: share of positions whose order-m context occurs in the corpus, and top-1 accuracy there
        r["coverage"] = {} if fm else {int(m): dict(found=round(float((tot[o] > 0).mean()), 4),
                                      top1_acc=round(float((top[o][tot[o] > 0] == tok[tot[o] > 0]).mean()) if (tot[o] > 0).any() else 0.0, 4))
                         for o, m in enumerate(ORD)}
        runs = []
        for mode, mname in ((0, "gpu"), (1, "sep"), (2, "mix"), (3, "ix"), (4, "mixp")):
            if mname not in modes and mode:
                continue
            for minc, minp, keep in (pol if mode else [(1, 0.0, None)]):
                if not fm:
                    it, f, io = ix_answer(top, cnt, tot, ORD, minc, minp, keep=keep)
                    iov = np.where(io >= 0, ORD[np.maximum(io, 0)], 0)
                else:  # FM-index answers (fm_stats.py): unbounded longest match (>= 2 tokens) with >= minc occurrences
                    z = np.load(NI.WORK / f"fmans_{fm}_{n}.npz")
                    ok = (z["mlen"] >= 2) & (z["tok"] >= 0) & (z["tot"] >= minc)
                    it = np.where(ok, z["tok"], -1).astype(np.int32)
                    sb = np.digitize(z["tn"] / np.maximum(z["tot"], 1), [0.3, 0.5, 0.7, 0.9]); cb = np.digitize(z["tot"], [2, 4, 16])
                    f = np.where(ok, ((np.digitize(z["mlen"], LBIN) - 1) * NSB + sb) * NCB + cb + 1, 0).astype(np.int32)
                    iov = np.where(ok, z["mlen"], 0)
                if hyb:  # long matches from the primary index, the rest from the table
                    it2, f2, io2 = ix_answer(*ans2[si], NI.ORACLE_ORDERS, minc2, 0.0)
                    use2 = (iov < T) & (it2 >= 0)
                    it = np.where(use2, it2, it); f = np.where(use2, f2 + len(ORD) * NSB * NCB, f).astype(np.int32)
                    iov = np.where(use2, NI.ORACLE_ORDERS[np.maximum(io2, 0)], iov)
                t0 = time.time()
                tt, ss, rows, steps, ms, st, byb = run(tok, holes, nexth, offs, Kg, sim.GPU_ORDERS, it, f, NF, mode, 1.0, SLOTS, fit["a"], fit["b"], fit["c"],
                                                       answer_bins(iov))
                runs.append(dict(mode=mname, minc=minc, minp=minp, orders=list(keep) if keep else "all", tokens_per_slot_step=round(tt / ss, 4), rows_per_slot_step=round(rows / ss, 3),
                                 steps=int(steps), tok_s=round(tt / ms * 1000), acc_gpu=int(st[1]), acc_ix=int(st[2]), acc_both=int(st[3]),
                                 ix_answer_share=round(float((it >= 0).mean()), 4), ix_top1_acc=round(float((it[it >= 0] == tok[it >= 0]).mean()), 4),
                                 sim_s=round(time.time() - t0, 1), accepted_by_len={f">={LBIN[b]}" if b < LB - 1 else "none": byb[b].astype(int).tolist()[1:] for b in range(LB)},
                                 answers_by_len={f">={LBIN[b]}" if b < LB - 1 else "none": int((answer_bins(iov) == b).sum()) for b in range(LB)}))
                print(n, runs[-1], flush=True)
        base = runs[0]["tok_s"]
        for x in runs:
            x["speedup"] = round(x["tok_s"] / base, 4)
        r["runs"] = runs
        out["sets"][n] = r
    RES.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(RES / f"accept_{tag}{suffix}.json", "w"), indent=1)


def oracle_answers(tag, ORD, D, corp):
    """Per eval set (top, cnt, tot) [orders, positions] for corpus <tag> (cached; orders other than the default in the name)."""
    tagd = "" if np.array_equal(ORD, NI.ORACLE_ORDERS) else "_o" + "-".join(map(str, ORD))
    cf = NI.WORK / f"oracle_{tag}{tagd}_s{S}.npz"
    if cf.exists():
        z = np.load(cf)
        return [(z[f"{n}_top"], z[f"{n}_cnt"], z[f"{n}_tot"]) for n in SETS]
    if corp is None:
        corp = np.load(NI.WORK / f"corpus_{tag}.npy", mmap_mode="r")
    Ks = [NI.eval_keys(D[n][0], D[n][3], ORD) for n in SETS]
    ans = NI.oracle(corp, Ks, ORD)
    np.savez(cf, **{f"{n}_{k}": v for n, a in zip(SETS, ans) for k, v in zip(("top", "cnt", "tot"), a)})
    return ans


if __name__ == "__main__":
    main()
