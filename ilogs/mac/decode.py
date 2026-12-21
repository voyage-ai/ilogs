"""The Mac rows decoder (Metal engine, ilogs.mac.metal.IV2Metal; range decoder ilogs._native on the CPU).

Exact by construction: the range decoder's only float is scaled(b, w) = (uint64)((b / 2^30) * w) in float64. It is increasing
in b, so for each stream the CPU finds b* = the largest b with scaled(b, w) <= position (bstar: 31 float64 steps, the same IEEE
operations as range.c), the GPU finds the symbol s with cdf(s) <= b* < cdf(s + 1) by integer comparisons (head_cdf mode 0), and
range.c's decoders_accept narrows each stream to [cdf(s), cdf(s + 1)) and refuses if the code value is not inside: a wrong
model, file or device shows up as an error, not as wrong tokens. Ported from research/compress_v1/xplat/iv2_unzip.py.
"""
import time

import numpy as np
import torch

from . import metal, nmix

ORDERS = (32, 16, 8, 4, 2, 1)   # ilogs.engine.vllm_coder _NgramDrafter.ORDERS (any drafter gives the same bytes)


def _sync(e):
    if e.dev.type == "mps":
        torch.mps.synchronize()


_BSK = None


def _bstar_kern():
    """cpu_kern's bstar_rows when the C kernels build here (None otherwise)"""
    global _BSK
    if _BSK is None:
        try:
            from . import cpu_kern
            _BSK = cpu_kern.load() or False
        except Exception:  # noqa: BLE001
            _BSK = False
    return _BSK or None


def bstar(win):
    """(cpu_kern.bstar_rows when available: the same bisection in C) win float64 [n, 2] = (width, position) of each decoder -> int64 b* = max{b in [0, 2^30): (b / 2^30) * w < pos + 1}
    (scaled(b, w) <= pos with range.c's float64 scaled; scaled(0) = 0 <= pos and scaled(2^30) = w > pos).
    From the guess floor((pos + 1) / w 2^30), moved by the predicate itself and checked against the definition (ok(b),
    not ok(b + 1)) for every stream; any stream not settled that way takes the bisection (_bstar_search)."""
    k = _bstar_kern()
    if k is not None:
        wc = np.ascontiguousarray(win, dtype=np.float64)
        out = np.empty(len(wc), dtype=np.int64)
        k.bstar_rows(wc.ctypes.data, len(wc), out.ctypes.data)
        return out
    T = 1 << 30
    w, p1 = win[:, 0], win[:, 1] + 1.0

    def ok(b):
        return (b.astype(np.float64) / 1073741824.0) * w < p1

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        g = np.floor(p1 / w * 1073741824.0)
    g = np.clip(np.nan_to_num(g, nan=0.0, posinf=T - 1, neginf=0.0), 0, T - 1).astype(np.int64)
    for _ in range(2):
        g = np.where(~ok(g) & (g > 0), g - 1, g)
        g1 = np.minimum(g + 1, T - 1)
        g = np.where((g + 1 < T) & ok(g1), g1, g)
    g1 = np.minimum(g + 1, T - 1)
    fine = ok(g) & ((g + 1 >= T) | ~ok(g1))
    if not fine.all():
        g[~fine] = _bstar_search(win[~fine])
    return g


def _bstar_search(win):
    """bstar by bisection (31 float64 steps)"""
    w, p1 = win[:, 0], win[:, 1] + 1.0
    lo = np.zeros(len(w), dtype=np.int64)           # invariant: ok(lo), not ok(hi)
    hi = np.full(len(w), 1 << 30, dtype=np.int64)
    while True:
        act = hi - lo > 1
        if not act.any():
            return lo
        mid = (lo + hi) >> 1
        ok = (mid.astype(np.float64) / 1073741824.0) * w < p1
        lo = np.where(act & ok, mid, lo)
        hi = np.where(act & ~ok, mid, hi)


def decode_spec(e, N, segs, start, slots, D, log=None, adapt=True, mks=None, marker=None, D2=None, on_done=None, nm=None):
    """Rows mode (iv2_metal.IV2Metal.step_rows): `slots` cache slots refilled from the queue as segments end; with D > 0,
    speculative decoding as ilogs v13: each stream verifies its token and D n-gram drafts (ilogs/native/draft.c) per step.
    Per step: one GPU pass (rows' head inputs, each row's interval of the next row's token: the draft), range.c's
    decoders_accept takes drafts while the code value lies in their interval (exactly the tokens the search would give),
    then the first row not covered by an accepted draft is searched with b* (head_cdf mode 0 on that row, no new matmul).
    The bytes do not depend on the drafts.
    mks (v15 GB splice markers, engine_coder _decode_spec): per segment, the token indices h before which `marker` is fed as
    an uncoded input position. A step whose next token is such an h feeds [tok, marker, drafts..] and decodes from row 1; no
    draft is verified whose token would lie at or past the next marker; cache positions count the markers.
    nm (v20 n-gram mixture): dict(lam, segment): per predicting row the draft column and weight (xplat/nmix.Tracker) go into
    both head_cdf calls."""
    HPL = bool(metal.HPLUMB) and getattr(e, "_pk", None) is not None
    probe = int(getattr(e, "draft_probe", 8))     # a stream that accepts few drafts still drafts one every `probe` steps
    crit = bool(getattr(e, "draft_crit", False))  # queue empty: only streams that could set the step count draft (rows saved)
    D0 = D                                        # drafts per stream while most slots are busy
    D = max(D, D2 or 0)                           # D2: the cap once fewer than half the slots are alive (the drain)
    E = D + 1
    if mks is not None:
        assert D >= 1 and marker is not None, "splice markers need spec >= 1 (a marker step has two rows)"
    T = max(n + (len(mks[i]) if mks is not None else 0) for i, (n, _, _) in enumerate(segs))
    c = e.new_rcache(slots, T + E + 1, E)
    trk = None
    if nm is not None:
        if e._pk is not None:
            inv_, ok_ = e._pk["inv"].cpu().numpy(), e._pk["ok"].cpu().numpy().astype(np.int8)
        else:
            inv_, ok_ = np.arange(e.m.V, dtype=np.int64), np.ones(e.m.V, np.int8)
        trk = nmix.Tracker(slots, T, nm["segment"], nm["lam"], inv_, ok_)
        nmpush = {}
    dr = N.drafter_new(max(D, 1), np.array(ORDERS, dtype=np.int32)) if D else None
    order = sorted(range(len(segs)), key=lambda i: -segs[i][0])
    out = [None] * len(segs)
    act = {}                                     # stream -> dict(slot, dec, toks)
    h = (slots + 1) // 2                         # slots alternating between the halves (the CPU engine's halves are on two
    free = [s for i in range(h) for s in (i, h + i) if s < slots][::-1]   # NUMA nodes: cpu_kern.numa_place; same bytes)
    pushed = {}
    win = np.zeros((slots, 2), dtype=np.float64)
    t0 = time.time(); steps = 0; rows_total = 0; tok_total = 0
    q = 0
    tg = 0.0                                      # seconds in GPU calls (enqueue + waits in the .cpu() reads)
    tsplit = dict(rows_enq=0.0, head1=0.0, head2=0.0)   # step_rows enqueue (no sync), head call 1 / 2 (enqueue + wait)
    trace = []                                    # every 512 steps: [step, s, streams alive, tokens so far, segments queued, mean position]
    qe = None                                     # (s, tokens, steps) when the queue first empties: steady phase before, drain after
    first_step_s = None
    while q < len(order) or act:
        new = []
        while free and q < len(order):
            i = order[q]; q += 1
            if segs[i][0] == 0:
                out[i] = []
                if on_done is not None:
                    on_done(i, out[i])
                continue
            sl = free.pop()
            act[i] = dict(slot=sl, dec=N.decoder_new(segs[i][1], segs[i][2]), toks=[], ema=float(D), n=0, nm=0,
                          mk=(mks[i].tolist() if mks is not None else []) + [1 << 40])
            new.append(sl)
        if new:
            c.reset(new)
        if q >= len(order) and qe is None:
            qe = (time.time() - t0, tok_total, steps)
        if not act:
            break
        ids = list(act)
        if dr is not None:
            sids = np.array(ids, dtype=np.int32)
            news = [act[i]["toks"][pushed.get(i, 0):] for i in ids]
            for i in ids:
                pushed[i] = len(act[i]["toks"])
            offs = np.concatenate([[0], np.cumsum([len(x) for x in news])]).astype(np.int64)
            flat = np.fromiter((x for t in news for x in t), dtype=np.int32, count=int(offs[-1]))
            drafts = np.empty((len(ids), max(D, 1)), dtype=np.int64); nreal = np.empty(len(ids), dtype=np.int32)
            N.drafter_step(dr, sids, flat, offs, drafts, nreal)
            drafts[np.arange(max(D, 1))[None, :] >= nreal[:, None]] = start
        rt, rsl, rp, base, nrow = [], [], [], [], []
        mkr = []
        dcap = D if 2 * len(ids) < slots else D0                                                           # per stream: 1 on a marker step
        hz = -1.0                                 # crit: the steps the slowest stream still needs at its accept rate; a stream
        if crit and q >= len(order):              # with fewer tokens left than that ends in time without drafts
            hz = max((segs[i][0] - len(act[i]["toks"])) / (1.0 + max(act[i]["ema"], 0.0)) for i in ids)
        for k, i in enumerate(ids):
            a = act[i]; p = len(a["toks"]); rem = segs[i][0] - p
            dk = int(nreal[k]) if dr is not None else 0                   # verify real drafts only,
            if adapt and dk:                                               # and per stream about as many as it accepts
                dk = min(dk, int(a["ema"]) + 1) if a["ema"] >= 0.25 else (1 if a["n"] % probe == 0 else 0)
            dk = min(dk, dcap)
            if rem < hz:
                dk = 0
            a["n"] += 1
            mk = int(a["mk"][a["nm"]] == p)
            dk = min(dk, a["mk"][a["nm"] + mk] - 1 - p)                    # no draft at or past the next marker
            ne = min(E - mk, rem, 1 + dk)                                  # predicting rows
            pos = p + a["nm"]
            base.append(len(rt) + mk); nrow.append(ne); mkr.append(mk)
            rt.append(start if p == 0 else a["toks"][-1]); rsl.append(a["slot"]); rp.append(pos)
            if mk:
                rt.append(marker); rsl.append(a["slot"]); rp.append(pos + 1)
            for j in range(1, ne):
                rt.append(int(drafts[k, j - 1])); rsl.append(a["slot"]); rp.append(pos + mk + j)
        rows_total += len(rt)
        if trk is not None:                           # per predicting row: (packed draft, L) of the event it predicts
            newset = set(new)
            cm_, sp_ = [], []
            for k, i in enumerate(ids):
                a = act[i]; p = len(a["toks"])
                cm_.append(a["toks"][nmpush.get(i, 0):p]); nmpush[i] = p
                sp_.append(rt[base[k] + 1:base[k] + nrow[k]])
            NDR, NLM, nroff = trk.step([act[i]["slot"] for i in ids], [int(act[i]["slot"] in newset and nmpush.get(i, 0) == 0) for i in ids],
                                       [len(act[i]["toks"]) for i in ids], cm_, sp_, nrow)
        g0 = time.perf_counter()
        Xh = e.step_rows(torch.tensor(rt), torch.tensor(rsl), torch.tensor(rp), c)
        tg += time.perf_counter() - g0; tsplit["rows_enq"] += time.perf_counter() - g0
        ld = [act[i]["dec"] for i in ids]
        cnt = np.array([n - 1 for n in nrow], dtype=np.int32)
        hx = Xh                                       # the head matmul runs once, in the first head_cdf call
        if cnt.any():
            key = torch.tensor([rt[b + j + 1] for b, n in zip(base, nrow) for j in range(n - 1)])
            rsel = torch.tensor([b + j for b, n in zip(base, nrow) for j in range(n - 1)])
            g0 = time.perf_counter()
            dl1 = None
            if trk is not None:
                ix = np.array([nroff[k] + j for k, n in enumerate(nrow) for j in range(n - 1)], np.int64)
                dl1 = torch.from_numpy(np.stack([NDR[ix], NLM[ix]], 1))
            if HPL:
                r1 = e.head_cdf_np(hx, key.numpy(), 1, rsel.numpy(), None if dl1 is None else dl1.numpy())
            else:
                r1 = e.head_cdf(hx, key, 1, rows=rsel, dl=dl1).cpu().numpy()
            hx = None
            tg += time.perf_counter() - g0; tsplit["head1"] += time.perf_counter() - g0
            N.decoders_accept(ld, cnt, np.ascontiguousarray(r1[:, 1]), np.ascontiguousarray(r1[:, 2]))
        N.decoders_window(ld, win[:len(ids)])
        bs = torch.from_numpy(bstar(win[:len(ids)]))
        rsel2 = torch.tensor([b + int(a_) for b, a_ in zip(base, cnt)])
        g1 = time.perf_counter()
        dl2 = None
        if trk is not None:
            ix2 = np.array([nroff[k] + int(cnt[k]) for k in range(len(ids))], np.int64)
            dl2 = torch.from_numpy(np.stack([NDR[ix2], NLM[ix2]], 1))
        if HPL:
            r2 = e.head_cdf_np(hx, bs.numpy(), 0, rsel2.numpy(), None if dl2 is None else dl2.numpy())
        else:
            r2 = e.head_cdf(hx, bs, 0, rows=rsel2, dl=dl2).cpu().numpy()
        tg += time.perf_counter() - g1; tsplit["head2"] += time.perf_counter() - g1
        one = np.ones(len(ids), dtype=np.int32)
        N.decoders_accept(ld, one, np.ascontiguousarray(r2[:, 1]), np.ascontiguousarray(r2[:, 2]))   # StopIteration: a stream's code ran out (CDFs differ from the encoder's)
        if (one != 1).any():
            raise ValueError("range decoder rejected a searched interval: GPU search and CPU arithmetic disagree")
        steps += 1
        if steps == 1:
            _sync(e); first_step_s = time.time() - t0
        if steps % 512 == 0:
            trace.append([steps, round(time.time() - t0, 2), len(ids), tok_total, len(order) - q,
                          round(sum(len(act[i]["toks"]) + act[i]["nm"] for i in ids) / max(len(ids), 1))])   # mean cache position
        for k, i in enumerate(ids):
            a = act[i]; b = base[k]
            got = [rt[b + j + 1] for j in range(int(cnt[k]))] + [int(r2[k, 0])]
            if nrow[k] > 1:
                a["ema"] = 0.8 * a["ema"] + 0.2 * int(cnt[k])
            a["toks"] += got; tok_total += len(got); a["nm"] += mkr[k]
            if len(a["toks"]) >= segs[i][0]:
                out[i] = a["toks"][:segs[i][0]]
                free.append(a["slot"]); del act[i]
                if on_done is not None:                  # streaming unzip: the input's CPU tail starts once its segments are in
                    on_done(i, out[i])
    _sync(e)
    if log is not None:
        log.append(dict(slots=slots, spec=D, steps=steps, rows=rows_total, tokens=tok_total,
                        tokens_per_step=round(tok_total / max(steps, 1), 2), s=round(time.time() - t0, 2),
                        kv_mb_per_slot=round(c.bytes_per_slot() / 1e6, 1), adapt=adapt, gpu_calls_s=round(tg, 2),
                        host_s=round(time.time() - t0 - tg, 2), trace=trace,
                        prof={k: (round(v, 3) if isinstance(v, float) else v) for k, v in getattr(e, "prof", {}).items()} or None, first_step_s=round(first_step_s or 0, 3),
                        steady_s=round(qe[0], 2) if qe else None, steady_tokens=qe[1] if qe else None, steady_steps=qe[2] if qe else None,
                        drain_s=round(time.time() - t0 - qe[0], 2) if qe else None, drain_tokens=tok_total - qe[1] if qe else None))
    return out
