"""The Mac rows decoder (Metal engine, ilogs.mac.metal.IV2Metal; range decoder ilogs._native on the CPU).

Exact by construction: the range decoder's only float is scaled(b, w) = (uint64)((b / 2^30) * w) in float64. It is increasing
in b, so for each stream the CPU finds b* = the largest b with scaled(b, w) <= position (bstar: 31 float64 steps, the same IEEE
operations as range.c), the GPU finds the symbol s with cdf(s) <= b* < cdf(s + 1) by integer comparisons (head_cdf mode 0), and
range.c's decoders_accept narrows each stream to [cdf(s), cdf(s + 1)) and refuses if the code value is not inside: a wrong
model, file or device shows up as an error, not as wrong tokens. Ported from research/compress/xplat/iv2_unzip.py.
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
    step_np = getattr(e, "step_rows_np", None)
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
    dr = N.drafter_new(max(D, 1), np.array(ORDERS, dtype=np.int32)) if D else None
    order = sorted(range(len(segs)), key=lambda i: -segs[i][0])
    out = [None] * len(segs)
    act = {}                                     # stream -> its range decoder (activation order)
    h = (slots + 1) // 2                         # slots alternating between the halves (the CPU engine's halves are on two
    free = [s for i in range(h) for s in (i, h + i) if s < slots][::-1]   # NUMA nodes: cpu_kern.numa_place; same bytes)
    # per-stream state in arrays (stream i = segs[i]); each active stream's tokens in its slot's row of TB. The rows,
    # draft keys and token appends of a step are built with numpy over the active streams (ids, in activation order: the
    # same rows, drafts and step count as a per-stream loop; ~2 ms a step of host Python at 121 streams before)
    S_ = len(segs)
    segn = np.array([s[0] for s in segs], dtype=np.int64)
    Lt = np.zeros(S_, np.int64)                   # tokens decoded
    PU = np.zeros(S_, np.int64)                   # tokens pushed to the drafter
    NMP = np.zeros(S_, np.int64)                  # tokens pushed to the n-gram mixture tracker
    ema = np.zeros(S_, np.float64)
    ncnt = np.zeros(S_, np.int64)                 # steps taken (draft probe)
    nmk = np.zeros(S_, np.int64)                  # markers fed
    slot_of = np.zeros(S_, np.int64)
    BIG = 1 << 40
    mk0 = np.full(S_, BIG, np.int64)              # the stream's next marker index and the one after it
    mk1 = np.full(S_, BIG, np.int64)
    mkl = {}
    TB = np.zeros((slots, int(segn.max()) + 1 if S_ else 1), dtype=np.int64)
    win = np.zeros((slots, 2), dtype=np.float64)
    t0 = time.time(); steps = 0; rows_total = 0; tok_total = 0
    q = 0
    tg = 0.0                                      # seconds in GPU calls (enqueue + waits in the .cpu() reads)
    tsplit = dict(rows_enq=0.0, head1=0.0, head2=0.0)   # step_rows enqueue (no sync), head call 1 / 2 (enqueue + wait)
    trace = []                                    # every 512 steps: [step, s, streams alive, tokens so far, segments queued, mean position]
    qe = None                                     # (s, tokens, steps) when the queue first empties: steady phase before, drain after
    first_step_s = None

    def gather(cnt_):
        """cnt_ int64 [n] -> (j, o) over the flat pieces o = 0 .. cnt_[j] - 1 of every j in order"""
        tot = int(cnt_.sum())
        kk = np.repeat(np.arange(len(cnt_)), cnt_)
        off = np.arange(tot) - np.repeat(np.cumsum(cnt_) - cnt_, cnt_)
        return kk, off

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
            act[i] = N.decoder_new(segs[i][1], segs[i][2])
            slot_of[i] = sl; Lt[i] = 0; PU[i] = 0; NMP[i] = 0; ema[i] = float(D); ncnt[i] = 0; nmk[i] = 0
            if mks is not None:
                mkl[i] = mks[i].tolist() + [BIG, BIG]
                mk0[i], mk1[i] = mkl[i][0], mkl[i][1]
            new.append(sl)
        if new:
            c.reset(new)
        if q >= len(order) and qe is None:
            qe = (time.time() - t0, tok_total, steps)
        if not act:
            break
        ids = list(act)
        n_ = len(ids)
        I = np.array(ids, dtype=np.int64)
        sl_ = slot_of[I]
        p = Lt[I]
        if dr is not None:
            sids = I.astype(np.int32)
            cn = p - PU[I]
            kk, off = gather(cn)
            flat = TB[sl_[kk], PU[I][kk] + off].astype(np.int32)
            offs = np.concatenate([[0], np.cumsum(cn)]).astype(np.int64)
            PU[I] = p
            drafts = np.empty((n_, max(D, 1)), dtype=np.int64); nreal = np.empty(n_, dtype=np.int32)
            N.drafter_step(dr, sids, flat, offs, drafts, nreal)
            drafts[np.arange(max(D, 1))[None, :] >= nreal[:, None]] = start
            dk = nreal.astype(np.int64)
        else:
            dk = np.zeros(n_, np.int64)
        rem = segn[I] - p
        dcap = D if 2 * n_ < slots else D0                                                                 # per stream: 1 on a marker step
        e_ = ema[I]
        if adapt:                                                     # verify real drafts only, and per stream about as many as it accepts
            dk = np.where(dk > 0, np.where(e_ >= 0.25, np.minimum(dk, e_.astype(np.int64) + 1), (ncnt[I] % probe == 0).astype(np.int64)), dk)
        dk = np.minimum(dk, dcap)
        if crit and q >= len(order):              # crit: the steps the slowest stream still needs at its accept rate; a stream
            hz = float((rem / (1.0 + np.maximum(e_, 0.0))).max())     # with fewer tokens left than that ends in time without drafts
            dk[rem < hz] = 0
        ncnt[I] += 1
        m0, m1 = mk0[I], mk1[I]
        mk = (m0 == p).astype(np.int64)
        dk = np.minimum(dk, np.where(mk == 1, m1, m0) - 1 - p)       # no draft at or past the next marker
        ne = np.minimum(np.minimum(E - mk, rem), 1 + dk)              # predicting rows
        pos = p + nmk[I]
        cr = mk + ne                                                  # rows of the stream: [tok, marker?, drafts..]
        rs0 = np.cumsum(cr) - cr
        base = rs0 + mk
        nrow = ne
        R_ = int(cr.sum())
        kr = np.repeat(np.arange(n_), cr)
        within = np.arange(R_) - rs0[kr]
        rt = np.empty(R_, np.int64)
        rt[rs0] = np.where(p == 0, start, TB[sl_, np.maximum(p - 1, 0)])
        if mk.any():
            rt[rs0[mk == 1] + 1] = marker
        dsel = within >= 1 + mk[kr]
        if dsel.any():
            rt[dsel] = drafts[kr[dsel], within[dsel] - mk[kr[dsel]] - 1]
        rsl = sl_[kr]
        rp = pos[kr] + within
        rows_total += R_
        if trk is not None:                           # per predicting row: (packed draft, L) of the event it predicts
            newset = set(new)
            cm_ = [TB[sl_[k], NMP[i]:p[k]].tolist() for k, i in enumerate(ids)]
            sp_ = [rt[base[k] + 1:base[k] + nrow[k]].tolist() for k in range(n_)]
            NDR, NLM, nroff = trk.step(sl_.tolist(), [int(slot_of[i] in newset and NMP[i] == 0) for i in ids],
                                       p.tolist(), cm_, sp_, nrow.tolist())
            NMP[I] = p
        g0 = time.perf_counter()
        Xh = step_np(rt, rsl, rp, c) if step_np is not None else e.step_rows(torch.from_numpy(rt), torch.from_numpy(rsl), torch.from_numpy(rp), c)
        tg += time.perf_counter() - g0; tsplit["rows_enq"] += time.perf_counter() - g0
        ld = [act[i] for i in ids]
        cnt = (nrow - 1).astype(np.int32)
        hx = Xh                                       # the head matmul runs once, in the first head_cdf call
        if cnt.any():
            kc, oc = gather(cnt.astype(np.int64))
            rsel_np = base[kc] + oc
            key_np = rt[rsel_np + 1]
            g0 = time.perf_counter()
            dl1 = None
            if trk is not None:
                ix = np.asarray(nroff, np.int64)[kc] + oc
                dl1 = torch.from_numpy(np.stack([NDR[ix], NLM[ix]], 1))
            if HPL:
                r1 = e.head_cdf_np(hx, key_np, 1, rsel_np, None if dl1 is None else dl1.numpy())
            else:
                r1 = e.head_cdf(hx, torch.from_numpy(key_np), 1, rows=torch.from_numpy(rsel_np), dl=dl1).cpu().numpy()
            hx = None
            tg += time.perf_counter() - g0; tsplit["head1"] += time.perf_counter() - g0
            N.decoders_accept(ld, cnt, np.ascontiguousarray(r1[:, 1]), np.ascontiguousarray(r1[:, 2]))
        N.decoders_window(ld, win[:n_])
        bs = bstar(win[:n_])
        rsel2 = base + cnt
        g1 = time.perf_counter()
        dl2 = None
        if trk is not None:
            ix2 = np.asarray(nroff, np.int64)[:n_] + cnt
            dl2 = torch.from_numpy(np.stack([NDR[ix2], NLM[ix2]], 1))
        if HPL:
            r2 = e.head_cdf_np(hx, bs, 0, rsel2, None if dl2 is None else dl2.numpy())
        else:
            r2 = e.head_cdf(hx, torch.from_numpy(bs), 0, rows=torch.from_numpy(rsel2), dl=dl2).cpu().numpy()
        tg += time.perf_counter() - g1; tsplit["head2"] += time.perf_counter() - g1
        one = np.ones(n_, dtype=np.int32)
        N.decoders_accept(ld, one, np.ascontiguousarray(r2[:, 1]), np.ascontiguousarray(r2[:, 2]))   # StopIteration: a stream's code ran out (CDFs differ from the encoder's)
        if (one != 1).any():
            raise ValueError("range decoder rejected a searched interval: GPU search and CPU arithmetic disagree")
        steps += 1
        if steps == 1:
            _sync(e); first_step_s = time.time() - t0
        if steps % 512 == 0:
            trace.append([steps, round(time.time() - t0, 2), n_, tok_total, len(order) - q,
                          round(float((Lt[I] + nmk[I]).sum()) / max(n_, 1))])   # mean cache position
        c64 = cnt.astype(np.int64)                    # accepted drafts, then the searched token
        ka, oa = gather(c64)
        TB[sl_[ka], p[ka] + oa] = rt[base[ka] + 1 + oa]
        TB[sl_, p + c64] = r2[:, 0]
        ema[I] = np.where(nrow > 1, 0.8 * e_ + 0.2 * c64, e_)
        Lt[I] = p + c64 + 1; tok_total += int(c64.sum()) + n_
        if mk.any():
            for k in np.flatnonzero(mk):
                i = ids[k]; nmk[i] += 1
                mk0[i], mk1[i] = mkl[i][nmk[i]], mkl[i][nmk[i] + 1]
        for k in np.flatnonzero(Lt[I] >= segn[I]):
            i = ids[k]
            out[i] = TB[sl_[k], :segn[i]].tolist()
            free.append(int(sl_[k])); del act[i]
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
