"""Decode ilogs-gpu-v12 containers (ilogs/engine_coder.py EngineCoder, written on an H100) on the Mac: the integer model
of xplat/iv2.py on MPS (or CPU) and the native range decoder (ilogs/native/range.c) on the CPU.

Exact by construction: the range decoder's only float is scaled(b, w) = (uint64)((b / 2^30) * w) in float64. It is
increasing in b, so for each stream the CPU finds b* = the largest b with scaled(b, w) <= position (31 float64 steps, the
same IEEE operations as range.c), the GPU finds the symbol s with cdf(s) <= b* < cdf(s + 1) by integer comparisons
(IntV2M.search), and range.c's decoders_accept narrows each stream to [cdf(s), cdf(s + 1)) and refuses (count 0) if the
code value is not inside: a wrong model, file or device shows up as an error, not as wrong tokens.

Container (ilogs/vllm_coder.py VllmCoder.compress_tokens_many): b"LPV1", 8-byte config fingerprint, varint tokens,
hoist flag byte, dedup copies (varint length + bytes, column format), frame2 (varint residual tokens + 1 for uniform
segments, else 0 and per-segment counts), then per segment varint(8 * bytes + padding) and the range-coded bytes.

    python xplat/iv2_unzip.py --native <dir holding ilogs/_native, dedup.py, hoist.py> --model <int-v2 model> \
        --tokenizer <tokenizer.json> --blobs <dir of *.lpv1 + index.json> [--device mps] [--batch 64]
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import iv2  # noqa: E402
MAXS = 0

MAGIC = b"LPV1"


def read_varint(data, pos):
    v = shift = 0
    while True:
        if pos >= len(data):
            raise ValueError("truncated container")
        b = data[pos]; pos += 1
        v |= (b & 0x7F) << shift; shift += 7
        if not b & 0x80:
            return v, pos


def parse(data, segment, D, hoist=True, dedup=True, frame2=True, cols=True):
    """-> dict(total, hflag, copies, segs=[(n, bytes, padding)], fp)."""
    if data[:4] != MAGIC:
        raise ValueError("not an LPV1 container")
    fp = bytes(data[4:12])
    total, pos = read_varint(data, 12)
    hflag = False
    if hoist:
        hflag = data[pos] == 1; pos += 1
    copies = None
    if dedup:
        nb, pos = read_varint(data, pos)
        if pos + nb > len(data):
            raise ValueError("truncated dedup copies")
        copies = (D.decode_copies_cols if cols else D.decode_copies)(bytes(data[pos:pos + nb])); pos += nb
        D.check_copies(copies, total)
    ns = None
    if frame2:
        r, pos = read_varint(data, pos)
        if r:
            ns = [min(segment, r - 1 - s) for s in range(0, r - 1, segment)]
    segs = []
    while pos < len(data):
        if ns is not None:
            if len(segs) >= len(ns):
                raise ValueError("trailing data")
            n = ns[len(segs)]
        else:
            n, pos = read_varint(data, pos)
        bits, pos = read_varint(data, pos)
        nbytes, padding = bits // 8, bits % 8
        if pos + nbytes > len(data):
            raise ValueError("truncated segment")
        segs.append((n, bytes(data[pos:pos + nbytes]), padding)); pos += nbytes
    if ns is not None and len(segs) != len(ns):
        raise ValueError("missing segments")
    return dict(total=total, hflag=hflag, copies=copies, segs=segs, fp=fp)


def bstar(win):
    """win float64 [n, 2] = (width, position) of each decoder -> int64 b* = max{b in [0, 2^30): (b / 2^30) * w < pos + 1}
    (scaled(b, w) <= pos with range.c's float64 scaled; scaled(0) = 0 <= pos and scaled(2^30) = w > pos)."""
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


def decode_segments(m, N, segs, start, batch, log=None, metal=None):
    """segs [(n, data, padding)] -> token lists, rows of `batch` segments in lockstep. metal: an iv2_metal.IV2Metal (the
    Metal decode step) instead of the torch forward."""
    out = [None] * len(segs)
    order = sorted(range(len(segs)), key=lambda i: -segs[i][0])          # similar lengths share a batch
    sync = torch.mps.synchronize if m.dev.type == "mps" else (lambda: None)
    for b0 in range(0, len(order), batch):
        idx = order[b0:b0 + batch]
        B, T = len(idx), max(segs[i][0] for i in idx)
        decs = [N.decoder_new(segs[i][1], segs[i][2]) for i in idx]
        ns = np.array([segs[i][0] for i in idx])
        toks = np.zeros((B, T), dtype=np.int64)
        cache = metal.new_cache(B, T + 1) if metal else m.new_cache(B, T + 1, ring=True)
        cur = torch.full((B, 1), start, dtype=torch.int64)
        win = np.zeros((B, 2), dtype=np.float64)
        t0 = time.time()
        for t in range(T):
            live = np.nonzero(ns > t)[0]
            ld = [decs[i] for i in live]
            if metal:
                Xh, _ = metal.step(cur[:, 0], cache, t)          # queued on the GPU; b* on the CPU meanwhile
                N.decoders_window(ld, win[:len(live)])
                key = np.zeros(B, dtype=np.int64)
                key[live] = bstar(win[:len(live)])
                r = metal.head_cdf(Xh, torch.from_numpy(key)).cpu().numpy()[live]
                s, lo, hi = r[:, 0], r[:, 1], r[:, 2]
            else:
                x = m.forward(cur, cache, t)
                lg = m.logits(x.view(B, -1)[torch.from_numpy(live).to(m.dev)] if len(live) < B else x.view(B, -1))
                N.decoders_window(ld, win[:len(live)])
                bs = torch.from_numpy(bstar(win[:len(live)]))
                s = m.search(lg, bs)
                lo, hi = m.bounds(lg, s)
                s, lo, hi = s.cpu().numpy(), lo.cpu().numpy(), hi.cpu().numpy()
            cnt = np.ones(len(live), dtype=np.int32)
            N.decoders_accept(ld, cnt, np.ascontiguousarray(lo, dtype=np.int64), np.ascontiguousarray(hi, dtype=np.int64))
            if (cnt != 1).any():
                raise ValueError(f"range decoder rejected the interval at token {t} of segment(s) "
                                 f"{[idx[i] for i in live[cnt != 1]]}: the model output differs from the zip side's")
            toks[live, t] = s
            nxt = np.zeros(B, dtype=np.int64); nxt[live] = s
            cur = torch.from_numpy(nxt)[:, None]
        sync()
        if log is not None:
            log.append(dict(rows=B, steps=T, tokens=int(ns.sum()), s=round(time.time() - t0, 2)))
        for r, i in enumerate(idx):
            out[i] = toks[r, :segs[i][0]].tolist()
    return out


_LAUNCH = {}                                       # IV_COUNT=1: Metal dispatches per kernel name (torch.mps.compile_shader libraries wrapped)
if os.environ.get("IV_COUNT") == "1":
    _cs = torch.mps.compile_shader

    class _CountLib:
        def __init__(self, lib):
            self._lib = lib

        def __getattr__(self, k):
            f = getattr(self._lib, k)
            if not callable(f):
                return f

            def g(*a, **kw):
                _LAUNCH[k] = _LAUNCH.get(k, 0) + 1
                return f(*a, **kw)
            return g
    torch.mps.compile_shader = lambda src: _CountLib(_cs(src))
REPLAY = int(os.environ.get("IV_REPLAY", "0"))      # probes/step_replay.py at this step (timing only; exits)
FAST_DETOK = os.environ.get("IV_FAST_DETOK", "1") == "1"   # ilogs v18.5 defaults: numpy detokenizer, streaming CPU tail (forked worker)
STREAM = os.environ.get("IV_STREAM", "1") == "1"
ORDERS = (32, 16, 8, 4, 2, 1)   # ilogs/vllm_coder.py _NgramDrafter.ORDERS (any drafter gives the same bytes)


WATCH = int(os.environ["IV_WATCH"]) if os.environ.get("IV_WATCH") else None   # debug: trace one segment's rows (first 40 tokens)


class MacStream:
    """ilogs v18.5 streaming unzip on the Mac (main's ilogs/unzip_stream.py, ILOGS_UNZIP_STREAM): main's _worker (pairs.expand,
    the incremental copy expander, fast_detok, gb_fields.Restorer, unhoist, one input at a time) runs in a forked process while
    the Metal decode goes on; on_done(job, tokens) collects each segment, and an input's events go to the worker once all its
    segments are in. Same functions as the batch tail, so the same strings. The worker is main's code, unchanged."""

    def __init__(self, gb, jobs, flags, fd, fast):
        import multiprocessing as mp
        import queue
        import threading
        from ilogs import unzip_stream as US
        n = len(gb["counts"])
        self.job_in = [i for i, _ in jobs]
        self.left = np.bincount(self.job_in, minlength=n).astype(np.int64)
        self.parts, self.texts, self.err = {}, [None] * n, None
        ctx = mp.get_context("fork")
        r1, w1 = ctx.Pipe(duplex=False)
        r2, w2 = ctx.Pipe(duplex=False)
        args = (gb["counts"], gb["copies"], gb.get("pair_dict"), gb["fields"], flags, fd, fast)

        def run():
            w1.close(); r2.close()
            try:
                US._worker(r1, w2, *args)
            except BaseException as e:  # noqa: BLE001
                import traceback
                w2.send(("error", traceback.format_exc()))
                raise SystemExit(1) from e

        t = time.time()
        self.proc = ctx.Process(target=run, daemon=True)
        self.proc.start()
        r1.close(); w2.close()
        self.tx, self.rx, self.q = w1, r2, queue.Queue()
        self.th = threading.Thread(target=self._recv, daemon=True); self.th.start()
        self.ts = threading.Thread(target=self._send, daemon=True); self.ts.start()
        self.stats = dict(fork_s=round(time.time() - t, 3), sent=0)
        for i in np.flatnonzero(self.left == 0):          # inputs without a coded segment
            self.q.put((int(i), np.zeros(0, dtype=np.int64))); self.stats["sent"] += 1

    def on_done(self, jj, toks):
        i = self.job_in[jj]
        self.parts.setdefault(i, {})[jj] = toks
        self.left[i] -= 1
        if self.left[i] == 0:
            ps = self.parts.pop(i)
            self.q.put((i, np.asarray([x for k in sorted(ps) for x in ps[k]], dtype=np.int64))); self.stats["sent"] += 1

    def _send(self):
        try:
            while True:
                m = self.q.get()
                self.tx.send(m)
                if m is None:
                    return
        except (BrokenPipeError, OSError):
            self.err = self.err or "streaming unzip worker pipe closed"

    def _recv(self):
        try:
            while True:
                m = self.rx.recv()
                if m is None:
                    return
                if m[0] == "error":
                    self.err = m[1]; return
                self.texts[m[0]] = m[1]
        except EOFError:
            self.err = self.err or "streaming unzip worker exited"

    def finish(self):
        t = time.time()
        self.q.put(None); self.ts.join(); self.th.join(); self.proc.join()
        self.stats["finish_wait_s"] = round(time.time() - t, 3)
        if self.err:
            raise RuntimeError("streaming unzip failed:\n" + self.err)
        if any(x is None for x in self.texts):
            raise RuntimeError("streaming unzip: missing texts")
        return self.texts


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
    nm (v20 n-gram mixture): dict(lam, segment): per predicting row the draft column and weight (xplat/nmix_mac.Tracker) go into
    both head_cdf calls."""
    HPL = bool(getattr(sys.modules.get(type(e).__module__), "HPLUMB", 0)) and getattr(e, "_pk", None) is not None
    D0 = D                                        # drafts per stream while most slots are busy
    D = max(D, D2 or 0)                           # D2: the cap once fewer than half the slots are alive (the drain)
    E = D + 1
    if mks is not None:
        assert D >= 1 and marker is not None, "splice markers need spec >= 1 (a marker step has two rows)"
    T = max(n + (len(mks[i]) if mks is not None else 0) for i, (n, _, _) in enumerate(segs))
    c = e.new_rcache(slots, T + E + 1, E)
    trk = None
    if nm is not None:
        import nmix_mac
        if e._pk is not None:
            inv_, ok_ = e._pk["inv"].cpu().numpy(), e._pk["ok"].cpu().numpy().astype(np.int8)
        else:
            inv_, ok_ = np.arange(e.m.V, dtype=np.int64), np.ones(e.m.V, np.int8)
        trk = nmix_mac.Tracker(slots, T, nm["segment"], nm["lam"], inv_, ok_)
        nmpush = {}
    dr = N.drafter_new(max(D, 1), np.array(ORDERS, dtype=np.int32)) if D else None
    order = sorted(range(len(segs)), key=lambda i: -segs[i][0])
    out = [None] * len(segs)
    act = {}                                     # stream -> dict(slot, dec, toks)
    free = list(range(slots))[::-1]
    use = np.zeros(slots, dtype=np.int64)          # segments started per slot (IV_FAILDUMP)
    pushed = {}
    win = np.zeros((slots, 2), dtype=np.float64)
    t0 = time.time(); steps = 0; rows_total = 0; tok_total = 0
    q = 0
    tg = 0.0                                      # seconds in GPU calls (enqueue + waits in the .cpu() reads)
    tsplit = dict(rows_enq=0.0, head1=0.0, head2=0.0)   # step_rows enqueue (no sync), head call 1 / 2 (enqueue + wait)
    trace = []                                    # every 512 steps: [step, s, streams alive, tokens so far, segments queued, mean position]
    mark = {}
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
            sl = free.pop(); use[sl] += 1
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
        for k, i in enumerate(ids):
            a = act[i]; p = len(a["toks"]); rem = segs[i][0] - p
            dk = int(nreal[k]) if dr is not None else 0                   # verify real drafts only,
            if adapt and dk:                                               # and per stream about as many as it accepts
                dk = min(dk, int(a["ema"]) + 1) if a["ema"] >= 0.25 else (1 if a["n"] % 8 == 0 else 0)
            dk = min(dk, dcap)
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
        if REPLAY and steps == REPLAY and cnt.any():   # probes/step_replay.py: this step's rows and head calls, timed by kernel group
            sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "probes"))
            import step_replay
            tt, tsl, tp = torch.tensor(rt), torch.tensor(rsl), torch.tensor(rp)

            def _run():
                x_ = e.step_rows(tt, tsl, tp, c)
                e.head_cdf(x_, key, 1, rows=rsel, dl=dl1).cpu()
                e.head_cdf(None, bs, 0, rows=rsel2, dl=dl2).cpu()
            step_replay.replay(e, _run, len(rt), int(sum(cnt)) + len(ids), steps)
        if WATCH is not None and WATCH in act and len(act[WATCH]["toks"]) <= 40:
            k = ids.index(WATCH); b0 = base[k]; nr = nrow[k]
            j1 = sum(n - 1 for n in nrow[:k])                       # its draft rows' offset in r1
            print("IV_WATCH", json.dumps(dict(step=steps, p=len(act[WATCH]["toks"]), k=k, streams=len(ids), rows=len(rt),
                  base=b0, nrow=nr, mk=mkr[k], rt=rt[b0 - mkr[k]:b0 + nr], rp=rp[b0 - mkr[k]:b0 + nr],
                  draft_iv=(r1[j1:j1 + nr - 1].tolist() if any(n > 1 for n in nrow) else []), acc=int(cnt[k]), search=r2[k].tolist())), flush=True)
        if WATCH is not None and WATCH in act and os.environ.get("IV_WATCH_P") and len(act[WATCH]["toks"]) == int(os.environ["IV_WATCH_P"]):
            k = ids.index(WATCH); row = int(rsel2[k])
            np.savez(os.environ.get("IV_WATCH_OUT", "/tmp/watch.npz"), xh=Xh[row].float().cpu().numpy(), acc=e._hacc[row].float().cpu().numpy(),
                     row=row, rows=len(rt), rt=np.array(rt), rp=np.array(rp), rsl=np.array(rsl), search=r2[k])
            print("IV_WATCH_OUT written row", row, flush=True)
        one = np.ones(len(ids), dtype=np.int32)
        try:
            N.decoders_accept(ld, one, np.ascontiguousarray(r2[:, 1]), np.ascontiguousarray(r2[:, 2]))
        except StopIteration:                     # a stream's code ran out: the CDFs differ from the encoder's somewhere
            fd = os.environ.get("IV_FAILDUMP")
            if fd:                                # every live stream: segment index, length, tokens decoded, slot reuse
                json.dump(dict(step=steps, B=slots, spec=D, streams=[dict(seg=int(i), n=int(segs[i][0]), decoded=len(act[i]["toks"]),
                          pos=len(act[i]["toks"]) + act[i]["nm"], markers=act[i]["mk"][:-1], slot=act[i]["slot"],
                          slot_use=int(use[act[i]["slot"]]), toks=[int(t) for t in act[i]["toks"]]) for i in ids]), open(fd, "w"))
                print("IV_FAILDUMP written:", fd, flush=True)
            raise
        if (one != 1).any():
            raise ValueError("range decoder rejected a searched interval: GPU search and CPU arithmetic disagree")
        steps += 1
        if MAXS and steps in (1000, MAXS):
            torch.mps.synchronize(); mark[steps] = (time.time(), tok_total)
            if steps == MAXS:
                (t1, k1), (t2, k2) = mark[1000], mark[MAXS]
                print("IV2_MAXSTEPS", json.dumps(dict(steps=MAXS, ms_per_step=round(1000 * (t2 - t1) / (MAXS - 1000), 3),
                                                       tok_s=round((k2 - k1) / (t2 - t1), 1), alive=len(ids),
                                                       mean_pos=round(sum(len(act[i]["toks"]) for i in ids) / max(len(ids), 1)),
                                                       rows_per_step=round(rows_total / steps, 1), tokens_per_step=round(tok_total / steps, 1),
                                                       host_s=round(time.time() - t0 - tg, 2), gpu_calls_s=round(tg, 2),
                                                       split_ms_per_step={k: round(1000 * v / steps, 3) for k, v in tsplit.items()},
                                                       prof={k: (round(v, 3) if isinstance(v, float) else v) for k, v in getattr(e, "prof", {}).items()} or None,
                                                       launches=dict(_LAUNCH) or None)), flush=True)
                if os.environ.get("IV_DUMP"):
                    json.dump([act[i]["toks"] for i in ids], open(os.environ["IV_DUMP"], "w"))
                sys.exit(0)
        if steps == 1:
            torch.mps.synchronize(); first_step_s = time.time() - t0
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
    torch.mps.synchronize()
    if log is not None:
        log.append(dict(slots=slots, spec=D, steps=steps, rows=rows_total, tokens=tok_total,
                        tokens_per_step=round(tok_total / max(steps, 1), 2), s=round(time.time() - t0, 2),
                        kv_mb_per_slot=round(c.bytes_per_slot() / 1e6, 1), adapt=adapt, gpu_calls_s=round(tg, 2),
                        host_s=round(time.time() - t0 - tg, 2), trace=trace,
                        prof={k: (round(v, 3) if isinstance(v, float) else v) for k, v in getattr(e, "prof", {}).items()} or None, first_step_s=round(first_step_s or 0, 3),
                        steady_s=round(qe[0], 2) if qe else None, steady_tokens=qe[1] if qe else None, steady_steps=qe[2] if qe else None,
                        drain_s=round(time.time() - t0 - qe[0], 2) if qe else None, drain_tokens=tok_total - qe[1] if qe else None))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--native", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--blobs", required=True)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--batch", type=int, default=1024)   # Mac v20 16K slot sweep (t198-t202): all PairLogs 384 735.6 s, 768 698.1, 1024 667.4; mix_170 768 1506.6, 1024 1467.3, 1536 1464.1; steady peaks ~1-1.5K slots. Long-window / big models: pass by memory
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--torch", action="store_true", help="the torch forward instead of the Metal decode kernels")
    ap.add_argument("--no-selfcheck", action="store_true")
    ap.add_argument("--no-adapt", action="store_true", help="spec: always verify every real draft")
    ap.add_argument("--spec", type=int, default=-1, help="rows mode with slot refill and D drafts per step (-1: lockstep)")
    ap.add_argument("--force-selfcheck", action="store_true", help="rerun the self-check even if this setup passed before")
    ap.add_argument("--max-steps", type=int, default=0, help="timing probe: stop after this many steps (ms/step over steps 1000..N; IV_DUMP=path writes the live streams' tokens)")
    ap.add_argument("--spec-drain", type=int, default=None, help="draft cap once fewer than half the slots are alive (default: --spec)")
    ap.add_argument("--k4", action="store_true", help="K4 global keys (also on when the index config has k4)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    global MAXS
    MAXS = a.max_steps
    sys.path.insert(0, a.native)
    from ilogs import _native as N, dedup as D, hoist as Hm
    from tokenizers import Tokenizer
    idx = json.load(open(os.path.join(a.blobs, "index.json")))
    seg, start = int(idx["segment"]), int(idx["start"])
    tok = Tokenizer.from_file(a.tokenizer)
    # every coded id must detokenize to text: a tokenizer.json without the model's added tokens (Qwen3's <think> / </think>,
    # 151667 / 151668, live only in tokenizer_config.json) decodes them to "" and gives a silently wrong text (2026-12-10, 0232.txt).
    # Use the HF backend tokenizer (AutoTokenizer(...).backend_tokenizer.to_str()), as the H100 decodes with.
    empty = [i for i, t in enumerate(tok.decode_batch([[i] for i in range(151669)], skip_special_tokens=False)) if t == ""]
    if empty:
        sys.exit(f"tokenizer {a.tokenizer}: ids {empty[:8]} ({len(empty)}) decode to empty text; export the HF backend tokenizer")
    k4 = a.k4 or str(idx.get("config", {}).get("k4", "0")) in ("1", "True") or bool(idx.get("k4"))
    t0 = time.time()
    if a.no_selfcheck:
        m, path, sc = iv2.load_model(a.model, a.device, k4=k4), ("torch" if a.torch or a.device != "mps" else "metal"), None
    else:
        import iv2_selfcheck
        m, path, sc = iv2_selfcheck.load(a.model, a.device, force=a.force_selfcheck, k4=k4)
        if a.torch and path == "metal":
            path = "torch"
    t_load = time.time() - t0
    print(f"model load + self-check {t_load:.1f} s; path {path} on {m.dev} (self-check {sc} s){' K4' if k4 else ''}", flush=True)
    only = {o.removesuffix(".lpv1") for o in a.only} if a.only else None
    if only and only - {f["name"] for f in idx["files"]}:
        sys.exit(f"--only: not in the index: {sorted(only - {f['name'] for f in idx['files']})}")
    files = [f for f in idx["files"] if not only or f["name"] in only]
    t0 = time.time()
    phases = {}
    gb = None
    if idx.get("gb"):                                    # v15 GB archive: one file, residual bodies per input, global copies
        import gb_expand
        if only:
            sys.exit("--only: not with a GB archive (the copies span all inputs)")
        if getattr(m, "pairs", None):                    # v5 (compact) archives look the shared pair dictionary up while parsing
            from ilogs import pairs as PR
            _md = m.pair_dict
            def _find0(sha, n):
                if n > len(_md) or PR.sha8(_md[:n]) != sha:
                    raise ValueError("the archive's pair dictionary is not the model's")
                return _md[:n]
            PR.find_shared = _find0
        os.environ.setdefault("GB5_SEGMENT", str(seg))
        gb = gb_expand.parse_gb(open(os.path.join(a.blobs, idx["gb"]), "rb").read(), D, getattr(m, "Vid", m.V))   # ids: base + n with pairs
        if gb.get("segment"):                            # size-tier archive (version 6): its own segment length
            seg = gb["segment"]
        if gb["gains"]:                                  # v16: per-archive norm gains, added to the loaded model's G tensors
            gb_expand.apply_gains(m, gb["gains"])
            print(f"archive gains: {len(gb['gains'])} tensors", flush=True)
        if gb["pairs"] is not None:                      # token pairs (flag 64; ilogs/pairs.py): the model's own dictionary, trained rows
            from ilogs import pairs as PR
            if not getattr(m, "pairs", None):
                sys.exit("GB archive with token pairs: the model has no pair rows")
            md = m.pair_dict
            def _find(sha, n):                            # dictionary mode 1 names it by sha8 of its first n rows: the model's
                if n > len(md) or PR.sha8(md[:n]) != sha:
                    raise ValueError("the archive's pair dictionary is not the model's")
                return md[:n]
            PR.find_shared = _find
            pr, pseg, prule, mkp = gb["pairs_decoded"] if gb.get("pairs_decoded") else PR.decode_record(gb["pairs"])   # v5: read by gb_compact
            if prule != "file" or len(pr) != m.NP:        # rows other than the file's (rules a / mean / c1) or a shorter dictionary: not ported
                sys.exit(f"pair rule {prule} with {len(pr)} pairs: this decoder supports the int file's trained rows (rule file, n {m.NP})")
            gb["pair_dict"], gb["pair_mk"] = pr, mkp
            print(f"token pairs: {len(pr)}, segments by {pseg}", flush=True)
        if len(gb["bodies"]) != len(files):
            raise ValueError("GB archive and index disagree on the number of inputs")
        cs = [parse(MAGIC + gb["fp"] + b, seg, D, dedup=False) for b in gb["bodies"]]
    else:
        cs = [parse(open(os.path.join(a.blobs, f["name"] + ".lpv1"), "rb").read(), seg, D) for f in files]
    phases["parse_s"] = round(time.time() - t0, 3)
    jobs = [(i, s) for i, c in enumerate(cs) for s in c["segs"]]          # every segment of every file in one batch
    log = []
    metal = None
    if path == "metal":
        import iv2_metal
        t1 = time.time()
        metal = iv2_metal.IV2Metal(m)
        phases["engine_init_s"] = round(time.time() - t1, 3)
        if gb is not None and gb["present"] is not None:
            (metal.set_vpack if gb["vpack"] else metal.set_vmask)(gb["present"])
    if gb is not None and gb["present"] is not None and metal is None:
        sys.exit("GB archive with a vocabulary mask: the Metal path only")
    mks = None
    if gb is not None and gb["marker"] is not None:      # splice markers: per input from the copies, then per segment
        if metal is None or a.spec < 1:
            sys.exit("GB archive with splice markers: needs the Metal path and --spec >= 1")
        mi = gb_expand.markers(gb_expand.keep_from(gb["copies"], sum(gb["counts"])), np.concatenate([[0], np.cumsum(gb["counts"])]).astype(np.int64))
        if gb.get("pair_dict") is not None:              # marker token positions -> event positions (pairs packed before each)
            mi = PR.unzip_mk(mi, gb["pair_mk"])
        mks, done = [], {}
        for i, (n, _, _) in jobs:
            s0 = done.get(i, 0); done[i] = s0 + n
            mm = mi[i]; mks.append(mm[(mm >= s0) & (mm < s0 + n)] - s0)
    fd = None
    if FAST_DETOK:                                       # ilogs v18.5 ILOGS_FAST_DETOK: main's numpy detokenizer (decode_batch where it does not apply)
        from ilogs import fast_detok
        try:
            fd = fast_detok.FastDetok(tok)
        except ValueError:
            fd = None
    sm = None
    if STREAM and gb is not None and fd is not None and metal is not None and a.spec >= 0 and all(c["copies"] is None for c in cs):
        sm = MacStream(gb, jobs, [bool(c["hflag"]) for c in cs] if any(c["hflag"] for c in cs) else None, fd, tok)
        phases["stream_fork_s"] = sm.stats["fork_s"]
    nm = None
    if gb is not None and gb.get("nmix"):              # v20: n-gram draft mixture table (main ilogs/ngram_mix.py TABLES)
        from ilogs import ngram_mix as NMX
        nm = dict(lam=NMX.table(gb["nmix"]), segment=seg)
        if metal is None or a.spec < 0:
            sys.exit("n-gram mixture archives: the Metal rows decoder (--spec >= 0) only")
        print(f"n-gram mixture: table {gb['nmix']}", flush=True)
    if metal is not None and a.spec >= 0:
        parts = decode_spec(metal, N, [s for _, s in jobs], start, a.batch, a.spec, log, not a.no_adapt, mks, gb["marker"] if mks is not None else None, a.spec_drain,
                            on_done=sm.on_done if sm is not None else None, nm=nm)
    else:
        parts = decode_segments(m, N, [s for _, s in jobs], start, a.batch, log, metal)
    t_model = time.time() - t0
    t2 = time.time()
    res = []
    rs = []
    stexts = sm.finish() if sm is not None else None     # streaming: the worker's texts (tokens per input from the counts)
    if sm is not None:
        phases["stream"] = sm.stats
    for i, c in enumerate(cs if stexts is None else []):
        r = [x for (j, _), p in zip(jobs, parts) if j == i for x in p]
        if c["copies"] is not None:
            r = D.expand(r, c["copies"], total=c["total"])
        if len(r) != c["total"]:
            raise ValueError("token count mismatch")
        if gb is not None and gb.get("pair_dict") is not None:   # events -> residual tokens, before the copies are spliced in
            r = PR.expand(r, gb["pair_dict"]).tolist()
        rs.append(r)
    if stexts is not None:
        rs = [range(n) for n in gb["counts"]]               # token counts only (IV_DUMPFAIL needs IV_STREAM=0)
        texts = stexts
    elif gb is not None:                                 # residuals of all inputs -> the archive's token stream -> inputs
        G = gb_expand.expand(np.fromiter((x for r in rs for x in r), dtype=np.int32, count=sum(map(len, rs))), gb["copies"], sum(gb["counts"]))
        rs = gb_expand.split(G, gb["counts"])
    if stexts is None:
        if fd is not None:
            texts = [fd.decode(np.asarray(r, dtype=np.int64)) for r in rs]
            miss = [k for k, t in enumerate(texts) if t is None]
            for k, t in zip(miss, tok.decode_batch([list(rs[k]) for k in miss], skip_special_tokens=False)):
                texts[k] = t
        else:
            texts = tok.decode_batch([list(r) for r in rs], skip_special_tokens=False)
    if stexts is None and gb is not None and gb["fields"] is not None:     # typed-field side streams back in, before unhoist (ilogs gb_fields.restore)
        from ilogs import gb_fields
        texts = gb_fields.restore(texts, gb["fields"])
    for i, (f, c) in enumerate(zip(files, cs)):
        r = rs[i]
        text = texts[i]
        if c["hflag"] and stexts is None:               # the streaming worker unhoists itself
            text = Hm.unhoist(text)
        ok = hashlib.sha256(text.encode()).hexdigest() == f["coded_sha256"]
        if not ok and os.environ.get("IV_DUMPFAIL"):    # debug: a failing input's decoded tokens (ids only, no text)
            np.save(os.path.join(os.environ["IV_DUMPFAIL"], f"fail_{f['name']}.npy"), np.asarray(r, dtype=np.int32))
            ks = [k for k, (j, _) in enumerate(jobs) if j == i]      # this input's segments: global index and residual tokens
            np.savez(os.path.join(os.environ["IV_DUMPFAIL"], f"fail_{f['name']}_segs.npz"), segs=np.array(ks),
                     **{f"s{k}": np.asarray(parts[k], dtype=np.int32) for k in ks})
        res.append(dict(name=f["name"], ok=ok, bytes=f["coded_bytes"], ratio=f.get("ratio"), tokens=len(r),
                        coded_tokens=sum(s[0] for s in c["segs"]), segments=len(c["segs"])))
        print(res[-1], flush=True)
    dt = time.time() - t0
    phases["expand_detok_check_s"] = round(time.time() - t2, 3)
    ntok = sum(r["coded_tokens"] for r in res)
    summ = dict(files=len(res), coded_tokens=ntok, s=round(dt, 2), tokens_per_s=round(ntok / dt, 1), path=path,
                selfcheck_s=sc, load_s=round(t_load, 2), phases=phases, selfcheck_pct=None if not sc or not res else round(100 * sc / dt, 2), batches=log)
    print(summ, flush=True)
    print("IV2_UNZIP_ALL_OK" if res and all(r["ok"] for r in res) else "IV2_UNZIP_FAIL")
    if a.out:
        json.dump(dict(device=str(m.dev), metal=metal is not None, batch=a.batch, torch=torch.__version__, summary=summ, files=res),
                  open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
