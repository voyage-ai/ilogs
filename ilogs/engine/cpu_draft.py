"""Multiprocess CPU drafter for speculative unzip (specx task 4): context-keyed draft chains with calibrated scores.

Shared memory (multiprocessing.shared_memory, numpy views; one writer per region, no locks):
  tok   int32 [L]        mirror of the decoder's GPU token log (gpu_range.GpuRange.tok), filled by the main process
  off   int64 [S + 1]    stream offsets in the log;   n  int64 [S]  decoded tokens per stream (published counts)
  ctl   int64 [8]        ctl[0] epoch (bumped by the main process after it publishes new tokens), ctl[1] stop
  key   int64 [O, T]     the draft table: per order o and hash slot (gpu_draft._slot of the window hash, T = 2^tbits),
  dtok  int32 [O, T, DM] the window's key, its best continuation path (DM tokens) and the calibrated
  dsc   float32 [O, T, DM] cumulative score (estimated P(the first j + 1 tokens are accepted))
  dirty int64 [W, DR]    per worker ring of table rows it rewrote; pub int64 [W, 4]: published count, epochs done, busy ns, entries
Worker w owns the hash slots with slot % W == w (its own windows only: no write conflicts). Per epoch it reads the new
tokens of every stream, inserts each new window occurrence (orders ORDERS) into its occurrence chains, and for every
window whose newest occurrence now has DEPTH tokens of continuation (or reached its stream's end) it first scores the
old entry against that continuation (online calibration, buckets of order x depth x count / parent count x count) and
then rebuilds the entry from the window's NOCC most recent occurrences (a trie of their continuations, best child per
level). The GPU reads entries by the hash of its fresh context (research/compress/ilogs_research/specx/engine.py), so the table may lag.
Torn entries (main copying while a worker writes) only give drafts that fail verification; they never change bits.
Workers are forked once and reused across decodes (reset); they inherit the segments' mappings, so nothing attaches by name.
"""
import os, time
from multiprocessing import get_context, shared_memory

import numpy as np
import numba as nb

ORDERS = np.array([32, 16, 8, 6, 4, 3, 2, 1], np.int64)
DM = 7
NOB, DEPB, FRB, CNB = 8, 8, 8, 6


@nb.njit(cache=True, inline="always")
def ghash(tok, a, m):
    """gpu_draft._hash: h = h * 1000003 + t + 1 over tok[a:a+m] (int64 wrap), 0 -> 1."""
    h = np.int64(0)
    for j in range(m):
        h = h * np.int64(1000003) + np.int64(tok[a + j]) + np.int64(1)
    return np.int64(1) if h == 0 else h


@nb.njit(cache=True, inline="always")
def gslot(key, mask):
    """gpu_draft._slot (draft.c mix())."""
    x = key ^ ((key >> np.int64(33)) & np.int64(2147483647))
    x = x * np.int64(-49064778989728563)
    x = x ^ ((x >> np.int64(33)) & np.int64(2147483647))
    return x & mask


@nb.njit(cache=True, inline="always")
def _bk(oi, d, cnt, pcnt):
    fr = min(int(8.0 * cnt / pcnt), 7) if pcnt > 0 else 7
    cb = 0 if cnt <= 1 else (1 if cnt == 2 else (2 if cnt <= 4 else (3 if cnt <= 8 else (4 if cnt <= 16 else 5))))
    return ((oi * DEPB + min(d, DEPB - 1)) * FRB + fr) * CNB + cb


@nb.njit(cache=True)
def work_epoch(w, W, tok, off, n, seen, key, dtok, dsc, dirty, pub, lkey, lpos, prev, hits, trials, orders, mask, NOCC, DEPTH,
               t_tok, t_par, t_cnt, t_fc, t_ns, path):
    """One epoch of worker w: windows of new tokens, then entry rebuilds. Returns entries rebuilt."""
    S = len(n)
    O = len(orders)
    DR = dirty.shape[1]
    built = 0
    for s in range(S):
        ns = n[s]
        if ns <= seen[s]:
            continue
        a = off[s]
        for q in range(seen[s], ns):  # token q (stream index) is now known: windows ending before q get occurrence q
            for o in range(O):
                m = orders[o]
                if q < m:
                    continue
                k = ghash(tok, a + q - m, m)
                sl = gslot(k, mask)
                if sl % W != w:
                    continue
                if lkey[o, sl] == k:
                    prev[o, a + q] = lpos[o, sl]
                else:
                    prev[o, a + q] = -1
                lkey[o, sl] = k; lpos[o, sl] = a + q
        # rebuild windows whose occurrence at qe now has DEPTH tokens of continuation (or the stream ended)
        lo = max(seen[s] - DEPTH, 0)
        for qe in range(lo, ns):
            if qe + DEPTH > ns and ns < off[s + 1] - off[s] - 1:
                continue
            if qe + DEPTH <= seen[s]:
                continue
            for o in range(O):
                m = orders[o]
                if qe < m:
                    continue
                k = ghash(tok, a + qe - m, m)
                sl = gslot(k, mask)
                if sl % W != w or lkey[o, sl] != k:
                    continue
                # calibration: the old entry's path vs this occurrence's continuation
                if key[o, sl] == k:
                    for d in range(DM):
                        if qe + d >= ns:
                            break
                        if dtok[o, sl, d] < 0:
                            break
                        # bucket of the old node is not stored: use its score bucket proxy (order, depth, frac 7, count 0)
                        b = _bk(o, d, 1, 1)
                        trials[b] += 1.0
                        if dtok[o, sl, d] == tok[a + qe + d]:
                            hits[b] += 1.0
                        else:
                            break
                # trie over the NOCC most recent occurrences with a continuation
                nt = 1
                t_par[0] = -1; t_cnt[0] = 0; t_fc[0] = -1; t_ns[0] = -1
                qq = lpos[o, sl]
                nocc = 0
                while qq >= 0 and nocc < NOCC:
                    ss = 0  # stream of qq: by binary search over off
                    lo_, hi_ = 0, S
                    while hi_ - lo_ > 1:
                        md = (lo_ + hi_) // 2
                        if off[md] <= qq:
                            lo_ = md
                        else:
                            hi_ = md
                    ss = lo_
                    end = off[ss] + n[ss]
                    if qq < end:
                        nocc += 1
                        t_cnt[0] += 1
                        cur = 0
                        for d in range(DM):
                            p = qq + d
                            if p >= end:
                                break
                            tk = tok[p]
                            c = t_fc[cur]
                            while c >= 0 and t_tok[c] != tk:
                                c = t_ns[c]
                            if c < 0:
                                c = nt; nt += 1
                                t_tok[c] = tk; t_par[c] = cur; t_cnt[c] = 0; t_fc[c] = -1
                                t_ns[c] = t_fc[cur]; t_fc[cur] = c
                            t_cnt[c] += 1
                            cur = c
                    qq = prev[o, qq]
                # best path (most supported child), scored by the calibration
                cur = 0; sc = 1.0
                for d in range(DM):
                    c = t_fc[cur]; best = -1; bc = 0
                    while c >= 0:
                        if t_cnt[c] > bc:
                            bc = t_cnt[c]; best = c
                        c = t_ns[c]
                    if best < 0:
                        dtok[o, sl, d] = -1; dsc[o, sl, d] = 0.0
                        for d2 in range(d + 1, DM):
                            dtok[o, sl, d2] = -1; dsc[o, sl, d2] = 0.0
                        break
                    b = _bk(o, d, 1, 1)
                    p_ = hits[b] / trials[b]
                    # support: the share of occurrences that agree, shrunk toward the bucket rate
                    p_ = p_ * (0.5 + 0.5 * t_cnt[best] / t_cnt[cur])
                    sc *= p_
                    dtok[o, sl, d] = t_tok[best]; dsc[o, sl, d] = sc
                    cur = best
                key[o, sl] = k
                i = pub[w, 0]
                dirty[w, i % DR] = o * (mask + 1) + sl
                pub[w, 0] = i + 1
                built += 1
        seen[s] = ns
    return built


def worker(w, W, ar, tbits, NOCC, DEPTH):
    """Worker w (a forked child): ar are the parent's numpy views of the shared segments (MAP_SHARED mappings are inherited by
    fork, so no attach by name: no race with an unlink and no resource-tracker traffic). ctl[2] is the generation: on a new one
    (CpuDrafter.reset, the next decode) the worker drops its occurrence state and acknowledges in ack[w]. It exits on ctl[1]
    or when its parent is gone."""
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    ppid = os.getppid()
    L = ar["tok"].shape[0]; S = ar["n"].shape[0]; O = len(ORDERS)
    T = 1 << tbits
    lkey = np.zeros((O, T), np.int64); lpos = np.full((O, T), -1, np.int64)
    prev = np.full((O, L), -1, np.int64)  # read only along chains from lpos, so it needs no reset between generations
    seen = np.zeros(S, np.int64)
    NB = NOB * DEPB * FRB * CNB
    hits = np.ones(NB); trials = np.full(NB, 2.0)
    MX = NOCC * DM + 2
    tt = np.zeros(MX, np.int32); tp, tc, tf, tn = (np.zeros(MX, np.int64) for _ in range(4))
    path = np.zeros(DM, np.int64)
    ctl, pub, ack = ar["ctl"], ar["pub"], ar["ack"]
    gen = int(ctl[2]); ack[w] = gen
    ep = 0; idle = time.perf_counter()
    while not ctl[1]:
        g = int(ctl[2])
        if g != gen:  # a new decode: fresh occurrence state and calibration
            lkey[...] = 0; lpos[...] = -1; seen[...] = 0; hits[...] = 1.0; trials[...] = 2.0
            gen = g; ep = int(ctl[0]); pub[w, 1] = ep; ack[w] = g
            continue
        e = int(ctl[0])
        if e == ep:
            if time.perf_counter() - idle > 0.5:  # between decodes: poll less, and leave if the parent died
                if os.getppid() != ppid:
                    return
                time.sleep(0.002)
            else:
                time.sleep(0.0002)
            continue
        t0 = time.perf_counter_ns()
        nloc = ar["n"].copy()
        b = work_epoch(w, W, ar["tok"], ar["off"], nloc, seen, ar["key"], ar["dtok"], ar["dsc"], ar["dirty"], pub, lkey, lpos, prev,
                       hits, trials, ORDERS, np.int64(T - 1), NOCC, DEPTH, tt, tp, tc, tf, tn, path)
        pub[w, 2] += time.perf_counter_ns() - t0
        pub[w, 3] += b
        pub[w, 1] = e
        ep = e; idle = time.perf_counter()


def _shutdown(ctl, procs, shm, owner_pid=None):
    """Stop the workers and free the segments (CpuDrafter.close, also run by weakref.finalize at GC or interpreter exit).
    Fork-safe: only the process that created the drafter stops its workers and unlinks its segments; a forked child that
    inherits the drafter and drops it (or exits) leaves the parent's workers and shared memory alone."""
    if owner_pid is not None and os.getpid() != owner_pid:
        return
    try:
        ctl[1] = 1
    except Exception:  # noqa: BLE001
        pass
    for p in procs:
        p.join(timeout=2)
        if p.is_alive():
            p.terminate(); p.join(timeout=1)
    for h in shm:
        try:
            h.close()
        except Exception:  # noqa: BLE001  (a view still exported: the mapping goes with the process)
            pass
        try:
            h.unlink()
        except FileNotFoundError:
            pass


def _forget_in_child(ref):
    """os.register_at_fork hook: a child forked after the drafter started must not own its workers. multiprocessing's exit
    handler terminates every daemonic process in multiprocessing.process._children, which a plain os.fork() copies, so
    without this a forked child's sys.exit would kill the parent's draft workers."""
    import multiprocessing.process as mpp
    d = ref()
    if d is not None:
        for p in d.procs:
            mpp._children.discard(p)


class CpuDrafter:
    """Main-process side: shared arrays, W worker processes, publish() / pull(). Capacity L tokens, S streams; reset() reuses
    the workers for another decode of at most that size (one fork of W workers per coder instead of one per decode)."""

    def __init__(self, L, S, off, W=8, tbits=19, NOCC=16, DEPTH=8, DR=1 << 20):
        import weakref
        self.W, self.T, self.DR, self.L, self.S, self.tbits = W, 1 << tbits, DR, L, S, tbits
        O = len(ORDERS)
        spec = dict(tok=((L,), np.int32), off=((S + 1,), np.int64), n=((S,), np.int64), ctl=((8,), np.int64),
                    key=((O, self.T), np.int64), dtok=((O, self.T, DM), np.int32), dsc=((O, self.T, DM), np.float32),
                    dirty=((W, DR), np.int64), pub=((W, 4), np.int64), ack=((W,), np.int64))
        self.shm, self.a = [], {}
        for k, (shape, dt) in spec.items():
            sz = int(np.prod(shape)) * np.dtype(dt).itemsize
            h = shared_memory.SharedMemory(create=True, size=max(sz, 8))
            a = np.ndarray(shape, dtype=dt, buffer=h.buf)
            a[...] = 0
            self.shm.append(h); self.a[k] = a
        self.a["ack"][:] = -1
        self._set_off(off)
        self.a["dtok"][...] = -1
        self.taken = np.zeros(W, np.int64)
        ctx = get_context("fork")
        self.procs = [ctx.Process(target=worker, args=(w, W, self.a, tbits, NOCC, DEPTH), daemon=True) for w in range(W)]
        for p in self.procs:
            p.start()
        self._fin = weakref.finalize(self, _shutdown, self.a["ctl"], self.procs, self.shm, os.getpid())
        import functools
        os.register_at_fork(after_in_child=functools.partial(_forget_in_child, weakref.ref(self)))

    def _set_off(self, off):
        o = self.a["off"]
        o[:len(off)] = off
        o[len(off):] = off[-1]  # unused streams: empty, past the end

    def reset(self, L, S, off, timeout=2.0):
        """Reuse for a new decode (L tokens, S streams, offsets off [S + 1]). False (the caller makes a new drafter) when it
        is too small, a worker died, or the workers do not go idle and acknowledge within timeout: never blocks longer."""
        a = self.a
        if L > self.L or S > self.S or not self._fin.alive or not all(p.is_alive() for p in self.procs):
            return False
        t_end = time.time() + timeout
        while (a["pub"][:, 1] != a["ctl"][0]).any():  # the last epoch of the previous decode
            if time.time() > t_end or not all(p.is_alive() for p in self.procs):
                return False
            time.sleep(0.0002)
        a["n"][:] = 0
        a["key"][...] = 0  # dtok / dsc rows are read only after a rewrite (pull) in this decode; tok only below n
        a["pub"][:, 0] = 0; a["pub"][:, 2:] = 0
        self._set_off(off)
        self.taken[:] = 0
        a["ctl"][2] += 1
        g = a["ctl"][2]
        while (a["ack"] != g).any():
            if time.time() > t_end or not all(p.is_alive() for p in self.procs):
                return False
            time.sleep(0.0002)
        return True

    def publish(self, streams, n_new, toks):
        """streams: int64 [k]; n_new: their decoded counts; toks: the concatenated new tokens of each (from the old count)."""
        a = self.a
        n0 = a["n"][streams]
        lens = n_new - n0
        if lens.sum():
            idx = np.repeat(a["off"][streams] + n0 - (np.cumsum(lens) - lens), lens) + np.arange(lens.sum())
            a["tok"][idx] = toks
        a["n"][streams] = n_new
        a["ctl"][0] += 1

    def pull(self, uniq=True):
        """Rows (flat o * T + slot) rewritten since the last pull (uniq=False: a row may repeat; engine_coder ILOGS_CPU_FAST=2)."""
        a = self.a
        out = []
        for w in range(self.W):
            c = int(a["pub"][w, 0])
            k0 = self.taken[w]
            if c - k0 > self.DR:
                k0 = c - self.DR
            if c > k0:
                r = np.arange(k0, c) % self.DR
                out.append(a["dirty"][w, r].copy())
            self.taken[w] = c
        if not out:
            return np.zeros(0, np.int64)
        return np.unique(np.concatenate(out)) if uniq else np.concatenate(out)

    def stats(self):
        p = self.a["pub"]
        return dict(workers=self.W, busy_s=[round(float(x) / 1e9, 3) for x in p[:, 2]], entries=int(p[:, 3].sum()),
                    epochs_done=[int(x) for x in p[:, 1]], epochs=int(self.a["ctl"][0]))

    def close(self):
        self._fin()
