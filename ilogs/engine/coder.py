"""EngineCoder: the ilogs coder on ilogs/engine/qwen3.py instead of vLLM (v8 work, report 01b).

Same container format and preprocessing as VllmCoder (minify outside, hoist, dedup, n3 cuts, frame2), with its own
fingerprint (engine name instead of the vLLM version). Zip: every segment's rows go through the engine as a chunked
prefill into KV slots; each row's bounds are computed on the GPU (bounds_rows_block) and copied once at the end.
Unzip: one CUDA graph per row bucket runs a full plain step (forward of one row per active slot, logits, CDF search,
range narrowing, token log, next input) with no host work; a segment decodes exactly one token per step, so the host
knows when each slot frees up and refills it from the queue (longest segments first) without reading GPU state.
"""
from ilogs import _research  # research options only (ilogs/_research.py)
import hashlib, os, time

import numpy as np
import torch
try:
    import numba as nb_
except ImportError:  # pragma: no cover
    nb_ = None

from ilogs.archive import hoist as hoist_mod
from ilogs.engine import gpu_range
from ilogs.procs import can_fork
from ilogs.engine import vllm_coder as vc
from ilogs.engine.qwen3 import BN_ATT, Qwen3Engine, layer_windows, ring_sizes, tiles_for, QPT
from ilogs.engine.vllm_coder import _varint
import triton
import triton.language as tl
from ilogs.engine.gpu_draft import _hash as _ghash, _slot as _gslot

ENGINE = "ilogs-engine-0"
ZIP_PIPE = os.environ.get("ILOGS_ZIP_PIPE", "1") == "1"  # v17: tokenize the next group while the GPU zips this one
from ilogs.engine.framing import ZIP_NP, ZipFraming  # noqa: E402  (zip framing, shared with non-CUDA backends)
# ILOGS_ZIP_GRAPH=N (off = 0; GPU-kernel memo): a zip forward call + its logits / CDF bounds replays one CUDA graph per
# (rows, tiles) shape seen twice within a _zip_bounds call, at most N graphs (same kernels on the same rows; freed at its end)
CDF_FOLD = os.environ.get("ILOGS_CDF_FOLD", "1") == "1"  # cdf_tile zip: head_bounds (0: logits + bounds_fused on the same CDF, a check)
ZIP_GRAPH = int(os.environ.get("ILOGS_ZIP_GRAPH", "0"))
# ILOGS_ZIP_FCDF=1 (default off, same bytes): zip's (lo, hi) from ilogs/engine/zip_cdf.py (_iblk block sums + gate_fused._bnd, no torch
# ops) in place of bounds_fused; ILOGS_ZIP_HCHUNK: head rows per chunk (default 2048, as before)
ZIP_FCDF = os.environ.get("ILOGS_ZIP_FCDF", "1") == "1"
ZIP_HCHUNK = int(os.environ.get("ILOGS_ZIP_HCHUNK", "2048"))
ZIP_PREP_CHUNK = int(os.environ.get("ILOGS_ZIP_PREP_CHUNK", "64"))  # with ZIP_PREP: build the call arrays per N calls, overlapped with the GPU (0 = all at once; same rows)
# ILOGS_UNZIP_PIPE = T (0 = off): unzip reads the done flags after chunk - T replays (async copy + event) and enqueues the last T
# replays before waiting, so the host's per-chunk work (done flags, admissions, row table) runs while the GPU still has T
# steps queued; every host->device copy in the loop goes through pinned memory without a sync. Slots done in the last T
# steps are found one chunk later. Decoded tokens never depend on the schedule.
UNZIP_PIPE = int(os.environ.get("ILOGS_UNZIP_PIPE", "4"))
DRAIN_ROWS = int(os.environ.get("ILOGS_DRAIN_ROWS", "0"))  # unzip gate: K = max(gate_k R, min(spec R, DRAIN_ROWS - R)) (0 = off; drafts never change the bytes)
# ILOGS_GATE_CAP=1 (off): with gate_k a step has at most R (1 + gate_k) + 1 logits rows, not R (spec + 1): cap the slots and size the
# shared logits buffer by that (the int32 offset limit then allows ~6x more slots, and ~3.5 GB of logits buffer is freed for KV)
GATE_CAP = os.environ.get("ILOGS_GATE_CAP", "0") == "1"
# ILOGS_UNZIP_IDLE=1 (off): CUDA events around each chunk's replays and host timers (publish / pull / H2D / wait on the done flags)
# into stats["unzip_idle"]: GPU gap per step between chunks in the steady phase (the host gating the GPU) and where the host time goes
UNZIP_IDLE = os.environ.get("ILOGS_UNZIP_IDLE", "0") == "1"
# ILOGS_CPU_FAST (0 off): CPU-draft rows to the GPU table through two reused pinned staging buffers (np.take straight into pinned
# memory, an event per buffer) instead of a fresh pin_memory() per array and chunk; 2: also no np.unique of the rewritten rows
# (a repeated row carries the same table entry; a torn one only gives a draft that fails). Drafts never change the bytes.
CPU_FAST = int(os.environ.get("ILOGS_CPU_FAST", "1"))
# ILOGS_ZIP_STREAM=1 (off; same bytes; coder option zip_stream): zip streams the bounds of each finished batch of segments (every ZIP_STREAM_EVERY calls) to pinned
# host memory (device gather, async copy, event) and range-codes them in a worker thread while the GPU scores the next calls, instead
# of one blocking copy of all (lo, hi) and a serial encode loop after the pass. ILOGS_ZIP_UP32=1 (off; same rows; coder option zip_up32): the pass's input /
# target tokens go to the GPU as one int32 array (half the bytes of two int64 copies); the input row (start token, then the
# previous target) is built on the GPU.
# ILOGS_CPU_THREAD=1 (off; with CPU_FAST >= 1; coder option cpu_thread): a helper thread does the CPU drafter's pull and the np.take into the pinned staging
# buffer (numpy releases the GIL); the main loop only launches the copies of the buffer the thread filled during the last chunk
# (the rows reach the GPU table one chunk later). Drafts never change the bytes.
CPU_THREAD = os.environ.get("ILOGS_CPU_THREAD", "0") == "1"
ZIP_STREAM = os.environ.get("ILOGS_ZIP_STREAM", "0") == "1"
ZIP_STREAM_EVERY = int(os.environ.get("ILOGS_ZIP_STREAM_EVERY", "32"))
ZIP_UP32 = os.environ.get("ILOGS_ZIP_UP32", "0") == "1"
NMIX_CHOICE_THREADS = 4  # v20.3 _zip_nmix_choice: CPU threads deriving and range-coding the mixed bounds (same bytes for any count)
NMIX_PROBE_BATCHED = 2  # archive option nmix_probe=2 (v21.1): the probe's mixed bounds derived in batches (_NmixBatcher; same bytes)
# _NmixBatcher starts its encoder child only once the archive has spent this long range-coding mixed bounds in the worker thread
# (ski rental: rent until the rent paid equals the price of buying). The price is the child's whole cost per archive, measured
# on H100 (2026-12-14): 1,000 tiny API round trips took 297 ms each with a child started per archive vs 169 ms without, i.e.
# about 0.13 s per child (fork of the GPU process, copy-on-write faults, exit). The thread encodes about 12 M tokens/s, so the
# child starts after about 1.5 M tokens of an archive (about 6 MB of text); smaller archives never fork. Same bytes either way.
NMIX_FORK_AFTER_S = float(os.environ.get("ILOGS_NMIX_FORK_AFTER_S", "0.13"))  # 0: start the child with the first batch (as before)


class _NmixBatcher:
    """v21.1 _zip_nmix_choice worker: the mixed bounds of v20.3's probe, derived from the plain ones in batches instead of one
    task per segment. v20.3 submitted every segment to a 4-thread pool, and each task made about a dozen small numpy calls and
    one parallel numba call on 2K-32K rows (about 5 ms of mostly fixed cost per segment, held under the GIL between the calls),
    so the probe's CPU time grew with the segment count and its GIL traffic slowed the thread that drives the GPU. Here the zip
    stream sink only queues each segment's (lo, hi); one worker thread takes everything queued since its last pass (no batch
    size to tune: a batch is whatever arrived while the previous one ran) and does one ngram_mix.zip_rows call (numba, GIL
    released, segments in parallel on NMIX_CHOICE_THREADS threads), one vectorized mixed_bounds_np and the per-segment range
    coding. zip_rows resets its tables per segment (starts), so its rows equal the per-segment calls', and every other step is
    elementwise: the same mixed bounds, the same code lengths, the same decision and bytes as v20.3.
    The range coding of the mixed bounds (the native encode_bounds holds the GIL: about 80 ns per token, 1.3 s per 64 MB) moves
    to one forked child process (_nmix_enc_child) once the worker has spent NMIX_FORK_AFTER_S encoding in this archive: from
    then on the worker sends each batch's segment lengths and int32 bounds (every bound is <= 2^30) through a pipe and the
    child returns those segments' (bytes, padding) at the end. Small archives never fork. Where this process may not fork
    (procs.can_fork: a daemonic process, ILOGS_NO_FORK=1) the worker range-codes everything itself (the same encoder, the
    same bytes)."""

    def __init__(self, coder, segs, segm, lam, Bq, col, enc, enc_m, cpu):
        import threading
        self.c, self.segs, self.segm, self.lam, self.Bq, self.col, self.enc, self.enc_m, self.cpu = \
            coder, segs, segm, lam, Bq, col, enc, enc_m, cpu
        self.cv = threading.Condition()
        self.q, self.done, self.err, self.nb, self.tail = [], False, None, 0, 0.0
        self.proc, self.sent, self.fork_s, self.enc_s, self.child = None, [], 0.0, 0.0, False
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def _start_child(self):
        import multiprocessing as mp
        t = time.time()
        ctx = mp.get_context("fork")
        self.conn, cc = ctx.Pipe(duplex=True)
        self.proc = ctx.Process(target=_nmix_enc_child, args=(cc,), daemon=True)
        self.proc.start()
        cc.close()
        self.fork_s, self.child = time.time() - t, True

    def put(self, k, lo, hi):
        with self.cv:
            self.q.append((k, lo, hi))
            self.cv.notify()

    def _run(self):
        try:
            if nb_ is not None:
                nb_.set_num_threads(min(NMIX_CHOICE_THREADS, nb_.config.NUMBA_NUM_THREADS))
            while True:
                with self.cv:
                    while not self.q and not self.done:
                        self.cv.wait()
                    if not self.q:
                        return
                    b, self.q = self.q, []
                self._batch(b)
        except BaseException as e:  # noqa: BLE001  re-raised by finish()
            self.err = e

    def _batch(self, b):
        from ilogs.engine import ngram_mix as NM
        t = time.time()
        c, mk = self.c, self.c._mk is not None
        rows = [np.asarray(self.segs[k], np.int64) for k, _, _ in b]
        if mk:
            rows = [np.insert(r, np.asarray(self.segm[k], np.int64), c.marker) if len(self.segm[k]) else r
                    for r, (k, _, _) in zip(rows, b)]
        DR, LL = NM.zip_rows(rows, c.marker, c.segment, self.lam)
        y = np.concatenate(rows) if rows else np.zeros(0, np.int64)
        if mk:
            keep = y != c.marker
            y, DR, LL = y[keep], DR[keep], LL[keep]
        lo = np.concatenate([x for _, x, _ in b]); hi = np.concatenate([x for _, _, x in b])
        assert len(lo) == len(y), "nmix batch: rows and bounds differ"
        x, _ = self.col(y)
        d, okd = self.col(DR)
        okd &= LL > 0
        d = np.where(okd, d, -1)
        L = np.where(okd, LL, 0)
        mlo, mhi = NM.mixed_bounds_np(lo, hi, x, d, L, self.Bq)
        if self.proc is None and self.enc_s >= NMIX_FORK_AFTER_S and can_fork():
            self._start_child()
        if self.proc is not None:  # range-coded in the child (int32 on the wire: every bound is <= 2^30)
            assert len(mlo) == 0 or (int(mlo.min()) >= 0 and int(mhi.max()) < (1 << 31)), "nmix bounds out of int32 range"
            self.conn.send_bytes(np.array([len(l_) for _, l_, _ in b], np.int64).tobytes())
            self.conn.send_bytes(np.stack([mlo, mhi]).astype(np.int32))
            self.sent += [k for k, _, _ in b]
        else:
            a, te = 0, time.time()
            for k, l_, _ in b:
                n = len(l_)
                self.enc_m[k] = self.enc(mlo[a:a + n], mhi[a:a + n])
                a += n
            self.enc_s += time.time() - te
        self.nb += 1
        self.cpu[0] += time.time() - t

    def finish(self):
        """wait for every queued segment (called after the GPU pass); re-raises a worker error"""
        t = time.time()
        with self.cv:
            self.done = True
            self.cv.notify()
        self.th.join()
        if self.err is not None:
            raise self.err
        if self.proc is not None:
            self.conn.send_bytes(b"")
            ok, res = self.conn.recv()
            if not ok:
                raise RuntimeError("nmix probe encoder child failed:\n" + res)
            assert len(res) == len(self.sent), "nmix probe encoder child: segment count"
            for k, r in zip(self.sent, res):
                self.enc_m[k] = r
        self.tail = time.time() - t

    def close(self):
        with self.cv:
            self.done = True
            self.cv.notify()
        self.th.join()
        if self.proc is not None:
            import threading
            pr, self.proc = self.proc, None
            try:
                self.conn.close()
            finally:  # the child exits on its own after the pipe closes: reap it off the zip's critical path

                def _reap():
                    pr.join(5)
                    if pr.is_alive():
                        pr.kill()
                        pr.join()
                threading.Thread(target=_reap, daemon=True).start()

    def stats(self):
        return dict(batches=self.nb, tail_s=round(self.tail, 3), child=self.child, fork_s=round(self.fork_s, 3),
                    enc_thread_s=round(self.enc_s, 3), child_segs=len(self.sent))


def _nmix_enc_child(conn):
    """_NmixBatcher's encoder process: per message pair (segment lengths int64, bounds int32 [2, n]) range-code each segment;
    on an empty message send back [(bytes, padding)] of every segment in order (or (False, traceback))."""
    import traceback
    out = []
    try:
        while True:
            m = conn.recv_bytes()
            if not m:
                break
            ln = np.frombuffer(m, np.int64)
            B = np.frombuffer(conn.recv_bytes(), np.int32).reshape(2, -1).astype(np.int64)
            a = 0
            for n in ln:
                en = vc.Encoder()
                vc._native.encode_bounds(en._state, np.ascontiguousarray(B[0, a:a + n]), np.ascontiguousarray(B[1, a:a + n]))
                out.append(en.finish())
                a += int(n)
        conn.send((True, out))
    except BaseException:  # noqa: BLE001  re-raised in the parent
        try:
            conn.send((False, traceback.format_exc()))
        except Exception:  # noqa: BLE001
            pass
    finally:
        conn.close()


def _h2d(x, dev):
    """A small host list / array to the GPU through pinned memory, without a host sync."""
    return torch.from_numpy(np.asarray(x, dtype=np.int64)).pin_memory().to(dev, non_blocking=True)


class _ZipStream:
    """ILOGS_ZIP_STREAM: finished segments' (lo, hi) rows gathered on the GPU into one buffer, copied to pinned host memory without a
    sync (event behind the copy), and handed to one worker thread that waits on the event and calls sink(k, lo, hi) per segment.
    The zip pass keeps launching calls meanwhile; the bounds and the per-segment encoder calls are exactly the serial path's."""

    def __init__(self, sink, offs, lo_all, hi_all, dev):
        from concurrent.futures import ThreadPoolExecutor
        self.sink, self.offs, self.lo, self.hi, self.dev = sink, offs, lo_all, hi_all, dev
        self.done, self.futs = [], []
        self.ex = ThreadPoolExecutor(1)

    def ship(self):
        if not self.done:
            return
        ks = np.asarray(self.done, dtype=np.int64); self.done = []
        a, b = self.offs[ks], self.offs[ks + 1]
        n = b - a
        tot = int(n.sum())
        if tot == 0:
            self.futs.append(self.ex.submit(self._run, ks, n, None, None))
            return
        idx = np.repeat(a - (np.cumsum(n) - n), n) + np.arange(tot)
        ix = _h2d(idx, self.dev)
        hb = torch.empty(2, tot, dtype=torch.int64, pin_memory=True)
        hb[0].copy_(self.lo[ix], non_blocking=True)
        hb[1].copy_(self.hi[ix], non_blocking=True)
        ev = torch.cuda.Event(); ev.record()
        self.futs.append(self.ex.submit(self._run, ks, n, hb, ev))

    def _run(self, ks, n, hb, ev):
        if ev is not None:
            ev.synchronize()
        h = hb.numpy() if hb is not None else np.zeros((2, 0), np.int64)
        p = 0
        for k, m in zip(ks.tolist(), n.tolist()):
            self.sink(k, h[0, p:p + m], h[1, p:p + m]); p += m

    def finish(self):
        self.ship()
        try:
            for f in self.futs:
                f.result()
        finally:
            self.ex.shutdown(wait=True)


ZIP_PREP = os.environ.get("ILOGS_ZIP_PREP", "1") == "1"  # zip: all forward calls' rows / tiles / gather indices in one vectorized build + upload


def _zip_call_arrays(calls, offs, S, qt, dev, slot_of=None):
    """tiles_for and the gather indices of every zip call, vectorized over all calls and uploaded in one pinned copy:
    -> f(ci) = (row slot int32, row position int32, tiles int32 [4, T], gather idx int64) on dev, the same values tiles_for
    and _zip_bounds build per call."""
    ck = np.array([len(c) for c in calls], dtype=np.int64)
    K = np.array([k for c in calls for k, _, _ in c], dtype=np.int64)
    A = np.array([a for c in calls for _, a, _ in c], dtype=np.int64)
    N = np.array([t for c in calls for _, _, t in c], dtype=np.int64)
    cid = np.repeat(np.arange(len(calls)), ck)
    M = np.bincount(cid, weights=N, minlength=len(calls)).astype(np.int64)  # rows per call
    cstart = np.concatenate([[0], np.cumsum(M)[:-1]])
    pstart = np.cumsum(N) - N  # global row of each piece
    rowin = pstart - cstart[cid]  # row of each piece within its call
    tot = int(N.sum())
    ar = np.arange(tot, dtype=np.int64)
    KS = K % S if slot_of is None else slot_of[K]  # ILOGS_ZIP_SORT: the slot of each segment from _zip_calls
    rs = np.repeat(KS, N).astype(np.int32)
    rp = (np.repeat(A - pstart, N) + ar).astype(np.int32)
    idx = np.repeat(offs[K] + A - pstart, N) + ar
    nt = (N + qt - 1) // qt  # tiles per piece
    tcid = np.repeat(cid, nt)
    ta = (np.arange(int(nt.sum()), dtype=np.int64) - np.repeat(np.cumsum(nt) - nt, nt)) * qt  # first row of each tile in its piece
    tiles = np.stack([np.repeat(KS, nt), np.repeat(rowin, nt) + ta, np.minimum(qt, np.repeat(N, nt) - ta), np.repeat(A, nt) + ta]).astype(np.int32)
    tcnt = np.bincount(tcid, minlength=len(calls)).astype(np.int64)
    tst = np.concatenate([[0], np.cumsum(tcnt)[:-1]])
    tflat = np.concatenate([tiles[:, tst[c]:tst[c] + tcnt[c]].ravel() for c in range(len(calls))]) if len(calls) else np.zeros(0, np.int32)
    g = lambda x: torch.from_numpy(np.ascontiguousarray(x)).pin_memory().to(dev, non_blocking=True)  # noqa: E731
    rs_d, rp_d, idx_d, t_d = g(rs), g(rp), g(idx), g(tflat)

    def f(c):
        a, b = int(cstart[c]), int(cstart[c] + M[c])
        t0, n = 4 * int(tst[c]), int(tcnt[c])
        return rs_d[a:b], rp_d[a:b], t_d[t0:t0 + 4 * n].view(4, n), idx_d[a:b]
    return f


ZIP_GROUP = int(os.environ.get("ILOGS_ZIP_GROUP", str(32 << 20)))
# ILOGS_ZIP_SORT=1 (default off, same bytes): with a ring cache, zip groups segments by length (longest first) instead of in
# order, so a group's calls stay full; slots are the segments' places in their group (packing probe 2026-12-12)
ZIP_SORT = os.environ.get("ILOGS_ZIP_SORT", "0") == "1"
SEL_LOG = os.environ.get("ILOGS_SEL_LOG")  # set (a dir): selector probe, research/compress/ilogs_research/sel_log.py (off by default)
SMALL_REUSE = os.environ.get("ILOGS_SMALL_REUSE", "1") == "1"  # small archives (small_max_tokens): reuse captured larger row buckets
INIT_PAR = os.environ.get("ILOGS_INIT_PAR", "1") == "1"  # EngineCoder init: tokenizer and weights sha in threads (same coder)
POOL_RENEW = os.environ.get("ILOGS_POOL_RENEW", "1") == "1"  # _gpool: a fresh graph pool per decode (several archives per process)
# _decode_spec: test for a new graph capture with the key of the graph the step uses (("gate", R, small) under gate_k); 0: the old
# ("spec", R, D) test, which never matches a gate graph, so every gate chunk ran two host syncs and counted them as capture time
FRESH_KEY = os.environ.get("ILOGS_FRESH_KEY", "0") == "1"
# CPU drafter (cpu_draft): one set of forked workers per coder, reused by every decode of at most CPU_REUSE_MAX_L tokens (bigger
# ones get their own, closed after the decode); 0: a new drafter per decode, closed after it. Decodes of fewer than
# ILOGS_CPU_DRAFT_MIN coded positions run without CPU drafts (read per call). Drafts never change the bytes.
CPU_REUSE = os.environ.get("ILOGS_CPU_REUSE", "1") == "1"
CPU_REUSE_MAX_L = 16 << 20
CPU_DRAFT_MIN = 50_000  # job 2679247 (v19.10, 1 H100): drafts cost 0.02-0.1 s up to 29K positions, gain from 82K up
BUCKET_STEP = int(os.environ.get("ILOGS_BUCKET_STEP", "256"))  # unzip row buckets above N: multiples of N, not powers of 2 (0 = off; fewer idle rows when slots empty)
STEP_LOG = os.environ.get("ILOGS_STEP_LOG")  # set (a dir): per-chunk unzip trace (live slots, rows, accepted, time; one sync per chunk)
PROF = os.environ.get("ILOGS_ENGINE_PROF")  # set: per-kernel GPU time of unzip chunks 4-6 into self.stats["prof"]
PROF_EVERY = int(os.environ.get("ILOGS_ENGINE_PROF_EVERY", "0"))  # with PROF, spec unzip: profile every N-th chunk (sync % N == 4) instead of 4-6


def _prep_fast(logits):
    """fused_cdf._prep without the fp32 copy of the logits: the row max of bf16 values is exact, so mx is the same."""
    if logits.stride(-1) != 1:
        logits = logits.contiguous()
    return logits, logits.amax(-1).float().contiguous()


vc.fused_cdf._prep = _prep_fast  # this process only (the vLLM coder keeps its own copy of the module file)


HYBRID = int(os.environ.get("ILOGS_HYBRID", "0"))  # with a draft head: use the n-gram chain when its matched order >= this (0: head only)
GATE_K = float(os.environ.get("ILOGS_GATE_K", "0"))  # speculative unzip with a global row budget of (1 + GATE_K) rows per slot (_graph_gate); 0: off


@triton.jit
def _clook(S, OUTT, OUTS, TOK, OFF, N, ORD, KEY, DTOK, DSC, NORD: tl.constexpr, T, MASK, DMC: tl.constexpr, DMP: tl.constexpr):
    """cpu_draft: the CPU table entry (draft tokens, scores) of each row's fresh context, longest order first (research/compress/ilogs_research/specx/engine.py)."""
    r = tl.program_id(0)
    ar = tl.arange(0, DMP)
    s = tl.load(S + r)
    ot = tl.full((DMP,), -1, tl.int64)
    osc = tl.zeros((DMP,), tl.float32)
    if s >= 0:
        off = tl.load(OFF + s)
        n = tl.load(N + s)
        found = 0
        for o in tl.static_range(NORD):
            m = tl.load(ORD + o)
            if (found == 0) & (m <= n):
                key = _ghash(TOK, off + n - m, m)
                sl = _gslot(key, MASK)
                if tl.load(KEY + o * T + sl) == key:
                    base = (o * T + sl) * DMC
                    ot = tl.load(DTOK + base + ar, mask=ar < DMC, other=-1).to(tl.int64)
                    osc = tl.load(DSC + base + ar, mask=ar < DMC, other=0.0)
                    found = 1
    tl.store(OUTT + r * DMC + ar, ot, mask=ar < DMC)
    tl.store(OUTS + r * DMC + ar, osc, mask=ar < DMC)


class EngineCoder(ZipFraming, vc.VllmCoder):
    def __init__(self, model, segment=2048, slots=4096, kv_gb=40.0, zip_rows=16384, graphs=True, kv="bf16", fuse=False, split_gemm=False, prime=0, n3=0.0, n3_k=8,
                 dedup=0, dedup_near=None, dedup_min=0.05, dedup_window=0, hoist=0, dedup_cols=False, frame2=False,
                 spec=0, gate_k=None, cpu_draft=0, windows=None, ring_rows=None, draft_head=None, spec_adapt=False, vocab=None, attn_split=0, drafter=None, int_model=None, portable=False, k4=False, ngram_index=None, head_windows=None, cdf_tile=False, small_rows=0, small_max_tokens=4_000_000, **unused):
        if prime:
            raise ValueError("EngineCoder: prime is not supported")
        self.segment, self.prime, self.spec, self.n3, self.n3_k, self.n3_stats = segment, 0, int(spec), n3, n3_k, None
        self.gate_k = GATE_K if gate_k is None or "ILOGS_GATE_K" in os.environ else float(gate_k)  # ILOGS_GATE_K (sweeps) over the version option (coder gate_k): _graph_gate
        self.cpu_draft = int(os.environ.get("ILOGS_CPU_DRAFT", cpu_draft) or 0)  # with gate_k: CPU draft workers (ilogs/engine/cpu_draft.py); 0: off
        ix = os.environ.get("ILOGS_NGRAM_INDEX", ngram_index or "")  # with gate_k: corpus n-gram index dir (research/compress/ilogs_research/specx/ngram_gpu.py); "0" / "": off
        self.ngram_index = ix if ix and ix != "0" else None
        self.int_model = int_model  # v16 per-archive gains: the Tuner reads the int file
        if self.spec + 1 > QPT:
            raise ValueError(f"spec must be at most {QPT - 1} (one attention tile per segment and step)")
        self.budget = None
        self.small_rows = int(os.environ.get("ILOGS_SMALL_ROWS", small_rows) or 0)
        self.small_max_tokens = int(os.environ.get("ILOGS_SMALL_MAX_TOK", small_max_tokens) or 0)
        # overlap options (same bytes; versions.py coder keys, an ILOGS_* env var overrides): CPU-draft handoff and zip edges
        _ov = lambda k, e, d: type(d)(int(os.environ[e])) if e in os.environ else type(d)(unused.get(k, d))  # noqa: E731
        self._cpu_fast = _ov("cpu_fast", "ILOGS_CPU_FAST", CPU_FAST)
        self._cpu_thread = _ov("cpu_thread", "ILOGS_CPU_THREAD", CPU_THREAD)
        self._zip_stream = _ov("zip_stream", "ILOGS_ZIP_STREAM", ZIP_STREAM)
        self._zip_up32 = _ov("zip_up32", "ILOGS_ZIP_UP32", ZIP_UP32)
        vc._OPT.clear(); vc._OPT.update(zn2_zip=True, zn2_unzip=True, fused_cdf=True, gpu_range=True, sparse_mask=True)
        # INIT_PAR (exact: the same tokenizer and fingerprint): the tokenizer (with the transformers import, ~1.8 s cold) and the
        # weights' sha (portable fingerprint, ~0.4 s) load in threads while this thread builds the engine (CUDA context, weights)
        _tm = {}
        def _load_tok():
            t_ = time.time()
            from ilogs.tok import light as tok_light  # the transformers tokenizer, rebuilt without importing transformers once cached (same object state)
            tok = tok_light.load(model, _tm)
            if vocab:  # vocab: BPE cut to its first `vocab` tokens and logits over those only (research/compress/ilogs_research/vocab.py); the start input stays
                tokenizer = _research.load('vocab').tokenizer
                tok = tokenizer(model, int(vocab))
            fast = getattr(tok, "_tokenizer", None)
            if fast is not None and fast.normalizer is not None and os.environ.get("ILOGS_TOK_NORM", "0") != "1":
                # v17: no NFC normalizer: byte-level BPE then round-trips any text (NFD text such as "Ko\u0308nig" used to fail
                # with "text does not survive tokenization"); text already in NFC tokenizes to the same ids, so old files keep their bytes
                fast.normalizer = None
            if fast is not None and os.environ.get("ILOGS_TOK_PREWARM", "1") == "1" and os.environ.get("ILOGS_TOK_NATIVE", "1") == "1":
                from ilogs.tok import native as tok_native  # native zip tokenizer tables load in a thread while the model loads (same ids)
                tok_native.prewarm(tok)
            _tm["tok_s"] = time.time() - t_
            return tok

        def _sha():
            t_ = time.time()
            import hashlib as _hl
            with open(int_model, "rb") as f:
                h = _hl.file_digest(f, "sha256").hexdigest()[:16]
            _tm["sha_s"] = time.time() - t_
            return h
        self.vocab = int(vocab) if vocab else None
        _tok_f = _sha_f = None
        if INIT_PAR:
            from concurrent.futures import ThreadPoolExecutor
            _ex = ThreadPoolExecutor(2)
            _tok_f = _ex.submit(_load_tok)
            _sha_f = _ex.submit(_sha) if int_model and portable else None
            _ex.shutdown(wait=False)
        else:
            self.tok = _load_tok()
            self.start = self.tok.convert_tokens_to_ids("<|endoftext|>")
        if os.environ.get("ILOGS_HEAD_WINDOWS"):  # probe: "layer,kv_head,window,sinks;..." over the version's head_windows
            head_windows = [[int(v) for v in e.split(",")] for e in os.environ["ILOGS_HEAD_WINDOWS"].split(";") if e]
        self.max_len = segment + 2 + self.spec  # draft rows past a segment's end write scratch positions
        import json as _j
        cfg = _j.load(open(os.path.join(model, "config.json")))
        # fp8: k and v rounded to e4m3 in the cache; fp8v4: k e4m3, v 4-bit with fp16 scales per 32 (format)
        kvd = {"bf16": torch.bfloat16, "fp8": torch.float8_e4m3fn, "fp8v4": torch.float8_e4m3fn}[kv]
        win, _ = layer_windows(cfg, windows)
        # ring_rows (None: 256 when any layer is windowed): windowed layers keep a ring of W + ring_rows - 1 positions; zip
        # then writes at most ring_rows positions of a slot per call (_zip_bounds); same bytes as a full cache
        self.ring_rows = (256 if any(win) else 0) if ring_rows is None else int(ring_rows)
        if os.environ.get("ILOGS_RING_ROWS") and any(win):  # probe: smaller rings (zip then advances this many positions per call); same bytes
            self.ring_rows = int(os.environ["ILOGS_RING_ROWS"])
        lens = [BN_ATT + r if r else self.max_len for r in ring_sizes(win, self.ring_rows, self.max_len)]
        hd = cfg["num_key_value_heads"] * cfg["head_dim"]
        per_pos = hd * (1 + 0.5 + 2 / 32) if kv == "fp8v4" else 2 * hd * torch.empty(0, dtype=kvd).element_size()
        if int_model and os.environ.get("ILOGS_INT_KV1", "1") == "1":
            per_pos = 2 * hd  # v14: the integer engines keep int8 K and V (1 byte each); bf16 sizing gave half the slots
        per_slot = per_pos * sum(lens)
        k4l = []  # stored layers with K4 keys (int-v3 files: intv3_ref.k4_layer_list of the k4 option and the file's metadata)
        if int_model and os.environ.get("ILOGS_INT_KV1", "1") == "1":  # per-layer KV heads (v15g4) from the int file's metadata
            from safetensors import safe_open as _so
            with _so(int_model, "pt") as _f:
                _meta = _j.loads((_f.metadata() or {}).get("ilogs", "{}"))
            _hk = _meta.get("num_key_value_heads")
            if isinstance(_hk, list) and len(_hk) == len(lens):
                per_slot = sum(2 * k * cfg["head_dim"] * n for k, n in zip(_hk, lens))
            if _meta.get("format") == "ilogs-int-v3":
                from ilogs.engine.intv3_ref import k4_layer_list
                k4l = k4_layer_list(_meta, win, k4 if k4 else None)
                _hk = _hk if isinstance(_hk, list) else [cfg["num_key_value_heads"]] * len(lens)
                # K4 keys (windowed or not): 64 packed bytes + one int32 m word + one int8 E per key head, against K8's 128
                per_slot -= sum(_hk[i] * (cfg["head_dim"] - cfg["head_dim"] // 2 - 5) * lens[i] for i in k4l)
        self.slots = max(1, min(int(slots), int(kv_gb * 1e9 // per_slot)))
        if int_model:  # ilogs-int-v2 (ilogs/engine/intv2_coder.py): integer engine and CDF; model gives config.json and the tokenizer
            import json as _json
            from ilogs.engine import intv2_coder as _IC
            from ilogs.engine import intv3 as _I3
            _E = _I3.IntV3Engine if _I3.int_format(int_model) == "ilogs-int-v3" else _IC.IntV2Engine  # v14: int-v3 files
            self.eng = _E(int_model, self.slots + 1, self.max_len, _json.load(open(os.path.join(model, "config.json"))),
                          windows=windows, ring_rows=self.ring_rows, **({"k4": k4l} if k4l else {}),
                          **({"head_windows": head_windows} if head_windows is not None and _E is _I3.IntV3Engine else {}))
            _IC.install_fused(vc)  # this process codes with the int-v2 CDF from now on
            # cdf_tile (archive format "tile710", research/compress/ilogs_research/cdf_tile.py): counts against each 128-column tile's own reference, so the
            # zip head sums them in its epilogue (IntV3Fast.head_bounds: no logits store, no CDF pass). Another CDF, another
            # archive: the fingerprint carries it, archives without it decode with the old CDF as before. One format per process.
            if os.environ.get("ILOGS_CDF_TILE"):  # probe
                cdf_tile = os.environ["ILOGS_CDF_TILE"] == "1"
            _IC.CDF_FMT[0] = int(bool(cdf_tile))
            self.cdf_tile = bool(cdf_tile)
        else:
            self.eng = Qwen3Engine(model, slots=self.slots + 1, max_len=self.max_len, kv_dtype=kvd, fuse=fuse, split_gemm=split_gemm,
                                   v4=kv == "fp8v4", windows=windows, ring_rows=self.ring_rows, vocab=self.vocab,
                                   attn_split=attn_split)  # + a scratch slot for padding rows
        # unzip tile: the engine's qdec positions, or the slot's token plus its drafts; at most 32 rows (zip's MMA class)
        self.qt = max(self.eng.qdec, self.spec + 1)
        if self.qt * self.eng.G > 32:
            raise ValueError(f"spec must be at most {32 // self.eng.G - 1} with {self.eng.NKV} KV heads")
        self.zip_rows, self.graphs = int(os.environ.get("ILOGS_ZIP_ROWS", zip_rows)), bool(graphs)  # ILOGS_ZIP_ROWS: rows per zip forward call (probe; same bytes)
        # draft_head: a learned draft head checkpoint (research/compress/ilogs_research/finetune/draft_head.py, trained on this trunk) instead of n-gram
        # drafts in speculative unzip; drafts only choose which rows a step verifies, so the bytes do not change
        # spec_adapt: speculative unzip picks the drafts per step from {0, 1, .., spec} at run time by measured tokens per
        # second (step graphs per draft count, timed between the host syncs that already happen; see _decode_spec)
        self.spec_adapt = bool(spec_adapt)
        self.progress = None  # optional callable(done_tokens, total_tokens), set by the API around a frame; host counts only, never a GPU sync
        self._prog_t = 0.0
        self.drafter = drafter  # None: gpu_draft (most recent occurrence); "mg": gpu_draft_mg (majority vote, chained)
        self.head = None
        if draft_head:
            EngineHead = _research.load('engine_head').EngineHead
            emb, hfn = self.eng.embed, None
            if emb is None:  # integer engines: the head reads the float model's embedding, and the trunk's integer residual
                # through the float final norm (RMS norm ignores the residual's fixed-point scale)
                from safetensors import safe_open
                import glob as _glob
                fs = sorted(_glob.glob(os.path.join(model, "*.safetensors")))
                for f in fs:
                    with safe_open(f, "pt", device="cuda") as fh:
                        ks = set(fh.keys())
                        if "model.embed_tokens.weight" in ks:
                            emb = fh.get_tensor("model.embed_tokens.weight")
                        if "model.norm.weight" in ks:
                            gam = fh.get_tensor("model.norm.weight").float()
                eps = float(_json.load(open(os.path.join(model, "config.json"))).get("rms_norm_eps", 1e-6))
                hfn = lambda h, g_=gam, e_=eps: torch.nn.functional.rms_norm(h.float(), (h.shape[-1],), g_, e_)  # noqa: E731
            self.head = EngineHead(draft_head, emb, self.slots + 1)
            self.head.hfn = hfn
        if _tok_f is not None:
            t_ = time.time()
            self.tok = _tok_f.result()
            self.start = self.tok.convert_tokens_to_ids("<|endoftext|>")
            _tm["tok_wait_s"] = time.time() - t_
        self.config = dict(model=os.path.basename(os.path.normpath(model)), engine=ENGINE, gpu=torch.cuda.get_device_name(0),
                           segment=segment, start=self.start)
        if int_model:
            self.config["int"] = ("v3:" if self.eng.__class__.__name__ == "IntV3Engine" else "v2:") + os.path.basename(os.path.dirname(os.path.abspath(int_model)))
            if portable:  # v13: integer files decode on any device, so the fingerprint names the weights, not the GPU / engine
                t_ = time.time()
                self.config["int_sha"] = _sha_f.result() if _sha_f is not None else _sha()
                _tm["sha_wait_s"] = time.time() - t_
                del self.config["gpu"], self.config["engine"]
        elif kv != "bf16":
            self.config["kv"] = kv
        if self.vocab:
            self.config["vocab"] = self.vocab
        if attn_split:  # split-K attention of the global layers over chunks of this many keys (other bytes)
            self.config["split"] = int(attn_split)
        if any(self.eng.windows):
            self.config["windows"] = ",".join(map(str, self.eng.windows)) + f"/s{self.eng.nsink}"
        if getattr(self.eng, "head_windows", None):  # [[layer, kv_head, window, sinks], ...]: another model, another archive
            self.config["head_windows"] = ";".join(",".join(map(str, e)) for e in self.eng.head_windows)
        if getattr(self, "cdf_tile", False):
            self.config["cdf"] = "tile710"
        if fuse:
            self.config["fuse"] = 1
        if split_gemm:
            self.config["gemm"] = "split"
        if dedup == "auto":
            dedup, dedup_near = (24, 24) if segment <= 2048 else (32, 128)
        if dedup:
            dedup = int(dedup); dedup_near = int(dedup_near or dedup)
            self.config["dedup"] = (dedup, dedup_near)
        self.dedup, self.dedup_near, self.dedup_min, self.dedup_window = dedup, dedup_near, dedup_min, int(dedup_window)
        self.dedup_cols, self.frame2 = bool(dedup and dedup_cols), bool(frame2)
        if self.dedup_cols:
            self.config["copies"] = "cols"
        if self.frame2:
            self.config["frame"] = 2
        self.hoist, self._hflags = int(hoist), None
        # v15 splice marker (set by ilogs/archive/gb.py): MARKER is fed as an uncoded input position before residual token h
        # of input i for every h in _mk[i] (the first token after a hole); zip drops its bounds, unzip inserts it
        self.marker, self._mk = None, None
        if hoist:
            self.config["hoist"] = 1
        if k4l:
            self.config["k4"] = ",".join(str(i) for i in k4l)  # which layers keep K4 keys (fingerprint)
        self.fp = hashlib.sha256(repr(sorted(self.config.items())).encode()).digest()[:8]
        self._graphs = {}
        self.stats = {}
        self.init_times = {k: round(v, 3) for k, v in _tm.items()}

    # ------------------------------------------------------------ zip
    def compress_many(self, texts):
        """v17: inputs of more than 2 groups (ZIP_GROUP characters each, in order) are zipped group by group, and a worker
        thread hoists and tokenizes group k + 1 (the Rust tokenizer runs without the GIL) while the GPU zips group k. Each
        input's container does not depend on the batch it was zipped in (exact integer engine), so the bytes are the same."""
        if not ZIP_PIPE or sum(map(len, texts)) < 2 * ZIP_GROUP:
            return super().compress_many(texts)
        from concurrent.futures import ThreadPoolExecutor
        groups, cur, n = [], [], 0
        for t in texts:
            cur.append(t); n += len(t)
            if n >= ZIP_GROUP:
                groups.append(cur); cur, n = [], 0
        if cur:
            groups.append(cur)

        def prep(g):
            if not self.hoist:
                return self.encode_texts(g), None
            hs = [hoist_mod.hoist(t, self.hoist) for t in g]
            return self.encode_texts([o for o, _ in hs]), [f for _, f in hs]

        out, segc, gpu, hstat = [], [], 0.0, dict(hoisted=0, inputs=0, tokens=0)
        with ThreadPoolExecutor(1) as ex:
            fut = ex.submit(prep, groups[0])
            for k in range(len(groups)):
                ids, flags = fut.result()
                if k + 1 < len(groups):
                    fut = ex.submit(prep, groups[k + 1])
                if flags is not None:
                    self._hflags = flags
                    hstat["hoisted"] += sum(flags); hstat["inputs"] += len(flags); hstat["tokens"] += sum(map(len, ids))
                out += self.compress_tokens_many(ids)
                segc += self.seg_counts; gpu += self.stats.get("zip_gpu_s", 0.0)
        self.seg_counts = segc; self.stats["zip_gpu_s"] = gpu; self.stats["zip_groups"] = len(groups)
        if self.hoist:
            self.hoist_stats = hstat
        return out

    def _zip_nmix_choice(self, heads, segs, segm, owner, uniform):
        """v20.3 per-archive switch for the n-gram mixture (gb_archive.compress_archive nmix_probe), exact over the whole input at
        no extra GPU pass: the zip pass runs plain, and as each segment's plain (lo, hi) arrive (zip stream sink, worker thread)
        the mixed bounds are derived from them on the CPU, both range-coded, and the shorter total wins. The mixed bounds are a
        function of the plain ones: lo = A(x) + 2 x and hi = A(x + 1) + 2 (x + 1) for the token's packed column x, and the mixed
        CDF is Q'(j) = A(j) - (A(j) L >> 16) + 2 j + [j > d] (Bq L >> 16) (ngram_mix.mixed_bounds_np, the same int64 ops as the
        GPU kernel _bndm), with the draft column d and weight L from ngram_mix.zip_rows over the segment's rows (markers
        included, as the mixed pass drafts them). The mixture is kept only if its segments' bytes plus the 2-byte version-7
        wrapper are fewer; otherwise self._nmix is set to None and gb_archive writes the plain archive (no wrapper)."""
        from ilogs.engine import ngram_mix as NM
        batched, self._nmix_probe = self._nmix_probe == NMIX_PROBE_BATCHED, False
        t0 = time.time()
        lam = np.asarray(self._nmix, np.int64)
        e = self.eng
        pk = getattr(e, "pk", None)
        inv = pk["inv"].cpu().numpy().astype(np.int64) if pk is not None else None
        okv = pk["ok"].cpu().numpy().astype(bool) if pk is not None else None
        from ilogs.engine import intv2_coder as C2
        Bq = int(C2.TOTAL) - 2 * int(getattr(e, "VL", e.V))  # as zip_cdf.ZipCDF / engine_intv3 (P = present columns)
        V, marker, seglen = int(e.V), self.marker, self.segment
        enc_p, enc_m = [None] * len(segs), [None] * len(segs)
        cpu = [0.0]

        def col(ids):
            if inv is None:
                return ids, (ids >= 0) & (ids < V)
            ic = np.clip(ids, 0, len(inv) - 1)
            return inv[ic], (ids >= 0) & okv[ic]

        def enc(lo, hi):
            en = vc.Encoder()
            vc._native.encode_bounds(en._state, np.ascontiguousarray(lo), np.ascontiguousarray(hi))
            return en.finish()

        from concurrent.futures import ThreadPoolExecutor
        pool = ThreadPoolExecutor(NMIX_CHOICE_THREADS)  # the mixed derivation off the sink thread (numba / native release the GIL)
        futs = []

        def sink(k, lo, hi):  # lo, hi are views valid only during the call: copy for the pool
            enc_p[k] = enc(lo, hi)
            futs.append(pool.submit(mixed, k, np.array(lo), np.array(hi)))

        def mixed(k, lo, hi):
            t = time.time()
            rows = np.asarray(segs[k], np.int64)
            if self._mk is not None and len(segm[k]):
                rows = np.insert(rows, np.asarray(segm[k], np.int64), marker)
            DR, LL = NM.zip_rows([rows], marker, seglen, lam)
            if self._mk is not None:
                keep = rows != marker
                rows, DR, LL = rows[keep], DR[keep], LL[keep]
            x, _ = col(rows)
            d, okd = col(DR)
            okd &= LL > 0
            d = np.where(okd, d, -1)
            L = np.where(okd, LL, 0)
            mlo, mhi = NM.mixed_bounds_np(lo, hi, x, d, L, Bq)
            enc_m[k] = enc(mlo, mhi)
            cpu[0] += time.time() - t

        if batched:  # v21.1: the same mixed bounds, derived in batches by one worker thread (_NmixBatcher)
            pool.shutdown(wait=True)
            bt = _NmixBatcher(self, segs, segm, lam, Bq, col, enc, enc_m, cpu)

            def sink(k, lo, hi):  # noqa: F811
                enc_p[k] = enc(lo, hi)
                bt.put(k, np.array(lo), np.array(hi))
        nm, self._nmix = self._nmix, None  # the GPU pass runs plain
        try:
            self._zip_bounds(segs, sink=sink) if self._mk is None else self._zip_bounds_mk(segs, segm, sink=sink)
            if batched:
                bt.finish()
            for f in futs:
                f.result()
        finally:
            self._nmix = nm
            if batched:
                bt.close()
            else:
                pool.shutdown(wait=True)
        self.stats["zip_gpu_s"] = time.time() - t0
        for k in range(len(segs)):  # the non-stream path returns the bounds instead of calling the sink
            assert enc_p[k] is not None, "zip sink missed a segment"
        bp = sum(len(a) for a, _ in enc_p)
        bm = sum(len(a) for a, _ in enc_m)
        keep = bm + 2 < bp
        self._nmix = nm if keep else None
        self.stats["nmix_probe"] = dict(segs=len(segs), bytes_plain=bp, bytes_mixed=bm, keep=bool(keep), cpu_s=round(cpu[0], 3),
                                        s=round(time.time() - t0, 3), **(bt.stats() if batched else {}))
        encs = enc_m if keep else enc_p
        out = [bytearray(h) for h in heads]
        for k, (i, seg) in enumerate(zip(owner, segs)):
            data, padding = encs[k]
            out[i] += (b"" if uniform else _varint(len(seg))) + _varint(8 * len(data) + padding) + data
        return [bytes(b) for b in out]

    @torch.no_grad()
    def _zip_bounds(self, segs, sink=None):
        """[(lo, hi) int64 arrays per segment]: row p of segment [start] + seg predicts seg[p].
        sink (ILOGS_ZIP_STREAM): instead, sink(k, lo, hi) for every segment k from one worker thread (in completion order; the arrays
        are views of a reused pinned buffer, valid only during the call); returns None after the last call."""
        dev = "cuda"
        S = self.slots
        flat_in, flat_tg = [], []
        tin = None
        if self._zip_up32 and ZIP_NP:  # ILOGS_ZIP_UP32: one int32 upload; the input rows built on the GPU (same values)
            ln = np.array([len(x) for x in segs], dtype=np.int64)
            tg32 = np.concatenate([np.asarray(x, dtype=np.int32) for x in segs]) if ln.sum() else np.zeros(0, np.int32)
            ttg = torch.from_numpy(tg32).to(dev).long()
            tin = torch.empty_like(ttg)
            if len(tin):
                tin[1:] = ttg[:-1]
                st0 = (np.cumsum(ln) - ln)[ln > 0]
                tin[torch.from_numpy(st0).to(dev)] = self.start
        elif ZIP_NP:  # one concatenation; the input row of each segment's first token is the start token
            ln = np.array([len(x) for x in segs], dtype=np.int64)
            if ln.sum():
                tg = np.concatenate([np.asarray(x, dtype=np.int64) for x in segs])
                ti = np.empty_like(tg); ti[1:] = tg[:-1]
                ti[(np.cumsum(ln) - ln)[ln > 0]] = self.start
                flat_in, flat_tg = [ti], [tg]
        else:
            for k, seg in enumerate(segs):
                if seg:
                    flat_in.append(np.asarray([self.start] + seg[:-1], dtype=np.int64)); flat_tg.append(np.asarray(seg, dtype=np.int64))
        if tin is None:
            tin = torch.from_numpy(np.concatenate(flat_in)).to(dev) if flat_in else torch.zeros(0, dtype=torch.int64, device=dev)
            ttg = torch.from_numpy(np.concatenate(flat_tg)).to(dev) if flat_tg else torch.zeros(0, dtype=torch.int64, device=dev)
        lens = [len(s) for s in segs]
        calls = self._zip_calls(lens, S)
        lo_all = torch.empty(len(tin), dtype=torch.int64, device=dev)
        hi_all = torch.empty_like(lo_all)
        offs = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
        r0 = 0
        zg = dict(g={}, seen={})  # ILOGS_ZIP_GRAPH: this call's graphs
        slot_of, self._zip_slot_of = getattr(self, "_zip_slot_of", None), None
        assert slot_of is None or ZIP_PREP
        if ZIP_PREP and ZIP_PREP_CHUNK > 1:  # ILOGS_ZIP_PREP_CHUNK: the same arrays per batch of calls, the next batch built on the host while the GPU runs this one
            N_, pb_ = ZIP_PREP_CHUNK, {}

            def _pb(b):
                if b not in pb_ and b * N_ < len(calls):
                    pb_[b] = _zip_call_arrays(calls[b * N_:(b + 1) * N_], offs, S, self.eng.qzip, dev, slot_of)
                return pb_.get(b)

            def pre(ci):
                pb_.pop(ci // N_ - 1, None)
                return _pb(ci // N_)(ci % N_)
        else:
            pre = _zip_call_arrays(calls, offs, S, self.eng.qzip, dev, slot_of) if ZIP_PREP else None
        fz = self._zip_fcdf(dev) if ZIP_FCDF else None  # ILOGS_ZIP_FCDF: a zip_cdf.ZipCDF or None
        nmr = None  # ngram-mix (ilogs/engine/ngram_mix.py): per row the packed draft column and weight, from the segment's own events
        if getattr(self, "_nmix", None) is not None:
            from ilogs.engine import ngram_mix as _NM
            nmr = _NM.ZipLazy(self, segs, calls, dev) if _NM.LAZY else _NM.zip_prepare(self, segs, fz, ZIP_GRAPH, dev)
        zp = _ZipStream(sink, offs, lo_all, hi_all, dev) if sink is not None else None
        tot_ = int(offs[-1])
        self._prog(0, tot_, force=True)
        for ci, call in enumerate(calls):
            M = sum(t for _, _, t in call)
            self._prog(r0, tot_)
            if zp is not None:  # ILOGS_ZIP_STREAM: every ZIP_STREAM_EVERY calls ship the segments finished by the calls already queued,
                # then note the segments whose last rows are in this call
                if ci % ZIP_STREAM_EVERY == 0 and ci:
                    zp.ship()
                zp.done.extend(k for k, a, t in call if a + t == lens[k])
            if ZIP_PREP and ZIP_PREP_CHUNK > 1 and ci % ZIP_PREP_CHUNK == 1:  # call ci - 1 is queued: build the next batch now
                _pb(ci // ZIP_PREP_CHUNK + 1)
            if pre is not None:  # ILOGS_ZIP_PREP: every call's rows and tiles built at once and uploaded once (no host sync per call)
                rs, rp, tl_, idx = pre(ci)
            else:
                rs, rp, tl_ = tiles_for([k % S for k, _, _ in call], [a for _, a, _ in call], [t for _, _, t in call], dev, qt=self.eng.qzip)
                idx = torch.from_numpy(np.concatenate([np.arange(offs[k] + a, offs[k] + a + t) for k, a, t in call])).to(dev)
            if nmr is not None and _NM.LAZY:
                nmr.ready(ci)
            if ZIP_GRAPH and M >= 2048 and nmr is None:
                zr = self._zip_graph_call(zg, tin[idx], rs, rp, tl_, ttg[idx])
                if zr is not None:
                    lo_all[idx] = zr[0]; hi_all[idx] = zr[1]
                    r0 += M
                    continue
            h = self.eng.forward(tin[idx], rs, rp, tl_, qt=self.eng.qzip)
            if getattr(self, "cdf_tile", False) and CDF_FOLD and hasattr(self.eng, "head_bounds"):
                lo, hi = self.eng.head_bounds(h, ttg[idx])
                lo_all[idx] = lo; hi_all[idx] = hi
                r0 += M
                continue
            if fz is not None:
                for c in range(0, M, ZIP_HCHUNK):
                    ix = idx[c:c + ZIP_HCHUNK]
                    lo, hi = fz.bounds(h[c:c + ZIP_HCHUNK], ttg[ix]) if nmr is None else _NM.zip_bounds(fz, h[c:c + ZIP_HCHUNK], ttg[ix], *(nmr.rows(ix) if _NM.LAZY else (nmr[0][ix], nmr[1][ix])))
                    lo_all[ix] = lo; hi_all[ix] = hi
                r0 += M
                continue
            for c in range(0, M, 2048):
                lg = self.eng.logits(h[c:c + 2048])
                lo, hi = vc.bounds_rows_block(lg, ttg[idx[c:c + 2048]])
                lo_all[idx[c:c + 2048]] = lo; hi_all[idx[c:c + 2048]] = hi
            r0 += M
        if nmr is not None and _NM.LAZY:
            nmr.close()
        self._prog(tot_, tot_, force=True)
        if zp is not None:
            zp.done.extend(k for k in range(len(segs)) if lens[k] == 0)
            zp.finish()
            if zg["g"]:
                self.stats["zip_graph"] = dict(graphs=len(zg["g"]), replays=sum(e["n"] for e in zg["g"].values()), calls=len(calls))
                zg.clear()
                self.eng.last = self.eng.last_tmax = self.eng.pref = None
            return None
        lo_h, hi_h = lo_all.cpu().numpy(), hi_all.cpu().numpy()
        if zg["g"]:
            self.stats["zip_graph"] = dict(graphs=len(zg["g"]), replays=sum(e["n"] for e in zg["g"].values()), calls=len(calls))
            zg.clear()
            self.eng.last = self.eng.last_tmax = self.eng.pref = None
        return [(lo_h[offs[k]:offs[k + 1]], hi_h[offs[k]:offs[k + 1]]) for k in range(len(segs))]

    def _zip_fcdf(self, dev):
        """ILOGS_ZIP_FCDF: the fused zip CDF for this archive's head (after set_pack), or None where it does not apply (tile-octave
        CDF, the int-v2 engine, a gathered head under a vocabulary mask)."""
        from ilogs.engine import intv2_coder as C2
        eng = self.eng
        if (getattr(self, "cdf_tile", False) or C2.CDF_FMT[0] or vc.bounds_rows_block is not C2.bounds_fused or not hasattr(eng, "head_u16_ok")
                or not eng.head_u16_ok()):
            return None
        from ilogs.engine.zip_cdf import ZipCDF
        return ZipCDF(eng, ZIP_HCHUNK, dev)

    def _zip_graph_call(self, zg, tok, rs, rp, tl_, tg):
        """One zip call (forward at qzip + logits + bounds in 2048-row chunks, as _zip_bounds) through a CUDA graph of its
        (rows, tiles) shape: -> (lo, hi) int64 [M] views of the graph's buffers (read before the next call), or None (run it
        directly: first sighting of the shape, which also compiles the kernels and sizes the persistent buffers, or no room)."""
        eng, key = self.eng, (int(tok.shape[0]), int(tl_.shape[1]))
        e = zg["g"].get(key)
        if e is None:
            zg["seen"][key] = zg["seen"].get(key, 0) + 1
            if zg["seen"][key] < 2 or len(zg["g"]) >= ZIP_GRAPH:
                return None
            M = key[0]
            b = dict(tok=tok.clone(), rs=rs.clone(), rp=rp.clone(), tl=tl_.clone(), tg=tg.clone(),
                     lo=torch.zeros(M, dtype=torch.int64, device=tok.device), hi=torch.zeros(M, dtype=torch.int64, device=tok.device))
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                h = eng.forward(b["tok"], b["rs"], b["rp"], b["tl"], qt=eng.qzip)
                lg = None
                if getattr(self, "cdf_tile", False) and CDF_FOLD and hasattr(eng, "head_bounds"):
                    lo, hi = eng.head_bounds(h, b["tg"])
                    b["lo"].copy_(lo); b["hi"].copy_(hi)
                else:
                    for c in range(0, M, 2048):
                        lg = eng.logits(h[c:c + 2048])
                        lo, hi = vc.bounds_rows_block(lg, b["tg"][c:c + 2048])
                        b["lo"][c:c + 2048] = lo; b["hi"][c:c + 2048] = hi
                del h, lg, lo, hi
            eng.last = eng.last_tmax = eng.pref = None  # tensors of the graph's pool
            e = zg["g"][key] = dict(g=g, b=b, n=0)
        b = e["b"]
        b["tok"].copy_(tok); b["rs"].copy_(rs); b["rp"].copy_(rp); b["tl"].copy_(tl_); b["tg"].copy_(tg)
        e["g"].replay()
        e["n"] += 1
        return b["lo"], b["hi"]

    def _prog(self, done, total, force=False):
        """Report progress to self.progress (at most every 0.5 s unless force); host-side counts, no byte change."""
        cb = self.progress
        if cb is None:
            return
        t = time.time()
        if force or t - self._prog_t >= 0.5:
            self._prog_t = t
            try:
                cb(int(done), int(total))
            except Exception:  # noqa: BLE001  (a broken progress callback must not break coding)
                self.progress = None

    def _zip_calls(self, lens, S):
        """Forward calls [[(segment, first position, rows), ..], ..] of at most zip_rows rows and S - 1 segments (slot =
        segment index mod S never repeats within a call; a segment split across calls keeps its slot). With a ring cache
        (ring_rows > 0) a call holds at most ring_rows positions of a segment: groups of segments advance together."""
        C = self.ring_rows
        if not C:
            calls, cur, rows, nseg = [], [], 0, 0
            for k, n in enumerate(lens):
                a = 0
                while a < n:
                    take = min(n - a, self.zip_rows - rows)
                    if take <= 0 or nseg >= S - 1:
                        calls.append(cur); cur, rows, nseg = [], 0, 0
                        continue
                    cur.append((k, a, take)); rows += take; a += take
                    if a >= n:
                        nseg += 1
            if cur:
                calls.append(cur)
            return calls
        G = max(1, min(S - 1, self.zip_rows // C))
        calls = []
        if ZIP_SORT and ZIP_PREP:  # groups of G segments of similar length; slot = place in the group (groups run one after another)
            order = np.argsort(-np.asarray(lens, dtype=np.int64), kind="stable")
            self._zip_slot_of = np.zeros(len(lens), dtype=np.int64)
            for g0 in range(0, len(order), G):
                grp = [int(k) for k in order[g0:g0 + G] if lens[k]]
                self._zip_slot_of[grp] = np.arange(len(grp))
                for a in range(0, max([lens[k] for k in grp], default=0), C):
                    calls.append([(k, a, min(C, lens[k] - a)) for k in grp if lens[k] > a])
            return calls
        for g0 in range(0, len(lens), G):
            grp = [k for k in range(g0, min(g0 + G, len(lens))) if lens[k]]
            for a in range(0, max([lens[k] for k in grp], default=0), C):
                calls.append([(k, a, min(C, lens[k] - a)) for k in grp if lens[k] > a])
        return calls

    # ------------------------------------------------------------ unzip
    def _decode(self, jobs):
        """jobs: [(text index, context tokens (empty), (n, data, padding), ...)] -> {text index: [segment tokens]}."""
        out = {}
        if not jobs:
            return out
        if self.spec:
            return self._decode_spec(jobs)
        dev = "cuda"
        g = gpu_range.GpuRange([(d, p, n) for _, _, (n, d, p), *_ in jobs], dev)
        counts = [n for _, _, (n, _, _), *_ in jobs]
        S = self.slots
        st = self._state(S, dev)
        st["stream"].fill_(-1)
        order = sorted(range(len(jobs)), key=lambda j: -counts[j])  # longest first
        free = list(range(S))
        active = {}  # slot -> (stream, finish step)
        step = 0
        q = 0
        t0 = time.time(); replays = 0
        tot_, fin_ = int(sum(counts)), 0
        self._prog(0, tot_, force=True)
        while q < len(order) or active:
            # admit into free slots
            adm_s, adm_g = [], []
            while free and q < len(order):
                j = order[q]; q += 1
                if counts[j] == 0:
                    continue
                s = free.pop()
                active[s] = (j, step + counts[j]); adm_s.append(s); adm_g.append(j)
            if adm_s:
                si = torch.tensor(adm_s, device=dev)
                st["stream"][si] = torch.tensor(adm_g, device=dev)
                st["pos"][si] = 0
                st["tok"][si] = self.start
            if not active:
                break
            # rows: the active slots, padded to a bucket with the scratch slot S
            act = sorted(active)
            R = self._bucket(len(act))
            rows = act + [S] * (R - len(act))
            gr = self._graph(R, g, st)
            gr["row_slot"].copy_(torch.tensor(rows, device=dev))
            until = min(f for _, f in active.values())
            for _ in range(until - step):
                if PROF and replays == max(counts) // 2:  # 16 steps at mid context into self.stats["prof"]
                    from torch.profiler import profile, ProfilerActivity
                    prof = profile(activities=[ProfilerActivity.CUDA]); prof.__enter__(); prof_end = replays + 16
                if self.graphs:
                    gr["graph"].replay()
                else:
                    gr["step"]()
                replays += 1
                if PROF and replays == locals().get("prof_end"):
                    torch.cuda.synchronize(); prof.__exit__(None, None, None)
                    agg = self.stats.setdefault("prof", {})
                    for ev in prof.key_averages():
                        t = getattr(ev, "device_time_total", 0) or 0
                        if t:
                            agg[ev.key[:60]] = agg.get(ev.key[:60], 0) + t / 1000 / 16  # ms per step
            step = until
            for s in [s for s, (_, f) in active.items() if f <= step]:
                fin_ += counts[active[s][0]]
                del active[s]; free.append(s)
            self._prog(fin_ + sum(counts[j] - (f - step) for j, f in active.values()), tot_)
        torch.cuda.synchronize()
        self._prog(tot_, tot_, force=True)
        self.stats.update(unzip_gpu_s=time.time() - t0, unzip_steps=replays, slots=S)
        g.check()
        logged = g.logged()
        for j, (i, *_rest) in enumerate(jobs):
            out.setdefault(i, []).append(logged[j])
        self._graphs.clear()  # graphs hold this batch's GpuRange tensors
        return out

    def _decode_spec(self, jobs, chunk=16):
        """Speculative unzip: each step verifies D = spec n-gram drafts per active slot (one attention tile: the slot's
        current token and its D drafts at consecutive positions). A segment advances 1 .. D + 1 tokens per step, so the host
        replays the step graph in chunks and then reads which slots are done (one small copy per chunk)."""
        from ilogs.engine import gpu_draft
        dev = "cuda"
        out = {}
        sm = getattr(self, "_stream", None)  # GB archive ILOGS_UNZIP_STREAM (ilogs/archive/unzip_stream.py): CPU post-processing during the decode
        if sm is not None:
            sm.start(jobs)
        g = gpu_range.GpuRange([(d, p, n) for _, _, (n, d, p), *_ in jobs], dev)
        if self.drafter == "mg":
            GpuDrafterMG = _research.load('gpu_draft_mg').GpuDrafterMG
            dr = None if self.head and not HYBRID else GpuDrafterMG(g, self.spec, vc._NgramDrafter.ORDERS, self.start, tbits=int(os.environ.get("ILOGS_DRAFT_TBITS", 20)))
        else:
            dr = None if self.head and not HYBRID else gpu_draft.GpuDrafter(g, self.spec, vc._NgramDrafter.ORDERS, self.start, tbits=int(os.environ.get("ILOGS_DRAFT_TBITS", 20)))
        counts = [n for _, _, (n, _, _), *_ in jobs]
        # small_rows (decoder side, same bytes): archives of at most small_max_tokens coded positions never fill the GPU, so their
        # steps verify up to small_rows rows (every live slot's drafts) instead of the gate's (1 + gate_k) R; 0 = off
        self._small = self.small_rows if self.small_rows and self.gate_k and sum(counts) <= self.small_max_tokens else 0
        # SMALL_REUSE (same bytes): in such an archive a step whose live slots fit an already captured row bucket replays that graph
        # (more padding rows, which cost little at small R) instead of capturing a smaller bucket (~0.1-0.3 s each)
        reuse = SMALL_REUSE and bool(self.gate_k) and sum(counts) <= self.small_max_tokens
        cpu, off_np, n_host, pend, pulled, host_s = None, None, None, None, 0, 0.0
        cth = cfut = None  # ILOGS_CPU_THREAD
        self._ct = None
        if self.gate_k and self.cpu_draft and can_fork() and sum(counts) >= int(os.environ.get("ILOGS_CPU_DRAFT_MIN", CPU_DRAFT_MIN)):
            # CPU drafter (ilogs-finetune specx): workers build context-hash -> chain tables
            from ilogs.engine import cpu_draft as CD
            assert self.spec == CD.DM, f"cpu_draft needs spec = {CD.DM}"
            off_np = g.off.cpu().numpy()
            cpu = self._cpu_drafter(len(g.tok), len(counts), np.r_[off_np, len(g.tok) - 1], CD)
            O, T = len(CD.ORDERS), 1 << 19
            self._ct = dict(key=torch.zeros(O * T, dtype=torch.int64, device=dev), dtok=torch.full((O * T, CD.DM), -1, dtype=torch.int32, device=dev),
                            dsc=torch.zeros(O * T, CD.DM, dtype=torch.float32, device=dev), ord=torch.tensor(CD.ORDERS, dtype=torch.int64, device=dev), T=T, CD=CD)
            n_host = np.zeros(len(counts), np.int64)
            if self._cpu_thread and self._cpu_fast:
                from concurrent.futures import ThreadPoolExecutor
                cth = ThreadPoolExecutor(1)
        self._ix = None
        if self.gate_k and self.ngram_index:  # corpus index drafts, mixed per token with the in-archive chain
            NG = _research.load('specx.ngram_gpu')
            self._ix = NG.IxMix(self.ngram_index, self.spec, dev=dev)
            self._ix.bind(g)
        self._mkt = None
        self._nm = None  # ngram-mix: the slot tables of this decode (gate_fused.make_step reads them)
        if getattr(self, "_nmix", None) is not None:
            from ilogs.engine import ngram_mix as _NM
            assert self.gate_k, "ngram-mix decodes with the gated step only"
            self._nm = _NM.Unzip(self, self._nmix, 0)
        if self._mk is not None:  # per job: its markers (segment indices), each list closed by a sentinel; ptr[j] = next marker
            # with a draft head, marker steps leave its memory slightly misaligned: drafts get worse there, bytes never change
            flat, ptr, done = [], [], {}
            for (i, _c, (n, _d, _p), *_r) in jobs:
                a = done.get(i, 0); done[i] = a + n
                m = np.asarray(self._mk[i], dtype=np.int64)
                ptr.append(len(flat)); flat += (m[(m >= a) & (m < a + n)] - a).tolist() + [1 << 40]
            ptr.append(len(flat)); flat.append(1 << 40)  # the scratch stream (s = -1 rows)
            self._mkt = (torch.tensor(flat, dtype=torch.int64, device=dev), torch.tensor(ptr, dtype=torch.int64, device=dev))
        S = self.slots
        st = self._state(S, dev)
        st["stream"].fill_(-1)
        order = sorted(range(len(jobs)), key=lambda j: -counts[j])
        # logits rows (slots x (drafts + 1)) x vocabulary must stay below 2**31 elements (int32 offsets in the kernels)
        cap = self._rows_cap(S)[0]
        if sm is not None:
            order = sm.order(counts, cap)
        free = list(range(cap))
        active = {}  # slot -> stream
        q = 0
        t0 = time.time(); replays = 0; syncs = 0
        idl = dict(ev=[], pub=0.0, pull=0.0, h2d=0.0, wait=0.0, chunks=0)  # ILOGS_UNZIP_IDLE
        t_drain, drain_step, drain_tok0, cap_s, cap0 = None, 0, 0, 0.0, 0.0  # cap_s: time capturing new CUDA graphs (once per shape)
        ad = _SpecAdapt(self.spec, t0) if self.spec_adapt and not self.gate_k else None  # gate_k: the budget, not D, sets the rows
        if ad and self._mkt is not None:
            ad.Ds = [D for D in ad.Ds if D >= 1]  # a marker step needs a second row
        pipe = UNZIP_PIPE if (UNZIP_PIPE and ad is None and 0 < UNZIP_PIPE < chunk and not PROF and not SEL_LOG) else 0
        h2d = (lambda x: _h2d(x, dev)) if pipe else (lambda x: torch.tensor(x, device=dev))  # noqa: E731
        tot_, fin_ = int(sum(counts)), 0
        self._prog(0, tot_, force=True)
        while q < len(order) or active:
            adm_s, adm_g = [], []
            nn_c = None
            while free and q < len(order):
                j = order[q]; q += 1
                if counts[j] == 0:
                    continue
                s = free.pop(); active[s] = j; adm_s.append(s); adm_g.append(j)
            if adm_s:
                si = h2d(adm_s)
                st["stream"][si] = h2d(adm_g)
                st["pos"][si] = 0
                st["tok"][si] = self.start
                if self.head is not None:
                    self.head.reset(si)
            if not active:
                break
            act = sorted(active)
            if t_drain is None and q >= len(order) and len(act) < cap:  # the queue is empty and slots start to idle: the drain
                torch.cuda.synchronize(); t_drain = time.time(); drain_step = replays
                if "drain_on" in st:  # ILOGS_DRAIN_CRIT (gate_fused): favour the slowest slots' drafts from here on
                    st["drain_on"].fill_(1)
                drain_tok0 = int(g.n.sum()); cap0 = cap_s  # tokens decoded and capture time before the drain: the steady phase
            R = self._bucket(len(act), cap)
            if reuse:
                have = [k[1] for k in self._graphs if k[0] == "gate" and k[2] == self._small and k[1] >= R]
                R = min(have) if have else R
            rows = act + [S] * (R - len(act))
            D = ad.pick(R) if ad else self.spec
            fresh = (("gate", R, self._small) if self.gate_k and FRESH_KEY else ("spec", R, D)) not in self._graphs
            if fresh:
                if cfut is not None:  # ILOGS_CPU_THREAD: the helper's CUDA calls (event wait, pinned alloc) must not run during the capture
                    cfut.result()
                torch.cuda.synchronize(); tc = time.time()
            gr = self._graph_gate(R, g, st, dr) if self.gate_k else self._graph_spec(R, g, st, dr, D)
            if fresh:
                torch.cuda.synchronize(); cap_s += time.time() - tc
            gr["row_slot"].copy_(h2d(rows), non_blocking=bool(pipe))
            prof = None
            if PROF and (syncs % PROF_EVERY == 4 if PROF_EVERY else syncs in (4, 5, 6)):
                from torch.profiler import profile, ProfilerActivity
                prof = profile(activities=[ProfilerActivity.CUDA]); prof.__enter__()
            if UNZIP_IDLE:
                ie0 = torch.cuda.Event(enable_timing=True); ie0.record()
            for ri in range(chunk):
                if pipe and ri == chunk - pipe:  # ILOGS_UNZIP_PIPE: the done flags (and stream ids) after chunk - T steps, async
                    a = h2d(act)
                    sa = st["stream"][a]
                    fl_h = torch.empty(3, len(act), dtype=torch.int64, pin_memory=True)
                    fl_h.copy_(torch.stack([g.n[sa], g.count[sa], sa]), non_blocking=True)
                    fl_ev = torch.cuda.Event(); fl_ev.record()
                if self.graphs:
                    gr["graph"].replay()
                else:
                    gr["step"]()
                replays += 1
                if SEL_LOG and self.gate_k:  # ILOGS_SEL_LOG: log sampled steady steps (research/compress/ilogs_research/sel_log.py)
                    sel_log = _research.load('sel_log'); sel_log.after_step(self, R, cap, replays, t_drain is None, chunk)
            if UNZIP_IDLE:
                ie1 = torch.cuda.Event(enable_timing=True); ie1.record(); idl["ev"].append((ie0, ie1, t_drain is None))
            if cpu is not None:  # while the GPU runs this chunk: last chunk's tokens to the workers, their rewritten rows to the GPU table
                th = time.time()
                if pend is not None:
                    if pipe:  # the token gather of the last chunk was async: wait for its copy (done before this chunk ran)
                        pend[3].synchronize(); pend = (pend[0], pend[1], pend[2].numpy())
                    cpu.publish(*pend); pend = None
                t1_ = time.time()
                if cth is not None:  # ILOGS_CPU_THREAD: launch the buffer the helper filled during the last chunk, start the next fill
                    fr = cfut.result() if cfut is not None else None
                    t2_ = time.time()
                    if fr is not None:
                        pulled += fr[0]
                        self._cpu_rows_launch(fr[1], fr[0], self._ct, dev)
                    cfut = cth.submit(self._cpu_rows_fill, cpu, self._cpu_fast >= 2, self._ct["CD"].DM)
                    rws = ()
                else:
                    rws = cpu.pull() if self._cpu_fast < 2 else cpu.pull(uniq=False)
                    t2_ = time.time()
                if len(rws):
                    pulled += len(rws)
                    ca, ct, DMc = cpu.a, self._ct, self._ct["CD"].DM
                    if self._cpu_fast:
                        self._cpu_rows_h2d(rws, ca, ct, DMc, dev)
                    else:
                        ri = torch.from_numpy(rws).pin_memory().to(dev, non_blocking=True)
                        ct["dtok"].index_copy_(0, ri, torch.from_numpy(ca["dtok"].reshape(-1, DMc)[rws]).pin_memory().to(dev, non_blocking=True))
                        ct["dsc"].index_copy_(0, ri, torch.from_numpy(ca["dsc"].reshape(-1, DMc)[rws]).pin_memory().to(dev, non_blocking=True))
                        ct["key"].index_copy_(0, ri, torch.from_numpy(ca["key"].reshape(-1)[rws]).pin_memory().to(dev, non_blocking=True))
                host_s += time.time() - th
                if UNZIP_IDLE and t_drain is None:
                    idl["pub"] += t1_ - th; idl["pull"] += t2_ - t1_; idl["h2d"] += time.time() - t2_
            if prof is not None:
                torch.cuda.synchronize(); prof.__exit__(None, None, None)
                agg = self.stats.setdefault("prof", {})
                for ev in prof.key_averages():
                    t = getattr(ev, "device_time_total", 0) or 0
                    if t:
                        k = ev.key[:60]; agg[k] = agg.get(k, 0) + t / 1000 / (3 * chunk)  # ms per step

            if pipe:
                tw_ = time.time()
                fl_ev.synchronize()  # the GPU is still busy with the last T replays
                if UNZIP_IDLE and t_drain is None:
                    idl["wait"] += time.time() - tw_; idl["chunks"] += 1
                nn_c = fl_h[:2].numpy()
                done = (nn_c[0] >= nn_c[1]).tolist(); syncs += 1
                if cpu is not None:
                    th = time.time()
                    sa_np = fl_h[2].numpy().copy()
                    lens = nn_c[0] - n_host[sa_np]
                    if lens.sum():
                        idx = np.repeat(off_np[sa_np] + n_host[sa_np] - (np.cumsum(lens) - lens), lens) + np.arange(lens.sum())
                        tk_h = torch.empty(len(idx), dtype=g.tok.dtype, pin_memory=True)
                        tk_h.copy_(g.tok[_h2d(idx, dev)], non_blocking=True)
                        ev = torch.cuda.Event(); ev.record()
                        pend = (sa_np, nn_c[0].copy(), tk_h, ev)
                        n_host[sa_np] = nn_c[0]
                    host_s += time.time() - th
            elif ad:
                a = torch.tensor(act, device=dev)
                sa = st["stream"][a]
                both = torch.cat([(g.n[sa] >= g.count[sa]).long(), st["cnt"]]).cpu().tolist(); syncs += 1
                done, cn = both[:-2], both[-2:]
                ad.measure(R, D, cn[0] + cn[1], time.time(), fresh or bool(adm_s))
            elif cpu is not None:
                a = torch.tensor(act, device=dev)
                sa = st["stream"][a]
                nn_c = torch.stack([g.n[sa], g.count[sa]]).cpu().numpy(); syncs += 1
                done = (nn_c[0] >= nn_c[1]).tolist()
                th = time.time()
                sa_np = sa.cpu().numpy()
                lens = nn_c[0] - n_host[sa_np]
                if lens.sum():  # the tokens decoded since the last chunk (one small gather and copy)
                    idx = np.repeat(off_np[sa_np] + n_host[sa_np] - (np.cumsum(lens) - lens), lens) + np.arange(lens.sum())
                    pend = (sa_np, nn_c[0].copy(), g.tok[torch.from_numpy(idx).to(dev)].cpu().numpy())
                    n_host[sa_np] = nn_c[0]
                host_s += time.time() - th
            else:
                a = torch.tensor(act, device=dev)
                sa = st["stream"][a]
                done = (g.n[sa] >= g.count[sa]).cpu().tolist(); syncs += 1
            fin = []
            for s, d in zip(act, done):
                if d:
                    fin.append(active[s])
                    del active[s]; free.append(s)
                    st["stream"][s] = -1
            if self.progress is not None:  # finished streams' counts plus, where this chunk already copied them, the live streams' positions
                fin_ += sum(counts[j] for j in fin)
                live = int(np.asarray(nn_c[0])[~np.asarray(done, dtype=bool)].sum()) if nn_c is not None else 0
                self._prog(fin_ + live, tot_)
            if sm is not None:
                sm.on_done(fin, g, bool(pipe))
            if STEP_LOG:  # ILOGS_STEP_LOG: live slots at the chunk start, row bucket, finished, accepted / slot-steps so far, time
                torch.cuda.synchronize()
                self.__dict__.setdefault("_slog", []).append((replays, len(act), R, len(fin), *st["cnt"].tolist(), time.time() - t0))
        self._prog(tot_, tot_, force=True)
        if cth is not None:  # ILOGS_CPU_THREAD: the last fill is dropped (no step left to draft for)
            if cfut is not None:
                cfut.result()
            cth.shutdown(wait=True)
        torch.cuda.synchronize()
        if sm is not None and pipe:
            sm.on_done([], g, True)  # the last async gather
        if cpu is not None:
            self.stats["cpu_draft"] = dict(workers=self.cpu_draft, host_s=round(host_s, 2), rows_pulled=pulled)
        if UNZIP_IDLE and idl["ev"]:  # steady chunks: GPU busy (first to last replay) and the gap to the next chunk's first replay
            ev = idl.pop("ev")
            busy = [a.elapsed_time(b) for a, b, s_ in ev if s_]
            gap = [ev[i][1].elapsed_time(ev[i + 1][0]) for i in range(len(ev) - 1) if ev[i][2] and ev[i + 1][2]]
            self.stats["unzip_idle"] = dict(chunks=len(busy), chunk=chunk, busy_ms_per_step=round(sum(busy) / max(len(busy), 1) / chunk, 3),
                                            gap_ms_per_step=round(sum(gap) / max(len(gap), 1) / chunk, 3),
                                            **{k + "_ms_per_chunk": round(1e3 * v / max(idl["chunks"], 1), 2) for k, v in idl.items() if k != "chunks"})
        if cpu is not None and (not CPU_REUSE or cpu.L > CPU_REUSE_MAX_L):
            cpu.close(); self._cpud = None
        if self._ix is not None:
            self.stats["ngram_index"] = self._ix.summary()
            self._ix = None
        cn = st["cnt"].tolist(); st["cnt"].zero_()
        self._nm = None
        if "drain_on" in st:
            st["drain_on"].zero_()
        if "gate_agr" in st:  # ILOGS_GATE_AGREE: accepted / expected per (chain used, chains agree, depth), cumulative
            ga = st["gate_agr"].cpu().numpy()
            self.stats["gate_agr"] = dict(expected=ga[0].round(1).tolist(), accepted=ga[1].tolist())
        t_end = time.time()
        tot = int(g.count.sum())
        # timing model for a 1 GB estimate: steady = full occupancy (all `cap` slots busy), drain = after the queue empties
        # (once per archive), capture = new CUDA graphs (once per shape); steady_s excludes the capture time spent in it
        self.stats.update(drain_s=round(t_end - t_drain, 2) if t_drain else 0.0, drain_steps=replays - drain_step if t_drain else 0,
                          steady_s=round(t_drain - t0 - cap0, 3) if t_drain and drain_step else 0.0,
                          steady_tokens=drain_tok0 if t_drain else tot, tokens_total=tot, capture_s=round(cap_s, 2), cap_slots=cap,
                          n_jobs=len(order))
        self.stats.update(unzip_gpu_s=t_end - t0, unzip_steps=replays, syncs=syncs, slots=S, spec=self.spec, small_rows=self._small,
                          accepted_per_step=round(cn[0] / max(cn[1], 1), 4), slot_steps=cn[1], head=self.head is not None,
                          spec_adapt=ad.summary() if ad else None, unzip_pipe=pipe)
        if SEL_LOG and self.gate_k:  # ILOGS_SEL_LOG: add the decoded events and write the sampled steps (research/compress/ilogs_research/sel_log.py)
            sel_log = _research.load('sel_log'); sel_log.finish(self, g)
        if STEP_LOG and getattr(self, "_slog", None):
            import sys as _sys
            os.makedirs(STEP_LOG, exist_ok=True)
            np.save(os.path.join(STEP_LOG, f"{os.environ.get('GB_TAG', 'x')}_{_sys.argv[1] if len(_sys.argv) > 1 else 'set'}_{os.getpid()}.npy"),
                    np.array(self._slog, dtype=np.float64))
            self._slog = []
        g.check()
        if getattr(self, "_np_log", False):  # GB archive, ILOGS_UNZIP_NP: int64 array views, no per-token Python ints
            tk, o_, c_ = g.tok.cpu().numpy(), g.off.cpu().numpy(), g.count.cpu().numpy()
            logged = [tk[a:a + n] for a, n in zip(o_, c_)]
        else:
            logged = g.logged()
        for j, (i, *_rest) in enumerate(jobs):
            out.setdefault(i, []).append(logged[j])
        self._graphs.clear()
        return out

    def _cpu_drafter(self, L, S, off, CD):
        """The coder's CPU drafter, reset for this decode (L tokens, S streams), or a new one when there is none, it is too
        small, or it is not healthy (a dead worker, or no acknowledgement within reset's timeout)."""
        d = getattr(self, "_cpud", None)
        if d is not None and CPU_REUSE and d.reset(L, S, off):
            self.stats["cpu_draft_reused"] = True
            return d
        if d is not None:
            d.close()
        self._cpud = None
        small = CPU_REUSE and L <= CPU_REUSE_MAX_L
        d = CD.CpuDrafter(min(max(L, 2 << 20), CPU_REUSE_MAX_L) if small else L, max(S, 8192) if small else S, off,
                          W=self.cpu_draft, tbits=19, DEPTH=CD.DM)
        self._cpud = d
        self.stats["cpu_draft_reused"] = False
        return d

    def _cpu_rows_fill(self, cpu, nouniq, DM):
        """ILOGS_CPU_THREAD (helper thread): pull the rewritten rows and gather them into the next pinned staging buffer (after the
        event behind that buffer's last copies) -> (rows, buffer) or None."""
        rws = cpu.pull(uniq=False) if nouniq else cpu.pull()
        k = len(rws)
        if not k:
            return None
        self._hbi = bi = (getattr(self, "_hbi", 0) + 1) % 2
        hb = self.__dict__.setdefault("_hb", [None, None])
        b = hb[bi]
        if b is not None:
            b["ev"].synchronize()
        if b is None or b["cap"] < k:
            cap = int(k * 1.5) + 4096
            b = hb[bi] = dict(cap=cap, ev=torch.cuda.Event(), r=torch.empty(cap, dtype=torch.int64, pin_memory=True),
                              dt=torch.empty(cap, DM, dtype=torch.int32, pin_memory=True), ds=torch.empty(cap, DM, dtype=torch.float32, pin_memory=True),
                              ky=torch.empty(cap, dtype=torch.int64, pin_memory=True))
        ca = cpu.a
        b["r"].numpy()[:k] = rws
        np.take(ca["dtok"].reshape(-1, DM), rws, axis=0, out=b["dt"].numpy()[:k])
        np.take(ca["dsc"].reshape(-1, DM), rws, axis=0, out=b["ds"].numpy()[:k])
        np.take(ca["key"].reshape(-1), rws, out=b["ky"].numpy()[:k])
        return k, b

    def _cpu_rows_launch(self, b, k, ct, dev):
        """ILOGS_CPU_THREAD (main thread): the filled buffer's first k rows into the GPU table, then the buffer's event."""
        rd = b["r"][:k].to(dev, non_blocking=True)
        ct["dtok"].index_copy_(0, rd, b["dt"][:k].to(dev, non_blocking=True))
        ct["dsc"].index_copy_(0, rd, b["ds"][:k].to(dev, non_blocking=True))
        ct["key"].index_copy_(0, rd, b["ky"][:k].to(dev, non_blocking=True))
        b["ev"].record()

    def _cpu_rows_h2d(self, rws, ca, ct, DM, dev):
        """ILOGS_CPU_FAST: the rewritten CPU-draft rows into the GPU table through two reused pinned buffers (alternating; a buffer
        is refilled only after the event recorded behind its last copies), gathered by np.take straight into pinned memory."""
        k = len(rws)
        self._hbi = bi = (getattr(self, "_hbi", 0) + 1) % 2
        hb = self.__dict__.setdefault("_hb", [None, None])
        b = hb[bi]
        if b is not None:
            b["ev"].synchronize()
        if b is None or b["cap"] < k:
            cap = int(k * 1.5) + 4096
            b = hb[bi] = dict(cap=cap, ev=torch.cuda.Event(), r=torch.empty(cap, dtype=torch.int64, pin_memory=True),
                              dt=torch.empty(cap, DM, dtype=torch.int32, pin_memory=True), ds=torch.empty(cap, DM, dtype=torch.float32, pin_memory=True),
                              ky=torch.empty(cap, dtype=torch.int64, pin_memory=True))
        r, dt, ds, ky = b["r"][:k], b["dt"][:k], b["ds"][:k], b["ky"][:k]
        r.numpy()[:] = rws
        np.take(ca["dtok"].reshape(-1, DM), rws, axis=0, out=dt.numpy())
        np.take(ca["dsc"].reshape(-1, DM), rws, axis=0, out=ds.numpy())
        np.take(ca["key"].reshape(-1), rws, out=ky.numpy())
        rd = r.to(dev, non_blocking=True)
        ct["dtok"].index_copy_(0, rd, dt.to(dev, non_blocking=True))
        ct["dsc"].index_copy_(0, rd, ds.to(dev, non_blocking=True))
        ct["key"].index_copy_(0, rd, ky.to(dev, non_blocking=True))
        b["ev"].record()

    def _spec_logits(self, rows):
        """v17: one logits buffer for every captured spec graph (row buckets replay one at a time on one stream), sized for the
        largest bucket; each graph used to allocate its own, which ran out of memory at short segments (many slots, many buckets)."""
        dt = getattr(self.eng, "logits_dtype", torch.bfloat16)
        b = getattr(self, "_slg", None)
        if b is None or b.shape[0] < rows or b.dtype != dt or b.shape[1] != getattr(self.eng, "VL", self.eng.V):
            self._slg = b = torch.empty(max(rows, self._rows_cap(self.slots)[1]), getattr(self.eng, "VL", self.eng.V), dtype=dt, device="cuda")
        return b[:rows]

    def _rows_cap(self, S):
        """(slot cap, logits rows of the largest step): rows x vocabulary must stay below 2**31 (int32 offsets in the kernels)."""
        lim = (2 ** 31 - 1) // getattr(self.eng, "VL", self.eng.V)
        if GATE_CAP and self.gate_k:  # gate steps: R + K rows, K <= gate_k R + 1 (or DRAIN_ROWS - R)
            per = 1 + min(self.gate_k, self.spec)
            cap = max(8, min(S, int((lim - 2) / per)))
            assert DRAIN_ROWS <= lim, "ILOGS_DRAIN_ROWS above the int32 logits limit"
            return cap, max(int(cap * per) + 2, DRAIN_ROWS)
        cap = max(8, min(S, lim // (self.spec + 1)))
        return cap, cap * (self.spec + 1)

    def _graph_gate(self, R, g, st, dr):
        """ILOGS_GATE_K = k: speculative unzip with a global row budget. Each step verifies R + K rows, K = round(k R)
        (k >= 1 so a marker always fits): every slot's current token plus the K drafts with the highest calibrated
        cumulative P(accept) over all slots and depths (top-K; scores strictly decrease along a chain, so each slot takes a
        prefix: ragged tiles of 1 + d_r rows). P(accept) is measured in the graph per (matched n-gram order, depth):
        conditional rates (accepted + 1) / (reached + 2), multiplied along the chain. Drafts decide only how many tokens a
        step may take, never the decoded bytes, so the choice need not be deterministic."""
        key = ("gate", R, getattr(self, "_small", 0))
        if key in self._graphs:
            return self._graphs[key]
        assert self.head is None and dr is not None, "ILOGS_GATE_K: n-gram drafter only"
        dev, eng = "cuda", self.eng
        Dm = self.spec
        # K < R with splice markers: a marker slot whose forced marker row does not fit in the top K (more markers than K in one
        # step) is deferred (not ok this step: no advance, retried next step), so any K >= 1 is exact. Before 2026-12-11: K >= R.
        K = min(max(int(round(self.gate_k * R)), 1), R * Dm)
        sr = getattr(self, "_small", 0)
        if sr > R:  # small archive (small_rows, set per decode in _decode_spec): every live slot may take drafts, up to sr rows per step
            K = max(K, min(R * Dm, sr - R))
        elif DRAIN_ROWS > R:  # ILOGS_DRAIN_ROWS: few live slots (the drain) get more draft rows, up to DRAIN_ROWS rows per step
            K = max(K, min(R * Dm, DRAIN_ROWS - R))
        Rt = R + K
        full = torch.zeros(R, Dm, dtype=torch.int64, device=dev)
        ordb = torch.zeros(R, dtype=torch.int64, device=dev)
        row_slot = torch.full((R,), self.slots, dtype=torch.int64, device=dev)
        tiles = torch.zeros(4, R, dtype=torch.int32, device=dev)
        lg = self._spec_logits(Rt)
        jj = torch.arange(Dm + 1, device=dev)
        jd = torch.arange(Dm, device=dev)
        rid = torch.arange(Rt, device=dev)
        maxp = self.max_len - 1
        cnt = st["cnt"]
        mkt = self._mkt
        mkf, mkp = mkt if mkt is not None else (None, None)
        if "gate_cal" not in st:  # per (order, depth): reached, accepted (shared by every row bucket's graph)
            no = max(vc._NgramDrafter.ORDERS) + 1
            st["gate_cal"] = torch.zeros(2, no, Dm, dtype=torch.float32, device=dev)
        cal = st["gate_cal"]
        BIG = 1 << 40
        ct = self._ct
        ixm = self._ix
        ctk = torch.zeros(R, Dm, dtype=torch.int64, device=dev)
        csc = torch.zeros(R, Dm, dtype=torch.float32, device=dev)

        def step():
            rsl = row_slot
            s = st["stream"][rsl]
            pos = st["pos"][rsl]
            tok = st["tok"][rsl]
            sc = s.clamp(min=0)
            ok = (s >= 0) & (g.n[sc] < g.count[sc])
            dr.draft(s, full, order=ordb)
            cp = torch.cumprod((cal[1] + 1) / (cal[0] + 2), 1)  # [orders, Dm]: P(depths 1..j all accepted)
            pr = torch.where((ordb[:, None] > 0) & (full != self.start), cp[ordb], torch.zeros_like(cp[ordb]))
            usec = torch.zeros(R, dtype=torch.bool, device=dev)
            if ct is not None:  # the CPU chain of the slot's fresh context, when its depth-1 score beats the GPU chain's
                _clook[(R,)](s.contiguous(), ctk, csc, g.tok, g.off, g.n, ct["ord"], ct["key"], ct["dtok"], ct["dsc"],
                             NORD=len(ct["CD"].ORDERS), T=ct["T"], MASK=ct["T"] - 1, DMC=Dm, DMP=triton.next_power_of_2(Dm))
                csv = torch.where(ctk >= 0, csc, torch.zeros_like(csc))
                usec = csv[:, 0] > pr[:, 0]
                full.copy_(torch.where(usec[:, None], ctk.clamp(min=0), full))
                pr = torch.cummin(torch.where(usec[:, None], csv, pr), 1).values
            if ixm is not None:  # per token: in-archive chain token vs the index's answer, calibrated mix (ngram_gpu._ixmix)
                prv = pr / torch.cat([torch.ones_like(pr[:, :1]), pr[:, :-1]], 1).clamp(min=1e-12)  # the chain's conditional P
                cix, pix = ixm.chain(s.contiguous(), torch.where(pr > 0, full, self.start), prv, usec.long(), self.start)
                igt = ixm.last[2]
                full.copy_(cix)
                pr = torch.cumprod(pix, 1)
            sco = (pr * (1 << 20)).long() * 64 + (Dm - jd)[None]  # strictly decreasing along the chain
            if mkt is None:
                cand = full
                mkl = torch.zeros(R, dtype=torch.int64, device=dev)
                lim = torch.full((R,), BIG, dtype=torch.int64, device=dev)
            else:  # a slot whose next token follows a hole feeds [tok, MARKER, drafts...]: the marker row is forced
                nb0 = g.n[sc]
                pidx = torch.where(s >= 0, mkp[sc], mkp[-1])
                mk = ok & (mkf[pidx] == nb0)
                mnext = mkf[pidx + mk.long()]
                mkl = mk.long()
                cand = torch.where(mk[:, None], torch.cat([torch.full_like(full[:, :1], self.marker), full[:, :Dm - 1]], 1), full)
                sco = torch.where(mk[:, None], torch.cat([torch.full_like(sco[:, :1], BIG * 64), sco[:, :Dm - 1]], 1), sco)
                lim = (mnext - 1 - g.n[sc]).clamp(min=0)
            sco = torch.where(ok[:, None], sco, -BIG * 64 - jd[None])
            sel = torch.zeros(R * Dm, dtype=torch.bool, device=dev)
            sel[torch.topk(sco.reshape(-1), K, sorted=False).indices] = True
            d = sel.view(R, Dm).sum(1)
            if mkt is not None:  # a marker slot without its marker row (K < marker slots this step) waits a step
                dfr = mk & (d == 0)
                ok = ok & ~dfr
                mk = mk & ~dfr
                mkl = mk.long()
            n = d + 1
            off = torch.cumsum(n, 0) - n
            rr = torch.repeat_interleave(torch.arange(R, device=dev), n, output_size=Rt)
            jr = rid - off[rr]
            x = torch.where(jr == 0, tok[rr], cand[rr, (jr - 1).clamp(min=0)])
            rpos = (pos[rr].long() + jr).clamp(max=maxp).to(torch.int32)
            rslot = rsl[rr].to(torch.int32)
            tiles[0].copy_(rsl.to(torch.int32)); tiles[1].copy_(off.to(torch.int32)); tiles[2].copy_(n.to(torch.int32)); tiles[3].copy_(pos)
            h = eng.forward(x, rslot, rpos, tiles, qt=self.qt)
            eng.logits(h, out=lg)
            dnext = torch.cat([x[1:], x[:1]])  # row i checks the next row's token (the last row of a slot has no draft)
            hd = (jr < d[rr]) & (jr >= mkl[rr]) & ((jr - mkl[rr]) < lim[rr])
            st0 = off + mkl
            blo, bhi = vc.bounds_rows_block(lg, dnext.clamp(0, eng.V - 1))
            nb = g.n[sc].clone()
            acc = g.accept(st0, sc, ok, hd, blo, bhi)
            cnt[0] += torch.where(ok, acc, torch.zeros_like(acc)).sum(); cnt[1] += ok.sum()
            dl = (d - mkl).clamp(min=0)  # drafts offered (beyond the marker)
            ok2 = ok & (g.n[sc] < g.count[sc])
            w, p = g.window(sc)
            sel_ = getattr(vc, "decode_rows_sel", None)
            tokens, lo, hi = sel_(lg, st0 + acc, w, p) if sel_ is not None else vc.decode_rows_block(lg[st0 + acc], w, p)
            if ixm is None:
                reach = (ok & ~usec)[:, None] & (jd[None] < dl[:, None]) & (jd[None] <= acc[:, None])  # GPU chains only
                took = reach & (jd[None] < acc[:, None])
            else:  # every depth whose true token is known: accepted drafts (d < acc) and the decoded token (d = acc)
                kn = ok[:, None] & ((jd[None] < acc[:, None]) | ((jd[None] == acc[:, None]) & ok2[:, None]))
                truth = torch.where(jd[None] < acc[:, None], full, tokens[:, None])
                ixm.learn(truth, kn)
                reach = kn & ~usec[:, None] & (igt >= 0)  # the GPU chain's own (order, depth) rates, for the usec rule
                took = reach & (igt == truth)
            oi = ordb[:, None].expand(R, Dm)
            ix = (oi.reshape(-1), jd.expand(R, Dm).reshape(-1))  # dense (no boolean indexing: graph capture)
            cal[0].index_put_(ix, reach.reshape(-1).float(), accumulate=True)
            cal[1].index_put_(ix, took.reshape(-1).float(), accumulate=True)
            g.narrow(sc, ok2, lo, hi)
            dv = dnext[(st0[:, None] + jj[None]).clamp(max=Rt - 1)]  # [R, Dm + 1]: the drafts taken, in order
            forced = torch.where(jj[None] < acc[:, None], dv, tokens[:, None])
            keep = ok[:, None] & (jj[None] < (acc + ok2.long())[:, None])
            g.record(sc.repeat_interleave(Dm + 1), (nb[:, None] + jj[None]).reshape(-1), forced.reshape(-1), keep.reshape(-1))
            st["tok"][rsl] = torch.where(ok2, tokens, tok)
            adv = acc + ok2.long() + mkl * ok.long()
            st["pos"][rsl] = torch.where(ok, (pos.long() + adv).clamp(max=maxp).to(torch.int32), pos)
            if mkt is not None:
                hit = ok & mk
                mkp.index_add_(0, torch.where(hit, sc, torch.full_like(sc, mkp.numel() - 1)), hit.long())

        if os.environ.get("ILOGS_FUSE_GATE", "1") == "1":  # the same step with its small torch ops in Triton kernels (ilogs/engine/gate_fused.py); 0: torch
            from ilogs.engine import gate_fused
            step = gate_fused.make_step(self, R, K, g, st, dr, full, ordb, row_slot, tiles, lg, ctk, csc, cal, cnt, mkt, maxp, vc)

        if not self.graphs:
            self._graphs[key] = dict(step=step, row_slot=row_slot, tiles=tiles, lg=lg)
            return self._graphs[key]
        sm = torch.cuda.Stream(); sm.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(sm):
            step()
        torch.cuda.current_stream().wait_stream(sm)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self._gpool()):
            step()
        self._graphs[key] = dict(graph=graph, step=step, row_slot=row_slot, tiles=tiles, lg=lg)
        return self._graphs[key]

    def _graph_spec(self, R, g, st, dr, D=None):
        D = self.spec if D is None else int(D)
        key = ("spec", R, D)
        if key in self._graphs:
            return self._graphs[key]
        dev, eng, head = "cuda", self.eng, self.head
        E = D + 1
        full = torch.zeros(R, self.spec, dtype=torch.int64, device=dev)  # the n-gram drafter always writes spec columns
        row_slot = torch.full((R,), self.slots, dtype=torch.int64, device=dev)
        tiles = torch.zeros(4, R, dtype=torch.int32, device=dev)
        tiles[1] = torch.arange(0, R * E, E, dtype=torch.int32, device=dev); tiles[2] = E
        lg = self._spec_logits(R * E)
        drafts = torch.zeros(R, D, dtype=torch.int64, device=dev)
        ordb = torch.zeros(R, dtype=torch.int64, device=dev)  # matched n-gram order per row (HYBRID)
        jj = torch.arange(E, device=dev)
        hasd = (jj < D).repeat(R)  # row j of a slot checks draft j (the input of row j + 1); the last row has none
        start = torch.arange(0, R * E, E, device=dev)
        maxp = self.max_len - 1
        cnt = st["cnt"]
        mkt = self._mkt
        mkf, mkp = mkt if mkt is not None else (None, None)

        def step():
            rsl = row_slot
            s = st["stream"][rsl]
            pos = st["pos"][rsl]
            tok = st["tok"][rsl]
            sc = s.clamp(min=0)
            if D and head is None:
                dr.draft(s, full)
                drafts.copy_(full[:, :D])
            elif D and HYBRID:  # order gate: the n-gram chain where its matched order is >= HYBRID, else the head's
                dr.draft(s, full, order=ordb)
                hp = head.propose(rsl, pos, tok, D)
                drafts.copy_(torch.where((ordb >= HYBRID)[:, None], full[:, :D], hp))
            elif D:
                drafts.copy_(head.propose(rsl, pos, tok, D))
            if mkt is None:
                x = torch.cat([tok[:, None], drafts], 1).reshape(-1)  # [R * E]
            else:  # a slot whose next token follows a hole feeds [tok, MARKER, drafts[:D-1]] and decodes from row 1
                nb0 = g.n[sc]
                live = (s >= 0) & (nb0 < g.count[sc])
                pidx = torch.where(s >= 0, mkp[sc], mkp[-1])
                mk = live & (mkf[pidx] == nb0)
                mnext = mkf[pidx + mk.long()]
                xm = torch.cat([tok[:, None], torch.full_like(tok[:, None], self.marker), drafts[:, :D - 1]], 1)
                x = torch.where(mk[:, None], xm, torch.cat([tok[:, None], drafts], 1)).reshape(-1)
            rpos = (pos[:, None].long() + jj[None]).clamp(max=maxp).to(torch.int32).reshape(-1)
            rslot = rsl.to(torch.int32).repeat_interleave(E)
            tiles[0].copy_(rsl.to(torch.int32)); tiles[3].copy_(pos)
            h = eng.forward(x, rslot, rpos, tiles, qt=self.qt)
            eng.logits(h, out=lg)
            ok = (s >= 0) & (g.n[sc] < g.count[sc])
            if mkt is None:
                dnext = torch.cat([drafts, drafts[:, :1] if D else torch.zeros(R, 1, dtype=torch.int64, device=dev)], 1).reshape(-1)  # row j's draft = drafts[:, j] (last row: unused)
                st0, hd = start, hasd
            else:  # row j checks x[j + 1]; no draft is taken whose token would lie at or past the next hole
                xv = x.view(R, E)
                dnext = torch.cat([xv[:, 1:], xv[:, :1]], 1).reshape(-1)
                mkl = mk.long()
                lim = (mnext - 1 - g.n[sc]).clamp(min=0)
                hd = (hasd.view(R, E) & ((jj[None] - mkl[:, None]) < lim[:, None]) & (jj[None] >= mkl[:, None])).reshape(-1)
                st0 = start + mkl
            blo, bhi = vc.bounds_rows_block(lg, dnext.clamp(0, eng.V - 1))
            nb = g.n[sc].clone()
            acc = g.accept(st0, sc, ok, hd, blo, bhi)
            cnt[0] += torch.where(ok, acc, torch.zeros_like(acc)).sum(); cnt[1] += ok.sum()  # accepted drafts, live slot-steps
            ok2 = ok & (g.n[sc] < g.count[sc])
            w, p = g.window(sc)
            sel = getattr(vc, "decode_rows_sel", None)  # int-v2: no copy of the rows, the prefix of the bounds call reused
            tokens, lo, hi = sel(lg, st0 + acc, w, p) if sel is not None else vc.decode_rows_block(lg[st0 + acc], w, p)
            g.narrow(sc, ok2, lo, hi)
            dv = dnext.view(R, E)
            if mkt is not None:  # taken drafts sit one row later on marker steps
                dv = dv.gather(1, (jj[None] + mkl[:, None]).clamp(max=E - 1))
            forced = torch.where(jj[None] < acc[:, None], dv, tokens[:, None])  # [R, E]
            keep = ok[:, None] & (jj[None] < (acc + ok2.long())[:, None])
            g.record(sc.repeat_interleave(E), (nb[:, None] + jj[None]).reshape(-1), forced.reshape(-1), keep.reshape(-1))
            if head is not None:
                head.update(rsl, pos, ok, acc, h, tok, forced)
            st["tok"][rsl] = torch.where(ok2, tokens, tok)
            adv = acc + ok2.long() + (mkl * ok.long() if mkt is not None else 0)
            st["pos"][rsl] = torch.where(ok, (pos.long() + adv).clamp(max=maxp).to(torch.int32), pos)
            if mkt is not None:
                hit = ok & mk
                mkp.index_add_(0, torch.where(hit, sc, torch.full_like(sc, mkp.numel() - 1)), hit.long())

        if not self.graphs:
            self._graphs[key] = dict(step=step, row_slot=row_slot, tiles=tiles, lg=lg, drafts=drafts)
            return self._graphs[key]
        sm = torch.cuda.Stream(); sm.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(sm):
            step()
        torch.cuda.current_stream().wait_stream(sm)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self._gpool()):
            step()
        self._graphs[key] = dict(graph=graph, step=step, row_slot=row_slot, tiles=tiles, lg=lg, drafts=drafts, hasd=hasd,
                                 start=start, jj=jj)
        return self._graphs[key]

    def _gpool(self):
        """v17: one memory pool for every captured step graph (as vLLM), so graphs of different row buckets and draft
        counts reuse the same intermediate buffers (they never run concurrently); ILOGS_GPOOL=0: a private pool each."""
        if os.environ.get("ILOGS_GPOOL", "1") != "1":
            return None
        if getattr(self, "_pool", None) is None or (not self._graphs and POOL_RENEW):
            # POOL_RENEW: a new pool once every graph of the last decode is gone (_graphs.clear()); capturing into the freed pool
            # of the previous archive hit a CUDACachingAllocator assert on a process's second unzip (job 2678796)
            self._pool = torch.cuda.graph_pool_handle()
        return self._pool

    def _bucket(self, n, cap=None):
        cap = cap or self.slots
        b = 8
        while b < n:
            b *= 2
        if BUCKET_STEP and b > BUCKET_STEP:  # ILOGS_BUCKET_STEP: finer buckets (one more CUDA graph per step size used)
            b = -(-n // BUCKET_STEP) * BUCKET_STEP
        return min(b, cap) if n <= cap else n

    def _state(self, S, dev):
        if not hasattr(self, "_st"):
            self._st = dict(stream=torch.full((S + 1,), -1, dtype=torch.int64, device=dev),
                            pos=torch.zeros(S + 1, dtype=torch.int32, device=dev),
                            tok=torch.zeros(S + 1, dtype=torch.int64, device=dev),
                            cnt=torch.zeros(2, dtype=torch.int64, device=dev))
        return self._st

    def _graph(self, R, g, st):
        if R in self._graphs:
            return self._graphs[R]
        dev = "cuda"
        eng = self.eng
        row_slot = torch.full((R,), self.slots, dtype=torch.int64, device=dev)
        tiles = torch.zeros(4, R, dtype=torch.int32, device=dev)
        tiles[1] = torch.arange(R, dtype=torch.int32, device=dev); tiles[2] = 1
        lg = torch.empty(R, getattr(eng, "VL", eng.V), dtype=getattr(eng, "logits_dtype", torch.bfloat16), device=dev)
        maxp = self.max_len - 1

        def step():
            rsl = row_slot
            s = st["stream"][rsl]
            pos = st["pos"][rsl]
            tok = st["tok"][rsl]
            tiles[0].copy_(rsl.to(torch.int32)); tiles[3].copy_(pos)
            h = eng.forward(tok, rsl.to(torch.int32), pos, tiles, qt=self.qt)
            eng.logits(h, out=lg)
            sc = s.clamp(min=0)
            ok = (s >= 0) & (g.n[sc] < g.count[sc])
            w, p = g.window(sc)
            tokens, lo, hi = vc.decode_rows_block(lg, w, p)
            nb = g.n[sc].clone()
            g.narrow(sc, ok, lo, hi)
            g.record(sc, nb, tokens, ok)
            st["tok"][rsl] = torch.where(ok, tokens, tok)
            st["pos"][rsl] = torch.where(ok, (pos + 1).clamp(max=maxp), pos)

        if not self.graphs:
            self._graphs[R] = dict(step=step, row_slot=row_slot)
            return self._graphs[R]
        sm = torch.cuda.Stream(); sm.wait_stream(torch.cuda.current_stream())
        # warm-up on the scratch slot only (row_slot = S, stream -1: nothing is decoded or logged)
        with torch.cuda.stream(sm):
            step()
        torch.cuda.current_stream().wait_stream(sm)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self._gpool()):
            step()
        # keep the step's buffers alive: the graph reads and writes tiles and lg in place, and a freed buffer would be
        # handed to later allocations (the first graph runs read a row table copied into lg's old memory)
        self._graphs[R] = dict(graph=graph, row_slot=row_slot, step=step, tiles=tiles, lg=lg)
        return self._graphs[R]

    def decompress_tokens_many(self, blobs):
        return vc.VllmCoder.decompress_tokens_many(self, blobs)


class _SpecAdapt:
    """Drafts per step chosen at run time: tokens per second of each draft count D in {0, 1, .., spec}, measured over the
    chunks between host syncs (chunks right after a graph capture or an admission are not counted) per row bucket R. Each
    D is tried twice per bucket, then the best is used, and every 12th chunk re-tries the others in turn. The bytes do not
    depend on D (drafts only choose which rows a step verifies)."""

    def __init__(self, spec, t0):
        self.Ds = list(range(spec + 1))
        self.rate, self.n, self.k = {}, {}, 0
        self.last_t, self.last_tok, self.cur = t0, 0, None
        self.use = {D: 0 for D in self.Ds}

    def pick(self, R):
        self.k += 1
        for D in self.Ds:
            if self.n.get((R, D), 0) < 2:
                self.cur = D; break
        else:
            best = max(self.Ds, key=lambda D: self.rate[(R, D)])
            others = [D for D in self.Ds if D != best]
            self.cur = others[(self.k // 12) % len(others)] if self.k % 12 == 0 and others else best
        self.use[self.cur] += 1
        return self.cur

    def measure(self, R, D, tok, t, skip):
        dt, dn = t - self.last_t, tok - self.last_tok
        self.last_t, self.last_tok = t, tok
        if skip or dt <= 0:
            return
        r = dn / dt
        k = (R, D)
        self.rate[k] = r if k not in self.rate else 0.5 * self.rate[k] + 0.5 * r
        self.n[k] = self.n.get(k, 0) + 1

    def summary(self):
        return dict(chunks_per_D={str(D): c for D, c in self.use.items()},
                    rate={f"R{R}_D{D}": round(v) for (R, D), v in sorted(self.rate.items())})
