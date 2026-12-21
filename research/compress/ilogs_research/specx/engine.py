"""SpecXCoder: EngineCoder unzip with CPU-built draft chains and a global row budget (specx task 4 prototype).

Same container, zip and decoded bytes as EngineCoder (drafts only choose which rows a step verifies). The unzip step
(one CUDA graph per row bucket R, chunks of 16 replays between host syncs, as _decode_spec) differs in three ways:
  1. candidates per slot: the GPU n-gram chain (gpu_draft.GpuDrafter, DM = 7 tokens) scored by a fixed per-(order, depth)
     table, and the CPU table entry of the slot's fresh context (cpu_draft.CpuDrafter: longest order with an entry),
     scored by the CPU's calibration; per slot the chain with the higher depth-1 score is taken (scores made
     non-increasing along the chain);
  2. ragged rows: the step has a fixed budget of M = round(R x ravg) rows; every slot gets its current token (and the
     splice marker when a hole precedes), and the remaining rows go to the best-scored drafts over all slots (top-k over
     R x DM scores: a draft is verified only with all earlier drafts of its slot); rows are packed per slot, one
     attention tile each (<= 8 rows); unused rows decode the scratch slot;
  3. at each chunk boundary the host gives the CPU drafter the tokens decoded since the last one and copies the table rows
     the workers rewrote into the GPU table (index_copy_), so the CPU lags the GPU by up to one chunk plus its own time.
Run by data/benchmarks/specx/proto.py.
"""
import os, time

import numpy as np
import torch
import triton
import triton.language as tl

from ilogs.engine import gpu_range
from ilogs.engine import vllm_coder as vc
from ilogs.engine.coder import EngineCoder, _SpecAdapt  # noqa: F401
from ilogs.engine.gpu_draft import _hash, _slot
from ilogs.engine import cpu_draft as CD
from ilogs.procs import can_fork

DM = CD.DM
GPU_ORDERS = (32, 16, 8, 4, 2, 1)


@triton.jit
def _clook(S, OUTT, OUTS, TOK, OFF, N, ORD, KEY, DTOK, DSC, NORD: tl.constexpr, T, MASK, DMC: tl.constexpr, DMP: tl.constexpr):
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
                key = _hash(TOK, off + n - m, m)
                sl = _slot(key, MASK)
                if tl.load(KEY + o * T + sl) == key:
                    base = (o * T + sl) * DMC
                    ot = tl.load(DTOK + base + ar, mask=ar < DMC, other=-1).to(tl.int64)
                    osc = tl.load(DSC + base + ar, mask=ar < DMC, other=0.0)
                    found = 1
    tl.store(OUTT + r * DMC + ar, ot, mask=ar < DMC)
    tl.store(OUTS + r * DMC + ar, osc, mask=ar < DMC)


class SpecXCoder(EngineCoder):
    def __init__(self, model, ravg=3.0, workers=8, tbits=19, gcal=None, tau_min=0.02, use_cpu=True, **kw):
        super().__init__(model, **kw)
        self.ravg, self.workers, self.tbits, self.tau_min, self.use_cpu = float(ravg), int(workers), int(tbits), float(tau_min), bool(use_cpu) and can_fork()  # no CPU drafter in a daemonic process (Pool worker): drafts only change speed
        # GPU chain scores: P(first j + 1 drafts accepted) per matched order (rows: GPU_ORDERS, then "none")
        g = np.asarray(gcal if gcal is not None else [[0.6 * 0.85 ** j for j in range(DM)]] * len(GPU_ORDERS), np.float32)
        self._gcal = torch.zeros(33, DM, dtype=torch.float32, device="cuda")
        for i, m in enumerate(GPU_ORDERS):
            self._gcal[m] = torch.from_numpy(g[i])
        self.xstats = {}

    # ------------------------------------------------------------------ unzip
    def _decode_spec(self, jobs, chunk=16):
        if getattr(self, "_use_base", False):  # today's step (EngineCoder), for A/B in the same job
            return super()._decode_spec(jobs, chunk)
        from ilogs.engine import gpu_draft
        dev = "cuda"
        out = {}
        g = gpu_range.GpuRange([(d, p, n) for _, _, (n, d, p), *_ in jobs], dev)
        dr = gpu_draft.GpuDrafter(g, DM, GPU_ORDERS, self.start, tbits=int(os.environ.get("ILOGS_DRAFT_TBITS", 20)))
        counts = [n for _, _, (n, _, _), *_ in jobs]
        self._mkt = None
        if self._mk is not None:
            flat, ptr, done = [], [], {}
            for (i, _c, (n, _d, _p), *_r) in jobs:
                a = done.get(i, 0); done[i] = a + n
                m = np.asarray(self._mk[i], dtype=np.int64)
                ptr.append(len(flat)); flat += (m[(m >= a) & (m < a + n)] - a).tolist() + [1 << 40]
            ptr.append(len(flat)); flat.append(1 << 40)
            self._mkt = (torch.tensor(flat, dtype=torch.int64, device=dev), torch.tensor(ptr, dtype=torch.int64, device=dev))
        S = self.slots
        st = self._state(S, dev)
        st["stream"].fill_(-1)
        st.setdefault("acc2", torch.zeros(4, dtype=torch.int64, device=dev)).zero_()
        # CPU drafter and the GPU copy of its table
        off_np = g.off.cpu().numpy()
        nstream = len(counts)
        cpu = CD.CpuDrafter(len(g.tok), nstream, np.r_[off_np, len(g.tok) - 1], W=self.workers, tbits=self.tbits, DEPTH=DM) if self.use_cpu else None
        O, T = len(CD.ORDERS), 1 << self.tbits
        self._ct = dict(key=torch.zeros(O * T, dtype=torch.int64, device=dev), dtok=torch.full((O * T, DM), -1, dtype=torch.int32, device=dev),
                        dsc=torch.zeros(O * T, DM, dtype=torch.float32, device=dev), ord=torch.tensor(CD.ORDERS, dtype=torch.int64, device=dev), T=T)
        n_host = np.zeros(nstream, np.int64)
        order = sorted(range(len(jobs)), key=lambda j: -counts[j])
        cap = max(8, min(S, (2 ** 31 - 1) // (self.eng.V * (self.spec + 1))))
        free = list(range(cap))
        active = {}
        q = 0
        t0 = time.time(); replays = 0; syncs = 0; host_s = 0.0; pulled = 0; pend = None
        t_drain, drain_step, drain_tok0, cap_s, cap0 = None, 0, 0, 0.0, 0.0
        try:
            while q < len(order) or active:
                adm_s, adm_g = [], []
                while free and q < len(order):
                    j = order[q]; q += 1
                    if counts[j] == 0:
                        continue
                    s = free.pop(); active[s] = j; adm_s.append(s); adm_g.append(j)
                if adm_s:
                    si = torch.tensor(adm_s, device=dev)
                    st["stream"][si] = torch.tensor(adm_g, device=dev)
                    st["pos"][si] = 0
                    st["tok"][si] = self.start
                if not active:
                    break
                act = sorted(active)
                if t_drain is None and q >= len(order) and len(act) < cap:
                    torch.cuda.synchronize(); t_drain = time.time(); drain_step = replays
                    drain_tok0 = int(g.n.sum()); cap0 = cap_s
                R = self._bucket(len(act), cap)
                rows = act + [S] * (R - len(act))
                fresh = ("specx", R) not in self._graphs
                if fresh:
                    torch.cuda.synchronize(); tc = time.time()
                gr = self._graph_specx(R, g, st, dr)
                if fresh:
                    torch.cuda.synchronize(); cap_s += time.time() - tc
                gr["row_slot"].copy_(torch.tensor(rows, device=dev))
                for _ in range(chunk):
                    gr["graph"].replay() if self.graphs else gr["step"]()
                    replays += 1
                th = time.time()
                if cpu is not None and pend is not None:  # while the GPU runs this chunk: hand the last chunk's tokens to the
                    cpu.publish(*pend); pend = None        # workers, copy the rows they rewrote into the GPU table (stream order)
                    rws = cpu.pull()
                    if len(rws):
                        pulled += len(rws)
                        ca = cpu.a
                        ri = torch.from_numpy(rws).pin_memory().to(dev, non_blocking=True)
                        self._ct["dtok"].index_copy_(0, ri, torch.from_numpy(ca["dtok"].reshape(-1, DM)[rws]).pin_memory().to(dev, non_blocking=True))
                        self._ct["dsc"].index_copy_(0, ri, torch.from_numpy(ca["dsc"].reshape(-1, DM)[rws]).pin_memory().to(dev, non_blocking=True))
                        self._ct["key"].index_copy_(0, ri, torch.from_numpy(ca["key"].reshape(-1)[rws]).pin_memory().to(dev, non_blocking=True))
                host_s += time.time() - th
                a = torch.tensor(act, device=dev)
                sa = st["stream"][a]
                nn = g.n[sa]
                both = torch.stack([nn, g.count[sa]]).cpu().numpy(); syncs += 1
                th = time.time()
                if cpu is not None:  # the tokens decoded since the last chunk (one small gather and copy)
                    sa_np = sa.cpu().numpy()
                    n_new = both[0]
                    n_old = n_host[sa_np]
                    lens = n_new - n_old
                    if lens.sum():
                        idx = np.repeat(off_np[sa_np] + n_old - (np.cumsum(lens) - lens), lens) + np.arange(lens.sum())
                        toks = g.tok[torch.from_numpy(idx).to(dev)].cpu().numpy()
                        pend = (sa_np, n_new.copy(), toks)
                        n_host[sa_np] = n_new
                host_s += time.time() - th
                for s, (nv, cv) in zip(act, both.T):
                    if nv >= cv:
                        del active[s]; free.append(s)
                        st["stream"][s] = -1
            torch.cuda.synchronize()
        finally:
            cs = cpu.stats() if cpu is not None else None
            if cpu is not None:
                cpu.close()
        cn = st["cnt"].tolist(); st["cnt"].zero_()
        a2 = st["acc2"].tolist()
        t_end = time.time()
        tot = int(g.count.sum())
        self.stats.update(drain_s=round(t_end - t_drain, 2) if t_drain else 0.0, drain_steps=replays - drain_step if t_drain else 0,
                          steady_s=round(t_drain - t0 - cap0, 3) if t_drain and drain_step else 0.0,
                          steady_tokens=drain_tok0 if t_drain else tot, tokens_total=tot, capture_s=round(cap_s, 2), cap_slots=cap,
                          n_jobs=len(order), unzip_gpu_s=t_end - t0, unzip_steps=replays, syncs=syncs, slots=S,
                          accepted_per_step=round(cn[0] / max(cn[1], 1), 4), slot_steps=cn[1],
                          specx=dict(ravg=self.ravg, drafts_rows_per_slot_step=round(a2[0] / max(cn[1], 1), 4),
                                     cpu_chosen_share=round(a2[1] / max(cn[1], 1), 4), host_s=round(host_s, 2), table_rows_pulled=pulled,
                                     cpu=cs))
        g.check()
        logged = g.logged()
        for j, (i, *_rest) in enumerate(jobs):
            out.setdefault(i, []).append(logged[j])
        self._graphs.clear()
        return out

    def _graph_specx(self, R, g, st, dr):
        key = ("specx", R)
        if key in self._graphs:
            return self._graphs[key]
        dev, eng = "cuda", self.eng
        M = int(round(R * self.ravg))
        M = max(M, R * 2)
        Mp = M + 1  # + one dump row
        row_slot = torch.full((R,), self.slots, dtype=torch.int64, device=dev)
        tiles = torch.zeros(4, R, dtype=torch.int32, device=dev)
        lg = self._spec_logits(Mp)
        full = torch.zeros(R, DM, dtype=torch.int64, device=dev)
        ordb = torch.zeros(R, dtype=torch.int64, device=dev)
        ctk = torch.zeros(R, DM, dtype=torch.int64, device=dev)
        csc = torch.zeros(R, DM, dtype=torch.float32, device=dev)
        jj = torch.arange(DM, device=dev)
        j1 = torch.arange(DM + 1, device=dev)
        rr = torch.arange(Mp, device=dev)
        maxp = self.max_len - 1
        cnt, a2 = st["cnt"], st["acc2"]
        mkt = self._mkt
        mkf, mkp = mkt if mkt is not None else (None, None)
        ct = self._ct
        KB = M - R  # draft rows if no slot has a marker
        cap_rows = max(1, min(DM, self.qt - 1))  # one attention tile per slot

        def step():
            rsl = row_slot
            s = st["stream"][rsl]
            pos = st["pos"][rsl]
            tok = st["tok"][rsl]
            sc = s.clamp(min=0)
            live = s >= 0
            # candidates
            dr.draft(s, full, order=ordb)
            gs = self._gcal[ordb.clamp(0, 32)]
            gs = torch.where((full == self.start) | (ordb[:, None] == 0), torch.zeros_like(gs), gs)
            if self.use_cpu:
                _clook[(R,)](s.contiguous(), ctk, csc, g.tok, g.off, g.n, ct["ord"], ct["key"], ct["dtok"], ct["dsc"],
                             NORD=len(CD.ORDERS), T=ct["T"], MASK=ct["T"] - 1, DMC=DM, DMP=8)
                csv = torch.where(ctk >= 0, csc, torch.zeros_like(csc))
                usec = csv[:, 0] > gs[:, 0]
                drafts = torch.where(usec[:, None], ctk.clamp(min=0), full)
                score = torch.where(usec[:, None], csv, gs)
            else:
                usec = torch.zeros_like(live)
                drafts, score = full, gs
            score = torch.cummin(score, 1).values
            nb0 = g.n[sc]
            okl = live & (nb0 < g.count[sc])
            if mkt is not None:
                pidx = torch.where(s >= 0, mkp[sc], mkp[-1])
                mk = okl & (mkf[pidx] == nb0)
                mnext = mkf[pidx + mk.long()]
                mkl = mk.long()
                lim = torch.minimum(mnext - 1 - nb0, g.count[sc] - 1 - nb0).clamp(min=0)
            else:
                mkl = torch.zeros_like(pos, dtype=torch.int64)
                lim = (g.count[sc] - 1 - nb0).clamp(min=0)
            valid = okl[:, None] & (jj[None] < lim[:, None]) & (jj[None] < (cap_rows - mkl)[:, None]) & (score > self.tau_min)
            sv = torch.where(valid, score, torch.full_like(score, -1.0)).reshape(-1)
            budget = KB - mkl.sum()
            top = torch.topk(sv, KB).indices
            take = torch.zeros(R * DM, dtype=torch.bool, device=dev)
            take[top] = (torch.arange(KB, device=dev) < budget) & (sv[top] > 0)
            d = take.view(R, DM).long().cumprod(1).sum(1)  # prefix only
            E = 1 + mkl + d
            start = torch.cumsum(E, 0) - E
            total = E.sum()
            # packed rows
            own = torch.searchsorted(torch.cumsum(E, 0), rr, right=True).clamp(max=R - 1)
            j = rr - start[own]
            inr = rr < total
            dpad = torch.cat([drafts, drafts[:, :1]], 1)
            jd = (j - 1 - mkl[own]).clamp(0, DM)
            xr = torch.where(j == 0, tok[own], torch.where((mkl[own] == 1) & (j == 1), torch.full_like(j, self.marker or 0), dpad[own, jd]))
            x = torch.where(inr, xr, torch.full_like(xr, self.start))
            rslot = torch.where(inr, rsl[own], torch.full_like(own, self.slots)).to(torch.int32)
            rpos = torch.where(inr, (pos[own].long() + j).clamp(max=maxp), torch.zeros_like(j)).to(torch.int32)
            tiles[0].copy_(rsl.to(torch.int32)); tiles[1].copy_(start.to(torch.int32)); tiles[2].copy_(E.to(torch.int32)); tiles[3].copy_(pos)
            h = eng.forward(x, rslot, rpos, tiles, qt=self.qt)
            eng.logits(h, out=lg)
            hasd = inr & (j >= mkl[own]) & (j < E[own] - 1)
            dnext = torch.cat([x[1:], x[:1]])
            st0 = start + mkl
            blo, bhi = vc.bounds_rows_block(lg, torch.where(hasd, dnext, torch.zeros_like(dnext)).clamp(0, eng.V - 1))
            nb = g.n[sc].clone()
            acc = g.accept(st0, sc, okl, hasd, blo, bhi)
            cnt[0] += torch.where(okl, acc, torch.zeros_like(acc)).sum(); cnt[1] += okl.sum()
            a2[0] += torch.where(okl, d, torch.zeros_like(d)).sum(); a2[1] += (okl & usec & (d > 0)).sum()
            ok2 = okl & (g.n[sc] < g.count[sc])
            w, p = g.window(sc)
            sel = getattr(vc, "decode_rows_sel", None)
            tokens, lo, hi = sel(lg, st0 + acc, w, p) if sel is not None else vc.decode_rows_block(lg[st0 + acc], w, p)
            g.narrow(sc, ok2, lo, hi)
            dv = torch.cat([drafts, drafts[:, :1]], 1)
            forced = torch.where(j1[None] < acc[:, None], dv, tokens[:, None])
            keep = okl[:, None] & (j1[None] < (acc + ok2.long())[:, None])
            g.record(sc.repeat_interleave(DM + 1), (nb[:, None] + j1[None]).reshape(-1), forced.reshape(-1), keep.reshape(-1))
            st["tok"][rsl] = torch.where(ok2, tokens, tok)
            adv = acc + ok2.long() + mkl * okl.long()
            st["pos"][rsl] = torch.where(okl, (pos.long() + adv).clamp(max=maxp).to(torch.int32), pos)
            if mkt is not None:
                hit = okl & mk
                mkp.index_add_(0, torch.where(hit, sc, torch.full_like(sc, mkp.numel() - 1)), hit.long())

        if not self.graphs:
            self._graphs[key] = dict(step=step, row_slot=row_slot)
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
