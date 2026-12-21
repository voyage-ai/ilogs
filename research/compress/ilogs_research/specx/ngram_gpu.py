"""Corpus n-gram index drafts on the GPU, mixed per token with the in-archive chain (engine_coder._graph_gate, coder option
ngram_index=<dir>, env ILOGS_NGRAM_INDEX=<dir> or 0).

Table: research/compress/ilogs_research/specx/ngram_index.build (one int64 array, per order NB buckets of BW slots). Per row and depth d (in a single
Triton program per row, inside the step's CUDA graph):
  index answer  the longest stored order m whose context (the slot's decoded tokens, then the drafts chosen at depths < d)
                is found -> token xd and feature fd = (order index, top-1 share bucket, count bucket); the window hash is
                gpu_draft._hash written as sum((t + 1) * B^(m - 1 - j)) (int64 wrap: the same ring value), split into the
                decoded part (a masked dot product over the last 32 tokens) and the drafted part (Horner prefix hashes)
  in-archive    gd = the slot's chain token at depth d (GPU chain or the CPU chain chosen by the usec rule) while the chain
                agrees with every token chosen before d, with its own calibrated conditional P pg (the gate's per-order
                rates or the CPU table's scores); gc = source (GPU, CPU) x 8 buckets of pg
  choice        agree: gd (cell A[gc, fd]); disagree: the higher of DG[gc, fd] (gd) and DI[gc, fd] (xd); one source: pg
                (as without the index) or I[fd]; P = (hits + 1) / (trials + 2) of the cell, learned online from the
                decoded tokens (IxMix.learn); the chain's score is the product of P along it (the row budget then takes the top K)
Search bound: the longest match at depth d + 1 is at most the one at depth d plus 1 (any longer suffix would contain a
longer match at d); with a stored order o found at d (the next stored order o' above not found) the match at d + 1 is at most
o', and with none found at most the smallest order; longer orders are skipped.
Drafts never change decoded bytes; the table and the choice need not be exact or deterministic.
"""
import json
from pathlib import Path

import numpy as np
import torch
import triton
import triton.language as tl

B = 1000003
M64 = (1 << 64) - 1


def _i64(x):
    x &= M64
    return x - (1 << 64) if x >= 1 << 63 else x


@triton.jit
def _mixh(h):
    x = h ^ ((h >> 33) & 2147483647)
    x = x * -49064778989728563
    x = x ^ ((x >> 33) & 2147483647)
    return x


@triton.jit
def _ixmix(S, TOK, OFF, N, FULL, PRV, SRC, TAB, ORD, NBK, OFFT, POWV, POWS, PA, PDG, PDI, PI,
           OUT, OUTP, XT, XF, GT, GC, PAD, NF, NO: tl.constexpr, DM: tl.constexpr, DMP: tl.constexpr, BW: tl.constexpr,
           NSB: tl.constexpr, NCB: tl.constexpr):
    r = tl.program_id(0)
    s = tl.load(S + r)
    a32 = tl.arange(0, 32)
    ad = tl.arange(0, DMP)
    abw = tl.arange(0, BW)
    CHK = 274877906943  # 2^38 - 1
    if s >= 0:
        off = tl.load(OFF + s)
        n = tl.load(N + s)
        idx = n - 32 + a32
        L = tl.load(TOK + off + idx, mask=idx >= 0, other=0).to(tl.int64) + 1
        LP = L * tl.load(POWV + a32)
        src8 = tl.load(SRC + r) * 8
        galive = 1
        maxo = n  # the longest order worth a lookup at this depth
        stop = 0
        hd = tl.full((), 0, tl.int64)
        HDV = tl.zeros((DMP,), tl.int64)
        for d in tl.static_range(DM):
            xt = tl.full((), -1, tl.int64)
            xf = tl.full((), 0, tl.int64)
            found = 0
            for o in tl.static_range(NO):
                m = tl.load(ORD + o)
                if (found == 0) & (m <= n + d) & (m <= maxo):
                    if m > d:
                        k = m - d
                        hl = tl.sum(tl.where(a32 >= 32 - k, LP, 0))
                        h = hl * tl.load(POWS + d) + hd
                    else:
                        h = hd - tl.sum(tl.where(ad == d - m, HDV, 0)) * tl.load(POWS + m)
                    h = tl.where(h == 0, 1, h)
                    ident = (_mixh(h) >> 18) & 70368744177663  # 2^46 - 1
                    b = ident % tl.load(NBK + o)
                    chk = (ident >> 8) & CHK
                    v = tl.load(TAB + tl.load(OFFT + o) + b * BW + abw)
                    hit = (v != 0) & (((v >> 26) & CHK) == chk)
                    vv = tl.max(tl.where(hit, v, -1), 0)
                    if vv >= 0:
                        xt = vv & 262143
                        xf = (o * NSB * NCB + ((vv >> 18) & 255) + 1).to(tl.int64)
                        found = 1
                        if o > 0:
                            maxo = tl.load(ORD + o - 1)
                        else:
                            maxo = n + DM
            if found == 0:
                maxo = tl.load(ORD + NO - 1)
            gd = tl.full((), -1, tl.int64)
            pg = tl.full((), 0.0, tl.float32)
            if galive != 0:
                gd = tl.load(FULL + r * DM + d)
                gd = tl.where(gd == PAD, -1, gd)
                pg = tl.load(PRV + r * DM + d)
            gc = src8 + tl.minimum((pg * 8).to(tl.int64), 7)
            c = tl.full((), -1, tl.int64)
            pc = tl.full((), 0.0, tl.float32)
            if (gd >= 0) & (xt >= 0):
                cell = gc * NF + xf
                if gd == xt:
                    c = gd
                    pc = tl.load(PA + cell)
                else:
                    pg = tl.load(PDG + cell)
                    pi = tl.load(PDI + cell)
                    if pg >= pi:
                        c = gd
                        pc = pg
                    else:
                        c = xt
                        pc = pi
            elif gd >= 0:
                c = gd
                pc = pg
            elif xt >= 0:
                c = xt
                pc = tl.load(PI + xf)
            c = tl.where(stop != 0, -1, c)
            pc = tl.where(stop != 0, 0.0, pc)
            if c < 0:
                stop = 1
            tl.store(OUT + r * DM + d, tl.where(c >= 0, c, PAD))
            tl.store(OUTP + r * DM + d, pc)
            tl.store(XT + r * DM + d, tl.where(stop != 0, -1, xt))
            tl.store(XF + r * DM + d, xf)
            tl.store(GT + r * DM + d, tl.where(stop != 0, -1, gd))
            tl.store(GC + r * DM + d, gc)
            if gd != c:
                galive = 0
            hd = hd * 1000003 + tl.maximum(c, 0) + 1
            HDV = tl.where(ad == d + 1, hd, HDV)
    else:
        for d in tl.static_range(DM):
            tl.store(OUT + r * DM + d, PAD)
            tl.store(OUTP + r * DM + d, 0.0)
            tl.store(XT + r * DM + d, -1)
            tl.store(XF + r * DM + d, 0)
            tl.store(GT + r * DM + d, -1)
            tl.store(GC + r * DM + d, 0)


class IxMix:
    """The loaded table plus the mixing calibration (counts on the GPU, shared by every row bucket's graph)."""
    NGC = 16  # source (GPU chain, CPU chain) x 8 buckets of the in-archive token's own P

    def __init__(self, path, DM, gpu_orders=None, dev="cuda"):
        meta = json.load(open(Path(path) / "meta.json"))
        self.meta, self.DM = meta, int(DM)
        tab = np.load(Path(path) / "table.npy")
        self.tab = torch.from_numpy(tab).to(dev)
        self.ord = torch.tensor(meta["orders"], dtype=torch.int64, device=dev)
        assert max(meta["orders"]) <= 32 and meta["orders"] == sorted(meta["orders"], reverse=True)
        self.nbk = torch.tensor(meta["nb"], dtype=torch.int64, device=dev)
        self.offt = torch.tensor(meta["off"], dtype=torch.int64, device=dev)
        self.NO, self.BW, self.NSB, self.NCB = len(meta["orders"]), meta["bw"], meta["nsb"], meta["ncb"]
        self.NF = self.NO * self.NSB * self.NCB + 1
        self.powv = torch.tensor([_i64(pow(B, 31 - i, 1 << 64)) for i in range(32)], dtype=torch.int64, device=dev)
        self.pows = torch.tensor([_i64(pow(B, i, 1 << 64)) for i in range(33)], dtype=torch.int64, device=dev)
        C = self.NGC * self.NF
        # counts [2 (hits, trials), cells]: agree / disagree-archive / disagree-index [NGC * NF], index alone [NF]
        self.cA = torch.zeros(2, C, device=dev); self.cDG = torch.zeros(2, C, device=dev); self.cDI = torch.zeros(2, C, device=dev)
        self.cI = torch.zeros(2, self.NF, device=dev)

    def bind(self, g):
        self.g_tok, self.g_off, self.g_n = g.tok, g.off, g.n

    def chain(self, s, full, prv, src, pad):
        """s [R] streams (-1 none); full [R, DM] in-archive chain (pad: none) with conditional P prv [R, DM]; src [R] 0 GPU /
        1 CPU chain -> tokens [R, DM] (pad: none), conditional P [R, DM]; keeps (xt, xf, gt, gc) for learn()."""
        R, DM, dev = len(s), self.DM, s.device
        out = torch.empty(R, DM, dtype=torch.int64, device=dev)
        outp = torch.empty(R, DM, dtype=torch.float32, device=dev)
        xt = torch.empty_like(out); xf = torch.empty_like(out); gt = torch.empty_like(out); gc = torch.empty_like(out)
        P = lambda c: (c[0] + 1) / (c[1] + 2)
        _ixmix[(R,)](s, self.g_tok, self.g_off, self.g_n, full, prv.contiguous(), src, self.tab, self.ord, self.nbk, self.offt, self.powv,
                     self.pows, P(self.cA), P(self.cDG), P(self.cDI), P(self.cI), out, outp, xt, xf, gt, gc, pad, self.NF,
                     NO=self.NO, DM=DM, DMP=triton.next_power_of_2(DM + 1), BW=self.BW, NSB=self.NSB, NCB=self.NCB)
        self.last = (xt, xf, gt, gc)
        return out, outp

    def learn(self, truth, mask):
        """Counts of every depth whose true token is known (mask [R, DM]): truth = the accepted draft or the decoded token."""
        xt, xf, gt, gc = self.last
        hasx = mask & (xt >= 0)
        both = hasx & (gt >= 0)
        ag = both & (gt == xt); dis = both & (gt != xt)
        hg = (gt == truth).float(); hx = (xt == truth).float()
        cell = (gc * self.NF + xf).reshape(-1)

        def add(c, idx, w, h):
            w = w.reshape(-1).float()
            c[1].index_add_(0, idx, w)
            c[0].index_add_(0, idx, w * h.reshape(-1))
        add(self.cI, xf.reshape(-1), hasx, hx)
        add(self.cA, cell, ag, hg)
        add(self.cDG, cell, dis, hg)
        add(self.cDI, cell, dis, hx)

    def summary(self):
        return dict(index=self.meta["name"], entries=self.meta["entries_total"], mb=self.meta.get("disk_mb"),
                    trials_ix=float(self.cI[1].sum()), hits_ix=float(self.cI[0].sum()),
                    agree_trials=float(self.cA[1].sum()), agree_hits=float(self.cA[0].sum()),
                    dis_trials=float(self.cDG[1].sum()), dis_hits_g=float(self.cDG[0].sum()), dis_hits_ix=float(self.cDI[0].sum()))
