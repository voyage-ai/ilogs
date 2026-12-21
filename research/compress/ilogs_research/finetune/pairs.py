"""Token-pair packing for training and eval (01c plan Sec. 2; shared dictionaries of data/benchmarks/pair_dict.py).

Canonical packing (shared with the archive): within one segment, left to right; if (t[i], t[i+1]) is in the dictionary emit
pair id BASE + rank and skip two, else emit t[i]. Ids >= 151643 (specials, the splice marker 151669) are never in a
dictionary, so they are never packed and a pair never crosses a marker. pack() is the vectorised form: in each run of
consecutive positions whose pair is in the dictionary, greedy takes the run's 1st, 3rd, 5th, ... position.

Model (qwen3.enable_pairs): the vocabulary grows to BASE + N. Original rows stay tied and frozen. Each pair has its own
input row (init: mean of its constituents' rows) and output (head) row (init: the first constituent's row); both train,
both are fake-quantized onto the embedding's m63 int8 grid (qwen3.marker_row) under QAT e=m63. init="tied_mean" /
"tied_first" ties the two (one row) for the step-0 comparison of inits.

Positions are event indices (one RoPE step per model step), so the engine runs the packed stream unchanged.

Distillation of pair events (pair_kd): the teacher (v15c) predicts original tokens. The event distribution of the canonical
parse factorises exactly as  P(event) = P1(first token) x P2(event | first token), where P1 is the teacher's next-token
distribution at the event's first original position and, for the actual first token a, P2(pair (a, b) | a) = P_T(b | a)
for each dictionary follower b of a and P2(single a | a) = 1 - sum_b P_T(b | a) (a single a is followed by a non-follower)
from the teacher position one token later. The student's first-token marginal Q1(c) = q(single c) + sum_b q(pair (c, b))
(an exact sum over its event distribution). Loss per event:
    (1 - alpha) * (-log q(event))  +  alpha * [ CE(P1, Q1) + CE(P2(.|a), q(.|a)) ]
the first term is the hard label and the bracket is KL(teacher event dist || student) up to constants, with the second
branch taken at the observed a (the branches of other first tokens would need a teacher pass per candidate). With an
empty dictionary (the literal control) this is exactly qwen3.fused_kd's loss.
"""
import hashlib, json, math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

BASE = 151936
SPECIAL = 151643
KEY = 1 << 18  # > BASE: key = a * KEY + b


class PairDict:
    def __init__(self, path, pairs=None, pad=None):
        """path: a dictionary dir (pairs.npy) or "none" (empty: the literal control); pairs: an [N, 2] array instead (per-batch
        or per-archive dictionaries of the compositional rows)."""
        self.path = None if path in (None, "none") else str(Path(path))
        if pairs is not None:
            self.pairs = np.asarray(pairs, np.int64).reshape(-1, 2)
            self.sha256 = hashlib.sha256(self.pairs.astype("<i4").tobytes()).hexdigest()
        elif self.path:
            f = Path(self.path) / "pairs.npy"
            self.pairs = np.load(f).astype(np.int64)
            self.sha256 = hashlib.sha256(f.read_bytes()).hexdigest()
        else:
            self.pairs, self.sha256 = np.zeros((0, 2), np.int64), None
        self.N = len(self.pairs)
        assert self.N == 0 or self.pairs.max() < SPECIAL, "a dictionary pair holds a special id"
        k = self.pairs[:, 0] * KEY + self.pairs[:, 1]
        o = np.argsort(k)
        self.keys, self.rank = k[o], o.astype(np.int64)
        # per first token: its followers (pair rank, second token), padded with -1
        firsts, cnt = np.unique(self.pairs[:, 0], return_counts=True)
        self.firsts = firsts
        self.K = int(cnt.max()) if self.N else 1
        self.slot = np.full(BASE, len(firsts), np.int64)  # token -> row of fol_* (last row: no followers)
        self.slot[firsts] = np.arange(len(firsts))
        self.fol_rank = np.full((len(firsts) + 1, self.K), -1, np.int64)
        self.fol_b = np.full((len(firsts) + 1, self.K), -1, np.int64)
        if self.N:
            o = np.argsort(self.pairs[:, 0], kind="stable")
            sl = self.slot[self.pairs[o, 0]]
            j = np.arange(self.N) - np.searchsorted(sl, sl)  # index among the pairs with the same first token
            self.fol_rank[sl, j], self.fol_b[sl, j] = o, self.pairs[o, 1]
        self._dev = {}
        self.pad = pad  # (U, K): device tables padded to fixed shapes (per-batch dictionaries: one compiled loss graph)

    def meta(self):
        return dict(path=self.path, sha256=self.sha256, n=self.N, base=BASE, rule="greedy left to right within a segment; ids >= 151643 never packed")

    def pack(self, t):
        """t: 1-D int array (one segment) -> (events int64, start index in t of each event)."""
        t = np.asarray(t, np.int64)
        n = len(t)
        if self.N == 0 or n < 2:
            return t.copy(), np.arange(n)
        k = t[:-1] * KEY + t[1:]
        i = np.minimum(np.searchsorted(self.keys, k), self.N - 1)
        m = self.keys[i] == k
        idx = np.arange(n - 1)
        start = m & ~np.concatenate([[False], m[:-1]])
        rs = np.maximum.accumulate(np.where(start, idx, -1))
        take = m & (((idx - rs) & 1) == 0)
        second = np.zeros(n, bool); second[1:] = take
        st = np.flatnonzero(~second)
        ev = t[st].copy()
        tk = st < n - 1
        tk[tk] = take[st[tk]]
        ev[tk] = BASE + self.rank[i[st[tk]]]
        return ev, st

    def unpack(self, ev):
        ev = np.asarray(ev, np.int64)
        isp = ev >= BASE
        out = np.repeat(ev, np.where(isp, 2, 1))
        pos = np.cumsum(np.where(isp, 2, 1)) - np.where(isp, 2, 1)
        out[pos[isp]] = self.pairs[ev[isp] - BASE, 0]
        out[pos[isp] + 1] = self.pairs[ev[isp] - BASE, 1]
        return out

    def dev(self, device):
        if device not in self._dev:
            T = lambda x: torch.as_tensor(x, device=device)  # noqa: E731
            firsts, fr, fb = self.firsts, self.fol_rank, self.fol_b
            if self.pad:  # extra "firsts" are tokens that start no pair (their Q1 = q, unchanged); extra rows / columns are -1
                U, K = self.pad
                assert len(firsts) <= U and self.K <= K, (len(firsts), self.K, self.pad)
                firsts = np.concatenate([firsts, np.setdiff1d(np.arange(U + len(firsts) + 1), firsts)[:U - len(firsts)]])
                fr = np.full((U + 1, K), -1, np.int64); fr[:len(self.fol_rank) - 1, :self.K] = self.fol_rank[:-1]
                fb = np.full((U + 1, K), -1, np.int64); fb[:len(self.fol_b) - 1, :self.K] = self.fol_b[:-1]
                slot = np.where(self.slot == len(self.firsts), U, self.slot)
            else:
                slot = self.slot
            self._dev[device] = dict(first=T(self.pairs[:, 0]), firsts=T(firsts), slot=T(slot), fol_rank=T(fr), fol_b=T(fb),
                                     first_u=T(np.searchsorted(self.firsts, self.pairs[:, 0])))
        return self._dev[device]


def pack_ref(t, pd):
    """pair_dict.pack (the reference loop) for checks."""
    code = {(int(a), int(b)): BASE + i for i, (a, b) in enumerate(pd.pairs.tolist())}
    out, i, n, t = [], 0, len(t), list(map(int, t))
    while i < n:
        c = code.get((t[i], t[i + 1])) if i + 1 < n else None
        if c is None:
            out.append(t[i]); i += 1
        else:
            out.append(c); i += 2
    return np.array(out, np.int64)


# ------------------------------------------------------------------ rows
def make_rows(corpus, units, row, T, eos, pd, splice=None, spl=None, max_events=0):
    """One training row as data.make_row builds it (the teacher's original row, spliced as with splice=...), plus the
    packed student row in the same unit slots (n + 1 positions, same doc ids and positions; the packed unit's events fill
    the start of its slot, [EOS] filler inputs with masked labels after them). Returns
    (ids_s, pos, doc, lab_s, ids_t, i1, a1, v2): i1 = index in the teacher row of the position predicting the event's
    first original token, a1 = that token, v2 = the position after it predicts a token of the same unit."""
    ids_t = np.full(T, eos, np.int64); pos = np.zeros(T, np.int64); doc = np.full(T, len(row), np.int32)
    ids_s = np.full(T, eos, np.int64); lab_s = np.full(T, -100, np.int64)
    i1 = np.zeros(T, np.int64); a1 = np.zeros(T, np.int64); v2 = np.zeros(T, bool)
    if splice and spl is None:
        from ilogs_research.finetune.splice import row_tokens
        spl = row_tokens(corpus, units, row, splice)
    p = 0
    for u, ui in enumerate(row):
        fid, off, n = (int(x) for x in units[ui])
        if spl is None:
            t, ok = np.asarray(corpus.tokens(fid, off, n)).astype(np.int64), np.ones(n, bool)
        else:
            t, ok, _, _ = spl[u]
            t = np.asarray(t).astype(np.int64)
        m = len(t)
        ids_t[p + 1:p + 1 + m] = t
        ev, st = pd.pack(t)
        if max_events and len(ev) > max_events:  # event segments: the unit's first max_events events (the teacher's row keeps the
            ev, st = ev[:max_events], st[:max_events]  # whole unit; causal, so its predictions there are unchanged)
        k = len(ev)
        ids_s[p + 1:p + 1 + k] = ev
        lab_s[p:p + k] = np.where(ok[st], ev, -100)
        i1[p:p + k] = p + st
        a1[p:p + k] = t[st]
        v2[p:p + k] = st + 1 < m
        pos[p:p + n + 1] = np.arange(n + 1)
        doc[p:p + n + 1] = u
        p += n + 1
    from ilogs_research.finetune.data import SEG
    pad = np.arange(T - p)
    pos[p:] = pad % (SEG + 1)
    doc[p:] = len(row) + pad // (SEG + 1)
    return ids_s, pos, doc, lab_s, ids_t, i1, a1, v2


class PairBatchLoader:
    """data.BatchLoader for pair training: yields ((ids_s, pos, doc, lab_s, ids_t, i1, a1, v2) [B, T] pinned, real tokens,
    causal pairs, kind, label events)."""

    def __init__(self, corpus, units, batches, T, eos, pd, depth=8, splice=None, rand=None, max_events=0):
        """rand: dict(pool=[P, 2] corpus pairs in rank order, n=pairs per batch, corpus=corpus-part size, top=pool ranks sampled,
        seed) for compositional rows: every micro-batch packs with its own dictionary (RandDict) and also yields it."""
        import queue, threading
        self.q = queue.Queue(depth)
        self.args = (corpus, units, batches, T, eos, pd, splice, rand, max_events)
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        from ilogs_research.finetune.data import attn_pairs
        corpus, units, batches, T, eos, pd, splice, rand, mx = self.args
        rng = np.random.default_rng([rand["seed"], 11]) if rand else None
        for kind, rs in batches:
            if rand:  # per-batch dictionary: a random corpus part plus the batch's own most frequent pairs
                from ilogs_research.finetune.splice import row_tokens
                spls = [row_tokens(corpus, units, r, splice) if splice else
                        [(np.asarray(corpus.tokens(*(int(x) for x in units[u]))), None, None, None) for u in r] for r in rs]
                pd = rand_dict([np.asarray(t) for sp in spls for t, *_ in sp], rand, rng)
                arr = [make_rows(corpus, units, r, T, eos, pd, splice, spl=sp if splice else None, max_events=mx) for r, sp in zip(rs, spls)]
            else:
                arr = [make_rows(corpus, units, r, T, eos, pd, splice, max_events=mx) for r in rs]
            for j, x in enumerate(arr):  # teacher index into the flattened [B * T] teacher row
                x[5][:] += j * T
            out = [torch.from_numpy(np.stack(x)).pin_memory() for x in zip(*arr)]
            real = int(sum(units[r, 2].sum() + len(r) for r in rs))
            n_ev = int(sum((x[3] >= 0).sum() for x in arr))
            self.q.put((out, real, sum(attn_pairs(units, r) for r in rs), kind, n_ev) + ((pd,) if rand else ()))
        self.q.put(None)

    def __iter__(self):
        while (x := self.q.get()) is not None:
            yield x


# ------------------------------------------------------------------ loss
def _chunk_loss(h, Wp, E, Et, ht1, ht2, y, a1, v2, alpha, P, V):
    """One chunk: (loss sum, hard NLL sum). h [C, d] (leaf), Wp [N, d] or None (leaf), E [V, d] frozen, Et [V, dt]."""
    lg = (h @ E.t()).float()
    N = 0 if Wp is None else Wp.shape[0]
    if N:
        lg = torch.cat([lg, (h @ Wp.t()).float()], 1)
    lq = torch.log_softmax(lg, -1)
    valid = y >= 0
    yc = y.clamp(min=0)
    hard = -lq.gather(1, yc[:, None])[:, 0]
    if N:
        fu = P["firsts"]
        agg = torch.zeros(lq.shape[0], len(fu), device=lq.device, dtype=lq.dtype).index_add(1, P["first_u"], lq[:, V:].exp())
        lQu = torch.log((lq[:, fu].exp() + agg).clamp(min=1e-37))
        lQ1 = lq[:, :V].scatter(1, fu[None].expand(lq.shape[0], -1), lQu)
    else:
        lQ1 = lq
    with torch.no_grad():
        pt1 = torch.softmax((ht1 @ Et.t()).float(), -1)
    kd = -(pt1 * lQ1[:, :pt1.shape[1]]).sum(-1)
    if N:
        s = P["slot"][a1]
        fr, fb = P["fol_rank"][s], P["fol_b"][s]
        has = fr >= 0
        with torch.no_grad():
            lt2 = (ht2 @ Et.t()).float()  # only the followers' probabilities are needed: gather, then normalise
            cp = torch.exp(lt2.gather(1, fb.clamp(min=0)) - torch.logsumexp(lt2, -1, keepdim=True)) * has * v2[:, None]
            cs = (1 - cp.sum(1)).clamp(min=0)
        la = lQ1.gather(1, a1[:, None])[:, 0]
        ls = lq.gather(1, a1[:, None])[:, 0] - la
        lp = lq.gather(1, V + fr.clamp(min=0)) - la[:, None]
        kd = kd - (cs * ls + (cp * lp).sum(1))
    loss = (((1 - alpha) * hard + alpha * kd) * valid).sum()
    return loss, (hard * valid).sum().detach()


_chunk_c = None


def chunk_fn():
    """_chunk_loss under torch.compile (static chunk shapes; ILOGS_PAIR_COMPILE=0: eager)."""
    global _chunk_c
    import os
    if os.environ.get("ILOGS_PAIR_COMPILE", "1") == "0":
        return _chunk_loss
    if _chunk_c is None:
        _chunk_c = torch.compile(_chunk_loss, dynamic=False)
    return _chunk_c


class PairKD(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, Wp, E, Et, ht, y, i1, a1, v2, alpha, P, chunk):
        V = E.shape[0]
        loss = torch.zeros((), device=h.device); nll = torch.zeros_like(loss)
        gh = torch.empty_like(h)
        Wl = None if Wp is None else Wp.detach().requires_grad_()
        gW = None if Wp is None else torch.zeros(Wp.shape, device=h.device, dtype=torch.float32)
        i2 = (i1 + 1).clamp(max=ht.shape[0] - 1)
        for s in range(0, h.shape[0], chunk):
            sl = slice(s, s + chunk)
            if not (y[sl] >= 0).any():
                gh[sl] = 0
                continue
            hc = h[sl].detach().requires_grad_()
            with torch.enable_grad():
                l, n = chunk_fn()(hc, Wl, E, Et, ht[i1[sl]], ht[i2[sl]], y[sl], a1[sl], v2[sl], alpha, P, V)
                g = torch.autograd.grad(l, [hc] + ([Wl] if Wl is not None else []))
            gh[sl] = g[0]
            if Wl is not None:
                gW += g[1].float()
            loss += l.detach(); nll += n
        ctx.save_for_backward(gh, *([gW] if gW is not None else []))
        ctx.has_w = gW is not None
        ctx.mark_non_differentiable(nll)
        return loss, nll

    @staticmethod
    def backward(ctx, go, gn):
        gh, *gW = ctx.saved_tensors
        return (gh * go.to(gh.dtype), (gW[0] * go).to(torch.bfloat16) if ctx.has_w else None) + (None,) * 10


def pair_kd(h, Wp, E, Et, ht, y, i1, a1, v2, alpha, P, chunk=2048):
    """(loss, hard NLL) summed over valid events; see the module docstring. Wp: the pair output rows (bf16, QAT-rounded with
    a straight-through gradient) or None; ht: the teacher's hidden over its original rows; i1: flat teacher indices."""
    d = h.shape[-1]
    return PairKD.apply(h.reshape(-1, d), Wp, E, Et, ht.reshape(-1, ht.shape[-1]).detach(), y.reshape(-1), i1.reshape(-1),
                        a1.reshape(-1), v2.reshape(-1), float(alpha), P, chunk)


def event_bits(model, ids_s, pos, doc, lab, T):
    """Eval: bits of each label event of packed rows under the model's full event distribution (V + N rows)."""
    with torch.no_grad():
        h = model.hidden(ids_s, pos, model.make_mask(doc, T, pos)).reshape(-1, model.embed.shape[1])
        W = model.head_weight()
        y = lab.reshape(-1)
        out = torch.zeros(len(y), device=h.device, dtype=torch.float64)
        for c in range(0, len(y), 4096):
            lg = (h[c:c + 4096] @ W.t()).float()
            yy = y[c:c + 4096]
            nll = torch.logsumexp(lg, -1) - lg.gather(1, yy.clamp(min=0)[:, None])[:, 0]
            out[c:c + 4096] = torch.where(yy >= 0, nll, 0).double() / np.log(2)
    return out


def config_meta(pd, init):
    return dict(pd.meta(), init=init, tied=init.startswith("tied"), input_rows_key="ilogs.pair_in.weight")


def save_json(p, obj):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(obj, indent=1) + "\n")


# ------------------------------------------------------------------ compositional rows (per-archive dictionaries)
def top_pairs(seqs, k, exclude=None):
    """The k most frequent adjacent pairs (ids < SPECIAL) over the sequences, by count then key; exclude: keys to skip."""
    ks = [np.asarray(t, np.int64) for t in seqs if len(t) > 1]
    if not ks:
        return np.zeros((0, 2), np.int64)
    key = np.concatenate([t[:-1] * KEY + t[1:] for t in ks])
    ok = np.concatenate([(t[:-1] < SPECIAL) & (t[1:] < SPECIAL) for t in ks])
    u, c = np.unique(key[ok], return_counts=True)
    if exclude is not None and len(exclude):
        keep = ~np.isin(u, exclude); u, c = u[keep], c[keep]
    o = np.lexsort((u, -c))[:k]
    return np.stack([u[o] // KEY, u[o] % KEY], 1)


def rand_dict(seqs, rand, rng):
    """Training dictionary of one micro-batch: rand["corpus"] pairs drawn from the pool's top rand["top"] ranks, then the batch's
    own most frequent pairs, then more pool pairs until rand["n"] (always n pairs: static shapes)."""
    pool, n = rand["pool"], rand["n"]
    c = pool[rng.choice(min(rand["top"], len(pool)), rand["corpus"], replace=False)]
    ck = c[:, 0] * KEY + c[:, 1]
    d = top_pairs(seqs, n - len(c), exclude=ck)
    p = np.concatenate([c, d])
    if len(p) < n:
        pk = pool[:, 0] * KEY + pool[:, 1]
        rest = pool[~np.isin(pk, p[:, 0] * KEY + p[:, 1])]
        p = np.concatenate([p, rest[rng.choice(len(rest), n - len(p), replace=False)]])
    return PairDict(None, pairs=p[rng.permutation(n)], pad=(n, rand.get("K", 1024)))


def _ste(x, y):
    """value y, gradient of x (straight-through)."""
    return x + (y - x).detach()


C1_S2, C1_T2 = 4, 4  # fixed right shifts of the two correction GEMMs (input rows in x0 units, head rows in w * m units)


def c1_rows(cw, ua, ub, sh_x0):
    """Rule "c1" (exact integers, int64 torch; any device): the pair rows from the constituents' int8 head rows.
    ua, ub int64 [n, d] = head.w[t] * head.m[t] of a and b (|u| <= 127 * 63); sh_x0 = FRES + E (x0[t] = u << sh_x0, or a
    right requant when negative); cw: dict of int64 tensors F1 [r, 2d], F2 [d, r], G1 [r, 2d], G2 [d, r] (int8 values) and
    ints s1, t1 (right shifts of the hidden), C1_S2 / C1_T2 (right shifts of the corrections). Round half up as intv3_ref.requant.
        U  = [ua; ub]
        hf = clamp((F1 U + 2^(s1-1)) >> s1, 0, 127);  x   = floor((x0[a] + x0[b]) / 2) + ((F2 hf + 2^(S2-1)) >> S2)
        hg = clamp((G1 U + 2^(t1-1)) >> t1, 0, 127);  v   = ua + ((G2 hg + 2^(T2-1)) >> T2)
        m  = clamp(ceil(max|v| / 127), 1, 63);        w   = clamp(sign(v) ((2 |v| + m) // (2 m)), -127, 127)
    Returns (x int64 [n, d] (input rows in x0 units), w int64 [n, d], m int64 [n]). |F1 U| <= 2048 * 127 * 8001 < 2^31."""
    from ilogs.engine.intv2_ref import requant, mm
    dev = ua.device
    T = lambda v: torch.tensor(v, device=dev)  # noqa: E731
    U = torch.cat([ua, ub], 1)
    x0 = lambda u: requant(u, T(-sh_x0))  # noqa: E731
    hf = requant(mm(U, cw["F1"].t()), T(cw["s1"])).clamp(0, 127)
    x = torch.div(x0(ua) + x0(ub), 2, rounding_mode="floor") + requant(mm(hf, cw["F2"].t()), T(C1_S2))
    hg = requant(mm(U, cw["G1"].t()), T(cw["t1"])).clamp(0, 127)
    v = ua + requant(mm(hg, cw["G2"].t()), T(C1_T2))
    m = ((v.abs().amax(-1) + 126) // 127).clamp(1, 63)
    w = (torch.sign(v) * ((2 * v.abs() + m[:, None]) // (2 * m[:, None]))).clamp(-127, 127)
    return x, w, m


class IntComposer(torch.nn.Module):
    """Trainable form of rule "c1" (c1_rows): weights are float parameters P with integer value round(SCALE P) (int8,
    straight-through), the forward runs c1_rows' integer program in float64 (every value an exact integer below 2^53) with
    straight-through rounding, so training sees the exact integer rows. F2 = G2 = 0 at init: x = mean of x0, head = a's row
    (the untied init of the shared rows). s1, t1: fixed at the first call from the hidden pre-activations (0.999 quantile
    to 127). export() gives the integer weights for c1_rows and the int file."""
    SCALE = 64.0

    def __init__(self, d=1024, r=256):
        super().__init__()
        g = lambda *sh: torch.nn.Parameter(torch.randn(*sh) * (2.0 / self.SCALE))  # noqa: E731  int values ~ N(0, 2)
        self.F1, self.G1 = g(r, 2 * d), g(r, 2 * d)
        self.F2, self.G2 = torch.nn.Parameter(torch.zeros(d, r)), torch.nn.Parameter(torch.zeros(d, r))
        self.register_buffer("shifts", torch.tensor([-1, -1], dtype=torch.long))  # s1, t1 (-1: not calibrated)
        self.r = r

    def q(self, P):
        x = P.double() * self.SCALE
        return _ste(x, torch.round(x).clamp(-127, 127))

    def forward(self, ua, ub, sh_x0):
        """ua, ub: float64 integer tensors [n, d] (head.w * head.m). -> (x float64 [n, d] x0 units, w * m float64 [n, d])."""
        U = torch.cat([ua, ub], 1)
        Af, Ag = U @ self.q(self.F1).t(), U @ self.q(self.G1).t()
        if int(self.shifts[0]) < 0:
            for k, A in enumerate((Af, Ag)):
                qv = float(torch.quantile(A.detach().abs().flatten()[:1 << 22].float(), 0.999))
                self.shifts[k] = max(0, int(math.ceil(math.log2(max(qv, 1.0) / 127))))
        rq = lambda A, s: _ste(A / 2 ** s, torch.floor((A + (2 ** s // 2)) / 2 ** s)) if s else A  # noqa: E731  round half up
        hf, hg = rq(Af, int(self.shifts[0])).clamp(0, 127), rq(Ag, int(self.shifts[1])).clamp(0, 127)
        x0 = lambda u: u * 2.0 ** sh_x0 if sh_x0 >= 0 else torch.floor((u + 2 ** (-sh_x0 - 1)) / 2 ** -sh_x0)  # noqa: E731
        x = torch.floor((x0(ua) + x0(ub)) / 2) + rq(hf @ self.q(self.F2).t(), C1_S2)
        v = ua + rq(hg @ self.q(self.G2).t(), C1_T2)
        m = torch.clamp(torch.ceil(v.detach().abs().amax(-1, keepdim=True) / 127), 1, 63)
        w = _ste(v / m, torch.sign(v) * torch.floor((2 * v.abs() + m) / (2 * m))).clamp(-127, 127)
        return x, w * m

    def export(self):
        with torch.no_grad():
            cw = {k: torch.round(getattr(self, k).double() * self.SCALE).clamp(-127, 127).long().cpu() for k in ("F1", "F2", "G1", "G2")}
        cw.update(s1=int(self.shifts[0]), t1=int(self.shifts[1]), S2=C1_S2, T2=C1_T2, rule="c1")
        return cw


def compose_float_rows(comp, model, pairs):
    """(input rows, head rows) as the float model uses them (fp32 [n, d]): x0 / 2^16 and w m 2^E, from model.embed_int."""
    q, _, m, E = model.embed_int
    pr = torch.as_tensor(np.asarray(pairs), device=q.device)
    u = q.long() * m.long()
    x, wm = comp(u[pr[:, 0]].double(), u[pr[:, 1]].double(), 16 + E)
    return (x / 2.0 ** 16).float(), (wm * 2.0 ** E).float()
