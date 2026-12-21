"""ilogs-int-v3 (v14) on any torch device (Mac GPU / CPU, CUDA): the integer program of ilogs/finetune/intv3_ref.py (the
spec; read its docstring points 1-6), as a subclass of xplat/iv2.py's IntV2M (KV cache, rings for windowed layers, exact
chunked fp32 GEMMs, no float64). What int-v3 changes, and why it stays exact here:
  - vocabulary from the file (meta["vocab"]); head.w has vocab_rows (padded to 64) rows, the padding is never used;
  - tied int8 embedding: x0 = requant(head.w[t] * head.m[t], -(16 + E));
  - static int8 sites (per layer x1, x2, a, d): rs = 1, rs0 = 0; norm8s divides (mN << 30) // n exactly (intops.idiv);
  - int8 head: acc = X8 . head.w[t] (int8 x int8 over 1024: < 2^24, exact in fp32), t = acc * m, logit =
    clamp(requant(t * hr, shh - rs0 - hb), +-2^30) in int64 (|t * hr| < 2^45);
  - int8 q per row (meta q = r8): Q8 = clamp(requant(Q15, e), +-127), e = max(0, bitlen(max |Q15|) - 7); scores Q8 . K8
    (127^2 * 128 < 2^24: one fp32 matmul) and the row's shift SH - e (a left shift when negative);
  - RoPE tables of 131,072 rows;
  - block-scaled D8 (meta d_block = 128, d_ecap = 20; intv3_ref IntV3.down_block): hh = clamp(h, +-127 << d_ecap), per row and
    block j of 128 MLP channels e = max(bitlen(block max |hh|) - 7, 0), D8 = clamp(requant(hh, e), +-127); acc_j = D8_j . down.w_j
    (127^2 * 128 < 2^24: one fp32 matmul per block), acc = sum_j acc_j << e_j, y = requant(acc * m, sh) (rs = 1, rs0 = 0).

    python xplat/iv3.py --model <int-v3 model.safetensors> --vector <int_v3_test_vector.json> [--device mps] [--step-long]
"""
import argparse
import hashlib
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import intops as O  # noqa: E402
import iv2  # noqa: E402
from iv2 import DM, F32, FF, G, H, HD, HK, I64, QMAX, SAT, Lin, req8, rowscale, sha  # noqa: E402,F401

FORMAT = "ilogs-int-v3"
FRES = 16
F4, KMUL, GROUP = 8, 7 * 255, 32      # int-v4 K4 draft (ilogs/finetune/intv4_k4_draft.py): fraction bits, 7 * 255, channels per group


def k4_quant(X):
    """X int64 [..., 128] (|X| <= 127 << 8) -> (K4 [..., 128] in [-7, 7], m [..., 4] in [1, 255], E [..., 1] in [0, 5])
    (intv4_k4_draft items 2-3; exact divisions by intops.idiv)."""
    Xg = X.view(*X.shape[:-1], HD // GROUP, GROUP)
    A = Xg.abs().amax(-1)
    T = A.amax(-1, keepdim=True)
    c = O.idiv(T + (KMUL - 1), torch.full_like(T, KMUL), qbits=8)
    E = torch.where(T > 0, O.bitlen((c - 1).clamp(min=0)), torch.zeros_like(T))
    d = torch.full_like(A, 7) << E
    m = O.idiv(A + d - 1, d, qbits=9).clamp(min=1)
    S = (m << E)[..., None]
    a = Xg.abs()
    K4 = (torch.sign(Xg) * O.idiv(2 * a + S, 2 * S, qbits=4)).clamp(-7, 7)
    return K4.reshape(X.shape), m, E


def load_pair_dict(model_path, meta):
    """The int file's pair dictionary int32 [n, 2] (meta "pairs": dict_path with pairs.npy, dict_sha256 of that file): dict_path
    when it exists, else pairs.npy next to the model (the Mac copy); the file's sha256 must match."""
    import hashlib
    import numpy as np
    cands = [os.path.join(meta.get("dict_path") or "", "pairs.npy"), os.path.join(os.path.dirname(os.path.abspath(model_path)), "pairs.npy")]
    f = next((c for c in cands if os.path.exists(c)), None)
    if f is None:
        raise FileNotFoundError(f"pair dictionary not found: {cands}")
    if meta.get("dict_sha256") and hashlib.sha256(open(f, "rb").read()).hexdigest() != meta["dict_sha256"]:
        raise ValueError(f"pair dictionary {f}: sha256 differs from the int file's dict_sha256")
    return np.load(f).astype(np.int32)[:int(meta["n"])]


class IntV3M(iv2.IntV2M):
    def __init__(self, path, device="cpu", int_mm=None, k4=False):
        """k4: the global layers' keys as K4 (int-v4 draft, intv4_k4_draft.py)."""
        from safetensors import safe_open
        self.k4, self._k4E, self.k4_dbg = k4, None, None
        self.dev = dev = torch.device(device)
        if int_mm is None:
            int_mm = dev.type == "cpu" and os.environ.get("IV2_INT_MM", "1") != "0"
        self.int_mm = int_mm
        with safe_open(path, "pt") as f:
            self.meta = json.loads(f.metadata()["ilogs"])
            assert self.meta["format"] == FORMAT, self.meta["format"]
            assert self.meta.get("window_rule", iv2.WINDOW_RULE) == iv2.WINDOW_RULE, self.meta.get("window_rule")
            g = lambda n: f.get_tensor(n)  # noqa: E731
            self.cos, self.sin = g("rope.cos").to(I64).to(dev), g("rope.sin").to(I64).to(dev)
            self.sig, self.exp_cdf = g("tab.sig").to(I64).to(dev), g("tab.exp_cdf").to(I64).to(dev)
            self.V, self.E = int(self.meta["vocab"]), int(self.meta["emb_log2step"])
            self.q8 = self.meta.get("q") == "r8"
            hw, hm = g("head.w"), g("head.m").to(I64)
            # shapes from the weights (Qwen3-0.6B: hidden 1024, 16 query heads, MLP 3072; smaller int-v3 files differ):
            # hidden = head.w columns, query heads = o.w columns / 128, KV heads per layer from qkv.w rows, MLP from down.w
            L = self.meta["layers"]
            self.dm, self.nh = hw.shape[1], f.get_slice("l0.o.w").get_shape()[1] // HD
            hks = [(f.get_slice(f"l{i}.qkv.w").get_shape()[0] // HD - self.nh) // 2 for i in range(L)]
            self.ffs = [f.get_slice(f"l{i}.down.w").get_shape()[1] for i in range(L)]
            for i in range(L):
                assert f.get_slice(f"l{i}.o.w").get_shape() == [self.dm, self.nh * HD], i
                assert f.get_slice(f"l{i}.qkv.w").get_shape() == [(self.nh + 2 * hks[i]) * HD, self.dm], i
                assert f.get_slice(f"l{i}.gu.w").get_shape() == [2 * self.ffs[i], self.dm], i
            assert self.dm <= 1024, "the head's X8 . W8 is one fp32 chunk (127^2 * dm < 2^24)"
            for k, v in (("hidden_size", self.dm), ("num_attention_heads", self.nh), ("intermediate", self.ffs)):
                assert self.meta.get(k, v) == v, (k, self.meta[k], v)
            self.head_w8 = hw.to(dev)                                       # int8 [rows, dm]: embedding rows
            self.head_m = hm.to(dev)                                        # [rows]
            self.head_wt = hw[:self.V].to(F32).t().contiguous().to(dev)     # fp32 [dm, V]: the real tokens only
            self.head_mv = hm[:self.V].to(dev)
            self.mh, self.shh = (int(v) for v in g("head.q"))
            # token pairs (intv3_ref 1b; ilogs/pairs.py): ids base .. base + n - 1 are pairs with untied input rows pair.in.* and
            # head rows pair.out.*; the coded distribution is the V tokens followed by the n pairs (column V + r = id base + r).
            # emb_w8 / emb_m: embedding rows by id; hid_w8 / hid_mv: head rows by id (the packed vocabulary indexes them by id);
            # rows between V and base are zero and never present. Without pairs all four alias the head's.
            self.emb_w8, self.emb_m, self.hid_w8, self.hid_mv = self.head_w8, self.head_m, self.head_w8, self.head_mv
            self.pairs, self.Vid = self.meta.get("pairs"), self.V
            if self.pairs:
                pb, NP = int(self.pairs["base"]), int(self.pairs["n"])
                assert self.V <= pb and hw.shape[0] <= pb, (self.V, hw.shape, pb)
                pin_w, pin_m, pout_w, pout_m = g("pair.in.w"), g("pair.in.m").to(I64), g("pair.out.w"), g("pair.out.m").to(I64)
                assert pin_w.shape == pout_w.shape == (NP, self.dm), (pin_w.shape, NP)
                self.pbase, self.NP, self.Vid = pb, NP, pb + NP
                ew = torch.zeros(self.Vid, self.dm, dtype=torch.int8); ew[:hw.shape[0]] = hw; ew[pb:] = pin_w
                em = torch.ones(self.Vid, dtype=I64); em[:hw.shape[0]] = hm; em[pb:] = pin_m
                ow = torch.zeros(self.Vid, self.dm, dtype=torch.int8); ow[:self.V] = hw[:self.V]; ow[pb:] = pout_w
                om = torch.ones(self.Vid, dtype=I64); om[:self.V] = hm[:self.V]; om[pb:] = pout_m
                self.emb_w8, self.emb_m, self.hid_w8, self.hid_mv = ew.to(dev), em.to(dev), ow.to(dev), om.to(dev)
                self.pair_wt = torch.cat([self.head_wt, pout_w.to(F32).t().to(dev)], 1).contiguous()   # fp32 [dm, V + n]
                self.pair_mv = torch.cat([self.head_mv, pout_m.to(dev)])
                self.pair_dict = load_pair_dict(path, self.pairs)
            self.Gf = g("Gf").to(I64).to(dev)
            # key / value heads per layer (from qkv.w; meta lists them only when not uniform 8, v15g4); None: 8 everywhere
            nkv = self.meta.get("num_key_value_heads")
            assert nkv is None or [int(v) for v in (nkv if isinstance(nkv, list) else [nkv] * L)] == hks, (nkv, hks)
            self.hks = hks if hks != [HK] * L else None
            if self.hks is not None:
                assert all(k > 0 and self.nh % k == 0 for k in self.hks), self.hks
                assert self.q8, "per-layer key / value heads need int8 q (intv3_ref)"
            self.layers = []
            for i in range(self.meta["layers"]):
                p = f"l{i}."
                qk = [int(v) for v in g(p + "qk")]
                lin = lambda n: Lin(g(p + n + ".w"), g(p + n + ".m"), g(p + n + ".sh"), dev, int_mm)  # noqa: E731
                self.layers.append(dict(qkv=lin("qkv"), o=lin("o"), gu=lin("gu"), down=lin("down"),
                                        G1=g(p + "G1").to(I64).to(dev), G2=g(p + "G2").to(I64).to(dev),
                                        Gq=g(p + "Gq").to(I64).to(dev), Gk=g(p + "Gk").to(I64).to(dev),
                                        ev=g(p + "ev").to(I64).repeat_interleave(self.nh // self.hk(i), 0).reshape(-1).to(dev),
                                        mq=qk[0], shq=qk[1], mk=qk[2], shk=qk[3], SH=qk[4],
                                        static=[int(v) for v in g(p + "static")],
                                        n1=[int(v) for v in g(p + "n1")], n2=[int(v) for v in g(p + "n2")],
                                        sa=int(g(p + "sa")[0]), sd=int(g(p + "sd")[0])))
        w = self.meta.get("window") or None
        self.win = [(w["window"], w["sinks"]) if w and i in w["windowed_layers"] else None for i in range(len(self.layers))]
        ws = self.meta.get("windows")             # per-layer windows (intv3_ref: W per layer, 0 = global; lo8_512 etc.)
        if ws:
            self.win = [(int(x), int(self.meta.get("window_sinks", 4))) if x else None for x in ws]
        self.L = len(self.layers)
        self.head_win = {}                        # per-KV-head windows (intv3_ref item 8): {layer: {kv_head: (window, sinks)}}
        for li, h, w, sk in (self.meta.get("head_windows") or []):
            assert self.win[li] is not None and int(sk) == self.win[li][1] and int(w) <= self.win[li][0], (li, h, w, sk, self.win[li])
            assert self.hks is None and self.q8, "per-KV-head windows: 8 KV heads, int8 q (intv3_ref item 8)"
            self.head_win.setdefault(int(li), {})[int(h)] = (int(w), int(sk))
        self.dblock = int(self.meta.get("d_block") or 0)          # 0: v2 / static site d (every model before d=b128)
        self.decap = int(self.meta.get("d_ecap", 20))
        if self.dblock:
            assert self.dblock == 128 and all(f % self.dblock == 0 for f in self.ffs), (self.dblock, self.ffs)
        self.dexp0, self.dexp_max = None, 0                        # layer 0's block exponents of the last forward; the largest seen

    def hk(self, l):
        """Key / value heads of layer l."""
        return HK if self.hks is None else self.hks[l]

    # ------------------------------------------------------------------ pieces
    def one(self, x):
        return torch.ones_like(x[..., :1]), torch.zeros_like(x[..., :1])

    def norm8s(self, x, Gn, mN, shN):
        """Static norm8 (spec point 3): rs = 1, rs0 = 0."""
        s0 = (O.bitlen(x.abs().amax(-1, keepdim=True)) - 18).clamp(min=0)
        xs = x >> s0
        n = O.isqrt((xs * xs).sum(-1, keepdim=True)) + 1
        R = O.idiv(torch.full_like(n, mN << 30), n, qbits=46)
        y = (xs * R + (1 << 15)) >> 16
        return (((y * Gn + (1 << (shN - 1))) >> shN).clamp(-127, 127), *self.one(x))

    def site8(self, u, static, step):
        """int8 GEMM input of site a / d: static step (requant, clamp; rs = 1) or v2's row maximum."""
        if static:
            return (O.requant(u, torch.tensor(step, device=u.device)).clamp(-127, 127), *self.one(u))
        A8, M = req8(u)
        return (A8, *rowscale(M))

    def down_block(self, lin, h):
        """Block-scaled D8 (meta d_block) -> (y = requant(sum_j (D8_j . W_j) << e_j * m, sh), e int64 [R, nb])."""
        cap = 127 << self.decap
        hb = h.clamp(-cap, cap).unflatten(-1, (-1, self.dblock))                    # [R, nb, 128]
        e = (O.bitlen(hb.abs().amax(-1, keepdim=True)) - 7).clamp(min=0)          # [R, nb, 1]
        d8 = O.requant(hb, e).clamp(-127, 127)
        acc = None
        for j in range(hb.shape[-2]):
            k0 = j * self.dblock
            if lin.int_mm:
                a = torch._int_mm(d8[:, j].to(torch.int8).contiguous(), lin.wt[k0:k0 + self.dblock].contiguous()).to(I64)
            else:
                w = lin.wt[k0 // iv2.KC]
                a = torch.matmul(d8[:, j].to(F32), w[k0 % iv2.KC:k0 % iv2.KC + self.dblock]).to(I64)
            a = a << e[:, j]
            acc = a if acc is None else acc + a
        return O.requant(acc * lin.m, lin.sh), e[..., 0]

    def embed(self, tokens):
        t = tokens.to(self.dev)
        return O.requant(self.emb_w8[t].to(I64) * self.emb_m[t][..., None], torch.tensor(-(FRES + self.E), device=self.dev))

    def cdf_parts(self, lg):
        """iv2's CDF parts with the floor over the logits' columns (V, or V + n with pairs: intv3_ref 1b)."""
        P, k, Cs, _ = super().cdf_parts(lg)
        return P, k, Cs, iv2.TOTAL - 2 * lg.shape[-1]

    def bounds(self, lg, tokens):
        """(lo, hi) of each row's token; with pairs id base + r is column V + r (intv3_ref 1b)."""
        if self.pairs:
            assert lg.shape[1] == self.V + self.NP
            t = tokens.to(I64).to(lg.device)
            tokens = torch.where(t >= self.pbase, self.V + t - self.pbase, t)
        return super().bounds(lg, tokens)

    def q8_rows(self, Q):
        """Q15 [..., 128] -> (Q8, e [..., 1]) with one power-of-two step per row (spec point 5)."""
        e = (O.bitlen(Q.abs().amax(-1, keepdim=True)) - 7).clamp(min=0)
        return O.requant(Q, e).clamp(-127, 127), e

    def _scores(self, qg, Kt):
        if not self.q8:
            return super()._scores(qg, Kt)
        if self._k4E is None:
            return torch.matmul(qg.to(F32), Kt).to(I64)
        # K4 layer: Kt holds K4 * m_g (|.| <= 1785); one 32-channel group's dot <= 127 * 1785 * 32 < 2^24 (exact in fp32)
        qf = qg.to(F32)
        s = None
        for g0 in range(0, HD, GROUP):
            a = torch.matmul(qf[..., g0:g0 + GROUP], Kt[..., g0:g0 + GROUP, :]).to(I64)
            s = a if s is None else s + a
        return s << self._k4E[:, :, None, :Kt.shape[-1]]

    def new_cache(self, B, S, ring=False):
        c = super().new_cache(B, S, ring)
        c.E = [torch.zeros(B, self.hk(l), S, dtype=I64, device=self.dev) if (self.k4 and w is None) else None for l, w in enumerate(self.win)]
        return c

    def qk_pre(self, raw, Gn, m, pos0):
        """iv2.qk up to P = R * m (before the requant)."""
        T = raw.shape[1]
        X = (O.normalize(raw, iv2.TQ)[0] * Gn + (1 << 13)) >> 14
        c, s = self.cos[pos0:pos0 + T, None, :], self.sin[pos0:pos0 + T, None, :]
        a, b = X[..., :HD // 2], X[..., HD // 2:]
        R = torch.cat([(a * c - b * s + (1 << 13)) >> 14, (b * c + a * s + (1 << 13)) >> 14], -1)
        return R * m

    # ------------------------------------------------------------------ model
    @torch.no_grad()
    def forward(self, tokens, cache, pos0=0, per_layer=None):
        B, T = tokens.shape
        H, DM = self.nh, self.dm
        x = self.embed(tokens).view(B * T, DM)
        for l, (p, win) in enumerate(zip(self.layers, self.win)):
            s1, s2, sa, sd = p["static"]
            X1 = self.norm8s(x, p["G1"], *p["n1"]) if s1 else self.norm8(x, p["G1"])
            qkv = p["qkv"](*X1).view(B, T, -1)
            q = self.qk(qkv[..., :H * HD].reshape(B, T, H, HD), p["Gq"], p["mq"], p["shq"], QMAX, pos0)
            hk = self.hk(l)
            kraw = qkv[..., H * HD:(H + hk) * HD].reshape(B, T, hk, HD)
            k4 = self.k4 and win is None
            if k4:
                X = O.requant(self.qk_pre(kraw, p["Gk"], p["mk"], pos0), torch.tensor(p["shk"] - F4, device=self.dev))
                K4, m4, E4 = k4_quant(X.clamp(-(127 << F4), 127 << F4))
                if self.k4_dbg is not None:
                    self.k4_dbg[l] = (K4, m4, E4)
                k = K4 * m4.repeat_interleave(GROUP, -1)                     # K4 * m_g: what the score matmul reads
            else:
                k = self.qk(kraw, p["Gk"], p["mk"], p["shk"], 127, pos0)
            v = qkv[..., (H + hk) * HD:].clamp(-127, 127).reshape(B, T, hk, HD)
            SH = p["SH"]
            if self.q8:
                q, e = self.q8_rows(q)
                SH = SH + (F4 if k4 else 0) - e                              # [B, T, 16, 1]; K4 layers: always >= 1
            sl = cache.slot(l, pos0) if cache.ring[l] else pos0
            cache.Kt[l][..., sl:sl + T] = k.permute(0, 2, 3, 1).to(F32)
            cache.V[l][:, :, sl:sl + T] = v.permute(0, 2, 1, 3).to(F32)
            if k4:
                cache.E[l][:, :, sl:sl + T] = E4[..., 0].permute(0, 2, 1)
                self._k4E = cache.E[l]
            o = self.attention(q, cache, l, pos0, SH, win).reshape(B * T, H * HD)
            self._k4E = None
            x = (x + p["o"](*self.site8(o << p["ev"], sa, p["sa"]))).clamp(-SAT, SAT)
            X2 = self.norm8s(x, p["G2"], *p["n2"]) if s2 else self.norm8(x, p["G2"])
            gg, u = p["gu"](*X2).chunk(2, -1)
            if self.dblock:
                y, e = self.down_block(p["down"], self.silu_mul(gg, u))
                if l == 0:
                    self.dexp0 = e.view(B, T, -1)
                self.dexp_max = max(self.dexp_max, int(e.max()))
                x = (x + y).clamp(-SAT, SAT)
            else:
                x = (x + p["down"](*self.site8(self.silu_mul(gg, u), sd, p["sd"]))).clamp(-SAT, SAT)
            if per_layer is not None:
                per_layer.append(sha(x.view(B, T, DM)))
        return x.view(B, T, DM)

    @torch.no_grad()
    def logits(self, x, rows=512):
        """x int64 [R, dm] -> int64 [R, V] logits in Q.10 (spec point 4), the V real tokens only."""
        X8, rs, rs0 = self.norm8(x, self.Gf)
        hs = rs * self.mh
        hb = (O.bitlen(hs) - 15).clamp(min=0)
        hr, s = hs >> hb, self.shh - rs0 - hb
        out = []
        W, mv = (self.pair_wt, self.pair_mv) if self.pairs else (self.head_wt, self.head_mv)   # pairs: [R, V + n]
        for i in range(0, X8.shape[0], rows):
            t = torch.matmul(X8[i:i + rows].to(F32), W).to(I64) * mv
            out.append(O.requant(t * hr[i:i + rows], s[i:i + rows]).clamp(-(1 << 30), 1 << 30))
        return torch.cat(out)


# ------------------------------------------------------------------ test vector
def one_vector(m, ids, step=False):
    tok = torch.tensor(ids, device=m.dev)
    B, T = tok.shape
    c = m.new_cache(B, T, ring=step)
    per = []
    if step:
        x = torch.cat([m.forward(tok[:, t:t + 1], c, t) for t in range(T)], 1)
    else:
        x = m.forward(tok, c, 0, per)
    # head and bounds in blocks of 2,048 rows (a 16K-row CDF at vocab 110,760 is 14.5 GB in int64), hashes built incrementally
    xs, nx = x.reshape(-1, m.dm), torch.roll(tok, -1, 1).reshape(-1)
    hl, per2k, los, his = hashlib.sha256(), [], [], []
    for i in range(0, xs.shape[0], 2048):
        lg = m.logits(xs[i:i + 2048])
        b = lg.detach().cpu().contiguous().numpy().astype("<i4").tobytes()
        hl.update(b); per2k.append(hashlib.sha256(b).hexdigest())
        lo, hi = m.bounds(lg, nx[i:i + 2048])
        los.append(lo.cpu()); his.append(hi.cpu())
        del lg
    out = dict(embedding=sha(m.embed(tok)), residual_after_layers=per, logits=hl.hexdigest(),
               bounds=sha(torch.stack([torch.cat(los), torch.cat(his)])), logits_per_2048_rows=per2k)
    if m.dblock and not step:  # layer 0's D8 block exponents, int8 [rows, T, nb] (intv3_ref one_vector)
        out["d_exp_l0"] = sha(m.dexp0, "<i1")
        out["d_exp_l0_values"] = m.dexp0.to(torch.int8).tolist()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--vector", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--step-long", action="store_true", help="also decode the long row token by token through the rings")
    ap.add_argument("--k4", action="store_true", help="int-v4 draft K4 global keys (vector: int_v4_k4_test_vector.json)")
    a = ap.parse_args()
    O.kernels(torch.device(a.device))
    V = json.load(open(a.vector))
    t0 = time.time()
    m = IntV3M(a.model, a.device, k4=a.k4)
    print(f"load {time.time() - t0:.1f} s, device {a.device}, vocab {m.V}, hidden {m.dm}, heads {m.nh}, kv {m.hks or HK}, "
          f"mlp {sorted(set(m.ffs))}, q8 {m.q8}, static "
          f"{sum(sum(p['static']) for p in m.layers)} sites, d_block {m.dblock}", flush=True)
    ok = True
    for name in [n for n in ("short", "long", "split", "wrap") if n in V]:
        ref = V[name].get("cpu") or V[name]["cuda"]   # wrap: the reference runs it on CUDA only (devices_agree)
        t0 = time.time()
        m.k4_dbg = {} if a.k4 else None
        got = one_vector(m, V[name]["tokens"])
        good = {k: got[k] == ref[k] for k in ("embedding", "residual_after_layers", "logits", "bounds")}
        if "logits_per_2048_rows" in ref:
            bad = [i for i, (x, y) in enumerate(zip(got["logits_per_2048_rows"], ref["logits_per_2048_rows"])) if x != y]
            good["logits_per_2048"] = not bad and len(got["logits_per_2048_rows"]) == len(ref["logits_per_2048_rows"])
            if bad:
                print(f"  {name}: first 2,048-row block that differs: {bad[0]}")
        if "d_exp_l0" in ref:
            good["d_exp_l0"] = got["d_exp_l0"] == ref["d_exp_l0"]
            if "d_exp_l0_values" in ref:
                good["d_exp_l0_values"] = got["d_exp_l0_values"] == ref["d_exp_l0_values"]
        if a.k4:
            kc = {str(l): sha(torch.cat([t.reshape(-1) for t in m.k4_dbg[l]])) for l in m.k4_dbg}
            good["k4_cache"] = all(kc.get(str(l)) == h for l, h in ref["k4_cache_sha256"].items())
            m.k4_dbg = None
        if not good["residual_after_layers"]:
            bad = [i for i, (x, y) in enumerate(zip(got["residual_after_layers"], ref["residual_after_layers"])) if x != y]
            print(f"  {name}: first layer that differs: {bad[0]}")
        ok &= all(good.values())
        print(f"{name} prefill: {good} ({time.time() - t0:.1f} s)", flush=True)
    if a.step_long:
        t0 = time.time()
        got = one_vector(m, V["long"]["tokens"], step=True)
        g2 = {k: got[k] == V["long"]["cpu"][k] for k in ("logits", "bounds")}
        ok &= all(g2.values())
        print(f"long steps (rings): {g2} ({time.time() - t0:.1f} s)", flush=True)
    print("IV3_VECTOR_OK" if ok else "IV3_VECTOR_FAIL", flush=True)


if __name__ == "__main__":
    main()
