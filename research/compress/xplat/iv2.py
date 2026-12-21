"""ilogs-int-v2 on any torch device (Mac GPU / CPU, CUDA): the integer program of ilogs/finetune/intv2_ref.py (the spec; read
its docstring), with a KV cache for one-token decode steps over a batch of rows and no float64 anywhere, so it runs on MPS.

Exactness: every value is an integer. Matmuls carry int8 (or int16 head) integers in fp32 with every partial sum below 2^24:
  - int8 x int8 GEMMs: 127^2 * 1024 < 2^24, so the inner dimension is cut into chunks of 1024 and the chunks are summed in int64;
  - scores: QH . K8 and QL . K8 over 128 dims (<= 128 * 127 * 128 < 2^24);
  - P . V: (P >> 6) and (P & 63) are <= 63, V8 <= 127, so keys are cut into chunks of 2048 (63 * 127 * 2048 < 2^24);
  - head: rows of L2 <= 2^12 on both sides, so every partial sum is <= 2^24 (Cauchy-Schwarz), exact in fp32.
Divisions and square roots are xplat/intops.py's exact integer routines (a float guess, an integer check), never float64.
On CPU the int8 GEMMs can use torch._int_mm (int32 accumulation, exact: |acc| < 2^26).

    python xplat/iv2.py vector --model <int-v2 model.safetensors> --vector <test vector json> [--device mps]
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

I64, F32 = torch.int64, torch.float32
H, HK, HD, DM, FF = 16, 8, 128, 1024, 3072
G = H // HK
TQ, T_HEAD, QMAX, OSH = (1 << 15) - 64, 4079, 16383, 16
POLY = (22671, 7610, 1327)
SAT = (1 << 31) - 1
TOTAL = 1 << 30
FORMAT = "ilogs-int-v2"
WINDOW_RULE = "k<=p&(k>=p-W+1|k<sinks)"
KC = 1024          # inner-dimension chunk of the int8 GEMMs
VC = 2048          # key chunk of P . V


def sha(t, dt="<i8"):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().astype(dt).tobytes()).hexdigest()


def req8(u):
    """int8 of a row: M = max(1, max |u|), X = sign(u) * ((254 |u| + M) // (2 M))."""
    a = u.abs()
    M = a.amax(-1, keepdim=True).clamp(min=1)
    return torch.sign(u) * O.idiv(a * 254 + M, 2 * M, qbits=8), M


def rowscale(v):
    rs0 = (O.bitlen(v) - 16).clamp(min=0)
    return v >> rs0, rs0


class Lin:
    """int8 weights W [N, K] with per-column multiplier m and shift sh: y = requant(X8 . W^T * rs * m, sh - rs0)."""

    def __init__(self, w8, m, sh, dev, int_mm):
        self.N, self.K = w8.shape
        self.m, self.sh = m.to(dev).to(I64), sh.to(dev).to(I64)
        self.int_mm = int_mm
        if int_mm:
            self.wt = w8.t().contiguous().to(dev)                                    # int8 [K, N]
        else:
            wt = w8.t().to(F32)
            self.wt = [wt[k:k + KC].contiguous().to(dev) for k in range(0, self.K, KC)]  # fp32 [<=1024, N] chunks

    def acc(self, X8):
        if self.int_mm:
            return torch._int_mm(X8.to(torch.int8), self.wt).to(I64)
        Xf = X8.to(F32)
        out = None
        for i, w in enumerate(self.wt):
            a = torch.matmul(Xf[:, i * KC:i * KC + w.shape[0]], w).to(I64)
            out = a if out is None else out + a
        return out

    def __call__(self, X8, rs, rs0):
        return O.requant(self.acc(X8) * rs * self.m, self.sh - rs0)


class Cache:
    """int8 K / V of every layer as fp32 (the form the matmuls read): Kt [B, 8, 128, n], V [B, 8, n, 128].
    ring: a windowed layer (window W, sinks s) keeps only s + W keys for one-token steps: key k at slot k if k < s + W,
    else s + (k - s) % W. At position p the slots 0 .. min(p, s + W - 1) hold exactly the keys the query sees (k <= p and
    (k >= p - W + 1 or k < s)), so the attention runs over them without a mask; the integer sums do not depend on the order.
    hks: key / value heads per layer (int-v3 num_key_value_heads list, v15g4); default 8 in every layer."""

    def __init__(self, B, S, L, dev, win=None, ring=False, hks=None):
        win = win or [None] * L
        hks = hks or [HK] * L
        self.ring = [bool(ring and w is not None and w[0] + w[1] < S) for w in win]
        self.win = win
        n = [w[0] + w[1] if r else S for w, r in zip(win, self.ring)]
        self.Kt = [torch.zeros(B, hk, HD, k, dtype=F32, device=dev) for k, hk in zip(n, hks)]
        self.V = [torch.zeros(B, hk, k, HD, dtype=F32, device=dev) for k, hk in zip(n, hks)]
        self.S = S

    def slot(self, l, pos):
        W, s = self.win[l]
        return pos if pos < s + W else s + (pos - s) % W


class IntV2M:
    nh, dm = H, DM          # query heads, hidden size (int-v2: fixed; iv3.IntV3M reads them from the file's weights)

    def __init__(self, path, device="cpu", int_mm=None):
        from safetensors import safe_open
        self.dev = dev = torch.device(device)
        if int_mm is None:
            int_mm = dev.type == "cpu" and os.environ.get("IV2_INT_MM", "1") != "0"
        self.int_mm = int_mm
        with safe_open(path, "pt") as f:
            self.meta = json.loads(f.metadata()["ilogs"])
            assert self.meta["format"] == FORMAT, self.meta["format"]
            assert self.meta.get("window_rule", WINDOW_RULE) == WINDOW_RULE, self.meta.get("window_rule")
            assert tuple(self.meta["POLY"]) == POLY and self.meta["OSH"] == OSH and self.meta["QMAX"] == QMAX
            g = lambda n: f.get_tensor(n)  # noqa: E731
            self.emb = g("emb").to(torch.int32).to(dev)
            self.cos, self.sin = g("rope.cos").to(I64).to(dev), g("rope.sin").to(I64).to(dev)
            self.sig, self.exp_cdf = g("tab.sig").to(I64).to(dev), g("tab.exp_cdf").to(I64).to(dev)
            hw = g("head.w")
            self.V = hw.shape[0]                                    # vocabulary size: a parameter of the file
            assert int((hw.to(I64) ** 2).sum(1).max()) <= 1 << 24, "head rows must have L2 <= 2^12"
            self.head_wt = hw.to(F32).t().contiguous().to(dev)      # [1024, V]
            self.head_m, self.head_sh = g("head.m").to(I64).to(dev), g("head.sh").to(I64).to(dev)
            self.head_half = (torch.ones_like(self.head_sh) << self.head_sh) >> 1
            self.layers = []
            for i in range(self.meta["layers"]):
                p = f"l{i}."
                qk = [int(v) for v in g(p + "qk")]
                lin = lambda n: Lin(g(p + n + ".w"), g(p + n + ".m"), g(p + n + ".sh"), dev, int_mm)  # noqa: E731
                self.layers.append(dict(qkv=lin("qkv"), o=lin("o"), gu=lin("gu"), down=lin("down"),
                                        G1=g(p + "G1").to(I64).to(dev), G2=g(p + "G2").to(I64).to(dev),
                                        Gq=g(p + "Gq").to(I64).to(dev), Gk=g(p + "Gk").to(I64).to(dev),
                                        ev=g(p + "ev").to(I64).repeat_interleave(G, 0).reshape(-1).to(dev),
                                        mq=qk[0], shq=qk[1], mk=qk[2], shk=qk[3], SH=qk[4]))
        w = self.meta.get("window") or None
        self.win = [(w["window"], w["sinks"]) if w and i in w["windowed_layers"] else None for i in range(len(self.layers))]
        ws = self.meta.get("windows")             # per-layer windows (intv3_ref: W per layer, 0 = global; lo8_512 etc.)
        if ws:
            self.win = [(int(x), int(self.meta.get("window_sinks", 4))) if x else None for x in ws]
        self.L = len(self.layers)

    def new_cache(self, B, S, ring=False):
        return Cache(B, S, self.L, self.dev, self.win, ring, getattr(self, "hks", None))

    # ------------------------------------------------------------------ pieces
    def norm8(self, x, Gn):
        m = x.abs().amax(-1, keepdim=True)
        s0 = (O.bitlen(m) - 18).clamp(min=0)
        xs = x >> s0
        n = O.isqrt((xs * xs).sum(-1, keepdim=True)) + 1
        X, M = req8(xs * Gn)
        return (X, *rowscale(O.idiv(M << 16, n, qbits=48)))

    def qk(self, raw, Gn, m, sh, lim, pos0):
        """raw [B, T, heads, 128] at positions pos0.. -> the int grid of q (lim 16383) or K (lim 127)."""
        T = raw.shape[1]
        X = (O.normalize(raw, TQ)[0] * Gn + (1 << 13)) >> 14
        c, s = self.cos[pos0:pos0 + T, None, :], self.sin[pos0:pos0 + T, None, :]
        a, b = X[..., :HD // 2], X[..., HD // 2:]
        R = torch.cat([(a * c - b * s + (1 << 13)) >> 14, (b * c + a * s + (1 << 13)) >> 14], -1)
        return O.requant(R * m, torch.tensor(sh, device=R.device)).clamp(-lim, lim)

    def silu_mul(self, g, u):
        a = g.abs()
        idx = (a >> 6).clamp(max=1024)
        fr = torch.where(idx >= 1024, torch.zeros_like(a), a & 63)
        s0 = self.sig[idx]
        sg = s0 + (((self.sig[idx + 1] - s0) * fr + 32) >> 6)
        sg = torch.where(g < 0, 65536 - sg, sg)
        return (((g * sg + (1 << 15)) >> 16) * u + (1 << 11)) >> 12

    def attention(self, Q, cache, l, pos0, SH, win, chunk=256):
        """Q int64 [B, T, 16, 128] (15-bit) at positions pos0.. over the cache's keys 0 .. pos0 + T - 1 -> [B, T, 2048].
        The layer's key / value heads HK = the cache's (8, or a per-layer count: query head h reads key head h // (16 / HK))."""
        B, T = Q.shape[:2]
        n_all = pos0 + T
        Kt, Vv = cache.Kt[l], cache.V[l]
        HK = Kt.shape[1]
        H = self.nh
        G = H // HK
        hw = (getattr(self, "head_win", None) or {}).get(l)   # per-KV-head windows (int-v3, intv3_ref item 8)
        if hw:
            wh = torch.tensor([hw.get(h, win)[0] for h in range(HK)], device=Q.device)[:, None, None]   # [HK, 1, 1]
        if cache.ring[l]:                      # one step over the ring: every filled slot is visible
            assert T == 1
            n_all = min(pos0 + 1, Kt.shape[-1])
            shg = SH.reshape(B, HK, G, 1) if torch.is_tensor(SH) else SH
            vis = None
            if hw:                             # the ring holds the layer window; a short head sees the keys k >= p - w + 1 or k < sinks
                W, s0 = win
                j = torch.arange(n_all, device=Q.device)
                kp = torch.where(j < s0, j, pos0 - torch.remainder(pos0 - j, W))   # key position of ring slot j at position pos0
                vis = ((kp >= pos0 - (wh - 1)) | (kp < s0))[None].expand(B, HK, G, n_all)
            return self._attend(Q.reshape(B, HK, G, HD), Kt[..., :n_all], Vv[:, :, :n_all], vis, shg).reshape(B, 1, H * HD)
        outs = []
        for t0 in range(0, T, chunk):
            Tc = min(chunk, T - t0)
            n = pos0 + t0 + Tc                                            # keys 0 .. n - 1 can be visible
            qg = Q[:, t0:t0 + Tc].reshape(B, Tc, HK, G, HD).permute(0, 2, 3, 1, 4).reshape(B, HK, G * Tc, HD)
            s = self._scores(qg, Kt[..., :n])
            shg = (SH[:, t0:t0 + Tc].reshape(B, Tc, HK, G, 1).permute(0, 2, 3, 1, 4).reshape(B, HK, G * Tc, 1)
                   if torch.is_tensor(SH) else SH)
            kk = torch.arange(n, device=Q.device)[None, :]
            pp = (pos0 + t0 + torch.arange(Tc, device=Q.device))[:, None]
            vis = kk <= pp
            if hw:                                                         # [HK, G Tc, n]: each KV head its window
                vis = (vis[None] & ((kk[None] >= pp[None] - (wh - 1)) | (kk[None] < win[1]))).repeat(1, G, 1)
            else:
                if win is not None:
                    vis = vis & ((kk >= pp - (win[0] - 1)) | (kk < win[1]))
                vis = vis.repeat(G, 1)                                     # rows (g, t) -> g * Tc + t
            o = self._softmax_pv(s, vis, Vv, n, shg)                        # [B, 8, G Tc, 128]
            outs.append(o.view(B, HK, G, Tc, HD).permute(0, 3, 1, 2, 4).reshape(B, Tc, H * HD))
        assert n_all <= cache.S
        return torch.cat(outs, 1) if len(outs) > 1 else outs[0]

    def _attend(self, qg, Kt, Vv, vis, SH):
        """qg [B, 8, R, 128] over keys Kt [B, 8, 128, n] -> o int64 [B, 8, R, 128]."""
        return self._softmax_pv(self._scores(qg, Kt), vis, Vv, Kt.shape[-1], SH)

    def _scores(self, qg, Kt):
        """q . K of 15-bit q rows qg [B, 8, R, 128] over Kt [B, 8, 128, n]: q = QH * 128 + QL, each half exact in fp32."""
        R = qg.shape[2]
        A = torch.matmul(torch.cat([qg >> 7, qg & 127], 2).to(F32), Kt).to(I64)
        return A[:, :, :R] * 128 + A[:, :, R:]

    @staticmethod
    def _shift(d, SH):
        """d >> SH; SH an int, or an int64 tensor (per row, broadcast) that may be negative (then a left shift)."""
        if not torch.is_tensor(SH):
            return d >> SH
        return torch.where(SH >= 0, d >> SH.clamp(min=0), d << (-SH).clamp(min=0))

    def _softmax_pv(self, s, vis, Vv, n, SH):
        C1, C2, C3 = POLY
        if vis is None:
            m = s.amax(-1, keepdim=True)
            dd = self._shift(m - s, SH)
        else:
            m = torch.where(vis, s, torch.full_like(s, -(1 << 62))).amax(-1, keepdim=True)
            dd = self._shift(m - torch.where(vis, s, m), SH)
        del s
        e, f = dd >> 6, dd & 63
        y = 32768 - ((f * (C1 - ((f * (C2 - ((f * C3) >> 6))) >> 6))) >> 6)
        P = (y >> 3).clamp(max=4095) >> e.clamp(max=31)
        if vis is not None:
            P = P * vis
        del dd, e, f, y
        l_ = P.sum(-1, keepdim=True).clamp(min=1)
        ph, pl = (P >> 6).to(F32), (P & 63).to(F32)
        acc = 0
        for k0 in range(0, n, VC):
            vc = Vv[:, :, k0:min(n, k0 + VC)]
            acc = acc + torch.matmul(ph[..., k0:k0 + VC], vc).to(I64) * 64 + torch.matmul(pl[..., k0:k0 + VC], vc).to(I64)
        acc = acc << OSH
        return torch.sign(acc) * O.idiv(acc.abs() + (l_ >> 1), l_, qbits=40)

    # ------------------------------------------------------------------ model
    @torch.no_grad()
    def forward(self, tokens, cache, pos0=0, per_layer=None):
        """tokens int64 [B, T] at positions pos0.. of every row (rows start at position 0 with [EOS]) -> residual
        int64 [B, T, 1024]; writes K8 / V8 of these positions into the cache."""
        B, T = tokens.shape
        x = self.emb[tokens.to(self.dev)].to(I64).view(B * T, DM)
        for l, (p, win) in enumerate(zip(self.layers, self.win)):
            qkv = p["qkv"](*self.norm8(x, p["G1"])).view(B, T, -1)
            q = self.qk(qkv[..., :H * HD].reshape(B, T, H, HD), p["Gq"], p["mq"], p["shq"], QMAX, pos0)
            k = self.qk(qkv[..., H * HD:(H + HK) * HD].reshape(B, T, HK, HD), p["Gk"], p["mk"], p["shk"], 127, pos0)
            v = qkv[..., (H + HK) * HD:].clamp(-127, 127).reshape(B, T, HK, HD)
            sl = cache.slot(l, pos0) if cache.ring[l] else pos0
            cache.Kt[l][..., sl:sl + T] = k.permute(0, 2, 3, 1).to(F32)
            cache.V[l][:, :, sl:sl + T] = v.permute(0, 2, 1, 3).to(F32)
            o = self.attention(q, cache, l, pos0, p["SH"], win).reshape(B * T, H * HD)
            A8, M = req8(o << p["ev"])
            x = (x + p["o"](A8, *rowscale(M))).clamp(-SAT, SAT)
            g, u = p["gu"](*self.norm8(x, p["G2"])).chunk(2, -1)
            D8, M = req8(self.silu_mul(g, u))
            x = (x + p["down"](D8, *rowscale(M))).clamp(-SAT, SAT)
            if per_layer is not None:
                per_layer.append(sha(x.view(B, T, DM)))
        return x.view(B, T, DM)

    @torch.no_grad()
    def logits(self, x, rows=512):
        """x int64 [R, 1024] -> int64 [R, V] logits in Q.10."""
        X = O.normalize(x, T_HEAD)[0].to(F32)
        return torch.cat([(torch.matmul(X[i:i + rows], self.head_wt).to(I64) * self.head_m + self.head_half) >> self.head_sh
                          for i in range(0, X.shape[0], rows)])

    def cdf_parts(self, lg):
        """Cumulative table weights P [R, V] and the quantization (k, Cs, Bq) of the int-v2 CDF (intv2_ref.bounds)."""
        d = (lg.amax(-1, keepdim=True) - lg).clamp(max=self.exp_cdf.shape[0] - 1)
        P = torch.cumsum(self.exp_cdf[d], -1)
        C = P[:, -1:]
        k = (O.bitlen(C) - 32).clamp(min=0)
        return P, k, C >> k, TOTAL - 2 * self.V

    def search(self, lg, bstar):
        """The symbol s of each row with cdf(s) <= bstar < cdf(s + 1) (bstar int64 [R], 0 <= bstar < 2^30): cdf(j) <= b
        iff (P[j - 1] >> k) Bq < (b - 2 j + 1) Cs for j >= 1 (no division), and cdf is increasing, so s is the count of
        such j."""
        P, k, Cs, Bq = self.cdf_parts(lg)
        j = torch.arange(1, self.V + 1, device=lg.device, dtype=I64)[None]
        b = bstar.to(I64).to(lg.device)[:, None]
        return (((P >> k) * Bq) < (b - 2 * j + 1) * Cs).sum(-1)

    def bounds(self, lg, tokens):
        """(lo, hi) int64 [R] of each row's token in its CDF (total 2^30)."""
        P, k, Cs, Bq = self.cdf_parts(lg)
        t = tokens.to(I64).to(lg.device)[:, None]
        q = lambda Pj, j: torch.where(j <= 0, torch.zeros_like(j), O.idiv((Pj >> k) * Bq, Cs, qbits=32) + 2 * j)  # noqa: E731
        return q(P.gather(1, (t - 1).clamp(min=0)), t)[:, 0], q(P.gather(1, t), t + 1)[:, 0]


def load_model(path, device="cpu", int_mm=None, k4=False):
    """IntV2M, or iv3.IntV3M for an ilogs-int-v3 file (meta "ilogs" format); k4: int-v4 draft K4 global keys (int-v3 only)."""
    from safetensors import safe_open
    with safe_open(path, "pt") as f:
        fmt = json.loads(f.metadata()["ilogs"])["format"]
    if fmt == "ilogs-int-v3":
        import iv3
        return iv3.IntV3M(path, device, int_mm, k4=k4)
    return IntV2M(path, device, int_mm)


# ------------------------------------------------------------------ test vector
def one_vector(m, ids, step=False):
    """The test vector's hashes for rows ids (prefill; with step=True token by token through the cache)."""
    tok = torch.tensor(ids, device=m.dev)
    B, T = tok.shape
    c = m.new_cache(B, T, ring=step)               # decode steps through ring caches for the windowed layers
    per = []
    if step:
        xs = [m.forward(tok[:, t:t + 1], c, t) for t in range(T)]
        x = torch.cat(xs, 1)
    else:
        x = m.forward(tok, c, 0, per)
    lg = m.logits(x.reshape(-1, DM))
    lo, hi = m.bounds(lg, torch.roll(tok, -1, 1).reshape(-1))
    return dict(residual_after_layers=per, logits=sha(lg, "<i4"), bounds=sha(torch.stack([lo, hi])), final=sha(x))


def check_vector(a):
    V = json.load(open(a.vector))
    t0 = time.time()
    m = IntV2M(a.model, a.device)
    print(f"load {time.time() - t0:.1f} s, device {a.device}, int_mm {m.int_mm}, vocab {m.V}", flush=True)
    ok = True
    for name in ("short", "long"):
        ref = V[name]["cpu"]
        for step in ((False, True) if name == "short" or a.step_long else (False,)):
            t0 = time.time()
            got = one_vector(m, V[name]["tokens"], step)
            if a.device == "mps":
                torch.mps.synchronize()
            r = {k: got[k] == ref[k] for k in ("logits", "bounds")}
            if not step:
                r["layers"] = sum(x == y for x, y in zip(got["residual_after_layers"], ref["residual_after_layers"]))
                r["first_bad_layer"] = next((i for i, (x, y) in enumerate(zip(got["residual_after_layers"], ref["residual_after_layers"])) if x != y), None)
            ok &= r["logits"] and r["bounds"]
            print(name, "decode steps" if step else "prefill", r, f"{time.time() - t0:.1f} s", flush=True)
    print("IV2_VECTOR_OK" if ok else "IV2_VECTOR_FAIL")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("vector")
    v.add_argument("--model", required=True)
    v.add_argument("--vector", required=True)
    v.add_argument("--device", default="cpu")
    v.add_argument("--step-long", action="store_true")
    a = ap.parse_args()
    dict(vector=check_vector)[a.cmd](a)
