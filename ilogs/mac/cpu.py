"""CPU engine: the rows interface of metal.IV2Metal (new_rcache, step_rows, head_cdf / head_cdf_np, set_vpack, set_full_pack,
_pk) on the integer torch model (iv3.IntV3M on device "cpu"), so coder.MacCoder, coder.teacher_bounds and decode.decode_spec
zip and unzip on any CPU (Linux, Mac) with the archives of the H100 and the Mac GPU.

Exactness: every op is iv2 / iv3's integer path (int8 GEMMs as torch._int_mm, fp32 matmuls only where each sum is an
integer below 2^24, integer softmax and CDF), whose results do not depend on the device, thread count or summation order.
What this file adds is plumbing with the same integers as the Metal kernels:
  - per-row positions and cache slots (rows mode): rope at each row's position; keys and values of every row are written
    before any row attends (as qkv_post_r before attn_r); a row at position p sees the keys k <= p of its slot with
    (k >= p - W + 1 or k < sinks), per KV head with the int file's head windows;
  - ring caches for windowed layers (sinks + W + E - 1 slots, as metal.RCache) with each slot's key position (kpos);
  - head_cdf: the int-v3 head logits (iv3.IntV3M.logits over the coded columns: the packed vocabulary, else V or V + n),
    w_j = exp_cdf[min(max - l_j, 17407)], P = prefix sums, k = max(0, bitlen(P_V) - 32), Cs = P_V >> k, Bq = 2^30 - 2V,
    cdf(j) = ((P_{j-1} >> k) Bq) // Cs + 2j, with the v20 n-gram mixture Q'(j) = A - ((A L) >> 16) + 2j + [j > d] ((Bq L) >> 16)
    (metal.py head_cdf / qmix_v20); mode 0 searches s = #{j >= 1 : cdf(j) <= b*}, mode 1 takes the key's interval."""
import os

import numpy as np
import torch

from . import intops as O
from .iv2 import F32, HD, I64, QMAX, SAT, TQ

ZIP_ROWS = 128          # teacher-forced rows per segment and step (the bytes do not depend on it)
ATT_ELEMS = 1 << 22     # attention score elements per chunk of rows (memory)


def total_ram_gb():
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (ValueError, OSError, AttributeError):
        return 16.0


def mem_gb():
    """KV budget: ILOGS_CPU_RAM_GB, else a quarter of the machine's RAM (at most 32 GB)."""
    return float(os.environ.get("ILOGS_CPU_RAM_GB") or min(32.0, 0.25 * total_ram_gb()))


def default_threads():
    """Threads for the CPU engine: the CPUs this process may run on (affinity), at most the physical cores (os.cpu_count()
    // 2 on x86 with SMT; all of them on Apple silicon). None when the user chose (OMP_NUM_THREADS)."""
    if os.environ.get("OMP_NUM_THREADS"):
        return None
    import platform
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    phys = os.cpu_count() or 1
    if not (platform.system() == "Darwin" and platform.machine() == "arm64"):
        phys = max(1, phys // 2)
    return max(1, min(n, phys))


class CCache:
    """Per layer Kt fp32 [slots, hk, 128, n], V fp32 [slots, hk, n, 128] (int8 values; the forms the matmuls read) and kpos
    int64 [slots, n] (key position of each cache slot, -1 empty). Windowed layers: a ring of sinks + W + E - 1 slots
    (metal.RCache); global layers: n = S (slot = position)."""

    def __init__(self, slots, S, win, hks, E=1):
        self.S, self.E, self.hk = S, E, list(hks)
        self.ring = [w is not None and w[0] + w[1] + E - 1 < S for w in win]
        self.Wr = [w[0] + E - 1 if r else 0 for w, r in zip(win, self.ring)]
        self.n = [w[1] + wr if r else S for w, wr, r in zip(win, self.Wr, self.ring)]
        self.sinks = [w[1] if r else 0 for w, r in zip(win, self.ring)]
        self.Kt = [torch.zeros(slots, h, HD, n, dtype=F32) for n, h in zip(self.n, self.hk)]
        self.V = [torch.zeros(slots, h, n, HD, dtype=F32) for n, h in zip(self.n, self.hk)]
        self.kpos = [torch.full((slots, n), -1, dtype=I64) for n in self.n]

    def reset(self, slots):
        idx = torch.as_tensor(slots, dtype=I64)
        for k in self.kpos:
            k.index_fill_(0, idx, -1)

    def bytes_per_slot(self):
        return sum(2 * h * n * HD * 4 + 8 * n for n, h in zip(self.n, self.hk))

    def slot_of(self, l, pos):
        if not self.ring[l]:
            return pos
        s, Wr = self.sinks[l], self.Wr[l]
        return torch.where(pos < s + Wr, pos, s + torch.remainder(pos - s, Wr))


class IV2CPU:
    """Rows-mode steps and head CDFs of an int-v3 model on the CPU (metal.IV2Metal's interface)."""
    zip_rows = ZIP_ROWS
    zip_slots_cap = 16          # zip rows per step <= 16 x 128
    unzip_slots_cap = 64
    spec = 2                    # drafts per unzip step (128 KB x1_code, 32 threads: SPEC 1 / 2 / 3 = 1280 / 1296 / 1370 s)

    def __init__(self, m):
        assert m.dev.type == "cpu", m.dev
        assert getattr(m, "q8", None), "CPU engine: int-v3 models with int8 q"
        assert not getattr(m, "k4", False), "CPU engine: no K4 keys"
        assert m.exp_cdf.shape[0] == 17408, m.exp_cdf.shape
        self.m, self.dev, self.L = m, m.dev, m.L
        th = default_threads()
        if th is not None and torch.get_num_threads() > th:
            torch.set_num_threads(th)               # more threads than cores (or other processes' CPUs) only spin
        self.hks = [m.hk(l) for l in range(m.L)]
        self._pk = None
        self._W = self._mv = None
        self._lg = None
        if getattr(m, "pairs", None):
            self.set_full_pack()
        else:
            self.set_vpack(None)

    # ------------------------------------------------------------ vocabulary
    def set_vpack(self, present):
        """metal.IV2Metal.set_vpack: the head and CDF over the present ids in id order (packed index i = id cols[i]); None:
        the V real tokens (a model with pairs then needs set_full_pack)."""
        m = self.m
        if present is None:
            self._pk = None
            self._W, self._mv = m.head_wt, m.head_mv
            return
        Vid = getattr(m, "Vid", m.V)
        cols = torch.from_numpy(np.flatnonzero(np.asarray(present)[:Vid]).astype(np.int64))
        P = int(cols.numel())
        inv = torch.zeros(Vid + 1, dtype=I64); inv[cols] = torch.arange(P)
        ok = torch.zeros(Vid + 1, dtype=torch.bool); ok[cols] = True
        hw, hmv = getattr(m, "hid_w8", m.head_w8), getattr(m, "hid_mv", m.head_mv)
        self._pk = dict(P=P, Np=P, cols=cols, inv=inv, ok=ok, Vid=Vid)
        self._W = hw.index_select(0, cols).to(F32).t().contiguous()      # fp32 [dm, P]
        self._mv = hmv.index_select(0, cols)

    def set_full_pack(self):
        m = self.m
        present = np.zeros(m.Vid, dtype=bool); present[:m.V] = True; present[m.pbase:] = True
        self.set_vpack(present)

    def set_vmask(self, present):
        if present is not None:
            raise NotImplementedError("CPU engine: vocab masks (v15) are not ported; the released coders pack")

    # ------------------------------------------------------------ cache / steps
    def new_rcache(self, slots, S, E=1):
        return CCache(slots, S, self.m.win, self.hks, E)

    def _qk(self, raw, Gn, mm, sh, lim, pos):
        """iv2.IntV2M.qk at per-row positions: raw [R, heads, 128], pos int64 [R]."""
        X = (O.normalize(raw, TQ)[0] * Gn + (1 << 13)) >> 14
        c, s = self.m.cos[pos][:, None, :], self.m.sin[pos][:, None, :]
        a, b = X[..., :HD // 2], X[..., HD // 2:]
        R = torch.cat([(a * c - b * s + (1 << 13)) >> 14, (b * c + a * s + (1 << 13)) >> 14], -1)
        return O.requant(R * mm, torch.tensor(sh)).clamp(-lim, lim)

    def _attend(self, l, Q, SH, rows, sl, ps, c):
        """Rows `rows` (positions ps, int64 [T]) of cache slot sl in layer l -> o int64 [T, H * 128]."""
        m = self.m
        H, HK = m.nh, c.hk[l]
        G = H // HK
        win = m.win[l]
        if c.ring[l]:
            Kt, Vv, kp = c.Kt[l][sl], c.V[l][sl], c.kpos[l][sl]
        else:
            n = int(ps.max()) + 1
            Kt, Vv, kp = c.Kt[l][sl, :, :, :n], c.V[l][sl, :, :n], c.kpos[l][sl, :n]
        n = kp.shape[0]
        hw = (getattr(m, "head_win", None) or {}).get(l)
        T = rows.shape[0]
        step = max(1, ATT_ELEMS // max(1, H * n))
        outs = []
        for t0 in range(0, T, step):
            r = rows[t0:t0 + step]; p = ps[t0:t0 + step][:, None]; Tc = r.shape[0]
            vis = (kp[None] >= 0) & (kp[None] <= p)                                       # [Tc, n]
            if win is not None:
                if hw:
                    wh = torch.tensor([hw.get(h, win)[0] for h in range(HK)])[:, None, None]
                    vis = vis[None] & ((kp[None, None] >= p[None] - (wh - 1)) | (kp[None, None] < win[1]))   # [HK, Tc, n]
                    vis = vis.repeat(1, G, 1)
                else:
                    vis = (vis & ((kp[None] >= p - (win[0] - 1)) | (kp[None] < win[1]))).repeat(G, 1)
            else:
                vis = vis.repeat(G, 1)
            qg = Q[r].reshape(Tc, HK, G, HD).permute(1, 2, 0, 3).reshape(1, HK, G * Tc, HD)
            shg = SH[r].reshape(Tc, HK, G, 1).permute(1, 2, 0, 3).reshape(1, HK, G * Tc, 1)
            s = m._scores(qg, Kt[None])
            o = m._softmax_pv(s, vis, Vv[None], n, shg)                                     # [1, HK, G Tc, 128]
            outs.append(o.view(HK, G, Tc, HD).permute(2, 0, 1, 3).reshape(Tc, H * HD))
        return torch.cat(outs) if len(outs) > 1 else outs[0]

    def _attend_batch(self, l, Q, SH, U, idx, pad, ps, c):
        """All slots of a step at once: U int64 [u] slots, idx int64 [u, T] their rows (padded), pad bool [u, T] (padding:
        sees no key, output dropped), ps int64 [u, T] positions -> o int64 [u, T, H * 128]. The same integers as _attend
        per slot (each row's sums run over its own slot's keys)."""
        m = self.m
        H, HK = m.nh, c.hk[l]
        G = H // HK
        win = m.win[l]
        u, T = idx.shape
        if c.ring[l]:
            n = c.n[l]
        else:
            n = int(ps.max()) + 1
        hw = (getattr(m, "head_win", None) or {}).get(l)
        wh = torch.tensor([hw.get(h, win)[0] for h in range(HK)])[None, :, None, None] if hw else None
        step = max(1, ATT_ELEMS // max(1, H * T * n))
        outs = []
        for a in range(0, u, step):
            sl = U[a:a + step]; b = sl.shape[0]
            Kt, Vv, kp = c.Kt[l][sl, :, :, :n], c.V[l][sl, :, :n], c.kpos[l][sl, :n]          # [b, HK, 128, n] ...
            p = torch.where(pad[a:a + step], torch.full_like(ps[a:a + step], -1), ps[a:a + step])[:, :, None]   # [b, T, 1]
            k_ = kp[:, None, :]                                                                 # [b, 1, n]
            vis = (k_ >= 0) & (k_ <= p)                                                         # [b, T, n]
            if win is not None:
                if hw:
                    vis = vis[:, None] & ((k_[:, None] >= p[:, None] - (wh - 1)) | (k_[:, None] < win[1]))   # [b, HK, T, n]
                    vis = vis.repeat(1, 1, G, 1)
                else:
                    vis = (vis & ((k_ >= p - (win[0] - 1)) | (k_ < win[1]))).repeat(1, G, 1)[:, None]
            else:
                vis = vis.repeat(1, G, 1)[:, None]
            r = idx[a:a + step].reshape(-1)
            qg = Q[r].reshape(b, T, HK, G, HD).permute(0, 2, 3, 1, 4).reshape(b, HK, G * T, HD)
            shg = SH[r].reshape(b, T, HK, G, 1).permute(0, 2, 3, 1, 4).reshape(b, HK, G * T, 1)
            o = m._softmax_pv(m._scores(qg, Kt), vis, Vv, n, shg)                               # [b, HK, G T, 128]
            outs.append(o.view(b, HK, G, T, HD).permute(0, 3, 1, 2, 4).reshape(b, T, H * HD))
        return torch.cat(outs) if len(outs) > 1 else outs[0]

    @torch.no_grad()
    def step_rows(self, tok, rslot, rpos, cache):
        """tok, rslot, rpos int64 [R] -> the final residual int64 [R, dm] (head_cdf's input). A slot's rows of one step have
        distinct positions; positions below them are in the cache already."""
        m, c = self.m, cache
        tok, rslot, rpos = (torch.as_tensor(t, dtype=I64) for t in (tok, rslot, rpos))
        R, H = tok.shape[0], m.nh
        x = m.embed(tok).view(R, m.dm)
        sl_np = rslot.numpy()
        U_np, inv_np, cnt = np.unique(sl_np, return_inverse=True, return_counts=True)
        T = int(cnt.max())
        order = np.argsort(inv_np, kind="stable")
        start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
        col = np.arange(R) - np.repeat(start, cnt)                                  # row's index within its slot
        idx_np = np.zeros((len(U_np), T), np.int64); pad_np = np.ones((len(U_np), T), bool)
        idx_np[inv_np[order], col] = order; pad_np[inv_np[order], col] = False
        U, idx, pad = torch.from_numpy(U_np.astype(np.int64)), torch.from_numpy(idx_np), torch.from_numpy(pad_np)
        ps = rpos[idx]
        sel = ~pad.reshape(-1)
        dest = idx.reshape(-1)[sel]
        for l, p in enumerate(m.layers):
            s1, s2, sa, sd = p["static"]
            X1 = m.norm8s(x, p["G1"], *p["n1"]) if s1 else m.norm8(x, p["G1"])
            qkv = p["qkv"](*X1).view(R, -1)
            hk = c.hk[l]
            q = self._qk(qkv[:, :H * HD].reshape(R, H, HD), p["Gq"], p["mq"], p["shq"], QMAX, rpos)
            k = self._qk(qkv[:, H * HD:(H + hk) * HD].reshape(R, hk, HD), p["Gk"], p["mk"], p["shk"], 127, rpos)
            v = qkv[:, (H + hk) * HD:].clamp(-127, 127).reshape(R, hk, HD)
            q, e = m.q8_rows(q)
            SH = p["SH"] - e                                                                # [R, H, 1]
            cs = c.slot_of(l, rpos)
            c.Kt[l][rslot, :, :, cs] = k.to(F32)
            c.V[l][rslot, :, cs, :] = v.to(F32)
            c.kpos[l][rslot, cs] = rpos
            ob = self._attend_batch(l, q, SH, U, idx, pad, ps, c).reshape(-1, H * HD)
            o = torch.empty(R, H * HD, dtype=I64)
            o[dest] = ob[sel]
            x = (x + p["o"](*m.site8(o << p["ev"], sa, p["sa"]))).clamp(-SAT, SAT)
            X2 = m.norm8s(x, p["G2"], *p["n2"]) if s2 else m.norm8(x, p["G2"])
            gg, u = p["gu"](*X2).chunk(2, -1)
            if m.dblock:
                y, _ = m.down_block(p["down"], m.silu_mul(gg, u))
                x = (x + y).clamp(-SAT, SAT)
            else:
                x = (x + p["down"](*m.site8(m.silu_mul(gg, u), sd, p["sd"]))).clamp(-SAT, SAT)
        return x

    # ------------------------------------------------------------ head
    def _logits(self, x):
        """iv3.IntV3M.logits over the coded columns (self._W, self._mv)."""
        m = self.m
        X8, rs, rs0 = m.norm8(x, m.Gf)
        hs = rs * m.mh
        hb = (O.bitlen(hs) - 15).clamp(min=0)
        hr, s = hs >> hb, m.shh - rs0 - hb
        out = []
        for i in range(0, X8.shape[0], 256):
            t = torch.matmul(X8[i:i + 256].to(F32), self._W).to(I64) * self._mv
            out.append(O.requant(t * hr[i:i + 256], s[i:i + 256]).clamp(-(1 << 30), 1 << 30))
        return torch.cat(out)

    @torch.no_grad()
    def head_cdf(self, Xh, key, mode=0, rows=None, dl=None):
        """metal.IV2Metal.head_cdf: Xh (step_rows' output; None: the previous call's rows), key int64 [n] (b* in mode 0,
        the token id in mode 1), rows int64 [n] (rows of Xh; None: 0 .. n - 1), dl int64 [n, 2] (n-gram mixture: packed
        draft column, -1 none, and weight L) -> int64 [n, 3] (symbol, cdf(s), cdf(s + 1))."""
        m = self.m
        if Xh is not None:
            self._lg = self._logits(Xh)
        key = torch.as_tensor(np.asarray(key), dtype=I64) if not torch.is_tensor(key) else key.to(I64).cpu()
        n = key.shape[0]
        rows = torch.arange(n) if rows is None else torch.as_tensor(np.asarray(rows) if not torch.is_tensor(rows) else rows.cpu(), dtype=I64)
        lg = self._lg[rows]
        Vc = lg.shape[1]
        pk = self._pk
        if mode == 1 and pk is not None:
            kp = pk["inv"][key.clamp(0, pk["Vid"])]
        elif mode == 1 and getattr(m, "pairs", None):
            kp = torch.where(key >= m.pbase, m.V + key - m.pbase, key)
        else:
            kp = key
        M = lg.amax(-1, keepdim=True)
        P = torch.cumsum(m.exp_cdf[(M - lg).clamp(max=17407)], -1)                         # P_j: prefix through j
        C = P[:, -1:]
        k = (O.bitlen(C) - 32).clamp(min=0)
        Cs, Bq = C >> k, (1 << 30) - 2 * Vc
        if dl is not None:
            dl = torch.as_tensor(np.asarray(dl) if not torch.is_tensor(dl) else dl.cpu(), dtype=I64).view(n, 2)
            dd = dl[:, :1]
            Lm = torch.where(dd >= 0, dl[:, 1:], torch.zeros_like(dd))
        else:
            dd = torch.full((n, 1), -1, dtype=I64); Lm = torch.zeros((n, 1), dtype=I64)
        Rm = (Bq * Lm) >> 16

        def q(Pm1, j):                                                                     # cdf(j) from P_{j-1}
            A = torch.div((Pm1 >> k) * Bq, Cs, rounding_mode="floor")
            v = A - ((A * Lm) >> 16) + 2 * j + torch.where(j > dd, Rm, torch.zeros_like(Rm))
            return torch.where(j <= 0, torch.zeros_like(v), v)

        if mode == 0:
            j = torch.arange(1, Vc + 1, dtype=I64)[None]
            s = (q(P, j) <= kp[:, None]).sum(-1)                                            # cdf(j) uses P_{j - 1}: P[:, j - 1]
        else:
            s = kp
        s1 = s[:, None]
        Pz = torch.cat([torch.zeros(n, 1, dtype=I64), P], 1)                                # Pz[:, j] = P_{j - 1}
        lo = q(Pz.gather(1, s1.clamp(0, Vc)), s1)[:, 0]
        hi = q(Pz.gather(1, (s1 + 1).clamp(0, Vc)), s1 + 1)[:, 0]
        out = torch.stack([s, lo, hi], 1)
        if pk is not None:
            if mode == 1:
                out[:, 0] = key
                out[:, 2] = torch.where(pk["ok"][key.clamp(0, pk["Vid"])], out[:, 2], out[:, 1])
            else:
                out[:, 0] = pk["cols"][s]
        elif mode == 1:
            out[:, 0] = key
        elif getattr(m, "pairs", None):
            out[:, 0] = torch.where(s >= m.V, s - m.V + m.pbase, s)
        return out

    def head_cdf_np(self, Xh, key, mode, rows, dl=None):
        return self.head_cdf(Xh, key, mode, rows, dl).numpy()
