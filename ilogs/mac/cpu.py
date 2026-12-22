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
import ctypes
import itertools
import os
import time

import numpy as np
import torch

from . import intops as O
from .iv2 import F32, HD, I64, OSH, QMAX, SAT, TQ

FUSE_AFTER_S = float(os.environ.get("ILOGS_CPU_FUSE_AFTER") or 20)   # eager step seconds before the compiled layers
ZIP_ROWS = 128          # teacher-forced rows per segment and step (the bytes do not depend on it)
ENGINE_OFF = os.environ.get("ILOGS_CPU_ENGINE", "1").strip() == "0"   # 1: a step's bookkeeping in C too (engine_step / engine_head)
ATT_ELEMS = 1 << 22     # attention score elements per chunk of rows (memory)


def _np_ptr(a):
    return a.__array_interface__["data"][0]


def total_ram_gb():
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (ValueError, OSError, AttributeError):
        return 16.0


def mem_gb():
    """KV budget: ILOGS_CPU_RAM_GB, else a quarter of the machine's RAM (at most 32 GB)."""
    return float(os.environ.get("ILOGS_CPU_RAM_GB") or min(32.0, 0.25 * total_ram_gb()))


def _physical_cores(cpus):
    """Physical cores among logical CPUs `cpus` (Linux sysfs core / package ids; None when unknown)."""
    try:
        ids = set()
        for c in cpus:
            t = f"/sys/devices/system/cpu/cpu{c}/topology/"
            ids.add((open(t + "physical_package_id").read().strip(), open(t + "core_id").read().strip()))
        return len(ids) or None
    except OSError:
        return None


def default_threads():
    """Threads for the CPU engine's GEMMs: the physical cores this process may run on (Linux: affinity and sysfs core
    ids; SMT siblings only add contention), the performance cores on a Mac (hw.perflevel0.physicalcpu); else the
    affinity count capped at os.cpu_count() // 2 on x86. None when the user chose (OMP_NUM_THREADS)."""
    if os.environ.get("OMP_NUM_THREADS"):
        return None
    import platform
    if platform.system() == "Darwin":                   # Apple silicon: every core class but efficiency cores (M5: super +
        try:                                            # performance cores, 2.1x the zip speed of the super cores alone)
            import subprocess

            def sysctl(k):
                return subprocess.run(["sysctl", "-n", k], capture_output=True, text=True, timeout=5).stdout.strip()
            n = 0
            for lv in range(int(sysctl("hw.nperflevels") or 1)):
                if lv == 0 or sysctl(f"hw.perflevel{lv}.name").lower() != "efficiency":
                    n += int(sysctl(f"hw.perflevel{lv}.physicalcpu") or 0)
            if n > 0:
                return n
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    aff = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    if aff:
        pc = _physical_cores(aff)
        if pc:
            return pc
    n = len(aff) if aff else (os.cpu_count() or 1)
    phys = os.cpu_count() or 1
    if not (platform.system() == "Darwin" and platform.machine() == "arm64"):
        phys = max(1, phys // 2)
    return max(1, min(n, phys))


def _warn(msg):
    import sys
    print(f"ilogs: {msg}", file=sys.stderr)


def _int8_cols(W):
    """int8 copy of the fp32 head W [dm, P] (int8 values), column-major: the head GEMM as torch._int_mm, the same integers
    as the fp32 matmul (|sum| <= 1024 x 127^2 < 2^24) at 2-3x its speed (Xeon 8468V: 256 rows x 155,739 columns, 58 vs
    198 ms)"""
    return W.t().to(torch.int8).t()


def kern_numa_slots(kern, t):
    from . import cpu_kern
    cpu_kern.numa_slots(kern, t)


def _cache_tensors(c):
    c.to_f32()
    return [*c.Kt, *c.V, *c.kpos]


_CC_GEN = itertools.count(1)


class CCache:
    """Per layer Kt fp32 [slots, hk, 128, n], V fp32 [slots, hk, n, 128] (int8 values; the forms the matmuls read) and kpos
    int64 [slots, n] (key position of each cache slot, -1 empty). Windowed layers: a ring of sinks + W + E - 1 slots
    (metal.RCache); global layers: n = S (slot = position).
    The "i8" form (cpu_kern.attend's layouts, a quarter of the bytes): K4 int8 [slots, hk, NS / 16, 32, 16, 4], KS int32
    [slots, hk, NS] (sum_d K), V4 int8 [slots, hk, NS / 4, 128, 4], kp8 int64 [slots, NS] (-1 past n), NS = n rounded up
    to 16. to_i8 / to_f32 convert in place (the same integers either way); one form is held at a time."""

    def __init__(self, slots, S, win, hks, E=1):
        self.S, self.E, self.hk = S, E, list(hks)
        self.ring = [w is not None and w[0] + w[1] + E - 1 < S for w in win]
        self.Wr = [w[0] + E - 1 if r else 0 for w, r in zip(win, self.ring)]
        self.n = [w[1] + wr if r else S for w, wr, r in zip(win, self.Wr, self.ring)]
        self.sinks = [w[1] if r else 0 for w, r in zip(win, self.ring)]
        self.slots = slots
        self.NS = [(n + 15) // 16 * 16 for n in self.n]
        self.Kt = self.V = self.kpos = self.K4 = self.KS = self.V4 = self.kp8 = None
        self.form = None                                # allocated in the first form asked for (to_f32 / to_i8)
        self.numa = False                               # i8 slots bound to NUMA nodes at allocation
        self.gen = next(_CC_GEN)                        # new i8 tensors -> a new number (cpu_kern.Native.step's key)

    def reset(self, slots):
        if self.form is None:
            return
        idx = torch.as_tensor(slots, dtype=I64)
        for k in (self.kpos if self.form == "f32" else self.kp8):
            k.index_fill_(0, idx, -1)

    def to_i8(self, place=None):
        """place (a fresh cache): place(t) binds the empty tensor t's slots to NUMA nodes before its pages are touched
        (cpu_kern.numa_slots); the tensors are then zeroed, as torch.zeros"""
        if self.form == "i8":
            return
        if self.form is None:
            S_ = self.slots

            def z(*shape, dtype):
                if place is None:
                    return torch.zeros(*shape, dtype=dtype)
                import math
                import mmap
                n = math.prod(shape) * torch.tensor([], dtype=dtype).element_size()
                mm = mmap.mmap(-1, max(n, 1))               # anonymous: zero pages, each faulted in on first use, on
                t = torch.frombuffer(mm, dtype=dtype, count=math.prod(shape)).view(*shape)   # the node place() bound it to
                place(t)
                return t
            self.K4 = [z(S_, h, NS // 16, 32, 16, 4, dtype=torch.int8) for NS, h in zip(self.NS, self.hk)]
            self.KS = [z(S_, h, NS, dtype=torch.int32) for NS, h in zip(self.NS, self.hk)]
            self.V4 = [z(S_, h, NS // 4, HD, 4, dtype=torch.int8) for NS, h in zip(self.NS, self.hk)]
            self.numa = place is not None
            self.kp8 = [torch.full((S_, NS), -1, dtype=I64) for NS in self.NS]
            self.form, self.gen = "i8", next(_CC_GEN)
            return
        self.K4, self.KS, self.V4, self.kp8 = [], [], [], []
        for l, (n, NS) in enumerate(zip(self.n, self.NS)):
            S_, hk = self.Kt[l].shape[:2]
            K = torch.zeros(S_, hk, NS, HD, dtype=torch.int8)
            K[:, :, :n] = self.Kt[l].permute(0, 1, 3, 2).to(torch.int8)
            self.K4.append(K.view(S_, hk, NS // 16, 16, 32, 4).permute(0, 1, 2, 4, 3, 5).contiguous())
            self.KS.append(K.sum(-1, dtype=torch.int32))
            del K
            V = torch.zeros(S_, hk, NS, HD, dtype=torch.int8)
            V[:, :, :n] = self.V[l].to(torch.int8)
            self.V4.append(V.view(S_, hk, NS // 4, 4, HD).permute(0, 1, 2, 4, 3).contiguous())
            del V
            kp = torch.full((S_, NS), -1, dtype=I64)
            kp[:, :n] = self.kpos[l]
            self.kp8.append(kp)
            self.Kt[l] = self.V[l] = None
        self.Kt = self.V = self.kpos = None
        self.form, self.gen = "i8", next(_CC_GEN)

    def to_f32(self):
        if self.form == "f32":
            return
        if self.form is None:
            S_ = self.slots
            self.Kt = [torch.zeros(S_, h, HD, n, dtype=F32) for n, h in zip(self.n, self.hk)]
            self.V = [torch.zeros(S_, h, n, HD, dtype=F32) for n, h in zip(self.n, self.hk)]
            self.kpos = [torch.full((S_, n), -1, dtype=I64) for n in self.n]
            self.form = "f32"
            return
        self.Kt, self.V, self.kpos = [], [], []
        for l, (n, NS) in enumerate(zip(self.n, self.NS)):
            S_, hk = self.K4[l].shape[:2]
            K = self.K4[l].permute(0, 1, 2, 4, 3, 5).reshape(S_, hk, NS, HD)[:, :, :n]
            self.Kt.append(K.permute(0, 1, 3, 2).to(F32).contiguous())
            self.V.append(self.V4[l].permute(0, 1, 2, 4, 3).reshape(S_, hk, NS, HD)[:, :, :n].to(F32).contiguous())
            self.kpos.append(self.kp8[l][:, :n].contiguous())
            self.K4[l] = self.V4[l] = self.KS[l] = None
        self.K4 = self.KS = self.V4 = self.kp8 = None
        self.form = "f32"

    def write(self, l, rslot, cs, rpos, k, v):
        """rows' keys k / values v int64 [R, hk, 128] (|.| <= 127) at cache slots (rslot, cs)"""
        if self.form == "f32":
            self.Kt[l][rslot, :, :, cs] = k.to(F32)
            self.V[l][rslot, :, cs, :] = v.to(F32)
            self.kpos[l][rslot, cs] = rpos
            return
        R, hk = k.shape[:2]
        self.K4[l][rslot, :, cs // 16, :, cs % 16, :] = k.to(torch.int8).view(R, hk, 32, 4)
        self.KS[l][rslot, :, cs] = k.sum(-1).to(torch.int32)
        self.V4[l][rslot, :, cs // 4, :, cs % 4] = v.to(torch.int8)
        self.kp8[l][rslot, cs] = rpos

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
    zip_slots_cap = 16          # zip rows per step <= 16 x 128 (32 slots: 600 vs 683 tok/s)
    unzip_slots_cap = 256       # unzip slots per step (KV budget permitting; 16 threads, 3 rows: 64 / 128 / 256 slots = 317 / 388 / 439 tok/s)
    draft_probe = 64            # decode_spec: a stream accepting few drafts drafts one every 64 steps (GPU engines: 8); a
    draft_crit = True                              # decode_spec: no drafts for streams that end in time without them (same bytes)
                                # CPU row costs its full compute (1 MB unzip, 16 cores: code / logs / mixed -5 to -7%)
    spec = 2                    # drafts per unzip step (128 KB x1_code, 32 threads: SPEC 1 / 2 / 3 = 1280 / 1296 / 1370 s)

    def __init__(self, m):
        assert m.dev.type == "cpu", m.dev
        assert getattr(m, "q8", None), "CPU engine: int-v3 models with int8 q"
        assert not getattr(m, "k4", False), "CPU engine: no K4 keys"
        assert m.exp_cdf.shape[0] == 17408, m.exp_cdf.shape
        self.m, self.dev, self.L = m, m.dev, m.L
        self._th = default_threads()            # None: OMP_NUM_THREADS decides
        self._threads()
        self.hks = [m.hk(l) for l in range(m.L)]
        self._wins = []                                 # per layer: window per kv head (int64 [hk]) and sinks
        for l, win in enumerate(m.win):
            hw = (getattr(m, "head_win", None) or {}).get(l)
            w = [hw.get(h, win)[0] for h in range(self.hks[l])] if hw else [win[0] if win is not None else 1 << 40] * self.hks[l]
            self._wins.append((torch.tensor(w, dtype=I64), win[1] if win is not None else 0))
        self._pk = None
        self._W8 = self._mv = None
        self._hprep = None                              # cpu_kern head_prep of the current rows (M, block sums)
        self._lg = None
        self._xh = self._hx = None                      # the head's current rows: the residuals, their int8 inputs (general path)
        self._eng = self._ex = None                     # cpu_kern engine_t; the last engine_step's output
        self._ehead = False                             # the head's current rows are in engine_t
        self._fz = None if os.environ.get("ILOGS_CPU_FUSE", "1").strip() == "0" else "untried"   # cpu_fused: compiled layers
        self._native_tried = False                      # cpu_kern (C kernels for every layer piece): tried at the first step
        self._eager_s = 0.0
        self.inexact_steps = 0
        if getattr(m, "pairs", None):
            self.set_full_pack()
        else:
            self.set_vpack(None)

    def _threads(self):
        """More threads than physical cores (SMT siblings, other processes' CPUs) only spin: cap them. OpenMP keeps the
        count per calling thread, so every entry point re-applies it (zip / unzip may run in a worker thread)."""
        if self._th is not None and torch.get_num_threads() != self._th:
            torch.set_num_threads(self._th)

    @torch.no_grad()
    def warm(self):
        """the C kernels built, checked and in use (else False): what step_rows does at the first step"""
        self._threads()
        if self._fz == "untried" and not self._native_tried:
            self._native_tried = True
            self._fz = self._try_fused(native=True) or "untried"
        return getattr(self._fz, "nat", None) is not None

    def localize(self, home):
        """the weights copied into the memory of this thread's team's socket (cpu_team), once per home (its CPUs)"""
        nat, wp = self._fz.nat, getattr(self, "_Wp", None)
        if getattr(nat, "home", None) != home:
            nat.localize()
            nat.home = home
        h = getattr(self, "_Wp_home", (None, None))
        if wp is not None and not (h[0] == home and h[1] is wp[1]):
            self._Wp = (wp[0], wp[1].clone(), wp[2].clone(), wp[3].clone(), *wp[4:])
            self._Wp_home = (home, self._Wp[1])

    # ------------------------------------------------------------ vocabulary
    def set_vpack(self, present):
        """metal.IV2Metal.set_vpack: the head and CDF over the present ids in id order (packed index i = id cols[i]); None:
        the V real tokens (a model with pairs then needs set_full_pack)."""
        m = self.m
        if present is None:
            self._pk = None
            self._W8, self._mv = _int8_cols(m.head_wt), m.head_mv
            return
        Vid = getattr(m, "Vid", m.V)
        cols = torch.from_numpy(np.flatnonzero(np.asarray(present)[:Vid]).astype(np.int64))
        P = int(cols.numel())
        inv = torch.zeros(Vid + 1, dtype=I64); inv[cols] = torch.arange(P)
        ok = torch.zeros(Vid + 1, dtype=torch.bool); ok[cols] = True
        hw, hmv = getattr(m, "hid_w8", m.head_w8), getattr(m, "hid_mv", m.head_mv)
        self._pk = dict(P=P, Np=P, cols=cols, inv=inv, ok=ok, Vid=Vid)
        self._W8 = hw.index_select(0, cols).t()                         # int8 [dm, P], column-major (_int8_cols)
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

    def _attend_batch(self, l, Q, SH, U, idx, pad, ps, c, fz=None):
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
            if int(sl[-1]) - int(sl[0]) == b - 1:                                               # consecutive slots: views
                sl = slice(int(sl[0]), int(sl[0]) + b)
            Kt, Vv, kp = c.Kt[l][sl, :, :, :n], c.V[l][sl, :, :n], c.kpos[l][sl, :n]          # [b, HK, 128, n] ...
            p = torch.where(pad[a:a + step], torch.full_like(ps[a:a + step], -1), ps[a:a + step])[:, :, None]   # [b, T, 1]
            r = idx[a:a + step].reshape(-1)
            qg = Q[r].reshape(b, T, HK, G, HD).permute(0, 2, 3, 1, 4).reshape(b, HK, G * T, HD)
            shg = SH[r].reshape(b, T, HK, G, 1).permute(0, 2, 3, 1, 4).reshape(b, HK, G * T, 1)
            if fz is not None:                                                                  # mask in the compiled soft
                prow = p[:, None, None, :, :].expand(b, 1, G, T, 1).reshape(b, 1, G * T, 1)     # row g T + t
                w = wh if hw else torch.tensor(win[0] if win is not None else 1 << 40)
                o = self._softmax_pv_fz(fz, torch.matmul(qg.to(F32), Kt), None, Vv, n, shg,
                                        (kp[:, None, None, :], prow, w, torch.tensor(win[1] if win is not None else 0)))
                outs.append(o.view(b, HK, G, T, HD).permute(0, 3, 1, 2, 4).reshape(b, T, H * HD))
                continue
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
            o = m._softmax_pv(m._scores(qg, Kt), vis, Vv, n, shg)                               # [b, HK, G T, 128]
            outs.append(o.view(b, HK, G, T, HD).permute(0, 3, 1, 2, 4).reshape(b, T, H * HD))
        return torch.cat(outs) if len(outs) > 1 else outs[0]

    def _attend_kern(self, kern, l, Q, SH, U, idxp, ps, rpos, c):
        """_attend_batch's integers from cpu_kern.attend on the i8 cache: o int64 [R, H * 128] by row"""
        from .iv2 import POLY
        m = self.m
        H, HK, R = m.nh, c.hk[l], Q.shape[0]
        NS = c.NS[l]
        NK = NS if c.ring[l] else min(NS, (int(ps.max()) + 16) // 16 * 16)
        wh, sinks = self._wins[l]
        q8, sh = Q.to(torch.int8).contiguous(), SH.reshape(R, H).contiguous()
        rp, Uc = rpos.contiguous(), U.contiguous()
        out = torch.empty(R, H * HD, dtype=I64)
        rc = kern.attend(q8.data_ptr(), sh.data_ptr(), c.K4[l].data_ptr(), c.KS[l].data_ptr(), c.V4[l].data_ptr(),
                         c.kp8[l].data_ptr(), Uc.data_ptr(), idxp.data_ptr(), rp.data_ptr(), wh.data_ptr(), sinks, H, HK,
                         NS, NK, idxp.shape[1], Uc.shape[0], *POLY, OSH, out.data_ptr(), torch.get_num_threads())
        if rc:
            raise MemoryError("cpu_kern.attend: scratch allocation failed")
        return out

    @staticmethod
    def _softmax_pv_fz(fz, sf, vis, Vv, n, SH, mask):
        """iv2.IntV2M._softmax_pv with its elementwise parts compiled (cpu_fused.soft_kp / fin; mask: soft_kp's
        (kp, prow, wh, sinks) in place of vis); the same chunks of keys (VC) in the fp32 P . V matmuls, so every fp32 sum
        is the same exact integer."""
        from .iv2 import VC
        ph, pl, l_ = fz.soft_kp(sf, *mask, SH)
        if n <= VC:                                     # P >> 6 and P & 63 rows in one matmul (each row's sums unchanged)
            R = ph.shape[-2]
            a = torch.matmul(torch.cat([ph, pl], -2), Vv)
            return fz.fin(a[..., :R, :], a[..., R:, :], l_)
        hi = lo = 0
        for k0 in range(0, n, VC):
            vc = Vv[:, :, k0:min(n, k0 + VC)]
            hi = hi + torch.matmul(ph[..., k0:k0 + VC], vc).to(I64)
            lo = lo + torch.matmul(pl[..., k0:k0 + VC], vc).to(I64)
        return fz.fin(hi, lo, l_)

    def _engine(self, c, R):
        """cpu_kern's engine_t (as a ctypes struct) for steps of R rows on cache c, or None: no native kernels, or a model
        outside its form. Rebuilt when the cache, the vocabulary, the weights' place or the capacity change."""
        fz = self._fz
        nat, kern = getattr(fz, "nat", None), getattr(fz, "kern", None)
        m = self.m
        if nat is None or ENGINE_OFF or not getattr(fz, "engine", True):
            return None
        from . import cpu_kern
        cpu_kern.pin(kern, torch.get_num_threads())
        if c.form != "i8":
            c.to_i8(None if getattr(kern, "numa", None) is None or c.slots < 2 else (lambda t: kern_numa_slots(kern, t)))
        wp = self._head_weights(kern)
        nat._scratch(R)
        nat._cache_ptrs(c, self._wins)
        E = self._eng
        if E is not None and E.key[0] == nat._ccache[0] and E.key[1] is wp and E.key[2] is nat._buf and E.key[3] is self._pk and E.key[4] is nat._Ls:
            return E
        ew, em = getattr(m, "emb_w8", None), getattr(m, "emb_m", None)
        if (getattr(m, "E", None) is None or ew is None or em is None or ew.dtype != torch.int8 or not ew.is_contiguous()
                or em.dtype != I64 or not em.is_contiguous()):
            return None
        from .iv2 import OSH, POLY
        from .iv3 import FRES
        cap, (_, Wp, Wcs, mv, Vc, VP) = nat._cap, wp
        new = lambda *s, d=I64: torch.empty(*s, dtype=d)
        lg = getattr(self, "_hlg", None)                            # kept: a fresh 40 MB buffer page-faults
        if lg is None or lg.shape[1] != VP or lg.shape[0] < min(cap, self.HEAD_ROWS):
            lg = self._hlg = new(self.HEAD_ROWS, VP, d=torch.int32)
        t = dict({k: v for k, v in nat._buf.items()}, Ew=ew, Em=em, cosT=nat.cos, sinT=nat.sin, sig=nat.sig, U=new(cap), idx=new(cap * cpu_kern.TMAX),
                 mark=torch.zeros(c.slots, dtype=I64), Gf=m.Gf.to(I64).reshape(-1).contiguous(), X8=new(cap, m.dm, d=torch.int8), hr=new(cap),
                 sh=new(cap), Wp=Wp, Wcs=Wcs, mv=mv, exp_cdf=m.exp_cdf.contiguous(), lg=lg, M=new(cap), PB=new(cap, (Vc + 255) // 256 + 1),
                 kp=new(cap), dd=new(cap), Lm=new(cap))
        if self._pk is not None:
            t.update(inv=self._pk["inv"].contiguous(), ok=self._pk["ok"].contiguous(), cols=self._pk["cols"].contiguous())
        E = cpu_kern._Engine(**{k: v.data_ptr() for k, v in t.items()}, Ls=ctypes.addressof(nat._Ls), Cs=ctypes.addressof(nat._ccache[1]),
                             nL=len(nat.L), dm=m.dm, slots=c.slots, cap=cap, Esh=-(FRES + int(m.E)), C1=POLY[0], C2=POLY[1], C3=POLY[2],
                             OSH=OSH, tmax=cpu_kern.TMAX, stamp=0, mh=int(m.mh), shh=int(m.shh), Vc=Vc, VP=VP, hrows=self.HEAD_ROWS,
                             balance=int("sme" not in str(getattr(kern, "isa", ""))), Vid=self._pk["Vid"] if self._pk is not None else 0,
                             V=m.V, pbase=m.pbase if getattr(m, "pairs", None) else -1)
        E.keep = (t, nat._Ls, nat._ccache)
        E.key = (nat._ccache[0], wp, nat._buf, self._pk, nat._Ls)
        self._eng, self._ehead = E, False
        return E

    def _engine_step(self, tok, rslot, rpos, cache):
        """step_rows by cpu_kern.engine_step (int64 numpy in, tensor out), or None: the general path"""
        E = self._engine(cache, tok.shape[0])
        if E is None:
            return None
        x = torch.empty(tok.shape[0], self.m.dm, dtype=I64)
        rc = self._fz.kern.engine_step(ctypes.addressof(E), tok.shape[0], _np_ptr(tok), _np_ptr(rslot), _np_ptr(rpos), x.data_ptr(),
                                       torch.get_num_threads())
        if rc < 0:
            raise RuntimeError("cpu_kern.engine_step failed")
        self._ex = x if rc == 0 else None                           # engine_head may take this step's rows
        return self._ex

    def _engine_head(self, Xh, key, mode, rows, dl):
        """head_cdf_np by cpu_kern.engine_head for the rows of the last _engine_step, or None: the general path"""
        E, n = self._eng, key.shape[0]
        ok = (self._ehead if Xh is None else Xh is self._ex) and n <= E.cap and E.key[3] is self._pk and E.key[1][0] is self._W8
        self._ehead = False
        if not ok:
            return None
        R = self._ex.shape[0]
        if Xh is not None:                                          # what a general call on these rows starts from
            self._xh, self._hx, self._lg, self._hprep = Xh, None, None, None
        out = np.empty((n, 3), np.int64)
        rc = self._fz.kern.engine_head(ctypes.addressof(E), None if Xh is None else Xh.data_ptr(), R, n, _np_ptr(key), int(mode),
                                       _np_ptr(rows), None if dl is None else _np_ptr(dl), _np_ptr(out), torch.get_num_threads())
        self._ehead = rc == 0
        if rc:
            raise MemoryError("cpu_kern.engine_head failed")
        return out

    @torch.no_grad()
    def step_rows_np(self, tok, rslot, rpos, cache):
        """step_rows on contiguous int64 numpy arrays"""
        self._threads()
        if getattr(self._fz, "nat", None) is not None:
            x = self._engine_step(tok, rslot, rpos, cache)
            if x is not None:
                return x
        return self.step_rows(torch.from_numpy(tok), torch.from_numpy(rslot), torch.from_numpy(rpos), cache)

    @torch.no_grad()
    def step_rows(self, tok, rslot, rpos, cache):
        """tok, rslot, rpos int64 [R] -> the final residual int64 [R, dm] (head_cdf's input). A slot's rows of one step have
        distinct positions; positions below them are in the cache already.
        The layers' elementwise chains run compiled (cpu_fused) when that works: before the first step both ways run on a
        check batch and the compiled path is kept only if every integer is the same; a later error falls back (a step
        rewrites the same cache entries, so a rerun is exact)."""
        self._threads()
        tok, rslot, rpos = (torch.as_tensor(t, dtype=I64) for t in (tok, rslot, rpos))
        if getattr(self._fz, "nat", None) is not None:
            x = self._engine_step(*(t.contiguous().numpy() for t in (tok, rslot, rpos)), cache)
            if x is not None:
                return x
        if self._fz == "untried" and not self._native_tried:  # the C kernels need no compile: try them at once
            self._native_tried = True
            self._fz = self._try_fused(native=True) or "untried"
        if self._fz == "untried":
            if self._eager_s < FUSE_AFTER_S:            # short jobs never pay the one-time compile (minutes, then cached)
                t0 = time.perf_counter()
                x = self._step_rows(tok, rslot, rpos, cache, None)
                self._eager_s += time.perf_counter() - t0
                return x
            self._fz = self._try_fused()
        if self._fz is not None:
            from .cpu_fused import Inexact
            try:
                return self._step_rows(tok, rslot, rpos, cache, self._fz)
            except Inexact:
                self.inexact_steps += 1                 # an isqrt guess missed: this step on the eager ops
            except Exception as e:  # noqa: BLE001
                _warn(f"compiled CPU layers failed ({type(e).__name__}); using the eager ops")
                self._fz = None
        return self._step_rows(tok, rslot, rpos, cache, None)

    def _try_fused(self, native=False):
        """cpu_fused.Fused if it compiles here and gives the eager ops' integers on a check batch (2 slots x 9 rows from
        position 0 on fresh caches: every layer, the cache writes, the attention and the head in both modes), else None."""
        try:
            from . import cpu_fused, cpu_kern
            fz = cpu_fused.Fused(self.m)
            fz.kern = None if os.environ.get("ILOGS_CPU_KERN", "1").strip() == "0" else cpu_kern.load()
            fz.nat = None
            if fz.kern is not None:
                try:
                    fz.nat = cpu_kern.Native(self.m, fz.kern)
                except NotImplementedError:
                    pass
                cpu_kern.pin(fz.kern, torch.get_num_threads())  # before the eager check: torch's team unpinned ran its 18 rows
                                                                # in 13.6 s instead of 0.08 s (Xeon 8468V, 16 threads)
            if native and fz.nat is None:               # not every piece native: the compiled path later (FUSE_AFTER_S)
                return None
            if fz.kern is not None and not fz.kern.openmp and torch.get_num_threads() > 1:
                _warn(f"CPU kernels built without OpenMP (one thread): {' | '.join(fz.kern.errors)[:300]}")
            g = torch.Generator().manual_seed(1)
            tok = torch.randint(0, self.m.V, (18,), generator=g)
            rslot, rpos = torch.arange(2).repeat_interleave(9), torch.arange(9).repeat(2)
            key1 = torch.roll(tok, -1)
            dl = torch.stack([torch.randint(-1, 400, (18,), generator=g), torch.randint(0, 50000, (18,), generator=g)], 1)
            bs = torch.randint(0, 1 << 30, (18,), generator=g)
            def run(f):
                c = self.new_rcache(2, 16, 9)
                x = self._step_rows(tok, rslot, rpos, c, f)
                self._fz = f
                try:
                    return [x, *_cache_tensors(c), self.head_cdf(x, key1, 1, dl=dl), self.head_cdf(None, bs, 0, dl=dl),
                            self.head_cdf(None, bs, 0)]
                finally:
                    self._fz = None
            def run_engine(f):                          # the same through engine_step / engine_head
                c = self.new_rcache(2, 16, 9)
                self._fz = f
                try:
                    x = self._engine_step(tok.numpy(), rslot.numpy(), rpos.numpy(), c)
                    if x is None:
                        return None
                    one = [x.clone(), self.head_cdf(x, key1, 1, dl=dl), self.head_cdf(None, bs, 0, dl=dl), self.head_cdf(None, bs, 0)]
                    return [one[0], *_cache_tensors(c), *one[1:]] if self._ehead else None
                finally:
                    self._fz = self._eng = self._ex = None
                    self._ehead = False
            ref = run(None)
            while True:
                if all(torch.equal(a, b) for a, b in zip(ref, run(fz))):
                    if fz.nat is not None:
                        got = run_engine(fz)
                        fz.engine = got is not None and all(torch.equal(a, b) for a, b in zip(ref, got))
                        if got is not None and not fz.engine:
                            _warn("CPU engine_step differs from the eager ops; not used")
                    return fz
                if fz.kern is None or native:
                    break
                _warn(f"CPU kernels ({fz.kern.isa}) differ from the eager ops; using the compiled torch ops")
                fz.kern = fz.nat = None
            if native:
                _warn(f"CPU kernels ({fz.kern.isa if fz.kern is not None else '?'}) differ from the eager ops; not used")
                return None
            _warn("compiled CPU layers differ from the eager ops; using the eager ops")
        except Exception as e:  # noqa: BLE001 (no C++ compiler, torch.compile unsupported, ...): the eager ops
            _warn(f"compiled CPU layers unavailable ({type(e).__name__}: {str(e)[:200]}); using the eager ops")
        return None

    def _step_rows(self, tok, rslot, rpos, cache, fz):
        m, c = self.m, cache
        R, H = tok.shape[0], m.nh
        kern = getattr(fz, "kern", None)
        ew, em = getattr(m, "emb_w8", None), getattr(m, "emb_m", None)
        if (kern is not None and getattr(m, "E", None) is not None and ew is not None and em is not None
                and ew.dtype == torch.int8 and ew.is_contiguous() and em.dtype == I64 and em.is_contiguous()):
            from .iv3 import FRES                       # iv3.embed in one pass (cpu_kern.embed_rows)
            t = tok.contiguous()
            x = torch.empty(R, m.dm, dtype=I64)
            kern.embed_rows(t.data_ptr(), R, ew.data_ptr(), em.data_ptr(), m.dm, -(FRES + int(m.E)), x.data_ptr(),
                            torch.get_num_threads())
        else:
            x = m.embed(tok).view(R, m.dm)
        sl_np = rslot.numpy()
        kern = getattr(fz, "kern", None)
        nat = getattr(fz, "nat", None)
        if nat is not None:                             # every layer in one call (writes the cache too)
            st = np.flatnonzero(np.diff(sl_np)) + 1     # decode_spec's rows: each slot's rows consecutive, once
            st = np.concatenate([[0], st])
            Ug = sl_np[st]
            if len(np.unique(Ug)) == len(Ug):
                cnt = np.diff(np.append(st, R))
                j = np.arange(int(cnt.max()))
                idx_np = st[:, None] + j
                idx_np[j[None, :] >= cnt[:, None]] = -1
                nm = getattr(kern, "numa", None)
                c.to_i8(None if nm is None or c.slots < 2 else (lambda t: kern_numa_slots(kern, t)))
                return nat.step(x, rpos.contiguous(), rslot.contiguous(), torch.from_numpy(Ug.astype(np.int64)),
                                torch.from_numpy(idx_np), c, self._wins)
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
        if kern is not None:
            nm = getattr(kern, "numa", None)
            c.to_i8(None if nm is None or c.slots < 2 else (lambda t: kern_numa_slots(kern, t)))
            idxp = torch.where(pad, torch.full_like(idx, -1), idx).contiguous()
        else:
            c.to_f32()
        if nat is not None:                             # every layer in one call (writes the cache too)
            return nat.step(x, rpos.contiguous(), rslot.contiguous(), U.contiguous(), idxp, c, self._wins)
        for l, p in enumerate(m.layers):
            s1, s2, sa, sd = p["static"]
            if nat is not None:                         # writes the cache too
                q, SH = nat.pre(l, x, rpos, rslot, c)
                o = self._attend_kern(kern, l, q, SH, U, idxp, ps, rpos, c)
                x = nat.post(l, x, o)
                continue
            if fz is not None:
                q, SH, k, v = fz.pre(l, x, rpos)
            else:
                X1 = m.norm8s(x, p["G1"], *p["n1"]) if s1 else m.norm8(x, p["G1"])
                qkv = p["qkv"](*X1).view(R, -1)
                hk = c.hk[l]
                q = self._qk(qkv[:, :H * HD].reshape(R, H, HD), p["Gq"], p["mq"], p["shq"], QMAX, rpos)
                k = self._qk(qkv[:, H * HD:(H + hk) * HD].reshape(R, hk, HD), p["Gk"], p["mk"], p["shk"], 127, rpos)
                v = qkv[:, (H + hk) * HD:].clamp(-127, 127).reshape(R, hk, HD)
                q, e = m.q8_rows(q)
                SH = p["SH"] - e                                                            # [R, H, 1]
            cs = c.slot_of(l, rpos)
            c.write(l, rslot, cs, rpos, k, v)
            if kern is not None:
                o = self._attend_kern(kern, l, q, SH, U, idxp, ps, rpos, c)
            else:
                ob = self._attend_batch(l, q, SH, U, idx, pad, ps, c, fz).reshape(-1, H * HD)
                o = torch.empty(R, H * HD, dtype=I64)
                o[dest] = ob[sel]
            if fz is not None:
                x = fz.post(l, x, o)
                continue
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
    def _head_in_kern(self, kern, x):
        """_head_in by cpu_kern.head_in: X8 int8 [n, dm], hr, sh int64 [n, 1]"""
        m = self.m
        x = x.contiguous()
        n = x.shape[0]
        if getattr(self, "_Gf", None) is None:
            self._Gf = m.Gf.to(I64).reshape(-1).contiguous()
        X8 = torch.empty(n, m.dm, dtype=torch.int8)
        hr, sh = torch.empty(n, 1, dtype=I64), torch.empty(n, 1, dtype=I64)
        kern.head_in(x.data_ptr(), n, m.dm, self._Gf.data_ptr(), int(m.mh), int(m.shh), X8.data_ptr(), hr.data_ptr(),
                     sh.data_ptr(), torch.get_num_threads())
        return X8, hr, sh

    def _head_in(self, x):
        """the head's inputs: int8 rows X8, multiplier hr and shift s per row"""
        m = self.m
        X8, rs, rs0 = m.norm8(x, m.Gf)
        hs = rs * m.mh
        hb = (O.bitlen(hs) - 15).clamp(min=0)
        return X8.to(torch.int8), hs >> hb, m.shh - rs0 - hb

    def _logits(self, x):
        """iv3.IntV3M.logits over the coded columns (self._W8, self._mv)."""
        m = self.m
        X8, hr, s = self._head_in(x)
        fz = self._fz if not isinstance(self._fz, str) else None
        out = []
        for i in range(0, X8.shape[0], 256):
            tf = torch._int_mm(X8[i:i + 256], self._W8)
            if fz is not None:
                out.append(fz.logits_post(tf, self._mv, hr[i:i + 256], s[i:i + 256]))
                continue
            t = tf.to(I64) * self._mv
            out.append(O.requant(t * hr[i:i + 256], s[i:i + 256]).clamp(-(1 << 30), 1 << 30))
        return torch.cat(out)

    @torch.no_grad()
    def head_cdf(self, Xh, key, mode=0, rows=None, dl=None):
        """metal.IV2Metal.head_cdf: Xh (step_rows' output; None: the previous call's rows), key int64 [n] (b* in mode 0,
        the token id in mode 1), rows int64 [n] (rows of Xh; None: 0 .. n - 1), dl int64 [n, 2] (n-gram mixture: packed
        draft column, -1 none, and weight L) -> int64 [n, 3] (symbol, cdf(s), cdf(s + 1))."""
        m = self.m
        self._threads()
        if self._ehead if Xh is None else (Xh is self._ex and getattr(self._fz, "nat", None) is not None):
            f = lambda v: v if v is None or isinstance(v, np.ndarray) else torch.as_tensor(v).to(I64).cpu().contiguous().numpy()
            return torch.from_numpy(self.head_cdf_np(Xh, f(key), mode, f(rows), f(dl)))
        fz = self._fz if not isinstance(self._fz, str) else None
        if Xh is None and self._hx is None and self._lg is None:    # engine_head had these rows
            Xh = self._xh
        if Xh is not None:
            self._xh, self._ex = Xh, None
            if fz is not None:                          # rows' logits only per call, never stored (cpu_fused.head_tf)
                kern = getattr(fz, "kern", None)
                self._hx = self._head_in_kern(kern, Xh) if kern is not None else self._head_in(Xh)
                self._lg, self._hprep = None, None
            else:
                self._lg = self._logits(Xh)
        key = torch.as_tensor(np.asarray(key), dtype=I64) if not torch.is_tensor(key) else key.to(I64).cpu()
        n = key.shape[0]
        rows = torch.arange(n) if rows is None else torch.as_tensor(np.asarray(rows) if not torch.is_tensor(rows) else rows.cpu(), dtype=I64)
        pk = self._pk
        if mode == 1 and pk is not None:
            kp = pk["inv"][key.clamp(0, pk["Vid"])]
        elif mode == 1 and getattr(m, "pairs", None):
            kp = torch.where(key >= m.pbase, m.V + key - m.pbase, key)
        else:
            kp = key
        if dl is not None:
            dl = torch.as_tensor(np.asarray(dl) if not torch.is_tensor(dl) else dl.cpu(), dtype=I64).view(n, 2)
        if fz is not None and self._lg is None:
            dd = dl[:, :1] if dl is not None else torch.full((n, 1), -1, dtype=I64)
            Lm = torch.where(dd >= 0, dl[:, 1:], torch.zeros_like(dd)) if dl is not None else torch.zeros((n, 1), dtype=I64)
            X8, hr, sh = self._hx
            try:
                if getattr(fz, "kern", None) is not None:
                    return self._head_ids(self._head_kern(fz.kern, X8, hr, sh, rows, kp, dd, Lm, int(mode)), key, mode, pk)
                out = torch.cat([fz.head_tf(torch._int_mm(X8[rows[i:i + 256]], self._W8), self._mv, hr[rows[i:i + 256]],
                                            sh[rows[i:i + 256]], kp[i:i + 256], dd[i:i + 256], Lm[i:i + 256], m.exp_cdf, int(mode))
                                 for i in range(0, n, 256)])
                return self._head_ids(out, key, mode, pk)
            except Exception as e:  # noqa: BLE001
                _warn(f"compiled CPU head failed ({type(e).__name__}); using the eager ops")
                self._fz = None
        if self._lg is None:
            self._lg = self._logits(self._xh)
        lg = self._lg[rows]
        Vc = lg.shape[1]
        M = lg.amax(-1, keepdim=True)
        P = torch.cumsum(m.exp_cdf[(M - lg).clamp(max=17407)], -1)                         # P_j: prefix through j
        C = P[:, -1:]
        k = (O.bitlen(C) - 32).clamp(min=0)
        Cs, Bq = C >> k, (1 << 30) - 2 * Vc
        if dl is not None:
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
        return self._head_ids(torch.stack([s, lo, hi], 1), key, mode, pk)

    HEAD_ROWS = 64          # rows per cpu_kern.head_prep call (its int32 logits scratch: 64 x Vc x 4 bytes)

    def _head_weights(self, kern):
        """(W8, packed [VP / 32, 1024 / kg, 32, kg], column sums, mv, Vc, VP) of the current vocabulary"""
        W = self._W8                                                    # int8 [1024, Vc] (column-major)
        if getattr(self, "_Wp", None) is None or self._Wp[0] is not W:
            Vc = W.shape[1]
            VP = (Vc + 31) // 32 * 32
            Wz = torch.zeros(VP, W.shape[0], dtype=torch.int8)
            Wz[:Vc] = W.t()
            kg = int(getattr(kern, "kg", 4))                     # k per packed group (cpu_kern.kern_kg)
            Wp = Wz.view(VP // 32, 32, 1024 // kg, kg).permute(0, 2, 1, 3).contiguous()
            self._Wp = (W, Wp, Wz.sum(1, dtype=torch.int32), self._mv.reshape(-1).contiguous(), Vc, VP)
        return self._Wp

    def _head_kern(self, kern, X8, hr, sh, rows, kp, dd, Lm, mode):
        """head_cdf's (s, cdf(s), cdf(s + 1)) from cpu_kern (the integers of cpu_fused.head_tf / head_math): head_prep
        once per step's rows (the head weights stream once), then head_query for each call's rows"""
        W = self._W8
        _, Wp, Wcs, mv, Vc, VP = self._head_weights(kern)
        nt = torch.get_num_threads()
        ec = self.m.exp_cdf.contiguous()
        if self._hprep is None or self._hprep[5] is not W:             # every row of the step, once
            X, h, s_ = X8.contiguous(), hr.reshape(-1).contiguous(), sh.reshape(-1).contiguous()
            n, B = X.shape[0], self.HEAD_ROWS
            nbk = (Vc + 255) // 256
            M = torch.empty(n, dtype=I64)
            PB = torch.empty(n, nbk + 1, dtype=I64)
            lg = getattr(self, "_hlg", None)                            # kept: a fresh 40 MB buffer page-faults each step
            if lg is None or lg.shape[1] != VP or lg.shape[0] < min(n, B):
                lg = self._hlg = torch.empty(B, VP, dtype=torch.int32)
            if "sme" not in str(getattr(kern, "isa", "")):           # equal passes of at most HEAD_ROWS (66 rows: 33 + 33, not
                B = -(-n // -(-n // B))                               # 64 + 2; 1 MB unzip, 16 cores: head -20%); SME: 32-row groups
            for i in range(0, n, B):
                rc = kern.head_prep(X[i:].data_ptr(), min(B, n - i), Wp.data_ptr(), Wcs.data_ptr(), Vc, VP, mv.data_ptr(),
                                    h[i:].data_ptr(), s_[i:].data_ptr(), ec.data_ptr(), lg.data_ptr(), M[i:].data_ptr(),
                                    PB[i:].data_ptr(), nt)
                if rc:
                    raise MemoryError("cpu_kern.head_prep failed")
            self._hprep = (X, h, s_, M, PB, W)
        X, h, s_, M, PB, _ = self._hprep
        n = kp.shape[0]
        if isinstance(kp, np.ndarray):                  # head_cdf_np: numpy in and out
            rows, kp = np.ascontiguousarray(rows, np.int64), np.ascontiguousarray(kp, np.int64)
            dd, Lm = np.ascontiguousarray(dd, np.int64).reshape(-1), np.ascontiguousarray(Lm, np.int64).reshape(-1)
            out = np.empty((n, 3), np.int64)
            rc = kern.head_query(X.data_ptr(), n, rows.ctypes.data, Wp.data_ptr(), Wcs.data_ptr(), Vc, VP, mv.data_ptr(),
                                 h.data_ptr(), s_.data_ptr(), ec.data_ptr(), M.data_ptr(), PB.data_ptr(), mode,
                                 kp.ctypes.data, dd.ctypes.data, Lm.ctypes.data, out.ctypes.data, nt)
            if rc:
                raise MemoryError("cpu_kern.head_query failed")
            return out
        rows, kp = rows.to(I64).contiguous(), kp.reshape(-1).contiguous()
        dd, Lm = dd.reshape(-1).contiguous(), Lm.reshape(-1).contiguous()
        out = torch.empty(n, 3, dtype=I64)
        rc = kern.head_query(X.data_ptr(), n, rows.data_ptr(), Wp.data_ptr(), Wcs.data_ptr(), Vc, VP, mv.data_ptr(),
                             h.data_ptr(), s_.data_ptr(), ec.data_ptr(), M.data_ptr(), PB.data_ptr(), mode, kp.data_ptr(),
                             dd.data_ptr(), Lm.data_ptr(), out.data_ptr(), nt)
        if rc:
            raise MemoryError("cpu_kern.head_query failed")
        return out

    def _head_ids(self, out, key, mode, pk):
        """(packed column, lo, hi) -> (token id, lo, hi)"""
        m, s = self.m, out[:, 0]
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
        """head_cdf on numpy key / rows / dl -> numpy [n, 3]; with the C kernels the plumbing runs in numpy (the torch ops'
        per-call overhead was ~0.3 ms a call, 2 calls a decode step); the same integers"""
        fz = self._fz if not isinstance(self._fz, str) else None
        kern = getattr(fz, "kern", None) if fz is not None else None
        if kern is None or (Xh is None and self._lg is not None):
            return self.head_cdf(Xh, key, mode, rows, dl).numpy()
        self._threads()
        m = self.m
        try:
            key = np.ascontiguousarray(key, dtype=np.int64)
            n = key.shape[0]
            rows = np.arange(n, dtype=np.int64) if rows is None else np.ascontiguousarray(rows, dtype=np.int64)
            if dl is not None:
                dl = np.ascontiguousarray(dl, dtype=np.int64).reshape(n, 2)
            out = self._engine_head(Xh, key, mode, rows, dl)
            if out is not None:
                return out
            if Xh is None and self._hx is None:         # engine_head had these rows
                Xh = self._xh
            if Xh is not None:
                self._xh = Xh
                self._hx = self._head_in_kern(kern, Xh)
                self._lg, self._hprep = None, None
            pk = self._pk
            if pk is not None:
                pn = getattr(self, "_pknp", None)
                if pn is None or pn[0] is not pk:
                    pn = self._pknp = (pk, pk["inv"].numpy(), pk["ok"].numpy(), pk["cols"].numpy())
                _, inv, ok, cols = pn
                kc = np.clip(key, 0, pk["Vid"])
            if mode == 1 and pk is not None:
                kp = inv[kc]
            elif mode == 1 and getattr(m, "pairs", None):
                kp = np.where(key >= m.pbase, m.V + key - m.pbase, key)
            else:
                kp = key
            if dl is not None:
                dd = np.ascontiguousarray(dl[:, 0])
                Lm = np.where(dd >= 0, dl[:, 1], 0)
            else:
                dd, Lm = np.full(n, -1, np.int64), np.zeros(n, np.int64)
            X8, hr, sh = self._hx
            out = self._head_kern(kern, X8, hr, sh, rows, kp, dd, Lm, int(mode))
            if pk is not None:                          # _head_ids
                if mode == 1:
                    out[:, 0] = key
                    out[:, 2] = np.where(ok[kc], out[:, 2], out[:, 1])
                else:
                    out[:, 0] = cols[out[:, 0]]
            elif mode == 1:
                out[:, 0] = key
            elif getattr(m, "pairs", None):
                s_ = out[:, 0]
                out[:, 0] = np.where(s_ >= m.V, s_ - m.V + m.pbase, s_)
            return out
        except Exception as e:  # noqa: BLE001
            _warn(f"compiled CPU head failed ({type(e).__name__}); using the eager ops")
            self._fz = None
            return self.head_cdf(Xh if Xh is not None else None, key, mode, rows, dl).numpy()
