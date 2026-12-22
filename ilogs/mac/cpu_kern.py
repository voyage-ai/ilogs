"""Build and load cpu_kern.c (the CPU engine's C kernels) for this machine at first use.

The library is compiled with -O3 for the host CPU (-march=native / -mcpu=native: AVX-512 VNNI or ARM dot products when
present) and OpenMP, and cached under ILOGS_HOME (default ~/.cache/ilogs) by a hash of the source, the flags and the
CPU, so a shared home directory never loads a library built for another CPU. On Linux it links libgomp by soname and so
shares torch's OpenMP runtime; on macOS it links the libomp torch ships. load() returns None when no C compiler works;
the caller then keeps the torch ops. Every kernel gives the same integers as the torch ops it replaces (cpu.py checks
this on a check batch before use)."""
import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent / "cpu_kern.c"
_LIB = None


def _cpu_id():
    if sys.platform == "darwin":
        try:
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout
        except OSError:
            return platform.machine()
    try:
        with open("/proc/cpuinfo") as f:
            info = f.read()
        return "".join(ln for ln in info.splitlines() if ln.startswith(("model name", "flags", "Features", "CPU part")))[:20000]
    except OSError:
        return platform.machine()


def _compilers():
    cc = os.environ.get("CC")
    return [c for c in ([cc] if cc else []) + ["cc", "gcc", "clang"] if c and shutil.which(c)]


def _flag_sets():
    """(flags, openmp) to try, best first"""
    base = ["-O3", "-std=gnu11", "-fPIC", "-shared", "-fno-strict-aliasing", "-Werror=implicit-function-declaration", "-lm"]
    base += os.environ.get("ILOGS_CPU_KERN_CFLAGS", "").split()   # research: extra -D options (the build cache keys on them)
    if sys.platform == "darwin":
        import torch
        lib = Path(torch.__file__).resolve().parent / "lib"
        omp = ["-Xclang", "-fopenmp", f"-L{lib}", "-lomp", f"-Wl,-rpath,{lib}"] if (lib / "libomp.dylib").exists() else []
        arch = ["-mcpu=native"]
        return [(base + arch + omp, bool(omp)), (base + arch + omp + ["-DKERN_SME_OFF"], bool(omp)),   # (no arm_sme.h: no SME)
                (base + arch, False), (base, False)]
    arch = ["-march=native"]
    if platform.machine().lower() in ("x86_64", "amd64"):
        arch.append("-mprefer-vector-width=512")        # gcc's default for AVX-512 cores is 256-bit loops (5% slower here)
    return [(base + arch + ["-fopenmp"], True), (base + arch, False), (base, False)]


def _out_dir():
    d = Path(os.environ.get("ILOGS_HOME") or Path.home() / ".cache" / "ilogs") / "cpu_kern"
    d.mkdir(parents=True, exist_ok=True)
    return d


def load():
    """the kernels as a ctypes library (attrs isa, openmp), or None"""
    global _LIB
    if _LIB is not None:
        return _LIB or None
    import torch  # noqa: F401  (torch's OpenMP runtime first, so the kernels share it)
    src = SRC.read_bytes()
    err = []
    for cc in _compilers():
        for flags, omp in _flag_sets():
            key = hashlib.sha256(src + repr((cc, flags)).encode() + _cpu_id().encode()).hexdigest()[:16]
            try:
                out = _out_dir() / f"cpu_kern_{key}.so"
                if not out.exists():
                    tmp = out.with_suffix(f".so.{os.getpid()}.tmp")
                    r = subprocess.run([cc, *flags, str(SRC), "-o", str(tmp)], capture_output=True, text=True)
                    if r.returncode:
                        err.append(f"{cc} {' '.join(flags)}: {r.stderr.strip()[-300:]}")
                        continue
                    tmp.replace(out)
                lib = ctypes.CDLL(str(out))
            except OSError as e:
                err.append(f"{cc}: {e}")
                continue
            P, I = ctypes.c_void_p, ctypes.c_int64
            lib.attend.restype = ctypes.c_int
            lib.attend.argtypes = [P] * 10 + [I] * 11 + [P, I]
            lib.head_prep.restype = lib.head_query.restype = ctypes.c_int
            lib.head_prep.argtypes = [P, I, P, P, I, I, P, P, P, P, P, P, P, I]
            lib.head_query.argtypes = [P, I, P, P, P, I, I, P, P, P, P, P, P, I, P, P, P, P, I]
            lib.layer_pre.restype = lib.layer_post.restype = ctypes.c_int
            lib.layer_pre.argtypes = [P, I] + [P] * 10 + [P, I, I, I, I] + [P, P, P, I]
            lib.layer_post.argtypes = [P, I] + [P] * 12 + [I]
            lib.step_native.restype = ctypes.c_int
            lib.step_native.argtypes = [P, P, I, I, P, P, P, P, P, P, I, I, I, P, P, P, I, I, I, I] + [P] * 13 + [I]
            lib.head_in.restype = ctypes.c_int
            lib.head_in.argtypes = [P, I, I, P, I, I, P, P, P, I]
            lib.kern_pin.restype = ctypes.c_int
            lib.kern_pin.argtypes = [P, I]
            lib.kern_numa_set.restype = None
            lib.kern_numa_set.argtypes = [I, I]
            lib.kern_numa_bind.restype = ctypes.c_int
            lib.kern_numa_bind.argtypes = [P, I, I]
            lib.kern_isa.restype = ctypes.c_char_p
            lib.embed_rows.restype = ctypes.c_int
            lib.bstar_rows.restype = None
            lib.bstar_rows.argtypes = [P, I, P]
            lib.embed_rows.argtypes = [P, I, P, P, I, I, P, I]
            lib.isa, lib.openmp, lib.path, lib.errors = lib.kern_isa().decode(), omp, str(out), err
            lib.kern_kg.restype = ctypes.c_int
            lib.kern_wprep.restype = None
            lib.kern_wprep.argtypes = [P, I, I, I, I, P, P, P]
            lib.kg = int(lib.kern_kg())
            lib.engine_step.restype = lib.engine_head.restype = ctypes.c_int
            lib.engine_step.argtypes = [P, I, P, P, P, P, I]
            lib.engine_head.argtypes = [P, P, I, I, P, I, P, P, P, I]
            _LIB = lib
            return lib
    _LIB = False
    load.errors = err
    return None


_PTRS = "G1 Wqkv CSqkv mqkv shqkv Gq Gk ev Wo CSo mo sho G2 Wgu CSgu mgu shgu Wd CSd md shd mgu32 sigp".split()


_ENG = ("Ls Cs nL dm slots cap Ew Em Esh cosT sinT sig C1 C2 C3 OSH q8 SH o Xs qkv A x1 X2 h d8 e rw h64 x2 U idx mark tmax stamp "
        "Gf mh shh X8 hr sh Wp Wcs mv exp_cdf Vc VP hrows balance lg M PB inv ok cols Vid V pbase kp dd Lm").split()
_ENG_I = set("nL dm slots cap Esh C1 C2 C3 OSH tmax stamp mh shh Vc VP hrows balance Vid V pbase".split())
TMAX = 256                                              # rows a slot engine_step takes (more: the general path)


def pin_cpus(n):
    """the first n of one logical CPU per physical core of this process's affinity (Linux sysfs ids), else None"""
    if not hasattr(os, "sched_getaffinity"):
        return None
    cores = {}
    try:
        for c in sorted(os.sched_getaffinity(0)):
            t = f"/sys/devices/system/cpu/cpu{c}/topology/"
            with open(t + "physical_package_id") as f, open(t + "core_id") as g:
                cores.setdefault((f.read().strip(), g.read().strip()), c)
    except OSError:
        return None
    cpus = sorted(cores.values())
    return cpus[:n] if n > 0 and len(cpus) >= n else None


def pin(lib, n):
    """pin the kernels' OpenMP team of n threads one per physical core (kern_pin), once per team size"""
    if getattr(lib, "pinned", None) == n or os.environ.get("ILOGS_CPU_PIN", "1").strip() == "0":
        return
    lib.pinned = n
    cpus = pin_cpus(n)
    lib.numa = None
    if cpus is not None:
        lib.kern_pin((ctypes.c_int64 * n)(*cpus), n)
        nodes = cpu_nodes(cpus)
        if nodes is not None and len(set(nodes)) == 2 and nodes == sorted(nodes) and os.environ.get("ILOGS_CPU_NUMA", "1").strip() != "0":
            lib.numa = (nodes.count(nodes[0]), nodes[0], nodes[-1])   # (threads on the first node, first node, second node)


def cpu_nodes(cpus):
    """the NUMA node of each logical CPU (Linux sysfs), else None"""
    out = []
    for c in cpus:
        try:
            nd = [d for d in os.listdir(f"/sys/devices/system/cpu/cpu{c}") if d.startswith("node") and d[4:].isdigit()]
        except OSError:
            return None
        if len(nd) != 1:
            return None
        out.append(int(nd[0][4:]))
    return out


def numa_place(lib, c):
    """two NUMA nodes (lib.numa from pin): the i8 cache c's slots [0, S / 2) on the first node and the rest on the second
    (decode.decode_spec hands out slots alternating between the halves), so each node's threads (attend_b) read their own
    node's slots"""
    nm = getattr(lib, "numa", None)
    if nm is None or not c.K4:
        lib.kern_numa_set(0, 0)
        return
    if not getattr(c, "numa", False):                   # placed at allocation (cpu.CCache.to_i8), else moved now
        for l in range(len(c.K4)):
            for t in (c.K4[l], c.KS[l], c.V4[l]):
                numa_slots(lib, t)
    lib.kern_numa_set(nm[0], c.K4[0].shape[0] // 2)


def numa_slots(lib, t):
    """bind tensor t's first half of slots (dim 0) to the first NUMA node and the rest to the second (lib.numa from pin)"""
    _, a, b = lib.numa
    bs, sb = t.stride(0) * t.element_size(), t.shape[0] // 2
    lib.kern_numa_bind(t.data_ptr(), sb * bs, a)
    lib.kern_numa_bind(t.data_ptr() + sb * bs, (t.shape[0] - sb) * bs, b)


class _Engine(ctypes.Structure):
    """cpu_kern.c engine_t (same field order)"""
    _fields_ = [(n, ctypes.c_int64 if n in _ENG_I else ctypes.c_void_p) for n in _ENG]


class _Layer(ctypes.Structure):
    """cpu_kern.c layer_t (same field order)"""
    _fields_ = [(n, ctypes.c_void_p if n in _PTRS else ctypes.c_int64)
                for n in ("G1 mN1 shN1 Wqkv CSqkv mqkv shqkv Gq Gk mq shq mk shk SHp ev sa Wo CSo mo sho G2 mN2 shN2 "
                          "Wgu CSgu mgu shgu Wd CSd md shd H hk dm dff decap s1 s2 sd sdv dblock gu32 mgu32 sigp").split()]


class _LCache(ctypes.Structure):
    """cpu_kern.c lcache_t"""
    _fields_ = [("K4", ctypes.c_void_p), ("KS", ctypes.c_void_p), ("V4", ctypes.c_void_p), ("kp8", ctypes.c_void_p),
                ("NS", ctypes.c_int64), ("ring", ctypes.c_int64), ("sinks", ctypes.c_int64), ("Wr", ctypes.c_int64),
                ("hk", ctypes.c_int64), ("wh", ctypes.c_void_p), ("vsinks", ctypes.c_int64)]


def _pack(W, kg=4):
    """int8 W [K, N] (any strides) -> [N / 32, K / kg, 32, kg] contiguous (tile_'s 32-column blocks; kg: kern_kg())"""
    K, N = W.shape
    return W.t().contiguous().view(N // 32, 32, K // kg, kg).permute(0, 2, 1, 3).contiguous()


def _wprep(lib, W, kg, blk=0, pack=True, absum=False):
    """int8 W [K, N] -> (packed _pack(W, kg) or None, column sums int32 [N] (blk: [K / blk, N] per blk rows), sum |W| int32
    [N] or None): one C pass (cpu_kern.c kern_wprep), the same integers as the torch ops"""
    import torch
    W = W.contiguous()
    K, N = W.shape
    blk = blk or K
    P_ = torch.empty(N // 32, K // kg, 32, kg, dtype=torch.int8) if pack else None
    CS = torch.empty(K // blk, N, dtype=torch.int32)
    AS = torch.empty(N, dtype=torch.int32) if absum else None
    lib.kern_wprep(W.data_ptr(), K, N, blk, kg, CS.data_ptr(), None if AS is None else AS.data_ptr(),
                   None if P_ is None else P_.data_ptr())
    return P_, (CS[0] if blk == K else CS), AS


class Native:
    """cpu_kern.layer_pre / layer_post for every layer of an iv3.IntV3M: cpu_fused.Fused.pre / post's integers.
    Raises NotImplementedError for layers outside the kernels' form (dynamic norm or attention-output sites, no down
    blocks of 128, a qkv requant that may not fit int32)."""

    def __init__(self, m, lib):
        import torch
        self.m, self.lib, self.keep, self.L = m, lib, [], []
        I64 = torch.int64
        t = lambda v: self.keep.append(v.contiguous()) or self.keep[-1]
        ptr = lambda v: t(v).data_ptr()
        dblock = int(m.dblock or 0)
        kg = int(getattr(lib, "kg", 4))
        sig = m.sig.to(I64)                                 # silu table as (s0, s1 - s0) pairs for the int32 epilogue
        sig1 = torch.cat([sig[1:], sig[-1:]])[:1025]
        sigp = ptr(((sig1 - sig[:1025]) << 32) | (sig[:1025] & 0xFFFFFFFF)) if int(sig.abs().max()) < 1 << 17 else None
        if dblock not in (0, 128) or not (0 <= int(getattr(m, "decap", 0)) <= 23):
            raise NotImplementedError("down blocks")
        for l, p in enumerate(m.layers):
            s1, s2, sa, sd = (int(v) for v in p["static"])
            if not sa:
                raise NotImplementedError("dynamic attention-output site")
            for lin in (p["qkv"], p["o"], p["gu"], p["down"]):
                if not lin.int_mm or lin.wt.shape[0] % 128 or lin.wt.shape[1] % 32:
                    raise NotImplementedError("GEMM shapes")
            q = p["qkv"]
            sh = q.sh.to(I64)
            Pq, CSq, ASq = _wprep(lib, q.wt, kg, absum=True)
            Po, CSo, _ = _wprep(lib, p["o"].wt, kg)
            Pgu, CSgu, ASgu = _wprep(lib, p["gu"].wt, kg, absum=True)
            Pd, CSd, _ = _wprep(lib, p["down"].wt, kg, 128 if dblock else 0)
            # qkv requants are stored as int32. Static norm: |X8| <= 127. Dynamic (iv2 norm8): X8_i = round(127 u_i / M),
            # u = xs G, and rs 2^rs0 <= v <= 2^16 M / |xs|, so by Cauchy-Schwarz |t v| <= 2^16 (127 |G W_j|_2 +
            # max|G| / 2 sum|W_j|) for column j (t = X8 . W_j); the int64 product t rs m <= 127 sum|W_j| 2^16 m.
            Was = ASq.double()                              # sum |W_j| (exact in int32: K 127)
            if s1:
                tv = 127 * Was
            else:
                G = p["G1"].to(torch.float64)[:, None]
                tv = 2.0 ** 16 * (127 * (q.wt.double() * G).norm(dim=0) + G.abs().max() / 2 * Was) + 1
            big = (tv * q.m.double() * 2.0 ** (-sh.double())).max() + 1
            prod = (127 * Was * (1 if s1 else 2.0 ** 16) * q.m.double()).max()
            if float(big) >= 2.0 ** 31 * 0.99 or float(prod) >= 2.0 ** 62:
                raise NotImplementedError("qkv range")
            if (s1 and int(sh.min()) < 0) or int(p["o"].sh.min()) < 0 or int(p["sa"]) < 0 \
                    or (s1 and int(p["n1"][1]) < 0) or (s2 and int(p["n2"][1]) < 0):
                raise NotImplementedError("left-shift requant")             # the static paths shift right only
            if dblock and (int(p["down"].sh.min()) < 0 or (s2 and int(p["gu"].sh.min()) < 0)):
                raise NotImplementedError("left-shift requant")
            n1, n2 = p["n1"], p["n2"]
            hk, dm = m.hk(l), m.dm
            gu = p["gu"]                                    # gu32: |g|, |u| < 2^30 and int32 multipliers (static norm 2)
            gm, gs = gu.m.to(I64), gu.sh.to(I64)
            gb = (127 * ASgu.double() * gm.abs().double() * 2.0 ** (-gs.double())).max() + 1
            gu32 = int(bool(s2 and dblock and sigp is not None and int(gs.min()) >= 0 and int(gm.abs().max()) < 1 << 31
                            and float(gb) < 2.0 ** 30 * 0.99))
            dff = p["down"].wt.shape[0]
            Wd = p["down"].wt
            L = _Layer(G1=ptr(p["G1"].to(I64)), mN1=int(n1[0]), shN1=int(n1[1]),
                       Wqkv=ptr(Pq), CSqkv=ptr(CSq), mqkv=ptr(q.m.to(I64)), shqkv=ptr(sh),
                       Gq=ptr(p["Gq"].to(I64)), Gk=ptr(p["Gk"].to(I64)), mq=int(p["mq"]), shq=int(p["shq"]), mk=int(p["mk"]),
                       shk=int(p["shk"]), SHp=int(p["SH"]), ev=ptr(p["ev"].to(I64)), sa=int(p["sa"]),
                       Wo=ptr(Po), CSo=ptr(CSo), mo=ptr(p["o"].m.to(I64)),
                       sho=ptr(p["o"].sh.to(I64)), G2=ptr(p["G2"].to(I64)), mN2=int(n2[0]), shN2=int(n2[1]),
                       Wgu=ptr(Pgu), CSgu=ptr(CSgu), mgu=ptr(p["gu"].m.to(I64)),
                       shgu=ptr(p["gu"].sh.to(I64)), Wd=ptr(Pd),
                       CSd=ptr(CSd), md=ptr(p["down"].m.to(I64)),
                       shd=ptr(p["down"].sh.to(I64)), H=int(m.nh), hk=int(hk), dm=int(dm), dff=int(dff),
                       decap=int(getattr(m, "decap", 0)), s1=s1, s2=s2, sd=0, sdv=0,                    # site d without blocks: req8 + rowscale (cpu_fused.post)
                       dblock=dblock, gu32=gu32, mgu32=ptr(gm.to(torch.int32)) if gu32 else None, sigp=sigp if gu32 else None)
            if p["gu"].wt.shape[1] != 2 * dff or p["qkv"].wt.shape[1] != (m.nh + 2 * hk) * 128:
                raise NotImplementedError("layer shapes")
            self.L.append(L)
        self.cos, self.sin, self.sig = t(m.cos.to(I64)), t(m.sin.to(I64)), t(m.sig.to(I64))
        self.dff = max(int(p["down"].wt.shape[0]) for p in m.layers)
        self._buf, self._cap = {}, 0
        self._Ls = (_Layer * len(self.L))(*self.L)
        self._ccache = (None, None)                     # (cache tensors' identity, lcache_t array)

    def localize(self):
        """the layers' weights and tables copied (first touched by this thread's team), the pointers moved to the copies"""
        new = [v.clone() for v in self.keep]
        mv = {a.data_ptr(): b.data_ptr() for a, b in zip(self.keep, new)}
        for L in self.L:
            for f in _PTRS:
                p = getattr(L, f)
                if p:
                    setattr(L, f, mv[p])
        ids = {id(a): b for a, b in zip(self.keep, new)}
        self.cos, self.sin, self.sig = ids[id(self.cos)], ids[id(self.sin)], ids[id(self.sig)]
        self.keep, self._Ls = new, (_Layer * len(self.L))(*self.L)
        self._buf, self._cap, self._ccache = {}, 0, (None, None)

    def _scratch(self, R):
        import torch
        if R > self._cap:
            m, cap = self.m, max(R, 2 * self._cap)
            H, hk = m.nh, max(m.hk(l) for l in range(m.L))
            E = lambda *s, d: torch.empty(*s, dtype=d)
            self._buf = dict(Xs=E(cap, m.dm, d=torch.uint8), qkv=E(cap, (H + 2 * hk) * 128, d=torch.int32),
                             A=E(cap, H * 128, d=torch.uint8), x1=E(cap, m.dm, d=torch.int64), X2=E(cap, m.dm, d=torch.uint8),
                             h=E(cap, self.dff, d=torch.int32), d8=E(cap, self.dff, d=torch.uint8),
                             e=E(cap, self.dff // 128, d=torch.int64), q8=E(cap, H * 128, d=torch.int8),
                             SH=E(cap, H, d=torch.int64), o=E(cap, H * 128, d=torch.int64), x2=E(cap, m.dm, d=torch.int64),
                             rw=E(4 * cap, d=torch.int64), h64=E(cap if not m.dblock else 1, self.dff, d=torch.int64))
            self._cap = cap
        return self._buf

    def pre(self, l, x, rpos, rslot, c):
        """-> q8 int8 [R, H, 128], SH int64 [R, H]; the rows' keys and values written into the i8 cache c (CCache)"""
        import torch
        m, L = self.m, self.L[l]
        R = x.shape[0]
        b = self._scratch(R)
        x, rpos, rslot = x.contiguous(), rpos.contiguous(), rslot.contiguous()
        q8 = torch.empty(R, m.nh, 128, dtype=torch.int8)
        SH = torch.empty(R, m.nh, dtype=torch.int64)
        rc = self.lib.layer_pre(ctypes.addressof(L), R, x.data_ptr(), rpos.data_ptr(), self.cos.data_ptr(),
                                self.sin.data_ptr(), q8.data_ptr(), SH.data_ptr(), c.K4[l].data_ptr(), c.KS[l].data_ptr(),
                                c.V4[l].data_ptr(), c.kp8[l].data_ptr(), rslot.data_ptr(), c.NS[l], int(c.ring[l]),
                                c.sinks[l], c.Wr[l], b["Xs"].data_ptr(), b["qkv"].data_ptr(), b["rw"].data_ptr(),
                                torch.get_num_threads())
        if rc:
            raise RuntimeError("cpu_kern.layer_pre failed")
        return q8, SH

    def post(self, l, x, o):
        import torch
        L = self.L[l]
        R = x.shape[0]
        b = self._scratch(R)
        x, o = x.contiguous(), o.contiguous()
        xo = torch.empty_like(x)
        rc = self.lib.layer_post(ctypes.addressof(L), R, x.data_ptr(), xo.data_ptr(), o.data_ptr(), self.sig.data_ptr(),
                                 b["A"].data_ptr(), b["x1"].data_ptr(), b["X2"].data_ptr(), b["h"].data_ptr(),
                                 b["d8"].data_ptr(), b["e"].data_ptr(), b["rw"].data_ptr(), b["h64"].data_ptr(),
                                 torch.get_num_threads())
        if rc:
            raise RuntimeError("cpu_kern.layer_post failed")
        return xo

    def _cache_ptrs(self, c, wins):
        """the i8 cache c's lcache_t array (self._ccache[1])"""
        key = (c.gen, id(wins))                         # CCache.gen: new i8 tensors get a new number (a later cache can
        if self._ccache[0] != key:                      # reuse a freed one's addresses: pointers are no key)
            numa_place(self.lib, c)
            self._ccache = (key, (_LCache * len(self.L))(*[
                _LCache(K4=c.K4[l].data_ptr(), KS=c.KS[l].data_ptr(), V4=c.V4[l].data_ptr(), kp8=c.kp8[l].data_ptr(),
                        NS=c.NS[l], ring=int(c.ring[l]), sinks=c.sinks[l], Wr=c.Wr[l], hk=c.hk[l],
                        wh=wins[l][0].data_ptr(), vsinks=int(wins[l][1])) for l in range(len(self.L))]))

    def step(self, x, rpos, rslot, U, idxp, c, wins):
        """every layer of a step (cpu_kern.step_native): x int64 [R, dm] (overwritten: pass a tensor you own) -> the
        final residual; the rows' keys and values written into the i8 cache c. wins: cpu.IV2CPU._wins."""
        import torch
        from .iv2 import OSH, POLY
        pin(self.lib, torch.get_num_threads())
        R = x.shape[0]
        b = self._scratch(R)
        self._cache_ptrs(c, wins)
        xo = x.contiguous()                             # written in place (step_rows passes a fresh tensor)
        rc = self.lib.step_native(self._Ls, self._ccache[1], len(self.L), R, xo.data_ptr(), b["x2"].data_ptr(),
                                  rpos.data_ptr(), rslot.data_ptr(), U.data_ptr(), idxp.data_ptr(), idxp.shape[1],
                                  U.shape[0], int(rpos.max()), self.cos.data_ptr(), self.sin.data_ptr(), self.sig.data_ptr(),
                                  *POLY, OSH, b["q8"].data_ptr(), b["SH"].data_ptr(), b["o"].data_ptr(), b["Xs"].data_ptr(),
                                  b["qkv"].data_ptr(), b["A"].data_ptr(), b["x1"].data_ptr(), b["X2"].data_ptr(),
                                  b["h"].data_ptr(), b["d8"].data_ptr(), b["e"].data_ptr(), b["rw"].data_ptr(),
                                  b["h64"].data_ptr(), torch.get_num_threads())
        if rc:
            raise RuntimeError(f"cpu_kern.step_native failed ({rc})")
        return xo
