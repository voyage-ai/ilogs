"""Integer primitives of ilogs-int-v1, device-agnostic (cpu / cuda / mps). Everything is int64 torch.

Rules: no float exp / pow / log anywhere. Floats appear only (a) as an exact carrier of bounded integers in
matmuls, (b) as the first guess of an integer sqrt (one fp32 sqrt) and (c) on devices without trusted int64 division
(mps), as a first guess (one fp32 division) for floor division. Every guess is
then corrected and VERIFIED with integer ops (a wrong guess can only fall back to the bitwise loop, never change a
result). cpu / cuda use integer division directly. Rounding is always add-then-arithmetic-
shift (floor(x / 2^k + 1/2)); division is only of non-negative by positive.
"""
import torch

I64 = torch.int64
_THR = {}
try:
    try:
        from . import mps_kernels as _mk
    except ImportError:
        import mps_kernels as _mk
except Exception as _e:  # no MPS support in this torch build: torch ops everywhere
    _mk = None
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        import sys  # MPS is there, so this is a bug (e.g. a bad XPLAT_* env value): say so, the fallback is ~12x slower
        print(f"intops: mps_kernels failed to import ({type(_e).__name__}: {_e}); using torch ops", file=sys.stderr)
try:
    try:
        from . import cpu_kernels as _ck
    except ImportError:
        import cpu_kernels as _ck
except Exception:
    _ck = None


def kernels(dev):
    """The fused integer kernel module for a device (mps_kernels on MPS, cpu_kernels on CPU) or None."""
    for k in (_mk, _ck):
        if k is not None and k.enabled(dev):
            return k
    return None
_DEFER = None  # when a list: verification failures are appended as device bool tensors instead of checked on the host


def defer(on):
    """Deferred verification (one host sync per forward instead of one per division): defer(True), run, then
    failed() says whether any division or sqrt guess failed its check (then rerun with defer(False))."""
    global _DEFER
    _DEFER = [] if on else None


def failed():
    """True if a deferred check failed since defer(True); ends deferral."""
    global _DEFER
    pend, _DEFER = _DEFER, None
    return bool(torch.stack(pend).any()) if pend else False


def _bad(cond):
    """Host check of a verification failure, or record it for failed() when deferred (returns False then)."""
    if _DEFER is not None:
        _DEFER.append(cond.any())
        return False
    return bool(cond.any())


def native(dev):
    """Devices whose int64 floor division and float64 are trusted (IEEE double, integer division kernels)."""
    return torch.device(dev).type in ("cpu", "cuda")


def bitlen(m):
    """Number of bits of m >= 0 (0 -> 0), by comparisons only."""
    key = str(m.device)
    if key not in _THR:
        _THR[key] = torch.tensor([1 << k for k in range(63)], dtype=I64, device=m.device)
    return (m.unsqueeze(-1) >= _THR[key]).sum(-1)


def rshift_round(x, sh):
    """floor(x / 2^sh + 1/2) for a Python int sh >= 1."""
    return (x + (1 << (sh - 1))) >> sh


def requant(prod, sh):
    """prod * 2^-sh rounded half up; sh is an int64 tensor (broadcast), sh <= 0 shifts left."""
    right = sh.clamp(min=0)
    left = (-sh).clamp(min=0)
    half = (torch.ones_like(right) << right) >> 1
    return ((prod + half) >> right) << left


def _idiv_bitwise(a, b):
    q = torch.zeros_like(a + b)
    rem = a + torch.zeros_like(q)
    for i in range(62, -1, -1):
        take = b <= (rem >> i)          # b * 2^i <= rem, without overflow
        rem = rem - torch.where(take, b << i, torch.zeros_like(rem))
        q = q + take.to(I64) * (1 << i)
    return q


def idiv(a, b, generic=None, qbits=62):
    """floor(a / b) for int64 0 <= a < 2^62, b > 0 (broadcast). Exact on every device. qbits: a bound on the bits of
    the quotient, which sets the number of fp32 refinement rounds of the generic path (a wrong bound only costs the
    bitwise fallback, never a wrong result)."""
    if generic is None:
        generic = not native(a.device)
    if not generic:
        return torch.div(a, b, rounding_mode="floor")
    if _mk is not None and _mk.enabled(a.device):
        return _mk.idiv(a.to(I64), b.to(I64))   # exact Metal long division: no guess, no check needed
    bf = b.to(torch.float32)
    q = torch.floor(a.to(torch.float32) / bf).to(I64).clamp(min=0)
    for _ in range(-(-qbits // 22)):    # each round shrinks the error by ~2^-22; one more round than needed
        r = a - q * b
        q = (q + torch.floor(r.to(torch.float32) / bf).to(I64)).clamp(min=0)
    for _ in range(2):
        q = q - ((a - q * b) < 0).to(I64)
        q = q + ((a - q * b) >= b).to(I64)
    r = a - q * b
    if _bad((r < 0) | (r >= b)):
        q = _idiv_bitwise(a, b)
    return q


def _isqrt_bitwise(n):
    res = torch.zeros_like(n)
    for bit in range(30, -1, -1):
        cand = res + (1 << bit)
        res = torch.where(cand * cand <= n, cand, res)
    return res


def isqrt(n, generic=None):
    """floor(sqrt(n)) for int64 0 <= n < 2^60, exact on every device: a first guess from one fp32 sqrt (relative error
    about 2^-23, so at most 2^8 off), one integer Newton step (then at most 1 off), +-1 corrections, then an integer
    check that falls back to the bitwise loop. The float only picks the start; the result is checked with integers."""
    g = torch.sqrt(n.to(torch.float32)).to(I64).clamp(min=1)
    s = (g + idiv(n, g, generic, qbits=40)) >> 1
    for _ in range(3):
        s = s - (s * s > n).to(I64)
        s = s + ((s + 1) * (s + 1) <= n).to(I64)
    if _bad((s * s > n) | ((s + 1) * (s + 1) <= n)):
        s = _isqrt_bitwise(n)
    return s


def normalize(x, t, generic=None):
    """Integer L2 normalization of the last axis. Returns X, s, s0 with
         x' = x >> s0  (s0 = max(0, bitlen(max|x|) - 18), so |x'| < 2^18),  s = isqrt(sum x'^2) + 1  (> ||x'||),
         X_i = floor(x'_i * floor(t 2^30 / s) / 2^30 + 1/2),   hence  ||X||_2 <= t + sqrt(d) / 2,
       and x ~= X * s * 2^s0 / t.
       On MPS this is one Metal kernel (mps_kernels.py, same integers) unless XPLAT_METAL=0."""
    if _mk is not None and _mk.enabled(x.device):
        return _mk.normalize(x, t)
    m = x.abs().amax(-1, keepdim=True)
    s0 = (bitlen(m) - 18).clamp(min=0)
    xs = x >> s0
    n2 = (xs * xs).sum(-1, keepdim=True)
    s = isqrt(n2, generic) + 1
    R = idiv(torch.full_like(s, t << 30), s, generic, qbits=int(t).bit_length() + 30)
    return (xs * R + (1 << 29)) >> 30, s, s0


def selftest(dev):
    """Primitive checks against hard-coded values / the bitwise loops; run once per device."""
    dev = torch.device(dev)
    x = torch.tensor([-7, -1, 0, 1, 7, -(1 << 40) - 1, (1 << 40) + 1], dtype=I64, device=dev)
    assert (x >> 1).tolist() == [-4, -1, 0, 0, 3, -(1 << 39) - 1, 1 << 39], "arithmetic shift"
    # the same on strided views (torch 2.5.1 MPS shifts a permuted int64 tensor wrongly: report 03b)
    gv = torch.Generator().manual_seed(3)
    v = torch.randint(-(1 << 40), 1 << 40, (2, 6, 4, 8), generator=gv)
    vp = v.permute(0, 2, 1, 3)
    vd = v.to(dev).permute(0, 2, 1, 3)
    for name, f in (("x >> 8", lambda t: t >> 8), ("x << 3", lambda t: t << 3), ("x & 255", lambda t: t & 255),
                    ("x + 128", lambda t: t + 128), ("x * 3", lambda t: t * 3), ("x - (x >> 8 << 8)", lambda t: t - ((t >> 8) << 8))):
        assert torch.equal(f(vd).cpu(), f(vp)), f"int64 '{name}' on a non-contiguous (permuted) tensor is wrong on {dev} (torch {torch.__version__})"
    assert rshift_round(x, 2).tolist() == [-2, 0, 0, 0, 2, -(1 << 38), 1 << 38], "round shift"
    y = torch.tensor([(1 << 31) - 1, -(1 << 31) + 3], dtype=I64, device=dev)
    assert (y * y * 2).tolist() == [2 * ((1 << 31) - 1) ** 2, 2 * ((1 << 31) - 3) ** 2], "int64 multiply"
    assert bitlen(torch.tensor([0, 1, 2, 255, 256, (1 << 40)], dtype=I64, device=dev)).tolist() == [0, 1, 2, 8, 9, 41]
    g = torch.Generator().manual_seed(1)
    a = (torch.randint(0, 1 << 31, (4096,), generator=g) * torch.randint(0, 1 << 30, (4096,), generator=g))
    b = torch.randint(1, 1 << 31, (4096,), generator=g) >> torch.randint(0, 31, (4096,), generator=g)
    b = b.clamp(min=1)
    ref = [int(p) // int(q) for p, q in zip(a.tolist(), b.tolist())]
    for gen in (None, True):
        assert idiv(a.to(dev), b.to(dev), gen).tolist() == ref, "idiv"
    assert _idiv_bitwise(a.to(dev), b.to(dev)).tolist() == ref, "idiv bitwise"
    n = torch.randint(0, 1 << 52, (4096,), generator=g) >> torch.randint(0, 52, (4096,), generator=g)
    import math
    ref = [math.isqrt(int(v)) for v in n.tolist()]
    for gen in (None, True):
        assert isqrt(n.to(dev), gen).tolist() == ref, "isqrt"
    assert _isqrt_bitwise(n.to(dev)).tolist() == ref, "isqrt bitwise"
    v = torch.randint(-(1 << 30), 1 << 30, (64, 3072), generator=g) >> torch.randint(0, 30, (64, 1), generator=g)
    A = normalize(v.to(dev), 4067)
    Bn = normalize(v, 4067, generic=True)
    assert all(bool((p.cpu() == q).all()) for p, q in zip(A, Bn)), "normalize"
    assert int((A[0] * A[0]).sum(-1).max()) <= 1 << 24
    return True
