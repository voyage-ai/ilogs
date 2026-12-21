"""CPU counterparts of mps_kernels.py (same function names and integers), from cpu_kernels.cpp, built on first use with
torch.utils.cpp_extension into xplat/build/ (git-ignored; set XPLAT_BUILD_DIR to move it). Integer-only C++, so the
results equal intmodel.py's torch code on any CPU (checked by test_cpu_kernels.py). XPLAT_CPU_EXT=0 disables it.
"""
import os
import sys
import torch

ATT_MAXS = 1 << 62          # no threadgroup-memory limit on the CPU
_EXT = None
_ERR = None


def enabled(dev):
    return torch.device(dev).type == "cpu" and os.environ.get("XPLAT_CPU_EXT", "1") != "0" and ext() is not None


def ext():
    global _EXT, _ERR
    if _EXT is None and _ERR is None:
        try:
            from torch.utils.cpp_extension import load
            here = os.path.dirname(os.path.abspath(__file__))
            # one build dir per torch / python / machine: a different torch must not load (or wait on) another's build
            import platform
            tag = f"torch{torch.__version__.replace('+', '_')}-py{platform.python_version()}-{platform.machine()}"
            bd = os.path.join(os.environ.get("XPLAT_BUILD_DIR", os.path.join(here, "build")), tag)
            os.makedirs(bd, exist_ok=True)
            lock = os.path.join(bd, "lock")             # torch's build lock: an interrupted build leaves it and every
            if os.path.exists(lock):                    # later build then waits on it forever
                import time
                age = time.time() - os.path.getmtime(lock)
                if age > 600:
                    print(f"cpu_kernels: removing a stale build lock ({age / 60:.0f} min old): {lock}", file=sys.stderr)
                    os.remove(lock)
            bindir = os.path.dirname(sys.executable)             # ninja from the venv
            if bindir not in os.environ.get("PATH", "").split(os.pathsep):
                os.environ["PATH"] = bindir + os.pathsep + os.environ.get("PATH", "")
            # OpenMP, so that at::parallel_for (inlined from the header) runs on torch's threads; on macOS link the
            # libomp that ships with torch
            tlib = os.path.join(os.path.dirname(torch.__file__), "lib")
            if sys.platform == "darwin":
                cflags, ldflags = ["-O3", "-Xpreprocessor", "-fopenmp"], [f"-L{tlib}", "-lomp", f"-Wl,-rpath,{tlib}"]
            else:
                cflags, ldflags = ["-O3", "-fopenmp"], ["-fopenmp"]
            _EXT = load("xplat_cpu_kernels", [os.path.join(here, "cpu_kernels.cpp")], build_directory=bd,
                        extra_cflags=cflags, extra_ldflags=ldflags, verbose=False)
        except Exception as ex:  # no compiler: fall back to the torch code
            _ERR = ex
    return _EXT


def normalize(x, t, f32=False):
    X, s, s0 = ext().normalize(x, t, f32)
    return X.view(x.shape), s.view(*x.shape[:-1], 1), s0.view(*x.shape[:-1], 1)


def qk_rope(qkv, off, h, G, cos, sin, pos0, t):
    return ext().qk_rope(qkv, off, h, G, cos, sin, pos0, t)


def kv_put(qkv, Kc, Vc, off, G, cos, sin, pos0, t, vlim):
    ext().kv_put(qkv, Kc, Vc, off, G, cos, sin, pos0, t, vlim)


def lin_n(acc, m, sh, int32=False):
    return ext().lin_n(acc, m, sh, int32)


def lin_u_res(acc, s, s0, m, sh, x, sat):
    return ext().lin_u_res(acc, s, s0, m, sh, x, sat)


def silu_mul(gu, sig):
    return ext().silu_mul(gu, sig)


def attn_decode(q, K, V, exp_att, Sx, M, S):
    return ext().attn_decode(q, K, V, exp_att, Sx, M, S)


def softmax_c(m, R, T, pos0, exp_att, M, S):
    return ext().softmax_c(m, R, T, pos0, exp_att, M, S)


def cdf_search(lg, tab, w, off):
    s, lo, hi = ext().cdf_search(lg, tab, w, off)
    return s, lo, hi


def cdf_bounds(lg, tab, tokens):
    lo, hi = ext().cdf_bounds(lg, tab, tokens)
    return lo, hi
