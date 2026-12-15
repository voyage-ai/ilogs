"""Load-time self-check of the Mac decode path (ported from research/compress_v1/xplat/iv2_selfcheck.py).

Decoding cannot detect a wrong model output by itself: the symbol search picks the interval that holds the code value, so a
GPU that computes different logits decodes different (valid-looking) tokens, and zip would write an archive no other machine
reads. So before coding, the Metal path runs a small known answer: the first T tokens of R rows, token by token through the
rows engine (ring caches, the fused head / CDF kernel), and the sha256 of every step's (symbol, lo, hi) must equal the
reference computed on a CPU by the torch path (ilogs/mac/iv2.py, equal to the int64 reference ilogs/engine/intv3_ref.py on
the model's test vector). A pass is cached per (model sha256, OS, machine, torch, code hash); a failure refuses.

    python -m ilogs.mac.selfcheck --make-ref MODEL.safetensors   # on a CPU: add the model's reference to selfcheck_ref.json
"""
import hashlib
import json
import os
import platform
import time

import torch

from . import iv2

HERE = os.path.dirname(os.path.abspath(__file__))
REF_FILE = os.path.join(HERE, "selfcheck_ref.json")
ROWS, T = 4, 40
CODE = ("iv2.py", "iv3.py", "intops.py", "metal.py", "mps_kernels.py", "cpu.py", "selfcheck.py")


class SelfCheckFailed(RuntimeError):
    pass


def cache_dir():
    d = os.environ.get("ILOGS_MAC_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "ilogs", "mac")
    os.makedirs(d, exist_ok=True)
    return d


def file_sha256(path):
    """sha256 of the model file, cached by (path, size, mtime)."""
    st = os.stat(path)
    key = f"{os.path.abspath(path)}|{st.st_size}|{st.st_mtime_ns}"
    cf = os.path.join(cache_dir(), "file_sha256.json")
    c = json.load(open(cf)) if os.path.exists(cf) else {}
    if key not in c:
        with open(path, "rb") as f:
            c[key] = hashlib.file_digest(f, "sha256").hexdigest()
        json.dump(c, open(cf, "w"))
    return c[key]


def code_hash():
    h = hashlib.sha256()
    for f in CODE:
        h.update(open(os.path.join(HERE, f), "rb").read())
    return h.hexdigest()[:16]


def run_path(m, path, tokens):
    """(symbol, lo, hi) int64 [ROWS, T, 3] of every step through `path`: 'metal' (the rows engine unzip and zip use) or
    'torch' (iv2 / iv3 ops on m's device; the reference on a CPU)."""
    tok = torch.tensor(tokens)
    B, n = tok.shape
    nxt = torch.roll(tok, -1, 1)
    out = []
    if path in ("metal", "cpu"):
        e = engine_for(m)
        c = e.new_rcache(B, n + 1)
        slots = torch.arange(B)
        for t in range(n):
            Xh = e.step_rows(tok[:, t], slots, torch.full((B,), t), c)
            r1 = e.head_cdf(Xh, nxt[:, t], 1).clone()
            r0 = e.head_cdf(None, r1[:, 1].cpu(), 0, rows=slots).clone()   # the search from b* = lo must find the token
            if not torch.equal(r0.cpu(), r1.cpu()):
                raise SelfCheckFailed("head_cdf search (mode 0) disagrees with the bounds of the token (mode 1)")
            out.append(r1)
    else:
        c = m.new_cache(B, n, ring=True)
        for t in range(n):
            x = m.forward(tok[:, t:t + 1], c, t)
            lg = m.logits(x.view(B, -1))
            lo, hi = m.bounds(lg, nxt[:, t])
            out.append(torch.stack([nxt[:, t].to(lo.device), lo, hi], 1))
    return torch.stack(out, 1).cpu()


def engine_for(m):
    """The rows engine of m's device: Metal (mps) or the CPU engine (cpu.py)."""
    if m.dev.type == "cpu":
        from . import cpu
        return cpu.IV2CPU(m)
    from . import metal
    return metal.IV2Metal(m)


def digest(r):
    return hashlib.sha256(r.numpy().astype("<i8").tobytes()).hexdigest()


def make_ref(model, tokens):
    """The reference of `model` on the CPU (torch path) for token rows `tokens` [ROWS][T], added to REF_FILE."""
    m = iv2.load_model(model, "cpu")
    r = run_path(m, "torch", tokens)
    sha = file_sha256(model)
    ref = json.load(open(REF_FILE)) if os.path.exists(REF_FILE) else {}
    ref[sha] = dict(tokens=tokens, steps=digest(r), made_on=f"{platform.system()} {platform.machine()} cpu torch {torch.__version__}")
    json.dump(ref, open(REF_FILE, "w"), indent=1)
    return sha, ref[sha]["steps"]


def setup_key(model_sha, dev):
    d = dict(model=model_sha, os=platform.system(), release=platform.release(), machine=platform.machine(),
             python=platform.python_version(), torch=torch.__version__, device=str(dev),
             path="cpu" if torch.device(dev).type == "cpu" else "metal", code=code_hash(),
             threads=torch.get_num_threads() if torch.device(dev).type == "cpu" else None)
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:24], d


def check(m, model_sha, force=False, log=None):
    """Raise SelfCheckFailed unless the Metal path on m's device reproduces the reference steps; cached per setup. Returns
    the seconds it took (0 when cached)."""
    ref = (json.load(open(REF_FILE)) if os.path.exists(REF_FILE) else {}).get(model_sha)
    if ref is None:
        raise SelfCheckFailed(f"no Mac self-check reference for model file {model_sha[:16]} (ilogs/mac/selfcheck_ref.json)")
    key, desc = setup_key(model_sha, m.dev)
    cf = os.path.join(cache_dir(), "selfcheck.json")
    cache = json.load(open(cf)) if os.path.exists(cf) else {}
    if not force and key in cache:
        if cache[key]["ok"]:
            return 0.0
        raise SelfCheckFailed(f"(cached) {cache[key]['error']}")
    t0 = time.time()
    try:
        path = "cpu" if m.dev.type == "cpu" else "metal"
        got = digest(run_path(m, path, ref["tokens"]))
        err = None if got == ref["steps"] else f"{path} path on {m.dev}: steps {got[:16]} != reference {ref['steps'][:16]}"
    except SelfCheckFailed as e:
        err = str(e)
    dt = time.time() - t0
    cache[key] = dict(ok=err is None, s=round(dt, 2), when=time.strftime("%Y-%m-%d %H:%M:%S"), setup=desc, error=err)
    json.dump(cache, open(cf, "w"), indent=1)
    if err:
        raise SelfCheckFailed(err)
    if log:
        log(f"ilogs mac selfcheck: ok ({dt:.2f} s, cached)")
    return dt


def load(model, force=False, log=None, device="mps"):
    """-> (model on `device`, self-check seconds). device "mps": the Metal engine (Apple silicon); "cpu": the CPU engine (any
    machine). Refuses (SelfCheckFailed) when this machine does not reproduce the reference."""
    if device == "mps" and not (torch.backends.mps.is_available() and platform.machine() == "arm64" and hasattr(torch.mps, "compile_shader")):
        raise SelfCheckFailed("the Mac backend needs Apple silicon, MPS and torch >= 2.6 (torch.mps.compile_shader)")
    if device not in ("mps", "cpu"):
        raise ValueError(f"device {device!r}: mps or cpu")
    sha = file_sha256(model)
    m = iv2.load_model(model, device)
    return m, check(m, sha, force, log)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-ref", required=True, help="int-v3 model file")
    ap.add_argument("--tokens-from", default=None, help="model sha256 whose reference tokens to reuse (default: the first entry)")
    a = ap.parse_args()
    refs = json.load(open(REF_FILE)) if os.path.exists(REF_FILE) else {}
    src = refs.get(a.tokens_from) if a.tokens_from else next(iter(refs.values()), None)   # the released files share one set of rows
    if src is None:
        raise SystemExit("no reference tokens: pass --tokens-from or seed selfcheck_ref.json")
    print(*make_ref(a.make_ref, src["tokens"]))
