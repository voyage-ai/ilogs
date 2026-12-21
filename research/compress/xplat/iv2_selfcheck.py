"""Load-time self-check of the ilogs-int-v2 decode path on this machine (the int-v2 counterpart of xplat/selfcheck.py).

Decoding cannot detect a wrong model output by itself: the symbol search picks the interval that holds the code value, so
a device that computes different logits decodes different (valid-looking) tokens. So before decoding, the exact path that
will decode (Metal kernels, torch ops on MPS, or CPU) runs a small known answer: the first T tokens of R rows of the
model's test vector, token by token through the decode path (ring caches, the fused head / CDF kernel on Metal), and the
sha256 of every step's (symbol, lo, hi) must equal the reference computed by the CPU path (equal to the int64 reference
ilogs/finetune/intv2_ref.py, tested by `iv2.py vector`). A pass is cached per (model sha256, OS, machine, torch, device,
path, code hash); a failing path falls back to the next one (metal -> torch -> cpu).

    python xplat/iv2_selfcheck.py --model <model.safetensors> --vector <test vector json> --make-ref   # writes iv2_selfcheck_ref.json
    python xplat/iv2_selfcheck.py --model <model.safetensors> [--device mps] [--force]
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import iv2  # noqa: E402

REF_FILE = os.path.join(HERE, "iv2_selfcheck_ref.json")
ROWS, T = 4, 40


class SelfCheckFailed(RuntimeError):
    pass


def cache_dir():
    d = os.environ.get("XPLAT_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "ilogs-xplat")
    os.makedirs(d, exist_ok=True)
    return d


def file_sha256(path):
    """sha256 of the model file, cached by (path, size, mtime)."""
    st = os.stat(path)
    key = f"{os.path.abspath(path)}|{st.st_size}|{st.st_mtime_ns}"
    cf = os.path.join(cache_dir(), "file_sha256.json")
    c = json.load(open(cf)) if os.path.exists(cf) else {}
    if key not in c:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for blk in iter(lambda: f.read(1 << 24), b""):
                h.update(blk)
        c[key] = h.hexdigest()
        json.dump(c, open(cf, "w"))
    return c[key]


def code_hash():
    h = hashlib.sha256()
    for f in ("iv2.py", "iv2_metal.py", "iv2_selfcheck.py", "intops.py"):
        h.update(open(os.path.join(HERE, f), "rb").read())
    return h.hexdigest()[:16]


def run_path(m, path, tokens):
    """(symbol, lo, hi) int64 [ROWS, T, 3] of every step, through `path` ('metal', 'torch' = iv2 ops on the device)."""
    tok = torch.tensor(tokens)
    B, n = tok.shape
    nxt = torch.roll(tok, -1, 1)
    out = []
    if path == "metal":
        import iv2_metal
        e = iv2_metal.IV2Metal(m)
        c = e.new_rcache(B, n + 1)                    # rows mode: the step unzip uses
        slots = torch.arange(B)
        for t in range(n):
            Xh = e.step_rows(tok[:, t], slots, torch.full((B,), t), c)
            r1 = e.head_cdf(Xh, nxt[:, t], 1).clone()
            r0 = e.head_cdf(None, r1[:, 1].cpu(), 0, rows=slots).clone()   # the search from b* = lo must find the token
            if not torch.equal(r0.cpu(), r1.cpu()):
                raise AssertionError("head_cdf search (mode 0) disagrees with the bounds of the token (mode 1)")
            out.append(r1)
    else:
        c = m.new_cache(B, n, ring=True)
        for t in range(n):
            x = m.forward(tok[:, t:t + 1], c, t)
            lg = m.logits(x.view(B, -1))
            lo, hi = m.bounds(lg, nxt[:, t])
            out.append(torch.stack([nxt[:, t].to(lo.device), lo, hi], 1))
    return torch.stack(out, 1).cpu()


def digest(r):
    return hashlib.sha256(r.numpy().astype("<i8").tobytes()).hexdigest()


def make_ref(a):
    V = json.load(open(a.vector))
    toks = [row[:T] for row in (V["short"]["tokens"] + V["long"]["tokens"])[:ROWS]]
    m = iv2.load_model(a.model, "cpu", k4=a.k4)
    r = run_path(m, "torch", toks)
    sha = file_sha256(a.model) + (":k4" if a.k4 else "")
    ref = json.load(open(REF_FILE)) if os.path.exists(REF_FILE) else {}
    ref[sha] = dict(tokens=toks, steps=digest(r), made_on=f"{platform.system()} {platform.machine()} cpu torch {torch.__version__}",
                    vector=os.path.basename(a.vector))
    json.dump(ref, open(REF_FILE, "w"), indent=1)
    print("reference", sha[:16], ref[sha]["steps"][:16])


def setup_key(model_sha, dev, path):
    d = dict(model=model_sha, os=platform.system(), release=platform.release(), machine=platform.machine(),
             python=platform.python_version(), torch=torch.__version__, device=str(dev), path=path, code=code_hash(),
             env={k: v for k, v in os.environ.items() if k.startswith(("XPLAT_", "IV2_"))})
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:24], d


def check(m, path, model_sha, force=False, log=print):
    """Raise SelfCheckFailed unless `path` on m's device reproduces the reference steps; cached per setup."""
    ref = (json.load(open(REF_FILE)) if os.path.exists(REF_FILE) else {}).get(model_sha)
    if ref is None:
        raise SelfCheckFailed(f"no self-check reference for model {model_sha[:16]} (run --make-ref on a CPU)")
    key, desc = setup_key(model_sha, m.dev, path)
    cf = os.path.join(cache_dir(), "iv2_selfcheck.json")
    cache = json.load(open(cf)) if os.path.exists(cf) else {}
    if not force and key in cache:
        if cache[key]["ok"]:
            return 0.0
        raise SelfCheckFailed(f"(cached) {cache[key]['error']}")
    t0 = time.time()
    got = digest(run_path(m, path, ref["tokens"]))
    dt = time.time() - t0
    ok = got == ref["steps"]
    cache[key] = dict(ok=ok, s=round(dt, 2), when=time.strftime("%Y-%m-%d %H:%M:%S"), setup=desc,
                      error=None if ok else f"path {path} on {m.dev}: steps {got[:16]} != reference {ref['steps'][:16]}")
    json.dump(cache, open(cf, "w"), indent=1)
    if not ok:
        raise SelfCheckFailed(cache[key]["error"])
    log(f"iv2 selfcheck: path {path} on {m.dev} ok ({dt:.2f} s, cached)")
    return dt


def load(model, device="mps", force=False, log=print, k4=False):
    """-> (IntV2M, path name, self-check seconds): the fastest path of the device that passes. k4: K4 global keys (v15; its
    own reference, keyed "<sha>:k4")."""
    sha = file_sha256(model) + (":k4" if k4 else "")
    # without the Metal kernels the CPU goes first: the torch-op path on MPS decoded at 1.2 tokens/s vs 8.9 on the CPU (M5 Max, torch 2.5.1)
    tiers = {"mps": [("mps", "metal"), ("cpu", "torch"), ("mps", "torch")], "cuda": [("cuda", "torch"), ("cpu", "torch")],
             "cpu": [("cpu", "torch")]}[torch.device(device).type]
    errs = []
    for dev, path in tiers:
        try:
            m = iv2.load_model(model, dev, k4=k4)
            return m, path, check(m, path, sha, force, log)
        except SelfCheckFailed as e:
            errs.append(str(e))
            log(f"iv2 selfcheck: {e}; trying the next path")
        except Exception as e:  # noqa: BLE001  (a path that cannot run, e.g. no Metal compiler)
            errs.append(f"path {path} on {dev}: {type(e).__name__}: {e}")
            log(f"iv2 selfcheck: {errs[-1]}; trying the next path")
    raise SelfCheckFailed("no exact path on this machine: " + " | ".join(errs))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--vector", default=None)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--make-ref", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--k4", action="store_true")
    a = ap.parse_args()
    if a.make_ref:
        make_ref(a)
    else:
        m, path, s = load(a.model, a.device, a.force, k4=a.k4)
        print("IV2_SELFCHECK_OK", path, m.dev, f"{s:.2f} s")
