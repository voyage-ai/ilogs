"""Known-answer self-check of this machine's model computation, run before the first zip / unzip (xzip calls ensure()).

The coded bits are only decodable if every machine computes exactly the reference integers, and a divergence would
otherwise surface only as a checksum error at unzip time, possibly on another machine, after the file was written.
So before coding, each process checks its model path against constants computed by the integer CPU reference
(`python xplat/selfcheck.py --make-ref`), covering every kernel variant a zip or unzip can reach:

  1. model file sha256 (of the bytes) = the ilogs-int-v1 constant; intops.selftest (int64 shift / mul / idiv / isqrt)
  2. prefill of 3 rows x 96 tokens: logits and range-coder bounds sha256 = reference
  3. batch variants: B in (1, 17, 40, 70, 300) rows (every GEMM tile / split-K / epilogue width switch at 16, 32, 64,
     256 rows): prefill of 80 tokens equals the reference hidden rows, then 16 one-token decode steps equal the
     reference logits (prefill == decode); B = 40 twice (repeatability / race probe)
  4. long context (MPS): decode steps past the fused decode attention's limit (ATT_MAXS keys, attention_ph path) and
     below it, against reference logits
  5. coder: a built-in text zipped at S = 64 gives the reference container bytes and unzips to the text

A pass is cached in ~/.cache/ilogs-xplat/selfcheck.json per (OS, machine, python, torch, device name, code hash,
model hash, XPLAT_* settings), so it runs once per setup (~5-20 s on a GPU). load_model() tries the fast path first and
falls back to slower exact paths (MPS: no half matmuls, then torch ops, then CPU; CUDA: CPU) when a check fails.

    python xplat/selfcheck.py [--device mps] [--force]     # run (or show the cached result)
    python xplat/selfcheck.py --make-ref                   # recompute the reference constants on the CPU (int64 path)
"""
import argparse, glob, hashlib, json, os, platform, sys, time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import intops as O, intcdf as C, xzip  # noqa: E402
from intmodel import IntModel, DM, V  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
BOS = 151643
BATCHES = (1, 17, 40, 70, 300)
P_PRE, T_ALL = 80, 96
LONG = (1530, 1544)            # decode from position 1530 to 1543: crosses ATT_MAXS = 1536 keys
TEXT = ("2026-12-08 03:14:15 INFO  [worker-3] job 1842 started on node gpu-07 (8 x H100, 640 GB)\n"
        "2026-12-08 03:14:16 WARN  [worker-3] retrying fetch of shard 17/64: timeout after 30 s\n"
        "2026-12-08 03:14:47 INFO  [worker-3] shard 17/64 ok, 1,048,576 rows, sha256 9f2c...e1\n"
        "def checksum(path):\n    h = hashlib.sha256()\n    with open(path, 'rb') as f:\n"
        "        for blk in iter(lambda: f.read(1 << 20), b''):\n            h.update(blk)\n    return h.hexdigest()\n"
        "Unicode: naïve café, 東京, emoji 🙂, tabs\tand  spaces.\n")
REF = {
    "logits_3x96": "87f026f511ccc79bae769d5b82a665d802fd2092548c2f5086bf3852b369586c",
    "bounds_3x96": "fd5e02b4d8bbe1465675106966abe6f696b768682f8a9e3fff2261cbfe0c31d9",
    "long_logits": None,       # filled by --make-ref
    "coder_container": None,
}
REF_FILE = os.path.join(HERE, "selfcheck_ref.json")
if os.path.exists(REF_FILE):
    REF.update(json.load(open(REF_FILE)))


class SelfCheckFailed(RuntimeError):
    pass


def fixed_tokens(B, T):
    """The fixed test tokens of test_int.py (arithmetic only: no RNG, identical on every torch version)."""
    i = torch.arange(B * T, dtype=torch.int64).reshape(B, T)
    tok = (i * 2654435761 + 12345) % 151000
    tok[:, 0] = BOS
    if B > 1:
        tok[1, 1:] = tok[1, 1:] % 1000 + 5000
    return tok


def sha_i32(t):
    return hashlib.sha256(t.to(torch.int32).cpu().contiguous().numpy().astype("<i4").tobytes()).hexdigest()


def _sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elif dev.type == "mps":
        torch.mps.synchronize()


def _code_hash():
    h = hashlib.sha256()
    for p in sorted(glob.glob(os.path.join(HERE, "*.py")) + glob.glob(os.path.join(HERE, "*.cpp"))
                    + [REF_FILE]):
        if os.path.exists(p) and not os.path.basename(p).startswith(("report_", "test_", "bench_")):
            h.update(os.path.basename(p).encode()); h.update(open(p, "rb").read())
    return h.hexdigest()


def _device_name(dev):
    if dev.type == "cuda":
        return torch.cuda.get_device_name(dev)
    if dev.type == "mps":
        try:
            import subprocess
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
        except Exception:
            return "mps"
    return platform.processor() or platform.machine()


def setup_key(m):
    d = dict(os=platform.platform(), machine=platform.machine(), python=platform.python_version(),
             torch=torch.__version__, device=m.dev.type, device_name=_device_name(m.dev), code=_code_hash(),
             model=xzip.model_sha256(), env={k: v for k, v in sorted(os.environ.items()) if k.startswith("XPLAT_")},
             half=bool(getattr(m, "half", False)), metal=bool(getattr(m, "metal", False)), attn=m.attn)
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest(), d


def _cache_path():
    return os.path.join(xzip.cache_dir(), "selfcheck.json")


def _cache_load():
    try:
        return json.load(open(_cache_path()))
    except Exception:
        return {}


def _cache_store(key, val):
    c = _cache_load()
    c[key] = val
    try:
        os.makedirs(xzip.cache_dir(), exist_ok=True)
        json.dump(c, open(_cache_path() + ".tmp", "w"), indent=1)
        os.replace(_cache_path() + ".tmp", _cache_path())
    except OSError:
        pass


def _fail(msg):
    raise SelfCheckFailed(msg)


def _logits(m, hid):
    return m.logits(hid.reshape(-1, DM))


def run_checks(m, log=print, make_ref=False):
    """All checks on model m; raises SelfCheckFailed with the first failure. Returns {check: seconds}."""
    dev = m.dev
    times = {}
    t0 = time.time()
    if getattr(m, "metal", False):
        import mps_kernels as MK
        MK.reset_counters()                       # a leak from earlier work in this process is not this setup's fault
    xzip.model_sha256()
    try:
        ok = O.selftest(dev)
    except AssertionError as e:
        _fail(f"intops.selftest: {e}")
    if not ok:
        _fail("intops.selftest failed (int64 shift / multiply / division / sqrt on this device)")
    times["model+selftest"] = time.time() - t0

    t0 = time.time()
    tok = fixed_tokens(3, T_ALL)
    hid, _ = m.prefill(tok.to(dev))
    lg = _logits(m, hid)
    nxt = torch.cat([tok[:, 1:], tok[:, :1]], 1).reshape(-1).to(dev)
    lo, hi = C.bounds_rows(lg, nxt, m.exp_cdf)
    got = dict(logits_3x96=sha_i32(lg),
               bounds_3x96=hashlib.sha256(torch.stack([lo, hi]).cpu().numpy().astype("<i8").tobytes()).hexdigest())
    for k, v in got.items():
        if not make_ref and v != REF[k]:
            _fail(f"prefill 3 x 96: {k} sha256 {v[:16]}... != reference {REF[k][:16]}...")
    hid3 = hid.view(3, T_ALL, DM)
    lg3 = lg.view(3, T_ALL, V)
    times["prefill 3x96"] = time.time() - t0

    batches = BATCHES if dev.type != "cpu" else (1, 17)
    for B in batches:
        t0 = time.time()
        reps = 2 if B == 40 else 1
        for rep in range(reps):
            rows = torch.arange(B) % 3
            tb = tok[rows]
            cache = m.new_cache(B, T_ALL)
            h, cache = m.prefill(tb[:, :P_PRE].to(dev), cache)
            if not torch.equal(h.view(B, P_PRE, DM), hid3[rows.to(dev), :P_PRE]):
                _fail(f"prefill of {B} rows x {P_PRE} tokens differs from the 3-row prefill (batch-size dependent result)")
            for t in range(P_PRE, T_ALL):
                s = m.step(tb[:, t].to(dev), cache)
                if not torch.equal(s, lg3[rows.to(dev), t]):
                    _fail(f"decode at {B} rows, position {t}: logits differ from the prefill's (decode path)")
            del cache
        times[f"batch {B}"] = time.time() - t0

    if dev.type == "mps" or make_ref:
        t0 = time.time()
        p0, p1 = LONG
        tl = fixed_tokens(1, p1)
        cache = m.new_cache(1, p1)
        _, cache = m.prefill(tl[:, :p0].to(dev), cache)
        ls = torch.cat([m.step(tl[:, t].to(dev), cache) for t in range(p0, p1)])
        v = sha_i32(ls)
        if make_ref:
            REF["long_logits"] = v
        elif v != REF["long_logits"]:
            _fail(f"long-context decode (positions {p0}..{p1 - 1}): logits sha256 {v[:16]}... != reference")
        times["long context"] = time.time() - t0

    t0 = time.time()
    data = TEXT.encode()
    blob = xzip.compress_many([data], m, 64, 64)[0]
    v = hashlib.sha256(blob).hexdigest()
    if make_ref:
        REF["coder_container"] = v
    elif v != REF["coder_container"]:
        _fail(f"coder: the built-in text's container sha256 {v[:16]}... != reference (zip path)")
    if xzip.decompress_many([blob], m)[0] != data:
        _fail("coder: the built-in text does not unzip to itself (unzip path)")
    times["coder"] = time.time() - t0
    return times


def ensure(m, force=False, log=None):
    """Run the checks once per setup (cached on disk) and once per model object; raise SelfCheckFailed on failure."""
    log = log or (lambda s: print(s, file=sys.stderr))
    if getattr(m, "_selfchecked", False) or getattr(m, "_selfcheck_running", False):
        return
    key, desc = setup_key(m)
    c = _cache_load().get(key)
    if c and not force:
        if c.get("ok"):
            m._selfchecked = True
            return
        _fail(f"(cached failure from {c.get('when')}) {c.get('error')}")
    log(f"selfcheck: checking this machine's model computation once for this setup ({desc['device']}, "
        f"{desc['device_name']}, torch {desc['torch']}, {'half matmuls' if desc['half'] else 'no half matmuls'}"
        f"{', Metal kernels' if desc['metal'] else ''}) ...")
    m._selfcheck_running = True
    t0 = time.time()
    try:
        times = run_checks(m)
    except SelfCheckFailed as e:
        _cache_store(key, dict(ok=False, when=time.strftime("%Y-%m-%d %H:%M:%S"), error=str(e), setup=desc))
        raise
    finally:
        m._selfcheck_running = False
    m._selfchecked = True
    _cache_store(key, dict(ok=True, when=time.strftime("%Y-%m-%d %H:%M:%S"), seconds=round(time.time() - t0, 1),
                           times={k: round(v, 2) for k, v in times.items()}, setup=desc))
    log(f"selfcheck: ok ({time.time() - t0:.1f} s; cached in {_cache_path()})")


TIERS = {"mps": [("Metal kernels + half matmuls", {}, "mps"), ("Metal kernels, fp32 matmuls", {"XPLAT_HALF": "0"}, "mps"),
                 ("torch ops on MPS", {"XPLAT_METAL": "0"}, "mps"), ("CPU", {}, "cpu")],
         "cuda": [("CUDA", {}, "cuda"), ("CPU", {}, "cpu")],
         "cpu": [("CPU (C++ kernels)", {}, "cpu"), ("CPU (torch ops)", {"XPLAT_CPU_EXT": "0"}, "cpu")]}


def load_model(device, log=None):
    """IntModel on the fastest path of `device` that passes the self-check (falls back to slower exact paths)."""
    log = log or (lambda s: print(s, file=sys.stderr))
    path = os.path.join(xzip.model_dir(), "model.safetensors")
    errs, tried = [], set()
    for name, env, dev in TIERS[torch.device(device).type]:
        saved = {k: os.environ.get(k) for k in env}
        os.environ.update(env)
        _reset_backends()
        try:
            m = IntModel(dev, path=path)
            eff = (m.dev.type, bool(m.metal), bool(getattr(m, "half", False)), m.attn)
            name = path_name(m)
            if eff in tried:                             # e.g. no Metal kernels: every MPS tier is the torch-op path
                raise SelfCheckFailed("same computation as a path that already failed")
            tried.add(eff)
            ensure(m, log=log)
            if errs:
                log(f"selfcheck: using the slower path '{name}' (faster paths failed: {'; '.join(errs)})")
            return m
        except SelfCheckFailed as e:
            errs.append(f"{name}: {e}")
            log(f"selfcheck: path '{name}' FAILED: {e}")
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
            _reset_backends()
    raise SelfCheckFailed("no exact path on this machine: " + " | ".join(errs))


def path_name(m):
    """What actually runs (a tier may land on a slower path, e.g. without torch.mps.compile_shader)."""
    if m.dev.type == "mps":
        return "MPS, " + ("Metal kernels" + (" + half matmuls" if getattr(m, "half", False) else ", fp32 matmuls")
                          if m.metal else "torch ops")
    if m.dev.type == "cpu":
        return "CPU, " + ("C++ kernels" if m.kern is not None else "torch ops")
    return f"{m.dev.type.upper()}, attention {m.attn}"


def _reset_backends():
    try:
        import mps_kernels as MK
        MK._LIB_T = None
    except Exception:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    ap.add_argument("--force", action="store_true", help="run even if a pass is cached")
    ap.add_argument("--make-ref", action="store_true", help="recompute the reference constants (CPU) into selfcheck_ref.json")
    a = ap.parse_args()
    if a.make_ref:
        m = IntModel("cpu", path=os.path.join(xzip.model_dir(), "model.safetensors"))
        m._selfcheck_running = True
        times = run_checks(m, make_ref=True)
        json.dump({k: REF[k] for k in ("long_logits", "coder_container")}, open(REF_FILE, "w"), indent=1)
        print("reference:", json.dumps(REF, indent=1), times)
        return
    m = IntModel(a.device, path=os.path.join(xzip.model_dir(), "model.safetensors"))
    t0 = time.time()
    ensure(m, force=a.force, log=print)
    key, desc = setup_key(m)
    print(json.dumps(_cache_load().get(key), indent=1))


if __name__ == "__main__":
    main()
