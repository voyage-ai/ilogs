"""Report 01 Fig. 1's classical baselines on the Mac (M5 Max): data/benchmarks/long_bench.py run_classical / _classical_one
at --size 1m (sets enwik8_long-1m, pairlogs_long-1m: the inputs exported on Linux by long_bench.inputs, one file each plus
_order.json), 8 worker processes. The compressors are timing.py's (main checkout copy next to this run: TIMING env, default
~/ilogs-xplat/timing.py): in-process gzip -9, xz -9e, brotli -q11, each median of 5 (timing.inproc). paq8px and the zstd CLI
are run only where their binaries exist (PAQ8PX / ZSTD env); else listed under "skipped". macOS patches: CPU name from sysctl,
core count from os.cpu_count (no /proc/cpuinfo, no sched_getaffinity).
Writes <out>/<part>.json in long_bench_1m/<part>__classical.json's schema (plus skipped, cores_p / cores_e, versions)."""
import argparse, gzip, importlib.util, json, lzma, os, platform, shutil, subprocess, sys, tempfile, time, types, zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

TIMING = os.environ.get("TIMING", os.path.expanduser("~/ilogs-xplat/timing.py"))


def _timing():
    sys.modules.setdefault("datasets", types.SimpleNamespace(N10K=10000, SETS_10K={}, paths=None, texts=None))   # unused here
    spec = importlib.util.spec_from_file_location("timing", TIMING)
    t = importlib.util.module_from_spec(spec); spec.loader.exec_module(t)
    return t


def _one(raw):
    """long_bench._classical_one without PPMd (as there), with paq8px / zstd only where installed."""
    import brotli
    T = _timing()
    fns = {"gzip -9": (lambda x: gzip.compress(x, 9, mtime=0), gzip.decompress),
           "xz -9e": (lambda x: lzma.compress(x, preset=9 | lzma.PRESET_EXTREME), lzma.decompress),
           "brotli -q11": (lambda x: brotli.compress(x, quality=11, lgwin=24), brotli.decompress)}
    r = {k: T.inproc(c, d, raw) for k, (c, d) in fns.items()}
    paq, zstd = os.environ.get("PAQ8PX"), os.environ.get("ZSTD") or shutil.which("zstd")
    with tempfile.TemporaryDirectory() as d:
        if paq and os.path.exists(paq):
            for flags in ("-8L", "-8LT"):
                r[f"paq8px {flags}"] = T.cli(lambda i, o: [paq, flags, str(i), str(o)], lambda o, b: [paq, "-d", str(o), str(b)],
                                             raw, ".paq8px217", d)
        if zstd:
            r["zstd -19 --long"] = T.cli(lambda i, o: [zstd, "-q", "-19", "--long=27", "-T8", "--no-check", str(i), "-o", str(o)],
                                         lambda o, b: [zstd, "-q", "-d", "--long=27", str(o), "-o", str(b)], raw, ".zst", d)
    return r


def sysctl(k):
    return subprocess.run(["sysctl", "-n", k], capture_output=True, text=True).stdout.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True, help="dir with <part>/<input> files and <part>/_order.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--part", choices=("enwik8", "pairlogs"), required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    import brotli
    d = Path(a.inputs, a.part)
    names = json.load(open(d / "_order.json"))
    x = {n: (d / n).read_bytes() for n in names}
    paq = os.environ.get("PAQ8PX"); zstd = os.environ.get("ZSTD") or shutil.which("zstd")
    skipped = ([] if paq and os.path.exists(paq) else ["paq8px -8L", "paq8px -8LT"]) + ([] if zstd else ["zstd -19 --long"])
    res = dict(part=a.part, set={"enwik8": "enwik8_long-1m", "pairlogs": "pairlogs_long-1m"}[a.part], size="1m", config="classical",
               cpu=sysctl("machdep.cpu.brand_string"), host=platform.node(), workers=a.workers, cores=os.cpu_count(),
               cores_p=int(sysctl("hw.perflevel0.physicalcpu") or 0), cores_e=int(sysctl("hw.perflevel1.physicalcpu") or 0),
               slurm_jobs=["local"], skipped=skipped,
               versions=dict(python=platform.python_version(), brotli=brotli.__version__, zlib=zlib.ZLIB_RUNTIME_VERSION,
                             machine=platform.machine(), macos=platform.mac_ver()[0]), files={})
    out = Path(a.out, f"{a.part}.json"); out.parent.mkdir(parents=True, exist_ok=True)
    t = time.perf_counter()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for name, r in zip(x, ex.map(_one, x.values())):
            res["files"][name] = dict(bytes=len(x[name]), methods=r)
            print(time.strftime("%H:%M:%S"), name, {m: round(len(x[name]) / v["bytes"], 3) for m, v in r.items()}, flush=True)
            out.write_text(json.dumps(res, indent=1))
    res.update(wall_s=time.perf_counter() - t, done=True)
    out.write_text(json.dumps(res, indent=1))
    print("wrote", out, "wall", round(res["wall_s"], 1), "s; skipped", skipped, flush=True)


if __name__ == "__main__":
    main()
