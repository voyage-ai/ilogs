"""Cross-platform benchmark of the ilogs-int-v1 compressor (xplat/xzip.py), one result directory per machine and
device: xplat/results/bench/<machine>_<device>/.

  python xplat/bench_xplat.py env   --machine mac --device mps   # gemm exactness, logits/bounds hashes, tests -> env.json
  python xplat/bench_xplat.py run   --machine mac --device mps [--sets loghub-10k ...] [--S 256 512 1024]
  python xplat/bench_xplat.py cross --machine mac --device mps   # decode the other machines' .ilx files -> cross.json

run: for each dataset set (data/benchmarks/datasets.py) and segment length S, compress every file of the set (the
segments of all files share prefill batches; each file gets its own ILX1 container), decompress them all (shared
lockstep batches), check the round trip, and write <set>.json (one per set; S values already present are skipped)
plus the containers under ilx/<set>/S<S>/<file>.ilx (small, committed so other machines can decode them).
Times: wall clock of compress_many / decompress_many incl. tokenization, model load excluded, one run.
cross: for every other <machine>_<device> directory, compare its containers with ours byte for byte; containers that
differ are decoded here and checked against the input text.
"""
import argparse, datetime, hashlib, json, os, platform, subprocess, sys, time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "data", "benchmarks"))
import datasets as D  # noqa: E402
import xzip  # noqa: E402
from intmodel import IntModel  # noqa: E402

RES = os.path.join(HERE, "results", "bench")
SETS = ["loghub-10k", "swe_chat-10k", "pairlogs-10k", "enwik8-10k"]


def now_et():
    try:
        from zoneinfo import ZoneInfo
        return datetime.datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d %H:%M ET")
    except Exception:
        return datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")


def cpu_name():
    try:
        if sys.platform == "darwin":
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor()


def git_commit():
    try:
        return subprocess.check_output(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:        # e.g. git refuses the checkout on a compute node: sbatch --export=ALL,XPLAT_COMMIT=...
        return os.environ.get("XPLAT_COMMIT")


def env_info(device):
    e = dict(host=platform.node(), os=f"{platform.system()} {platform.release()}", cpu=cpu_name(),
             cores=os.cpu_count(), torch_threads=torch.get_num_threads(), torch=torch.__version__,
             python=platform.python_version(), device=device, date=now_et(), commit=git_commit())
    if device == "cuda":
        e["gpu"] = torch.cuda.get_device_name(0)
    elif device == "mps":
        e["gpu"] = cpu_name() + " GPU (MPS)"
    if os.environ.get("SLURM_JOB_ID"):
        e["slurm_job"] = os.environ["SLURM_JOB_ID"]
    return e


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def outdir(a):
    d = os.path.join(RES, f"{a.machine}_{a.device}" + (f"_{a.tag}" if a.tag else ""))
    os.makedirs(d, exist_ok=True)
    return d


def load_model(device):
    import selfcheck
    m = IntModel(device, path=os.path.join(xzip.model_dir(), "model.safetensors"))
    selfcheck.ensure(m)                               # raise rather than fall back: a bench measures one path
    return m


def sha(b):
    return hashlib.sha256(b).hexdigest()


# ---------------------------------------------------------------------------------------------- env
def cmd_env(a):
    import gemm_exact_check as G, test_int as T
    d = outdir(a)
    out = dict(env=env_info(a.device))
    want = {"cpu": ["numpy", "torch-cpu"], "cuda": ["torch-cuda"], "mps": ["torch-mps", "mlx-cpu", "mlx-gpu"]}[a.device]
    out["gemm"] = G.run(only=want)
    ns = argparse.Namespace(device=a.device, attn=None, generic=False, no_decode=False)
    out["hash"] = T.cmd_hash(ns)
    out["tests"] = {}
    for t in T.TESTS:
        t0 = time.time()
        try:
            t(a.device); ok = True
        except Exception as ex:  # record and go on, so one failure does not hide the others
            ok = f"{type(ex).__name__}: {ex}"
        out["tests"][t.__name__] = dict(ok=ok, s=round(time.time() - t0, 2))
        print(t.__name__, ok, flush=True)
    json.dump(out, open(os.path.join(d, "env.json"), "w"), indent=1)


# ---------------------------------------------------------------------------------------------- run
def cmd_run(a):
    d = outdir(a)
    model = load_model(a.device)
    for s in a.sets:
        fn = os.path.join(d, f"{s}.json")
        res = json.load(open(fn)) if os.path.exists(fn) else dict(set=s, machine=a.machine, device=a.device, rows={})
        texts = D.texts(s)
        for S in a.S:
            if str(S) in res["rows"] and not a.force:
                print(f"skip {s} S={S} (exists)")
                continue
            names, datas = list(texts), list(texts.values())
            sync(a.device); t0 = time.time()
            blobs = xzip.compress_many(datas, model, S, a.batch)
            sync(a.device); t1 = time.time()
            outs = xzip.decompress_many(blobs, model, a.unzip_batch)
            sync(a.device); t2 = time.time()
            files = []
            bd = os.path.join(d, "ilx", s, f"S{S}")
            os.makedirs(bd, exist_ok=True)
            for n, x, b, o in zip(names, datas, blobs, outs):
                open(os.path.join(bd, n + ".ilx"), "wb").write(b)
                files.append(dict(file=n, bytes=len(x), compressed=len(b), tokens=sum(xzip._parse(b)[1]),
                                  sha256=sha(b), roundtrip=o == x))
            raw, comp = sum(f["bytes"] for f in files), sum(f["compressed"] for f in files)
            res["rows"][str(S)] = dict(S=S, batch=a.batch, unzip_batch=a.unzip_batch, attn=model.attn, bytes=raw, compressed=comp, ratio=raw / comp,
                                       tokens=sum(f["tokens"] for f in files), zip_s=t1 - t0, unzip_s=t2 - t1,
                                       roundtrip=all(f["roundtrip"] for f in files),
                                       sha256=sha(b"".join(blobs)), files=files, env=env_info(a.device))
            r = res["rows"][str(S)]
            print(f"{s} S={S}: ratio {r['ratio']:.3f} zip {r['zip_s']:.1f}s unzip {r['unzip_s']:.1f}s "
                  f"roundtrip {r['roundtrip']} sha {r['sha256'][:12]}", flush=True)
            json.dump(res, open(fn, "w"), indent=1)


# ---------------------------------------------------------------------------------------------- cross
def cmd_cross(a):
    d = outdir(a)
    me = os.path.basename(d)
    fn = os.path.join(d, "cross.json")
    res = json.load(open(fn)) if os.path.exists(fn) else {}
    model = None
    for src in sorted(os.listdir(RES)):
        if src == me or not os.path.isdir(os.path.join(RES, src, "ilx")) or (a.src and a.src not in src):
            continue
        for s in sorted(os.listdir(os.path.join(RES, src, "ilx"))):
            if s not in a.sets:
                continue
            texts = D.texts(s)
            for Sd in sorted(os.listdir(os.path.join(RES, src, "ilx", s))):
                if int(Sd[1:]) not in a.S:
                    continue
                key = f"{src}/{s}/{Sd}"
                if key in res and not a.force:
                    continue
                names = sorted(f[:-4] for f in os.listdir(os.path.join(RES, src, "ilx", s, Sd)))
                theirs = [open(os.path.join(RES, src, "ilx", s, Sd, n + ".ilx"), "rb").read() for n in names]
                mine_p = [os.path.join(d, "ilx", s, Sd, n + ".ilx") for n in names]
                identical = all(os.path.exists(p) and open(p, "rb").read() == t for p, t in zip(mine_p, theirs))
                r = dict(identical_to_ours=identical, decoded_here=False, roundtrip=None)
                if not identical or a.decode_all:
                    model = model or load_model(a.device)
                    t0 = time.time()
                    try:
                        outs = xzip.decompress_many(theirs, model, a.unzip_batch)
                        r.update(decoded_here=True, unzip_s=time.time() - t0,
                                 roundtrip=all(o == texts[n] for n, o in zip(names, outs)))
                    except ValueError as e:                   # v2 containers raise on any mismatch
                        r.update(decoded_here=True, roundtrip=False, error=f"{type(e).__name__}: {e}"[:300])
                res[key] = r
                print(key, r, flush=True)
                json.dump(res, open(fn, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["env", "run", "cross"])
    ap.add_argument("--machine", required=True, help="e.g. mac, linux-login, linux-h100")
    ap.add_argument("--device", required=True, choices=["cpu", "cuda", "mps"])
    ap.add_argument("--sets", nargs="+", default=SETS)
    ap.add_argument("--S", nargs="+", type=int, default=[256, 512, 1024])
    ap.add_argument("--batch", type=int, default=64, help="zip: segments per prefill batch")
    ap.add_argument("--unzip-batch", type=int, default=512, help="unzip: segments decoded in lockstep (also capped by the KV budget, xzip.kv_batch)")
    ap.add_argument("--tag", default="", help="result dir suffix: bench/<machine>_<device>_<tag>")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--decode-all", action="store_true", help="cross: also decode containers identical to ours")
    ap.add_argument("--src", default="", help="cross: only result dirs whose name contains this (e.g. _v10)")
    a = ap.parse_args()
    if a.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    {"env": cmd_env, "run": cmd_run, "cross": cmd_cross}[a.cmd](a)
