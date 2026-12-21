"""Real 1 GB archive, end to end in fresh processes (plan step 1 of data/benchmarks/results/fable_overfit_critique.md Sec. 4).

    real_gb.py zip   SET VERSION SEGMENT REP   # fresh process: model load + read input + zip + write archive
    real_gb.py unzip SET VERSION SEGMENT REP   # fresh process: model load + read archive + unzip + sha / exact check

SET is a data/benchmarks/gb_header_probe.py set (gb_enwik9: the first 10^9 bytes of enwik9 in 1 MB inputs cut at line ends;
gb_loghub: the 01c Loghub GB archive, data/loghub/make_gb.py), read exactly as gb_archive_bench.py reads it (SET 1000 MB). The
coder is the version's (research/compress/ilogs_research/versions.py) with the segment set to SEGMENT and every archive option of the version (as
ilogs/api.py passes them). Times: wall seconds from the first line of this script (imports, CUDA init, model load, input read,
the archive call, output write), with the parts recorded; no warm-up call. Archives go to /data20 (ARCH_DIR). Each arm writes
data/benchmarks/results/real_gb_v202/<SET>_<version>_s<SEGMENT>_r<REP>.json (zip fields first, unzip fields added)."""
import time
T0 = time.time()
import hashlib, json, os, sys  # noqa: E402
from pathlib import Path  # noqa: E402
import torch  # noqa: E402
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
from ilogs.archive import gb as gb_archive  # noqa: E402
from ilogs_research import versions  # noqa: E402
from ilogs.engine.coder import EngineCoder  # noqa: E402

mode, gset, ver, seg, rep = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
API_OPTS = ("xz_pick",)  # archive options only ilogs/api.py reads (api.API_OPTS; the xz pick never fires on a 1 GB model archive)
ARCH_DIR = Path(os.environ.get("ARCH_DIR", "/data20/chandan.singh/runs/real_gb_v202"))
OUT = ROOT / "data/benchmarks/results/real_gb_v202"
ARCH_DIR.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
name = f"{gset}_{ver}_s{seg}_r{rep}"
arch, res = ARCH_DIR / f"{name}.ilga", OUT / f"{name}.json"
V = versions.VERSIONS[ver]
t = time.time()
c = EngineCoder(V["model"], **dict(V["coder"], segment=seg))
torch.cuda.synchronize(); load_s = time.time() - t
init_s = t - T0  # interpreter start to coder construction (imports, CUDA init)


def digest(xs):
    """sha256 of the inputs concatenated in order, and sha256 of their lengths (so input boundaries are checked too)"""
    return hashlib.sha256("".join(xs).encode()).hexdigest(), hashlib.sha256(json.dumps([len(x) for x in xs]).encode()).hexdigest()[:16]


if mode == "zip":
    import gb_header_probe as G
    t = time.time()
    x = [d.decode("utf-8", "replace") for d in G.docs(gset, int(float(os.environ.get("RGB_MB", "1000")) * (1 << 20)))]  # RGB_MB: smoke tests only
    read_s = time.time() - t
    nb = sum(len(s.encode()) for s in x)
    torch.cuda.synchronize(); t = time.time()
    a = gb_archive.compress_archive(c, x, **{k: v for k, v in V.get("archive", {}).items() if k not in API_OPTS})
    torch.cuda.synchronize(); zip_s = time.time() - t
    arch.write_bytes(a)
    total = time.time() - T0
    sha_in, len_sha = digest(x)
    r = dict(set=gset, version=ver, segment=seg, rep=rep, bytes=nb, inputs=len(x), archive_bytes=len(a), ratio=nb / len(a),
             sha=hashlib.sha256(a).hexdigest()[:16], in_sha256=sha_in, in_len_sha=len_sha,
             zip=dict(total_s=total, init_s=init_s, load_s=load_s, read_s=read_s, zip_s=zip_s, kv_gb=V["coder"].get("kv_gb"),
                      slots=getattr(c, "slots", None), stats={k: (round(v, 3) if isinstance(v, float) else v)
                                                                for k, v in dict(c.archive_stats).items() if not isinstance(v, (dict, list))}),
             host=os.uname().nodename, gpu=torch.cuda.get_device_name(), job=os.environ.get("SLURM_JOB_ID"),
             zip_end=time.strftime("%Y-%m-%d %H:%M:%S"))
    res.write_text(json.dumps(r, indent=1))
    print(json.dumps({k: r[k] for k in ("set", "version", "segment", "rep", "ratio", "sha")} | {"zip_min": total / 60}), flush=True)
else:
    r = json.loads(res.read_text())
    t = time.time(); a = arch.read_bytes(); read_s = time.time() - t
    torch.cuda.synchronize(); t = time.time()
    y = gb_archive.decompress_archive(c, a)
    torch.cuda.synchronize(); unzip_s = time.time() - t
    total = time.time() - T0
    sha_out, len_sha = digest(y)
    u = {k: c.stats.get(k) for k in ("drain_s", "unzip_steps", "unzip_gpu_s", "accepted_per_step", "steady_s", "steady_tokens",
                                     "tokens_total", "capture_s", "cap_slots")}
    r.update(restored_sha256=sha_out, exact=(sha_out == r["in_sha256"] and len_sha == r["in_len_sha"] and hashlib.sha256(a).hexdigest()[:16] == r["sha"]),
             unzip=dict(total_s=total, init_s=init_s, load_s=load_s, read_s=read_s, unzip_s=unzip_s, stats=u,
                        host=os.uname().nodename, job=os.environ.get("SLURM_JOB_ID")))
    r["J_min"] = (1.2 * r["zip"]["total_s"] + total) / 60
    res.write_text(json.dumps(r, indent=1))
    print(json.dumps({k: r[k] for k in ("set", "version", "segment", "rep", "ratio", "exact", "J_min")}
                     | {"zip_min": r["zip"]["total_s"] / 60, "unzip_min": total / 60}), flush=True)
