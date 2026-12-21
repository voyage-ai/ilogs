"""Where the time goes in a GB archive on one H100, at steady state: zip (torch.profiler over compress_archive) and unzip (the
engine's own sampler, ILOGS_ENGINE_PROF: unzip chunks 4-6, when every slot is busy), per CUDA kernel, grouped. One version, one
set, mask on or off (arm "mk" or "mk/m0"). Writes data/benchmarks/results/v15_gb/prof_<version>_<set>_<arm>.json.
Run: ILOGS_ENGINE_PROF=1 .venv/bin/python data/benchmarks/gb_engine_prof.py VERSION SET MB ARM"""
import collections, json, os, sys, time
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
import gb_header_probe as G  # noqa: E402
from ilogs.archive import gb as gb_archive  # noqa: E402
from ilogs_research import versions  # noqa: E402
from ilogs.engine.coder import EngineCoder  # noqa: E402

ver, gset, mb, arm = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
V = versions.VERSIONS[ver]; A = dict(V.get("archive", {}))
A["vmask"] = "m0" not in arm.split("/")
c = EngineCoder(V["model"], **dict(V["coder"], **({"segment": int(os.environ["GB_SEGMENT"])} if os.environ.get("GB_SEGMENT") else {})))
x = [d.decode("utf-8", "replace") for d in G.docs(gset, int(mb * (1 << 20)))]
c.decompress_many(c.compress_many(["hello\n" * 50]))


def group(name):
    n = name.lower()
    for k, keys in (("attention", ("iattn", "attn", "isk", "k4")), ("head + CDF", ("ihead", "head", "cdf", "search")),
                    ("GEMM", ("igemm", "gemm", "mm", "matmul")), ("norm / rope / quant", ("norm", "rope", "quant", "qk")),
                    ("draft", ("draft",)), ("range coder", ("range", "enc", "dec"))):
        if any(t in n for t in keys):
            return k
    return "other"


def table(events):
    K = collections.defaultdict(float)
    for name, t in events:
        K[name[:80]] += t
    tot = sum(K.values()) or 1.0
    gr = collections.defaultdict(float)
    for k, v in K.items():
        gr[group(k)] += v
    return dict(total_s=tot, groups={k: round(v / tot, 4) for k, v in sorted(gr.items(), key=lambda kv: -kv[1])},
                top=[(k, round(v / tot, 4)) for k, v in sorted(K.items(), key=lambda kv: -kv[1])[:25]])


from torch.profiler import profile, ProfilerActivity  # noqa: E402
torch.cuda.synchronize(); t = time.time()
with profile(activities=[ProfilerActivity.CUDA]) as pz:
    a = gb_archive.compress_archive(c, x, **A); torch.cuda.synchronize()
zip_s = time.time() - t
zev = [(e.key, (getattr(e, "device_time_total", 0) or 0) / 1e6) for e in pz.key_averages()]
st = dict(c.archive_stats)
t = time.time(); y = gb_archive.decompress_archive(c, a); torch.cuda.synchronize(); unzip_s = time.time() - t
uev = [(k, v) for k, v in (c.stats.get("prof") or {}).items()]
uev = [(k, v if isinstance(v, (int, float)) else v[0]) for k, v in uev]
res = dict(version=ver, set=gset, mb=mb, arm=arm, bytes=sum(len(s.encode()) for s in x), ratio=sum(len(s.encode()) for s in x) / len(a),
           roundtrip=y == x, zip_s=zip_s, unzip_s=unzip_s, slots=c.slots, present_ids=st.get("present_ids"), mask_bytes=st.get("mask_bytes"),
           zip=table(zev), unzip=table(uev), unzip_stats={k: c.stats.get(k) for k in ("steady_s", "steady_tokens", "tokens_total", "drain_s")})
print(json.dumps({k: v for k, v in res.items() if k not in ("zip", "unzip")}))
print("zip groups", res["zip"]["groups"]); print("unzip groups", res["unzip"]["groups"])
for k, v in res["unzip"]["top"][:12]:
    print("  U", v, k)
for k, v in res["zip"]["top"][:12]:
    print("  Z", v, k)
out = ROOT / "data/benchmarks/results/v15_gb"
json.dump(res, open(out / f"prof_{ver}_{gset}_{arm.replace('/', '-')}{os.environ.get('PROF_TAG', '')}.json", "w"), indent=1)  # PROF_TAG: an A/B arm
