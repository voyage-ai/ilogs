"""Where does zip wall time go? Times each stage of EngineCoder.compress_many (v14 settings) on sessions of a 1 GB probe set
by wrapping the stage functions (hoist, tokenize, dedup, n3 cuts, GPU bounds); the rest is list building plus the CPU range
encode. Zip only, one run per size after a warm-up. Writes data/benchmarks/results/v17_engine/zip_profile_<set>.json.
Run: .venv/bin/python data/benchmarks/zip_profile.py SET MB [MB ...]"""
import json, os, sys, time
from collections import defaultdict
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
import gb_header_probe as G  # noqa: E402
from ilogs.archive import dedup as D
from ilogs.archive import hoist as H
from ilogs.engine import vllm_coder as VC  # noqa: E402
from ilogs_research import versions  # noqa: E402
from ilogs.engine.coder import EngineCoder  # noqa: E402

T = defaultdict(float)


def timed(name, f, sync=False):
    def w(*a, **k):
        if sync:
            torch.cuda.synchronize()
        t = time.time(); r = f(*a, **k)
        if sync:
            torch.cuda.synchronize()
        T[name] += time.time() - t
        return r
    return w


D.dedup = timed("dedup", D.dedup)
H.hoist = timed("hoist", H.hoist)
VC.hoist_mod.hoist = H.hoist
EngineCoder.encode_texts = timed("tokenize", EngineCoder.encode_texts)
EngineCoder._n3_cuts = timed("n3_cuts", EngineCoder._n3_cuts)
EngineCoder._zip_bounds = timed("gpu_bounds", EngineCoder._zip_bounds, sync=True)

gset, sizes = sys.argv[1], [float(x) for x in sys.argv[2:]]
V = versions.VERSIONS["ilogs-gpu-v14"]
c = EngineCoder(V["model"], **V["coder"])
c.compress_many(["hello\n" * 50])
res = dict(set=gset, version="ilogs-gpu-v14", gpu=torch.cuda.get_device_name(), cpus=len(os.sched_getaffinity(0)),
           job=os.environ.get("SLURM_JOB_ID"), runs=[])
for mb in sizes:
    x = [d.decode("utf-8", "replace") for d in G.docs(gset, int(mb * (1 << 20)))]
    T.clear(); torch.cuda.synchronize(); t = time.time()
    b = c.compress_many(x); torch.cuda.synchronize(); wall = time.time() - t
    st = dict(T); st["encode_and_lists"] = wall - sum(st.values())
    r = dict(mb=mb, bytes=sum(map(len, x)), wall_s=wall, ratio=sum(map(len, x)) / sum(map(len, b)), stages={k: round(v, 2) for k, v in st.items()},
             share={k: round(v / wall, 3) for k, v in st.items()})
    print(json.dumps(r), flush=True); res["runs"].append(r)
out = ROOT / "data/benchmarks/results/v17_engine"; out.mkdir(parents=True, exist_ok=True)
json.dump(res, open(out / f"zip_profile_{gset}.json", "w"), indent=1)
