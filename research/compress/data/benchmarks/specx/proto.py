"""specx task 4: the CPU-drafter prototype (research/compress/ilogs_research/specx/engine.SpecXCoder) on held-out GB archives, 1 GPU, 8 CPU workers.

One coder (ilogs-gpu-v16.8-l18-s8k's config) zips the set once (gb_archive.compress_archive with the version's archive
options: vocabulary mask, splice marker, per-archive gains), then unzips the same blob several times in the same job:
  base          EngineCoder._decode_spec (today: GPU n-gram chain, spec 3, spec_adapt)
  gpu r<x>      SpecXCoder without the CPU drafter (GPU chain scored per order, global budget of x rows per slot)
  cpu r<x>      SpecXCoder with the CPU drafter (8 worker processes) and a budget of x rows per slot
Each arm: unzip wall time (model load excluded), steady tok/s, accepted drafts and rows per slot-step, sha256 of the
decoded texts vs the input (exactness), CPU worker busy time and host time per chunk.
Writes data/benchmarks/results/specx/proto/<set>.json. Run: .venv/bin/python -P data/benchmarks/specx/proto.py SET [MB] [ARMS, e.g. base,cpu:3.0]
"""
import hashlib, json, os, sys, time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
import gb_header_probe as G  # noqa: E402
from ilogs.archive import gb as gb_archive  # noqa: E402
from ilogs_research import versions  # noqa: E402
from ilogs.engine.coder import EngineCoder  # noqa: E402
from ilogs_research.specx.engine import SpecXCoder  # noqa: E402

VER = "ilogs-gpu-v16.8-l18-s8k"
gset = sys.argv[1]
mb = float(sys.argv[2]) if len(sys.argv) > 2 else 64
ARMS = (sys.argv[3] if len(sys.argv) > 3 else "base,gpu:3.0,cpu:2.75,cpu:3.0,cpu:3.5,base").split(",")
V = versions.VERSIONS[VER]
cal = json.load(open(ROOT / "data/benchmarks/results/specx/gpu_chain_cal.json"))["cal"]
t0 = time.time()
c = SpecXCoder(V["model"], gcal=cal, **V["coder"])
x = [d.decode("utf-8", "replace") for d in G.docs(gset, int(mb * (1 << 20)))]
nb = sum(len(t.encode()) for t in x)
sha_in = hashlib.sha256("\0".join(x).encode()).hexdigest()[:16]
c.decompress_many(c.compress_many(["hello\n" * 50]))
load_s = time.time() - t0
arch = {k: v for k, v in V["archive"].items()}
torch.cuda.synchronize(); t = time.time()
blob = gb_archive.compress_archive(c, x, **arch)
torch.cuda.synchronize(); zip_s = time.time() - t
res = dict(doc=__doc__, set=gset, mb=mb, version=VER, bytes=nb, inputs=len(x), out_bytes=len(blob), ratio=nb / len(blob), zip_s=round(zip_s, 1),
           load_s=round(load_s, 1), sha_in=sha_in, job=os.environ.get("SLURM_JOB_ID"), gpu=torch.cuda.get_device_name(0),
           cpus=len(os.sched_getaffinity(0)), arms=[])
print(json.dumps({k: v for k, v in res.items() if k != "doc"}), flush=True)
out = ROOT / "data/benchmarks/results/specx/proto"; out.mkdir(parents=True, exist_ok=True)
for arm in ARMS:
    kind, _, rv = arm.partition(":")
    c._use_base = kind == "base"
    c.use_cpu = kind == "cpu"
    if rv:
        c.ravg = float(rv)
    c.stats = {}
    c._pool = None  # a fresh graph pool per arm (reusing the pool after its graphs were freed hit a CUDACachingAllocator assert)
    torch.cuda.synchronize(); t = time.time()
    try:
        y = gb_archive.decompress_archive(c, blob)
        torch.cuda.synchronize(); un = time.time() - t
        sha = hashlib.sha256("\0".join(y).encode()).hexdigest()[:16]
        st = {k: v for k, v in c.stats.items() if k != "prof"}
        r = dict(arm=arm, unzip_s=round(un, 2), sha=sha, exact=sha == sha_in,
                 steady_tok_s=round(st.get("steady_tokens", 0) / st["steady_s"]) if st.get("steady_s") else None,
                 tok_s=round(st.get("tokens_total", 0) / st["unzip_gpu_s"]), stats=st)
    except Exception as e:  # noqa: BLE001
        import traceback; traceback.print_exc()
        r = dict(arm=arm, error=repr(e)[:300])
    res["arms"].append(r)
    print(json.dumps(r), flush=True)
    json.dump(res, open(out / f"{gset}.json", "w"), indent=1)
