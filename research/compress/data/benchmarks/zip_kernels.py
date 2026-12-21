"""Zip on the GPU, kernel by kernel, and the score shifts of the attention rows (v17 engine work, report 01b Sec. 10.5).
1. One v14 zip of a 1 GB probe set's first MB under torch.profiler: CUDA time per kernel name and share of the GPU-busy time,
   tokens/s and the int8 MAC rate of the GEMMs (2 x 0.44 G MACs per token from the weight shapes).
2. Histogram per layer of each attention row's score shift esh = SH (+8 with K4) - qe (int-v3 int8 q): an int16 score scratch
   would be exact only for rows with esh <= 6.
Writes data/benchmarks/results/v17_engine/zip_kernels_<set>.json. Run: .venv/bin/python data/benchmarks/zip_kernels.py SET MB"""
import json, os, sys, time
from collections import defaultdict
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
import gb_header_probe as G  # noqa: E402
from ilogs.engine import intv3 as engine_intv3  # noqa: E402
from ilogs_research import versions  # noqa: E402
from ilogs.engine.coder import EngineCoder  # noqa: E402

gset, mb = sys.argv[1], float(sys.argv[2])
V = versions.VERSIONS["ilogs-gpu-v14"]
c = EngineCoder(V["model"], **V["coder"])
x = [d.decode("utf-8", "replace") for d in G.docs(gset, int(mb * (1 << 20)))]
c.compress_many(x[:2])
torch.cuda.synchronize(); t = time.time(); c.compress_many(x); torch.cuda.synchronize(); wall = time.time() - t
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
    c.compress_many(x); torch.cuda.synchronize()
k = defaultdict(float)
for e in prof.key_averages():
    tt = getattr(e, "device_time_total", 0) or 0
    if tt:
        k[e.key[:70]] += tt / 1e6
tot = sum(k.values())
top = sorted(k.items(), key=lambda a: -a[1])[:25]
engine_intv3.ESH_HIST = {}
c.compress_many(x)
hist = {int(i): h.tolist() for i, h in engine_intv3.ESH_HIST.items()}
summ = {}
for i, h in hist.items():
    n = sum(h)
    summ[i] = dict(rows=n, le0=sum(h[:65]) / n, le6=sum(h[:71]) / n, median=next(e - 64 for e in range(128) if sum(h[:e + 1]) >= n / 2))
res = dict(set=gset, mb=mb, version="ilogs-gpu-v14", job=os.environ.get("SLURM_JOB_ID"), zip_wall_s=wall, gpu_busy_s=tot,
           kernels=[dict(name=n, s=round(s, 3), share=round(s / tot, 4)) for n, s in top], esh_hist=hist, esh_summary=summ)
print(json.dumps(dict(wall=wall, busy=tot, top=res["kernels"][:12], esh=summ), indent=0))
out = ROOT / "data/benchmarks/results/v17_engine"; out.mkdir(parents=True, exist_ok=True)
json.dump(res, open(out / f"zip_kernels_{gset}.json", "w"), indent=1)
