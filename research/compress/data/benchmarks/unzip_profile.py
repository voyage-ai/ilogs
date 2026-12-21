"""Where unzip time goes in the int-v3 engine (EngineCoder with v13's coder settings and the int-v3 probe model): one
zip, then one unzip under torch.profiler. CUDA time per kernel (grouped by name), the GPU busy share of wall time
(1 - busy = host overhead, syncs, CPU range coding), and the step count. Writes
data/benchmarks/results/v17_engine/profile_<part>_<seg>.json. Run: .venv/bin/python data/benchmarks/unzip_profile.py PART SIZE SEG"""
import collections, json, sys, time
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
from long_bench import inputs  # noqa: E402
from ilogs_research.minify import minify_exact  # noqa: E402
from ilogs_research import versions  # noqa: E402
from ilogs.engine.coder import EngineCoder  # noqa: E402

part, sz, seg = sys.argv[1], sys.argv[2], int(sys.argv[3])
import os  # noqa: E402
VER = os.environ.get("PROF_VERSION")  # e.g. ilogs-gpu-v15.3: that version's model and coder; default v13's coder on the int-v3 probe
if VER:
    V = versions.VERSIONS[VER]; MODEL = V["model"]; CO = dict(V["coder"], segment=seg)
else:
    MODEL = "/data20/chandan.singh/runs/lp03_ft/v14_p1_v12"
    CO = dict(versions.VERSIONS["ilogs-gpu-v13"]["coder"], int_model="/data20/chandan.singh/models/ilogs-int-v3-probe/model.safetensors", segment=seg)
x = [minify_exact(t)[0].decode() for t in inputs(part, sz).values()]
c = EngineCoder(MODEL, **CO)
c.decompress_many(c.compress_many(["hello\n" * 50]))
b = c.compress_many(x)
torch.cuda.synchronize(); t = time.time(); y = c.decompress_many(b); torch.cuda.synchronize(); plain = time.time() - t
assert y == x
acts = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
with torch.profiler.profile(activities=acts) as prof:
    t = time.time(); c.decompress_many(b); torch.cuda.synchronize(); wall = time.time() - t
K = collections.defaultdict(lambda: [0.0, 0])
busy = []
for e in prof.events():
    if e.device_type == torch.autograd.DeviceType.CUDA:
        K[e.name[:90]][0] += e.device_time_total / 1e6 if hasattr(e, "device_time_total") else e.cuda_time_total / 1e6
        K[e.name[:90]][1] += 1
        busy.append((e.time_range.start, e.time_range.end))
busy.sort(); tot, end = 0.0, -1
for a, z in busy:
    if z > end:
        tot += z - max(a, end); end = z
gpu = sum(v[0] for v in K.values())
top = sorted(K.items(), key=lambda kv: -kv[1][0])[:40]
res = dict(part=part, size=sz, segment=seg, unzip_s=plain, profiled_wall_s=wall, gpu_busy_s=tot / 1e6, gpu_busy_share=tot / 1e6 / wall,
           kernel_s=gpu, kernels={k: dict(s=round(v[0], 3), share=round(v[0] / gpu, 4), calls=v[1]) for k, v in top},
           stats={k: v for k, v in getattr(c, "stats", {}).items() if isinstance(v, (int, float))})
print(json.dumps({k: v for k, v in res.items() if k != "kernels"}, indent=0))
for k, v in top[:25]:
    print(f"{v[0]:8.2f} s {100 * v[0] / gpu:5.1f}% {v[1]:8d}  {k}")
out = ROOT / "data/benchmarks/results/v17_engine"; out.mkdir(parents=True, exist_ok=True)
json.dump(res, open(out / f"profile_{part}_{seg}{('_' + VER) if VER else ''}.json", "w"), indent=1)
