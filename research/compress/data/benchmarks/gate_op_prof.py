"""Which torch ops make the gated unzip step's small kernels (report 01b, Table 0b fused gate): zips SET's first MB megabytes
as a GB archive (version's mask/vpack/marker, no gains), then unzips it; replays STEP0 .. STEP0 + N - 1 of the step graph run
eagerly (the same step() the graph captured) under torch.profiler with Python stacks. Every CUDA kernel is attributed to its
op and its first call site in ilogs/ (file:line). Prints and writes per-site / per-kernel device time and launch counts per step,
plus the round trip. Writes data/benchmarks/results/v15_gb/opprof_<version>_<set><tag>.json.
Run: .venv/bin/python data/benchmarks/gate_op_prof.py VERSION SET MB [STEP0 N]   (GB_SEGMENT=4096; GB_TAG names the arm)"""
import collections, json, os, re, sys, time
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
import gb_header_probe as G  # noqa: E402
from ilogs.archive import gb as gb_archive  # noqa: E402
from ilogs_research import versions  # noqa: E402
from ilogs.engine import coder as E  # noqa: E402
from torch.profiler import profile, ProfilerActivity  # noqa: E402

ver, gset, mb = sys.argv[1], sys.argv[2], float(sys.argv[3])
STEP0, N = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (240, 8)
V = versions.VERSIONS[ver]; A = {k: v for k, v in V.get("archive", {}).items() if k != "gains"}
c = E.EngineCoder(V["model"], **dict(V["coder"], **({"segment": int(os.environ["GB_SEGMENT"])} if os.environ.get("GB_SEGMENT") else {})))
x = [d.decode("utf-8", "replace") for d in G.docs(gset, int(mb * (1 << 20)))]
c.decompress_many(c.compress_many(["hello\n" * 50]))

REC = dict(n=0, prof=None, R=None)


class Wrap:  # graph.replay() -> the eager step() for replays STEP0 .. STEP0 + N - 1, under the profiler
    def __init__(self, gr):
        self.gr, self.g = gr, gr["graph"]

    def replay(self):
        i = REC["n"]; REC["n"] += 1
        if STEP0 <= i < STEP0 + N:
            if i == STEP0:
                torch.cuda.synchronize()
                REC["prof"] = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], with_stack=True, record_shapes=False)
                REC["prof"].__enter__(); REC["R"] = len(self.gr["row_slot"])
            self.gr["step"]()
            if i == STEP0 + N - 1:
                torch.cuda.synchronize(); REC["prof"].__exit__(None, None, None)
        else:
            self.g.replay()


_orig = E.EngineCoder._graph_gate


def _gg(self, R, g, st, dr):
    gr = _orig(self, R, g, st, dr)
    if "graph" in gr and not isinstance(gr["graph"], Wrap):
        gr["graph"] = Wrap(gr)
    return gr


E.EngineCoder._graph_gate = _gg
a = gb_archive.compress_archive(c, x, 64, 192, None, vmask=A.get("vmask", True), marker=A.get("marker"),
                                **{k: v for k, v in A.items() if k in ("vmask_min_tokens", "vmask_max_frac", "vpack")})
REC["n"] = 0
t = time.time(); y = gb_archive.decompress_archive(c, a); torch.cuda.synchronize(); unzip_s = time.time() - t
assert REC["prof"] is not None, f"only {REC['n']} replays"


PYF = re.compile(r"(ilogs/[\w/]+\.py)\((\d+)\)")


def site(e):  # the innermost ilogs/ Python frame above the op (with_stack records frames as parent events)
    while e is not None:
        m = PYF.search(e.name)
        if m:
            return f"{m.group(1).replace('ilogs/', '', 1)}:{m.group(2)}"
        e = e.cpu_parent
    return "?"


def top_op(e):  # the outermost aten op (the op the Python line called)
    name = e.name
    while e.cpu_parent is not None and e.cpu_parent.name.startswith("aten::"):
        e = e.cpu_parent; name = e.name
    return name


by_site, by_kernel = collections.defaultdict(lambda: [0.0, 0]), collections.defaultdict(lambda: [0.0, 0])
for e in REC["prof"].events():
    if e.device_type.name == "CUDA":  # every kernel (aten, Triton, memsets): time and launches by name
        kn = e.name[:70]
        by_kernel[kn][0] += e.time_range.elapsed_us(); by_kernel[kn][1] += 1
        continue
    ks = getattr(e, "kernels", None) or []
    if not ks or not e.name.startswith("aten::"):
        continue
    s, op = site(e), top_op(e)
    for k in ks:  # aten kernels by the op and the ilogs/ line that called it
        by_site[(s, op)][0] += k.duration; by_site[(s, op)][1] += 1
tot = sum(v[0] for v in by_kernel.values())
nl = sum(v[1] for v in by_kernel.values())
aten = sum(v[0] for v in by_site.values())
res = dict(aten_ms_per_step=round(aten / 1000 / N, 3), aten_launches_per_step=round(sum(v[1] for v in by_site.values()) / N, 1), version=ver, set=gset, mb=mb, R=REC["R"], steps=N, step0=STEP0, roundtrip=y == x, unzip_s=round(unzip_s, 2),
           ratio=sum(len(s.encode()) for s in x) / len(a),
           eager_device_ms_per_step=round(tot / 1000 / N, 3), launches_per_step=round(nl / N, 1),
           sites=[dict(site=k[0], op=k[1], ms_per_step=round(v[0] / 1000 / N, 4), launches_per_step=round(v[1] / N, 2), share=round(v[0] / aten, 4))
                  for k, v in sorted(by_site.items(), key=lambda kv: -kv[1][0])],
           kernels=[dict(kernel=k, ms_per_step=round(v[0] / 1000 / N, 4), launches_per_step=round(v[1] / N, 2), share=round(v[0] / tot, 4))
                    for k, v in sorted(by_kernel.items(), key=lambda kv: -kv[1][0])])
print(json.dumps({k: v for k, v in res.items() if k not in ("sites", "kernels")}))
for r in res["sites"][:90]:
    print(f"  {r['ms_per_step']:8.4f} ms {r['launches_per_step']:6.1f} launches  {r['site']:40s} {r['op']}")
print("kernels")
for r in res["kernels"][:40]:
    print(f"  {r['ms_per_step']:8.4f} ms {r['launches_per_step']:6.1f}  {r['kernel']}")
out = ROOT / "data/benchmarks/results/v15_gb"
json.dump(res, open(out / f"opprof_{ver}_{gset}{os.environ.get('GB_TAG', '')}.json", "w"), indent=1)
