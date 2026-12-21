"""GPU idle map of one GB-archive zip and unzip (Fable overlap review, 2026-12-13; plan in results/fable_linux_overlap_plan.md).

No engine change: the script wraps functions from outside and reads CUDA timing events, so the archive bytes and the decode
schedule are the engine's own (a plain run of the same archive is timed first with --plain for the perturbation).
  phases   wall time before / inside / after EngineCoder._zip_bounds and ._decode_spec (prep, GPU pass, range coding and
           assembly; archive parse and start-up, decode, post-processing), each with the mean nvidia-smi utilization (100 ms).
  zip      a timing event at every eng.forward entry (A) and at every ngram_mix.ZipLazy.ready entry (B, the first host action
           of a call, right after the last call's bounds were queued): busy = A_i -> B_i+1, gap = B_i -> A_i on the GPU clock
           (gap = the GPU waiting for the host, plus the call's small gathers); host seconds inside ready() (waiting on drafts).
  unzip    a timing event before and after every CUDAGraph.replay: busy = one step's graph, gap = everything between two
           replays on the GPU clock (idle + the few host-launched kernels), in 20 bins of steps, split at the drain; host
           wall seconds in CpuDrafter.publish / pull, _cpu_rows_h2d, Stream.on_done and torch.cuda.Event.synchronize (the
           host waiting for the GPU = host slack) per bin; ILOGS_UNZIP_IDLE's own steady numbers alongside.
Run (one H100): GB_VERSION=ilogs-gpu-v20 [GB_SEGMENT=4096] .venv/bin/python data/benchmarks/overlap_prof.py SET MB [--plain]
Writes data/benchmarks/results/overlap_prof/<SET>_<MB>_<segment>.json."""
import bisect, datetime, hashlib, json, os, subprocess, sys, threading, time
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
import gb_header_probe as G  # noqa: E402
from ilogs.archive import gb as gb_archive
from ilogs.engine import ngram_mix
from ilogs.archive import unzip_stream  # noqa: E402
from ilogs_research import versions  # noqa: E402
from ilogs.engine import coder as EC  # noqa: E402
from ilogs.engine import cpu_draft as CD  # noqa: E402

gset, mb = sys.argv[1], float(sys.argv[2])
PLAIN = "--plain" in sys.argv
VER = os.environ.get("GB_VERSION", "ilogs-gpu-v20")
V = versions.VERSIONS[VER]
A = dict(V.get("archive", {}))
mf, mn, mk = A.pop("m_far", 48), A.pop("m_near", 128), A.pop("marker", None)
A.pop("size_tiers", None); A["fmt"] = 0  # the per-GB path (as GB_FMT0=1 in the benches)
kw = dict(V["coder"])
if os.environ.get("GB_SEGMENT"):
    kw["segment"] = int(os.environ["GB_SEGMENT"])

# ---- nvidia-smi sampler (utilization.gpu = share of the sample period with a kernel running)
util = []
uuid = "GPU-" + str(torch.cuda.get_device_properties(0).uuid)
smi = subprocess.Popen(["stdbuf", "-oL", "nvidia-smi", "-i", uuid, "--query-gpu=timestamp,utilization.gpu", "--format=csv,noheader,nounits", "-lms", "100"],
                       stdout=subprocess.PIPE, text=True)


def _smi():
    for l in smi.stdout:
        try:
            ts, u = l.rsplit(",", 1)
            util.append((datetime.datetime.strptime(ts.strip(), "%Y/%m/%d %H:%M:%S.%f").timestamp(), float(u)))
        except ValueError:
            pass


threading.Thread(target=_smi, daemon=True).start()


def umean(a, b):
    ts = [t for t, _ in util]
    x = [u for _, u in util[bisect.bisect_left(ts, a):bisect.bisect_right(ts, b)]]
    return round(sum(x) / len(x), 1) if x else None


# ---- hooks
ON = dict(zip=False, unzip=False)
marks, zA, zB, rep, host = {}, [], [], [], {}


def timed(cls, name, key):
    f = getattr(cls, name)

    def w(*a, **k):
        if not (ON["zip"] or ON["unzip"]):
            return f(*a, **k)
        t = time.time()
        try:
            return f(*a, **k)
        finally:
            host.setdefault(key, []).append((t, time.time() - t))
    setattr(cls, name, w)


def marked(cls, name, key):
    f = getattr(cls, name)

    def w(*a, **k):
        t = time.time()
        try:
            return f(*a, **k)
        finally:
            if ON["zip"] or ON["unzip"]:
                marks.setdefault(key, []).append((t, time.time()))
    setattr(cls, name, w)


marked(EC.EngineCoder, "_zip_bounds", "zip_bounds"); marked(EC.EngineCoder, "_decode_spec", "decode")
timed(CD.CpuDrafter, "publish", "publish"); timed(CD.CpuDrafter, "pull", "pull"); timed(EC.EngineCoder, "_cpu_rows_h2d", "rows_h2d")
timed(unzip_stream.Stream, "on_done", "on_done"); timed(torch.cuda.Event, "synchronize", "ev_sync")
_ready = ngram_mix.ZipLazy.ready


def ready(self, ci):
    if not ON["zip"]:
        return _ready(self, ci)
    e = torch.cuda.Event(enable_timing=True); e.record(); zB.append(e)
    t = time.time()
    r = _ready(self, ci)
    host.setdefault("nmix_ready", []).append((t, time.time() - t))
    return r


ngram_mix.ZipLazy.ready = ready
_replay = torch.cuda.CUDAGraph.replay


def replay(self):
    if not ON["unzip"]:
        return _replay(self)
    e0 = torch.cuda.Event(enable_timing=True); e0.record()
    _replay(self)
    e1 = torch.cuda.Event(enable_timing=True); e1.record()
    rep.append((time.time(), e0, e1))


torch.cuda.CUDAGraph.replay = replay

t0 = time.time()
c = EC.EngineCoder(V["model"], **kw)
c.decompress_many(c.compress_many(["hello\n" * 50]))
load_s = time.time() - t0
x = [d.decode("utf-8", "replace") for d in G.docs(gset, int(mb * (1 << 20)))]
nb = sum(len(t.encode()) for t in x)
zipf = lambda xs: gb_archive.compress_archive(c, xs, mf, mn, None, marker=mk, **A)  # noqa: E731
w, n = [], 0
for t in x:  # warm-up (kernel JIT) on the first 8 MiB
    w.append(t); n += len(t)
    if n >= 8 << 20:
        break
assert gb_archive.decompress_archive(c, zipf(w)) == w
out = dict(set=gset, mb=mb, version=VER, segment=kw["segment"], slots=c.slots, bytes=nb, load_s=round(load_s, 2), job=os.environ.get("SLURM_JOB_ID"),
           host=os.uname().nodename, gpu=torch.cuda.get_device_name(0))
sha = lambda a: hashlib.sha256(a).hexdigest()[:16]  # noqa: E731
if PLAIN:
    torch.cuda.synchronize(); t = time.time(); a0 = zipf(x); torch.cuda.synchronize(); out["plain_zip_s"] = round(time.time() - t, 2)
    c._graphs.clear(); torch.cuda.synchronize(); t = time.time(); y = gb_archive.decompress_archive(c, a0); torch.cuda.synchronize()
    out.update(plain_unzip_s=round(time.time() - t, 2), plain_sha=sha(a0), plain_roundtrip=y == x,
               plain_unzip_stats={k: c.stats.get(k) for k in ("drain_s", "steady_s", "unzip_gpu_s", "capture_s", "unzip_steps", "drain_steps")})
    del y

# ---- zip
fwd = c.eng.forward


def forward(*a_, **k_):
    if ON["zip"]:
        e = torch.cuda.Event(enable_timing=True); e.record(); zA.append((time.time(), e))
    return fwd(*a_, **k_)


c.eng.forward = forward
torch.cuda.synchronize(); ON["zip"] = True; tz0 = time.time()
a = zipf(x)
torch.cuda.synchronize(); tz1 = time.time(); ON["zip"] = False
del c.eng.forward
st = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in c.archive_stats.items() if not isinstance(v, (dict, list))}
zb0, zb1 = marks["zip_bounds"][0][0], marks["zip_bounds"][-1][1]
zin = sum(b_ - a_ for a_, b_ in marks["zip_bounds"])
Z = dict(zip_s=round(tz1 - tz0, 2), sha=sha(a), ratio=round(nb / len(a), 4), stats=st, zip_bounds_calls=len(marks["zip_bounds"]),
         prep_s=round(zb0 - tz0, 2), prep_util=umean(tz0, zb0), bounds_s=round(zin, 2), bounds_util=umean(zb0, zb1), tail_s=round(tz1 - zb1, 2),
         tail_util=umean(zb1, tz1), first_forward_after_s=round(zA[0][0] - zb0, 3) if zA else None, forward_calls=len(zA), ready_calls=len(zB),
         host_s={k: round(sum(d for _, d in v), 3) for k, v in host.items()})
if zA and len(zB) == len(zA):  # A_i (forward entry) and B_i (ready entry, before A_i) alternate: B_0 A_0 B_1 A_1 ...
    busy = [zA[i][1].elapsed_time(zB[i + 1]) for i in range(len(zA) - 1)]
    gap = [zB[i].elapsed_time(zA[i][1]) for i in range(len(zA))]
    gs = sorted(gap)
    Z.update(call_busy_ms=round(float(np.mean(busy)), 3), call_gap_ms=round(float(np.mean(gap)), 3), gap_share_pct=round(100 * sum(gap) / (sum(gap) + sum(busy)), 2),
             gap_ms_p50=round(gs[len(gs) // 2], 3), gap_ms_p99=round(gs[int(len(gs) * 0.99)], 3), gap_ms_max=round(gs[-1], 2),
             gap_over_5ms=dict(n=sum(g > 5 for g in gap), ms=round(sum(g for g in gap if g > 5), 1)), gpu_span_s=round(zA[0][1].elapsed_time(zA[-1][1]) / 1e3, 2))
out["zip"] = Z
marks.clear(); host.clear(); zA.clear(); zB.clear()

# ---- unzip
c._graphs.clear(); c.__dict__.pop("_slg", None); torch.cuda.empty_cache()
EC.UNZIP_IDLE = True
torch.cuda.synchronize(); ON["unzip"] = True; tu0 = time.time()
y = gb_archive.decompress_archive(c, a)
torch.cuda.synchronize(); tu1 = time.time(); ON["unzip"] = False
us = {k: c.stats.get(k) for k in ("drain_s", "drain_steps", "unzip_steps", "unzip_gpu_s", "accepted_per_step", "steady_s", "steady_tokens", "tokens_total",
                                   "capture_s", "cap_slots", "n_jobs", "slot_steps", "unzip_pipe", "cpu_draft", "syncs", "unzip_idle", "unzip_stream")}
d0, d1 = marks["decode"][0][0], marks["decode"][-1][1]
U = dict(unzip_s=round(tu1 - tu0, 2), roundtrip=y == x, stats=us, start_s=round(d0 - tu0, 2), start_util=umean(tu0, d0), decode_s=round(d1 - d0, 2),
         decode_util=umean(d0, d1), post_s=round(tu1 - d1, 2), post_util=umean(d1, tu1), first_replay_after_s=round(rep[0][0] - d0, 3), replays=len(rep))
nrep, nsteady = len(rep), (us["unzip_steps"] or 0) - (us["drain_steps"] or 0)
bz = np.array([e0.elapsed_time(e1) for _, e0, e1 in rep])
gp = np.array([rep[i][2].elapsed_time(rep[i + 1][1]) for i in range(nrep - 1)] + [0.0])
tw = np.array([t for t, _, _ in rep])
ht = {k: (np.array([t for t, _ in v]), np.array([d for _, d in v])) for k, v in host.items()}


def seg(i0, i1):
    if i1 <= i0:
        return None
    ta, tb = tw[i0], tw[i1 - 1]
    r = dict(steps=i1 - i0, wall_s=round(float(tb - ta), 2), busy_ms=round(float(bz[i0:i1].mean()), 3), gap_ms=round(float(gp[i0:i1].mean()), 3),
             gap_pct=round(100 * float(gp[i0:i1].sum() / (gp[i0:i1].sum() + bz[i0:i1].sum())), 2), util=umean(ta, tb))
    for k, (t_, d_) in ht.items():
        m = (t_ >= ta) & (t_ < tb)
        r[k + "_s"] = round(float(d_[m].sum()), 2)
    return r


U["steady"], U["drain"] = seg(0, nsteady), seg(nsteady, nrep)
edges = np.linspace(0, nrep, 21).astype(int)
U["bins"] = [dict(seg(int(a_), int(b_)), drain=bool(a_ >= nsteady)) for a_, b_ in zip(edges[:-1], edges[1:]) if b_ > a_]
out["unzip"] = U
smi.kill()
res = ROOT / "data/benchmarks/results/overlap_prof"; res.mkdir(parents=True, exist_ok=True)
(res / f"{gset}_{mb:g}_{kw['segment']}.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: v for k, v in out.items() if k not in ("zip", "unzip")}))
print("ZIP", json.dumps(Z)); print("UNZIP", json.dumps({k: v for k, v in U.items() if k != "bins"}))
for b in U["bins"]:
    print("BIN", json.dumps(b))
