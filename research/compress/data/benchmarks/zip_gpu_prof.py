"""Where does the zip GPU time go (EngineCoder._zip_bounds: teacher-forced forward + head + CDF bounds + one D2H)? One version on
one 64 MB set, GB_VERSION / GB_SEGMENT as gb_archive_bench.py, archive gains off.

Run 1: compress_archive with _zip_bounds wrapped by syncs (unprofiled wall), call shapes (rows, tiles, segments per call) and
       the CPU time of the range encoder (vc._native.encode_bounds) and of the rest of compress_tokens_many; archive sha.
Run 2: the same archive under torch.profiler (CUDA activity only) over _zip_bounds: every kernel and memcpy, so per kernel
       name the total ms and launches, the union of busy intervals against the wall (idle = host / launch gaps and syncs),
       and achieved TOPS per phase from analytic op counts (int8 MACs x 2 over all rows).
Writes data/benchmarks/results/zipprof/<set>_<tag>.json.
Run: GB_VERSION=ilogs-gpu-v19.7 GB_SEGMENT=8192 .venv/bin/python data/benchmarks/zip_gpu_prof.py SET MB [TAG]"""
import collections, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
import gb_header_probe as G  # noqa: E402
from ilogs.archive import gb as gb_archive
from ilogs.engine import vllm_coder as vc  # noqa: E402
from ilogs_research import versions  # noqa: E402
from ilogs.engine.coder import EngineCoder  # noqa: E402
import torch.profiler as TP  # noqa: E402

gset, mb = sys.argv[1], float(sys.argv[2])
tag = sys.argv[3] if len(sys.argv) > 3 else "base"
VER = os.environ.get("GB_VERSION", "ilogs-gpu-v19.7")
V = versions.VERSIONS[VER]
VM = {k: v for k, v in V.get("archive", {}).items() if k in ("vmask_min_tokens", "vmask_max_frac", "vpack", "pairs", "fields", "copy_dp_on", "fmt", "vfull_max_tokens")}
c = EngineCoder(V["model"], **dict(V["coder"], **({"segment": int(os.environ["GB_SEGMENT"])} if os.environ.get("GB_SEGMENT") else {})))
x = [d.decode("utf-8", "replace") for d in G.docs(gset, int(mb * (1 << 20)))]
nb = sum(len(t.encode()) for t in x)
c.decompress_many(c.compress_many(["hello\n" * 50]))
PC = time.perf_counter
R = dict(zb_wall=[], calls=[], enc_s=0.0, prof=None)

_zb = c._zip_bounds


def zb(segs):
    torch.cuda.synchronize(); t = PC()
    if R["prof"] is True:
        p = TP.profile(activities=[TP.ProfilerActivity.CUDA]); p.__enter__(); torch.cuda.synchronize(); t = PC()
        out = _zb(segs); torch.cuda.synchronize(); w = PC() - t
        p.__exit__(None, None, None); R["prof"] = (p, w)
    else:
        out = _zb(segs); torch.cuda.synchronize(); w = PC() - t
    R["zb_wall"].append(w)
    return out


c._zip_bounds = zb
_fwd = c.eng.forward


def fwd(tokens, slots, pos, tiles, qt=8):
    R["calls"].append((int(tokens.shape[0]), int(tiles.shape[1]))); R["VL"] = int(getattr(c.eng, "VL", c.eng.V))  # the archive's packed head width
    return _fwd(tokens, slots, pos, tiles, qt)


c.eng.forward = fwd
_enc = vc._native.encode_bounds


class _N:  # time the CPU range encoder
    def __getattr__(self, k):
        return getattr(NAT, k)

    @staticmethod
    def encode_bounds(*a):
        t = PC(); r = _enc(*a); R["enc_s"] += PC() - t
        return r


NAT = vc._native
vc._native = _N()


def run():
    R.update(zb_wall=[], calls=[], enc_s=0.0)
    torch.cuda.synchronize(); t = time.time()
    a = gb_archive.compress_archive(c, x, 48, 128, None, vmask=True, marker=151669, **VM)
    torch.cuda.synchronize()
    return a, time.time() - t


a1, z1 = run()
st = dict(c.archive_stats)
calls = list(R["calls"]); zbw1 = sum(R["zb_wall"]); enc1 = R["enc_s"]
R["prof"] = True
a2, z2 = run()
p, zbw2 = R["prof"]
assert a1 == a2
sha = hashlib.sha256(a1).hexdigest()[:16]

ev = [(e.name, e.time_range.start, e.time_range.end - e.time_range.start) for e in p.events()
      if getattr(e, "device_type", None) == torch.autograd.DeviceType.CUDA]
ev.sort(key=lambda e: e[1])
busy, cur_s, cur_e = 0.0, None, None
gaps, big, prev = [], [], None
for n_, s, d in ev:
    if cur_e is None or s > cur_e:
        if cur_e is not None:
            busy += cur_e - cur_s; gaps.append(s - cur_e)
            if s - cur_e > 1000:  # idle over 1 ms: where (ms from the first kernel) and between which kernels
                big.append((round((cur_e - ev[0][1]) / 1e3, 1), round((s - cur_e) / 1e3, 2), prev[:40], n_[:40]))
        cur_s, cur_e = s, s + d
    else:
        cur_e = max(cur_e, s + d)
    prev = n_
if cur_e is not None:
    busy += cur_e - cur_s
span = (ev[-1][1] + ev[-1][2] - ev[0][1]) if ev else 0
K = collections.defaultdict(lambda: [0.0, 0])
for n, s, d in ev:
    K[n[:90]][0] += d; K[n[:90]][1] += 1
ksum = sum(v[0] for v in K.values())

# analytic op counts (x2 per int8 MAC) over every forward row
rows = sum(r for r, _ in calls)
eng = c.eng
L = len(eng.layers)
P = R["VL"]
im = max(int(q["gu8"][0].shape[0]) // 2 for q in eng.layers)
qkvN = int(eng.layers[0]["qkv8"][0].shape[0])
H, HD = 16, 128
win = [w[0] if w else None for w in eng.win]
ctx = []  # mean keys per query per layer (windowed: W + sinks; head_windows averaged over KV heads)
hwin = collections.defaultdict(dict)
for li, kh, w, ns in getattr(eng, "head_windows", []) or []:
    hwin[li][kh] = w
seg = c.segment
for i, w in enumerate(win):
    if w is None:
        ctx.append(seg / 2)
    else:
        ws = [hwin[i].get(k, w) for k in range(eng.hk[i])]
        ctx.append(sum(ws) / len(ws) + eng.nsink)
ops = dict(qkv=2 * rows * 1024 * qkvN * L, o=2 * rows * 2048 * 1024 * L, gu=2 * rows * 1024 * 2 * im * L, down=2 * rows * im * 1024 * L,
           head=2 * rows * 1024 * P, attn=sum(4 * rows * H * HD * cx for cx in ctx))


def group(n):
    m = n.lower()
    if m.startswith("_igemm_qkr"):
        return "qkv GEMM + q/k norm + RoPE + KV store (fused)"
    if m.startswith("_igemm_rq"):
        return "o GEMM"
    if m.startswith("_igemm_gu"):
        return "gate/up GEMM + SiLU"
    if m.startswith("_igemm_down"):
        return "down GEMM"
    if m.startswith(("_iattn", "_iloc", "_isplit")):
        return "attention"
    if m.startswith("_oreq"):
        return "o requant"
    if m.startswith(("_norm8s", "_qkrope")):
        return "norm / quant (layers)"
    if m.startswith("_ihead8"):
        return "head GEMM"
    if m.startswith(("_norm8", "_iblk", "_tbnd", "_ibnd")) or "cdf" in m or "scan" in m:
        return "CDF build / bounds (+ head norm)"
    if "memcpy" in m and "dtoh" in m.replace(" ", "").lower():
        return "D2H copy"
    if "memcpy" in m:
        return "H2D / D2D copy"
    if "index" in m or "gather" in m or "scatter" in m:
        return "torch gather / scatter (emb, idx, lo/hi)"
    return "other torch elementwise"


GR = collections.defaultdict(lambda: [0.0, 0])
for n, (t, k) in K.items():
    g = group(n); GR[g][0] += t; GR[g][1] += k
OPG = {"qkv GEMM + q/k norm + RoPE + KV store (fused)": ops["qkv"], "o GEMM": ops["o"], "gate/up GEMM + SiLU": ops["gu"],
       "down GEMM": ops["down"], "head GEMM": ops["head"], "attention": ops["attn"]}
wall_us = zbw2 * 1e6
table = []
for g, (t, k) in sorted(GR.items(), key=lambda kv: -kv[1][0]):
    table.append(dict(phase=g, ms=round(t / 1e3, 1), pct_wall=round(100 * t / wall_us, 2), launches=k,
                      tops=round(OPG[g] / (t * 1e-6) / 1e12, 1) if g in OPG and t else None))
table.append(dict(phase="idle (launch / host gaps, syncs)", ms=round((wall_us - busy) / 1e3, 1), pct_wall=round(100 * (wall_us - busy) / wall_us, 2)))
hist = collections.Counter()
for r, _ in calls:
    hist[(r + 1023) // 1024 * 1024] += 1
gh = np.array(gaps) if gaps else np.zeros(1)
res = dict(version=VER, set=gset, mb=mb, tag=tag, segment=seg, bytes=nb, ratio=nb / len(a1), sha=sha, zip_s_run1=round(z1, 2), zip_s_run2_prof=round(z2, 2),
           zip_bounds_wall_s=round(zbw1, 3), zip_bounds_wall_prof_s=round(zbw2, 3), zip_gpu_s_stat=st.get("zip_gpu_s"), prep_s=st.get("prep_s"),
           range_encode_cpu_s=round(enc1, 3), events=st.get("events"), rows=rows, calls=len(calls), zip_rows=c.zip_rows, ring_rows=c.ring_rows,
           call_fill=round(rows / (len(calls) * c.zip_rows), 4), rows_hist_1k=sorted(hist.items()), slots=c.slots, P=P, im=im, layers=L, ctx=ctx,
           ops_per_row=round(sum(ops.values()) / max(rows, 1) / 1e6, 1), total_tops=round(sum(ops.values()) / zbw1 / 1e12, 1),
           busy_union_s=round(busy / 1e6, 3), kernel_sum_s=round(ksum / 1e6, 3), span_s=round(span / 1e6, 3),
           gaps=dict(n=len(gaps), total_ms=round(float(gh.sum()) / 1e3, 1), over_100us_ms=round(float(gh[gh > 100].sum()) / 1e3, 1),
                     over_1ms_ms=round(float(gh[gh > 1000].sum()) / 1e3, 1), over_1ms=big[:30], median_us=round(float(np.median(gh)), 1)),
           table=table, kernels=[(n, round(t / 1e3, 2), k) for n, (t, k) in sorted(K.items(), key=lambda kv: -kv[1][0])[:40]],
           env={k: v for k, v in os.environ.items() if k.startswith(("ILOGS_", "GB_"))}, job=os.environ.get("SLURM_JOB_ID"), node=os.environ.get("SLURMD_NODENAME"))
out = ROOT / "data/benchmarks/results/zipprof" / f"{gset}_{tag}.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(res, indent=1) + "\n")
print(json.dumps({k: v for k, v in res.items() if k not in ("table", "kernels", "rows_hist_1k")}, indent=1))
for r in table:
    print(f"{r['phase']:50s} {r['ms']:9.1f} ms {r['pct_wall']:6.2f}%  {r.get('launches', '')!s:>7s}  {r.get('tops') or '':>7}")
for n, t, k in res["kernels"][:25]:
    print(f"  {t:9.1f} ms {k:7d}  {n}")
