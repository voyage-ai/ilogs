"""Attention cost per layer of one steady unzip step (int-v3 engine, gated speculation), on one H100.

As moe_step_prof.py: zips SET (first MB MB) with VERSION, unzips with ILOGS_ENGINE_PROF=1 (torch.profiler over unzip chunks
4-6, every slot busy). Here the profiler's raw kernel list is kept: within a step the attention (_iattn / _isk*) and q/k norm +
RoPE + KV write (_qkrope3) kernels run once per layer in layer order, so the k-th launch of a step is layer k % L.
Roofline per layer from the step's own tiles (one tile per slot: slot, first row, rows n, first position), read from the step
graph after the profiled window: keys a tile must read (union of its rows' visible keys: window W + sinks, or all keys) and keys
the kernel touches (64-key blocks: block 0 for the sinks + every block overlapping the window), times K + V bytes per key and
KV head (int8 K 128 + V 128 = 256 B; K4 69 + 128), plus the int32 score scratch (written in pass 1, read in pass 2, valid rows).
MACs: int8 MMA work as issued (QT * G = 16 MMA rows per tile, 3 dots of 128) and useful (valid rows only).
ILOGS_WIN_LIST / ILOGS_WIN_MAP (speed probes) are honoured. Writes data/benchmarks/results/attn/layer_<set>[_TAG].json.
Profiled windows: every N-th unzip chunk with ILOGS_ENGINE_PROF_EVERY=N (else chunks 4-6, the first ~100 positions of each
segment: not representative, long layers then cost as much as local ones); per-layer numbers are means over windows with every
slot busy; per_window keeps each window (mean position, attention ms by layer).
Run: ILOGS_ENGINE_PROF=1 ILOGS_ENGINE_PROF_EVERY=8 .venv/bin/python data/benchmarks/attn_layer_prof.py VERSION SET MB [TAG]"""
import collections, json, os, sys, time
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, os.environ.get("AB_CODE", str(ROOT))); sys.path.insert(1, str(ROOT)); sys.path.insert(2, str(ROOT / "data" / "benchmarks"))
import torch.profiler as TP  # noqa: E402
import gb_header_probe as G  # noqa: E402
from ilogs.archive import gb as gb_archive  # noqa: E402
from ilogs_research import versions  # noqa: E402
from ilogs.engine.coder import EngineCoder  # noqa: E402
import ilogs.engine.intv3 as E3  # noqa: E402

assert os.environ.get("ILOGS_ENGINE_PROF"), "set ILOGS_ENGINE_PROF=1"
ver, gset, mb = sys.argv[1], sys.argv[2], float(sys.argv[3])
tag = sys.argv[4] if len(sys.argv) > 4 else ""
out = ROOT / "data/benchmarks/results/attn" / f"layer_{gset}{'_' + tag if tag else ''}.json"
H100_BW, H100_I8 = 3.35e12, 1979e12  # HBM3 bytes/s, dense int8 tensor ops/s (SXM)

WINDOWS = []      # per profiled window: [(name, start_us, dur_us)] of CUDA kernels, in launch order
TILES = {}        # id -> (tiles tensor, qt) of every step graph's forward (static tensors: hold the last replay's values)


class _Prof(TP.profile):
    def __exit__(self, *a):
        r = super().__exit__(*a)
        evs = [(e.name, e.time_range.start, e.time_range.end - e.time_range.start) for e in self.events()
               if getattr(e, "device_type", None) == torch.autograd.DeviceType.CUDA]
        WINDOWS.append(sorted(evs, key=lambda x: x[1]))
        snap = {k: (t.clone().cpu(), qt) for k, (t, qt) in TILES.items()}
        WINDOWS[-1] = (WINDOWS[-1], snap)
        return r


TP.profile = _Prof
_fwd = E3.IntV3Engine.forward


def fwd(self, tokens, slots, pos, tiles, qt=8):
    if qt <= 8:  # unzip step graphs (zip tiles use qzip)
        TILES[id(tiles)] = (tiles, qt)
    return _fwd(self, tokens, slots, pos, tiles, qt)


E3.IntV3Engine.forward = fwd

V = versions.VERSIONS[ver]; A = dict(V.get("archive", {}))
c = EngineCoder(V["model"], **V["coder"])
x = [d.decode("utf-8", "replace") for d in G.docs(gset, int(mb * (1 << 20)))]
c.decompress_many(c.compress_many(["hello\n" * 50]))
WINDOWS.clear()
t = time.time(); a = gb_archive.compress_archive(c, x, **A); torch.cuda.synchronize(); zip_s = time.time() - t
TILES.clear(); WINDOWS.clear()
t = time.time(); y = gb_archive.decompress_archive(c, a); torch.cuda.synchronize(); unzip_s = time.time() - t
eng = c.eng
L = len(eng.layers)
win = [w[0] if w else 0 for w in eng.win]
nsink = 4
k4 = [km is not None for km in eng.km]
kvb = [(69 if g else 128) + 128 for g in k4]  # K + V bytes per key and KV head
NKV, Gq = 8, 2
ATT = ("_iattn", "_isk")
import bisect


def roofline(tl_, qt):
    """Per-layer bytes / MACs of one step from its tiles (see the module docstring)."""
    slot, row0, n, p0 = (tl_[i].long() for i in range(4))
    busy = (n > 0) & (slot < c.slots)
    n, p0 = n[busy], p0[busy]
    end = p0 + n                       # keys 0 .. end - 1
    r = dict(tiles=int(busy.sum()), rows=int(n.sum()), rows_hist=torch.bincount(n, minlength=9).tolist(),
             pos_mean=round(float(p0.float().mean()), 1), qt=qt, layers=[])
    for li in range(L):
        W = win[li]
        if W:
            lo = (p0 - W + 1).clamp(min=0)
            need = (end - torch.clamp(lo, min=nsink)) + torch.clamp(lo, max=nsink)
            need = torch.minimum(need, end)
            first = torch.clamp((p0 - W + 1) // 64, min=1)
            nblk = (end + 63) // 64
            touched = 64 * (1 + (nblk - first).clamp(min=0))
        else:
            need = end
            touched = 64 * ((end + 63) // 64)
        kv_need = float(need.sum()) * NKV * kvb[li]
        kv_touch = float(touched.sum()) * NKV * kvb[li]
        scr = float((touched * n).sum()) * NKV * Gq * 4 * 2  # int32 scores, written and read back, valid rows only
        mac_issued = float(touched.sum()) * NKV * qt * Gq * 128 * 3  # QK (1 dot) + P.V (2 dots), MMA rows QT * G
        mac_useful = float((need * n).sum()) * NKV * Gq * 128 * 3
        r["layers"].append(dict(keys_need_mean=float(need.float().mean()), keys_touched_mean=float(touched.float().mean()),
                                kv_need_MB=kv_need / 1e6, kv_touched_MB=kv_touch / 1e6, scratch_MB=scr / 1e6,
                                t_bw_need_ms=1e3 * kv_need / H100_BW, t_bw_touch_ms=1e3 * (kv_touch + scr) / H100_BW,
                                t_mma_issued_ms=1e3 * 2 * mac_issued / H100_I8, mac_useful_frac=mac_useful / mac_issued))
    return r


recs = []   # per profiled window: steps, step ms, per-layer attention / qkrope ms per step, roofline of the window's last step
for evs, snap in WINDOWS:
    att = [e for e in evs if e[0].startswith(ATT)]
    qkr = [e for e in evs if e[0].startswith("_qkrope")]
    ns = len(qkr) // L
    if ns == 0 or len(qkr) % L or not snap:
        print("skip window: qkrope launches", len(qkr), flush=True); continue
    a_ms, q_ms = [0.0] * L, [0.0] * L
    for i, e in enumerate(qkr):
        q_ms[i % L] += e[2] / 1e3 / ns
    qs = [e[1] for e in qkr]
    for e in att:  # the layer of the last preceding _qkrope3 (also right for split-K launches)
        j = bisect.bisect_right(qs, e[1]) - 1
        a_ms[j % L] += e[2] / 1e3 / ns
    tl_, qt = max(snap.values(), key=lambda v: v[0].shape[1])
    recs.append(dict(steps=ns, step_ms=sum(e[2] for e in evs) / 1e3 / ns, attn=a_ms, qkrope=q_ms, roof=roofline(tl_, qt)))
cap = max(r["roof"]["tiles"] for r in recs)
steady = [r for r in recs if r["roof"]["tiles"] >= 0.98 * cap]   # every slot busy
print(f"windows {len(recs)}, steady {len(steady)}", flush=True)
mean = lambda xs: sum(xs) / max(len(xs), 1)  # noqa: E731
layers = []
for li in range(L):
    a_ms, q_ms = mean([r["attn"][li] for r in steady]), mean([r["qkrope"][li] for r in steady])
    d = dict(layer=li, W=win[li], attn_ms=round(a_ms, 4), qkrope_ms=round(q_ms, 4))
    for k in ("keys_need_mean", "keys_touched_mean", "kv_need_MB", "kv_touched_MB", "scratch_MB", "t_bw_need_ms", "t_bw_touch_ms", "t_mma_issued_ms", "mac_useful_frac"):
        d[k] = round(mean([r["roof"]["layers"][li][k] for r in steady]), 4)
    d["roof_need_pct"] = round(100 * d["t_bw_need_ms"] / a_ms, 1) if a_ms else None      # HBM time of the needed K/V bytes / measured
    d["roof_touch_pct"] = round(100 * d["t_bw_touch_ms"] / a_ms, 1) if a_ms else None    # HBM time of the bytes the kernel moves / measured
    d["achieved_GBs"] = round((d["kv_touched_MB"] + d["scratch_MB"]) / a_ms, 1) if a_ms else None
    layers.append(d)
step_ms = mean([r["step_ms"] for r in steady])
per_window = [dict(pos_mean=r["roof"]["pos_mean"], tiles=r["roof"]["tiles"], rows=r["roof"]["rows"], step_ms=round(r["step_ms"], 3),
                   attn_ms=round(sum(r["attn"]), 3), attn_long_ms=round(sum(a for a, w in zip(r["attn"], win) if w == 0 or w >= 512), 3),
                   attn_by_layer=[round(a, 4) for a in r["attn"]]) for r in recs]
steps_seen = sum(r["steps"] for r in steady)
st = {k: c.stats.get(k) for k in ("steady_s", "steady_tokens", "tokens_total", "drain_s", "drain_steps", "unzip_steps", "slots",
                                   "cap_slots", "accepted_per_step", "unzip_gpu_s")}
nb = sum(len(s.encode()) for s in x)
res = dict(version=ver, set=gset, mb=mb, tag=tag, win_list=os.environ.get("ILOGS_WIN_LIST", ""), win_map=os.environ.get("ILOGS_WIN_MAP", ""),
           windows=win, k4=k4, bytes=nb, ratio=nb / len(a), roundtrip=y == x, zip_s=round(zip_s, 1), unzip_s=round(unzip_s, 1), stats=st,
           steady_events_per_s=round(st["steady_tokens"] / st["steady_s"]) if st.get("steady_s") else None,
           steady_ms_per_step_wall=round(1e3 * st["steady_s"] / max((st["unzip_steps"] or 0) - (st["drain_steps"] or 0), 1), 3) if st.get("steady_s") else None,
           prof_steps=steps_seen, step_gpu_ms=round(step_ms, 3),
           attn_ms=round(sum(l["attn_ms"] for l in layers), 4), qkrope_ms=round(sum(l["qkrope_ms"] for l in layers), 4),
           long_attn_ms=round(sum(l["attn_ms"] for l in layers if l["W"] == 0 or l["W"] >= 512), 4),
           layers=layers, prof_every=os.environ.get("ILOGS_ENGINE_PROF_EVERY"), windows_profiled=len(recs), windows_steady=len(steady),
           step_gpu_ms_note="mean over steady profiled windows (every slot busy) of GPU kernel ms per step", per_window=per_window)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(res, indent=1) + "\n")
print(json.dumps({k: res[k] for k in ("set", "tag", "ratio", "roundtrip", "zip_s", "unzip_s", "steady_events_per_s", "steady_ms_per_step_wall",
                                      "step_gpu_ms", "attn_ms", "qkrope_ms", "long_attn_ms", "prof_steps")}, indent=1))
for d in layers:
    print(d, flush=True)
