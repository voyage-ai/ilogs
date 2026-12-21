"""Timeline of one GB archive zip and unzip (report 01b overlap audit): where the GPU idles and what the host does meanwhile.

Host spans: named functions are wrapped (start, end, thread) relative to the start of the zip or unzip.
GPU spans: every CUDA graph replay (unzip steps) and every engine forward call (zip) records a CUDA event pair; the event
clock is aligned to the host clock by one synchronize at the start, so GPU busy intervals land on the same axis.
Per unzip chunk (16 replays between host syncs): GPU idle inside the chunk (replay to replay) and between chunks (last
replay of chunk k to the first of chunk k + 1: host sync, done flags, CPU-draft refill, admission), host time per chunk.
Zip: idle before the first forward (host prep), between forward calls, after the last (D2H, arithmetic coding, header).
Non-graph GPU work between chunks (draft table index_copy, admissions) counts as "between" time: it is small.

Run: GB_VERSION=... GB_SEGMENT=4096 .venv/bin/python data/benchmarks/overlap_timeline.py SET MB [--g0]
Writes data/benchmarks/results/overlap/timeline_<SET>_<MB>[_TAG].json (summary + the spans).
"""
import functools
import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
import gb_header_probe as GHP  # noqa: E402
from ilogs.archive import gb as GA
from ilogs.archive import pairs as P
from ilogs.archive import dedup as D
from ilogs.engine import gpu_range
from ilogs.archive import unzip_stream as US
from ilogs.archive import cpu_par as CP  # noqa: E402
from ilogs_research import versions  # noqa: E402
from ilogs.archive import fields as F  # noqa: E402
from ilogs.archive import copy_dp as CDP  # noqa: E402
from ilogs.engine.coder import EngineCoder  # noqa: E402

VER = os.environ.get("GB_VERSION", "ilogs-gpu-v18.5-short-window-model")
V = versions.VERSIONS[VER]
SP = []          # host spans (name, t0, t1, thread)
EV = []          # GPU spans (kind, start event, end event, host enqueue time)
T0 = [0.0, None]


def now():
    return time.perf_counter() - T0[0]


def wrap(obj, attr, name):
    f = getattr(obj, attr)

    @functools.wraps(f)
    def w(*a, **k):
        t = now()
        try:
            return f(*a, **k)
        finally:
            SP.append((name, t, now(), threading.current_thread().name))
    setattr(obj, attr, w)


def install():
    from ilogs.engine import cpu_draft as CD
    for obj, attr, name in [
        (GA, "tune_gains", "gains"), (GA, "parse", "parse"), (GA, "encode_np", "tokenize"), (CP, "pmap", "pmap(hoist)"),
        (CP, "in_child", "fields(child)"), (P, "zip_side", "pairs"), (D, "encode_copies_cols", "copies_enc"),
        (GA, "_vocab_enc", "vocab_enc"), (GA, "_set_mask", "set_mask"), (P, "set_engine", "set_engine"),
        (EngineCoder, "compress_tokens_many", "coder_zip"), (EngineCoder, "_zip_bounds", "zip_bounds"),
        (EngineCoder, "_zip_bounds_mk", "zip_bounds_mk"),
        (EngineCoder, "decompress_tokens_many", "coder_unzip"), (EngineCoder, "_decode_spec", "decode_spec"),
        (GA, "_vocab_dec", "vocab_dec"), (GA, "markers", "markers"), (GA, "_keep_from", "keep_from"),
        (gpu_range.GpuRange, "__init__", "gpurange_init"), (gpu_range.GpuRange, "check", "gpurange_check"),
        (CD.CpuDrafter, "__init__", "cpudraft_init"), (CD.CpuDrafter, "close", "cpudraft_close"),
        (US.Stream, "start", "stream_start"), (US.Stream, "finish", "stream_finish"), (US.Stream, "on_done", "stream_on_done"),
        (EngineCoder, "_state", "state"), (F, "extract", "fields_extract"),
        (CDP, "run", "copy_dp"), (CDP, "_score", "dp_score"), (CDP, "plan", "dp_plan"), (CDP, "_events", "dp_events"),
        (CDP, "_heads", "dp_heads"), (CDP, "encode_cols", "dp_encode_cols"),
    ]:
        wrap(obj, attr, name)
    # graph capture: _graph_gate returns a cached graph unless the shape is new; keep only calls over 2 ms
    f = EngineCoder._graph_gate

    def gg(self, *a, **k):
        t = now(); r = f(self, *a, **k); t1 = now()
        if t1 - t > 0.002:
            SP.append(("graph_capture", t, t1, threading.current_thread().name))
        return r
    EngineCoder._graph_gate = gg
    rep = torch.cuda.CUDAGraph.replay

    def replay(self):
        a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
        h = now(); a.record(); rep(self); b.record()
        EV.append(("replay", a, b, h))
    torch.cuda.CUDAGraph.replay = replay


def install_forward(c):
    eng = c.eng
    fw = eng.forward

    def forward(*a, **k):
        e0 = torch.cuda.Event(enable_timing=True); e0.record(); h = now()
        r = fw(*a, **k)
        EV.append(("forward", e0, None, h))
        return r
    eng.forward = forward
    # the bounds of a zip call end with bounds_rows_block chunks: mark the end of each call's GPU work at its next forward
    # (or the final D2H); simpler: an event after every bounds_rows_block
    from ilogs.engine import vllm_coder as vc
    br = vc.bounds_rows_block

    def brb(*a, **k):
        r = br(*a, **k)
        e = torch.cuda.Event(enable_timing=True); e.record()
        EV.append(("bounds_end", None, e, now()))
        return r
    vc.bounds_rows_block = brb

    def undo():  # gate_fused checks `vc.bounds_rows_block is bounds_fused` when it builds the unzip step: restore it
        vc.bounds_rows_block = br; eng.forward = fw
    return undo


def start():
    torch.cuda.synchronize()
    SP.clear(); EV.clear()
    T0[0] = time.perf_counter()
    e = torch.cuda.Event(enable_timing=True); e.record(); torch.cuda.synchronize()
    T0[1] = e


def gpu_t(e):
    return T0[1].elapsed_time(e) / 1000.0


def stats(x):
    x = np.asarray(x, dtype=np.float64)
    if not len(x):
        return dict(n=0)
    return dict(n=int(len(x)), sum=round(float(x.sum()), 3), mean_ms=round(1000 * float(x.mean()), 3), median_ms=round(1000 * float(np.median(x)), 3),
                p99_ms=round(1000 * float(np.percentile(x, 99)), 3), max_ms=round(1000 * float(x.max()), 3))


def unzip_summary(wall, chunk=16):
    reps = [(gpu_t(a), gpu_t(b), h) for k, a, b, h in EV if k == "replay"]
    if not reps:
        return {}
    s = np.array([r[0] for r in reps]); e = np.array([r[1] for r in reps]); h = np.array([r[2] for r in reps])
    gaps = s[1:] - e[:-1]
    hgap = h[1:] - h[:-1]  # host enqueue time between replays: large ones are the per-chunk host work
    cut = hgap > 0.002  # a chunk boundary: the host did a sync and its per-chunk work
    busy = float((e - s).sum())
    sp = {n: [(a, b) for (m, a, b, _t) in SP if m == n] for n in {m for m, *_ in SP}}
    dec = sp.get("decode_spec", [(0, wall)])[0]
    return dict(wall=round(wall, 3), decode_span=[round(dec[0], 3), round(dec[1], 3)], replays=len(reps), gpu_busy_replays=round(busy, 3),
                first_replay=round(float(s[0]), 3), last_replay_end=round(float(e[-1]), 3),
                idle_in_chunk=stats(gaps[~cut]), idle_between_chunks=stats(gaps[cut]),
                host_between_chunks=stats(hgap[cut]), enqueue_in_chunk=stats(hgap[~cut]),
                busy_frac_decode=round(busy / max(float(e[-1] - s[0]), 1e-9), 4),
                big_gaps=[[round(float(s[i + 1]), 3), round(float(gaps[i]) * 1000, 1)] for i in np.argsort(-gaps)[:12]])


def zip_summary(wall):
    zb = [(a, b) for (m, a, b, _t) in SP if m == "zip_bounds"]
    zb0, zb1 = (zb[0][0], zb[-1][1]) if zb else (0, wall)
    fw = [(gpu_t(a), h) for k, a, b, h in EV if k == "forward" and zb0 <= h <= zb1]
    be = [(gpu_t(b), h) for k, a, b, h in EV if k == "bounds_end" and zb0 <= h <= zb1]
    if not fw:
        return {}
    fs = np.array([f[0] for f in fw]); bes = np.array([b[0] for b in be])
    # call k's GPU work: from its forward start to the last bounds_end before the next forward
    ends = np.array([bes[bes < (fs[i + 1] if i + 1 < len(fs) else 1e18)].max() for i in range(len(fs))])
    busy = ends - fs
    gaps = fs[1:] - ends[:-1]
    return dict(wall=round(wall, 3), zip_bounds=[round(zb0, 3), round(zb1, 3)], calls=len(fs), gpu_busy=round(float(busy.sum()), 3),
                host_before_first_forward=round(float(fs[0] - zb0), 3), idle_between_calls=stats(gaps),
                after_last_call_in_zip_bounds=round(float(zb1 - ends[-1]), 3), call_busy=stats(busy))


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    gset, mb = args[0], float(args[1])
    c = EngineCoder(V["model"], **dict(V["coder"], **({"segment": int(os.environ["GB_SEGMENT"])} if os.environ.get("GB_SEGMENT") else {})))
    c.decompress_many(c.compress_many(["hello\n" * 50]))
    x = [d.decode("utf-8", "replace") for d in GHP.docs(gset, int(mb * (1 << 20)))]
    nb = sum(len(t.encode()) for t in x)
    A = V["archive"]
    kw = {k: v for k, v in A.items() if k not in ("m_far", "m_near")}  # the version's archive options as given
    if kw.get("fields"):
        kw["fields"] = tuple(kw["fields"])
    if "--g0" in sys.argv:
        kw.pop("gains", None); kw.pop("scales", None)
    install(); undo = install_forward(c)
    start()
    blob = GA.compress_archive(c, x, A["m_far"], A["m_near"], **kw)
    torch.cuda.synchronize(); zw = now()
    zsp = list(SP); zs = zip_summary(zw)
    zst = {k: v for k, v in c.archive_stats.items() if isinstance(v, (int, float))}
    undo()
    EV.clear()
    start()
    y = GA.decompress_archive(c, blob)
    torch.cuda.synchronize(); uw = now()
    usp = list(SP); us = unzip_summary(uw)
    ust = {k: v for k, v in c.stats.items() if isinstance(v, (int, float, str))}
    import hashlib
    r = dict(set=gset, mb=mb, bytes=nb, version=VER, job=os.environ.get("SLURM_JOB_ID"), ratio=nb / len(blob), roundtrip=y == x,
             sha=hashlib.sha256(blob).hexdigest()[:16], zip=zs, unzip=us, zip_stats=zst, unzip_stats=ust,
             zip_spans=[(n, round(a, 4), round(b, 4), t) for n, a, b, t in zsp], unzip_spans=[(n, round(a, 4), round(b, 4), t) for n, a, b, t in usp])
    out = ROOT / "data/benchmarks/results/overlap"; out.mkdir(parents=True, exist_ok=True)
    tag = os.environ.get("TL_TAG", "")
    json.dump(r, open(out / f"timeline_{gset}_{mb:g}{('_' + tag) if tag else ''}.json", "w"), indent=1)
    print(json.dumps(dict(set=gset, ratio=r["ratio"], rt=r["roundtrip"], zip=zs, unzip=us), indent=1), flush=True)


if __name__ == "__main__":
    main()
