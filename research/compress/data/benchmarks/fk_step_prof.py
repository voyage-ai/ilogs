"""Steady-position kernel profile of one GB-archive unzip step and of the zip forward (int-v3 engine, one H100), for the
GPU-kernel design memo (data/benchmarks/results/fk/).

Zips SET (first MB MB) with VERSION (archive gains off, as ab.py's g0), then unzips with ILOGS_ENGINE_PROF=1 and
ILOGS_ENGINE_PROF_EVERY=8. Three measurements in the one unzip (chunk = 16 graph replays between host syncs):
  clean   chunks with no instrumentation: wall period from the first replay of a chunk to the first replay of the next
          (GPU step time + whatever the GPU idles while the host reads the chunk's result and prepares the next one);
  pure    chunks 0 mod 8: torch.cuda.synchronize() before the first and after the last replay: GPU time of 16 back-to-back
          replays with no profiler (and the host time from that sync to the next chunk's first replay);
  prof    chunks 4 mod 8 (the engine's sampler): torch.profiler CUDA events, kept raw: per kernel ms and launches per step,
          per (kernel, n-th launch in the step) ms (the layer of a per-layer kernel), idle between consecutive kernels in a
          step and between steps.
Steady = chunks before the drain (every slot busy; positions sweep 0 .. segment, so the mean is the stationary mix).
Zip: wall per forward call (synchronize at each call; rows) and raw kernel events of a few calls.
Writes data/benchmarks/results/fk/step_<set>[_TAG].json.
Run: ILOGS_ENGINE_PROF=1 ILOGS_ENGINE_PROF_EVERY=8 .venv/bin/python data/benchmarks/fk_step_prof.py VERSION SET MB [TAG]"""
import collections, json, os, statistics as stt, sys, time
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, os.environ.get("AB_CODE", str(ROOT))); sys.path.insert(1, str(ROOT)); sys.path.insert(2, str(ROOT / "data" / "benchmarks"))
import torch.profiler as TP  # noqa: E402
import gb_header_probe as G  # noqa: E402
from ilogs.archive import gb as gb_archive  # noqa: E402
from ilogs_research import versions  # noqa: E402
from ilogs.engine.coder import EngineCoder  # noqa: E402

assert os.environ.get("ILOGS_ENGINE_PROF") and os.environ.get("ILOGS_ENGINE_PROF_EVERY") == "8"
ver, gset, mb = sys.argv[1], sys.argv[2], float(sys.argv[3])
tag = sys.argv[4] if len(sys.argv) > 4 else ""
out = ROOT / "data/benchmarks/results/fk" / f"step_{gset}{'_' + tag if tag else ''}.json"
CH = 16
ST = dict(on=False, n=0, call=-1, starts={}, pure=[], tail=[], enq=[], t0=0.0, t1=None, wait0=[])  # entries tagged with the _decode_spec call
WINDOWS = []  # (chunk index, [(name, start_us, dur_us)])
PC = time.perf_counter


def cuda_events(p):
    evs = [(e.name, e.time_range.start, e.time_range.end - e.time_range.start) for e in p.events()
           if getattr(e, "device_type", None) == torch.autograd.DeviceType.CUDA]
    return sorted(evs, key=lambda x: x[1])


class _Prof(TP.profile):
    def __exit__(self, *a):
        r = super().__exit__(*a)
        if ST["on"]:
            WINDOWS.append((ST["call"], ST["n"] // CH - 1, cuda_events(self)))
        return r


_TPprofile = TP.profile
TP.profile = _Prof
_replay = torch.cuda.CUDAGraph.replay


def replay(self):
    if not ST["on"]:
        return _replay(self)
    i, ch = ST["n"] % CH, ST["n"] // CH
    if i == 0:
        t = PC(); ST["starts"].setdefault(ST["call"], []).append(t)
        if ST["t1"] is not None:
            ST["tail"].append((ST["call"], ch - 1, t - ST["t1"])); ST["t1"] = None
        if ch % 8 == 0:
            torch.cuda.synchronize(); ST["t0"] = PC(); ST["wait0"].append(ST["t0"] - t)
    _replay(self)
    if i == CH - 1:
        if ch % 8 == 0:
            torch.cuda.synchronize(); ST["t1"] = PC(); ST["pure"].append((ST["call"], ch, ST["t1"] - ST["t0"]))
        else:
            ST["enq"].append(PC() - ST["starts"][ST["call"]][-1])
    ST["n"] += 1


torch.cuda.CUDAGraph.replay = replay

V = versions.VERSIONS[ver]; A = dict(V.get("archive", {})); A.pop("gains", None)
c = EngineCoder(V["model"], **V["coder"])
x = [d.decode("utf-8", "replace") for d in G.docs(gset, int(mb * (1 << 20)))]
c.decompress_many(c.compress_many(["hello\n" * 50]))

# ---- zip: wall per forward call + raw kernels of a few calls
ZP = set(int(v) for v in os.environ.get("FK_ZIP_CALLS", "40,200,400").split(","))
Z = dict(n=0, t=None, calls=[], prof=None, wins=[])
_fwd = c.eng.forward


def fwd(tokens, slots, pos, tiles, qt=8):
    torch.cuda.synchronize(); t = PC()
    if Z["prof"] is not None:
        p = Z["prof"]; _TPprofile.__exit__(p, None, None, None); Z["wins"].append((Z["n"] - 1, Z["rows"], cuda_events(p))); Z["prof"] = None
    if Z["t"] is not None:
        Z["calls"].append((Z["rows"], t - Z["t"]))
    if Z["n"] in ZP:
        Z["prof"] = _TPprofile(activities=[TP.ProfilerActivity.CUDA]); Z["prof"].__enter__()
        torch.cuda.synchronize()
    Z["t"], Z["rows"] = PC(), int(tokens.shape[0]); Z["n"] += 1
    return _fwd(tokens, slots, pos, tiles, qt)


c.eng.forward = fwd
t = time.time(); a = gb_archive.compress_archive(c, x, **A); torch.cuda.synchronize(); zip_s = time.time() - t
if Z["prof"] is not None:
    _TPprofile.__exit__(Z["prof"], None, None, None); Z["prof"] = None
del c.eng.forward
zip_gpu_s = c.stats.get("zip_gpu_s")

# ---- unzip
_ds = c._decode_spec


def ds(jobs, chunk=16):
    ST.update(n=0, t1=None, call=ST["call"] + 1)
    return _ds(jobs, chunk)


c._decode_spec = ds
ST["on"] = True
t = time.time(); y = gb_archive.decompress_archive(c, a); torch.cuda.synchronize(); unzip_s = time.time() - t
ST["on"] = False
st = {k: c.stats.get(k) for k in ("steady_s", "steady_tokens", "tokens_total", "drain_s", "drain_steps", "unzip_steps", "slots",
                                   "cap_slots", "accepted_per_step", "slot_steps", "unzip_gpu_s", "capture_s", "cpu_draft", "syncs")}
CALL = max(ST["starts"], key=lambda k: len(ST["starts"][k]))  # the archive's main decode (the last one: c.stats are its)
assert CALL == ST["call"], (CALL, ST["call"], {k: len(v) for k, v in ST["starts"].items()})
STARTS = ST["starts"][CALL]
steady_chunks = ((st["unzip_steps"] or 0) - (st["drain_steps"] or 0)) // CH
mean = lambda v: sum(v) / max(len(v), 1)  # noqa: E731
med = lambda v: stt.median(v) if v else float("nan")  # noqa: E731

# clean periods: chunk k -> start[k + 1] - start[k], k and k + 1 uninstrumented at their start (k % 8 not in 0, 4)
per = [(k, STARTS[k + 1] - STARTS[k]) for k in range(min(steady_chunks, len(STARTS) - 1)) if k % 8 not in (0, 4)]
pure = [(k, v) for cl, k, v in ST["pure"] if k < steady_chunks and cl == CALL]
tail = [(k, v) for cl, k, v in ST["tail"] if k < steady_chunks and cl == CALL]
timing = dict(steady_chunks=steady_chunks, clean_chunks=len(per),
              wall_ms_per_step_mean=1e3 * mean([v for _, v in per]) / CH, wall_ms_per_step_median=1e3 * med([v for _, v in per]) / CH,
              pure_gpu_ms_per_step_mean=1e3 * mean([v for _, v in pure]) / CH, pure_gpu_ms_per_step_median=1e3 * med([v for _, v in pure]) / CH,
              host_tail_after_sync_ms_per_chunk_median=1e3 * med([v for _, v in tail]) if tail else None,
              host_tail_after_sync_ms_per_chunk_mean=1e3 * mean([v for _, v in tail]) if tail else None,
              enqueue_16_replays_ms_median=1e3 * med(ST["enq"]) if ST["enq"] else None,
              sync_wait_at_chunk_start_ms_median=1e3 * med(ST["wait0"]) if ST["wait0"] else None,
              by_chunk=dict(clean=[(k, round(1e3 * v / CH, 3)) for k, v in per], pure=[(k, round(1e3 * v / CH, 3)) for k, v in pure],
                            tail=[(k, round(1e3 * v, 3)) for k, v in tail]))


def analyse(wins, first, steps_of=None):
    """wins: [(id, events)]; steps split at kernel `first`. Per kernel: ms and launches per step; per (kernel, occurrence) ms;
    idle inside a step (gaps between consecutive kernels) and between steps; span = start-to-start of consecutive steps."""
    tot, cnt, occ, seq = collections.Counter(), collections.Counter(), collections.defaultdict(list), None
    nsteps, gap_in, gap_between, spans, busy, perwin = 0, [], [], [], [], []
    for wid, evs in wins:
        idx = [i for i, e in enumerate(evs) if e[0].startswith(first)] if first else [0]
        if not idx or not evs:
            continue
        steps = [evs[a:b] for a, b in zip(idx, idx[1:] + [len(evs)])]
        wb = 0.0
        for si, s in enumerate(steps):
            nsteps += 1
            seen = collections.Counter()
            for e in s:
                tot[e[0]] += e[2]; cnt[e[0]] += 1
                occ[(e[0], seen[e[0]])].append(e[2]); seen[e[0]] += 1
            gi = sum(max(b[1] - (a_[1] + a_[2]), 0) for a_, b in zip(s, s[1:]))
            gap_in.append(gi); b_ = sum(e[2] for e in s); busy.append(b_); wb += b_
            if si + 1 < len(steps):
                nx = steps[si + 1][0]
                gap_between.append(max(nx[1] - (s[-1][1] + s[-1][2]), 0)); spans.append(nx[1] - s[0][1])
            if seq is None or len(s) > len(seq):
                seq = [e[0] for e in s]
        perwin.append((wid, len(steps), round(wb / 1e3 / max(len(steps), 1), 3)))
    if not nsteps:
        return None
    k = {n: dict(ms=round(tot[n] / 1e3 / nsteps, 4), launches=round(cnt[n] / nsteps, 2)) for n in sorted(tot, key=lambda n: -tot[n])}
    o = collections.defaultdict(dict)
    for (n, i), v in occ.items():
        o[n][i] = round(mean(v) / 1e3, 4)
    return dict(steps=nsteps, launches_per_step=round(sum(cnt.values()) / nsteps, 1), busy_ms_per_step=round(mean(busy) / 1e3, 3),
                idle_in_step_ms=round(mean(gap_in) / 1e3, 3), idle_between_steps_ms=round(mean(gap_between) / 1e3, 3) if gap_between else None,
                span_ms_per_step=round(mean(spans) / 1e3, 3) if spans else None, kernels={n[:80]: v for n, v in k.items()},
                by_occurrence={n[:80]: [v[i] for i in sorted(v)] for n, v in o.items() if len(v) > 1 and tot[n] / 1e3 / nsteps > 0.02},
                sequence=[n[:60] for n in seq], per_window=perwin)


uw = [(w, e) for cl, w, e in WINDOWS if w < steady_chunks and cl == CALL]
unzip_prof = analyse(uw, "_rows")
zip_prof = analyse([(i, e) for i, _r, e in Z["wins"]], None)  # one zip call = one "step"
zp = None
if Z["wins"]:
    tot, n = collections.Counter(), collections.Counter()
    for _i, _r, evs in Z["wins"]:
        for e in evs:
            tot[e[0]] += e[2]; n[e[0]] += 1
    nc = len(Z["wins"])
    zp = dict(calls=nc, rows=[r for _i, r, _e in Z["wins"]], call_ids=[i for i, _r, _e in Z["wins"]],
              busy_ms_per_call=round(sum(tot.values()) / 1e3 / nc, 2),
              span_ms_per_call=round(mean([e[-1][1] + e[-1][2] - e[0][1] for _i, _r, e in Z["wins"] if e]) / 1e3, 2),
              kernels={k[:80]: dict(ms=round(tot[k] / 1e3 / nc, 3), launches=round(n[k] / nc, 1)) for k in sorted(tot, key=lambda k: -tot[k])})
full = [(r, t_) for r, t_ in Z["calls"] if r == max(r_ for r_, _ in Z["calls"])] if Z["calls"] else []
nb = sum(len(s.encode()) for s in x)
res = dict(version=ver, set=gset, mb=mb, tag=tag, bytes=nb, ratio=nb / len(a), roundtrip=y == x, zip_s=round(zip_s, 1), unzip_s=round(unzip_s, 1),
           zip_gpu_s=zip_gpu_s, stats=st, rows_per_step=None, vocab_packed=getattr(c.eng, "VL", None),
           timing=timing, unzip_prof=unzip_prof,
           zip=dict(calls=len(Z["calls"]), rows_total=sum(r for r, _ in Z["calls"]), wall_s_calls=round(sum(t_ for _, t_ in Z["calls"]), 2),
                    full_call_rows=full[0][0] if full else None, full_call_ms_median=round(1e3 * med([t_ for _, t_ in full]), 2) if full else None,
                    us_per_row=round(1e6 * sum(t_ for _, t_ in Z["calls"]) / max(sum(r for r, _ in Z["calls"]), 1), 3), prof=zp,
                    by_occurrence=zip_prof and zip_prof["by_occurrence"], idle_in_call_ms=zip_prof and zip_prof["idle_in_step_ms"]),
           env={k: v for k, v in os.environ.items() if k.startswith(("ILOGS_", "GB_", "FK_"))}, job=os.environ.get("SLURM_JOB_ID"),
           node=os.environ.get("SLURMD_NODENAME"))
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(res, indent=1) + "\n")
print(json.dumps({k: res[k] for k in ("set", "ratio", "roundtrip", "zip_s", "unzip_s", "zip_gpu_s", "stats")}, indent=1))
print(json.dumps({k: v for k, v in timing.items() if k != "by_chunk"}, indent=1))
if unzip_prof:
    print(json.dumps({k: v for k, v in unzip_prof.items() if k not in ("sequence", "per_window", "by_occurrence")}, indent=1))
print(json.dumps({k: v for k, v in res["zip"].items() if k != "by_occurrence"}, indent=1))
