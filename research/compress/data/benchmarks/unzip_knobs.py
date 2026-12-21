"""Unzip-only knob sweep on one GB archive (report 01b, unzip step work 2026-12-12): zip SET once (or load it from the archive
cache), then unzip it once per arm and repeat, the arms interleaved (ABAB...), all in one process on one GPU. An arm sets
ilogs.engine.coder module flags (UNZIP_PIPE, DRAIN_ROWS, GATE_CAP, ...) that only change the unzip schedule, never the archive,
so every arm decodes the same bytes; the round trip is checked per run. Slot counts (kv_gb) need another process: GB_KVGB as in
gb_archive_bench.py, with the archive read from the cache (zip does not depend on the slot count).

Run: GB_VERSION=ilogs-gpu-v19.7 GB_SEGMENT=4096 [GB_KVGB=48] .venv/bin/python data/benchmarks/unzip_knobs.py SET MB TAG \
         base: pipe0:UNZIP_PIPE=0 drain3k:DRAIN_ROWS=3072 [--reps 2]
Appends one JSON line per run to data/benchmarks/results/unzip_knobs/<SET>.jsonl (arm, unzip_s, unzip_stats, zip stats of the
archive, so long_bench_table.gb_estimate can read a row); archive cache: $UNZIP_KNOB_CACHE (default $CLAUDE_JOB_DIR/tmp or /tmp)."""
import hashlib, json, os, sys, time
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
import gb_header_probe as G  # noqa: E402
from ilogs.archive import gb as gb_archive  # noqa: E402
from ilogs_research import versions  # noqa: E402
from ilogs.engine import coder as EC  # noqa: E402
from ilogs.engine.coder import EngineCoder  # noqa: E402

args = [a for a in sys.argv[1:] if not a.startswith("--")]
reps = int(sys.argv[sys.argv.index("--reps") + 1]) if "--reps" in sys.argv else 1
if "--reps" in sys.argv:
    args.remove(str(reps))
gset, mb, tag = args[0], float(args[1]), args[2]
arms = []
for a in args[3:]:
    n, _, kv = a.partition(":")
    arms.append((n, {k: int(v) if v.lstrip("-").isdigit() else v for k, v in (x.split("=", 1) for x in kv.split(",") if x)}))
VER = os.environ.get("GB_VERSION", "ilogs-gpu-v19.7")
V = versions.VERSIONS[VER]
A = dict(V.get("archive", {}))
A.pop("gains", None)
mf, mn = A.pop("m_far", 48), A.pop("m_near", 128)
A["vmask"] = A.pop("vmask", True)
kw = dict(V["coder"])
if os.environ.get("GB_SEGMENT"):
    kw["segment"] = int(os.environ["GB_SEGMENT"])
if os.environ.get("GB_KVGB"):
    kw["kv_gb"] = float(os.environ["GB_KVGB"])
t0 = time.time()
c = EngineCoder(V["model"], **kw)
c.decompress_many(c.compress_many(["hello\n" * 50]))
load_s = time.time() - t0
x = [d.decode("utf-8", "replace") for d in G.docs(gset, int(mb * (1 << 20)))]
nb = sum(len(t.encode()) for t in x)
cache = Path(os.environ.get("UNZIP_KNOB_CACHE") or (Path(os.environ.get("CLAUDE_JOB_DIR", "/tmp")) / "tmp"))
cache.mkdir(parents=True, exist_ok=True)
cf = cache / f"{VER}_{gset}_{mb:g}_{kw['segment']}.ilgb"
zs = None
if cf.exists() and cf.with_suffix(".json").exists():
    a = cf.read_bytes(); zs = json.loads(cf.with_suffix(".json").read_text())
else:
    torch.cuda.synchronize(); t = time.time()
    a = gb_archive.compress_archive(c, x, mf, mn, None, marker=A.pop("marker", None), **A)
    torch.cuda.synchronize()
    zs = dict(zip_s=time.time() - t, stats={k: (round(v, 2) if isinstance(v, float) else v) for k, v in c.archive_stats.items() if not isinstance(v, (dict, list))})
    cf.write_bytes(a); cf.with_suffix(".json").write_text(json.dumps(zs))
sha = hashlib.sha256(a).hexdigest()[:16]
DEF = {k: getattr(EC, k) for k in {k for _, d in arms for k in d}}
out = ROOT / "data/benchmarks/results/unzip_knobs"; out.mkdir(parents=True, exist_ok=True)
for rep in range(reps):
    for name, d in arms:
        for k, v in DEF.items():
            setattr(EC, k, d.get(k, v))
        c._graphs.clear(); c.__dict__.pop("_slg", None); torch.cuda.empty_cache()
        torch.cuda.synchronize(); t = time.time()
        y = gb_archive.decompress_archive(c, a)
        torch.cuda.synchronize(); u = time.time() - t
        ust = {k: c.stats.get(k) for k in ("drain_s", "drain_steps", "unzip_steps", "unzip_gpu_s", "accepted_per_step", "steady_s", "steady_tokens",
                                           "tokens_total", "capture_s", "cap_slots", "n_jobs", "slot_steps", "unzip_pipe", "cpu_draft", "syncs", "unzip_idle")}
        if zs["stats"].get("events"):
            ust["tokens_per_event"] = round(zs["stats"]["residual"] / zs["stats"]["events"], 5)
        r = dict(set=gset, mb=mb, tag=tag, arm=name, knobs=d, rep=rep, version=VER, segment=kw["segment"], kv_gb=kw.get("kv_gb"), slots=c.slots,
                 bytes=nb, ratio=nb / len(a), sha=sha, roundtrip=y == x, unzip_s=u, zip_s=zs["zip_s"], load_s=round(load_s, 2), stats=zs["stats"],
                 unzip_stats=ust, peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2), job=os.environ.get("SLURM_JOB_ID"),
                 env={k: v for k, v in os.environ.items() if k.startswith("ILOGS_")})
        torch.cuda.reset_peak_memory_stats()
        ss = (ust["unzip_steps"] or 0) - (ust["drain_steps"] or 0)
        print(f"{gset} seg {kw['segment']} slots {c.slots} cap {ust['cap_slots']} {name:10s} rep {rep} unzip {u:7.2f} s  steady "
              f"{(ust['steady_tokens'] or 0) / max(ust['steady_s'] or 1e-9, 1e-9):9.0f} tok/s  {1e3 * (ust['steady_s'] or 0) / max(ss, 1):6.2f} ms/step  drain "
              f"{ust['drain_s']} s / {ust['drain_steps']} steps  acc {ust['accepted_per_step']}  rt {r['roundtrip']}  peak {r['peak_gb']} GB", flush=True)
        open(out / f"{gset}.jsonl", "a").write(json.dumps(r) + "\n")
