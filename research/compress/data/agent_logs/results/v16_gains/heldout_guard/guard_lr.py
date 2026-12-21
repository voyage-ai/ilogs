"""Held-out guard of archive_gains.Tuner.tune vs the real GB archive outcome (ilogs-gpu-v16.3 coder, held-out engine sets).

Per set (gb_header_probe.docs(SET, 64 MiB): heldout_agent is 20.3 MB, heldout_syslog 33.8 MB; the whole set is one archive):
  * nogains: gb_archive.compress_archive at the coder segment (GB_SEGMENT, default 16384), m_far/m_near 64/192, marker, the
    version's vocabulary-mask rule (as data/benchmarks/gb_archive_bench.py, job 2668924);
  * per arm S:lr[:heldout_frac[:heldout_mode]] (mode default here "tail", as in the first jobs; Tuner.tune defaults to "spread"): the 16 MB sample of gb_archive.tune_gains (strided passes over the files), Tuner.tune(S, lr,
    heldout_frac, heldout_mode) -> deltas + held-out guard info, then the same archive with those deltas (gb_archive.tune_gains patched to
    return them, GAINS_DROP_PCT off so the gains are always written). Real gain: coded bytes (archive minus the gains header)
    and total bytes vs nogains. No unzip: the archive round trip with gains is exact (job 2668924 and earlier).
Writes <out>.json (one record per arm, rewritten after each arm). Run: python -P guard_lr.py SET OUT.json ARM [ARM ...]"""
import cProfile  # noqa: F401  (data/agent_logs has a profile.py)
import json, os, sys, time  # noqa: E401
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
from ilogs_research.finetune import qwen3  # noqa: E402,F401  (before prepare)
from ilogs_research.finetune import archive_gains as AG  # noqa: E402
import gb_header_probe as GH  # noqa: E402
from ilogs.archive import gb as gb_archive  # noqa: E402
from ilogs_research import versions  # noqa: E402
from ilogs.engine.coder import EngineCoder  # noqa: E402

log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)  # noqa: E731
gset, out = sys.argv[1], Path(sys.argv[2])
arms = [a.split(":") for a in sys.argv[3:]]
V = versions.VERSIONS[os.environ.get("GB_VERSION", "ilogs-gpu-v16.3")]
VM = {k: v for k, v in V["archive"].items() if k in ("vmask_min_tokens", "vmask_max_frac")}
SEG = int(os.environ.get("GB_SEGMENT", "16384"))
c = EngineCoder(V["model"], **dict(V["coder"], segment=SEG, kv_gb=float(os.environ.get("GB_KVGB", "40"))))  # slots do not change bits
x = [d.decode("utf-8", "replace") for d in GH.docs(gset, 64 * (1 << 20))]
nb = sum(len(t.encode()) for t in x)
c.decompress_many(c.compress_many(["hello\n" * 50]))
log(f"{gset}: {len(x)} inputs, {nb} bytes")

def sample(texts, sample_bytes=16_000_000):  # gb_archive.tune_gains' sample rule
    n = [len(t.encode()) for t in texts]
    if sum(n) > sample_bytes:
        k = max(1, int(sum(n) // sample_bytes))
        texts = [texts[i] for o in range(k) for i in range(o, len(texts), k)]
    return texts

def archive(D=None, I=None):
    if D is not None:
        gb_archive.tune_gains = lambda coder, texts, **kw: ({n: v for n, v in D.items() if np.any(v)}, I)
    gb_archive.GAINS_DROP_PCT = 1e9
    torch.cuda.synchronize(); t = time.time()
    a = gb_archive.compress_archive(c, x, 64, 192, None, vmask=True, marker=151669, **VM, **(dict(gains=dict(sample_bytes=1)) if D is not None else {}))
    torch.cuda.synchronize()
    st = c.archive_stats
    return len(a), st.get("gains_bytes", 0), time.time() - t, st["residual"]

recs = []
n0, _, z0, R = archive()
log(f"nogains: {n0} bytes, ratio {nb / n0:.3f}, residual {R}, zip {z0:.0f}s")
recs.append(dict(set=gset, arm="nogains", bytes=nb, out_bytes=n0, ratio=nb / n0, zip_s=z0, residual=R, segment=SEG))
tn = AG.Tuner(c.int_model)
smp = sample(x)
for arm in arms:
    S, lr = int(arm[0]), float(arm[1])
    frac = float(arm[2]) if len(arm) > 2 else 0.1
    mode = arm[3] if len(arm) > 3 else "tail"
    d, info = tn.tune(smp, sample_bytes=16_000_000, epochs=1, lr=lr, seed=0, S=S, heldout_frac=frac, heldout_mode=mode, tmp_dir="/data20/chandan.singh/runs", log=log)
    n1, hb, z1, _ = archive(d, info)
    coded = n1 - hb - len(gb_archive._varint(hb))
    r = dict(set=gset, arm=f"S{S}/lr{lr:g}/ho{frac:g}" + ("" if mode == "tail" else f"/{mode}"), S=S, lr=lr, heldout_frac=frac, bytes=nb, out_bytes=n1, ratio=nb / n1, zip_s=z1,
             header_bytes=hb, real_coded_pct=100 * (coded - n0) / n0, real_total_pct=100 * (n1 - n0) / n0,
             net_est_pct=AG.net_gain_pct(info, R), info={k: v for k, v in info.items() if k not in ("src", "names")}, segment=SEG)
    log(f"{r['arm']}: heldout {info['heldout_gain_pct']}%  net est {r['net_est_pct']}%  real coded {r['real_coded_pct']:+.3f}%  total {r['real_total_pct']:+.3f}%  header {hb}  tune {info['tune_seconds']}s guard {info['guard_seconds']}s")
    recs.append(r)
    out.write_text(json.dumps(recs, indent=1))
out.write_text(json.dumps(recs, indent=1))
log("done")
