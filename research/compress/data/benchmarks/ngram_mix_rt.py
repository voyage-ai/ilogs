"""ngram-mix (exact design) engine checks on one GPU: SET's first MB megabytes zipped by VERSION's GB archive without and with the
mixture (table id NMIX, 0 = $ILOGS_NMIX_TABLE), the mixture twice (byte determinism), each unzipped and compared with the input.
Also checks the zip kernels against the numpy reference: every coded row's mixed (lo, hi) equals ngram_mix.mixed_bounds_np of the
plain run's (lo, hi) with ngram_mix.zip_rows' drafts. Times zip / unzip per arm (model load excluded, one run each).
-> data/benchmarks/results/ngram_mix/rt_<set>_<mb>_<segment>.json
Run: [SEGMENT=4096] NMIX=0 ILOGS_NMIX_TABLE=... .venv/bin/python data/benchmarks/ngram_mix_rt.py SET MB [VERSION]
"""
import hashlib, json, os, sys, time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
import gb_header_probe as G  # noqa: E402
from ilogs.archive import gb as gb_archive
from ilogs.engine import ngram_mix as NM  # noqa: E402
from ilogs_research import versions  # noqa: E402
from ilogs.engine import coder as EC  # noqa: E402

gset, mb = sys.argv[1], float(sys.argv[2])
VER = sys.argv[3] if len(sys.argv) > 3 else "ilogs-gpu-v19.10"
NMIX = int(os.environ.get("NMIX", "0"))
V = versions.VERSIONS[VER]
A = dict(V["archive"])
for k in ("size_tiers", "nmix"):
    A.pop(k, None)
A.pop("fmt", None); A.pop("compact_max_bytes", None)  # the per-GB layout (GB_FMT0)
m_far, m_near, marker = A.pop("m_far"), A.pop("m_near"), A.pop("marker")
c = EC.EngineCoder(V["model"], **dict(V["coder"], **({"segment": int(os.environ["SEGMENT"])} if os.environ.get("SEGMENT") else {})))
c.decompress_many(c.compress_many(["hello\n" * 50]))
x = [d.decode("utf-8", "replace") for d in G.docs(gset, int(mb * (1 << 20)))]
nb = sum(len(t.encode()) for t in x)
CAP = dict(on=None, segs={}, lo={}, hi={}, pk=None)
_orig = EC.EngineCoder._zip_bounds


def _zb(self, segs):
    out = _orig(self, segs)
    k = CAP["on"]
    if k is not None:
        pk = getattr(self.eng, "pk", None)
        CAP["pk"] = None if pk is None else (pk["inv"].cpu().numpy(), pk["ok"].cpu().numpy(), int(pk["P"]))
        CAP["segs"].setdefault(k, []).extend(np.asarray(s, np.int64) for s in segs)
        CAP["lo"].setdefault(k, []).extend(np.asarray(lo, np.int64) for lo, _ in out)
        CAP["hi"].setdefault(k, []).extend(np.asarray(hi, np.int64) for _, hi in out)
    return out


EC.EngineCoder._zip_bounds = _zb
res = dict(set=gset, mb=mb, version=VER, segment=c.segment, nmix=NMIX, bytes=nb, slots=c.slots, job=os.environ.get("SLURM_JOB_ID"),
           lam16=NM.table(NMIX).tolist(), arms={})
for arm, nm in (("plain", None), ("mix", NMIX), ("mix2", NMIX), ("plain2", None)):
    CAP["on"] = arm
    torch.cuda.synchronize(); t = time.time()
    a = gb_archive.compress_archive(c, x, m_far, m_near, None, marker=marker, nmix=nm, **A)
    torch.cuda.synchronize(); z = time.time() - t
    CAP["on"] = None
    zst = dict(c.stats.get("nmix") or {})
    t = time.time(); y = gb_archive.decompress_archive(c, a); torch.cuda.synchronize(); u = time.time() - t
    ust = {k: c.stats.get(k) for k in ("unzip_steps", "drain_steps", "unzip_gpu_s", "steady_s", "steady_tokens", "drain_s", "accepted_per_step", "slot_steps")}
    res["arms"][arm] = dict(ratio=nb / len(a), out_bytes=len(a), sha=hashlib.sha256(a).hexdigest()[:16], zip_s=round(z, 2), unzip_s=round(u, 2),
                            roundtrip=y == x, zip_nmix=zst, unzip=ust)
    print(arm, json.dumps(res["arms"][arm]), flush=True)
r = res["arms"]
res["deterministic"] = r["mix"]["sha"] == r["mix2"]["sha"]
res["ratio_gain_pct"] = round(100 * (r["mix"]["ratio"] / r["plain"]["ratio"] - 1), 3)
res["plain_deterministic"] = r["plain"]["sha"] == r["plain2"]["sha"]
for k in ("zip_s", "unzip_s"):  # warm arms (second of each): the mixture's time overhead
    res[k + "_overhead_pct"] = round(100 * (r["mix2"][k] / r["plain2"][k] - 1), 2)
u0, u1 = r["plain2"]["unzip"], r["mix2"]["unzip"]
if u0.get("steady_s") and u1.get("steady_s"):
    res["steady_step_ms"] = [round(1e3 * u0["steady_s"] / max(u0["unzip_steps"] - u0["drain_steps"], 1), 3), round(1e3 * u1["steady_s"] / max(u1["unzip_steps"] - u1["drain_steps"], 1), 3)]
    res["steady_tok_s"] = [round(u0["steady_tokens"] / u0["steady_s"]), round(u1["steady_tokens"] / u1["steady_s"])]
# reference check of the zip kernels
s0, s1 = CAP["segs"]["plain"], CAP["segs"]["mix"]
same = len(s0) == len(s1) and all(np.array_equal(a_, b_) for a_, b_ in zip(s0, s1))
ref = dict(same_rows=same)
if same:
    lo0, hi0, lo1, hi1 = (np.concatenate(CAP[k][a_]) for k, a_ in (("lo", "plain"), ("hi", "plain"), ("lo", "mix"), ("hi", "mix")))
    y_ = np.concatenate(s0)
    DR, LL = NM.zip_rows(s0, marker, c.segment, NM.table(NMIX))
    if CAP["pk"] is None:
        P = int(c.eng.V); xm = np.arange(P + 1); xo = np.r_[np.ones(P, bool), False]
    else:
        xm, xo, P = CAP["pk"]
    coded = y_ != marker
    di = np.clip(DR, 0, len(xm) - 1)
    dp = np.where((DR >= 0) & xo[di] & (LL > 0), xm[di], -1)
    xs = xm[np.clip(y_, 0, len(xm) - 1)]
    elo, ehi = NM.mixed_bounds_np(lo0, hi0, xs, dp, np.where(dp >= 0, LL, 0), NM.TOTAL - 2 * P)
    okc = coded & (hi0 > lo0)
    ref.update(rows=int(okc.sum()), lo_eq=bool((elo[okc] == lo1[okc]).all()), hi_eq=bool((ehi[okc] == hi1[okc]).all()),
               drafts=int((dp >= 0).sum()), hits=int(((DR == y_) & (dp >= 0)).sum()),
               model_bits_plain=float((30 - np.log2((hi0 - lo0)[okc])).sum()), model_bits_mix=float((30 - np.log2((hi1 - lo1)[okc])).sum()))
    ref["saved_pct_model_bits"] = round(100 * (1 - ref["model_bits_mix"] / ref["model_bits_plain"]), 3)
res["ref"] = ref
print(json.dumps({k: v for k, v in res.items() if k not in ("arms", "lam16")}), flush=True)
out = ROOT / "data/benchmarks/results/ngram_mix"
json.dump(res, open(out / f"rt_{gset}_{int(mb)}_{c.segment}.json", "w"), indent=1)
