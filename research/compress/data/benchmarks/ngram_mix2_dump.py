"""ngram-mix (exact design), GPU part: like ngram_mix_dump.py, but records each coded row's plain (lo, hi) and the packed
vocabulary maps, so ngram_mix_fit.py scores the exact integer mixture (ngram_mix.mixed_bounds_np). Also loads training /
held-out text for the weight fit: heldout_agent, heldout_syslog (G.docs) and train_<source> (the source's parquet rows,
/data20/chandan.singh/data/agent_logs/sessions/<source>, e.g. train_fineweb_edu).
-> /data20/chandan.singh/runs/ngram_mix/x_<set>_<mb>_<segment>.npz (y, seg, lo, hi, x, xmap, xok, info).
Run (1 GPU): [SEGMENT=4096] .venv/bin/python data/benchmarks/ngram_mix2_dump.py SET MB [VERSION]
"""
import json, os, sys, time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
import gb_header_probe as G  # noqa: E402
from ilogs.archive import gb as gb_archive  # noqa: E402
from ilogs_research import versions  # noqa: E402
from ilogs.engine import coder as EC  # noqa: E402
from ilogs_research.minify import minify_exact  # noqa: E402

OUT = Path("/data20/chandan.singh/runs/ngram_mix")
gset, mb = sys.argv[1], float(sys.argv[2])
VER = sys.argv[3] if len(sys.argv) > 3 else "ilogs-gpu-v19.9"
V = versions.VERSIONS[VER]
A = dict(V["archive"])
A.pop("size_tiers", None)
m_far, m_near, marker = A.pop("m_far"), A.pop("m_near"), A.pop("marker")
VM = {k: v for k, v in A.items() if k in ("vmask", "vmask_min_tokens", "vmask_max_frac", "vpack", "pairs", "fields", "copy_dp_on", "fmt",
                                         "vfull_max_tokens", "compact_max_bytes")}


def docs(name, limit):
    if not name.startswith("train_"):
        yield from G.docs(name, limit)
        return
    n = 0
    for f in sorted((G.S / name[6:]).glob("part-*.parquet")):
        for b in pq.ParquetFile(f).iter_batches(columns=["text"], batch_size=256):
            for t in b.column(0).to_pylist():
                if t:
                    x = minify_exact(t.encode())[0]
                    yield x
                    n += len(x)
                    if n >= limit:
                        return


t0 = time.time()
c = EC.EngineCoder(V["model"], **dict(V["coder"], **({"segment": int(os.environ["SEGMENT"])} if os.environ.get("SEGMENT") else {})))
c.decompress_many(c.compress_many(["hello\n" * 50]))
load_s = time.time() - t0
x = [d.decode("utf-8", "replace") for d in docs(gset, int(mb * (1 << 20)))]
nb = sum(len(t.encode()) for t in x)
CAP = dict(on=False, segs=[], lo=[], hi=[], pk=None)
_orig = EC.EngineCoder._zip_bounds


def _zb(self, segs):
    out = _orig(self, segs)
    if CAP["on"]:
        pk = getattr(self.eng, "pk", None)
        CAP["pk"] = None if pk is None else (pk["inv"].cpu().numpy(), pk["ok"].cpu().numpy(), int(pk["P"]))
        for s, (lo, hi) in zip(segs, out):
            CAP["segs"].append(np.asarray(s, dtype=np.int32)); CAP["lo"].append(np.asarray(lo, np.int64)); CAP["hi"].append(np.asarray(hi, np.int64))
    return out


EC.EngineCoder._zip_bounds = _zb
CAP["on"] = True
torch.cuda.synchronize(); t = time.time()
a = gb_archive.compress_archive(c, x, m_far, m_near, None, marker=marker, **VM)
torch.cuda.synchronize(); zip_s = time.time() - t
CAP["on"] = False
st = c.archive_stats
lens = np.array([len(s) for s in CAP["segs"]], np.int64)
y = np.concatenate(CAP["segs"]); lo = np.concatenate(CAP["lo"]); hi = np.concatenate(CAP["hi"])
seg = np.repeat(np.arange(len(lens), dtype=np.int32), lens)
if CAP["pk"] is None:
    Vv = int(c.eng.V)
    xmap = np.arange(Vv + 1, dtype=np.int64); xok = np.r_[np.ones(Vv, bool), False]; P = Vv
else:
    xmap, xok, P = CAP["pk"]
coded = y != marker
xs = xmap[np.clip(y, 0, len(xmap) - 1)]
bits = 30 - np.log2(np.maximum(hi - lo, 1)[coded].astype(np.float64))
info = dict(set=gset, mb=mb, version=VER, bytes=nb, inputs=len(x), archive_bytes=len(a), ratio=nb / len(a), body_bytes=sum(st.get("body_bytes") or [0]),
            segment=c.segment, segments=int(len(lens)), events=int(coded.sum()), markers=int((~coded).sum()), P=int(P),
            model_bytes=float(bits.sum() / 8), zip_s=round(zip_s, 2), load_s=round(load_s, 2), job=os.environ.get("SLURM_JOB_ID"))
OUT.mkdir(parents=True, exist_ok=True)
fn = OUT / f"x_{gset}_{int(mb)}_{c.segment}.npz"
np.savez(fn, y=y, seg=seg, lo=lo, hi=hi, x=xs, xmap=xmap, xok=xok, info=json.dumps(info))
print(json.dumps(info), flush=True)
