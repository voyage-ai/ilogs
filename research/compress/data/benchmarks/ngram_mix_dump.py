"""ngram-mix probe, GPU part: the exact per-event code lengths of a version's GB-archive zip (token ids and integer CDF
intervals only, no text). Zips SET's first MB megabytes with gb_archive.compress_archive under the version's archive settings
(hoist, fields, copies m_far/m_near, splice markers, token pairs, packed vocabulary) and records what EngineCoder._zip_bounds
codes: per segment (archive order) its event ids (markers included; they are placed from the copy list and not coded) and the
true event's interval width f = hi - lo in the coder's integer CDF (total 2^30, intv2_ref.TOTAL), so bits = 30 - log2(f).
-> /data20/chandan.singh/runs/ngram_mix/<set>_<mb>_<segment>.npz (y int32 [n], f int64 [n], seg int32 [n], info json).
Checks: sum(bits) / 8 against the archive's body bytes. Analysis: data/benchmarks/ngram_mix_sim.py (CPU).
Run (1 GPU): [SEGMENT=4096] .venv/bin/python data/benchmarks/ngram_mix_dump.py SET MB [VERSION]   (slurm_scripts/il01b_ngram_mix.sbatch)
"""
import json, os, sys, time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
import gb_header_probe as G  # noqa: E402
from ilogs.archive import gb as gb_archive  # noqa: E402
from ilogs_research import versions  # noqa: E402
from ilogs.engine import coder as EC  # noqa: E402
from ilogs.engine.intv2_ref import TOTAL  # noqa: E402

OUT = Path("/data20/chandan.singh/runs/ngram_mix")
gset, mb = sys.argv[1], float(sys.argv[2])
VER = sys.argv[3] if len(sys.argv) > 3 else "ilogs-gpu-v19.9"
V = versions.VERSIONS[VER]
A = dict(V["archive"])
A.pop("size_tiers", None)
m_far, m_near, marker = A.pop("m_far"), A.pop("m_near"), A.pop("marker")
VM = {k: v for k, v in A.items() if k in ("vmask", "vmask_min_tokens", "vmask_max_frac", "vpack", "pairs", "fields", "copy_dp_on", "fmt",
                                         "vfull_max_tokens", "compact_max_bytes")}
t0 = time.time()
c = EC.EngineCoder(V["model"], **dict(V["coder"], **({"segment": int(os.environ["SEGMENT"])} if os.environ.get("SEGMENT") else {})))
c.decompress_many(c.compress_many(["hello\n" * 50]))
load_s = time.time() - t0
x = [d.decode("utf-8", "replace") for d in G.docs(gset, int(mb * (1 << 20)))]
nb = sum(len(t.encode()) for t in x)

CAP = dict(on=False, segs=[], f=[])
_orig = EC.EngineCoder._zip_bounds


def _zb(self, segs):
    out = _orig(self, segs)
    if CAP["on"]:
        for s, (lo, hi) in zip(segs, out):
            CAP["segs"].append(np.asarray(s, dtype=np.int32)); CAP["f"].append(np.asarray(hi, np.int64) - np.asarray(lo, np.int64))
    return out


EC.EngineCoder._zip_bounds = _zb
CAP["on"] = True
torch.cuda.synchronize(); t = time.time()
a = gb_archive.compress_archive(c, x, m_far, m_near, None, marker=marker, **VM)
torch.cuda.synchronize(); zip_s = time.time() - t
CAP["on"] = False
st = c.archive_stats
lens = np.array([len(s) for s in CAP["segs"]], np.int64)
y = np.concatenate(CAP["segs"]); f = np.concatenate(CAP["f"])
seg = np.repeat(np.arange(len(lens), dtype=np.int32), lens)
coded = y != marker
bits = TOTAL.bit_length() - 1 - np.log2(np.maximum(f[coded], 1).astype(np.float64))
body = sum(st.get("body_bytes") or [0])
info = dict(set=gset, mb=mb, version=VER, bytes=nb, inputs=len(x), archive_bytes=len(a), ratio=nb / len(a), body_bytes=body,
            hdr_bytes=st.get("hdr_bytes"), segment=c.segment, segments=int(len(lens)), events=int(coded.sum()), markers=int((~coded).sum()),
            residual_tokens=st.get("residual"), tokens=st.get("tokens"), model_bytes=float(bits.sum() / 8), zero_f=int((f[coded] <= 0).sum()),
            total=int(TOTAL), zip_s=round(zip_s, 2), load_s=round(load_s, 2), job=os.environ.get("SLURM_JOB_ID"),
            vocab_present=st.get("present_ids"))
OUT.mkdir(parents=True, exist_ok=True)
fn = OUT / f"{gset}_{int(mb)}_{c.segment}.npz"
np.savez(fn, y=y, f=f, seg=seg, info=json.dumps(info))
print(json.dumps(info), flush=True)
