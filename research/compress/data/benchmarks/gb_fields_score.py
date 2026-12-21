"""Per-token model bits for the GB field probe (one GPU): zip SET's first MB megabytes as a v17.4-s4k GB archive (64/192/mk,
no gains) and save the bits the coder spends on every residual token (log2 of its integer CDF interval, markers excluded),
the archive ratio and the zip stats. VARIANTs: "base", or field kinds of ilogs/archive/fields.py joined by "+" (archive fields=...).
Writes /data20/chandan.singh/runs/gbfields/score_<SET>_<MB>_<VARIANT>.npz (bits, keep-order) and appends a JSON line to
data/benchmarks/results/gb_fields/score.jsonl.
Run: GB_VERSION=ilogs-gpu-v17.4-s4k .venv/bin/python data/benchmarks/gb_fields_score.py SET MB VARIANT [VARIANT ...]
"""
import json, os, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
from ilogs.archive import gb as gb_archive  # noqa: E402
from ilogs_research import versions  # noqa: E402
from ilogs.engine.coder import EngineCoder  # noqa: E402
from gb_fields_probe import CACHE, load_texts  # noqa: E402

gset, mb, variants = sys.argv[1], int(sys.argv[2]), sys.argv[3:] or ["base"]
VER = os.environ.get("GB_VERSION", "ilogs-gpu-v17.4-s4k")
V = versions.VERSIONS[VER]
c = EngineCoder(V["model"], **V["coder"])
VM = {k: v for k, v in V["archive"].items() if k in ("vmask_min_tokens", "vmask_max_frac", "vpack")}
texts0 = load_texts(gset, mb)
nb = sum(len(t.encode()) for t in texts0)
out = ROOT / "data/benchmarks/results/gb_fields"; out.mkdir(parents=True, exist_ok=True)

cap = {}
_orig = c._zip_bounds_mk


def _wrap(segs, segm):
    r = _orig(segs, segm)
    cap["seglens"] = np.asarray([len(x) for x in segs], dtype=np.int32)
    cap["toks"] = np.concatenate([np.asarray(x, dtype=np.int32) for x in segs])
    cap["bits"] = np.concatenate([30.0 - np.log2(np.maximum((hi - lo).astype(np.float64), 1.0)) for lo, hi in r]).astype(np.float32)
    return r


c._zip_bounds_mk = _wrap
for var in variants:
    fields = None if var == "base" else tuple(var.split("+"))
    t = time.time()
    a = gb_archive.compress_archive(c, texts0, 64, 192, None, marker=151669, fields=fields, **VM)
    z = time.time() - t
    st = c.archive_stats
    np.savez_compressed(CACHE / f"score_{gset}_{mb}_{var}.npz", bits=cap["bits"], seglens=cap["seglens"], toks=cap["toks"])
    r = dict(set=gset, mb=mb, variant=var, version=VER, bytes=nb, arch_bytes=len(a), side_bytes=st.get("fields_bytes", 0),
             ratio=nb / len(a), zip_s=round(z, 1), tokens=st["tokens"], residual=st["residual"], copies=st["copies"],
             res_bits=float(cap["bits"].sum()), hit1=float((cap["bits"] < 1).mean()), job=os.environ.get("SLURM_JOB_ID"))
    print(json.dumps(r), flush=True)
    open(out / "score.jsonl", "a").write(json.dumps(r) + "\n")
