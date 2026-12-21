"""Preprocessing round 4 (2026-12-12, general transforms on ilogs-gpu-v19): zip SET's first MB megabytes as a GB archive with
v19's archive config at 16K segments and save what is needed to profile the event stream by token class
(data/benchmarks/pre_profile.py): per-event model bits (log2 of the integer CDF interval), events (ids >= 151936 are pairs),
segment lengths, the pair dictionary, G after hoist + fields, the copy-parse keep mask and the transformed texts. Zip-time
copy hints (copy_dp) are OFF here so the zip pass is captured once (they change about 1-2% of events on PairLogs).
VARIANTs: "base" or extra field kinds joined by "+" appended to the version's fields (e.g. "nfld").
Writes /data20/chandan.singh/runs/pre/score/<SET>_<MB>_<VARIANT>.npz (+ _texts.pkl) and appends to
data/benchmarks/results/pre/score.jsonl. Run: GB_VERSION=ilogs-gpu-v19 .venv/bin/python data/benchmarks/pre_score.py SET[,SET..] MB VARIANT ...
"""
import json, os, pickle, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
from ilogs.archive import gb as gb_archive
from ilogs.archive import pairs as P  # noqa: E402
from ilogs_research import versions  # noqa: E402
from ilogs.engine.coder import EngineCoder  # noqa: E402
from gb_fields_probe import load_texts, rounds  # noqa: E402

OUTD = Path("/data20/chandan.singh/runs/pre/score"); OUTD.mkdir(parents=True, exist_ok=True)
RES = ROOT / "data/benchmarks/results/pre"; RES.mkdir(parents=True, exist_ok=True)
sets, mb, variants = sys.argv[1].split(","), int(sys.argv[2]), sys.argv[3:] or ["base"]
VER = os.environ.get("GB_VERSION", "ilogs-gpu-v19")
V = versions.VERSIONS[VER]
seg = int(os.environ.get("GB_SEGMENT", V["coder"]["segment"]))
c = EngineCoder(V["model"], **dict(V["coder"], segment=seg))
A = {k: v for k, v in V["archive"].items() if k != "gains"}
A["copy_dp_on"] = False
c.decompress_many(c.compress_many(["hello\n" * 50]))
MARKER = A.pop("marker", None)
cap = {}
_zb, _parse, _zs, _enc = c._zip_bounds_mk, gb_archive.parse, P.zip_side, c.encode_texts


def zb(segs, segm):
    r = _zb(segs, segm)
    cap["seglens"] = np.asarray([len(x) for x in segs], dtype=np.int32)
    cap["ev"] = np.concatenate([np.asarray(x, dtype=np.int32) for x in segs])
    cap["bits"] = np.concatenate([30.0 - np.log2(np.maximum((hi - lo).astype(np.float64), 1.0)) for lo, hi in r]).astype(np.float32)
    return r


def parse(G, *a):
    keep, cp = _parse(G, *a)
    cap["G"], cap["keep"] = G.copy(), keep.copy()
    return keep, cp


def zs(*a, **k):
    r = _zs(*a, **k)
    cap["pairs"] = np.asarray(r[3], dtype=np.int32)
    return r


c._zip_bounds_mk, gb_archive.parse, P.zip_side = zb, parse, zs
_ext = None
from ilogs.archive import fields as gb_fields  # noqa: E402
_ext = gb_fields.extract


def ext(texts, kinds):
    r = _ext(texts, kinds)
    cap["texts"] = list(r[0])
    return r


gb_fields.extract = ext
os.environ["ILOGS_PREP_PROC"] = "0"
gb_archive.PREP_PROC = False
for gset in sets:
    texts0 = load_texts(gset, mb)
    nb = sum(len(t.encode()) for t in texts0)
    for var in variants:
        cap.clear()
        kw = dict(A)
        parts = [] if var == "base" else var.split("+")
        if parts:
            kw["fields"] = tuple(A.get("fields") or ()) + tuple(parts)
        t = time.time()
        a = gb_archive.compress_archive(c, texts0, m_far=kw.pop("m_far", 48), m_near=kw.pop("m_near", 128), marker=MARKER, **kw)
        z = time.time() - t
        st = c.archive_stats
        rt = None
        if os.environ.get("RT") == "1":
            rt = gb_archive.decompress_archive(c, a) == texts0
        hit = cap["bits"] < 1
        steps = rounds(hit, cap["seglens"])
        np.savez_compressed(OUTD / f"{gset}_{mb}_{var}.npz", bits=cap["bits"], ev=cap["ev"], seglens=cap["seglens"],
                            G=cap["G"], keep=np.packbits(cap["keep"]), n=len(cap["G"]), pairs=cap.get("pairs", np.zeros((0, 2), np.int32)))
        pickle.dump(cap["texts"], open(OUTD / f"{gset}_{mb}_{var}_texts.pkl", "wb"))
        r = dict(set=gset, mb=mb, variant=var, version=VER, segment=seg, bytes=nb, arch_bytes=len(a), side_bytes=st.get("fields_bytes", 0),
                 ratio=nb / len(a), zip_s=round(z, 1), fields_s=round(st.get("fields_s", 0), 2), tokens=st["tokens"], residual=st["residual"],
                 events=int(len(cap["ev"])), copies=st["copies"], res_bits=float(cap["bits"].sum()), hit1=float(hit.mean()),
                 sim_steps=int(steps), roundtrip=rt, job=os.environ.get("SLURM_JOB_ID"))
        print(json.dumps(r), flush=True)
        open(RES / "score.jsonl", "a").write(json.dumps(r) + "\n")
