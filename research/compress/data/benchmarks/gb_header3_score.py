"""Header levers, round 3 (copy of gb_header2_score.py writing to gbhdr3 / results/gb_header3; a variant part "wdL.C"
adds kind wdict with ILOGS_WDICT=L,C, "wlL.C" kind wline with ILOGS_WLINE=L,C). Round 2 docs: (report 01b Table 0b row 15): zip SET's first MB megabytes as a GB archive with a version's archive
config (default ilogs-gpu-v17.6-s4k: token pairs, fields auto, copies 48/128, marker, packed vocabulary; per-archive gains
OFF, which only nudges bits) and save everything needed to profile the coder's event stream by content family:
per-event model bits (log2 of the integer CDF interval; markers excluded), the events (ids >= 151936 are pairs), segment
lengths in events, the pair dictionary, the global token stream G after hoist + fields (+ the variant's transforms), the
copy-parse keep mask, and the transformed texts. VARIANTs: "base" (the version's fields) or extra kinds of ilogs/archive/xforms.py
joined by "+", appended to the version's fields (e.g. "lnum" or "lnum2+jkeys"); a part "hN" sets the hoist threshold to N.
Writes /data20/chandan.singh/runs/gbhdr3/<SET>_<MB>_<VARIANT>.npz (+ _texts.pkl for base) and appends a JSON line to
data/benchmarks/results/gb_header3/score.jsonl (ratio, side bytes, residual tokens, events, bits, simulated steps).
Run: GB_VERSION=ilogs-gpu-v17.6-s4k .venv/bin/python data/benchmarks/gb_header2_score.py SET[,SET..] MB VARIANT [VARIANT ...]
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

OUTD = Path("/data20/chandan.singh/runs/gbhdr3"); OUTD.mkdir(parents=True, exist_ok=True)
RES = ROOT / "data/benchmarks/results/gb_header3"; RES.mkdir(parents=True, exist_ok=True)
sets, mb, variants = sys.argv[1].split(","), int(sys.argv[2]), sys.argv[3:] or ["base"]
VER = os.environ.get("GB_VERSION", "ilogs-gpu-v17.6-s4k")
V = versions.VERSIONS[VER]
c = EngineCoder(V["model"], **V["coder"])
A = {k: v for k, v in V["archive"].items() if k != "gains"}
c.decompress_many(c.compress_many(["hello\n" * 50]))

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


def enc(texts, *a, **k):
    cap["texts"] = list(texts)
    return _enc(texts, *a, **k)


c._zip_bounds_mk, gb_archive.parse, P.zip_side, c.encode_texts = zb, parse, zs, enc
for gset in sets:
    texts0 = load_texts(gset, mb)
    nb = sum(len(t.encode()) for t in texts0)
    for var in variants:
        cap.clear()
        kw = dict(A)
        parts = [] if var == "base" else var.split("+")
        hz = [q for q in parts if q[0] == "h" and q[1:].isdigit()]  # hN: hoist threshold N instead of the version's
        c.hoist = int(hz[-1][1:]) if hz else V["coder"].get("hoist")
        wd = [q for q in parts if q.startswith("wd") and q[2:3].isdigit()]
        if wd:
            os.environ["ILOGS_WDICT"] = wd[-1][2:].replace(".", ",")
        wl = [q for q in parts if q.startswith("wl") and q[2:3].isdigit()]
        if wl:
            os.environ["ILOGS_WLINE"] = wl[-1][2:].replace(".", ",")
        kinds = tuple("wdict" if q in wd else "wline" if q in wl else q for q in parts if q not in hz)
        if kinds:
            kw["fields"] = tuple(A.get("fields") or ()) + kinds
        t = time.time()
        a = gb_archive.compress_archive(c, texts0, **kw)
        z = time.time() - t
        st = c.archive_stats
        rt = None
        if os.environ.get("RT") == "1":  # full round trip (unzip on the GPU)
            rt = gb_archive.decompress_archive(c, a) == texts0
        hit = cap["bits"] < 1
        steps = rounds(hit, cap["seglens"])
        np.savez_compressed(OUTD / f"{gset}_{mb}_{var}.npz", bits=cap["bits"], ev=cap["ev"], seglens=cap["seglens"],
                            G=cap["G"], keep=np.packbits(cap["keep"]), n=len(cap["G"]), pairs=cap.get("pairs", np.zeros((0, 2), np.int32)))
        if var == "base" or os.environ.get("SAVE_TEXTS") == "1":
            pickle.dump(cap["texts"], open(OUTD / f"{gset}_{mb}_{var}_texts.pkl", "wb"))
        r = dict(set=gset, mb=mb, variant=var, version=VER, gains=False, bytes=nb, arch_bytes=len(a), side_bytes=st.get("fields_bytes", 0),
                 ratio=nb / len(a), zip_s=round(z, 1), fields_s=round(st.get("fields_s", 0), 2), tokens=st["tokens"], residual=st["residual"],
                 events=int(len(cap["ev"])), copies=st["copies"], res_bits=float(cap["bits"].sum()), hit1=float(hit.mean()),
                 sim_steps=int(steps), roundtrip=rt, job=os.environ.get("SLURM_JOB_ID"))
        print(json.dumps(r), flush=True)
        open(RES / "score.jsonl", "a").write(json.dumps(r) + "\n")
