"""Capture the coded event segments of the released coder (ilogs-gpu-v21.1, API compress) on ~3 MB per text type (8K
segments by the size tiers): every _zip_bounds call's segments (markers included; the model's input row 0 is coder.start)."""
import sys, os, glob, json, pickle, numpy as np
sys.path.insert(0, "/data/chandan.singh/misc/ilogs")
from ilogs.engine import coder as EC
from ilogs import api
OUT = "/data20/chandan.singh/runs/ratio_proto/segs"; os.makedirs(OUT, exist_ok=True)
H = "/data20/chandan.singh/data/h100eval"
SETS = {"code": f"{H}/x1_code", "multiling": f"{H}/x2_multiling", "enwik8": f"{H}/rate_enwik8_64", "pairlogs": f"{H}/rate_pairlogs_64",
        "agent": f"{H}/mix_170", "hdfs": "/data/chandan.singh/misc/ilogs/research/compress/data/sample_texts/HDFS_2k.log"}
CAP = 3 << 20
CALLS = []
_zb = EC.EngineCoder._zip_bounds
def _hook(self, segs, sink=None):
    CALLS.append(([np.asarray(s, np.int64).copy() for s in segs], int(self.start), int(getattr(self, "marker", -1) or -1)))
    return _zb(self, segs, sink=sink)
EC.EngineCoder._zip_bounds = _hook
for name, p in SETS.items():
    files = sorted(glob.glob(p + "/*.txt")) if os.path.isdir(p) else [p]
    if name == "agent": files = files[100:]          # agent sessions (the first ~100 of mix_170 are wiki)
    raw = b""
    for f in files:
        raw += open(f, "rb").read()
        if len(raw) >= CAP: break
    raw = raw[:CAP]
    CALLS.clear()
    arc = api.compress(raw)
    print(name, len(raw), len(arc), round(len(raw) / len(arc), 4), "calls", len(CALLS), [sum(len(s) for s in c[0]) for c in CALLS], flush=True)
    pickle.dump({"raw_bytes": len(raw), "archive_bytes": len(arc), "calls": CALLS}, open(f"{OUT}/{name}.pkl", "wb"))
