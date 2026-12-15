"""Mac check of the packaged backend (ilogs/mac): main's gb.compress_archive / decompress_archive with ilogs.mac.coder.MacCoder on
the Mac GPU must write the same bytes as the released H100 code (rel_ref.py archives, runs/relref/<case>) and unzip exactly.

Run on the Mac from a copy of main's ilogs/ (PYTHONPATH), with the layout of rel_ref.py: model dirs named "merged", int files
in dirs named ilogs-lm / ilogs-lm-long (the fingerprint names them), ILOGS_PAIRS_DIR holding p4096_a1bg:

    PYTHONPATH=~/ilogs-xplat/port/code ILOGS_PAIRS_DIR=~/ilogs-xplat/pairs ../venv/bin/python mac_port_check.py \
        --root ~/ilogs-xplat/port --inputs ~/ilogs-xplat/macinputs --out ~/ilogs-xplat/port/results.json [--cases a b]
"""
import argparse, hashlib, json, os, sys, time

import numpy as np  # noqa: F401
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--inputs", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--cases", nargs="*", default=None)
ap.add_argument("--device", default="mps", help="mps (Metal) or cpu (ilogs/mac/cpu.py)")
a = ap.parse_args()

from ilogs.archive import gb as GA, pairs as P
from ilogs.versions import VERSIONS
from ilogs.mac import coder as MC
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from minify import minify_exact   # research/compress_v1/ilogs_research/minify.py, copied next to this script (as rel_ref.py)
except ImportError:                   # in the repo (Linux CPU check)
    from ilogs_research.minify import minify_exact

if not hasattr(P.set_engine, "__wrapped_mac__") and "set_pairs" not in open(P.__file__).read():   # until main's pairs.set_engine dispatches
    _se = P.set_engine

    def set_engine(eng, pairs, rule, int_path=None):
        if hasattr(eng, "set_pairs"):
            return eng.set_pairs(pairs, rule, int_path)
        return _se(eng, pairs, rule, int_path)
    set_engine.__wrapped_mac__ = True
    P.set_engine = set_engine
    print("pairs.set_engine: dispatch patched in (main has no set_pairs hook yet)", flush=True)

S, L = ("ilogs-gpu-v21.1", "v7s", "ilogs-lm"), ("ilogs-gpu-v21-long-window", "v7l", "ilogs-lm-long")
CASES = {  # name: (version, model, int dir, input set, api config, segment)
    "v21_api_x1_code": S + ("x1_code", True, None),
    "v21_api_x2_multiling": S + ("x2_multiling", True, None),
    "v21l_api_x1_code": L + ("x1_code", True, None),
    "v21_s8k_x1_code": S + ("x1_code", False, 8192),
    "v21_s8k_x2_multiling": S + ("x2_multiling", False, 8192),
    "v21l_s8k_x1_code": L + ("x1_code", False, 8192),
    "v21_s8k_rate_pairlogs_64": S + ("rate_pairlogs_64", False, 8192),
}
def _sync():
    if a.device == "mps":
        torch.mps.synchronize()


res = json.load(open(a.out)) if os.path.exists(a.out) else {}
for name in a.cases or list(CASES):
    ver, mdir, idir, set_, api, seg = CASES[name]
    ref = os.path.join(a.root, "ref", name, "archive.ilgb")
    if not os.path.exists(ref):
        print("no reference:", name, flush=True); continue
    V = VERSIONS[ver]
    t0 = time.time()
    c = MC.MacCoder(os.path.join(a.root, "m", mdir, "merged"), **dict(V["coder"], int_model=os.path.join(a.root, "m", idir, "model.safetensors"),
                    **({} if api else dict(segment=seg))), log=print, device=a.device)
    load_s = time.time() - t0
    fs = sorted(f for f in os.listdir(os.path.join(a.inputs, set_)) if f.endswith(".txt"))
    raws = [open(os.path.join(a.inputs, set_, f), "rb").read() for f in fs]
    x = [(minify_exact(r)[0] if V.get("minify") else r).decode("utf-8", "replace") for r in raws]
    acfg = dict(V["archive"]); acfg.pop("xz_pick", None)
    for k in (() if api else ("fmt", "compact_max_bytes", "size_tiers")):
        acfg.pop(k, None)
    nb = sum(len(t.encode()) for t in x)
    t = time.time(); blob = GA.compress_archive(c, x, **acfg); _sync(); zip_s = time.time() - t
    rb = open(ref, "rb").read()
    t = time.time(); y = GA.decompress_archive(c, blob); unzip_s = time.time() - t
    r = dict(version=ver, set=set_, api=api, segment=seg, inputs=len(x), bytes=nb, ratio=round(nb / len(blob), 4), fp=c.fp.hex(),
             zip_identical=blob == rb, exact=y == x, archive_sha16=hashlib.sha256(blob).hexdigest()[:16],
             ref_sha16=hashlib.sha256(rb).hexdigest()[:16], load_s=round(load_s, 1), selfcheck_s=round(c.selfcheck_s, 1),
             zip_s=round(zip_s, 1), unzip_s=round(unzip_s, 1), zip_h_per_gb=round(zip_s / 3600 / (nb / 1e9), 2),
             unzip_h_per_gb=round(unzip_s / 3600 / (nb / 1e9), 2), nmix_probe=c.stats.get("nmix_probe"),
             torch=torch.__version__, device=a.device, threads=torch.get_num_threads(), when=time.strftime("%Y-%m-%d %H:%M:%S"))
    if not r["zip_identical"]:
        n = min(len(rb), len(blob))
        r["first_diff"] = next((i for i in range(n) if rb[i] != blob[i]), n); r["len"], r["ref_len"] = len(blob), len(rb)
    res[name] = r
    json.dump(res, open(a.out, "w"), indent=1)
    print("MAC_PORT", name, json.dumps(r), flush=True)
    del c
    if a.device == "mps":
        torch.mps.empty_cache()
print("MAC_PORT_ALL_OK" if res and all(v["zip_identical"] and v["exact"] for v in res.values()) else "MAC_PORT_FAIL", flush=True)
