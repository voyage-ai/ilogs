"""Release byte-check (H100 side): rebuild an xplat v21 reference archive with the RELEASED code (main HEAD: ilogs.engine.coder,
ilogs.archive.gb) and the released model files (ilogs-lm / ilogs-lm-long), as iv2_make_gb.py --archive-config --fmt0 --kb 0
--files did for the pre-rename references (xplat_h100eval_index/<dir>/archive.ilgb), then diff the two archives.
Expected: same length; the only differing bytes are the int-model sha inside the coder fingerprint (the tensors are identical,
only the safetensors metadata changed)."""
import argparse, glob, json, os, sys, hashlib
sys.path.insert(0, "/data/chandan.singh/misc/ilogs"); sys.path.insert(0, "/data/chandan.singh/misc/ilogs/research/compress")
import torch
from ilogs import versions
from ilogs.engine.coder import EngineCoder
from ilogs.archive import gb as GA
from ilogs_research.minify import minify_exact
ap = argparse.ArgumentParser()
ap.add_argument("--version", default="ilogs-gpu-v21.1")
ap.add_argument("--model", default="/data20/chandan.singh/runs/lp03_ft/v7s_lr12/merged")
ap.add_argument("--int-model", default="/data20/chandan.singh/models/ilogs-lm/model.safetensors")
ap.add_argument("--segment", type=int, default=8192)
ap.add_argument("--ref", default=None, help="xplat_h100eval_index/<dir> (none: only write the release archive)")
ap.add_argument("--api", action="store_true", help="the API archive config (fmt, compact, size tiers; the version's segment), not --fmt0")
ap.add_argument("--files", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
V = versions.VERSIONS[a.version]
c = EngineCoder(a.model, **dict(V["coder"], int_model=a.int_model, **({} if a.api else dict(segment=a.segment))))
raws = [open(f, "rb").read() for f in sorted(glob.glob(a.files + "/*.txt"))]
x = [(minify_exact(r)[0] if V.get("minify") else r).decode("utf-8", "replace") for r in raws]
ACFG = dict(V["archive"]); ACFG.pop("xz_pick", None)
for k in (() if a.api else ("fmt", "compact_max_bytes", "size_tiers")): ACFG.pop(k, None)
blob = GA.compress_archive(c, x, **ACFG)
y = GA.decompress_archive(c, blob)
out = dict(version=a.version, api=a.api, ref=a.ref, int_model=a.int_model, int_sha=c.config.get("int_sha"), fp=c.fp.hex(), len=len(blob),
           roundtrip=y == x, sha16=hashlib.sha256(blob).hexdigest()[:16], ratio=round(sum(len(t.encode()) for t in x) / len(blob), 4))
if a.ref:
    ref = open(a.ref + "/archive.ilgb", "rb").read()
    diff = [i for i in range(min(len(blob), len(ref))) if blob[i] != ref[i]]
    out.update(ref_fp=json.load(open(a.ref + "/index.json"))["fp"], ref_len=len(ref), n_diff=len(diff),
               diff_span=[diff[0], diff[-1]] if diff else None,
               ref_sha16=hashlib.sha256(ref).hexdigest()[:16])
    # the fingerprint's own bytes: where c.fp sits in each archive
    out["fp_at"] = blob.find(c.fp); out["ref_fp_at"] = ref.find(bytes.fromhex(out["ref_fp"]))
    out["only_fp_differs"] = bool(diff) and len(blob) == len(ref) and out["fp_at"] == out["ref_fp_at"] >= 0 and \
        all(out["fp_at"] <= i < out["fp_at"] + len(c.fp) for i in diff)
os.makedirs(a.out, exist_ok=True); open(a.out + "/archive.ilgb", "wb").write(blob)
json.dump(out, open(a.out + "/rel_check.json", "w"), indent=1); print(json.dumps(out))
