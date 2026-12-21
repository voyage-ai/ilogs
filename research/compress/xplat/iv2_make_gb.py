"""Make a v15 GB archive (ilogs/gb_archive.py, version 2) on the H100 for the Mac decoder (xplat/iv2_unzip.py): the first MB
megabytes of a 1 GB probe set (data/benchmarks/gb_header_probe.py docs, minify_exact applied there) zipped by
ilogs-gpu-v14.1's coder as one archive (copies over the whole chunk; the active-vocabulary mask when the chunk has 4M+ tokens
and uses <= 10% of the vocabulary), unzipped on the GPU, and written to --out with index.json (per input: sha256 of the text,
bytes). Main checkout used read-only.

    PYTHONPATH=<main> <main>/.venv/bin/python xplat/iv2_make_gb.py --set clp_logs --mb 24 --out <dir>
"""
import argparse, hashlib, json, os, sys, time
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--set", default="clp_logs")
ap.add_argument("--mb", type=float, default=24)
ap.add_argument("--version", default="ilogs-gpu-v14.1")
ap.add_argument("--out", required=True)
ap.add_argument("--marker", type=int, default=None, help="v15 splice marker id (151669); any int-v3 model with that input row")
ap.add_argument("--no-vmask", action="store_true")
ap.add_argument("--model", default=None, help="another merged checkpoint (the v15 heal) with the version's coder")
ap.add_argument("--int-model", default=None)
ap.add_argument("--k4", action="store_true")
ap.add_argument("--files", nargs="*", default=None, help="inputs: these files cut to --kb KB (minify_exact when the version minifies) instead of --set")
ap.add_argument("--kb", type=int, default=1000, help="cut each file to KB kilobytes; 0 = whole files")
ap.add_argument("--archive-config", action="store_true", help="the version's archive dict (vmask thresholds, marker, gains, m_far / m_near), as the H100 bench")
ap.add_argument("--no-gains", action="store_true", help="drop the archive config's per-archive gains (main's gain tuning fails on pair models, 2026-12-11)")
ap.add_argument("--gains-from", default=None, help="archive dir: use its gain deltas (flag 4) instead of tuning (fixed-gains reference runs)")
ap.add_argument("--segment", type=int, default=None, help="override the version's segment length (tokens), e.g. 16384")
ap.add_argument("--fmt0", action="store_true", help="drop fmt / compact_max_bytes / size_tiers (the per-GB bench's GB_FMT0=1: a 1 GB archive's layout, --segment applies at any input size)")
a = ap.parse_args()
from ilogs import versions, gb_archive
from ilogs.engine_coder import EngineCoder
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(versions.__file__)))
BENCH = os.path.join(ROOT, "data", "benchmarks")
if not os.path.isdir(BENCH):                     # a code snapshot (git archive HEAD ilogs, $SNAP): benchmark helpers from the main checkout
    BENCH = "/data/chandan.singh/misc/ilogs/research/compress/data/benchmarks"
sys.path.insert(0, BENCH)
import ilogs as _il
print("ilogs from", os.path.dirname(_il.__file__), flush=True)
import gb_header_probe as G

V = versions.VERSIONS[a.version]
kw = dict(V["coder"], **({"int_model": a.int_model} if a.int_model else {}), **({"k4": True} if a.k4 else {}), **({"segment": a.segment} if a.segment else {}))
c = EngineCoder(a.model or V["model"], **kw)
if a.files:
    from ilogs.minify import minify_exact
    raws = [(open(f, "rb").read()[:a.kb * 1000] if a.kb else open(f, "rb").read()) for f in a.files]
    x = [(minify_exact(r)[0] if V.get("minify") else r).decode("utf-8", "replace") for r in raws]
else:
    x = [d.decode("utf-8", "replace") for d in G.docs(a.set, int(a.mb * (1 << 20)))]
nb = sum(len(t.encode()) for t in x)
ACFG = dict(V["archive"]) if a.archive_config else dict(vmask=not a.no_vmask, marker=a.marker)
if a.archive_config:
    a.marker = ACFG.get("marker")
    if a.no_gains:
        ACFG.pop("gains", None)
    ACFG.pop("xz_pick", None)                    # v21: read by ilogs/api.py only, not a gb_archive option
    if a.fmt0:
        for k in ("fmt", "compact_max_bytes", "size_tiers"):
            ACFG.pop(k, None)
def gains_blob(path):
    """The raw gains blob (flag 4) of an archive's header, as gb_archive.decompress_archive reads it."""
    b = open(os.path.join(path, "archive.ilgb"), "rb").read()
    pos, fl = 14, b[13]
    assert fl & 4, "archive has no gains"
    if fl & 1:
        L, pos = gb_archive._read_varint(b, pos); pos += L
    if fl & 2:
        _, pos = gb_archive._read_varint(b, pos)
    L, pos = gb_archive._read_varint(b, pos)
    return bytes(b[pos:pos + L])
GFROM = None
if a.gains_from:
    import numpy as np
    from ilogs.finetune import archive_gains as AG
    GFROM = gains_blob(a.gains_from)
    gd0 = {n: v for n, v in AG.deserialize(GFROM).items() if np.any(v)}
    assert AG.serialize(gd0) == GFROM, "the gains blob does not re-serialize to the same bytes"
    gb_archive.tune_gains = lambda coder, texts, **k: (gd0, {})       # net_gain_pct({}) is None: the deltas are kept
c.decompress_many(c.compress_many(["hello\n" * 50]))
torch.cuda.synchronize(); t = time.time(); blob = gb_archive.compress_archive(c, x, **ACFG); torch.cuda.synchronize(); tz = time.time() - t
st = {k: v for k, v in c.archive_stats.items() if not isinstance(v, (dict, list))}
t = time.time(); y = gb_archive.decompress_archive(c, blob); torch.cuda.synchronize(); tu = time.time() - t
os.makedirs(a.out, exist_ok=True)
open(os.path.join(a.out, "archive.ilgb"), "wb").write(blob)
files = [dict(name=(os.path.basename(a.files[i]) if a.files else f"in{i:05d}"), coded_sha256=hashlib.sha256(s.encode()).hexdigest(), coded_bytes=len(s.encode())) for i, s in enumerate(x)]
meta = dict(ilogs_path=os.path.dirname(_il.__file__), config={k: str(v) for k, v in c.config.items()}, k4=bool(a.k4), int_model=a.int_model, version=a.version, gb="archive.ilgb", set=a.set, mb=a.mb, fp=c.fp.hex(), segment=c.segment, start=c.start,
            bytes=nb, archive_bytes=len(blob), ratio=round(nb / len(blob), 4), flags=blob[13], vmask=bool(blob[13] & 1), marker=a.marker, gains=bool(blob[13] & 4),
            gains_from=a.gains_from, gains_blob_sha256=(hashlib.sha256(GFROM).hexdigest() if GFROM else None),
            archive_sha256=hashlib.sha256(blob).hexdigest(), archive_config={k: (v if not isinstance(v, dict) else dict(v)) for k, v in ACFG.items()},
            zip_s=round(tz, 2), unzip_s=round(tu, 2), gpu_roundtrip=y == x, inputs=len(x), stats=st,
            gpu=torch.cuda.get_device_name(), job=os.environ.get("SLURM_JOB_ID"))
json.dump(dict(meta, files=files), open(os.path.join(a.out, "index.json"), "w"), indent=0)
print(json.dumps(meta), flush=True)
