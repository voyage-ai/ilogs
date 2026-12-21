"""Diff a Mac failure dump (tokens decoded per live stream) against the H100's own decode of the same GB archive.
Usage: GB_VERSION=... GB_MODEL=... GB_INT=... GB_SEGMENT=... python mac_faildump_diff.py ARCHIVE_DIR DUMP.json OUT.json
Segments are each input's residual tokens cut into segment-long pieces, inputs in archive order (checked against the dump's n).
For every stream: the first position where the Mac's token differs from the H100's, if any."""
import json, os, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ilogs.archive import gb as gb_archive  # noqa: E402
from ilogs_research import versions  # noqa: E402
from ilogs.engine.coder import EngineCoder  # noqa: E402

adir, dump, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
V = versions.VERSIONS[os.environ["GB_VERSION"]]
c = EngineCoder(os.environ.get("GB_MODEL", V["model"]), **dict(V["coder"], **({"int_model": os.environ["GB_INT"]} if os.environ.get("GB_INT") else {}),
                                                              **({"segment": int(os.environ["GB_SEGMENT"])} if os.environ.get("GB_SEGMENT") else {})))
idx = json.load(open(adir / "index.json"))
print("fp", c.fp.hex(), "archive fp", idx["fp"], flush=True)
blob = open(adir / idx["gb"], "rb").read()
cache = Path(sys.argv[4]) if len(sys.argv) > 4 else None  # optional: H100 segments saved / reused (npz under /data20)
if cache and cache.exists():
    z = np.load(cache, allow_pickle=True); seg_toks, seg_in = list(z["toks"]), list(z["inp"])
else:
    cap = {}
    orig = c._decode

    def hook(jobs):  # jobs in archive order; out[input] = that input's segments in order
        o = orig(jobs); cap["jobs"], cap["out"] = jobs, o; return o
    c._decode = hook
    t = time.time(); gb_archive.decompress_archive(c, blob); print("h100 decode s", round(time.time() - t, 1), flush=True)
    seen, seg_toks, seg_in = {}, [], []
    for jb in cap["jobs"]:
        i = jb[0]; k = seen.get(i, 0); seen[i] = k + 1
        seg_toks.append(np.asarray(cap["out"][i][k], dtype=np.int32)); seg_in.append(i)
    if cache:
        np.savez(cache, toks=np.array(seg_toks, dtype=object), inp=np.array(seg_in))
segs = list(range(len(seg_toks)))
D = json.load(open(dump))
rows, nmis = [], 0
for st in D["streams"]:
    ref = seg_toks[st["seg"]].tolist(); i, a, n = int(seg_in[st["seg"]]), None, len(ref)
    mac = st["toks"]
    k = next((j for j, (x, y) in enumerate(zip(mac, ref)) if x != y), None)
    nmis += n != st["n"]
    rows.append(dict(seg=st["seg"], input=i, start=a, n=n, mac_n=st["n"], decoded=len(mac), slot=st["slot"], slot_use=st["slot_use"], markers=st["markers"],
                     first_diff=k, mac_tok=mac[k] if k is not None else None, h100_tok=ref[k] if k is not None else None))
bad = [r for r in rows if r["first_diff"] is not None]
print("segments", len(segs), "streams", len(rows), "n mismatches", nmis, "streams with a diff", len(bad), flush=True)
for r in sorted(bad, key=lambda r: r["first_diff"])[:20]:
    print(r, flush=True)
json.dump(dict(archive=str(adir), dump=dump, segments=len(segs), n_mismatch=nmis, diffs=bad, rows=rows), open(out, "w"), indent=1)
