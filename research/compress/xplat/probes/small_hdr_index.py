"""Index files for main's small-archive probe archives (data/benchmarks/small_hdr_probe.py; /data20/chandan.singh/runs/small_hdr/
fmt<F>/<tag>.ilgb), so the Mac decoder (xplat/iv2_unzip.py --blobs DIR) can unzip them: per tag a dir OUT/fmt<F>_<tag>/ with
archive.ilgb (copy) and index.json (gb, segment, start, fp, files [name, coded_bytes, coded_sha256]). The inputs are rebuilt as
small_hdr_probe.texts(set) does (pl1m_K / e81m_K: the K-th 1 MB long_bench input, minified; pl10 / e810 / pl64 / e864: the first
N MB of the rate sets via gb_header_probe.docs); the archive's sha256[:16] is checked against results/small_hdr/gpu_fmt<F>_*.json.
Segment and start: the version's coder (ilogs-gpu-v19.7: 8192, <|endoftext|> 151643). Run with main's venv:
  python xplat/probes/small_hdr_index.py --fmt 1 --out /data20/chandan.singh/runs/small_hdr_idx [tags...]"""
import argparse, glob, hashlib, json, os, re, shutil, sys

MAIN = "/data/chandan.singh/misc/ilogs"
sys.path.insert(0, MAIN); sys.path.insert(0, os.path.join(MAIN, "data", "benchmarks"))
import small_hdr_probe as SP  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--fmt", type=int, default=1)
ap.add_argument("--out", default="/data20/chandan.singh/runs/small_hdr_idx")
ap.add_argument("--src", default="/data20/chandan.singh/runs/small_hdr")
ap.add_argument("--segment", type=int, default=8192)
ap.add_argument("--start", type=int, default=151643)
ap.add_argument("tags", nargs="*")
a = ap.parse_args()

shas = {}
for f in glob.glob(os.path.join(MAIN, "data/benchmarks/results/small_hdr", f"gpu_fmt{a.fmt}_*.json")):
    d = json.load(open(f))
    for tag, s in d["sets"].items():
        for r in s["runs"]:
            shas.setdefault(tag, set()).add(r["sha"])
src = os.path.join(a.src, f"fmt{a.fmt}")
tags = a.tags or sorted(os.path.basename(p)[:-5] for p in glob.glob(os.path.join(src, "*.ilgb")))
cache = {}
for tag in tags:
    blob = open(os.path.join(src, tag + ".ilgb"), "rb").read()
    sha = hashlib.sha256(blob).hexdigest()
    known = shas.get(tag, set())
    name = re.match(r"(pl1m_\d|e81m_\d|pl\d+|e8\d+)", tag).group(1)
    if name not in cache:
        cache[name] = SP.texts(name)
    x = cache[name]
    d = os.path.join(a.out, f"fmt{a.fmt}_{tag}"); os.makedirs(d, exist_ok=True)
    shutil.copyfile(os.path.join(src, tag + ".ilgb"), os.path.join(d, "archive.ilgb"))
    files = []
    for i, s in enumerate(x):
        b = s.encode("utf-8", "surrogateescape")
        files.append(dict(name=f"{i:04d}.txt", coded_bytes=len(b), coded_sha256=hashlib.sha256(b).hexdigest()))
    nb = sum(f["coded_bytes"] for f in files)
    idx = dict(source=f"{src}/{tag}.ilgb", version="ilogs-gpu-v19.7 fmt=%d (small_hdr_probe)" % a.fmt, set=name, tag=tag, gb="archive.ilgb",
               archive_version=blob[4], fp=blob[5:13].hex(), segment=a.segment, start=a.start, bytes=nb, archive_bytes=len(blob),
               ratio=round(nb / len(blob), 4), archive_sha256=sha, sha_in_gpu_json=sha[:16] in known, gpu_json_shas=sorted(known),
               inputs=len(files), files=files, config={})
    json.dump(idx, open(os.path.join(d, "index.json"), "w"), indent=1)
    print(f"{tag:22s} v{blob[4]} inputs {len(files):3d} bytes {nb:9d} ratio {idx['ratio']:8.4f} sha {sha[:16]} in gpu json {idx['sha_in_gpu_json']}", flush=True)
