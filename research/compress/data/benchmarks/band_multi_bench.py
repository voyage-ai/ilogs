"""Chunked GB archives with pipelined zip prep (report 01c Sec. 3, the overlap half; research/compress/ilogs_research/gb_multi.py pipe=True), one GPU.

The inputs of SET (first MB MiB, data/benchmarks/gb_header_probe.docs) are zipped with gb_multi.compress_multi at chunk sizes
CHUNK_MB (1000 = one archive for MB <= 954), serially (s) or with the next chunk's CPU prep in a forked worker while the GPU codes
this one (p). ARMS is a comma list of CHUNK_MB:mode, run in the given order (ABAB for timing); every distinct archive is unzipped
once (gb_multi.decompress_multi; every arm with UNZIP_ALL=1) and compared with the inputs. Times are wall seconds around the call (model loaded and warmed,
CUDA synchronized), on one H100. One JSON line per arm appended to data/benchmarks/results/band_multi/<SET>_<MB>.jsonl.
Run: GB_VERSION=ilogs-gpu-v19.5 .venv/bin/python data/benchmarks/band_multi_bench.py SET MB ARMS"""
import hashlib, json, os, sys, time
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
import gb_header_probe as G  # noqa: E402
from ilogs_research import gb_multi, versions  # noqa: E402
from ilogs.engine.coder import EngineCoder  # noqa: E402

gset, mb, arms = sys.argv[1], float(sys.argv[2]), [a.split(":") for a in sys.argv[3].split(",")]
VER = os.environ.get("GB_VERSION", "ilogs-gpu-v19.5")
V = versions.VERSIONS[VER]
t = time.time()
c = EngineCoder(V["model"], **V["coder"])
load_s = time.time() - t
KW = {k: v for k, v in V.get("archive", {}).items() if k in ("vmask", "vmask_min_tokens", "vmask_max_frac", "vpack", "pairs", "fields", "copy_dp_on", "m_far", "m_near", "marker")}
x = [d.decode("utf-8", "replace") for d in G.docs(gset, int(mb * (1 << 20)))]
nb = sum(len(s.encode()) for s in x)
c.decompress_many(c.compress_many(["hello\n" * 50]))
out = ROOT / "data/benchmarks/results/band_multi"; out.mkdir(parents=True, exist_ok=True)
seen = {}
KEEP = ("prep_s", "hoist_s", "fields_s", "tokenize_s", "parse_s", "pair_s", "copies_s", "zip_gpu_s", "prep_wait_s", "events",
        "residual", "copies", "present_ids", "mask_bytes", "copy_bytes", "hdr_bytes", "fields_bytes")
for cm, mode in arms:
    chunk = int(float(cm) * 1e6)
    torch.cuda.synchronize(); t = time.time()
    blob = gb_multi.compress_multi(c, x, chunk=chunk, pipe=(mode == "p"), **KW)
    torch.cuda.synchronize(); z = time.time() - t
    sha = hashlib.sha256(blob).hexdigest()[:16]
    r = dict(set=gset, mb=mb, version=VER, segment=c.segment, bytes=nb, chunk_mb=float(cm), mode=mode, chunks=len(c.multi_stats),
             out_bytes=len(blob), ratio=nb / len(blob), zip_s=round(z, 2), sha=sha, load_s=round(load_s, 1),
             chunk_stats=[{k: (round(v, 2) if isinstance(v, float) else v) for k, v in s.items() if k in KEEP} for s in c.multi_stats],
             job=os.environ.get("SLURM_JOB_ID"), node=os.uname().nodename)
    if sha not in seen or os.environ.get("UNZIP_ALL") == "1":  # UNZIP_ALL=1: unzip every arm (ABAB unzip timing)
        torch.cuda.synchronize(); t = time.time()
        y = gb_multi.decompress_multi(c, blob)
        torch.cuda.synchronize(); r["unzip_s"] = round(time.time() - t, 2)
        r["roundtrip"] = y == x
        seen[sha] = r["unzip_s"]
        del y
    else:
        r["unzip_of"] = sha
    del blob
    print(json.dumps({k: v for k, v in r.items() if k != "chunk_stats"}), flush=True)
    open(out / f"{gset}_{int(mb)}.jsonl", "a").write(json.dumps(r) + "\n")
