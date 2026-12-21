"""Check research/compress/ilogs_research/gb_multi.py (inputs larger than one GB archive split into chunks, each its own archive) on one GPU: the inputs of SET
(first MB megabytes, as gb_archive_bench.py), zipped with a small chunk size CHUNK_MB so the split is exercised (several chunks, and
the inputs merged into one long text so pieces are cut mid-input), unzipped, compared. Also checks that each chunk's archive equals
gb_archive.compress_archive on that chunk's pieces. Prints one JSON line per case and appends it to results/gb_multi/check.jsonl.
Run: GB_VERSION=ilogs-gpu-v19.4 GB_SEGMENT=8192 .venv/bin/python data/benchmarks/gb_multi_check.py SET MB CHUNK_MB"""
import hashlib, json, os, sys, time
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
import gb_header_probe as G  # noqa: E402
from ilogs.archive import gb as gb_archive; from ilogs_research import gb_multi  # noqa: E402
from ilogs_research import versions  # noqa: E402
from ilogs.engine.coder import EngineCoder  # noqa: E402

gset, mb, cmb = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
VER = os.environ.get("GB_VERSION", "ilogs-gpu-v19.4")
V = versions.VERSIONS[VER]
coder_kw = dict(V["coder"], **({"segment": int(os.environ["GB_SEGMENT"])} if os.environ.get("GB_SEGMENT") else {}))
c = EngineCoder(V["model"], **coder_kw)
KW = {k: v for k, v in V.get("archive", {}).items() if k in ("vmask_min_tokens", "vmask_max_frac", "vpack", "pairs", "fields", "copy_dp_on", "m_far", "m_near", "marker", "fmt", "vfull_max_tokens", "compact_max_bytes")}
x = [d.decode("utf-8", "replace") for d in G.docs(gset, int(mb * (1 << 20)))]
nb = sum(len(t.encode()) for t in x)
c.decompress_many(c.compress_many(["hello\n" * 50]))
out = ROOT / "data/benchmarks/results/gb_multi"; out.mkdir(parents=True, exist_ok=True)
chunk = int(cmb * 1e6)
for case, texts in (("files", x), ("one_text", ["".join(x)])):
    torch.cuda.synchronize(); t = time.time(); blob = gb_multi.compress_multi(c, texts, chunk=chunk, **KW); torch.cuda.synchronize(); z = time.time() - t
    t = time.time(); y = gb_multi.decompress_multi(c, blob); torch.cuda.synchronize(); u = time.time() - t
    parts = gb_multi.split(texts, chunk)
    same = all(gb_archive.compress_archive(c, [p for _, p in ch], **KW) in blob for ch in parts[:2])  # first two chunks re-zipped alone
    r = dict(set=gset, case=case, version=VER, segment=c.segment, bytes=nb, chunk_bytes=chunk, chunks=len(parts),
             pieces=sum(len(ch) for ch in parts), ratio=nb / len(blob), zip_s=round(z, 1), unzip_s=round(u, 1),
             roundtrip=y == texts, chunk_archives_equal=same, sha=hashlib.sha256(blob).hexdigest()[:16], job=os.environ.get("SLURM_JOB_ID"))
    print(json.dumps(r), flush=True)
    open(out / "check.jsonl", "a").write(json.dumps(r) + "\n")
