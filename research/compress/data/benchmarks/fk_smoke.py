"""Smoke check for env-flagged kernel probes (fk memo): zip + unzip the first MB megabytes of a file with VERSION under the
current environment, print the archive sha256 and the round trip. Compare the sha across flag settings (same integers => same
archive). Run: [FLAGS] .venv/bin/python data/benchmarks/fk_smoke.py VERSION [MB,MB,... [FILE]]   (default 2 MB of enwik9)"""
import hashlib, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(1, str(ROOT / "data" / "benchmarks"))
from ilogs.archive import gb as gb_archive  # noqa: E402
from ilogs_research import versions  # noqa: E402
from ilogs.engine.coder import EngineCoder  # noqa: E402
V = versions.VERSIONS[sys.argv[1]]; A = dict(V.get("archive", {})); A.pop("gains", None)
c = EngineCoder(V["model"], **V["coder"])
src = sys.argv[3] if len(sys.argv) > 3 else "/data20/chandan.singh/hutter/enwik9/enwik9"
flags = {k: v for k, v in os.environ.items() if k.startswith("ILOGS_")}
for mb in [int(v) for v in (sys.argv[2] if len(sys.argv) > 2 else "2").split(",")]:
    raw = open(src, "rb").read(mb << 20)
    x = [raw[i:i + (1 << 19)].decode("utf-8", "replace") for i in range(0, len(raw), 1 << 19)]
    a = gb_archive.compress_archive(c, x, **A)
    print("FKZIP", mb, hashlib.sha256(a).hexdigest()[:16], len(a), flush=True)  # before unzip (a failing unzip still shows the zip side)
    y = gb_archive.decompress_archive(c, a)
    e = c.eng
    print("FKSMOKE", Path(src).name, mb, "MB", flags, hashlib.sha256(a).hexdigest()[:16], len(a), "roundtrip", y == x,
          dict(epi2=getattr(e, "epi2", None), qkr32=sum(int(p.get("qkr32", 0)) for p in getattr(e, "layers", [])),
               fuse=c.stats.get("fuse_gate"), zgraph=c.stats.get("zip_graph"), zip_gpu_s=round(c.stats.get("zip_gpu_s", 0), 2)), flush=True)
    assert y == x
