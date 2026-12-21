"""ngram-mix small-archive check: 1 MB (size tier, 2K) and 10 MB (compact layout) inputs zipped and unzipped with each version given
(its archive options as shipped). Run (1 GPU, one version per process): .venv/bin/python data/benchmarks/ngram_mix_small.py VERSION"""
import sys, time, hashlib, json
sys.path.insert(0, "data/benchmarks")
import gb_header_probe as G
from ilogs.archive import gb as gb_archive
from ilogs_research import versions
from ilogs.engine.coder import EngineCoder
for VER in sys.argv[1:]:
    V = versions.VERSIONS[VER]; A = dict(V["archive"])
    mf, mn, mk = A.pop("m_far"), A.pop("m_near"), A.pop("marker")
    c = EngineCoder(V["model"], **V["coder"])
    for s, mb in (("t1_pairlogs", 1), ("t1_pairlogs", 10), ("t1_enwik8", 10)):
        x = [d.decode("utf-8", "replace") for d in G.docs(s, int(mb * 1e6))]
        nb = sum(len(t.encode()) for t in x)
        t = time.time(); a = gb_archive.compress_archive(c, x, mf, mn, None, marker=mk, **A); z = time.time() - t
        t = time.time(); y = gb_archive.decompress_archive(c, a); u = time.time() - t
        print(json.dumps(dict(version=VER, set=s, mb=mb, ratio=round(nb / len(a), 4), byte4=a[4], zip_s=round(z, 1), unzip_s=round(u, 1), roundtrip=y == x, sha=hashlib.sha256(a).hexdigest()[:12])), flush=True)
    del c
