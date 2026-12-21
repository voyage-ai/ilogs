"""Packed vocabulary check: during a packed zip and unzip (v17.1p-s4k, Table 1's enwik8 files), every head and CDF kernel
launch must run over the archive's P present ids only (head weight rows = P, vocabulary width = P), and the round trip exact."""
import sys, json, collections
sys.path.insert(0, "/data/chandan.singh/misc/ilogs"); sys.path.insert(0, "/data/chandan.singh/misc/ilogs/research/compress/data/benchmarks")
import ilogs.engine.intv3 as E, ilogs.engine.intv2_coder as C2
from ilogs.archive import gb as gb_archive
from ilogs_research import versions
from ilogs.engine.coder import EngineCoder
import gb_header_probe as G
seen = collections.defaultdict(collections.Counter)
def hook(mod, name, vidx, widx=None):
    k = getattr(mod, name)
    class W:
        def __getitem__(self, grid):
            def run(*a, **kw):
                seen[name][(int(a[vidx]), int(a[widx].shape[0]) if widx is not None else None)] += 1
                return k[grid](*a, **kw)
            return run
    setattr(mod, name, W())
hook(E, "_ihead8", 8, 1)
for n, i in (("_iblk", 4), ("_ipart", 6), ("_iblkw", 5), ("_iblkw_sel", 6)):
    hook(C2, n, i)
V = versions.VERSIONS["ilogs-gpu-v17.1p-s4k"]
c = EngineCoder(V["model"], **dict(V["coder"], kv_gb=20.0))
x = [d.decode("utf-8", "replace") for d in G.docs("t1_enwik8", 64 << 20)]
A = {k: v for k, v in V["archive"].items() if k != "gains"}
a = gb_archive.compress_archive(c, x, **A)
P = c.archive_stats["present_ids"]; zs = {k: dict(v) for k, v in seen.items()}; seen.clear()
y = gb_archive.decompress_archive(c, a)
us = {k: dict(v) for k, v in seen.items()}
ok = all(n == P and (w is None or w == P) for d in (zs, us) for v in d.values() for n, w in v)
print(json.dumps(dict(P=P, V=c.eng.V, roundtrip=y == x, flags=a[13], zip_launches={k: {str(q): n for q, n in v.items()} for k, v in zs.items()},
                      unzip_launches={k: {str(q): n for q, n in v.items()} for k, v in us.items()}, all_packed=ok), indent=1))
