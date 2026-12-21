"""Head cost at unzip row counts (v17.1-s4k): full head vs the compact head (ILOGS_HGATHER) under masks keeping 30-60% of
ids, and a dense packed head over the same column count (the cost a head with only the present ids would pay). Times per call;
compare with ~21.5 ms per unzip step (bench.jsonl)."""
import sys, time, json, torch, numpy as np
sys.path.insert(0, "/data/chandan.singh/misc/ilogs")
import ilogs.engine.intv3 as E
from ilogs_research import versions
from ilogs.engine.coder import EngineCoder
V = versions.VERSIONS["ilogs-gpu-v17.1-s4k"]
c = EngineCoder(V["model"], **dict(V["coder"], segment=4096, kv_gb=4.0))
eng = c.eng; g = torch.Generator().manual_seed(0); out = []
def tm(f, n=20):
    f(); torch.cuda.synchronize(); t = time.time()
    for _ in range(n): f()
    torch.cuda.synchronize(); return (time.time() - t) / n * 1e3
for R in (1024, 2048, 4096):
    x = torch.randint(-3000, 3000, (R, 1024), generator=g, dtype=torch.int64).cuda()
    buf = torch.empty(R, eng.V, dtype=torch.int32, device="cuda")
    eng.vmask = None; E.HGATHER = False
    full = tm(lambda: eng.head_logits(x, out=buf, tmax=True))
    for frac in (0.3, 0.45, 0.6):
        present = (torch.rand(eng.V, generator=g) < frac).numpy(); present[:300] = True
        eng.vmask = torch.from_numpy(present.astype(np.int8)).cuda(); eng._hg_key = None
        E.HGATHER = True; gat = tm(lambda: eng.head_logits(x, out=buf, tmax=True))
        E.HGATHER = False; msk = tm(lambda: eng.head_logits(x, out=buf, tmax=True))
        # dense packed: same kernel over a head with only P rows (weights copied once)
        P = int(present.sum()); idx = torch.from_numpy(np.nonzero(present)[0]).cuda()
        Vs = eng.V; eng.vmask = None; eng.V = P  # dense head over the first P columns: the cost of a head holding only P ids
        b2 = torch.empty(R, P, dtype=torch.int32, device="cuda")
        pk = tm(lambda: eng.head_logits(x, out=b2, tmax=True)); eng.V = Vs
        r = dict(R=R, frac=frac, P=P, full_ms=round(full, 3), masked_ms=round(msk, 3), gather_ms=round(gat, 3), packed_ms=pk and round(pk, 3))
        print(r, flush=True); out.append(r)
json.dump(out, open("data/benchmarks/results/v17_engine/head_share.json", "w"), indent=1)
