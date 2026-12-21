"""Compact head (ILOGS_HGATHER) check: identical logits and row max as the masked full head, and its time per call."""
import sys, torch, numpy as np
sys.path.insert(0, "/data/chandan.singh/misc/ilogs")
import ilogs.engine.intv3 as E
from ilogs_research import versions
from ilogs.engine.coder import EngineCoder
V = versions.VERSIONS["ilogs-gpu-v15.4"]
c = EngineCoder(V["model"], **dict(V["coder"], segment=4096, kv_gb=4.0))
eng = c.eng; g = torch.Generator().manual_seed(0)
for frac in (0.066, 0.41):
    present = (torch.rand(eng.V, generator=g) < frac).numpy(); present[:300] = True
    eng.vmask = torch.from_numpy(present.astype(np.int8)).cuda()
    for R in (1, 7, 700, 16384):
        x = torch.randint(-3000, 3000, (R, 1024), generator=g, dtype=torch.int64).cuda()
        E.HGATHER = False; y0, t0 = eng.head_logits(x, out=torch.empty(R, eng.V, dtype=torch.int32, device="cuda"), tmax=True)
        E.HGATHER = True; buf = torch.full((R, eng.V), 12345, dtype=torch.int32, device="cuda")
        y1, t1 = eng.head_logits(x, out=buf, tmax=True)
        same = torch.equal(y0, y1) and torch.equal(t0.amax(-1), t1.amax(-1))
        torch.cuda.synchronize(); import time
        for flag in (False, True):
            E.HGATHER = flag; torch.cuda.synchronize(); t = time.time()
            for _ in range(5): eng.head_logits(x, out=buf, tmax=True)
            torch.cuda.synchronize(); print(f"  frac {frac} R {R} gather={flag}: {(time.time()-t)/5*1e3:.3f} ms")
        if R <= 2048:  # persistent buffers (_lg_rows): absent columns filled once, then only present columns written
            E.HGATHER = True; eng._hg_key = None
            for _ in range(2):
                x2 = torch.randint(-3000, 3000, (R, 1024), generator=g, dtype=torch.int64).cuda()
                E.HGATHER = False; r0, s0 = eng.head_logits(x2, out=torch.empty(R, eng.V, dtype=torch.int32, device="cuda"), tmax=True)
                r0 = r0.clone()
                E.HGATHER = True; r1, s1 = eng.head_logits(x2, out=E._lg_rows(eng, R, "cuda"), tmax=True)
                same = same and torch.equal(r0, r1) and torch.equal(s0.amax(-1), s1.amax(-1))
        print("frac", frac, "R", R, "identical", same, flush=True)
        assert same
print("HEAD CHECK OK")
