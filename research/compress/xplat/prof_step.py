import os, sys, time, torch
sys.path.insert(0, sys.argv[2])
import intcdf
from intmodel import IntModel
dev = sys.argv[1]
m = IntModel(dev, path=os.path.join(os.environ["ILOGS_INT_MODEL"], "model.safetensors"))
def sync():
    if dev == "mps": torch.mps.synchronize()
    if dev == "cuda": torch.cuda.synchronize()
for B in (1, 4):
    cache = m.new_cache(B, 600)
    hid, cache = m.prefill(torch.full((B, 256), 785, dtype=torch.int64, device=m.dev), cache)
    cur = torch.full((B,), 13, dtype=torch.int64, device=m.dev)
    tt = {"step_forward": 0, "logits": 0, "cdf": 0, "search": 0}
    n = 8
    for i in range(n + 1):
        sync(); t0 = time.time()
        h = m.forward(cur[:, None], cache); sync(); t1 = time.time()
        lg = m.logits(h[:, -1]); sync(); t2 = time.time()
        cdf = intcdf.cdf_rows(lg, m.exp_cdf, m.generic); sync(); t3 = time.time()
        w = torch.full((B,), 1 << 31, dtype=torch.int64, device=m.dev); off = w // 3
        s = (((cdf * w[:, None]) >> 30) <= off[:, None]).sum(1) - 1; s.cpu(); t4 = time.time()
        if i:
            for k, v in zip(tt, (t1 - t0, t2 - t1, t3 - t2, t4 - t3)): tt[k] += v / n
    print(dev, "B", B, {k: round(v * 1000, 1) for k, v in tt.items()}, "ms", flush=True)
