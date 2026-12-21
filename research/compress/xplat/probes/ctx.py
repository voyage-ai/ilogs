import os, sys, time, torch
sys.path.insert(0, "xplat")
from intmodel import IntModel
m = IntModel("mps", path=os.path.join(os.environ["ILOGS_INT_MODEL"], "model.safetensors"))
B = int(sys.argv[1]) if len(sys.argv) > 1 else 21
for ctx in (16, 256, 512, 1000):
    cache = m.new_cache(B, ctx + 20)
    g = torch.Generator().manual_seed(0)
    m.prefill(torch.randint(0, 150000, (B, ctx), generator=g).to(m.dev), cache)
    cur = torch.full((B, 1), 13, dtype=torch.int64, device=m.dev)
    for i in range(3):
        h = m.forward(cur, cache)
    torch.mps.synchronize(); t0 = time.time(); n = 10
    for i in range(n):
        h = m.forward(cur, cache)
    torch.mps.synchronize(); tf = (time.time() - t0) / n
    t0 = time.time()
    for i in range(n):
        lg = m.logits(h[:, -1])
    torch.mps.synchronize(); tl = (time.time() - t0) / n
    print(f"B={B} ctx={ctx}: forward {tf*1e3:.2f} ms, logits {tl*1e3:.2f} ms", flush=True)
