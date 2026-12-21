"""Is the decode step CPU (enqueue) bound? Time N steps: CPU time to enqueue vs wall time incl. the final sync."""
import os, sys, time, torch
sys.path.insert(0, "xplat")
from intmodel import IntModel
m = IntModel("mps", path=os.path.join(os.environ["ILOGS_INT_MODEL"], "model.safetensors"))
for B in [int(a) for a in sys.argv[1:]] or [21]:
    cache = m.new_cache(B, 700)
    m.prefill(torch.randint(0, 150000, (B, 256), generator=torch.Generator().manual_seed(0)).to(m.dev), cache)
    cur = torch.full((B,), 13, dtype=torch.int64, device=m.dev)
    for _ in range(5): m.step(cur, cache, reuse=True)
    torch.mps.synchronize()
    N = 50; t0 = time.time(); c0 = time.process_time()
    for _ in range(N): m.step(cur, cache, reuse=True)
    t1 = time.time(); c1 = time.process_time()
    torch.mps.synchronize(); t2 = time.time()
    print(f"B={B}: wall {(t2 - t0) / N * 1e3:.2f} ms/step, enqueue loop {(t1 - t0) / N * 1e3:.2f} ms/step "
          f"(process cpu {(c1 - c0) / N * 1e3:.2f})")
