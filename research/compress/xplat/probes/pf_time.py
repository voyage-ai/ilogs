"""Prefill (zip) forward time, B x T tokens, mean of N after a warm-up. ILOGS_INT_MODEL=... python
xplat/probes/pf_time.py B T [N]"""
import os, sys, time, torch
sys.path.insert(0, "xplat")
from intmodel import IntModel
m = IntModel("mps", path=os.path.join(os.environ["ILOGS_INT_MODEL"], "model.safetensors"))
B, T = int(sys.argv[1]), int(sys.argv[2]); N = int(sys.argv[3]) if len(sys.argv) > 3 else 4
tok = torch.randint(0, 150000, (B, T), generator=torch.Generator().manual_seed(0)).to(m.dev)
f = lambda: m.forward(tok, m.new_cache(B, T), head=True)
f(); torch.mps.synchronize(); t0 = time.time()
for _ in range(N): f()
torch.mps.synchronize()
print(f"prefill {B}x{T}: {(time.time() - t0) / N * 1e3:.1f} ms")
