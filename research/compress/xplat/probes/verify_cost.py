"""Speculative unzip: cost of one verify forward (B rows x (k + 1) tokens on a cache at position P, logits for every
position) against one decode step (B rows x 1 token), on the Mac GPU.   python xplat/probes/verify_cost.py B P"""
import os, sys, time, torch
sys.path.insert(0, "xplat")
from intmodel import IntModel
B, P = int(sys.argv[1]), int(sys.argv[2])
m = IntModel("mps", path=os.path.join(os.environ["ILOGS_INT_MODEL"], "model.safetensors"))
g = torch.Generator().manual_seed(0)
toks = torch.randint(0, 150000, (B, P + 16), generator=g).to("mps")
cache = m.new_cache(B, P + 16)
m.prefill(toks[:, :P], cache)
def tm(f, n=30):
    for _ in range(3): f()
    torch.mps.synchronize(); t0 = time.time()
    for _ in range(n): f()
    torch.mps.synchronize(); return (time.time() - t0) / n * 1e3
def step():
    cache.len = P
    return m.step(toks[:, P], cache, reuse=True)
def verify(k):
    cache.len = P
    h = m.forward(toks[:, P:P + k + 1], cache)
    return m.logits(h.reshape(B * (k + 1), -1))
ts = tm(step)
out = [f"B={B} P={P}: step {ts:.2f} ms"]
for k in (1, 2, 4, 8):
    tv = tm(lambda: verify(k))
    out.append(f"verify k={k}: {tv:.2f} ms ({tv / ts:.2f}x)")
print("; ".join(out))
def fwd(k):
    cache.len = P
    return m.forward(toks[:, P:P + k + 1], cache)
h = fwd(4)
print(f"split k=4: forward {tm(lambda: fwd(4)):.2f} ms, logits of {B * 5} rows {tm(lambda: m.logits(h.reshape(B * 5, -1))):.2f} ms")
