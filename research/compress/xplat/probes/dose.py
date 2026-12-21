import os, sys, time, torch
sys.path.insert(0, "xplat")
import mps_kernels as MK
from intmodel import IntModel
m = IntModel("mps", path=os.path.join(os.environ["ILOGS_INT_MODEL"], "model.safetensors"))
B = int(sys.argv[1]); ctx = int(sys.argv[2])
cache = m.new_cache(B, ctx + 400)
m.prefill(torch.randint(0, 150000, (B, ctx), generator=torch.Generator().manual_seed(0)).to(m.dev), cache)
cur = torch.full((B, 1), 13, dtype=torch.int64, device=m.dev)
names = ("gemm_hx", "attn_decode_nh", "lin_u_res_norm_h", "gu_silu_norm_h", "qkv_fused_h")
orig = {n: getattr(MK, n) for n in names}
def rep(n, k):
    f = orig[n]
    def g(*a, **kw):
        for _ in range(k - 1): f(*a, **kw)
        return f(*a, **kw)
    return g
def run(n, k):
    for x in orig: setattr(MK, x, orig[x])
    if n: setattr(MK, n, rep(n, k))
    for _ in range(3): m.forward(cur, cache); cache.len -= 1
    torch.mps.synchronize(); t0 = time.time(); N = 30
    for _ in range(N): m.forward(cur, cache); cache.len -= 1
    torch.mps.synchronize(); return (time.time() - t0) / N * 1e3
base = [run(None, 1) for _ in range(3)]
print(f"base {min(base):.2f} ms")
for n in names:
    t3 = min(run(n, 3) for _ in range(2)); b = min(run(None, 1) for _ in range(2))
    print(f"{n:18s} x3: {t3:.2f} ms vs base {b:.2f} -> {(t3 - b) / 2:.2f} ms per copy per step")
