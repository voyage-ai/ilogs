"""Per-kernel GPU time inside one decode step: record every mps_kernels wrapper call of one m.step, replay each call
in a 200-call chain (same args; the decode kernels are idempotent per step) and sum by wrapper name.
    ILOGS_INT_MODEL=... python xplat/probes/breakdown.py B ctx"""
import os, sys, time, torch, collections
sys.path.insert(0, "xplat")
import mps_kernels as MK
from intmodel import IntModel
m = IntModel("mps", path=os.path.join(os.environ["ILOGS_INT_MODEL"], "model.safetensors"))
B, ctx = int(sys.argv[1]), int(sys.argv[2])
cache = m.new_cache(B, ctx + 64)
m.prefill(torch.randint(0, 150000, (B, ctx), generator=torch.Generator().manual_seed(0)).to(m.dev), cache)
cur = torch.full((B,), 13, dtype=torch.int64, device=m.dev)
names = ["gemm_hx", "attn_decode_nh", "lin_u_res_norm_h", "gu_silu_norm_h", "qkv_fused_h", "logits_hx", "normalize_h"]
calls, depth = [], [0]
def wrap(n, f):
    def g(*a, **k):
        depth[0] += 1
        try:
            r = f(*a, **k)
        finally:
            depth[0] -= 1
        if depth[0] == 0:
            calls.append((n, f, a, k))
        return r
    return g
orig = {n: getattr(MK, n) for n in names}
for _ in range(3): m.step(cur, cache, reuse=True); cache.len -= 1
for n in names: setattr(MK, n, wrap(n, orig[n]))
m.step(cur, cache, reuse=True); cache.len -= 1
for n in names: setattr(MK, n, orig[n])
torch.mps.synchronize()
def chain(f, a, k, N):
    torch.mps.synchronize(); t0 = time.time()
    for _ in range(N): f(*a, **k)
    torch.mps.synchronize(); return (time.time() - t0) / N * 1e6
tot = collections.Counter(); cnt = collections.Counter()
for n, f, a, k in calls:
    chain(f, a, k, 20)
    tot[n] += min(chain(f, a, k, 200) for _ in range(2)); cnt[n] += 1
torch.mps.synchronize()
for _ in range(3): m.step(cur, cache, reuse=True); cache.len -= 1
torch.mps.synchronize(); t0 = time.time()
for _ in range(20): m.step(cur, cache, reuse=True); cache.len -= 1
torch.mps.synchronize(); real = (time.time() - t0) / 20 * 1e3
print(f"B={B} ctx={ctx}: real m.step {real:.2f} ms; sum of isolated kernels {sum(tot.values()) / 1e3:.2f} ms")
for n, v in tot.most_common():
    print(f"  {n:18s} {cnt[n]:3d} calls  {v / 1e3:6.2f} ms  ({v / cnt[n]:6.1f} us/call)")
