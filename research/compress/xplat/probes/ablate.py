"""In-place upper bound per kernel group: run real decode steps where one mps_kernels wrapper launches nothing and
returns the outputs recorded from a real step (same call order), and report the step-time drop.
    ILOGS_INT_MODEL=... python xplat/probes/ablate.py B ctx"""
import os, sys, time, torch
sys.path.insert(0, "xplat")
import mps_kernels as MK
from intmodel import IntModel
m = IntModel("mps", path=os.path.join(os.environ["ILOGS_INT_MODEL"], "model.safetensors"))
B, ctx = int(sys.argv[1]), int(sys.argv[2])
cache = m.new_cache(B, ctx + 64)
m.prefill(torch.randint(0, 150000, (B, ctx), generator=torch.Generator().manual_seed(0)).to(m.dev), cache)
cur = torch.full((B,), 13, dtype=torch.int64, device=m.dev)
names = ["gemm_hx", "attn_decode_nh", "lin_u_res_norm_h", "gu_silu_norm_h", "qkv_fused_h", "logits_hx"]
orig = {n: getattr(MK, n) for n in names}
def step():
    m.step(cur, cache, reuse=True); cache.len -= 1
def timed(N=30):
    for _ in range(3): step()
    torch.mps.synchronize(); t0 = time.time()
    for _ in range(N): step()
    torch.mps.synchronize(); return (time.time() - t0) / N * 1e3
def clone(r):
    if isinstance(r, torch.Tensor): return r.clone()
    if isinstance(r, tuple): return tuple(clone(x) for x in r)
    if isinstance(r, MK.HX):
        h = MK.HX.__new__(MK.HX); h.__dict__.update({k: clone(v) for k, v in r.__dict__.items()}); return h
    return r
rec = {}
def recorder(n):
    def g(*a, **k):
        r = orig[n](*a, **k); rec.setdefault(n, []).append(clone(r)); return r
    return g
for n in names: setattr(MK, n, recorder(n))
step()
for n in names: setattr(MK, n, orig[n])
torch.mps.synchronize()
def replay(n):
    it = [0]
    def g(*a, **k):
        r = rec[n][it[0] % len(rec[n])]; it[0] += 1; return r
    return g
base = min(timed() for _ in range(2))
print(f"B={B} ctx={ctx}: step {base:.2f} ms")
for n in names:
    setattr(MK, n, replay(n)); t = min(timed() for _ in range(2)); setattr(MK, n, orig[n])
    b = min(timed() for _ in range(1))
    print(f"  without {n:18s} {t:6.2f} ms  -> in-place cost {b - t:5.2f} ms ({len(rec[n])} calls)")
# the same with one empty kernel launch per call (launch + dependency floor in place)
E = torch.mps.compile_shader("kernel void nop(device long* a [[buffer(0)]], uint i [[thread_position_in_grid]]) { if (i == 0) a[0] += 1; }")
z = torch.zeros(1, dtype=torch.int64, device="mps")
def replay_nop(n):
    it = [0]
    def g(*a, **k):
        E.nop(z, threads=256, group_size=256)
        r = rec[n][it[0] % len(rec[n])]; it[0] += 1; return r
    return g
for n in names:
    setattr(MK, n, replay_nop(n)); t = min(timed() for _ in range(2)); setattr(MK, n, orig[n])
    b = min(timed() for _ in range(1))
    print(f"  nop for {n:18s} {t:6.2f} ms  -> in-place cost above a launch {b - t:5.2f} ms ({len(rec[n])} calls)")
