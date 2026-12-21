import os, sys, time, torch, collections
sys.path.insert(0, "xplat")
import mps_kernels as MK
from intmodel import IntModel
m = IntModel("mps", path=os.path.join(os.environ["ILOGS_INT_MODEL"], "model.safetensors"))
B, T = 21, 1024
g = torch.Generator().manual_seed(0)
cache = m.new_cache(B, T)
h, _ = m.prefill(torch.randint(0, 150000, (B, T), generator=g).to("mps"), cache)
Q = torch.randint(-20000, 20000, (B, T, 16, 128), generator=g).to("mps")
p = m.layers[3]
L = MK.lib()
tt = collections.defaultdict(float)
orig = {}
def wrapk(name):
    f = getattr(L, name)
    def g_(*a, **k):
        torch.mps.synchronize(); t0 = time.time(); r = f(*a, **k); torch.mps.synchronize(); tt[name] += time.time() - t0; return r
    return g_
class LW:
    def __getattr__(self, n): return wrapk(n)
okv = MK.kv_pieces
def gw(*a, **k):
    torch.mps.synchronize(); t0 = time.time(); r = og(*a, **k); torch.mps.synchronize(); tt["gemm_hb(%d)" % a[3]] += 0; tt["gemm_hb " + ("scores" if a[4] == 256 and a[2] % 3 == 0 else "pv")] += time.time() - t0; return r
def kw(*a, **k):
    torch.mps.synchronize(); t0 = time.time(); r = okv(*a, **k); torch.mps.synchronize(); tt["kv_pieces"] += time.time() - t0; return r
LT = MK.lib_t()
class LTW:
    def __getattr__(self, n):
        f = getattr(LT, n)
        def g_(*a, **k):
            torch.mps.synchronize(); t0 = time.time(); r = f(*a, **k); torch.mps.synchronize(); tt[n] += time.time() - t0; return r
        return g_
MK.lib = lambda: LW(); MK.lib_t = lambda: LTW(); MK.kv_pieces = kw
for rep in range(2):
    tt.clear()
    torch.mps.synchronize(); t0 = time.time()
    o = MK.attention_ph(Q, cache.K[3], cache.V[3], 0, m.exp_att, p["M"], p["S"], m.attn_elems)
    torch.mps.synchronize(); tot = time.time() - t0
print(f"total {tot*1e3:.1f} ms (with syncs)")
for k, v in sorted(tt.items(), key=lambda x: -x[1]):
    if v: print(f"  {k:22s} {v*1e3:7.2f} ms")
print("attn_elems", m.attn_elems)
