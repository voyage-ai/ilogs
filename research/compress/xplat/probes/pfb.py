import os, sys, time, torch, collections
sys.path.insert(0, "xplat")
import mps_kernels as MK
from intmodel import IntModel
m = IntModel("mps", path=os.path.join(os.environ["ILOGS_INT_MODEL"], "model.safetensors"))
B, T = int(sys.argv[1]), int(sys.argv[2])
tok = torch.randint(0, 150000, (B, T), generator=torch.Generator().manual_seed(0)).to("mps")
tt = collections.defaultdict(float)
names = ["normalize_h", "gemm_hx", "qkv_fused_h", "attention_ph", "lin_u_res_norm_h", "gu_silu_norm_h"]
orig = {n: getattr(MK, n) for n in names}
def wrap(n):
    f = orig[n]
    def g(*a, **k):
        torch.mps.synchronize(); t0 = time.time(); r = f(*a, **k); torch.mps.synchronize(); tt[n] += time.time() - t0; return r
    return g
for rep in range(2):
    for n in names: setattr(MK, n, wrap(n))
    tt.clear()
    cache = m.new_cache(B, T)
    torch.mps.synchronize(); t0 = time.time()
    h, _ = m.prefill(tok, cache)
    torch.mps.synchronize(); tot = time.time() - t0
print(f"prefill total {tot:.3f} s (syncs around each call)")
for k, v in sorted(tt.items(), key=lambda x: -x[1]): print(f"  {k:18s} {v:.3f} s")
print(f"  other            {tot - sum(tt.values()):.3f} s")
