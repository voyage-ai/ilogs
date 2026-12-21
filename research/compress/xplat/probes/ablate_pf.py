"""ablate.py for prefill (zip): in-place cost of each mps_kernels wrapper in a real forward over B x T tokens (the
wrapper launches nothing and returns the outputs recorded from a real forward). Records every output: keep B*T
<= 4096. ILOGS_INT_MODEL=... python xplat/probes/ablate_pf.py B T"""
import os, sys, time, torch
sys.path.insert(0, "xplat")
import mps_kernels as MK
from intmodel import IntModel
m = IntModel("mps", path=os.path.join(os.environ["ILOGS_INT_MODEL"], "model.safetensors"))
B, T = int(sys.argv[1]), int(sys.argv[2])
tok = torch.randint(0, 150000, (B, T), generator=torch.Generator().manual_seed(0)).to(m.dev)
names = ["gemm_hx", "attention_ph", "kv_pieces_i8", "qkv_fused_h", "lin_u_res_norm_h", "gu_silu_norm_h", "normalize_h"]
orig = {n: getattr(MK, n) for n in names}
def fwd():
    m.forward(tok, m.new_cache(B, T), head=True)
def timed(N=5):
    fwd(); torch.mps.synchronize(); t0 = time.time()
    for _ in range(N): fwd()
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
fwd()
for n in names: setattr(MK, n, orig[n])
torch.mps.synchronize()
def replay(n):
    it = [0]
    def g(*a, **k):
        r = rec[n][it[0] % len(rec[n])]; it[0] += 1; return r
    return g
base = min(timed() for _ in range(2))
print(f"prefill B={B} T={T}: forward {base:.1f} ms")
for n in names:
    if n not in rec: continue
    setattr(MK, n, replay(n)); t = min(timed() for _ in range(2)); setattr(MK, n, orig[n])
    print(f"  without {n:18s} {t:7.1f} ms -> in-place cost {base - t:6.1f} ms ({len(rec[n])} calls)", flush=True)
