"""normalize_rows_h in a 2000-call chain: the wrapper (fresh output tensors per call) vs the same kernel with
preallocated outputs. ILOGS_INT_MODEL=... python xplat/probes/alloc.py [R]"""
import os, sys, time, torch
sys.path.insert(0, "xplat")
import mps_kernels as MK
from intmodel import IntModel
m = IntModel("mps", path=os.path.join(os.environ["ILOGS_INT_MODEL"], "model.safetensors"))
R = int(sys.argv[1]) if len(sys.argv) > 1 else 21
hl = m.layers[5]["gu"].hl
g = torch.Generator().manual_seed(0)
x = (torch.randint(-(1 << 30), 1 << 30, (R, 1024), generator=g)).to("mps")
hx = MK.HX(R, hl, torch.empty((R, 1024), dtype=torch.float32, device="mps"), "mps", False)
s = torch.empty(R, dtype=torch.int64, device="mps"); s0 = torch.empty(R, dtype=torch.int64, device="mps")
prm = MK._prm((1024, m.t_dm), x.device)
L = MK.lib()
def pre():
    L.normalize_rows_h(x, hx.X, s, s0, prm, *hx.hs(), threads=R * 256, group_size=256)
def wrap():
    MK.normalize_h(x, m.t_dm, hl, False)
def empties():
    MK.HX(R, hl, torch.empty((R, 1024), dtype=torch.float32, device="mps"), "mps", False)
    torch.empty(R, dtype=torch.int64, device="mps"); torch.empty(R, dtype=torch.int64, device="mps")
def timed(f, N=2000):
    f(); torch.mps.synchronize(); t0 = time.time()
    for _ in range(N):
        f()
    t1 = time.time(); torch.mps.synchronize()
    return f"{(time.time() - t0) / N * 1e6:.1f} (cpu {(t1 - t0) / N * 1e6:.1f})"
for _ in range(3):
    print(f"R={R}: preallocated {timed(pre)} us, wrapper {timed(wrap)} us, allocations only {timed(empties)} us", flush=True)
