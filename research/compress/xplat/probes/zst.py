import sys, time, torch
sys.path.insert(0, "xplat"); sys.path.insert(0, ".")
import bench_xplat as BX, xzip, intcdf
from data.benchmarks import datasets as D
m = BX.load_model("mps"); S = int(sys.argv[2])
def run(B, T, n=3):
    ctx = torch.randint(0, 150000, (B, T)).to("mps")
    for r in range(n):
        torch.mps.synchronize(); t0 = time.time(); hid, _ = m.prefill(ctx); torch.mps.synchronize(); t1 = time.time()
        rows = B * T; tt = 0
        for r0 in range(0, rows, 1024):
            n_ = min(1024, rows - r0)
            h = hid.reshape(-1, hid.shape[-1])[r0:r0 + n_]
            lg = m.logits(h); tok = torch.randint(0, 150000, (n_,), device="mps")
            lo, hi = intcdf.bounds_rows(lg, tok, m.exp_cdf, m.generic); lo.cpu()
        torch.mps.synchronize(); t2 = time.time()
        print(B, T, "prefill", round(t1 - t0, 3), "logits+bounds", round(t2 - t1, 3), flush=True)
for B, T in [(64, 256), (14, 256), (16, 1024)]: run(B, T)
