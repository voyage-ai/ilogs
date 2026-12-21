import os, sys, time, torch
sys.path.insert(0, "xplat")
import mps_kernels as MK
from intmodel import IntModel
m = IntModel("mps", path=os.path.join(os.environ["ILOGS_INT_MODEL"], "model.safetensors"))
g = torch.Generator().manual_seed(0)
R = 64
cache = m.new_cache(R, 40)
h, _ = m.prefill(torch.randint(0, 150000, (R, 33), generator=g).to("mps"), cache)
lg = m.logits(h[:, -1])
tab = m.exp_cdf
bad = 0; n = 0
for trial in range(30):
    w = torch.randint(2**20, 2**32, (R,), generator=g).to("mps")
    off = (torch.rand(R, generator=g) * w.cpu().double()).long().to("mps")
    if trial == 0: off[:4] = torch.tensor([0, 1, 2, 3]); off[4:8] = w[4:8] - 1 - torch.arange(4, device="mps")
    a = MK.cdf_search1(lg, tab, w, off); b = MK.cdf_search(lg, tab, w, off)
    bad += sum(int((x != y).sum()) for x, y in zip(a, b)); n += R
    tokens = torch.randint(0, lg.shape[1], (R,), generator=g).to("mps")
    if trial == 0: tokens[:3] = torch.tensor([0, lg.shape[1] - 1, 1])
    lo1 = torch.empty(R, dtype=torch.int64, device="mps"); hi1 = torch.empty_like(lo1); s1 = torch.empty_like(lo1)
    tk = tokens.long().contiguous()
    MK.lib().cdf_search(lg, tab, tk, tk, s1, lo1, hi1, lg.shape[1], tab.shape[0], tk, 1, threads=R * 1024, group_size=1024)
    lo2, hi2 = MK.cdf_bounds(lg, tab, tokens)
    bad += int((lo1 != lo2).sum() + (hi1 != hi2).sum())
print("rows", n, "mismatches", bad)
def T(f, k=200):
    for _ in range(5): f()
    torch.mps.synchronize(); t0 = time.time()
    for _ in range(k): f()
    torch.mps.synchronize(); return (time.time() - t0) / k * 1e6
for RR in (1, 21, 64, 128):
    l2 = lg[:1].expand(RR, -1).contiguous() if RR > R else lg[:RR].contiguous()
    w2, o2 = w[:1].expand(RR).contiguous(), off[:1].expand(RR).contiguous()
    print(f"R={RR}: one-level {T(lambda: MK.cdf_search1(l2, tab, w2, o2)):.0f} us, two-level {T(lambda: MK.cdf_search(l2, tab, w2, o2)):.0f} us")
