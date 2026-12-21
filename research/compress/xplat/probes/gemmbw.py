"""Decode GEMMs at M rows: time per call in 2000-call chains (preallocated outputs) and effective weight GB/s.
Run from the repo root: ILOGS_INT_MODEL=... ../venv/bin/python xplat/probes/gemmbw.py [M ...]"""
import os, sys, time, torch
sys.path.insert(0, "xplat")
import mps_kernels as MK
from intmodel import IntModel
m = IntModel("mps", path=os.path.join(os.environ["ILOGS_INT_MODEL"], "model.safetensors"))
p = m.layers[0]
lins = [(n, p[n].hl) for n in ("qkv", "o", "gu", "down")] + [("head", m.head.hl)]
def chain(f, n):
    f(); torch.mps.synchronize(); t0 = time.time()
    for _ in range(n): f()
    torch.mps.synchronize(); return (time.time() - t0) / n * 1e6
for M in [int(a) for a in sys.argv[1:]] or [21]:
    tot = 0
    for n, hl in lins:
        A = torch.randint(-1000, 1000, (M, hl.K2), device="mps").to(torch.float16)
        ws = {}
        f = lambda: MK._gemm_h(A, hl.wc, M, hl.N, hl.K2, split=n != "head", ws=ws, key="g")
        k = 200 if n == "head" else 2000
        chain(f, k // 4)
        us = min(chain(f, k) for _ in range(3))
        gb = hl.wc.numel() * 2 / 1e9
        mult = 1 if n == "head" else 28
        tot += us * mult
        print(f"M={M} {n:5s} N={hl.N:6d} K2={hl.K2:5d} {us:8.1f} us  {gb / us * 1e6:6.0f} GB/s  x{mult} = {us * mult / 1e3:.2f} ms/step")
    print(f"M={M} all GEMMs {tot / 1e3:.2f} ms/step")
