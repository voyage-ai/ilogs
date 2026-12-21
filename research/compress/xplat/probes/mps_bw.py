"""Measured MPS memory bandwidth (the roofline denominator): read-only (sum over int8 / fp16 buffers) and copy (read + write).

    python xplat/probes/mps_bw.py [GB per buffer, default 2]
"""
import sys, time, torch

gb = float(sys.argv[1]) if len(sys.argv) > 1 else 2.0
dev = torch.device("mps")
n = int(gb * 1e9)
for name, x in (("int8", torch.ones(n, dtype=torch.int8, device=dev)), ("fp16", torch.ones(n // 2, dtype=torch.float16, device=dev))):
    y = torch.empty_like(x)
    for op, f, mult in (("read_sum", lambda: x.sum(dtype=torch.float32 if name == "fp16" else torch.int32), 1),
                        ("copy", lambda: y.copy_(x), 2)):
        f(); torch.mps.synchronize()
        best = 1e9
        for _ in range(10):
            t = time.time(); f(); torch.mps.synchronize(); best = min(best, time.time() - t)
        print(f"{name} {op}: {mult * n / best / 1e9:.1f} GB/s (best of 10, {gb:g} GB buffer)")
    del x, y
