"""Decode attention bandwidth headroom: attn_decode at B rows, Sx keys (int16 KV [B, maxlen, 8, 128]) against a device
copy of the same K and V bytes (torch clone), 200 calls each after warm-up. Random q / K so P is spread (no V skip)
and a peaked case (most P = 0, V skipped).   python xplat/probes/attn_bw.py B SX"""
import sys, time, torch
sys.path.insert(0, "xplat")
import mps_kernels as MK
from intmodel import IntModel
B, Sx = int(sys.argv[1]), int(sys.argv[2])
m = IntModel("mps")
M, S = m.layers[5]["M"], m.layers[5]["S"]
g = torch.Generator().manual_seed(0)
def tm(f, n=200):
    for _ in range(20): f()
    torch.mps.synchronize(); t0 = time.time()
    for _ in range(n): f()
    torch.mps.synchronize(); return (time.time() - t0) / n * 1e6
K = torch.randint(-300, 300, (B, Sx, 8, 128), generator=g).to(torch.int16).to("mps")
V = torch.randint(-32767, 32767, (B, Sx, 8, 128), generator=g).to(torch.int16).to("mps")
nb = 2 * K.numel() * 2
for name, qs in (("spread", 1), ("peaked", 60)):
    q = (torch.randint(-20, 20, (B, 1, 16, 128), generator=g) * qs).to("mps")
    ta = tm(lambda: MK.attn_decode(q, K, V, m.exp_att, Sx, M, S))
    print(f"attn_decode {name}: {ta:.1f} us  ({nb / ta / 1e3:.0f} GB/s of K+V)")
Kc, Vc = torch.empty_like(K), torch.empty_like(V)
tc = tm(lambda: (Kc.copy_(K), Vc.copy_(V)))
print(f"copy K+V: {tc:.1f} us  (read {nb / tc / 1e3:.0f} GB/s, read+write {2 * nb / tc / 1e3:.0f} GB/s)")
s = torch.empty(B * 8, dtype=torch.int64, device="mps")
tr = tm(lambda: torch.sum(K.view(-1, 1024).to(torch.int32), dim=1))
