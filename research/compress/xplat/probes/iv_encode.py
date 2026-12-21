"""Host encode vs GPU time of one rows-mode step (iv_rows_speed setup): CPU wall time to issue step_rows + head_cdf
(no sync) vs the synced step time, and the number of kernel dispatches per step. If encode >= a large share of the step,
the GPU idles while Python issues kernels and fusing small kernels / fewer dispatches pays more than kernel speed.
    python xplat/probes/iv_encode.py <model> <B> <P> <N>"""
import os, sys, time, torch
sys.path.insert(0, __file__.rsplit("/probes/", 1)[0])
import iv2, iv2_metal

model, B, P, N = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
m = iv2.load_model(model, "mps")
e = iv2_metal.IV2Metal(m)
E = int(os.environ.get("IV_PROBE_E", "1"))
c = e.new_rcache(B, P + 8, E)
for l in range(m.L):
    n = c.n[l]
    pos = torch.arange(n, dtype=torch.int32, device="mps")
    if c.ring[l]:
        pos = torch.where(pos < c.win[l][1], pos, pos + (P - n))
    c.kpos[l][:] = torch.where(pos <= P - 1, pos, torch.full_like(pos, -1))[None]
tok = torch.randint(0, m.V, (B * E,)); sl = torch.arange(B).repeat_interleave(E); ps = torch.full((B * E,), P) + torch.arange(E).repeat(B)
cnt = [0]
import types
lib = iv2_metal.lib()
class Count:
    def __init__(self, L): self.L = L
    def __getattr__(self, k):
        f = getattr(self.L, k)
        def g(*a, **kw):
            cnt[0] += 1; return f(*a, **kw)
        return g
enc, tot = [], []
for i in range(N + 2):
    torch.mps.synchronize(); t0 = time.perf_counter()
    Xh = e.step_rows(tok, sl, ps, c)
    out = e.head_cdf(Xh, torch.randint(0, 1 << 30, (B * E,)), 0)
    t1 = time.perf_counter()
    out.cpu(); t2 = time.perf_counter()
    enc.append(t1 - t0); tot.append(t2 - t0)
enc, tot = sorted(enc[2:]), sorted(tot[2:])
print("ENCODE", dict(B=B, E=E, P=P, encode_ms=round(1000 * enc[N // 2], 2), step_ms=round(1000 * tot[N // 2], 2)))
