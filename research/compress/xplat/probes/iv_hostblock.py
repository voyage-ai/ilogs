"""Which host calls of a rows-mode step block on the GPU? Wraps every Metal kernel of iv2_metal.lib(), the GEMMs and
torch tensor creation, and sums host time per call name over N steps (no sync between calls).
    python xplat/probes/iv_hostblock.py <model> <B> <P> [N]"""
import collections, sys, time, torch
sys.path.insert(0, __file__.rsplit("/probes/", 1)[0])
import iv2, iv2_metal

model, B, P = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
N = int(sys.argv[4]) if len(sys.argv) > 4 else 5
m = iv2.load_model(model, "mps")
e = iv2_metal.IV2Metal(m)
c = e.new_rcache(B, P + 8)
for l in range(m.L):
    n = c.n[l]
    pos = torch.arange(n, dtype=torch.int32, device="mps")
    if c.ring[l]:
        pos = torch.where(pos < c.win[l][1], pos, pos + (P - n))
    c.kpos[l][:] = torch.where(pos <= P - 1, pos, torch.full_like(pos, -1))[None]
tok = torch.randint(0, m.V, (B,)); sl = torch.arange(B); ps = torch.full((B,), P); key = torch.randint(0, 1 << 30, (B,))
T = collections.Counter(); C = collections.Counter()
def wrap(name, f):
    def g(*a, **k):
        t0 = time.perf_counter(); r = f(*a, **k); T[name] += time.perf_counter() - t0; C[name] += 1; return r
    return g
L = iv2_metal.lib()
class LW:
    def __getattr__(self, n):
        return wrap("k." + n, getattr(L, n))
iv2_metal.lib = lambda: LW()
e._gemm = wrap("gemm", e._gemm); e.MK.lib_t = (lambda f: (lambda: type("W", (), {"__getattr__": lambda s, n: wrap("t." + n, getattr(f(), n))})()))(e.MK.lib_t)
for i in range(N + 1):
    if i == 1:
        T.clear(); C.clear()
    torch.mps.synchronize(); t0 = time.perf_counter()
    Xh = e.step_rows(tok, sl, ps, c); r = e.head_cdf(Xh, key, 0)
    T["(enqueue total)"] += time.perf_counter() - t0
    t1 = time.perf_counter(); torch.mps.synchronize(); T["(final sync)"] += time.perf_counter() - t1
for k, v in sorted(T.items(), key=lambda x: -x[1])[:14]:
    print(f"{k:28s} {1000 * v / N:8.2f} ms/step  ({C[k] // N if C[k] else 0} calls/step)")
