"""Where a small-batch rows-mode step goes (Mac GPU): full step, the GEMMs alone (with their fp16 input copies), the custom
kernels alone (GEMMs replaced by their cached outputs), and N trivial dispatches (launch overhead).
    python xplat/probes/iv_latency.py <model> <B> <P> [reps]"""
import sys, time, torch
sys.path.insert(0, __file__.rsplit("/probes/", 1)[0])
import iv2, iv2_metal

model, B, P = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
reps = int(sys.argv[4]) if len(sys.argv) > 4 else 20
m = iv2.load_model(model, "mps")
e = iv2_metal.IV2Metal(m)
c = e.new_rcache(B, P + 8)
for l in range(m.L):
    n = c.n[l]
    pos = torch.arange(n, dtype=torch.int32, device="mps")
    if c.ring[l]:
        pos = torch.where(pos < c.win[l][1], pos, pos + (P - n))
    c.kpos[l][:] = torch.where(pos <= P - 1, pos, torch.full_like(pos, -1))[None]
tok = torch.randint(0, m.V, (B,)); sl = torch.arange(B); ps = torch.full((B,), P)


def t(f, r=reps):
    for _ in range(3):
        f()
    torch.mps.synchronize(); t0 = time.time()
    for _ in range(r):
        f()
    torch.mps.synchronize()
    return (time.time() - t0) / r * 1000


full = t(lambda: e.step_rows(tok, sl, ps, c))
X = torch.zeros(B, 3072, device="mps")
def gemms():
    for p in m.layers:
        for k, n in (("qkv", 1024), ("o", 2048), ("gu", 1024), ("down", 3072)):
            e._gemm(p[k], X[:, :n], B, "a" + k)
g = t(gemms)
real = e._gemm
cache = {}
def fake(lin, Xx, Bb, key):
    if key not in cache:
        cache[key] = real(lin, Xx, Bb, key)
    return cache[key]
e._gemm = fake
k_only = t(lambda: e.step_rows(tok, sl, ps, c))
e._gemm = real
L = iv2_metal.lib()
z = torch.zeros(B, 1024, dtype=torch.int64, device="mps"); Xo = torch.zeros(B, 1024, device="mps")
rs = torch.zeros(B, dtype=torch.int64, device="mps"); rs0 = torch.zeros_like(rs)
pr = iv2_metal.prm((1024, 0, 0, 0), "mps"); G = m.layers[0]["G1"]
nd = 280
X16 = torch.zeros(B, 1024, dtype=torch.float16, device="mps")
d = t(lambda: [L.norm8(z, G, Xo, rs, rs0, pr, X16, threads=B * 256, group_size=256) for _ in range(nd)])
print(f"B={B} P={P}: full step {full:.2f} ms | 80 GEMMs (+fp16 copies) {g:.2f} ms | custom kernels only {k_only:.2f} ms | "
      f"{nd} norm8 dispatches {d:.2f} ms ({d / nd * 1000:.1f} us each)")

# per-kernel time: capture every dispatch of one step with its arguments, then replay each one 100 times back to back
import collections
calls = []


class Cap:
    def __init__(self, lib):
        self.lib = lib

    def __getattr__(self, name):
        f = getattr(self.lib, name)
        def g(*a, **k):
            calls.append((name, f, a, k))
            f(*a, **k)
        return g


lib0 = iv2_metal._LIB
iv2_metal._LIB = Cap(lib0)
e.step_rows(tok, sl, ps, c)
iv2_metal._LIB = lib0
tot = collections.defaultdict(float); cnt = collections.Counter()
for name, f, a, k in calls:
    ms = t(lambda: [f(*a, **k) for _ in range(100)], r=3) / 100
    tot[name] += ms; cnt[name] += 1
print("per kernel, ms per step (calls):", ", ".join(f"{k} {tot[k]:.2f} ({cnt[k]})" for k in sorted(tot, key=lambda k: -tot[k])),
      f"| sum {sum(tot.values()):.2f}")
