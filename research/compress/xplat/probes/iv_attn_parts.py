"""Time of the split-K attention kernels of one global layer (attn_s1 scores, attn_s2 P.V, attn_s3 merge) at position P
for B rows, by replaying each kernel N times after one real step (inputs left by the step).
    python xplat/probes/iv_attn_parts.py <model> <B> <P> [N] [k4]"""
import sys, time, torch
sys.path.insert(0, __file__.rsplit("/probes/", 1)[0])
import iv2, iv2_metal

model, B, P = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
N = int(sys.argv[4]) if len(sys.argv) > 4 else 20
m = iv2.load_model(model, "mps", k4="k4" in sys.argv[5:])
print("k4" if "k4" in sys.argv[5:] else "k8", flush=True)
e = iv2_metal.IV2Metal(m)
c = e.new_rcache(B, P + 8)
for l in range(m.L):
    n = c.n[l]
    pos = torch.arange(n, dtype=torch.int32, device="mps")
    if c.ring[l]:
        pos = torch.where(pos < c.win[l][1], pos, pos + (P - n))
    c.kpos[l][:] = torch.where(pos <= P - 1, pos, torch.full_like(pos, -1))[None]
tok = torch.randint(0, m.V, (B,)); sl = torch.arange(B); ps = torch.full((B,), P)
calls = {}
L0 = iv2_metal.lib()
class Rec:
    def __getattr__(self, name):
        f = getattr(L0, name)
        def g(*a, **k):
            if name.startswith("attn_s") or name == "attn_r":
                calls.setdefault(name, []).append((a, k))
            return f(*a, **k)
        return g
iv2_metal.lib = lambda: Rec()
e.step_rows(tok, sl, ps, c); torch.mps.synchronize()
iv2_metal.lib = lambda: L0
ts = []
for _ in range(N):
    torch.mps.synchronize(); t0 = time.perf_counter(); e.step_rows(tok, sl, ps, c); torch.mps.synchronize()
    ts.append(time.perf_counter() - t0)
step = sorted(ts)[N // 2] * 1000
print(f"B={B} P={P}: step_rows {step:.2f} ms", flush=True)
for name, lst in sorted(calls.items()):
    torch.mps.synchronize(); t0 = time.perf_counter()
    for _ in range(N):
        for a, k in lst:
            getattr(L0, name)(*a, **k)
    torch.mps.synchronize()
    if name == "attn_s2":
        torch.mps.synchronize(); t0 = time.perf_counter()
        for _ in range(N):
            for a, k in lst:
                L0.attn_s2x(*a, **k)
        torch.mps.synchronize()
        print(f"B={B} P={P}: attn_s2 without P.V {1000 * (time.perf_counter() - t0) / N:.2f} ms/step", flush=True)
    print(f"B={B} P={P}: {name:8s} {len(lst)} calls/step, {(t := 1000 * (time.perf_counter() - t0) / N):.2f} ms/step ({100 * t / step:.0f}% of step)", flush=True)
