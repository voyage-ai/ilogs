"""Split of an int-v2 decode step on MPS: layers (by part) vs head vs CDF."""
import sys, os, time, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import iv2, intops as O
path, B, P = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
m = iv2.IntV2M(path, "mps")
S = torch.mps.synchronize
tok = torch.randint(0, 150000, (B, P + 4))
c = m.new_cache(B, P + 4)
m.forward(tok[:, :P], c, 0); S()
T = {}
def tm(k, f, *a):
    S(); t0 = time.time(); r = f(*a); S(); T[k] = T.get(k, 0) + time.time() - t0; return r
for t in range(P, P + 3):
    x = m.emb[tok[:, t:t + 1].to("mps")].to(torch.int64).view(B, 1024)
    for l, (p, win) in enumerate(zip(m.layers, m.win)):
        X = tm("norm8", m.norm8, x, p["G1"])
        qkv = tm("gemm qkv", p["qkv"], *X).view(B, 1, -1)
        q = tm("qk", m.qk, qkv[..., :2048].reshape(B, 1, 16, 128), p["Gq"], p["mq"], p["shq"], iv2.QMAX, t)
        k = tm("qk", m.qk, qkv[..., 2048:3072].reshape(B, 1, 8, 128), p["Gk"], p["mk"], p["shk"], 127, t)
        v = qkv[..., 3072:].clamp(-127, 127).reshape(B, 1, 8, 128)
        c.Kt[l][..., t:t + 1] = k.permute(0, 2, 3, 1).to(torch.float32); c.V[l][:, :, t:t + 1] = v.permute(0, 2, 1, 3).to(torch.float32)
        o = tm("attention", m.attention, q, c, l, t, p["SH"], win).reshape(B, 2048)
        A8, M = tm("req8", iv2.req8, o << p["ev"])
        x = tm("gemm o", lambda: (x + p["o"](A8, *iv2.rowscale(M))).clamp(-iv2.SAT, iv2.SAT))
        X = tm("norm8", m.norm8, x, p["G2"])
        gu = tm("gemm gu", p["gu"], *X)
        g, u = gu.chunk(2, -1)
        h = tm("silu", m.silu_mul, g, u)
        D8, M = tm("req8", iv2.req8, h)
        x = tm("gemm down", lambda: (x + p["down"](D8, *iv2.rowscale(M))).clamp(-iv2.SAT, iv2.SAT))
    lg = tm("head", m.logits, x)
    tm("cdf bounds", m.bounds, lg, tok[:, t + 1])
tot = sum(T.values())
for k, v in sorted(T.items(), key=lambda kv: -kv[1]):
    print(f"{k:12s} {v / 3 * 1e3:7.1f} ms/step  {100 * v / tot:4.1f}%")
print(f"total {tot / 3 * 1e3:.1f} ms/step (B={B}, pos {P})")
