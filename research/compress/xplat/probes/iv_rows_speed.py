"""Rows-mode Metal step time (iv2_metal.IV2Metal.step_rows + head_cdf search) for an int-v2 or int-v3 model: B rows in B
slots at position P, the caches' key positions filled (so attention scans P + 1 visible keys on global layers and a full
ring on windowed ones; key values are zeros). Median of N steps.
    python xplat/probes/iv_rows_speed.py <model> <B,B,...> <P> <N> [out.json] [k4]   (k4: int-v4 draft K4 global keys)"""
import json, os, sys, time, torch
sys.path.insert(0, __file__.rsplit("/probes/", 1)[0])
import iv2, iv2_metal

model, Bs, P, N = sys.argv[1], [int(b) for b in sys.argv[2].split(",")], int(sys.argv[3]), int(sys.argv[4])
K4 = "k4" in sys.argv[5:]
m = iv2.load_model(model, "mps", k4=K4)
e = iv2_metal.IV2Metal(m)
res = {}
for B in Bs:
    E = int(os.environ.get("IV_PROBE_E", "1"))          # rows per slot (draft verify rows: positions P .. P + E - 1)
    c = e.new_rcache(B, P + 8, E)
    for l in range(m.L):
        n = c.n[l]
        pos = torch.arange(n, dtype=torch.int32, device="mps") if c.ring[l] else torch.arange(n, dtype=torch.int32, device="mps")
        if c.ring[l]:
            pos = torch.where(pos < c.win[l][1], pos, pos + (P - n))   # sinks, then the last W + E - 1 positions
        c.kpos[l][:] = torch.where(pos <= P - 1, pos, torch.full_like(pos, -1))[None]
    tok = torch.randint(0, m.V, (B * E,)); sl = torch.arange(B).repeat_interleave(E); ps = torch.full((B * E,), P) + torch.arange(E).repeat(B)
    ts = []
    for i in range(N + 2):
        torch.mps.synchronize(); t0 = time.time()
        Xh = e.step_rows(tok, sl, ps, c)
        r = e.head_cdf(Xh, torch.randint(0, 1 << 30, (B * E,)), 0).cpu()
        ts.append(time.time() - t0)
    ms = sorted(ts[2:])[N // 2] * 1000
    res[B] = dict(ms=round(ms, 2), tok_s=round(B / ms * 1000, 1), rows_s=round(B * E / ms * 1000, 1))
    print(B, res[B], flush=True)
if len(sys.argv) > 5 and sys.argv[5] != "k4":
    json.dump(dict(model=model, format=m.meta["format"], k4=K4, P=P, N=N, res=res, torch=torch.__version__), open(sys.argv[5], "w"), indent=1)
