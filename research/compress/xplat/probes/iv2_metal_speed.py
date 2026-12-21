"""Metal int-v2 decode step (layers + head + fused CDF search) time vs batch, fp32 and fp16 GEMMs; position P (ring layers
full when P > 1028). Prefill is done with Metal steps (P steps), then N timed steps."""
import sys, os, time, json, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import iv2, iv2_metal
path = sys.argv[1]
Bs = [int(b) for b in sys.argv[2].split(",")]
P, N = int(sys.argv[3]), int(sys.argv[4])
out = sys.argv[5] if len(sys.argv) > 5 else None
m = iv2.IntV2M(path, "mps")
res = {}
for half in (False, True):
    e = iv2_metal.IV2Metal(m, half)
    for B in Bs:
        tok = torch.randint(0, 150000, (B, P + N), generator=torch.Generator().manual_seed(0))
        c = e.new_cache(B, P + N + 1)
        for t in range(P):
            e.step(tok[:, t], c, t)
        torch.mps.synchronize()
        key = torch.zeros(B, dtype=torch.int64)
        t0 = time.time()
        for t in range(P, P + N):
            Xh, _ = e.step(tok[:, t], c, t)
            r = e.head_cdf(Xh, key + (1 << 29), 0).cpu()
        dt = (time.time() - t0) / N
        res[f"{'fp16' if half else 'fp32'}_B{B}"] = dict(ms=round(dt * 1e3, 2), tok_s=round(B / dt, 1))
        print("fp16" if half else "fp32", B, res[f"{'fp16' if half else 'fp32'}_B{B}"], flush=True)
        del c
if out:
    json.dump(dict(P=P, N=N, res=res, torch=torch.__version__), open(out, "w"), indent=1)
