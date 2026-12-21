"""int-v2 decode step time on a device vs batch size: prefill P tokens per row, then time N one-token steps (with logits)."""
import sys, os, time, json, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import iv2
dev, path = sys.argv[1], sys.argv[2]
Bs = [int(b) for b in sys.argv[3].split(",")]
P, N = int(sys.argv[4]), int(sys.argv[5])
m = iv2.IntV2M(path, dev)
sync = (lambda: torch.mps.synchronize()) if dev == "mps" else (lambda: None)
res = {}
for B in Bs:
    g = torch.Generator().manual_seed(0)
    tok = torch.randint(0, 150000, (B, P + N), generator=g)
    c = m.new_cache(B, P + N)
    m.forward(tok[:, :P], c, 0); sync()
    t0 = time.time()
    for t in range(P, P + N):
        x = m.forward(tok[:, t:t + 1], c, t)
        lg = m.logits(x.reshape(-1, 1024))
        lo, hi = m.bounds(lg, tok[:, t])
    sync()
    dt = (time.time() - t0) / N
    res[B] = dict(ms_per_step=round(dt * 1e3, 1), tokens_per_s=round(B / dt, 1))
    print(B, res[B], flush=True)
    del c
