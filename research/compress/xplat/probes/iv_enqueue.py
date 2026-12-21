"""Host enqueue time vs GPU step time of a rows-mode Metal step: is the step bound by Python dispatch?
    python xplat/probes/iv_enqueue.py <model> <B,B,...> <P> [N]
Prints per B: enqueue ms (step_rows + head_cdf calls return, no sync), synced step ms, and the sync wait after enqueue."""
import sys, time, torch
sys.path.insert(0, __file__.rsplit("/probes/", 1)[0])
import iv2, iv2_metal

model, Bs, P = sys.argv[1], [int(b) for b in sys.argv[2].split(",")], int(sys.argv[3])
N = int(sys.argv[4]) if len(sys.argv) > 4 else 10
m = iv2.load_model(model, "mps")
e = iv2_metal.IV2Metal(m)
for B in Bs:
    c = e.new_rcache(B, P + 8)
    for l in range(m.L):
        n = c.n[l]
        pos = torch.arange(n, dtype=torch.int32, device="mps")
        if c.ring[l]:
            pos = torch.where(pos < c.win[l][1], pos, pos + (P - n))
        c.kpos[l][:] = torch.where(pos <= P - 1, pos, torch.full_like(pos, -1))[None]
    tok = torch.randint(0, m.V, (B,)); sl = torch.arange(B); ps = torch.full((B,), P); key = torch.randint(0, 1 << 30, (B,))
    enq, tot, wait = [], [], []
    for i in range(N + 2):
        torch.mps.synchronize(); t0 = time.perf_counter()
        Xh = e.step_rows(tok, sl, ps, c)
        r = e.head_cdf(Xh, key, 0)
        t1 = time.perf_counter()
        torch.mps.synchronize(); t2 = time.perf_counter()
        enq.append(t1 - t0); tot.append(t2 - t0); wait.append(t2 - t1)
    med = lambda x: sorted(x[2:])[N // 2] * 1000  # noqa: E731
    print(f"B={B} P={P}: enqueue {med(enq):.2f} ms | step {med(tot):.2f} ms | wait after enqueue {med(wait):.2f} ms", flush=True)
