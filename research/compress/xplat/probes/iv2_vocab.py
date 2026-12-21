"""int-v3 readiness: the fused Metal head + CDF + b* kernel at another vocabulary size (default 110,760, ilogs v14's pruned
vocabulary) against iv2.IntV2M's torch integer path, by cutting the int-v2 head to its first V rows. Real head inputs:
B rows of the test vector after a few Metal steps. Checks bounds of given tokens (mode 1) and the search from b* = lo and
hi - 1 (mode 0).  python xplat/probes/iv2_vocab.py <model> <vector> [V]"""
import json, sys, torch
sys.path.insert(0, __file__.rsplit("/probes/", 1)[0])
import iv2, iv2_metal

model, vec = sys.argv[1], sys.argv[2]
V = int(sys.argv[3]) if len(sys.argv) > 3 else 110760
m = iv2.IntV2M(model, "mps")
m.V = V
m.head_wt = m.head_wt[:, :V].contiguous()
m.head_m, m.head_sh, m.head_half = m.head_m[:V].contiguous(), m.head_sh[:V].contiguous(), m.head_half[:V].contiguous()
e = iv2_metal.IV2Metal(m)
rows = json.load(open(vec))["short"]["tokens"]
B = len(rows)
c = e.new_rcache(B, 64)
ok = True
for t in range(24):
    tok = torch.tensor([min(r[t], V - 1) for r in rows])
    Xh = e.step_rows(tok, torch.arange(B), torch.full((B,), t), c)
    nxt = torch.tensor([min(r[t + 1], V - 1) for r in rows])
    got = e.head_cdf(Xh, nxt, 1).cpu()
    x = torch.tensor(0)
    lg = m.logits_from_head_input(Xh) if hasattr(m, "logits_from_head_input") else None
    if lg is None:
        lg = (torch.matmul(Xh, m.head_wt).to(torch.int64) * m.head_m + m.head_half) >> m.head_sh
    lo, hi = m.bounds(lg, nxt)
    ok &= torch.equal(got[:, 1], lo.cpu()) and torch.equal(got[:, 2], hi.cpu())
    for b in (lo, hi - 1):
        s = e.head_cdf(Xh, b.cpu(), 0).cpu()
        ok &= torch.equal(s[:, 0], nxt) and torch.equal(s[:, 1], lo.cpu()) and torch.equal(s[:, 2], hi.cpu())
print(f"vocab {V}: {'IV2_VOCAB_OK' if ok else 'IV2_VOCAB_FAIL'}")
