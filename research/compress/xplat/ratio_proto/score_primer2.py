"""Archive primer probe: every segment k >= 1 scored with the archive's first P coded events (segment 0's head) as a fixed
prefix before the start row: input [primer, start, seg[:-1]], bits over seg only (markers excluded). Compare with the same
segments without the primer (real/<set>.npz). The primer is in the archive already (segment 0), so no header bytes."""
import sys, json, pickle, numpy as np, torch
sys.path.insert(0, "/data/chandan.singh/misc/ilogs")
from ilogs.engine.intv3_ref import IntV3
m = IntV3("/data20/chandan.singh/models/ilogs-lm/model.safetensors", device="cuda")
SEGD = "/data20/chandan.singh/runs/ratio_proto/segs"
for name in sys.argv[1:] or ["enwik8", "pairlogs", "agent", "multiling", "code", "hdfs"]:
    P = pickle.load(open(f"{SEGD}/{name}.pkl", "rb"))
    segs, start, marker = max(P["calls"], key=lambda c: sum(len(s) for s in c[0]))
    base = np.load(f"/data20/chandan.singh/runs/ratio_proto/real/{name}.npz")
    bb, bs = base["bits"], base["seg"]
    row = {"set": name, "segs": len(segs), "seglen": int(max(len(s) for s in segs))}
    for PL in (256, 1024):
        pr = torch.as_tensor(segs[0][:PL], device="cuda")
        tot_p = tot_b = 0.0
        for si in range(1, len(segs)):
            sg = segs[si]
            if len(sg) == 0: continue
            tgt = torch.as_tensor(sg, device="cuda")
            inp = torch.cat([torch.tensor([start], device="cuda"), pr, tgt[:-1]])
            with torch.no_grad():
                x = m.forward(inp[None])[0][len(pr):]
                for i in range(0, len(sg), 1024):
                    L = m.logits(x[i:i + 1024]); tg = tgt[i:i + L.shape[0]]; k = tg != marker
                    if int(k.sum()) == 0: continue
                    lo, hi = m.bounds(L[k], tg[k])
                    tot_p += float((30 - torch.log2((hi - lo).double())).sum())
            tot_b += float(bb[bs == si].sum())
        row[f"primer{PL}_gain_pct"] = round((tot_b - tot_p) / tot_b * 100, 3)
        row[f"primer{PL}_extra_rows_pct"] = round(PL * (len(segs) - 1) / sum(len(s) for s in segs) * 100, 2)
    print(json.dumps(row), flush=True)
