"""P precision at 128K-token segments (v12, intfmt simulator): bits per token of the first 131,072 residual tokens of a few
long documents (the long-segment agent's token cache), for one P variant. python v14_p128k.py <name> <fmt> <out.json> [docs]"""
import cProfile, json, math, sys, time
import numpy as np, torch
from ilogs_research.finetune import intfmt as I
name, fmt, out = sys.argv[1:4]
ND = int(sys.argv[4]) if len(sys.argv) > 4 else 3
I.install(); I.QCHUNK = 2048
Q = I.Q
Q.MAX_UNIT = 131073
dev = torch.device("cuda")
m = Q.load("/data20/chandan.singh/runs/lp03_ft/v12_intqat/merged", 0, 0, dev, attn="fa4")
I.STATE["fmt"] = set(fmt.split("+")) - {"ref"}
z = np.load("/data20/chandan.singh/cache/longseg/tokens_S131072.npz")
S = 131072
docs = [k for k in z.files if len(z[k]) >= S]
docs = [docs[i] for i in np.linspace(0, len(docs) - 1, ND).astype(int)]  # spread over the sets
edges = [0, 8192, 32768, 65536, 131072]
res = dict(name=name, fmt=fmt, model="v12_intqat/merged", S=S, docs=[])
with torch.no_grad():
    for k in docs:
        t0 = time.time()
        ids = torch.from_numpy(np.concatenate([[151643], z[k][:S].astype(np.int64)])).to(dev)
        T = S
        pos = torch.arange(T, device=dev)[None]
        h = m.hidden(ids[None, :T], pos, m.make_mask(torch.zeros(1, T, dtype=torch.int32, device=dev), T, pos))[0]
        nll = torch.cat([-torch.log_softmax(h[c:c + 2048].float() @ m.embed.float().T, -1).gather(1, ids[c + 1:c + 2049, None])[:, 0] for c in range(0, T, 2048)]).double() / math.log(2)
        res["docs"].append(dict(doc=k, bits=float(nll.sum()), buckets={f"{a}-{b}": float(nll[a:b].sum()) for a, b in zip(edges[:-1], edges[1:])}, seconds=round(time.time() - t0)))
        print(res["docs"][-1], flush=True)
        json.dump(res, open(out, "w"), indent=1)
