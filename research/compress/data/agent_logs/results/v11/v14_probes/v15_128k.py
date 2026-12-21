"""v15 gate, 128K check: bits per token of the first 131,072 residual tokens of long documents (the long-segment agent's
frozen token cache, longseg_sets.json order) under a QAT spec (the fa4 forward, float softmax).
PYTHONPATH=<repo> python -P v15_128k.py <name> <model dir> <qat spec> <out.json> [docs=12]"""
import cProfile, json, math, sys, time
import numpy as np, torch
from ilogs_research.finetune import qwen3 as Q
name, model, spec, out = sys.argv[1:5]
ND = int(sys.argv[5]) if len(sys.argv) > 5 else 12
Q.MAX_UNIT = 131073
dev = torch.device("cuda")
m = Q.load(model, 0, 0, dev, attn="fa4")
Q.set_qat(spec)
S = 131072
z = np.load(f"/data20/chandan.singh/cache/longseg/tokens_S{S}.npz")
meta = json.load(open("data/agent_logs/results/longseg_sets.json"))["docs"]
docs = [i for i in range(len(z.files)) if len(z[f"arr_{i}"]) >= S]
docs = [docs[i] for i in np.linspace(0, len(docs) - 1, min(ND, len(docs))).astype(int)]  # spread over the sets
edges = [0, 8192, 32768, 65536, 131072]
res = dict(name=name, model=model, qat=spec, S=S, docs=[])
with torch.no_grad():
    for i in docs:
        t0 = time.time()
        ids = torch.from_numpy(np.concatenate([[151643], z[f"arr_{i}"][:S].astype(np.int64)])).to(dev)
        pos = torch.arange(S, device=dev)[None]
        h = m.hidden(ids[None, :S], pos, m.make_mask(torch.zeros(1, S, dtype=torch.int32, device=dev), S, pos))[0]
        nll = torch.cat([-torch.log_softmax(h[c:c + 2048].float() @ m.embed.float().T, -1).gather(1, ids[c + 1:c + 2049, None])[:, 0] for c in range(0, S, 2048)]).double() / math.log(2)
        d = meta[i] if isinstance(meta[i], dict) else {}
        res["docs"].append(dict(doc=i, set=d.get("set"), bits=float(nll.sum()), buckets={f"{a}-{b}": float(nll[a:b].sum()) for a, b in zip(edges[:-1], edges[1:])}, seconds=round(time.time() - t0)))
        print({k: v for k, v in res["docs"][-1].items() if k != "buckets"}, flush=True)
        json.dump(res, open(out, "w"), indent=1)
