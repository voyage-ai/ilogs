"""Idea item 4: held-out bits vs a logit temperature (logits / T before the softmax) on a model's QAT forward (the int-equivalent float path).
Per set: bits at each T summed over 8K segments of the frozen held-out documents; T is chosen on the even documents ("fit") and scored on
the odd ones ("test"), globally and per set. No training.  PYTHONPATH=<repo> python -P v15_temperature.py <model dir> <out.json> [docs per set=40]"""
import cProfile, json, math, sys
import numpy as np, torch
from ilogs_research.finetune import heldout_eval as HE, qwen3 as Q, prepare as P
model, out = sys.argv[1:3]
ND = int(sys.argv[3]) if len(sys.argv) > 3 else 40
TS = [round(0.90 + 0.01 * i, 2) for i in range(21)]
dev = torch.device("cuda")
cfg = json.load(open(model + "/config.json"))
spec = ",".join(f"{k}={v}" for k, v in cfg["ilogs_qat"].items())
m = Q.load(model, 0, 0, dev, attn="fa4")
Q.set_qat(spec)
tok = P.tokenizer(model)
eos, V = tok.eos_token_id, 151669
sets = json.load(open("data/agent_logs/results/heldout_sets_ml.json"))["sets"]
tv = torch.tensor(TS, device=dev)[:, None, None]
res = dict(model=model, qat=spec, temperatures=TS, docs_per_set=ND, note="bits[set][fit|test][i] = bits at temperatures[i]; vocab = ids 0..151668", bits={})
with torch.no_grad():
    for name, v in sets.items():
        acc = {"fit": torch.zeros(len(TS), dtype=torch.float64, device=dev), "test": torch.zeros(len(TS), dtype=torch.float64, device=dev)}
        ntok = {"fit": 0, "test": 0}
        for di, (_, tx) in enumerate(HE.read_docs(v["docs"][:ND])):
            half = "fit" if di % 2 == 0 else "test"
            for s in HE.units_of(tok, [tx])[0]:
                s = np.asarray(s, np.int64)
                ids = torch.from_numpy(np.concatenate([[eos], s])).to(dev)
                T = len(s)
                pos = torch.arange(T, device=dev)[None]
                h = m.hidden(ids[None, :T], pos, m.make_mask(torch.zeros(1, T, dtype=torch.int32, device=dev), T, pos))[0]
                for c in range(0, T, 256):
                    lg = h[c:c + 256].float() @ m.embed[:V].float().T
                    y = ids[c + 1:c + 1 + lg.shape[0]]
                    lp = torch.log_softmax(lg[None] / tv, -1)
                    acc[half] += -lp.gather(2, y[None, :, None].expand(len(TS), -1, 1))[..., 0].double().sum(1) / math.log(2)
                ntok[half] += T
        res["bits"][name] = {k: a.tolist() for k, a in acc.items()}
        res["bits"][name]["tokens"] = ntok
        print(name, ntok, flush=True)
        json.dump(res, open(out, "w"), indent=1)
i1 = TS.index(1.0)
B = {n: {k: np.array(b[k]) for k in ("fit", "test")} for n, b in res["bits"].items()}
summ = {}
for n, b in B.items():
    j = int(b["fit"].argmin()); ja = int((b["fit"] + b["test"]).argmin())
    summ[n] = dict(best_T_fit=TS[j], test_pct_at_fit_T=round(100 * (b["test"][j] / b["test"][i1] - 1), 3), best_T_all=TS[ja],
                   all_pct_at_best_T=round(100 * ((b["fit"] + b["test"])[ja] / (b["fit"] + b["test"])[i1] - 1), 3))
# one global temperature: chosen on the mean of the per-set relative bits (each set weighted equally), fit half; scored on the test half
rel = lambda k: np.mean([b[k] / b[k][i1] for b in B.values()], 0)
j = int(rel("fit").argmin())
summ["_global"] = dict(best_T_fit=TS[j], test_pct_at_fit_T_mean_of_sets=round(100 * (rel("test")[j] - 1), 3),
                       test_pct_per_set={n: round(100 * (b["test"][j] / b["test"][i1] - 1), 3) for n, b in B.items()})
res["summary"] = summ
json.dump(res, open(out, "w"), indent=1)
print(json.dumps(summ, indent=1))
