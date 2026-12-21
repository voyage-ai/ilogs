"""Shipped draft head (KD-argmax, 1 layer) vs the two variants (kl: full-distribution KD; l2: 2 layers), int hidden,
held-out agent/syslog at 16K/32K: top-1 d1/d4/d8, head-only tokens/step at spec 3/5/7, a4/a8 hybrids (exact and
GPU-table n-gram). Writes compare.json and prints the table. Run from this directory."""
import json
R = ".."
heads = {"shipped": (f"{R}/draft_v15b/eval_s%d.json", f"{R}/draft_hybrid/draft_hybrid.json"),
         "kl": ("kl_eval_s%d.json", "kl_hybrid.json"), "l2": ("l2_eval_s%d.json", "l2_hybrid.json")}
out = {}
for h, (ev, hy) in heads.items():
    H = json.load(open(hy))["subset"]
    for S in (16384, 32768):
        E = json.load(open(ev % S))["sets"]
        for st in ("agent", "syslog"):
            x = E[f"heldout_{st}"]; x = x.get("int", x)
            r = dict(top1=[x[f"top1_d{j}"] for j in (1, 4, 8)], head=[x["tokens_per_step"][k] for k in "357"])
            for rule in ("a4/exact", "a4/gpu", "a8/exact", "a8/gpu"):
                r[rule] = [H[f"{st}_{S}"][rule][k] for k in "357"]
            out[f"{h}|{st}|{S}"] = r
json.dump(out, open("compare.json", "w"), indent=1)
for k, r in out.items():
    print(k.ljust(22), "top1", [round(100 * v, 1) for v in r["top1"]], "head", r["head"], "a4", r["a4/exact"], "a8", r["a8/exact"], "a4gpu", r["a4/gpu"])
