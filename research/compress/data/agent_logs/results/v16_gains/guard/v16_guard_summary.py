"""Summary of v16_guard_eval.py chunk results -> summary.json + summary.txt (table per chunk, switch-off rate, net gain, cost).
python v16_guard_summary.py   (reads ./chunks/*.json next to this file)"""
import glob, json, os  # noqa: E401

D = os.path.dirname(os.path.abspath(__file__))
LR = ("0.002", "0.004")
rows = []
for p in sorted(glob.glob(f"{D}/chunks/*.json")):
    r = json.load(open(p))
    u, L = r["untuned"], r["lrs"]
    row = dict(chunk=r["chunk"], MB=round(r["bytes"] / 2**20, 2), sources=len(r["sources"]), split=r["split"],
               slice_MB=round(r["slice"]["bytes"] / 2**20, 2), tune_MB=round(r["tune"]["bytes"] / 2**20, 2), test_MB=round(r["test"]["bytes"] / 2**20, 2),
               test_bytes=r["test"]["bytes"])
    for lr in LR:
        s, t = L[lr]["slice_pct"], L[lr]["test_pct"]
        row[f"slice_{lr}"], row[f"test_{lr}"] = s, t
        row[f"on_{lr}"] = s < 0
        row[f"correct_{lr}"] = (s < 0) == (t < 0)
        row[f"guarded_{lr}"] = t if s < 0 else 0.0
    pick = min(LR, key=lambda lr: L[lr]["slice_pct"])
    best = min(LR, key=lambda lr: L[lr]["test_pct"])
    on = L[pick]["slice_pct"] < 0
    row.update(pick_lr=pick if on else "off", best_test_lr=best if L[best]["test_pct"] < 0 else "off",
               pick_matches=(pick if on else "off") == (best if L[best]["test_pct"] < 0 else "off"),
               guarded_pick=L[pick]["test_pct"] if on else 0.0, oracle=min(0.0, L[best]["test_pct"]))
    # cost: slice forwards = untuned + each tuned lr (loaded model), vs tuning seconds
    row["slice_s_untuned"] = u["slice_seconds"]
    row["slice_s"] = {lr: L[lr]["slice_seconds"] for lr in LR}
    row["tune_s"] = {lr: L[lr]["tune_seconds"] for lr in LR}
    row["load_s"] = [u["load_seconds"]] + [L[lr]["load_seconds"] for lr in LR]
    row["test_s_per_MB"] = round(u["test_seconds"] / (r["test"]["bytes"] / 2**20), 2)
    rows.append(row)


def mean(xs):
    return round(sum(xs) / len(xs), 3) if xs else None


def wmean(key, rs):
    w = sum(r["test_bytes"] for r in rs)
    return round(sum(r[key] * r["test_bytes"] for r in rs) / w, 3)


S = dict(chunks=len(rows))
for lr in LR:
    S[lr] = dict(switch_off=sum(not r[f"on_{lr}"] for r in rows), correct=sum(r[f"correct_{lr}"] for r in rows),
                 test_worse=sum(r[f"test_{lr}"] >= 0 for r in rows),
                 false_off=sum((not r[f"on_{lr}"]) and r[f"test_{lr}"] < 0 for r in rows),
                 false_on=sum(r[f"on_{lr}"] and r[f"test_{lr}"] >= 0 for r in rows),
                 mean_no_guard=mean([r[f"test_{lr}"] for r in rows]), mean_guard=mean([r[f"guarded_{lr}"] for r in rows]),
                 wmean_no_guard=wmean(f"test_{lr}", rows), wmean_guard=wmean(f"guarded_{lr}", rows))
S["lr_pick"] = dict(off=sum(r["pick_lr"] == "off" for r in rows), matches_test_best=sum(r["pick_matches"] for r in rows),
                    mean=mean([r["guarded_pick"] for r in rows]), wmean=wmean("guarded_pick", rows),
                    oracle_mean=mean([r["oracle"] for r in rows]), oracle_wmean=wmean("oracle", rows))
sl_u = sum(r["slice_s_untuned"] for r in rows)
sl_t = {lr: sum(r["slice_s"][lr] for r in rows) for lr in LR}
tu = {lr: sum(r["tune_s"][lr] for r in rows) for lr in LR}
slMB = sum(r["slice_MB"] for r in rows)
S["cost"] = dict(slice_MB_total=round(slMB, 2), slice_seconds_untuned=round(sl_u, 1), slice_seconds_tuned={k: round(v, 1) for k, v in sl_t.items()},
                 slice_s_per_MB=round((sl_u + sum(sl_t.values())) / (3 * slMB), 2), tune_seconds={k: round(v, 1) for k, v in tu.items()},
                 guard_extra_over_tune_pct=round(100 * (sl_u + sl_t["0.004"]) / tu["0.004"], 1),
                 lr_variant_extra_over_single_tune_pct=round(100 * (sl_u + sum(sl_t.values()) + tu["0.002"]) / tu["0.004"], 1),
                 model_load_seconds_mean=round(mean([x for r in rows for x in r["load_s"]]), 2))
json.dump(dict(rows=rows, summary=S), open(f"{D}/summary.json", "w"), indent=1)

h = (f"{'chunk':30s} {'MB':>6s} {'src':>3s} {'split':5s} {'sl/tu/te MB':>16s} | {'slice2':>7s} {'test2':>7s} g2 ok | {'slice4':>7s} {'test4':>7s} g4 ok | pick  best")
out = [h, "-" * len(h)]
f = lambda b: "on " if b else "OFF"  # noqa: E731
for r in rows:
    out.append(f"{r['chunk']:30s} {r['MB']:6.2f} {r['sources']:3d} {r['split']:5s} {r['slice_MB']:4.2f}/{r['tune_MB']:5.2f}/{r['test_MB']:5.2f} | "
               f"{r['slice_0.002']:+7.2f} {r['test_0.002']:+7.2f} {f(r['on_0.002'])} {'y' if r['correct_0.002'] else 'N'}  | "
               f"{r['slice_0.004']:+7.2f} {r['test_0.004']:+7.2f} {f(r['on_0.004'])} {'y' if r['correct_0.004'] else 'N'}  | {r['pick_lr']:5s} {r['best_test_lr']}")
out.append(json.dumps(S, indent=1))
open(f"{D}/summary.txt", "w").write("\n".join(out) + "\n")
print("\n".join(out))
