"""il02-kvw3 (2026-12-12): unhealed cost of the next per-KV-head window cuts on kvw16_B (v19), 16K events, 1 GPU.
  A  layers 3 and 10: 6 of 8 KV heads at 245 (+4 sinks) instead of 4. Which 2 of the current 4 full heads to keep: every pair
     of the 4 shortened (6 per layer, the other layer as v19) scored on train-split fitting units (scan_probe.fit_units, 9 x
     16,384 events); the cheapest pair to shorten per layer is chosen, then scored on the held-out subset.
  B  (ilogs-main revision) layer 10's long window 1024 -> 512, its 4 short heads (0-3) kept at 245, everything else as v19.
Held-out subset and % = scan_probe.subset / rel (4 segments x 16,384 events per set; fig2a = 3/4 pairlogs + 1/4 enwik8, geometric).
Writes data/benchmarks/results/fk/kvw3_probe.json. Run: sbatch slurm_scripts/il02_kvw3_probe.sbatch"""
import argparse, itertools, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "data/benchmarks")]
import scan_probe as SP
import quality_diag as QD
from ilogs_research.finetune import qwen3 as Q

OUT = ROOT / "data/benchmarks/results/fk/kvw3_probe.json"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="/data20/chandan.singh/runs/lp03_ft/kvw16_B/merged")
    p.add_argument("--seg", type=int, default=16384); p.add_argument("--nseg", type=int, default=4)
    p.add_argument("--fit-units", type=int, default=9)
    a = p.parse_args()
    t0 = time.time()
    model, tok, pd, spec, cfg, sub = SP.setup(a)
    eos = tok.eos_token_id
    base_hw = [list(e) for e in cfg["ilogs_head_windows"]]
    fit = {"fit": SP.fit_units(pd, a.fit_units, a.seg, eos)}
    old_win = [l.win for l in model.layers]

    def with_cfg(extra_hw=(), layer_windows=None, data=sub):
        Q.set_layer_windows(model, layer_windows or {})
        Q.set_head_windows(model, base_hw + [list(e) for e in extra_hw])
        b, _ = SP.score(model, data, eos)
        for l, w in zip(model.layers, old_win):
            l.win = w
        Q.set_head_windows(model, base_hw)
        return b

    res = dict(model=a.model, seg=a.seg, nseg=a.nseg, fit_units=len(fit["fit"]), head_windows_v19=base_hw)
    res["base"] = with_cfg(); res["fit_base"] = with_cfg(data=fit)["fit"]
    print("base", {k: round(v) for k, v in res["base"].items()}, flush=True)
    full = {3: [h for h in range(8) if [3, h, 245, 4] not in base_hw], 10: [h for h in range(8) if [10, h, 245, 4] not in base_hw]}
    res["full_v19"] = full
    res["pairs"], choice = {}, {}
    for L, heads in full.items():
        costs = {}
        for pr in itertools.combinations(heads, 2):
            b = with_cfg([[L, h, 245, 4] for h in pr], data=fit)["fit"]
            costs[",".join(map(str, pr))] = round(100 * (b / res["fit_base"] - 1), 3)
            print("fit", L, pr, costs[",".join(map(str, pr))], flush=True)
        res["pairs"][str(L)] = costs
        best = min(costs, key=costs.get)
        choice[L] = [int(h) for h in best.split(",")]
    keep = {L: [h for h in full[L] if h not in choice[L]] for L in full}
    res.update(short_add=choice, keep=keep)
    print("A: shorten", choice, "keep", keep, flush=True)
    arms = {"A": dict(extra_hw=[[L, h, 245, 4] for L in choice for h in choice[L]]),
            "A_l3": dict(extra_hw=[[3, h, 245, 4] for h in choice[3]]),
            "A_l10": dict(extra_hw=[[10, h, 245, 4] for h in choice[10]]),
            "B": dict(layer_windows={10: 512})}
    res["arms"] = {}
    for k, kw in arms.items():
        b = with_cfg(**kw)
        res["arms"][k] = dict(bits=b, pct=SP.rel(b, res["base"]), **{x: y for x, y in kw.items() if x != "layer_windows"},
                              layer_windows={str(x): y for x, y in kw.get("layer_windows", {}).items()})
        print(k, res["arms"][k]["pct"], flush=True)
    res["wall_s"] = round(time.time() - t0)
    OUT.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
