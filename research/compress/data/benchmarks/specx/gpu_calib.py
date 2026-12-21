"""specx, for ilogs-main's in-graph gating: calibration of today's GPU n-gram chain and the best global row budget.

Policy (research/compress/ilogs_research/specx/sim.run_budget): every live slot gets its row (+ the marker row after a hole) and K = kf x live extra
rows go to the (slot, depth) drafts of the GPU chain (most recent occurrence, orders 32/16/8/4/2/1, <= 7 drafts: one
8-row tile) with the highest cumulative P(accept) = product of table[order, run, cnt, depth] (each P(draft j accepted |
drafts < j accepted)). Features: order (matched), depth, run (the slot's previous step verified >= 1 draft and accepted
all; 0 after admission), cnt (earlier occurrences of the matched window: 1, 2, 3+; needs an occurrence count in the drafter).
Tables: pass 1 learns counts under today's spec 3 (fixed D = 3), pass 2 relearns under the budget policy (kf 2) with the
pass-1 table (the run flag depends on the policy); the pass-2 counts are the published table (per set and pooled).
Feature variants: od (order, depth), odr (+ run), odrc (+ run + cnt); a variant pools the counts over the features it drops.
Model time per step: a + b x live + c x rows (verify_cost.json fit, r <= 8), so tok/s covers the drain too.
Writes data/benchmarks/results/specx/gpu_chain_calib.json. Run: .venv/bin/python -P data/benchmarks/specx/gpu_calib.py
"""
import json, os, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data/benchmarks/specx"))
from ilogs_research.specx import sim  # noqa: E402
import throughput as TP  # noqa: E402

SETS = ["agent", "syslog", "enwik8", "pairlogs"]
KFS = [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0]
FIT = TP.fit()
_D = {}


def data(name):
    if name not in _D:
        tok, holes, nexth, offs, _ = sim.load(name)
        _D[name] = (tok, holes, nexth, offs, sim.keys_all(tok, offs, sim.GPU_ORDERS))
    return _D[name]


def run(name, kf, fixed_d, table, learn=False):
    tok, holes, nexth, offs, K = data(name)
    tt, ss, rows, steps, ms, h, t = sim.run_budget(tok, holes, nexth, offs, K, sim.GPU_ORDERS, float(kf), int(fixed_d), table, bool(learn),
                                                   True, True, 776, FIT["a"], FIT["b"], FIT["c"])
    return dict(tokens_per_slot_step=round(tt / ss, 4), rows_per_slot_step=round(rows / ss, 4), steps=int(steps), model_s=round(ms / 1000, 2),
                tok_s=round(tt / ms * 1000)), h, t


def table_of(h, t, variant):
    """P table [O, 2, 3, 7] from counts, pooled over the features the variant drops; prior 1 hit in 2 trials."""
    h, t = h.copy(), t.copy()
    if "c" not in variant[3:]:
        h[:] = h.sum(2, keepdims=True); t[:] = t.sum(2, keepdims=True)
    if "r" not in variant[2:]:
        h[:] = h.sum(1, keepdims=True); t[:] = t.sum(1, keepdims=True)
    return (h + 1) / (t + 2)


def learn(name):
    r1, h1, t1 = run(name, 0, 3, np.full((6, 2, 3, 7), 0.5), learn=True)
    r2, h2, t2 = run(name, 2.0, -1, table_of(h1, t1, "odrc"), learn=True)
    return name, h2, t2


def evaluate(job):
    name, tag, variant, table, kf, fixed = job
    r, _, _ = run(name, kf, fixed, table)
    r.update(set=name, table=tag, variant=variant, kf=kf, fixed_d=fixed)
    return r


def main():
    out = dict(doc=__doc__, fit=FIT, orders=sim.GPU_ORDERS.tolist(), dims=["order", "run", "cnt (1,2,3+)", "depth 1..7"], sets={})
    with Pool(len(SETS)) as p:
        L = p.map(learn, SETS)
    H = {n: (h, t) for n, h, t in L}
    hp = sum(h for h, _ in H.values()); tp = sum(t for _, t in H.values())
    jobs = []
    for n in SETS:
        jobs += [(n, "today", "-", np.full((6, 2, 3, 7), 0.5), 0, d) for d in (1, 2, 3)]
        for v in ("od", "odr", "odrc"):
            for tag, (h, t) in (("own", H[n]), ("pooled", (hp, tp))):
                tb = table_of(h, t, v)
                jobs += [(n, tag, v, tb, kf, -1) for kf in KFS]
    t0 = time.time()
    with Pool(int(os.environ.get("SPECX_PROCS", 32))) as p:
        res = p.map(evaluate, jobs)
    for n in SETS:
        R = [r for r in res if r["set"] == n]
        base = [r for r in R if r["fixed_d"] == 3][0]
        for r in R:
            r["speedup"] = round(r["tok_s"] / base["tok_s"], 4)
        best = {}
        for v in ("od", "odr", "odrc"):
            for tag in ("own", "pooled"):
                c = max((r for r in R if r["variant"] == v and r["table"] == tag), key=lambda r: r["tok_s"])
                best[f"{v} {tag}"] = dict(kf=c["kf"], K_at_776=int(round(c["kf"] * 776)), R_at_776=776, tok_s=c["tok_s"], speedup=c["speedup"],
                                          tokens_per_slot_step=c["tokens_per_slot_step"], rows_per_slot_step=c["rows_per_slot_step"])
        h, t = H[n]
        out["sets"][n] = dict(today=base, best=best, runs=R, hits=h.tolist(), trials=t.tolist(),
                              p=((h + 1) / (t + 2)).round(4).tolist())
        print(n, "today", base["tok_s"], json.dumps(best), flush=True)
    out["pooled"] = dict(hits=hp.tolist(), trials=tp.tolist(), p=((hp + 1) / (tp + 2)).round(4).tolist(),
                         p_od=table_of(hp, tp, "od")[:, 0, 0].round(4).tolist(), p_odr=table_of(hp, tp, "odr")[:, :, 0].round(4).tolist())
    out["eval_s"] = round(time.time() - t0, 1)
    json.dump(out, open(ROOT / "data/benchmarks/results/specx/gpu_chain_calib.json", "w"), indent=1)


if __name__ == "__main__":
    main()
