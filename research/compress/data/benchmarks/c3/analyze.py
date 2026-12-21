"""c3 analysis (CPU): A) group-model cost projection from cost_probe.py; B) router oracle curves and a deployable router from
route_score.py. Rebased on ilogs-gpu-v17.6-s4k.

A. Today's cost per committed event = the harness's step_r2 (forward + verify at 2,007 slots x 2 rows) / events committed per
   steady step of the engine profile (moe/step_rate_<set>.json: steady_tokens / steady steps). Group model per event, in units of
   today's: pooled  g/B + l with g = fwd_r1 / 2,007 (one heavy row per slot per group, no head);
           stale   fwd_rB / (2,007 B) + l (the heavy update ingests the group's B decoded rows);
           l = local step (layers + rank-256 head over P packed rows + decode) / 2,007.
   Projected unzip min/GB = (load + capture + CPU) + (steady + drain) x cost, from gb_estimate of the v17.6 64 MB rate runs
   (PairLogs job 2675354 base, enwik8 job 2675173), i.e. today's non-GPU time held fixed and the drain scaled like the steady part.
B. Per segment and option: extra bits = bits(option) - bits(pair), time saved = rows(pair) c(pair) - rows(option) c(option),
   c = the option's step_r2 per row (layer drops: pair's step_r2 minus the measured per-layer savings). Ratio loss = (extra + flag
   bits) / LLM bits of the pair model on the same segments (copies and headers left out: conservative). The oracle takes options in
   order of extra bits per ms saved (lower convex hull per segment, so the multi-option oracle is exact for a convex budget). Saved
   share = saved / pair's decode time of those segments; the unzip wall share multiplies by (steady + drain) / unzip per GB.
   Router: ridge regression of extra bits per row on CPU features of the segment (unigram entropy, distinct share, repeated 4-gram
   share, marker share, pair share) and the first 64 positions' bits under both models; fit on TRAIN segments of all sets, threshold
   per set chosen on TRAIN to meet the budget, evaluated on TEST.
Writes data/benchmarks/results/c3/group_cost.json and route_oracle.json.
Run: .venv/bin/python data/benchmarks/c3/analyze.py"""
import json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).absolute().parents[3]
sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
RES = ROOT / "data/benchmarks/results"
C3 = RES / "c3"
RT = Path("/data20/chandan.singh/runs/c3/route")
SETS = ("pairlogs", "enwik8", "agent")
GBJOB = dict(pairlogs=("rate_pairlogs", "2675354", "gb48/128/marker/gains [base]"), enwik8=("rate_enwik8", "2675173", "gb48/128/marker/gains"))
S = 2007


def gb_parts():
    import long_bench_table as L
    R = [json.loads(l) for l in open(RES / "v15_gb/bench.jsonl")]
    out = {}
    for k, (s, job, arm) in GBJOB.items():
        r = next(r for r in R if r["set"] == s and r["job"] == job and r["arm"] == arm and r.get("version") == "ilogs-gpu-v17.6-s4k")
        z, u, p = L.gb_estimate(r)
        gpu = p["unzip_steady"] + p["drain"]
        out[k] = dict(unzip_min=u / 60, zip_min=z / 60, gpu_min=gpu / 60, other_min=(u - gpu) / 60, ratio=r["ratio"])
    return out


def part_a(gb):
    c = json.load(open(C3 / "cost/pair.json"))
    res = dict(probe=c["job"], slots=S, P=c["P"], gb=gb, sets={})
    for k in ("pairlogs", "enwik8"):
        sr = json.load(open(RES / f"moe/step_rate_{k}.json"))
        st = sr["stats"]
        steps = st["unzip_steps"] - st["drain_steps"]
        ev_step = st["steady_tokens"] / steps
        T = c["step_r2_ms"] / ev_step  # ms per committed event, harness units
        d = dict(events_per_step=round(ev_step, 1), prof_step_ms=sr["prof_gpu_ms_per_step"], wall_step_ms=sr["steady_ms_per_step_wall"],
                 harness_step_r2_ms=c["step_r2_ms"], calib=round(c["step_r2_ms"] / sr["prof_gpu_ms_per_step"], 3),
                 today_ms_per_1k=round(1000 * T, 3), today_wall_ms_per_1k=round(1000 * sr["steady_ms_per_step_wall"] / ev_step, 3))
        g = c["fwd_r1_ms"] / S
        d["g_ms_per_1k"] = round(1000 * g, 3)
        d["g_units"] = round(g / T, 3)
        loc = {}
        for w in (256, 512):
            for L in (1, 2):
                l = c[f"local_w{w}_L{L}_step_ms"] / S
                row = dict(l_ms_per_1k=round(1000 * l, 3), l_units=round(l / T, 3))
                for B in (8, 16):
                    pooled = g / B / T + l / T
                    stale = c[f"fwd_r{B}_ms"] / (S * B) / T + l / T if isinstance(c.get(f"fwd_r{B}_ms"), float) else None
                    row[f"B{B}_pooled_units"] = round(pooled, 3)
                    row[f"B{B}_stale_units"] = round(stale, 3) if stale else None
                    row[f"B{B}_pooled_unzip_min"] = round(gb[k]["other_min"] + gb[k]["gpu_min"] * pooled, 2)
                    row[f"B{B}_stale_unzip_min"] = round(gb[k]["other_min"] + gb[k]["gpu_min"] * stale, 2) if stale else None
                    row[f"B{B}_go"] = pooled <= 0.2
                loc[f"w{w}_L{L}"] = row
        d["local"] = loc
        d["host_gap_ms_per_step"] = round(sr["steady_ms_per_step_wall"] - sr["prof_gpu_ms_per_step"], 2)
        d["host_gap_units_if_per_local_step"] = round((sr["steady_ms_per_step_wall"] - sr["prof_gpu_ms_per_step"]) / S / (sr["steady_ms_per_step_wall"] / ev_step), 3)
        res["sets"][k] = d
    res["kernels"] = {k: c[k] for k in c if k.startswith(("head", "decode", "local_", "fwd_", "step_"))}
    return res


def costs():
    """step_r2 ms of every option (per 4,014 rows)."""
    out = {}
    for f in (C3 / "cost").glob("*.json"):
        if "_s1003" not in f.stem:
            out[f.stem] = json.load(open(f))["step_r2_ms"]
    pc = json.load(open(C3 / "cost/pair.json"))
    # models whose caches do not fit 2,007 slots (v21l12: two global layers): their 1,003-slot cost relative to pair's at 1,003
    p1 = C3 / "cost/pair_s1003.json"
    for f in (C3 / "cost").glob("*_s1003.json"):
        n = f.stem[:-6]
        if n != "pair" and n not in out and p1.exists():
            out[n] = pc["step_r2_ms"] * json.load(open(f))["step_r2_ms"] / json.load(open(p1))["step_r2_ms"]
    meta = json.loads((RT / "meta.json").read_text())
    if "drop_scan" in meta:
        sav = {i: pc["step_r2_ms"] - pc[f"drop_layer_{i}_step_r2_ms"] for i in range(pc["layers"])}
        o = meta["drop_scan"]["order"]
        for n in (1, 2):
            out[f"pair_d{n}"] = pc["step_r2_ms"] - sum(sav[int(i)] for i in o[:n])
        out["_layer_saving_ms"] = {str(i): round(v, 3) for i, v in sav.items()}
    return out


def feats(ids, rows_ref, b_ref, b_opt):
    from ilogs_research.finetune.splice import MARKER
    F = []
    for k, t in enumerate(ids):
        _, cnt = np.unique(t, return_counts=True)
        p = cnt / cnt.sum()
        g4 = t[:-3] * 1 + t[1:-2] * 1_000_003 + t[2:-1] * 7_919 + t[3:] * 104_729
        _, first = np.unique(g4, return_index=True)
        rep = 1 - len(first) / len(g4)
        f64r, f64o = np.nanmean(b_ref[k, :64]), np.nanmean(b_opt[k, :64])
        F.append([-(p * np.log2(p)).sum(), len(cnt) / len(t), rep, (t == MARKER).mean(), 1 - rows_ref[k] / len(t), f64r, f64o, f64o - f64r])
    F = np.nan_to_num(np.array(F))
    return F


def hull_steps(ext, sav):
    """per segment, options (extra, saved) -> increments along its lower convex hull: list of (seg, d_extra, d_saved, opt)"""
    steps = []
    for s in range(ext.shape[0]):
        pts = [(0.0, 0.0, -1)] + [(float(ext[s, j]), float(sav[s, j]), j) for j in range(ext.shape[1]) if sav[s, j] > 0]
        cur = pts[0]
        while True:
            cand = [(p[0] - cur[0]) / (p[1] - cur[1]) for p in pts if p[1] > cur[1]]
            if not cand:
                break
            best = min((p for p in pts if p[1] > cur[1]), key=lambda p: ((p[0] - cur[0]) / (p[1] - cur[1]), -p[1]))
            steps.append((s, best[0] - cur[0], best[1] - cur[1], best[2]))
            cur = best
    return steps


def oracle(ext, sav, ref_bits, ref_time, flag_bits, budgets=(1, 3, 5)):
    steps = sorted(hull_steps(ext, sav), key=lambda x: x[1] / x[2])
    nseg = ext.shape[0]
    fl = flag_bits * nseg
    e, sv, curve, out = fl, 0.0, [], {}
    for st in steps:
        e += st[1]; sv += st[2]
        curve.append((100 * e / ref_bits, 100 * sv / ref_time))
    curve = np.array(curve) if curve else np.zeros((0, 2))
    for b in budgets:
        ok = curve[curve[:, 0] <= b] if len(curve) else curve
        out[f"{b}%"] = round(float(ok[:, 1].max()), 2) if len(ok) else 0.0
    out["loss_at_0_pct"] = round(100 * fl / ref_bits, 4)
    return out, curve


def part_b(gb):
    meta = json.loads((RT / "meta.json").read_text())
    cost = costs()
    have = [c for c in meta.get("configs", {}) if all((RT / c / f"{n}.npz").exists() for n in SETS)]
    res = dict(costs={k: (round(v, 3) if isinstance(v, float) else v) for k, v in cost.items()}, configs={c: meta["configs"][c] for c in have},
               drop_scan=meta.get("drop_scan"), sets={})
    cref = cost["pair"] / (2 * S)
    opts = [c for c in have if c != "pair" and c in cost]
    res["cost_rel"] = {c: round(cost[c] / cost["pair"], 4) for c in opts}
    for n in SETS:
        ids = np.load(RT / f"segments_{n}.npz")["ids"]
        ns = len(ids); te = np.arange(ns) < ns // 2
        L = {c: np.load(RT / c / f"{n}.npz") for c in have}
        bits = {c: np.nansum(L[c]["bits"], 1) for c in have}
        rows = {c: L[c]["rows"] for c in have}
        rb, rr = bits["pair"], rows["pair"]
        tref = rr * cref
        d = dict(segments=int(ns), test=int(te.sum()), pair_bits_per_seg=round(float(rb.mean()), 1), pair_rows_per_seg=round(float(rr.mean()), 1),
                 options={})
        wall = gb.get(n, gb["pairlogs"])
        wshare = wall["gpu_min"] / wall["unzip_min"]
        d["gpu_share_of_unzip"] = round(wshare, 3)
        for c in have:
            if c == "pair":
                continue
            o = dict(extra_bits_pct_all=round(100 * (bits[c].sum() / rb.sum() - 1), 2), rows_rel=round(float(rows[c].sum() / rr.sum()), 4),
                     better_segments=int((bits[c] < rb).sum()))
            if c in cost:
                tc = rows[c] * cost[c] / (2 * S)
                o["time_rel_all"] = round(float(tc.sum() / tref.sum()), 4)
                ext, sav = (bits[c] - rb)[te, None], (tref - tc)[te, None]
                o["oracle_test"], _ = oracle(ext, sav, rb[te].sum(), tref[te].sum(), 1)
                o["oracle_test_wall"] = {k: round(v * wshare, 2) for k, v in o["oracle_test"].items() if k.endswith("%")}
                # deployable router
                ext_all = bits[c] - rb
                Fe = feats(ids, rr, L["pair"]["bits"], L[c]["bits"])
                o["_F"] = Fe; o["_y"] = ext_all / rr; o["_sav"] = tref - tc; o["_ext"] = ext_all
            d["options"][c] = o
        # multi-option oracle (2-bit flag) over the options with a cost
        mo = [c for c in opts if c.startswith("pair")]
        if mo:
            ext = np.stack([(bits[c] - rb)[te] for c in mo], 1)
            sav = np.stack([(tref - rows[c] * cost[c] / (2 * S))[te] for c in mo], 1)
            m, curve = oracle(ext, sav, rb[te].sum(), tref[te].sum(), 2)
            d["multi"] = dict(options=mo, oracle_test=m, oracle_test_wall={k: round(v * wshare, 2) for k, v in m.items() if k.endswith("%")},
                              curve=[[round(a, 3), round(b, 3)] for a, b in curve[::max(1, len(curve) // 60)]])
        d["_te"] = te; d["_rb"] = rb; d["_tref"] = tref
        res["sets"][n] = d
    # router: one ridge per option, fit on TRAIN of all sets; per-set threshold from TRAIN, evaluated on TEST
    for c in opts:
        X, Y = [], []
        for n in SETS:
            o = res["sets"][n]["options"].get(c)
            if o is None or "_F" not in o:
                continue
            tr = ~res["sets"][n]["_te"]
            X.append(o["_F"][tr]); Y.append(o["_y"][tr])
        if not X:
            continue
        X, Y = np.concatenate(X), np.concatenate(Y)
        mu, sd = X.mean(0), X.std(0) + 1e-9
        Xa = np.c_[(X - mu) / sd, np.ones(len(X))]
        w = np.linalg.solve(Xa.T @ Xa + 1.0 * np.eye(Xa.shape[1]), Xa.T @ Y)
        for n in SETS:
            d = res["sets"][n]; o = d["options"].get(c)
            if o is None or "_F" not in o:
                continue
            te = d["_te"]
            pred = np.c_[(o["_F"] - mu) / sd, np.ones(len(o["_F"]))] @ w
            r2 = 1 - ((pred[te] - o["_y"][te]) ** 2).sum() / ((o["_y"][te] - o["_y"][te].mean()) ** 2).sum()
            out = dict(test_r2=round(float(r2), 3))
            for b in (1, 3, 5):
                tr = ~te
                best = None
                for tau in np.unique(pred[tr]):
                    sel = tr & (pred <= tau)
                    loss = 100 * (o["_ext"][sel].sum() + tr.sum()) / d["_rb"][tr].sum()
                    if loss <= b:
                        best = tau
                if best is None:
                    out[f"{b}%"] = dict(saved_pct=0.0, loss_pct=round(100 * te.sum() / d["_rb"][te].sum(), 3), routed_pct=0.0)
                    continue
                sel = te & (pred <= best)
                out[f"{b}%"] = dict(saved_pct=round(100 * float(o["_sav"][sel].sum() / d["_tref"][te].sum()), 2),
                                    saved_wall_pct=round(100 * float(o["_sav"][sel].sum() / d["_tref"][te].sum()) * d["gpu_share_of_unzip"], 2),
                                    loss_pct=round(100 * float((o["_ext"][sel].sum() + te.sum()) / d["_rb"][te].sum()), 3),
                                    routed_pct=round(100 * float(sel.sum() / te.sum()), 1))
            o["router_test"] = out
    for n in SETS:
        d = res["sets"][n]
        for k in ("_te", "_rb", "_tref"):
            d.pop(k)
        for o in d["options"].values():
            for k in ("_F", "_y", "_sav", "_ext"):
                o.pop(k, None)
    return res


def main():
    gb = gb_parts()
    if (C3 / "cost/pair.json").exists():
        a = part_a(gb)
        (C3 / "group_cost.json").write_text(json.dumps(a, indent=1) + "\n")
        print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "local"} for k, v in a["sets"].items()}, indent=1))
        for k, v in a["sets"].items():
            for lk, lv in v["local"].items():
                print(k, lk, lv)
    if (RT / "meta.json").exists() and (C3 / "cost/pair.json").exists():
        b = part_b(gb)
        (C3 / "route_oracle.json").write_text(json.dumps(b, indent=1, default=float) + "\n")
        print(json.dumps({"cost_rel": b["cost_rel"], "drop": (b["drop_scan"] or {}).get("order")}, indent=1))
        for n, d in b["sets"].items():
            for c, o in d["options"].items():
                print(n, c, {k: o.get(k) for k in ("extra_bits_pct_all", "time_rel_all", "oracle_test", "oracle_test_wall")})
                if "router_test" in o:
                    print("   router", o["router_test"])
            if "multi" in d:
                print(n, "multi", d["multi"]["oracle_test"], d["multi"]["oracle_test_wall"])


if __name__ == "__main__":
    main()
