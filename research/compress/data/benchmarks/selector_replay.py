"""Selector ceiling (report 01c, Sec. 4.2 first screen): replay the gated unzip step's logged candidates offline (CPU).

Input: the .npz files of research/compress/ilogs_research/sel_log.py (ILOGS_SEL_LOG=<dir>, one per set) and the cost-curve jobs' bench rows
(data/benchmarks/results/v15_gb/bench.jsonl: steady ms per step at gate_k 0.5 / 1.0 / 1.5 / 2.0, same version).
Per logged steady step (R slot rows, K extra rows) and policy: drafts accepted per live slot-step, rows per step, and the
projected steady events/s change, (1 + a_p) / (1 + a_0) * t(R + K_0) / t(R + K_p) - 1, with t(rows) the measured steady
ms per step at gate_k 1.0 / 1.5 / 2.0, fit linearly in rows (below 1.0 extrapolated: the marker floor K >= R makes
gate_k 0.5 run as 1.0). One-step replay: a policy's different choices do not feed back into later steps.

Policies (each slot's next event always costs its row; a marker row is forced as in the gate):
  current      the logged integer scores, top-K (must reproduce the logged d and acc)
  current_k*   (k < 1: below the engine's marker floor K >= R, a projection only; steady_gain_pct_flat075 assumes no
               step saving below k = 0.75) the same scores at another budget (checked against the cost-curve jobs' measured accepts: replay_vs_measured)
  oracle_alloc the gate's chain per slot, rows given only where they are accepted (allocation ceiling)
  oracle_avail best of the available chains per slot (GPU n-gram chain, CPU chain), rows where accepted (the ceiling)
  oracle_chain the better chain per slot (truth-chosen), scored and allocated by the gate's calibrated scores
  oracle_mixed per depth any available source token (chains spliced), rows where accepted
  oracle_avail_minrows  oracle_avail verifying only the rows it accepts (fewer rows than the budget: a cheaper step)
  *_x1.5       the same oracle with a +50% row budget
  tab_*        non-oracle: cumulative survival P from a lookup table of cheap features, fit on the other half of the logged
               chunks (2-fold by chunk); chain per slot = the larger expected accepts; top-K over the table scores.
               recal: (source, depth, score bin); agree: + both chains agree through this depth; full: + n-gram order,
               this slot's recent depth-1 hit rate of each source (previous steps of the logged chunk).

Run: .venv/bin/python data/benchmarks/selector_replay.py DIR [--cost-job JOBID] -> data/benchmarks/results/selector/<set>.json"""
import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/benchmarks/results/selector"


def prefix_len(chain, truth, cap):
    m = (chain == truth) & (truth >= 0)
    return np.minimum(np.cumprod(m, -1).sum(-1), cap)


def topk_counts(score, K):
    """score [R, D] (-inf = not offered): number of the top-K entries per row (ties by flat order, as any top-K)."""
    f = score.reshape(-1)
    K = min(K, int(np.isfinite(f).sum()))
    if K <= 0:
        return np.zeros(score.shape[0], np.int64)
    idx = np.argpartition(-f, K - 1)[:K]
    return np.bincount(idx // score.shape[1], minlength=score.shape[0])


def load(fn):
    z = np.load(fn)
    return {k: z[k] for k in z.files}


def features(z):
    """Per step, row, chain (0 GPU, 1 CPU), depth: score, agreement, availability; per row: order, recent hit rates."""
    T, R, Dm = z["full"].shape
    start = int(z["start"])
    truth = z["truth"][..., :Dm].astype(np.int64)
    G = z["gfull"].astype(np.int64)
    C = z["ctk"].astype(np.int64)
    cp = z["cp"]  # [T, orders, Dm]
    ordb = z["ordb"].astype(np.int64)
    pg = cp[np.arange(T)[:, None], ordb]  # [T, R, Dm]
    pg = np.where((ordb[..., None] > 0) & (G != start), pg, 0.0)
    csv = np.where(C >= 0, z["csc"], 0.0)
    pc = np.minimum.accumulate(csv, -1)
    chains = np.stack([G, np.where(C >= 0, C, -7)], 2)  # [T, R, 2, Dm]
    score = np.stack([pg, pc], 2)
    agree = np.cumprod(chains[:, :, 0] == chains[:, :, 1], -1).astype(bool)  # [T, R, Dm]: chains equal through depth j
    # recent depth-1 hit rate of each source on this slot (previous steps of the same logged chunk, same stream)
    step, s = z["step"], z["s"]
    hit = (chains[..., 0] == truth[:, :, None, 0]) & (truth[:, :, None, 0] >= 0)  # [T, R, 2]
    rec = np.full((T, R, 2), -1.0)
    ema = np.zeros((R, 2)); n = np.zeros(R)
    for t in range(T):
        if t == 0 or step[t] != step[t - 1] + 1:
            ema[:] = 0; n[:] = 0
        else:
            same = s[t] == s[t - 1]
            ema[~same] = 0; n[~same] = 0
        rec[t] = np.where(n[:, None] > 0, ema, -1.0)
        ema = np.where(n[:, None] > 0, 0.7 * ema + 0.3 * hit[t], hit[t]); n = n + 1
    block = np.cumsum(np.r_[1, np.diff(step) != 1]) - 1
    return dict(truth=truth, chains=chains, score=score, agree=agree, ordb=ordb, rec=rec, block=block)


def bins_of(F, Dm, kind):
    """Integer key per (t, r, chain, depth) for the lookup table of policy `kind`; the coarse key (recal) for shrinkage."""
    T, R = F["ordb"].shape
    src = np.broadcast_to(np.arange(2)[None, None, :, None], (T, R, 2, Dm))
    dep = np.broadcast_to(np.arange(Dm)[None, None, None, :], (T, R, 2, Dm))
    lg = np.log(np.clip(F["score"], 1e-4, 1 - 1e-4) / (1 - np.clip(F["score"], 1e-4, 1 - 1e-4)))
    sb = np.where(F["score"] <= 0, 0, 1 + np.digitize(lg, np.linspace(-6, 8, 15)))  # 0: no score; 1..16
    coarse = (src * Dm + dep) * 17 + sb
    if kind == "recal":
        return coarse, coarse
    ag = np.broadcast_to(F["agree"][:, :, None, :], (T, R, 2, Dm)).astype(np.int64)
    key = coarse * 2 + ag
    if kind == "agree":
        return key, coarse
    ob = np.broadcast_to(np.minimum(F["ordb"], 9)[:, :, None, None], (T, R, 2, Dm))
    rc = F["rec"]  # [T, R, 2]: this source's own and the other source's recent rate
    rb = np.where(rc < 0, 0, 1 + np.digitize(rc, [0.2, 0.5, 0.8]))  # 0 unknown, 1..4
    own = np.take_along_axis(rb, np.broadcast_to(np.arange(2)[None, None], rb.shape), 2)
    oth = rb[:, :, ::-1]
    key = ((key * 10 + ob) * 5 + own[..., None]) * 5 + oth[..., None]
    return key, coarse


def fit_table(key, coarse, y, mask, m=20.0):
    """Shrunk table: P(key) = (hits + m P(coarse)) / (n + m), P(coarse) with a +1/+2 prior."""
    k, c, yy = key[mask], coarse[mask], y[mask].astype(np.float64)
    uk, ik = np.unique(k, return_inverse=True)
    uc, ic = np.unique(c, return_inverse=True)
    pc = (np.bincount(ic, yy, len(uc)) + 1) / (np.bincount(ic, None, len(uc)) + 2)
    first_c = np.zeros(len(uk), np.int64); first_c[ik] = ic
    pk = (np.bincount(ik, yy, len(uk)) + m * pc[first_c]) / (np.bincount(ik, None, len(uk)) + m)
    return (uk, pk), (uc, pc)


def apply_table(tab, key, coarse):
    (uk, pk), (uc, pc) = tab
    out = np.full(key.shape, 0.0)
    i = np.searchsorted(uc, coarse).clip(0, len(uc) - 1); hitc = uc[i] == coarse
    out[hitc] = pc[i[hitc]]
    i = np.searchsorted(uk, key).clip(0, len(uk) - 1); hitk = uk[i] == key
    out[hitk] = pk[i[hitk]]
    return out


def replay(fn):
    z = load(fn)
    T, R, Dm = z["full"].shape
    K = int(z["K"][0])
    F = features(z)
    ok = z["ok"].astype(bool); ok2 = z["ok2"].astype(bool)
    mkl = z["mkl"].astype(np.int64)
    cap = np.minimum(Dm - mkl, np.minimum(z["lim"].astype(np.int64), Dm))  # drafts a slot can verify this step
    cap = np.where(ok, cap, 0)
    truth = F["truth"]
    Lf = prefix_len(z["full"].astype(np.int64), truth, cap)
    Lg = prefix_len(F["chains"][:, :, 0], truth, cap)
    Lc = prefix_len(F["chains"][:, :, 1], truth, cap)
    hitany = ((F["chains"] == truth[:, :, None]) & (truth[:, :, None] >= 0)).any(2)
    Lm = np.minimum(np.cumprod(hitany, -1).sum(-1), cap)
    live = ok.sum(1)  # live slot rows per step
    mk_rows = (mkl * ok).sum(1)
    res, chk = {}, {}

    def put(name, acc, extra):
        res[name] = dict(acc_per_slot=float(acc.sum() / live.sum()), rows_per_slot=float((R + extra) / R),
                         k=float(extra / R), commits_per_slot=float((acc.sum() + (ok2 & ok).sum()) / live.sum()))

    # current gate: the logged integer scores
    sco = z["sco"].astype(np.float64)
    for kk in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0):
        Kx = int(round(kk * R)) if kk != 1.0 else K
        accs, ds = [], []
        for t in range(T):
            s_ = np.where(ok[t][:, None], sco[t], -np.inf)
            d = topk_counts(s_, Kx)
            ds.append(d)
            accs.append(np.minimum(Lf[t], np.clip(d - mkl[t], 0, None)))
        acc = np.stack(accs)
        if kk == 1.0:
            chk = dict(d_match=float((np.stack(ds) == z["d"])[ok].mean()), acc_match=float((acc == z["acc"])[ok].mean()),
                       acc_logged=float(z["acc"][ok].sum() / live.sum()), acc_replay=float(acc[ok].sum() / live.sum()))
            put("current", acc, K)
        else:
            put(f"current_k{kk:g}", acc, Kx)
    for name, L in (("oracle_alloc", Lf), ("oracle_avail", np.maximum(np.maximum(Lg, Lc), Lf)), ("oracle_mixed", np.maximum(Lm, Lf))):
        for mult, sfx in ((1.0, ""), (1.5, "_x1.5")):
            Kx = int(round(mult * K))
            acc_tot = np.minimum(Kx - mk_rows, L.sum(1))  # each accepted draft needs one row; rows go only where accepted
            res[name + sfx] = dict(acc_per_slot=float(acc_tot.sum() / live.sum()), rows_per_slot=float((R + Kx) / R), k=Kx / R,
                                   commits_per_slot=float((acc_tot.sum() + (ok2 & ok).sum()) / live.sum()))
    Lb = np.maximum(np.maximum(Lg, Lc), Lf)  # oracle_avail at the fewest rows: only the accepted drafts and markers are verified
    kmin = float((Lb.sum(1) + mk_rows).mean())
    res["oracle_avail_minrows"] = dict(acc_per_slot=float(Lb.sum() / live.sum()), rows_per_slot=1 + kmin / R, k=kmin / R,
                                       commits_per_slot=float((Lb.sum() + (ok2 & ok).sum()) / live.sum()))
    # oracle chain choice only: per slot the chain with the longer true prefix, scored and allocated by the gate's own scores
    pickc = (Lc > Lg).astype(np.int64)
    scc = np.take_along_axis(F["score"], pickc[:, :, None, None].repeat(Dm, -1), 2)[:, :, 0] - 1e-9 * np.arange(Dm)[None, None]
    scc = np.where(np.arange(Dm)[None, None] < cap[..., None], scc, -np.inf)
    Lpc = np.maximum(Lg, Lc)
    put("oracle_chain", np.stack([np.minimum(Lpc[t], topk_counts(scc[t], K - int(mk_rows[t]))) for t in range(T)]), K)
    # non-oracle lookup-table policies, 2-fold by logged chunk
    y = np.stack([np.arange(Dm)[None, None] < Lg[..., None], np.arange(Dm)[None, None] < Lc[..., None]], 2)  # survive through j
    avail = np.broadcast_to(np.arange(Dm)[None, None, None] < cap[:, :, None, None], y.shape) & ok[:, :, None, None]
    avail = avail & np.stack([np.ones_like(F["agree"]), F["chains"][:, :, 1] != -7], 2)
    fold = F["block"] % 2
    for kind in ("recal", "agree", "full"):
        key, coarse = bins_of(F, Dm, kind)
        est = np.zeros(y.shape)
        for f in (0, 1):
            tr = (fold != f)[:, None, None, None] & avail
            tab = fit_table(key, coarse, y, tr)
            te = fold == f
            est[te] = apply_table(tab, key[te], coarse[te])
        est = np.where(avail, np.minimum.accumulate(np.where(avail, est, 0.0), -1), -np.inf)
        ev = np.where(np.isfinite(est), est, 0).sum(-1)  # expected accepts per chain
        pick = (ev[:, :, 1] > ev[:, :, 0]).astype(np.int64)
        sc = np.take_along_axis(est, pick[:, :, None, None].repeat(Dm, -1), 2)[:, :, 0]
        Lp = np.where(pick == 1, Lc, Lg)
        sc = sc - 1e-9 * np.arange(Dm)[None, None]
        for mult, sfx in ((1.0, ""), (1.5, "_x1.5"), (0.25, "_k0.25"), (0.5, "_k0.5"), (0.75, "_k0.75")):
            Kx = int(round(mult * K))  # below the marker rows: markers first (as the gate's forced score), no drafts
            acc = np.stack([np.minimum(Lp[t], topk_counts(sc[t], max(Kx - int(mk_rows[t]), 0))) for t in range(T)])
            put(f"tab_{kind}{sfx}", acc, Kx)
    src = dict(cpu_avail=float((F["chains"][:, :, 1, 0] != -7)[ok].mean()), usec=float(z["usec"].astype(bool)[ok].mean()),
               L_gpu=float(Lg[ok].mean()), L_cpu=float(Lc[ok].mean()), L_used=float(Lf[ok].mean()),
               L_best=float(np.maximum(Lg, Lc)[ok].mean()), L_mixed=float(Lm[ok].mean()),
               agree_d1=float(F["agree"][..., 0][ok & (F["chains"][:, :, 1, 0] != -7)].mean()),
               marker_rows_per_step=dict(mean=float(mk_rows.mean()), max=int(mk_rows.max()), min=int(mk_rows.min()),
                                         p99=float(np.percentile(mk_rows, 99)), mean_frac_of_R=float(mk_rows.mean() / R)),
               slots_with_any_hit=float((np.maximum(Lg, Lc) > 0)[ok].mean()), sum_L_best_over_K=float(np.maximum(Lg, Lc).sum(1).mean() / K))
    return dict(file=os.path.basename(fn), steps=int(T), chunks=int(F["block"].max() + 1), R=int(R), K=K, Dm=int(Dm),
                live_slot_steps=int(live.sum()), check=chk, sources=src, policies=res)


def cost_curve(job, s):
    rows = [json.loads(l) for l in open(ROOT / "data/benchmarks/results/v15_gb/bench.jsonl")]
    pts = {}
    for r in rows:
        if str(r.get("job")) != str(job) or r.get("set") != s:
            continue
        u = r["unzip_stats"]
        tag = r["arm"].split("[")[-1].rstrip("]")
        k = {"k05": 0.5, "k10": 1.0, "k15": 1.5, "k20": 2.0}.get(tag)
        if k is None:
            continue
        st_steps = u["unzip_steps"] - u["drain_steps"]
        pts[k] = dict(ms_per_step=1000 * u["steady_s"] / st_steps, events_per_s=u["steady_tokens"] / u["steady_s"],
                      acc=u["accepted_per_step"], roundtrip=r["roundtrip"], sha=r["sha"], ratio=r["ratio"])
    return pts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dir"); p.add_argument("--cost-job"); p.add_argument("--tag", default="log")
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for fn in sorted(glob.glob(os.path.join(a.dir, f"*_{a.tag}_*.npz"))):
        s = os.path.basename(fn).split(f"_{a.tag}_")[0]
        r = replay(fn)
        r["set"] = s
        if a.cost_job:
            pts = cost_curve(a.cost_job, s)
            r["cost"] = dict(job=a.cost_job, points={str(k): v for k, v in sorted(pts.items())})
            # with splice markers the gate floors K at R (engine_coder._graph_gate), so gate_k < 1 runs as 1: fit k >= 1 only
            fitk = [k for k in sorted(pts) if k >= 1.0]
            if len(fitk) >= 2:
                ks = np.array(fitk); ms = np.array([pts[k]["ms_per_step"] for k in ks])
                b, c0 = np.polyfit(ks, ms, 1)  # ms per step = c0 + b k (k = extra rows per slot)
                r["cost"]["fit_ms"] = dict(intercept=float(c0), per_k=float(b))
                t = lambda k: c0 + b * k  # noqa: E731
                base = r["policies"]["current"]
                for name, v in r["policies"].items():
                    v["ms_per_step"] = float(t(v["k"]))
                    v["cost_extrapolated"] = bool(v["k"] < 1.0 - 1e-9 or v["k"] > 2.0 + 1e-9)
                    tf = c0 + b * max(v["k"], 0.75)  # pessimistic: no saving below k = 0.75
                    v["steady_gain_pct_flat075"] = float(100 * ((v["commits_per_slot"] / tf) / (base["commits_per_slot"] / t(base["k"])) - 1))
                    v["steady_gain_pct"] = float(100 * ((v["commits_per_slot"] / t(v["k"])) / (base["commits_per_slot"] / t(base["k"])) - 1))
        if a.cost_job and 1.0 in pts:  # one-step replay vs measured: accepted per slot-step at other budgets, relative to k = 1
            r["replay_vs_measured"] = {str(k): dict(replay=r["policies"][f"current_k{k:g}"]["acc_per_slot"] / r["policies"]["current"]["acc_per_slot"],
                                                    measured=pts[k]["acc"] / pts[1.0]["acc"]) for k in (1.5, 2.0) if k in pts}
        json.dump(r, open(OUT / f"{s}.json", "w"), indent=1)
        print(s, json.dumps(r["check"]), json.dumps(r["sources"]))
        for name, v in r["policies"].items():
            print(f"  {name:18s} acc/slot {v['acc_per_slot']:.4f} rows/slot {v['rows_per_slot']:.3f}"
                  + (f"  gain {v['steady_gain_pct']:+.1f}%" if "steady_gain_pct" in v else ""))


if __name__ == "__main__":
    main()
