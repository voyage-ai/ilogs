"""Where unzip speculation's accepted drafts come from (v19.7 gate: gate_k 0.25, GPU n-gram chain + CPU chain, depth 7).

Reads the selector probe's logged steady steps (ILOGS_SEL_LOG npz, research/compress/ilogs_research/sel_log.py: full occupancy, 16 consecutive steps per
sampled chunk) and the per-chunk unzip traces (ILOGS_STEP_LOG npy, engine_coder._decode_spec), and writes per set:
  slot-step totals: live slot-steps, share with a draft row, draft rows and accepted drafts per live slot-step, accepted per row
  by source       the chain the gate used (GPU n-gram chain vs CPU chain; usec), its share, rows, accepted, accepted per row
  by depth        draft rows at depth j and the share accepted (accepted only if all shallower drafts were)
  by GPU order    the matched n-gram order of GPU-chain rows
  by position     the slot's decoded count before the step (segment position bins)
  availability    longest correct prefix of the GPU chain, of the CPU chain and of the better one (the available ceiling),
                  share of slot-steps where either chain's first draft is right, and correct drafts the budget left out
  drain           from the traces: steps, seconds, accepted per live slot-step before / after the queue empties
Run: .venv/bin/python data/benchmarks/spec_breakdown.py SEL_DIR STEP_DIR [--out data/benchmarks/results/spec_study/breakdown.json]
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np


def prefix_len(chain, truth):
    """[N, D] chains vs [N, D] truth: number of leading positions equal (truth -1 = past the end never matches)."""
    eq = (chain == truth) & (truth >= 0)
    return np.cumprod(eq, 1).sum(1)


def sel_summary(fn):
    z = np.load(fn)
    Dm = int(z["spec"])
    ok = z["ok"].astype(bool)
    d = z["d"].astype(np.int64)
    mkl = z["mkl"].astype(np.int64)
    acc = z["acc"].astype(np.int64)
    usec = z["usec"].astype(bool)
    ordb = z["ordb"].astype(np.int64)
    nb = z["nb"].astype(np.int64)
    truth = z["truth"][..., :Dm].astype(np.int64)
    G, C, F = z["gfull"].astype(np.int64), z["ctk"].astype(np.int64), z["full"].astype(np.int64)
    dl = np.clip(d - mkl, 0, None)
    o = ok
    n = int(o.sum())
    out = dict(file=os.path.basename(fn), steps=int(ok.shape[0]), R=int(z["cap"]), K=int(np.asarray(z["K"]).ravel()[0]), Dm=Dm,
               live_slot_steps=n, with_draft=float((dl[o] > 0).mean()), rows_per_slot=float(dl[o].mean()),
               acc_per_slot=float(acc[o].mean()), acc_per_row=float(acc[o].sum() / max(dl[o].sum(), 1)),
               marker_share=float(mkl[o].mean()))
    src = {}
    for name, m in (("gpu_chain", o & ~usec), ("cpu_chain", o & usec)):
        src[name] = dict(share=float(m.sum() / n), rows=float(dl[m].mean()), acc=float(acc[m].mean()),
                         acc_per_row=float(acc[m].sum() / max(dl[m].sum(), 1)), rows_total=int(dl[m].sum()), acc_total=int(acc[m].sum()))
    out["by_source"] = src
    dep = []
    for j in range(Dm):
        m = o & (dl > j)
        dep.append(dict(depth=j + 1, rows=int(m.sum()), rows_per_slot=float(m.sum() / n), accepted=float((acc[m] > j).mean()) if m.any() else None))
    out["by_depth"] = dep
    bo = {}
    for k in sorted(set(ordb[o & ~usec].tolist())):
        m = o & ~usec & (ordb == k)
        bo[int(k)] = dict(share=float(m.sum() / n), rows=float(dl[m].mean()), acc_per_row=float(acc[m].sum() / max(dl[m].sum(), 1)))
    out["by_gpu_order"] = bo
    bp = {}
    edges = [0, 256, 1024, 2048, 4096, 8192, 1 << 40]
    for a, b in zip(edges[:-1], edges[1:]):
        m = o & (nb >= a) & (nb < b)
        if m.any():
            bp[f"{a}-{b if b < 1 << 40 else 'end'}"] = dict(share=float(m.sum() / n), rows=float(dl[m].mean()), acc=float(acc[m].mean()),
                                                           acc_per_row=float(acc[m].sum() / max(dl[m].sum(), 1)))
    out["by_position"] = bp
    T = truth[o]
    Lg = prefix_len(G[o], T)
    Lc = np.where(C[o][:, 0] >= 0, prefix_len(C[o], T), 0)
    Lu = prefix_len(F[o], T)
    out["availability"] = dict(L_gpu=float(Lg.mean()), L_cpu=float(Lc.mean()), L_used=float(Lu.mean()), L_best=float(np.maximum(Lg, Lc).mean()),
                               d1_gpu_right=float((Lg > 0).mean()), d1_cpu_right=float((Lc > 0).mean()), d1_any_right=float(((Lg > 0) | (Lc > 0)).mean()),
                               chains_agree_d1=float(((G[o][:, 0] == C[o][:, 0]) & (C[o][:, 0] >= 0)).mean()),
                               d1_right_if_agree=float((Lu[(G[o][:, 0] == C[o][:, 0])] > 0).mean()),
                               d1_right_if_disagree=float((Lu[(G[o][:, 0] != C[o][:, 0])] > 0).mean()),
                               correct_not_verified=float(np.clip(Lu - acc[o], 0, None).mean()),
                               slot_steps_no_correct_draft=float((np.maximum(Lg, Lc) == 0).mean()))
    return out


def step_summary(fn):
    """Per-chunk trace rows: (replays, live slots, row bucket, finished, accepted, slot-steps, seconds) cumulative."""
    a = np.load(fn)
    if not len(a):
        return None
    rep, live, R, fin, acc, ss, t = a.T
    cap = live.max()
    drain = np.flatnonzero(live < cap)
    i0 = int(drain[0]) if len(drain) else len(a)
    prev = lambda x, i: x[i - 1] if i > 0 else 0.0  # noqa: E731
    out = dict(file=os.path.basename(fn), steps=int(rep[-1]), seconds=float(t[-1]), cap_live=int(cap))
    out["full"] = dict(steps=int(prev(rep, i0)), seconds=float(prev(t, i0)),
                       acc_per_slot_step=float(prev(acc, i0) / max(prev(ss, i0), 1)))
    out["drain"] = dict(steps=int(rep[-1] - prev(rep, i0)), seconds=float(t[-1] - prev(t, i0)),
                        acc_per_slot_step=float((acc[-1] - prev(acc, i0)) / max(ss[-1] - prev(ss, i0), 1)))
    # the tail: chunks with at most 64 live slots (where one segment's own acceptance sets the step count)
    k = np.flatnonzero(live <= 64)
    if len(k):
        j = int(k[0])
        out["tail64"] = dict(steps=int(rep[-1] - prev(rep, j)), seconds=float(t[-1] - prev(t, j)),
                             acc_per_slot_step=float((acc[-1] - prev(acc, j)) / max(ss[-1] - prev(ss, j), 1)))
    # ms per step by live-slot band
    band = {}
    dt, dr = np.diff(np.r_[0, t]), np.diff(np.r_[0, rep])
    for lo, hi in ((0, 64), (64, 256), (256, 1024), (1024, 1 << 20)):
        m = (live > lo) & (live <= hi)
        if m.any():
            band[f"{lo}-{hi}"] = dict(steps=int(dr[m].sum()), ms_per_step=float(1e3 * dt[m].sum() / max(dr[m].sum(), 1)))
    out["ms_per_step_by_live"] = band
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sel_dir")
    ap.add_argument("step_dir")
    ap.add_argument("--out", default="data/benchmarks/results/spec_study/breakdown.json")
    a = ap.parse_args()
    res = defaultdict(dict)
    for fn in sorted(glob.glob(os.path.join(a.sel_dir, "*.npz"))):
        res["sel"][os.path.basename(fn)] = sel_summary(fn)
    for fn in sorted(glob.glob(os.path.join(a.step_dir, "*.npy"))):
        s = step_summary(fn)
        if s:
            res["step"][os.path.basename(fn)] = s
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1)[:6000])


if __name__ == "__main__":
    main()
