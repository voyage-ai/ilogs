"""Exact n-gram spans, experiment E1 (CPU only): would removing G-chain hit spans from the LM stream shorten unzip?

Idea: at zip, the deterministic own-segment G chain (ngram_mix_sim.run mode own: orders 32/16/8/4/2/1, last occurrence) marks
maximal runs of exact draft hits >= Lmin events; each span is stored as gap + length and removed from the LM stream (marker hole),
then expanded on the CPU at unzip. This only pays if the span events cost GPU steps today, i.e. if they are not already taken
as accepted drafts by the unzip speculation (GPU n-gram chain + CPU chain, gate_k, depth 7).

Inputs (no GPU):
  dumps   /data20/chandan.singh/runs/ngram_mix/<set>_64_<S>.npz (ngram_mix_dump.py, v19.9: per-segment events incl. markers)
  sel     ILOGS_SEL_LOG npz of the speculation study (job 2678859, v19.7 at 4K segments; same events as the v19.9 4K dump):
          sampled steady steps, every slot: stream s, decoded count nb (counts non-marker events), drafts d, accepted acc
  trace   ILOGS_STEP_LOG npy of the 8K base run (same job; per 16-step chunk: steps, live, rows, finished, accepted, slot-steps, s)
Join: stream s = dump segment s; the engine stream skips markers, so (s, nb) = the nb-th non-marker event of segment s
(checked against the logged truth events). A slot-step consumes events nb..nb+acc; the first acc were accepted drafts.

The gate graph runs a fixed draft-row budget (K = gate_k x slots) per step, so at full occupancy a step costs the same whatever
the drafts: steady time follows slot-steps / slots; in the drain the row bucket shrinks with the live slots (ms(live) below).
Measured per set and Lmin (spans from the dump of the same segment length as the log):
  coverage           span events / coded events (dump)
  acc_share          share of span events consumed in logged steps that were accepted drafts (not the step's own event)
  steady             slot-steps saved / slot-steps, attributing each step fractionally (span events / events consumed), and
                     the lower bound (only steps whose events are all span events); draft rows saved likewise
  replay (8K, 64 MB) per-event step cost c by category (span / G hit not in span / G miss) from the sample, per-segment model
                     steps, rank-matched to the trace's finish steps; new finish = old x model ratio; time = sum over steps of
                     ms(live) interpolated from the trace -> steady (queue full) / drain / total change
  hole               upper bound on the marker holes' cost: one G-miss event per span (added to the 1 GB projection: net)
  1GB                steady-state change (= slot-steps saved, per-step cost held) weighted with the 64 MB drain change by the
                     drain's share of a 1 GB unzip (DRAIN_SHARE_1GB)
Writes data/benchmarks/results/span_e1/<set>.json.  Run: .venv/bin/python data/benchmarks/span_e1.py rate_pairlogs rate_enwik8
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
import ngram_mix_sim as M  # noqa: E402

SEL = Path("/data20/chandan.singh/runs/spec_study/j1/sel")
STEP = Path("/data20/chandan.singh/runs/spec_study/j1/step")
OUT = ROOT / "data/benchmarks/results/span_e1"
LMINS = (24, 32, 48)
DRAIN_SHARE_1GB = 60.0 / 750.0  # 8K: one ~60 s drain wave (64 MB trace) out of ~12.5 min unzip per GB (v19.9)


def load_dump(tag):
    z = np.load(M.RUN / f"{tag}.npz")
    y, seg = z["y"].astype(np.int64), z["seg"].astype(np.int64)
    n = len(y)
    starts = np.flatnonzero(np.r_[True, seg[1:] != seg[:-1]])
    s0 = np.repeat(starts, np.diff(np.r_[starts, n]))
    coded = y != M.MARKER
    dG = M.run(y.astype(np.int32), seg, s0.astype(np.int64), np.arange(n, dtype=np.int64), np.arange(n, dtype=np.int64), 0, M.TB)[0]
    hit = coded & (dG == y)
    brk = np.zeros(n, bool)
    brk[starts] = True
    st = np.flatnonzero(hit & (np.r_[True, ~hit[:-1]] | brk))
    en = np.flatnonzero(hit & (np.r_[~hit[1:], True] | np.r_[brk[1:], True]))
    return dict(y=y, seg=seg, starts=starts, coded=coded, hit=hit, run_st=st, run_ln=en - st + 1, info=json.loads(str(z["info"])))


def span_mask(D, L):
    m = D["run_ln"] >= L
    cov = np.zeros(len(D["y"]) + 1, np.int64)
    np.add.at(cov, D["run_st"][m], 1)
    np.add.at(cov, D["run_st"][m] + D["run_ln"][m], -1)
    return np.cumsum(cov)[:-1] > 0, int(m.sum())


def coded_index(D):
    """[segment, nb] -> dump position of the nb-th non-marker event: positions of coded events and each segment's first index."""
    pos = np.flatnonzero(D["coded"])
    first = np.searchsorted(pos, D["starts"])
    return pos, first


def join(D, sel_fn):
    z = np.load(sel_fn)
    ok = z["ok"].astype(bool) & (z["s"] >= 0)
    s, nb, acc, d = z["s"][ok].astype(np.int64), z["nb"][ok].astype(np.int64), z["acc"][ok].astype(np.int64), z["d"][ok].astype(np.int64)
    mkl = z["mkl"][ok].astype(np.int64)
    truth = z["truth"][ok].astype(np.int64)
    pos, first = coded_index(D)
    Dm = int(z["spec"])
    P = np.full((len(s), Dm + 1), -1, np.int64)  # dump positions of events nb .. nb + Dm
    for j in range(Dm + 1):
        k = first[s] + nb + j
        nxt = np.r_[first[1:], len(pos)][s]
        P[:, j] = np.where(k < nxt, pos[np.minimum(k, len(pos) - 1)], -1)
    v = truth >= 0
    chk = float((D["y"][np.maximum(P, 0)][v] == truth[v]).mean())
    return dict(P=P, acc=acc, d=np.clip(d - mkl, 0, None), check=chk, n=len(s))


def rows_steady(J, mask, hitG):
    """Per logged slot-step: events consumed nb..nb+acc; span ones (m), accepted-draft span ones; category step costs."""
    P, acc = J["P"], J["acc"]
    k = acc + 1
    jj = np.arange(P.shape[1])[None]
    used = (jj < k[:, None]) & (P >= 0)
    sp = used & mask[np.maximum(P, 0)]
    m = sp.sum(1)
    drafted = sp & (jj < acc[:, None])
    c = 1.0 / k  # each consumed event's share of its slot-step
    cat = np.where(mask[np.maximum(P, 0)], 0, np.where(hitG[np.maximum(P, 0)], 1, 2))
    cost = {}
    for i, nm in enumerate(("span", "ghit", "gmiss")):
        u = used & (cat == i)
        cost[nm] = float((u * c[:, None]).sum() / max(u.sum(), 1))
    nss = len(acc)
    return dict(sample_slot_steps=nss, sample_events=int(used.sum()), sample_span_events=int(sp.sum()),
                sample_cover=float(sp.sum() / used.sum()), acc_share=float(drafted.sum() / max(sp.sum(), 1)),
                acc_per_step_span=float(acc[m == k].mean()) if (m == k).any() else None, acc_per_step_all=float(acc.mean()),
                steady_saved=float((m / k).sum() / nss), steady_saved_lb=float((m == k).sum() / nss),
                rows_saved=float(((m / k) * (1 + J["d"])).sum() / (1 + J["d"]).sum()), cost=cost)


def trace_model(fn):
    a = np.load(fn)
    rep, live, R, fin, acc, ss, t = a.T
    cap = int(live.max())
    fs = []  # finish step of each segment (chunk end), from the per-chunk finished counts
    for r, f in zip(rep, fin.astype(int)):
        fs += [r] * f
    fs += [rep[-1]] * (cap - len(fs))
    dt, dr = np.diff(np.r_[0, t]), np.diff(np.r_[0, rep])
    ms = dt / dr  # s per step at the chunk's live count
    o = np.argsort(live)
    lv, mv = live[o], ms[o]
    ul = np.unique(lv)
    um = np.array([mv[lv == u].mean() for u in ul])
    return np.sort(np.array(fs, float)), (ul, um), float(t[-1]), int(rep[-1]), cap


def replay(F, msf, steps_total):
    ul, um = msf
    T = int(np.ceil(F.max()))
    tt = np.arange(T)
    live = len(F) - np.searchsorted(np.sort(F), tt, side="right")
    s = np.interp(live, ul, um)
    cap = len(F)
    full = live >= cap
    return float(s.sum()), float(s[full].sum()), float(s[~full].sum()), T


def main(gset):
    res = dict(set=gset, lmins={})
    D4 = load_dump(f"{gset}_64_4096")
    J = join(D4, SEL / f"{gset}_sel4k_2678859_0.npz")
    res["join_check"] = J["check"]
    res["sample_slot_steps"] = J["n"]
    D8 = load_dump(f"{gset}_64_8192")
    tr = list(STEP.glob(f"base_{gset}_*.npy"))[0]
    F, msf, t_tr, steps_tr, cap = trace_model(tr)
    base_sim = replay(F, msf, steps_tr)
    res["trace"] = dict(file=tr.name, seconds=t_tr, steps=steps_tr, live_cap=cap, sim_seconds=base_sim[0], sim_steps=base_sim[3])
    for L in LMINS:
        m4, ns4 = span_mask(D4, L)
        r = dict(cover_4k=float(m4[D4["coded"]].mean()), spans_4k=ns4)
        r.update(rows_steady(J, m4, D4["hit"]))
        m8, ns8 = span_mask(D8, L)
        r["cover_8k"] = float(m8[D8["coded"]].mean())
        r["spans_8k"] = ns8
        c = r["cost"]
        cat = np.where(m8, 0, np.where(D8["hit"], 1, 2))
        w = np.where(D8["coded"], np.array([c["span"], c["ghit"], c["gmiss"]])[cat], 0.0)
        segS = np.bincount(D8["seg"], w)
        segS2 = np.bincount(D8["seg"], np.where(cat == 0, 0.0, w))
        ratio = segS2 / np.maximum(segS, 1e-9)
        order = np.argsort(segS, kind="stable")
        Fk = np.empty(len(segS))
        Fk[order] = F[:len(segS)] if len(F) >= len(segS) else np.interp(np.linspace(0, 1, len(segS)), np.linspace(0, 1, len(F)), F)
        new = replay(Fk * ratio, msf, steps_tr)
        old = replay(Fk, msf, steps_tr)
        r["replay_8k"] = dict(old_s=old[0], new_s=new[0], total_pct=100 * (new[0] / old[0] - 1),
                              steady_pct=100 * (new[1] / old[1] - 1) if old[1] > 0 else None,
                              drain_pct=100 * (new[2] / old[2] - 1), steps_old=old[3], steps_new=new[3],
                              model_slot_steps_pct=100 * (segS2.sum() / segS.sum() - 1))
        st = -100 * r["steady_saved"]
        r["proj_1gb_pct"] = (1 - DRAIN_SHARE_1GB) * st + DRAIN_SHARE_1GB * r["replay_8k"]["drain_pct"]
        # upper bound on the marker hole's own cost: one G-miss event (c_gmiss slot-steps) per span
        r["hole_pct"] = float(100 * ns8 * c["gmiss"] / segS.sum())
        r["proj_1gb_net_pct"] = r["proj_1gb_pct"] + r["hole_pct"]
        res["lmins"][L] = r
        print(gset, L, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k not in ("cost", "replay_8k")}),
              {k: round(v, 3) for k, v in c.items()}, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in r["replay_8k"].items()}, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / f"{gset}.json", "w"), indent=1)
    print(gset, "join", J["check"], "trace", res["trace"])


if __name__ == "__main__":
    for g in sys.argv[1:]:
        main(g)
