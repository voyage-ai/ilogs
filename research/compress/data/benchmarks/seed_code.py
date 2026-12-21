"""Seed codes for 4K segments (report 01c Sec. 5, id weighted-restart): measurement only, no training.

Question: a 4K segment starts cold where an 8K segment would still carry context. How many bits does the cut cost, and how
much of that would a per-segment codebook ID ("seed code") that warms the state recover, net of the ID's own bits?

Model: v19 = kvw16_B (ilogs-gpu-v19.5), float QAT forward as quality_diag.py scores it ([EOS] first, splice markers inputs
only, p4096_a1bg pair events). Eval data: quality_diag's four sets on the 8,192-event grid (each 8K parent = the two 4K
segments of the 4K grid). Codebook data: training units of v19's heal data cache (never the eval sets).

cut     Step 1. Every 8K parent longer than 4,096 events is coded (a) as one 8K segment and (b) as two cold 4K segments.
        The first halves are identical (causal), so the excess is (b) - (a) on the second half, split by distance from the
        cut (0-64, 64-256, 256-1K, 1K-4K events). Also keeps, per cut, the 8K model's last hidden state after the first half
        (what the encoder knows at the cut) and the cold second half's per-event bits. -> cut_<set>.npz, cut.json
primers Codebook candidates: 8,192 random training windows (spliced as in training: splice B, then pair packing), the last
        L in {64, 256} events of each. Final normed hidden state after [EOS] + window; k-means (cosine) with N in {1, 16, 64,
        256}; each centroid's primer is the candidate nearest to it (a real token context). -> primers.npz
oracle  Step 2. On up to --cuts cuts per set (evenly spaced): for every primer of every codebook, [EOS] + primer + the
        second half's first --horizon events, primer tokens context only (not scored). Oracle = the primer with the fewest
        bits on that prefix; realistic = the primer whose end state is nearest (cosine) to the 8K model's state at the cut.
        The chosen primers are then rescored on the whole second half (exact bits, every position). Recovered =
        (cold - primed - ID bits) / (cold - 8K), ID charged 8 or 16 bits per boundary (N = 1: a constant primer, 0 bits).
        -> oracle.json
summary Tables of cut.json and oracle.json, the Fig. 2a weighting (geometric mean of bpb, 3/4 PairLogs + 1/4 enwik8) and the
        go / stop verdict. -> summary.json
Run (1 GPU): slurm_scripts/il02_seed_code.sbatch (RUNS lines: cut | primers | oracle [--horizon H] [--cuts C] | summary)
"""
import argparse, json, math, sys, time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data/benchmarks"))
import quality_diag as QD  # noqa: E402

OUT = ROOT / "data/benchmarks/results/seed_code"
MODEL = "/data20/chandan.singh/runs/lp03_ft/kvw16_B/merged"
CACHE = "/data20/chandan.singh/runs/lp03_ft/data_cache/f227608b52fe6b2b.pkl"  # kvw16_B's heal data (log.jsonl data_cache event)
SETS = QD.SETS
HALF = 4096
BANDS = [0, 64, 256, 1024, 4096]
BAND_NAMES = ["0-64", "64-256", "256-1K", "1K-4K"]
LENS = [64, 256]
NS = [1, 16, 64, 256]
T_ROW = 32768


INT = "/data20/chandan.singh/models/ilogs-int-v3-kvw16_B/model.safetensors"
_LAYER = [None]


def fixed_kv_grids(model):
    """QAT k=c8 and v=s8 take their power-of-two steps from the absmax of the whole forward batch (qwen3.int_grid), so a
    segment's bits depend on what else is in the batch (+0.35% bits and state differences of up to 13.5 seen when packing).
    The integer coder uses fixed steps calibrated at build time. Here int_grid uses the int file's steps instead: K / c one
    step 2^ek per layer, V one step per channel 2^ev (intv3_ref.build: ek = pow2_exp(kc), ev = pow2_exp(v)); q (r8: per
    row) is unchanged. Scores are then independent of batching."""
    from safetensors import safe_open
    from ilogs_research.finetune import qwen3 as Q
    from ilogs_research.finetune.intv2_tools import pow2_exp
    with safe_open(INT, "pt") as f:
        stats = json.loads(f.metadata()["ilogs"])["stats"]
    assert len(stats) == len(model.layers)
    steps = [(2.0 ** int(pow2_exp(s["kc"])), torch.pow(2.0, pow2_exp(torch.tensor(s["v"])).float()).cuda()) for s in stats]
    orig = Q.int_grid

    def grid(x, n=127, dims=None):
        i = _LAYER[0]
        if i is None or dims not in (None, (0, 1)):
            return orig(x, n, dims)
        sk, sv = steps[i]
        s = sk if dims is None else sv.reshape(1, 1, *sv.shape).to(x.device)
        d = x.detach().float()
        return (torch.round(d / s).clamp(-n, n) * s).to(x.dtype) + (x - x.detach())
    Q.int_grid = grid
    for i, layer in enumerate(model.layers):
        def pre(mod, args, i=i):
            _LAYER[0] = i
        layer.register_forward_pre_hook(pre)
    return [dict(k_log2=int(math.log2(k)), v_log2=[int(torch.log2(v).min()), int(torch.log2(v).max())]) for k, v in steps]


def load():
    model, tok, pd, spec, cfg, _ = QD.load_model(SimpleNamespace(model=MODEL, qat=None, master=None))
    load.grids = fixed_kv_grids(model)
    return model, tok, pd, spec


def fwd(model, units, masks, hid_at=None, T=T_ROW):
    """units: list of int64 arrays (model inputs, [EOS] first); masks: bool arrays of len(unit) - 1 (score the target
    unit[t + 1] at input position t; markers are never scored); hid_at: per unit, an input position whose final hidden state
    to return (or None). Units are packed into rows of T (varlen: positions restart, sinks per unit). Returns (bits list
    [float64 len(unit) - 1, 0 where unscored], hidden [n, d] float32 or None)."""
    from ilogs_research.finetune.splice import MARKER
    W = model.head_weight()
    bits = [None] * len(units)
    hid = None if hid_at is None else torch.zeros(len(units), W.shape[1])
    rows, cur, used = [], [], 0
    for i, u in enumerate(units):
        assert len(u) <= T
        if used + len(u) > T:
            rows.append(cur); cur, used = [], 0
        cur.append(i); used += len(u)
    rows.append(cur)
    eos = int(units[0][0])
    for row in rows:
        ids = np.full(T, eos, np.int64); lab = np.full(T, -100, np.int64)
        pos = np.zeros(T, np.int64); doc = np.zeros(T, np.int32)
        o, offs = 0, []
        for k, i in enumerate(row):
            u = units[i]; n = len(u)
            ids[o:o + n] = u; pos[o:o + n] = np.arange(n); doc[o:o + n] = k
            tg = u[1:]
            lab[o:o + n - 1] = np.where(masks[i] & (tg != MARKER), tg, -100)
            offs.append(o); o += n
        doc[o:] = len(row); pos[o:] = np.arange(T - o)
        with torch.no_grad():
            ids_t, pos_t, doc_t = (torch.from_numpy(x)[None].cuda() for x in (ids, pos, doc))
            h = model.hidden(ids_t, pos_t, model.make_mask(doc_t, T, pos_t))[0]
            lab_t = torch.from_numpy(lab).cuda()
            sel = torch.nonzero(lab_t >= 0)[:, 0]
            out = torch.zeros(T, dtype=torch.float64, device=h.device)
            for c in range(0, len(sel), 4096):
                s = sel[c:c + 4096]
                lg = (h[s] @ W.t()).float()
                yy = lab_t[s]
                out[s] = ((torch.logsumexp(lg, -1) - lg.gather(1, yy[:, None])[:, 0]) / math.log(2)).double()
            out = out.cpu().numpy()
            if hid is not None:
                for k, i in enumerate(row):
                    if hid_at[i] is not None:
                        hid[i] = h[offs[k] + hid_at[i]].float().cpu()
        for k, i in enumerate(row):
            bits[i] = out[offs[k]:offs[k] + len(units[i]) - 1]
    return bits, hid


def band_sums(x):
    return np.array([x[a:b].sum() for a, b in zip(BANDS[:-1], BANDS[1:])])


def cmd_cut(a):
    from ilogs_research.finetune.splice import MARKER
    model, tok, pd, spec = load()
    eos = tok.eos_token_id
    res = dict(model=MODEL, qat=spec, kv_grids="fixed steps of the int file (fixed_kv_grids)", grids=load.grids, bands=BAND_NAMES, sets={})
    # packing check: packed rows vs quality_diag.bits_of on two segments
    segs, _ = QD.segments("syslog", tok, 8192, "ev", pd)
    ref = [QD.bits_of(model, e, eos) for e in segs[:2]]
    got, _ = fwd(model, [np.concatenate([[eos], e]) for e in segs[:2]], [np.ones(len(e), bool) for e in segs[:2]])
    res["pack_check_max_abs_bits"] = float(max(np.abs(r - g).max() for r, g in zip(ref, got)))
    res["pack_check_rel_total"] = float(sum(g.sum() for g in got) / sum(r.sum() for r in ref) - 1)
    print("pack check", res["pack_check_max_abs_bits"], res["pack_check_rel_total"], flush=True)
    for name in SETS:
        t0 = time.time()
        segs, nbytes = QD.segments(name, tok, 8192, "ev", pd)
        full, hid8 = fwd(model, [np.concatenate([[eos], e]) for e in segs], [np.ones(len(e), bool) for e in segs],
                         hid_at=[HALF if len(e) > HALF else None for e in segs])
        bits8 = sum(float(b.sum()) for b in full)
        cuts = [i for i, e in enumerate(segs) if len(e) > HALF]
        sec = [segs[i][HALF:] for i in cuts]
        cold, _ = fwd(model, [np.concatenate([[eos], e]) for e in sec], [np.ones(len(e), bool) for e in sec])
        # the encoder's state at the cut: the cold first half's final hidden state after its last event (= the 8K state there)
        _, hid = fwd(model, [np.concatenate([[eos], segs[i][:HALF]]) for i in cuts], [np.zeros(HALF, bool) for _ in cuts],
                     hid_at=[HALF] * len(cuts))
        w8 = [full[i][HALF:] for i in cuts]
        ex = np.stack([band_sums(c - w) for c, w in zip(cold, w8)])           # [cuts, bands] excess bits
        evb = np.stack([band_sums((e != MARKER).astype(float)) for e in sec])  # scored events per band
        bits4 = bits8 + float(ex.sum())
        r = dict(bytes=nbytes, parents=len(segs), cuts=len(cuts), events=int(sum((e != MARKER).sum() for e in segs)),
                 bits_8k=round(bits8, 1), bits_4k=round(bits4, 1), bpb_8k=bits8 / nbytes, bpb_4k=bits4 / nbytes,
                 excess_bits=round(float(ex.sum()), 1), excess_pct_of_8k_bits=100 * float(ex.sum()) / bits8,
                 excess_bits_per_cut=float(ex.sum()) / len(cuts),
                 by_band={n: dict(excess_bits=round(float(ex[:, j].sum()), 1), pct_of_8k_bits=100 * float(ex[:, j].sum()) / bits8,
                                  bits_per_cut=float(ex[:, j].sum()) / len(cuts), share_of_excess=float(ex[:, j].sum() / ex.sum()),
                                  excess_bits_per_event=float(ex[:, j].sum() / evb[:, j].sum()))
                          for j, n in enumerate(BAND_NAMES)},
                 hidden_check_half_vs_8k=float((hid - hid8[cuts]).abs().max()), seconds=round(time.time() - t0))
        res["sets"][name] = r
        np.savez_compressed(OUT / f"cut_{name}.npz", cut_parent=np.array(cuts), excess_band=ex, events_band=evb,
                            cold_total=np.array([c.sum() for c in cold]), w8_total=np.array([w.sum() for w in w8]),
                            cold_cum=np.stack([np.cumsum(np.pad(c, (0, HALF - len(c)))) for c in cold]).astype(np.float32),
                            w8_cum=np.stack([np.cumsum(np.pad(w, (0, HALF - len(w)))) for w in w8]).astype(np.float32),
                            hid_cut=hid.numpy().astype(np.float16))
        print(name, {k: r[k] for k in ("cuts", "excess_pct_of_8k_bits", "excess_bits_per_cut", "seconds")}, flush=True)
        (OUT / "cut.json").write_text(json.dumps(res, indent=1) + "\n")


def cmd_primers(a):
    import pickle
    from ilogs_research.finetune import pairs as PP
    from ilogs_research.finetune.splice import row_tokens
    from ilogs_research.finetune.train import FileCorpus
    model, tok, pd, spec = load()
    eos = tok.eos_token_id
    c = pickle.loads(Path(CACHE).read_bytes())
    corpus = FileCorpus(c["files"], c["counts"])
    units = c["units"]
    rng = np.random.default_rng(0)
    pick = rng.choice(np.flatnonzero(units[:, 2] >= 1024), a.candidates, replace=False)
    grid = PP.PairDict(QD.DICT)
    spl = dict(mode="B", rate=1.0, seed=45, ctx=16384, m_far=64)
    cand, src = [], []
    t0 = time.time()
    for ui in pick:
        t2 = row_tokens(corpus, units, [int(ui)], spl)[0][0]
        ev, _ = grid.pack(np.asarray(t2, np.int64))
        if len(ev) < max(LENS) + 1:
            continue
        k = int(rng.integers(max(LENS), len(ev) + 1))
        cand.append(ev[k - max(LENS):k]); src.append(c["files"][int(units[ui][0])][0])
    cand = np.stack(cand)
    print("candidates", len(cand), "prep s", round(time.time() - t0), flush=True)
    out = dict(candidates=cand, source=np.array(src))
    info = dict(cache=CACHE, candidates=len(cand), sources=dict(zip(*[x.tolist() for x in np.unique(src, return_counts=True)])))
    for L in LENS:
        u = [np.concatenate([[eos], p[-L:]]) for p in cand]
        _, hid = fwd(model, u, [np.zeros(L, bool)] * len(u), hid_at=[L] * len(u))
        x = torch.nn.functional.normalize(hid.cuda(), dim=-1)
        for N in NS:
            g = torch.Generator(device="cuda").manual_seed(N)
            cen = x[torch.randperm(len(x), generator=g, device="cuda")[:N]].clone()
            for _ in range(50):
                asg = (x @ cen.t()).argmax(1)
                for j in range(N):
                    m = asg == j
                    if m.any():
                        cen[j] = torch.nn.functional.normalize(x[m].mean(0), dim=0)
            med = (cen @ x.t()).argmax(1).cpu().numpy()  # the real candidate nearest each centroid
            out[f"idx_L{L}_N{N}"] = med
            out[f"hid_L{L}_N{N}"] = x[torch.from_numpy(med).cuda()].cpu().numpy().astype(np.float32)
            info[f"L{L}_N{N}"] = dict(unique=int(len(set(med.tolist()))), cluster_sizes=np.bincount(asg.cpu().numpy(), minlength=N).tolist()[:16])
    np.savez_compressed(OUT / "primers.npz", **out)
    (OUT / "primers.json").write_text(json.dumps(info, indent=1) + "\n")
    print(json.dumps({k: v for k, v in info.items() if k != "sources"})[:2000], flush=True)


def cmd_oracle(a):
    model, tok, pd, spec = load()
    eos = tok.eos_token_id
    P = np.load(OUT / "primers.npz")
    cand = P["candidates"]
    res = dict(horizon=a.horizon, cuts_per_set=a.cuts, id_bits=[8, 16], sets={})
    # causality check: an 8K parent's first half vs the same events alone (bits and the state after the half)
    segs, _ = QD.segments("syslog", tok, 8192, "ev", pd)
    e = segs[0]
    (b8,), h8 = fwd(model, [np.concatenate([[eos], e])], [np.ones(len(e), bool)], hid_at=[HALF])
    (b4,), h4 = fwd(model, [np.concatenate([[eos], e[:HALF]])], [np.ones(HALF, bool)], hid_at=[HALF])
    res["causal_check"] = dict(first_half_bits_8k=float(b8[:HALF].sum()), first_half_bits_alone=float(b4.sum()),
                               max_abs_bits=float(np.abs(b8[:HALF] - b4).max()), state_max_abs=float((h8 - h4).abs().max()),
                               state_mean_abs=float((h8 - h4).abs().mean()), state_abs_mean=float(h8.abs().mean()),
                               state_cos=float(torch.nn.functional.cosine_similarity(h8, h4).item()))
    print("causal check", res["causal_check"], flush=True)
    t00 = time.time()
    for name in SETS:
        t0 = time.time()
        z = np.load(OUT / f"cut_{name}.npz")
        segs, _ = QD.segments(name, tok, 8192, "ev", pd)
        parents = z["cut_parent"]
        k = max(1, len(parents) // a.cuts)
        sub = np.arange(len(parents))[::k][:a.cuts]
        hcut = torch.nn.functional.normalize(torch.from_numpy(z["hid_cut"][sub].astype(np.float32)), dim=-1)
        H = a.horizon
        rs = dict(cuts=len(sub), of=len(parents), cold_bits=float(z["cold_total"][sub].sum()), w8_bits=float(z["w8_total"][sub].sum()),
                  cold_prefix_bits=float(z["cold_cum"][sub, H - 1].sum()), w8_prefix_bits=float(z["w8_cum"][sub, H - 1].sum()), arms={})
        rs["excess_bits"] = rs["cold_bits"] - rs["w8_bits"]
        for L in LENS:
            for N in NS:
                idx = P[f"idx_L{L}_N{N}"]
                prim = [cand[j][-L:] for j in idx]
                ph = torch.from_numpy(P[f"hid_L{L}_N{N}"])
                units, masks = [], []
                for ci in sub:
                    sec = segs[parents[ci]][HALF:HALF + H]
                    for p in prim:
                        units.append(np.concatenate([[eos], p, sec])); masks.append(np.concatenate([np.zeros(L, bool), np.ones(len(sec), bool)]))
                bits, _ = fwd(model, units, masks)
                pre = np.array([b.sum() for b in bits]).reshape(len(sub), N)
                orc = pre.argmin(1)
                real = (hcut @ ph.t()).argmax(1).numpy()
                pick = {"oracle": orc, "realistic": real}
                if N == 1:
                    pick = {"constant": orc}
                arm = dict(prefix_bits={n: float(pre[np.arange(len(sub)), v].sum()) for n, v in pick.items()},
                           prefix_bits_best_fixed=float(pre.sum(0).min()), primer_events_per_segment=L, overhead_frac=L / HALF)
                for n, v in pick.items():
                    fu, fm = [], []
                    for ci, j in zip(sub, v):
                        sec = segs[parents[ci]][HALF:]
                        fu.append(np.concatenate([[eos], prim[j], sec])); fm.append(np.concatenate([np.zeros(L, bool), np.ones(len(sec), bool)]))
                    fb, _ = fwd(model, fu, fm)
                    tot = float(sum(b.sum() for b in fb))
                    arm[n] = dict(bits=tot, gain_bits=rs["cold_bits"] - tot,
                                  recovered_gross=(rs["cold_bits"] - tot) / rs["excess_bits"],
                                  recovered_net={str(c): (rs["cold_bits"] - tot - (0 if N == 1 else c) * len(sub)) / rs["excess_bits"] for c in (8, 16)},
                                  distinct_ids=int(len(set(v.tolist()))))
                rs["arms"][f"L{L}_N{N}"] = arm
                print(name, L, N, {n: round(arm[n]["recovered_net"]["8"], 4) for n in pick}, round(time.time() - t0), flush=True)
                res["sets"][name] = rs
                (OUT / f"oracle_h{H}.json").write_text(json.dumps(res, indent=1) + "\n")
    res["seconds"] = round(time.time() - t00)
    (OUT / f"oracle_h{H}.json").write_text(json.dumps(res, indent=1) + "\n")


NOTES = dict(
    gap_vs_3_1_pct=("Step 1 finds 1.34% more model bits at 4K than 8K (Fig. 2a-weighted on quality_diag's enwik8 / pairlogs), "
                    "against the ~3.1% the GB curve needs (12.16 / 11.77). Model bits are most of the archive (v19.5a 64 MB "
                    "rate_* archives in results/v15_gb/bench.jsonl: body 88% of bytes on PairLogs, 99.5% on enwik8), so dilution "
                    "explains little; those same archives gain only 1.2% (PairLogs) and 0.6% (enwik8) in ratio from 4K to 8K. "
                    "The rest of the gap is the GB estimate's mixture (PairLogsLong agent sessions, GB-scale dedup) and its "
                    "calibration, not the per-cut model loss measured here."),
    oracle_scope=("Oracle choice is among the N primers only (no 'no primer' entry), selected by bits on the first --horizon "
                  "events after the cut and then rescored on the whole second half; allowing a cold entry could at best "
                  "recover 0."),
    state_quirk=("The final hidden state at a unit's last position differs slightly from the same position inside a longer "
                 "unit (cos 0.996; all scored bits identical): both chooser states (cut and primer end) are taken the same way."))


def fig2a(b):
    return math.exp(0.75 * math.log(b["pairlogs"]) + 0.25 * math.log(b["enwik8"]))


def cmd_summary(a):
    cut = json.loads((OUT / "cut.json").read_text())
    S = cut["sets"]
    b8 = {s: S[s]["bpb_8k"] for s in SETS}; b4 = {s: S[s]["bpb_4k"] for s in SETS}
    f8, f4 = fig2a(b8), fig2a(b4)
    out = dict(step1=dict(per_set={s: dict(excess_pct_of_8k_bits=S[s]["excess_pct_of_8k_bits"], bits_per_cut=S[s]["excess_bits_per_cut"],
                                           by_band={n: dict(pct=S[s]["by_band"][n]["pct_of_8k_bits"], bits_per_cut=S[s]["by_band"][n]["bits_per_cut"],
                                                            share=S[s]["by_band"][n]["share_of_excess"]) for n in BAND_NAMES}) for s in SETS},
                          fig2a=dict(bpb_8k=f8, bpb_4k=f4, excess_pct=100 * (f4 / f8 - 1)), bands=BAND_NAMES))
    # Fig. 2a by band: the 4K bpb with only that band's excess added
    out["step1"]["fig2a_by_band"] = {n: 100 * (fig2a({s: b8[s] + S[s]["by_band"][n]["excess_bits"] / S[s]["bytes"] for s in SETS}) / f8 - 1) for n in BAND_NAMES}
    out["step1"]["fig2a_bits_per_cut"] = 0.75 * S["pairlogs"]["excess_bits_per_cut"] + 0.25 * S["enwik8"]["excess_bits_per_cut"]
    orc = {}
    for f in sorted(OUT.glob("oracle_h*.json")):
        R = json.loads(f.read_text())
        if not all(s in R["sets"] for s in SETS):
            continue
        tab = {}
        for arm in R["sets"]["pairlogs"]["arms"]:
            for chooser in ("oracle", "realistic", "constant"):
                if chooser not in R["sets"]["pairlogs"]["arms"][arm]:
                    continue
                for c in ("8", "16"):
                    frac = {s: R["sets"][s]["arms"][arm][chooser]["recovered_net"][c] for s in SETS}
                    # Fig. 2a: each set's 4K bpb minus its recovered share of the set's full excess
                    fv = fig2a({s: b4[s] - frac[s] * S[s]["excess_bits"] / S[s]["bytes"] for s in SETS})
                    tab[f"{arm}/{chooser}/id{c}"] = dict(per_set=frac, fig2a=(f4 - fv) / (f4 - f8),
                                                          overhead_frac=R["sets"]["pairlogs"]["arms"][arm]["overhead_frac"])
        orc[f.stem] = dict(horizon=R["horizon"], cuts={s: R["sets"][s]["cuts"] for s in SETS}, table=tab)
    out["oracle"] = orc
    best = max((v["fig2a"] for o in orc.values() for k, v in o["table"].items() if "/oracle/" in k), default=None)
    out["best_oracle_fig2a_recovered_net"] = best
    out["verdict"] = None if best is None else ("STOP" if best < 0.5 else "GO (numbers only; no distillation in this task)")
    out["notes"] = NOTES
    (OUT / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["step1"]["fig2a"]), out["step1"]["fig2a_by_band"], best, out["verdict"])


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("cut")
    p = sub.add_parser("primers"); p.add_argument("--candidates", type=int, default=8192)
    p = sub.add_parser("oracle"); p.add_argument("--horizon", type=int, default=1024); p.add_argument("--cuts", type=int, default=120)
    sub.add_parser("summary")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    dict(cut=cmd_cut, primers=cmd_primers, oracle=cmd_oracle, summary=cmd_summary)[a.cmd](a)


if __name__ == "__main__":
    main()
