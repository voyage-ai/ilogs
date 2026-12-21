"""Segment router analysis (report 01c Sec. 2.2) on router.py's per-token bits: oracle frontier and a cheap predictor.

Time model (ilogs-main, 2026-12-10): an 18-layer unzip step at 776 slots costs 1.55 + 0.019 * slots + 0.0045 * rows ms; at one
row per slot, c = (1.55 + 0.019 * 776 + 0.0045 * 776) / 776 ms = 25.5 us per stream position (markers included: they occupy a
position of the step like any input). The layer body is 75% of the step and scales with layer count; head, CDF and fixed parts
do not. A segment of n positions routed to an L-layer transformer saves
    saved = n * c * 0.75 * (1 - L / 18)
and to the CPU floor model (PPMd) n * c (all GPU work of the segment goes; the CPU coder is assumed to run alongside the GPU).
Time saved is reported as a share of the expensive model's GPU decode time (sum of n * c over all segments) and as GPU minutes
per 10^9 input bytes (positions per byte of the set x 10^9 x c).

Bits: L0 = sum of expensive bits over the set (LLM-coded residual bits only: copy list, headers and termination excluded, so
the relative loss is an upper bound on the archive's). Routing set R costs L0 + nseg (one flag bit on every segment) +
sum over R of (cheap - expensive). Ratio loss = 1 - L0 / total. Budgets 1/3/5% ratio loss.

Oracle: segments sorted by (cheap - expensive) / saved, routed greedily while the loss stays within the budget (negative
extra first, so the frontier starts with free savings).

Predictor: per-segment features available at zip time before the expensive model runs (features()), a ridge regression of
extra bits per position (cheap - expensive) / n fitted on train_val (training-side validation units, never trained on, never
the eval sets). Rule: route a segment when its prediction is below t; t per budget is the largest threshold whose loss on
train_val stays within the budget (fixed before looking at eval sets). Feature cost is charged against the savings: the
cheap model's 64-token prefix as a full cheap step per position (n_pre * c * (0.25 + 0.75 L / 18)) on every segment, the CPU
features at their measured time converted to GPU-time as if serial (conservative; in the engine they overlap the GPU).

Run: .venv/bin/python data/benchmarks/router/oracle.py [CHEAP_TAG ...]   -> data/benchmarks/results/router/oracle.json
"""
import json, math, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from router import OUT, S, load_stream  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "data/benchmarks/results/router"
EXP = "v18wd_long"
SLOTS = 776
C_MS = (1.55 + 0.019 * SLOTS + 0.0045 * SLOTS) / SLOTS  # ms per stream position at one row per slot
BODY = 0.75
EVAL = ("heldout_agent", "heldout_syslog", "rate_pairlogs", "rate_enwik8")
BUDGETS = (0.01, 0.03, 0.05)
NPRE = 64
LAYERS = {"ppmd": 0}


def layers(tag):
    if tag in LAYERS:
        return LAYERS[tag]
    return json.loads((OUT / "bits" / tag / "meta.json").read_text())["layers"]


def save_frac(L):
    return 1.0 if L == 0 else BODY * (1 - L / 18)


def segs(name):
    """Per segment: positions n (with markers), coded tokens, markers, slices into the stream."""
    stream, is_mk = load_stream(name)
    out = []
    for a in range(0, len(stream), S):
        valid = stream[a:a + S] >= 0
        mk = is_mk[a:a + S] & valid
        out.append((a, int(valid.sum()), int((~is_mk[a:a + S]).sum()), int(mk.sum())))
    return stream, is_mk, out


def seg_bits(tag, name, sl):
    if tag == "ppmd":
        return np.load(OUT / "bits" / "ppmd" / f"{name}_seg.npy"), None
    b = np.load(OUT / "bits" / tag / f"{name}.npy")
    tot = np.array([np.nansum(b[a:a + S]) for a, *_ in sl])
    pre = np.array([np.nansum(b[a:a + S][~np.isnan(b[a:a + S])][:NPRE]) for a, *_ in sl])
    return tot, pre


def ngram_cover(x, k):
    """share of positions whose k-gram ending there occurred earlier in the segment"""
    if len(x) < k:
        return 0.0
    v = np.lib.stride_tricks.sliding_window_view(x.astype(np.int64), k)
    h = (v * (np.arange(1, k + 1, dtype=np.int64) * 0x9E3779B1)).sum(1)
    _, first = np.unique(h, return_index=True)
    seen = np.ones(len(h), bool); seen[first] = False
    return float(seen.mean())


def features(stream, is_mk, sl):
    """per segment: unigram entropy (bits), distinct share, 4/8/16-gram repeat cover, marker density, log tokens; and CPU s"""
    F, t0 = [], time.process_time()
    for a, n, ntok, nmk in sl:
        seg = stream[a:a + S]
        x = seg[(seg >= 0) & ~is_mk[a:a + S]]
        _, cnt = np.unique(x, return_counts=True)
        p = cnt / cnt.sum()
        F.append([-(p * np.log2(p)).sum(), len(cnt) / len(x), ngram_cover(x, 4), ngram_cover(x, 8), ngram_cover(x, 16),
                  nmk / max(1, n) * 1000, np.log(max(1, ntok))])
    return np.array(F), time.process_time() - t0


FEATS = ["entropy", "distinct", "rep4", "rep8", "rep16", "markers_per_1k", "log_tokens", "cheap_pre64_bpt"]


def load_set(name, cheap):
    stream, is_mk, sl = segs(name)
    e, _ = seg_bits(EXP, name, sl)
    ch, pre = seg_bits(cheap, name, sl)
    F, cpu = features(stream, is_mk, sl)
    npre = np.array([min(NPRE, s[2]) for s in sl])
    n = np.array([s[1] for s in sl], float)
    ntok = np.array([s[2] for s in sl], float)
    z = np.load(OUT / "streams" / f"{name}.npz")
    if pre is not None:
        F = np.c_[F, pre / np.maximum(1, npre)]
    return dict(n=n, ntok=ntok, exp=e, cheap=ch, F=F, cpu_s=cpu, npre=npre, nbytes=int(z["nbytes"]),
                src=z["seg_src"] if "seg_src" in z else None)


def frontier(d, L, order=None):
    """greedy routing curve: arrays (loss, saved share) after routing 0..k segments in the given order (default: oracle)"""
    sv = d["n"] * C_MS * save_frac(L)
    x = d["cheap"] - d["exp"]
    if order is None:
        order = np.argsort(x / sv, kind="stable")
    L0, nseg = d["exp"].sum(), len(x)
    tot = L0 + nseg + np.r_[0, np.cumsum(x[order])]
    loss = 1 - L0 / tot
    saved = np.r_[0, np.cumsum(sv[order])] / (d["n"].sum() * C_MS)
    return loss, saved, order


def at_budget(loss, saved, b):
    """largest saving over prefixes with loss <= b (a prefix of the sorted order)"""
    ok = loss <= b
    return float(saved[ok].max()) if ok.any() else None


def pool(ds):
    out = {k: np.concatenate([d[k] for d in ds]) for k in ("n", "ntok", "exp", "cheap", "F", "npre")}
    out.update(cpu_s=sum(d["cpu_s"] for d in ds), nbytes=sum(d["nbytes"] for d in ds))
    return out


def ridge(F, y, w, lam=1e-2):
    mu, sd = F.mean(0), F.std(0) + 1e-9
    X = np.c_[np.ones(len(F)), (F - mu) / sd]
    W = np.diag(w)
    beta = np.linalg.solve(X.T @ W @ X + lam * np.eye(X.shape[1]), X.T @ W @ y)
    return lambda G: np.c_[np.ones(len(G)), (G - mu) / sd] @ beta, beta


def pred_eval(d, L, yhat, t, pre_cost):
    """loss and net saved share when routing segments with yhat < t; pre_cost: GPU ms charged per segment"""
    sv = d["n"] * C_MS * save_frac(L)
    r = yhat < t
    L0 = d["exp"].sum()
    loss = 1 - L0 / (L0 + len(r) + (d["cheap"] - d["exp"])[r].sum())
    base = d["n"].sum() * C_MS
    cpu_ms = 1000 * d["cpu_s"]
    return dict(loss_pct=round(100 * loss, 3), saved_pct=round(100 * sv[r].sum() / base, 2),
                net_saved_pct=round(100 * (sv[r].sum() - pre_cost * len(r) - cpu_ms) / base, 2), routed_pct=round(100 * r.mean(), 1))


def analyze(cheap):
    L = layers(cheap)
    sets = {n: load_set(n, cheap) for n in EVAL + ("train_val",)}
    sets["pooled"] = pool([sets[n] for n in EVAL])
    out = dict(cheap=cheap, layers=L, save_frac=save_frac(L), c_us=round(1000 * C_MS, 2), sets={})
    # predictor: ridge on train_val, weighted by tokens; target extra bits per position
    tv = sets["train_val"]
    y = (tv["cheap"] - tv["exp"]) / tv["n"]
    has_pre = tv["F"].shape[1] == len(FEATS)
    fnames = FEATS if has_pre else FEATS[:-1]
    f, beta = ridge(tv["F"], y, tv["n"] / tv["n"].mean())
    pre_cost = (NPRE * C_MS * (0.25 + BODY * L / 18)) if has_pre and L else 0.0
    yt = f(tv["F"])
    ths = {}
    for b in BUDGETS:  # threshold: largest t with train_val loss within b
        cand = np.sort(yt)
        best = -np.inf
        for t in cand:
            if pred_eval(tv, L, yt, t + 1e-12, 0)["loss_pct"] <= 100 * b:
                best = t + 1e-12
        ths[b] = best
    out["predictor"] = dict(features=fnames, beta=[round(float(x), 4) for x in beta], train_segments=len(y),
                            thresholds={f"{int(100 * b)}%": float(v) for b, v in ths.items()},
                            prefix_cost_ms_per_segment=round(pre_cost, 3))
    for name, d in sets.items():
        loss, saved, order = frontier(d, L)
        yhat = f(d["F"])
        ploss, psaved, _ = frontier(d, L, np.argsort(yhat, kind="stable"))
        tok_per_byte = d["n"].sum() / d["nbytes"] if d["nbytes"] else None
        gpu_min_gb = tok_per_byte * 1e9 * C_MS / 60000 if tok_per_byte else None
        r = dict(segments=len(d["n"]), positions=int(d["n"].sum()), exp_bits=float(d["exp"].sum()),
                 cheap_over_exp_pct=round(100 * (d["cheap"].sum() / d["exp"].sum() - 1), 2),
                 cheap_better_segments=int((d["cheap"] < d["exp"]).sum()), feature_cpu_ms_per_segment=round(1000 * d["cpu_s"] / len(d["n"]), 2),
                 gpu_min_per_gb_exp=round(gpu_min_gb, 2) if gpu_min_gb else None, oracle={}, ranked={}, rule={},
                 curve=[[round(100 * float(a), 3), round(100 * float(s), 2)] for a, s in zip(loss[::max(1, len(loss) // 60)], saved[::max(1, len(loss) // 60)])])
        for b in BUDGETS:
            k = f"{int(100 * b)}%"
            o = at_budget(loss, saved, b)
            r["oracle"][k] = None if o is None else round(100 * o, 2)
            p = at_budget(ploss, psaved, b)
            r["ranked"][k] = None if p is None else round(100 * p, 2)
            r["rule"][k] = pred_eval(d, L, yhat, ths[b], pre_cost)
            if gpu_min_gb and o is not None:
                r["oracle"][k + "_min_per_gb"] = round(o * gpu_min_gb, 2)
        out["sets"][name] = r
        print(cheap, name, "cheap/exp", r["cheap_over_exp_pct"], "oracle", r["oracle"], "ranked", r["ranked"],
              "rule", {k: (v["loss_pct"], v["net_saved_pct"]) for k, v in r["rule"].items()}, flush=True)
    return out


def multi(cheaps):
    """multi-mode oracle: each segment picks the expensive model or one of the cheap ones, ceil(log2(k + 1)) flag bits per
    segment; the convex frontier by a Lagrangian sweep (per segment argmin of extra bits - lam * saved)"""
    fb = math.ceil(math.log2(len(cheaps) + 1))
    out = dict(models=cheaps, flag_bits=fb, sets={})
    names = list(EVAL) + ["pooled"]
    per = {}
    for name in EVAL:
        st, mk, sl = segs(name)
        e, _ = seg_bits(EXP, name, sl)
        n = np.array([s[1] for s in sl], float)
        X, V = [np.zeros_like(e)], [np.zeros_like(e)]
        for c in cheaps:
            X.append(seg_bits(c, name, sl)[0] - e); V.append(n * C_MS * save_frac(layers(c)))
        per[name] = (e, n, np.array(X), np.array(V))
    per["pooled"] = tuple(np.concatenate([per[k][i] for k in EVAL], axis=-1) for i in range(4))
    for name in names:
        e, n, X, V = per[name]
        base, L0, i = n.sum() * C_MS, e.sum(), np.arange(len(e))
        res, mix = {}, {}
        for lam in np.r_[0, np.geomspace(1e-3, 1e4, 600)]:
            k = np.argmin(X - lam * V, 0)
            loss = 1 - L0 / (L0 + fb * len(e) + X[k, i].sum())
            sv = V[k, i].sum() / base
            for b in BUDGETS:
                if loss <= b and sv > res.get(b, -1):
                    res[b] = sv
                    mix[b] = {m: round(100 * float(n[k == j].sum() / n.sum()), 1) for j, m in enumerate([EXP] + cheaps)}
        out["sets"][name] = {f"{int(100 * b)}%": dict(saved_pct=round(100 * float(res[b]), 2), positions_pct=mix[b]) for b in res}
        print("multi", cheaps, name, {k: v["saved_pct"] for k, v in out["sets"][name].items()}, flush=True)
    return out


def main():
    if sys.argv[1:2] == ["multi"]:
        RES.mkdir(parents=True, exist_ok=True)
        f = RES / "multi.json"
        allr = json.loads(f.read_text()) if f.exists() else {}
        allr["+".join(sys.argv[2:])] = multi(sys.argv[2:])
        f.write_text(json.dumps(allr, indent=1, default=float) + "\n")
        return
    tags = sys.argv[1:] or sorted(p.name for p in (OUT / "bits").iterdir() if p.name != EXP)
    RES.mkdir(parents=True, exist_ok=True)
    f = RES / "oracle.json"
    allr = json.loads(f.read_text()) if f.exists() else {}
    for t in tags:
        allr[t] = analyze(t)
    allr = dict(sorted(allr.items()))
    f.write_text(json.dumps(allr, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
