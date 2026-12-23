"""Aug-Linear improvement rounds, stage 2: refit the linear part on saved n-gram embeddings (sc/augx.py) with variants
that all fold into one score per n-gram, so inference stays a dictionary lookup:

    score(text) = const + sum_g count_g * s_g / D,   s_g = a_g * (w_e . e_g / sd) + a_g * r_g,   D = (sum_g count_g * a_g)^p

  a_g   n-gram weight: 1 or idf^alpha (idf from the fit texts; n-grams unseen in fit get the largest idf); used in
        numerator and denominator
  p     length exponent: 1 = mean (Aug-Linear), 0.5 = TF-IDF-like length normalization
  r_g   lexical residual: a free weight per n-gram, fitted jointly with w_e (separate L2 penalties)
  vocab fit n-grams + FineWeb and cross-category n-grams embedded by the same encoder ("ext"; unknown n-grams are ignored)
The head is logistic regression fitted full-batch (L-BFGS, GPU) on the fit split; penalties are picked by AUROC on the
calibration split (never on eval). Eval: AUROC/AUPRC on all eval rows and on rows from seen / unseen source families.
Writes results/safety_augx/<variant>/<category>.json.
Usage: python -m sc.augx_fit <category> [--tag cap64] [--variants v1,v2,...]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from sc.augx import AUGX, dev_mask, load
from sc.sources import license_family

from sc.augx import SUF
RES = Path(__file__).resolve().parents[1] / "results" / ("safety_augx" + SUF)
DICTS = Path("/data20/chandan.singh/cache/sc/augx_dicts" + SUF)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# variant name -> settings. The final recipe (sc.final_pick, v4): idf1-p05-rext-ext-dist.
#   weight  "none" (mean of the n-gram embeddings) or "idf<alpha>" (IDF^alpha-weighted mean); p: power on the weights
#   resid   a per-n-gram residual coefficient on top of the embedding head; vocab "ext": fit + FineWeb + cross-category n-grams
#   rext    the residual covers every vocab n-gram, not only fit n-grams
#   dist    weight of the unlabeled pool rows soft-labeled by the fine-tuned Qwen classifier (sc.teacher); teacher "4b" or 0.6B
#   syn/synw  weight of the synthetic n-gram pairs (sc.synth, waves 1 + 2), train split only
VARIANTS = {
    **{f"{w}-rext-ext-dist{t}{x}": dict(weight=wt, p=p, resid=True, vocab="ext", rext=True, dist=1.0,
                                        **({"teacher": t} if t else {}), **({"syn": 20.0, "synw": 2} if x else {}))
       for w, wt, p in (("idf1-p05", "idf1", 0.5), ("mean", "none", 1.0)) for t in ("", "4b") for x in ("", "-syn20w2")},
}
LAM_E = (1e-5, 1e-4, 1e-3)
LAM_R = (1e-8, 1e-7, 1e-6, 1e-5)


def ngram_weights(kind, df, n_docs):
    if kind == "none":
        return np.ones(len(df), np.float32)
    if kind.startswith("idf"):
        idf = np.log((1 + n_docs) / (1 + df)) + 1.0
        return (idf ** float(kind[3:])).astype(np.float32)
    raise ValueError(kind)


def pooled(C, a, E, p):
    """Dense features (C diag(a) E) / D and the denominators D = (C a)^p."""
    import scipy.sparse as sp
    Ca = (C @ sp.diags(a)).tocsc()
    Ca.eliminate_zeros()
    tot = np.asarray(Ca.sum(1)).ravel()
    D = np.maximum(tot, 1e-6) ** p
    F = gpu_pool(Ca, E) / D[:, None].astype(np.float32)
    F[tot == 0] = 0.0
    return F, Ca, D


def gpu_pool(Ca, E, block=262144):
    """Ca [n, V] (scipy, CSC) @ E [V, d] (float16 numpy), column block by column block on the GPU, float32 out."""
    acc = torch.zeros((Ca.shape[0], E.shape[1]), dtype=torch.float32, device=DEV)
    for j in range(0, Ca.shape[1], block):
        c = Ca[:, j: j + block].tocoo()
        if not c.nnz:
            continue
        cols = np.unique(c.col)  # only the embedding rows this block uses
        remap = np.zeros(c.shape[1], np.int64)
        remap[cols] = np.arange(len(cols))
        st = torch.sparse_coo_tensor(np.vstack([c.row, remap[c.col]]), c.data.astype(np.float32), (c.shape[0], len(cols)),
                                     device=DEV)
        acc += torch.sparse.mm(st, torch.from_numpy(np.ascontiguousarray(E[j + cols])).to(DEV).float())
    return acc.cpu().numpy()


def sparse_t(M):
    M = M.tocoo()
    return torch.sparse_coo_tensor(np.vstack([M.row, M.col]), M.data.astype(np.float32), M.shape, device=DEV).coalesce()


def fit_head(Fs, L, y, lam_e, lam_r, pos_weight, init=None, sw=None):
    """Full-batch L-BFGS logistic regression: logits = Fs w_e + L r + b."""
    n, d = Fs.shape
    w = torch.zeros(d, device=DEV, requires_grad=True) if init is None else init[0].clone().requires_grad_(True)
    b = torch.zeros(1, device=DEV, requires_grad=True) if init is None else init[1].clone().requires_grad_(True)
    params = [w, b]
    r = None
    if L is not None:
        r = (torch.zeros(L.shape[1], device=DEV) if init is None or init[2] is None else init[2].clone()).requires_grad_(True)
        params.append(r)
    opt = torch.optim.LBFGS(params, lr=1, max_iter=300, history_size=20, line_search_fn="strong_wolfe",
                            tolerance_grad=1e-7, tolerance_change=1e-10)
    pw = torch.tensor(pos_weight, device=DEV)

    def closure():
        opt.zero_grad()
        z = Fs @ w + b
        if r is not None:
            z = z + torch.sparse.mm(L, r[:, None]).squeeze(1)
        if sw is None:
            loss = torch.nn.functional.binary_cross_entropy_with_logits(z, y, pos_weight=pw)
        else:
            loss = (torch.nn.functional.binary_cross_entropy_with_logits(z, y, pos_weight=pw, reduction="none") * sw).sum() / sw.sum()
        loss = loss + lam_e / 2 * (w @ w)
        if r is not None:
            loss = loss + lam_r / 2 * (r @ r)
        loss.backward()
        return loss
    opt.step(closure)
    return w.detach(), b.detach(), (r.detach() if r is not None else None)


def run(cat, tag, names, save_dict=False, pool_max=None):
    tags = tag.split("+")  # several encoders: concatenated embeddings (still one score per n-gram)
    d = AUGX / tags[0] / cat
    vocab = pd.read_parquet(d / "vocab.parquet")
    Es = [np.load(d / "E.npy")]  # float16, read once
    for t in tags[1:]:
        assert pd.read_parquet(AUGX / t / cat / "vocab.parquet").ngram.equals(vocab.ngram), t
        Es.append(np.load(AUGX / t / cat / "E.npy"))
    E = Es[0] if len(Es) == 1 else np.hstack(Es)
    del Es
    cap = json.loads((d / "meta.json").read_text())["cap"]
    fit, cal, ev = load(cat, cap)
    n_fit_v = int((vocab.src == "fit").sum())
    n_ext_v = len(vocab) - int((vocab.src == "cal").sum())  # fit + FineWeb (+ cross-category) n-grams; cal-only come last
    from imodelsx.auglinear.fast import count_ngrams
    index = {g: j for j, g in enumerate(vocab.ngram)}
    t0 = time.time()
    C = {s: count_ngrams(list(df_.text), vocab=index).tocsc() for s, df_ in (("fit", fit), ("cal", cal), ("ev", ev))}
    if any("dist" in VARIANTS[n] for n in names):
        from sc.sources import norm
        from sc.teacher import TEACHERS
        tch = {VARIANTS[n].get("teacher", "0.6b") for n in names if "dist" in VARIANTS[n]}
        assert len(tch) == 1, "one teacher per run"
        tch = tch.pop()
        TDIR = TEACHERS[tch][1]
        pool = pd.read_parquet(TDIR / "pool.parquet")
        q = 1 / (1 + np.exp(-np.load(TDIR / cat / "pool_logits.npy").astype(np.float64)))
        own = set(pd.concat([fit, cal]).text.map(norm))
        keep = ~pool.text.map(norm).isin(own).values  # the category's own gold rows are not relabelled
        pool, q = pool[keep], q[keep]
        if pool_max and len(pool) > pool_max:  # random subsample (fixed seed) when the pool does not fit in GPU memory
            i = np.sort(np.random.default_rng(0).choice(len(pool), pool_max, replace=False))
            pool, q = pool.iloc[i], q[i]
        C["fitd"] = sp.vstack([C["fit"], count_ngrams(list(pool.text), vocab=index)]).tocsc()
        y_fitd = torch.tensor(np.r_[fit.label.values, q], dtype=torch.float32, device=DEV)
        n_gold = len(fit)
        print(f"{cat}: pool {len(pool):,} rows, teacher mean prob {q.mean():.3f}", flush=True)
    if any(VARIANTS[n].get("syn") for n in names):
        from sc.synth import train_pairs
        syn = train_pairs(cat)  # targeted + extra pairs, train split only (contrast rows are never trained on)
        waves = {VARIANTS[n].get("synw", 1) for n in names if VARIANTS[n].get("syn")}
        assert len(waves) == 1, "one synthetic wave setting per run"
        w = waves.pop()  # keeps waves <= w
        syn = syn[syn.get("wave", pd.Series(1, index=syn.index)) <= w]
        C["fitds"] = sp.vstack([C["fitd"], count_ngrams(list(syn.text), vocab=index)]).tocsc()
        y_fitds = torch.cat([y_fitd, torch.tensor(syn.label.values, dtype=torch.float32, device=DEV)])
        n_pool_end = C["fitd"].shape[0]
        print(f"{cat}: synthetic {len(syn):,} rows ({int(syn.label.sum())} positive)", flush=True)
    print(f"{cat}: counted in {time.time() - t0:.0f}s", flush=True)
    df = np.asarray((C["fit"] > 0).sum(0)).ravel().astype(np.float64)
    y_fit = torch.tensor(fit.label.values, dtype=torch.float32, device=DEV)
    train_fams = {license_family(s) for s in fit.source.unique()}
    seen = ev.source.map(license_family).isin(train_fams).values
    dev = dev_mask(ev)

    def metrics(s, y):
        return {"auroc": float(roc_auc_score(y, s)), "auprc": float(average_precision_score(y, s))} if len(set(y)) == 2 else None

    cache = {}
    for name in names:
        v = VARIANTS[name]
        t0 = time.time()
        nv = {"fit": n_fit_v, "ext": n_ext_v}[v["vocab"]]
        a = np.zeros(len(vocab), np.float32)
        a[:nv] = ngram_weights(v["weight"], df[:nv], len(fit))
        key = (v["weight"], v["p"], v["vocab"], "fitd" in C)
        if key not in cache:
            cache.clear()
            feats = {s: pooled(C[s], a, E, v["p"]) for s in C}
            Fm = feats["fit"][0]
            mu, sd = Fm.mean(0), Fm.std(0) + 1e-6
            cache[key] = (feats, mu, sd)
        feats, mu, sd = cache[key]
        Fs = {s: torch.tensor((feats[s][0] - mu) / sd, device=DEV) for s in feats}
        L = {}
        n_r = n_ext_v if v.get("rext") else n_fit_v
        if v["resid"]:  # lexical part on fit n-grams only (others have no training signal), or on all ext n-grams (rext)
            for s in feats:
                Ca, D = feats[s][1], feats[s][2]
                M = (Ca[:, :n_r].tocsr().multiply(1.0 / D[:, None])).tocsr()
                L[s] = sparse_t(M)
        best, grid = None, []
        LE, LR = LAM_E, (LAM_R if v["resid"] else (None,))
        for lam_e in LE:
            for lam_r in LR:
                tk = "fitds" if v.get("syn") else "fitd" if "dist" in v else "fit"
                yt = y_fitds if v.get("syn") else y_fitd if "dist" in v else y_fit
                sw = None
                if "dist" in v:
                    sw = torch.ones(len(yt), device=DEV); sw[n_gold:] = v["dist"]
                if v.get("syn"):
                    sw[n_pool_end:] = v["syn"]
                w, b, r = fit_head(Fs[tk], L.get(tk), yt, lam_e, lam_r or 0.0, 1.0, sw=sw)
                z = (Fs["cal"] @ w + b)
                if r is not None:
                    z = z + torch.sparse.mm(L["cal"], r[:, None]).squeeze(1)
                au = roc_auc_score(cal.label.values, z.cpu().numpy())
                grid.append({"lam_e": lam_e, "lam_r": lam_r, "cal_auroc": float(au)})
                if best is None or au > best[0]:
                    best = (au, lam_e, lam_r, w, b, r)
        au, lam_e, lam_r, w, b, r = best
        z = Fs["ev"] @ w + b
        if r is not None:
            z = z + torch.sparse.mm(L["ev"], r[:, None]).squeeze(1)
        s_ev = z.cpu().numpy()
        y_ev = ev.label.values
        # folded dictionary: score of n-gram g, constant; check it reproduces the model on eval
        wv = (w.cpu().numpy() / sd).astype(np.float64)
        n_dict = int((a > 0).sum())
        const = float(b.item() - wv @ mu)
        out = {"variant": name, **v, "cat": cat, "tag": tag, "lam_e": lam_e, "lam_r": lam_r, "cal_auroc": float(au), "grid": grid,
               "eval": metrics(s_ev, y_ev), "eval_seen": metrics(s_ev[seen], y_ev[seen]),
               "eval_unseen": metrics(s_ev[~seen], y_ev[~seen]), "n_unseen_rows": int((~seen).sum()),
               "eval_dev": metrics(s_ev[dev], y_ev[dev]), "eval_test": metrics(s_ev[~dev], y_ev[~dev]),
               "dict_size": n_dict, "const": const, "fit_sec": time.time() - t0}
        if save_dict:  # folded dictionary: s_g = a_g (E_g . w/sd + r_g); score = const + sum c_g s_g / (sum c_g a_g)^p
            keep = np.flatnonzero(a > 0)
            sg = np.empty(len(keep), np.float64)
            for j in range(0, len(keep), 500_000):
                k = keep[j: j + 500_000]
                sg[j: j + len(k)] = E[k].astype(np.float32) @ wv.astype(np.float32)
            if r is not None:
                rr = np.zeros(len(vocab)); rr[:n_r] = r.cpu().numpy()
                sg += rr[keep]
            sg *= a[keep]
            dd = DICTS / (name if tag == "cap64" else f"{name}@{tag}")
            dd.mkdir(parents=True, exist_ok=True)
            np.savez(dd / f"{cat}.npz", ngrams=np.asarray(vocab.ngram.values[keep], dtype=object), s=sg.astype(np.float32),
                     a=a[keep], const=const, p=v["p"], eval_scores=s_ev)
        o = RES / (name if tag == "cap64" else f"{name}@{tag}")
        o.mkdir(parents=True, exist_ok=True)
        (o / f"{cat}.json").write_text(json.dumps(out, indent=1))
        e = out["eval"]
        print(f"{cat:20s} {name:20s} cal {au:.4f}  eval auroc {e['auroc']:.4f} auprc {e['auprc']:.4f}  "
              f"lam_e {lam_e:g} lam_r {lam_r}  ({out['fit_sec']:.0f}s)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cat")
    ap.add_argument("--tag", default="cap64")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--save-dict", action="store_true", help="save the folded dictionary (read by sc.v4_later, sc.export_ilogs and sc.ngram_bars)")
    ap.add_argument("--pool-max", type=int, default=None, help="subsample the distillation pool to this many rows")
    a = ap.parse_args()
    run(a.cat, a.tag, a.variants.split(","), a.save_dict, a.pool_max)
