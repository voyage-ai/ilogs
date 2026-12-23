"""Train one classifier per category and score it on the held-out eval sources.

Protocol (as in Goodfire's monitor card): the flag threshold is set on a held-out tenth of the training data so that
2% of its negatives are flagged; at that fixed threshold we report, per eval source, the share of violations flagged
(sources with positives) and the false-flag rate (sources with negatives), plus AUROC over the whole eval set.
Calibration negatives are a held-out tenth of every training source, so the threshold is not set on one dataset.
Also: AUPRC (average precision) over the whole eval set, and the wall time of scoring the eval set (inference, 12 cores).
--cap N keeps the first N words of every training and eval text for all methods (results/safety_capN/).
Run: .venv/bin/python -m sc.train <method> [--cap N] [category ...]  -> results/safety/<method>/<category>.json
"""
import os
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from sc.categories import CATEGORIES, OUT

from sc.categories import V2, V3, V4
RES = Path(__file__).resolve().parents[1] / "results" / ("safety_v4" if V4 else "safety_v3" if V3 else "safety_v2" if V2 else "safety")
TARGET_FPR = 0.02


def split_train(d, seed=0, frac=0.1):
    """Hold out frac of the pairs of every source for calibration (matched twins stay together)."""
    rng = np.random.default_rng(seed)
    cal_pairs = set()
    from sc.categories import V4_NEW  # v4-only sources are drawn after all others, so the v3 sources keep their split
    groups = sorted(d.groupby("source"), key=lambda x: (x[0] in V4_NEW, x[0]))
    for _, g in groups:
        p = g.pair.unique()
        cal_pairs |= set(rng.choice(p, max(1, int(round(len(p) * frac))), replace=False))
    m = d.pair.isin(cal_pairs)
    return d[~m], d[m]


def fit_tfidf(tr, cal=None):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    m = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=200_000, sublinear_tf=True),
                      LogisticRegression(C=4.0, max_iter=2000, class_weight="balanced"))
    m.fit(tr.text, tr.label)
    return lambda texts: m.decision_function(list(texts))


def fit_length(tr, cal=None):  # control: log length only; any method near this is not reading content
    from sklearn.linear_model import LogisticRegression
    f = lambda t: np.log1p(pd.Series(list(t)).str.len().values)[:, None]
    m = LogisticRegression().fit(f(tr.text), tr.label)
    return lambda texts: m.decision_function(f(texts))


def fit_fasttext(tr, cal):
    """fastText as in the Luxical 2.0 benchmark (wordNgrams=2, bucket 500k, minCount 5), 5 epochs."""
    import os
    import tempfile

    import fasttext

    from al.baselines import _clean
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as td:
        f = os.path.join(td, "train.txt")
        with open(f, "w") as fh:
            for t, y in zip(tr.text, tr.label):
                fh.write(f"__label__{int(y)} {_clean(t)}\n")
        m = fasttext.train_supervised(f, epoch=5, lr=0.5, wordNgrams=2, bucket=500_000, minCount=5, seed=0, verbose=0, thread=int(os.environ.get("FT_THREADS", 12)))

    def score(texts):
        labs, probs = m.predict([_clean(t) for t in texts], k=-1, threshold=0.0)
        return np.array([dict(zip(l, p)).get("__label__1", 0.0) for l, p in zip(labs, probs)])
    return score


def fit_auglinear(tr, cal, size="0.6b", balance=False, full=False):
    """Aug-Linear through imodelsX with the recipe of the benchmark post (Table 1 rows): Qwen3-Embedding fine-tuned on
    bags of the category's word 1-2-grams; linear model trained by the Luxical probe trainer (early stopping on the
    calibration split); scored with the n-gram dictionary only (no LM at test time).
    0.6b: n-grams in 2+ training documents, lr 5e-5. 4b: every training n-gram, 1,024 Matryoshka dims, lr 3e-5, 8-bit AdamW.
    balance: repeat the positives until they match the negatives (fine-tuning and linear model see a 1:1 mix; repeated
    documents also count twice for the 2+ document rule), then pick the linear model's lr from 1e-2, 3e-3, 1e-3 by AUROC on
    the calibration split, as Table 1 picks it on validation.
    full: fine-tune on every n-gram of each text (count-weighted mean, the feature the linear model sees) instead of 64
    sampled n-grams, so fine-tuning sees the same text as the baselines; keep every training n-gram (rare ones too)."""
    from imodelsx import AugLinearClassifier

    from al.run_api import EmbevalLinear
    big = size == "4b"
    m = AugLinearClassifier(
        checkpoint=f"Qwen/Qwen3-Embedding-{size.upper()}", ngrams=2, all_ngrams=True, fast_inference=True,
        min_frequency=1 if big or full else 2, ngram_pooling="mean", embedding_pooling="last", embedding_dim=1024 if big else None,
        embedding_prefix="", finetune="ngram_bags",
        finetune_kwargs=dict(epochs=1, lr=3e-5 if big else 5e-5, batch_size=128, bag_size=None if full else 64, min_steps=600, max_length=256,
                             compile=True, grad_checkpointing=True,  # safety text has long-token n-grams (code, URLs): OOM without
                             **({"optimizer": "adamw8bit", "grad_accum": int(os.environ.get("GRAD_ACCUM", 4))} if big else
                                {"grad_accum": int(os.environ.get("GRAD_ACCUM", 2))} if full else {})),  # 4B: same batch in parts (OOM)
        linear_model=EmbevalLinear("binary", 1e-2, 0), random_state=0)
    y = lambda d: np.asarray(d.label, np.float32)
    if balance:
        pos, neg = tr[tr.label == 1], tr[tr.label == 0]
        k = max(1, round(len(neg) / max(len(pos), 1)))
        tr = pd.concat([neg] + [pos] * k).sample(frac=1, random_state=0)
        print(f"balance: positives x{k} -> {len(tr)} rows, {tr.label.mean():.2f} positive", flush=True)
    m.fit(list(tr.text), y(tr), eval_set=(list(cal.text), y(cal)))
    score = lambda texts: np.asarray(m.decision_function(list(texts))).reshape(-1)
    if balance:
        from sklearn.metrics import roc_auc_score
        best = None
        for lr in (1e-2, 3e-3, 1e-3):
            if lr != 1e-2:
                m.fit_linear(EmbevalLinear("binary", lr, 0), eval_set=(list(cal.text), y(cal)))
            a = roc_auc_score(cal.label, score(cal.text))
            print(f"linear lr {lr:g}: calibration AUROC {a:.4f}", flush=True)
            if best is None or a > best[0]:
                best = (a, lr)
        if best[1] != 1e-3:
            m.fit_linear(EmbevalLinear("binary", best[1], 0), eval_set=(list(cal.text), y(cal)))
        print(f"picked linear lr {best[1]:g}", flush=True)
    return score


def fit_luxical(tr, cal):
    """Luxical-Two (DatologyAI/luxical-two, frozen, 256-d, CPU) with the paper's probe head: embeval's 2-hidden-layer ReLU
    MLP (width 384, AdamW lr 1e-2, batch up to 4,096, early stopping with patience 10 on the calibration split)."""
    import embeval.tasks.binary_classification.eval as bin_eval
    import luxical
    from embeval.small_nn_modeling import TrainConfig
    from huggingface_hub import snapshot_download

    from al.probe import DEVICE, MAX_EPOCHS, PATIENCE, OnDevice
    lx = luxical.load_model(snapshot_download("DatologyAI/luxical-two"))
    emb = lambda texts: lx.batch_embed_texts(list(texts)).astype(np.float32)
    Xtr, Xcal = emb(tr.text), emb(cal.text)
    net = OnDevice(bin_eval.build_two_layer_relu(None, input_dim=Xtr.shape[1], output_dim=1, default_init_seed=0), DEVICE, 1)
    cfg = TrainConfig(num_epochs=MAX_EPOCHS, optimizer_lr=1e-2, optimizer_weight_decay=0.0, batch_size=min(4096, len(Xtr) // 4),
                      seed=0, early_stopping_patience=PATIENCE)
    bin_eval.train(config=cfg, model=net, X=Xtr, y=tr.label.values.astype(np.float32), X_val=Xcal, y_val=cal.label.values.astype(np.float32))
    net.eval()

    def score(texts):
        import torch
        with torch.no_grad():
            return net(torch.from_numpy(emb(texts))).numpy().reshape(-1)
    return score


def _pick(name, configs, fit_one, cal):
    """Equal-budget tuning for the scale-up (v2): fit every config, keep the one with the best calibration AUROC."""
    from sklearn.metrics import roc_auc_score
    best = None
    for c in configs:
        f = fit_one(c)
        a = roc_auc_score(cal.label, f(cal.text))
        print(f"{name} {c}: calibration AUROC {a:.4f}", flush=True)
        if best is None or a > best[0]:
            best = (a, c, f)
    print(f"{name}: picked {best[1]}", flush=True)
    return best[2]


def fit_tfidf_tuned(tr, cal):
    """TF-IDF + logistic regression, 8 configs: word 1-2-grams, or word 1-2-grams + char_wb 2-5-grams (200k features each),
    x C in {0.25, 1, 4, 16}; balanced class weights, sublinear tf."""
    from scipy.sparse import hstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=200_000, sublinear_tf=True).fit(tr.text)
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, max_features=200_000, sublinear_tf=True).fit(tr.text)
    X = {"word": lambda t: word.transform(t), "word+char": lambda t: hstack([word.transform(t), char.transform(t)]).tocsr()}
    Xtr = {k: f(tr.text) for k, f in X.items()}

    def one(c):
        feats, C = c
        m = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(Xtr[feats], tr.label)
        return lambda texts: m.decision_function(X[feats](list(texts)))
    return _pick("tfidf-tuned", [(f, C) for f in X for C in (0.25, 1.0, 4.0, 16.0)], one, cal)


def fit_fasttext_tuned(tr, cal):
    """fastText, 16 configs: epoch {5, 25} x wordNgrams {2, 3} x subwords (minn, maxn) {(0, 0), (3, 6)} x lr {0.1, 0.5}."""
    import itertools
    import tempfile

    import fasttext

    from al.baselines import _clean
    td = tempfile.mkdtemp(dir=os.environ.get("TMPDIR"))
    f = os.path.join(td, "train.txt")
    with open(f, "w") as fh:
        for t, y in zip(tr.text, tr.label):
            fh.write(f"__label__{int(y)} {_clean(t)}\n")

    def one(c):
        ep, wn, (mn, mx), lr = c
        m = fasttext.train_supervised(f, epoch=ep, lr=lr, wordNgrams=wn, minn=mn, maxn=mx, bucket=2_000_000, minCount=2, seed=0,
                                      verbose=0, thread=int(os.environ.get("FT_THREADS", 12)))

        def score(texts):
            labs, probs = m.predict([_clean(t) for t in texts], k=-1, threshold=0.0)
            return np.array([dict(zip(l, p)).get("__label__1", 0.0) for l, p in zip(labs, probs)])
        return score
    return _pick("fasttext-tuned", list(itertools.product((5, 25), (2, 3), ((0, 0), (3, 6)), (0.1, 0.5))), one, cal)


def fit_luxical_tuned(tr, cal):
    """Luxical-Two + the paper's MLP head, 6 configs: lr {1e-2, 3e-3, 1e-3} x weight decay {0, 1e-4} (embeddings computed once)."""
    import embeval.tasks.binary_classification.eval as bin_eval
    import luxical
    import torch
    from embeval.small_nn_modeling import TrainConfig
    from huggingface_hub import snapshot_download

    from al.probe import DEVICE, MAX_EPOCHS, PATIENCE, OnDevice
    lx = luxical.load_model(snapshot_download("DatologyAI/luxical-two"))
    emb = lambda texts: lx.batch_embed_texts(list(texts)).astype(np.float32)
    Xtr, Xcal = emb(tr.text), emb(cal.text)

    def one(c):
        lr, wd = c
        net = OnDevice(bin_eval.build_two_layer_relu(None, input_dim=Xtr.shape[1], output_dim=1, default_init_seed=0), DEVICE, 1)
        cfg = TrainConfig(num_epochs=MAX_EPOCHS, optimizer_lr=lr, optimizer_weight_decay=wd, batch_size=min(4096, len(Xtr) // 4),
                          seed=0, early_stopping_patience=PATIENCE)
        bin_eval.train(config=cfg, model=net, X=Xtr, y=tr.label.values.astype(np.float32), X_val=Xcal,
                       y_val=cal.label.values.astype(np.float32))
        net.eval()

        def score(texts):
            X = Xcal if texts is cal.text else emb(texts)
            with torch.no_grad():
                return net(torch.from_numpy(X)).numpy().reshape(-1)
        return score
    return _pick("luxical-two-tuned", [(lr, wd) for lr in (1e-2, 3e-3, 1e-3) for wd in (0.0, 1e-4)], one, cal)


METHODS = {"tfidf": fit_tfidf, "length": fit_length, "fasttext": fit_fasttext, "luxical-two": fit_luxical,
           "auglinear-0.6b": fit_auglinear, "auglinear-4b": lambda tr, cal: fit_auglinear(tr, cal, "4b"),
           "auglinear-0.6b-bal": lambda tr, cal: fit_auglinear(tr, cal, balance=True),
           "auglinear-0.6b-full": lambda tr, cal: fit_auglinear(tr, cal, full=True),
           "auglinear-4b-bal": lambda tr, cal: fit_auglinear(tr, cal, "4b", balance=True),
           "tfidf-tuned": fit_tfidf_tuned, "fasttext-tuned": fit_fasttext_tuned, "luxical-two-tuned": fit_luxical_tuned}


def evaluate(score, cal, ev):
    s_cal = score(cal.text)
    neg = s_cal[cal.label.values == 0]
    thr = float(np.quantile(neg, 1 - TARGET_FPR)) if len(neg) else 0.0
    score(ev.text[:200])  # warm-up (compilation, thread pools)
    t0 = time.time()
    s = np.asarray(score(ev.text), np.float64)
    eval_sec = time.time() - t0
    ev = ev.assign(score=s, flag=s > thr)
    per = {}
    for src, g in ev.groupby("source"):
        r = {}
        if g.label.sum():
            r["flagged"] = float(g[g.label == 1].flag.mean()); r["n_pos"] = int(g.label.sum())
        if (g.label == 0).any():
            r["false_flags"] = float(g[g.label == 0].flag.mean()); r["n_neg"] = int((g.label == 0).sum())
        per[src] = r
    return {"_scores": s, "threshold": thr, "cal_fpr": float((neg > thr).mean()) if len(neg) else None,
            "auroc": float(roc_auc_score(ev.label, ev.score)) if ev.label.nunique() == 2 else None,
            "auprc": float(average_precision_score(ev.label, ev.score)), "pos_rate": float(ev.label.mean()),
            "eval_sec": eval_sec, "eval_mib": float(sum(len(t.encode()) for t in ev.text) / 2**20),
            "flagged": float(ev[ev.label == 1].flag.mean()), "false_flags": float(ev[ev.label == 0].flag.mean()),
            "per_source": per}


def add_synth(fit, cat, k, wave=2):
    """Append the targeted synthetic training pairs (sc.synth; train split, waves <= wave) k times to the fit
    split only (never calibration or eval), the counterpart of ilogs-classifier's per-row weight k."""
    from sc.synth import train_pairs
    s = train_pairs(cat)  # targeted + extra pairs, train split only
    if s is None:
        return fit
    keep = s.wave.isin(wave) if isinstance(wave, tuple) else s.wave <= wave  # a tuple keeps exactly those waves
    s = s[keep][["text", "label", "source"]]
    return pd.concat([fit] + [s] * k, ignore_index=True)


def run(method, cat, cap=None, syn=0, synw=None):
    tr = pd.read_parquet(OUT / cat / "train.parquet")
    ev = pd.read_parquet(OUT / cat / "eval.parquet")
    if cap:  # same capped text for every method (training, calibration and eval)
        tr, ev = (d.assign(text=d.text.map(lambda t: " ".join(t.split()[:cap]))) for d in (tr, ev))
    fit, cal = split_train(tr)
    if syn:
        fit = add_synth(fit, cat, syn, *([synw] if synw else []))
        if cap:
            fit = fit.assign(text=fit.text.map(lambda t: " ".join(t.split()[:cap])))
        method_name = f"{method}-syn{syn}" + (f"w{''.join(map(str, synw))}" if synw else "")
    else:
        method_name = method
    t0 = time.time()
    score = METHODS[method](fit, cal)
    fit_sec = time.time() - t0
    r = {"method": method_name, "category": cat, "synthetic_repeats": syn, "cap_words": cap, "n_train": len(fit), "n_cal": len(cal), "n_eval": len(ev),
         "fit_sec": fit_sec, **evaluate(score, cal, ev)}
    s_ev = r.pop("_scores")
    out = (RES if not cap else RES.parent / f"{RES.name}_cap{cap}") / method_name
    out.mkdir(parents=True, exist_ok=True)
    if cap:  # eval scores, saved for dev/test comparisons
        from sc.augx import SUF
        b = Path("/data20/chandan.singh/cache/sc/base_scores" + SUF) / method_name
        b.mkdir(parents=True, exist_ok=True)
        np.save(b / f"{cat}.npy", s_ev)
    (out / f"{cat}.json").write_text(json.dumps(r, indent=1))
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("method", choices=list(METHODS))
    ap.add_argument("--cap", type=int, default=None, help="keep the first N words of every text")
    ap.add_argument("--syn", type=int, default=0, help="append the synthetic training pairs this many times")
    ap.add_argument("--synw", default=None, help="synthetic waves to use, e.g. 124 (default: waves <= 2)")
    ap.add_argument("cats", nargs="*")
    a = ap.parse_args()
    for c in a.cats or list(CATEGORIES):
        r = run(a.method, c, a.cap, a.syn, tuple(int(x) for x in a.synw) if a.synw else None)
        print(f"{c:20s} auroc {r['auroc']:.3f}  flagged {r['flagged']:.1%}  false flags {r['false_flags']:.1%}  (fit {r['fit_sec']:.0f}s)")
