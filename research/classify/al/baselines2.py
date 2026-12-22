"""More fast CPU baselines on the 8 Luxical 2.0 tasks (user, 2026-12-22). Same splits and metric code as every other row
(al.run_api.score); every choice is made on validation; mean of 3 seeds where training is random. train_sec is one seed.

model2vec   Model2Vec (minishlab/potion-base-32M, static token embeddings, whole text) + the paper's MLP head on the frozen vectors,
            as Luxical-Two (al.probe)
minilm      nreimers/MiniLM-L6-H384-uncased with a linear head, all weights fine-tuned: first 512 tokens, AdamW lr 1e-4, batch 128,
            3 epochs (10 for tasks under 50,000 texts), best epoch on validation
vw          Vowpal Wabbit: hashed word 1-2-grams (24 bits), online logistic regression (one-against-all), up to 8 passes, kept while
            validation improves
xgboost     gradient boosted trees (depth 8, learning rate 0.1, up to 500 rounds, early stopping) on TF-IDF of the 20,000 most
            frequent word 1-2-grams
naive-bayes multinomial or complement naive Bayes on counts of 100,000 word 1-2-grams; variant and smoothing picked on validation

Packages outside the venv: PYTHONPATH=/data20/chandan.singh/venvs/cls_extra
Usage: python -m al.baselines2 --method vw --task goemotions   -> results/probe/<method>/<task>__<method>.json
"""
import argparse
import json
import os
import string
import tempfile
import time

import numpy as np

from al.run_api import ROOT, score, targets
from al.tasks import TASKS, WORK, load_split

METHODS = ("model2vec", "minilm", "vw", "xgboost", "naive-bayes")
SEEDS = (0, 1, 2)
MINILM = "nreimers/MiniLM-L6-H384-uncased"
POTION = "minishlab/potion-base-32M"
_VW = str.maketrans({c: f" {c} " for c in string.punctuation if c not in ":|"} | {":": " COLON ", "|": " PIPE ", "\n": " ", "\r": " ", "\t": " "})


def vw_text(t):
    return "| " + t.lower().translate(_VW)


class Model:
    """Adapter for al.run_api.score: fn(texts) -> scores in classes_ order."""

    def __init__(self, fn, classes=None):
        self.fn, self.classes_ = fn, classes

    def decision_function(self, texts):
        return self.fn(texts)


def logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


# ---- Vowpal Wabbit
def fit_vw(kind, X, y, val, classes, seed, task):
    from vowpalwabbit import pyvw
    n = 1 if kind == "binary" else y.shape[1] if kind == "multilabel" else len(classes)
    mode = {"binary": "", "multiclass": f"--oaa {n} --probabilities", "multilabel": f"--multilabel_oaa {n} --probabilities"}[kind]
    args = f"--loss_function logistic -b 24 --ngram 2 --quiet --random_seed {seed} {mode}"
    if kind == "binary":
        lab = ["1 " if v else "-1 " for v in y]
    elif kind == "multiclass":
        lab = [f"{i + 1} " for i in np.searchsorted(classes, y)]
    else:
        lab = [",".join(map(str, np.flatnonzero(r))) + " " for r in y]
    lines = [a + vw_text(t) for a, t in zip(lab, X)]
    m, best = pyvw.Workspace(args), None
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as td:
        for ep in range(8):
            for i in np.random.default_rng(seed * 100 + ep).permutation(len(lines)):
                m.learn(lines[i])
            v = score(task, Model(vw_scores(m, kind, n), classes), *val)
            print(f"  pass {ep + 1}: validation {v[0]:.4f}", flush=True)
            if best is not None and v[0] <= best[0]:
                break
            best = (v[0], ep + 1)
            m.save(f"{td}/m")
        m = pyvw.Workspace(f"--quiet -t -i {td}/m" + ("" if kind == "binary" else " --probabilities"))
    return Model(vw_scores(m, kind, n), classes), {"epochs": best[1]}


def vw_scores(m, kind, n):
    if kind == "binary":
        return lambda texts: np.array([m.predict(vw_text(t)) for t in texts], np.float64)
    f = logit if kind == "multilabel" else (lambda p: p)
    return lambda texts: f(np.array([m.predict(vw_text(t))[-n:] for t in texts], np.float64))  # [-n:]: multilabel_oaa's scores pile up in VW's reused examples


# ---- XGBoost
def fit_xgb(kind, X, y, val, classes, seed, task):
    import xgboost as xgb
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=20_000, min_df=2, sublinear_tf=True, dtype=np.float32)
    enc = (lambda v: np.searchsorted(classes, v)) if kind == "multiclass" else (lambda v: v)
    F, Fv = vec.fit_transform(X), vec.transform(val[0])
    yv = enc(val[1])
    keep = np.ones(len(yv), bool) if kind != "multiclass" else np.isin(val[1], classes)
    p = dict(max_depth=8, eta=0.1, tree_method="hist", device="cuda", seed=seed, subsample=0.8, colsample_bytree=0.8)
    p |= {"binary": dict(objective="binary:logistic", eval_metric="logloss"), "multilabel": dict(objective="binary:logistic", eval_metric="logloss"),
          "multiclass": dict(objective="multi:softprob", num_class=0 if classes is None else len(classes),
                             eval_metric="mlogloss")}[kind]
    D = xgb.QuantileDMatrix(F, enc(y))
    b = xgb.train(p, D, 500, evals=[(xgb.QuantileDMatrix(Fv[keep], yv[keep], ref=D), "val")], early_stopping_rounds=20, verbose_eval=50)
    b = b[: b.best_iteration + 1]
    b.set_param({"device": "cpu"})
    m = Model(xgb_scores(vec, b), classes)
    m.booster = b
    return m, {"rounds": b.num_boosted_rounds()}


def xgb_scores(vec, b):
    return lambda texts: b.inplace_predict(vec.transform(texts), predict_type="margin").astype(np.float64)


# ---- naive Bayes
def fit_nb(kind, X, y, val, classes, seed, task):
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.naive_bayes import ComplementNB, MultinomialNB
    vec = CountVectorizer(ngram_range=(1, 2), max_features=100_000, min_df=2)
    F = vec.fit_transform(X)
    best = None
    for cls in (MultinomialNB, ComplementNB):
        for alpha in (0.01, 0.1, 1.0):
            if kind == "multilabel":  # one binary model per label
                ms = [cls(alpha=alpha).fit(F, y[:, j]) for j in range(y.shape[1])]
                W = np.stack([m.feature_log_prob_[1] - m.feature_log_prob_[0] for m in ms], 1)
                b = np.array([m.class_log_prior_[1] - m.class_log_prior_[0] if cls is MultinomialNB else 0.0 for m in ms])
            else:
                m = cls(alpha=alpha).fit(F, y.astype(int) if kind == "binary" else y)
                W, b = m.feature_log_prob_.T, m.class_log_prior_ if cls is MultinomialNB else 0.0
                if kind == "binary":
                    W, b = (W[:, 1] - W[:, 0])[:, None], np.array([b[1] - b[0]]) if cls is MultinomialNB else np.zeros(1)
            fn = nb_scores(vec, W, b, kind)
            v = score(task, Model(fn, classes), *val)
            if best is None or v[0] > best[0]:
                best = (v[0], fn, f"{cls.__name__} alpha={alpha}")
    return Model(best[1], classes), {"picked": best[2]}


def nb_scores(vec, W, b, kind):
    """Both variants are linear in the counts. (ComplementNB stores the negated complement weights, so larger is better.)"""
    def f(texts):
        s = vec.transform(texts) @ W + b
        return s[:, 0] if kind == "binary" else s
    return f


# ---- MiniLM
def fit_minilm(kind, X, y, val, classes, seed, task):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    torch.manual_seed(seed)
    n = 1 if kind == "binary" else y.shape[1] if kind == "multilabel" else len(classes)
    tok = AutoTokenizer.from_pretrained(MINILM)
    m = AutoModelForSequenceClassification.from_pretrained(MINILM, num_labels=n).cuda()
    ids = tok(list(X), truncation=True, max_length=512)["input_ids"]
    T = torch.tensor(np.searchsorted(classes, y) if kind == "multiclass" else np.asarray(y, np.float32))
    ep_n, bs = 10 if len(X) < 50_000 else 3, 128
    steps = ep_n * -(-len(X) // bs)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4, weight_decay=0.01, fused=True)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / (0.05 * steps), max(0.0, (steps - s) / (0.95 * steps))))
    loss_f = torch.nn.CrossEntropyLoss() if kind == "multiclass" else torch.nn.BCEWithLogitsLoss()
    rng, best = np.random.default_rng(seed), None
    fn = minilm_scores(m, tok, kind, "cuda", 512)
    for ep in range(ep_n):
        m.train()
        perm = rng.permutation(len(ids))
        chunks = []
        for i in range(0, len(perm), bs * 50):  # batches of similar length within random chunks
            c = sorted(perm[i:i + bs * 50], key=lambda j: len(ids[j]))
            chunks += [c[k:k + bs] for k in range(0, len(c), bs)]
        for c in [chunks[k] for k in rng.permutation(len(chunks))]:
            b = tok.pad({"input_ids": [ids[j] for j in c]}, return_tensors="pt").to("cuda")
            with torch.autocast("cuda", torch.bfloat16):
                o = m(**b).logits
            l = loss_f(o.float() if kind == "multiclass" or kind == "multilabel" else o.float().squeeze(-1), T[c].cuda())
            opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step()
        m.eval()
        v = score(task, Model(fn, classes), *val)
        print(f"  epoch {ep + 1}: validation {v[0]:.4f}", flush=True)
        if best is None or v[0] > best[0]:
            best = (v[0], ep + 1, {k: w.detach().cpu().clone() for k, w in m.state_dict().items()})
    m.load_state_dict(best[2])
    return Model(fn, classes), {"epochs": best[1]}


def minilm_scores(m, tok, kind, dev, bs, dtype="bfloat16"):
    import torch

    def f(texts):
        ids = tok(list(texts), truncation=True, max_length=512)["input_ids"]
        order = np.argsort([-len(x) for x in ids])
        out = None
        for i in range(0, len(order), bs):
            c = order[i:i + bs]
            b = tok.pad({"input_ids": [ids[j] for j in c]}, return_tensors="pt").to(dev)
            with torch.inference_mode(), torch.autocast(dev, getattr(torch, dtype), enabled=dtype != "float32"):
                o = m(**b).logits.float().cpu().numpy()
            out = np.empty((len(ids), o.shape[1]), np.float64) if out is None else out
            out[c] = o
        return out[:, 0] if kind == "binary" else out
    return f


def main(a):
    kind = TASKS[a.task][0]
    (Xtr, ytr), (Xva, yva), (Xte, yte) = (load_split(a.task, s) for s in ("train", "validation", "test"))
    if a.method == "model2vec":
        from model2vec import StaticModel

        from al.probe import run_probe
        m = StaticModel.from_pretrained(POTION)
        t0 = time.time()
        E = {"train": m.encode(Xtr, max_length=None)}
        emb_sec = time.time() - t0
        E |= {"validation": m.encode(Xva, max_length=None), "test": m.encode(Xte, max_length=None)}
        E = {k: np.asarray(v, np.float32) for k, v in E.items()}
        t0 = time.time()
        r = run_probe(a.task, E, {"train": ytr, "validation": yva, "test": yte}, head="mlp", std=False)
        r |= {"embed_sec": emb_sec, "probe_sec_3_seeds": time.time() - t0, "train_sec": emb_sec + (time.time() - t0) / 3}
    else:
        ytr, labels = targets(a.task, ytr)
        yva, _ = targets(a.task, yva, labels)
        yte, _ = targets(a.task, yte, labels)
        classes = np.array(sorted(set(ytr))).astype(str) if kind == "multiclass" else None
        fit = {"vw": fit_vw, "xgboost": fit_xgb, "naive-bayes": fit_nb, "minilm": fit_minilm}[a.method]
        runs = []
        parts = WORK / "baselines2_seeds"
        if a.merge:
            runs = [json.loads((parts / f"{a.task}__{a.method}.{k}.json").read_text()) for k in SEEDS]
        for seed in () if a.merge else (a.seed,) if a.seed is not None else SEEDS if a.method != "naive-bayes" else (0,):
            t0 = time.time()
            m, info = fit(kind, Xtr, ytr, (Xva, yva), classes, seed, a.task)
            sec = time.time() - t0
            v, thr = score(a.task, m, Xva, yva)
            t, _ = score(a.task, m, Xte, yte, thr)
            runs.append({"seed": seed, "validation": float(v), "test": float(t), "train_sec": sec, **info})
            print(json.dumps(runs[-1]), flush=True)
        if a.seed is not None:  # one seed per GPU; --merge joins them
            parts.mkdir(exist_ok=True)
            (parts / f"{a.task}__{a.method}.{a.seed}.json").write_text(json.dumps(runs[0]))
            return
        r = {"test": float(np.mean([x["test"] for x in runs])), "test_std": float(np.std([x["test"] for x in runs])),
             "validation": float(np.mean([x["validation"] for x in runs])), "train_sec": float(np.mean([x["train_sec"] for x in runs])), "runs": runs}
    out = ROOT / "results" / "probe" / a.method / f"{a.task}__{a.method}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"method": a.method, "task": a.task} | r, indent=1))
    print(a.method, a.task, "test", r["test"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=METHODS)
    ap.add_argument("--task", required=True, choices=list(TASKS))
    ap.add_argument("--seed", type=int, default=None, help="train this seed only (to run seeds in parallel), then --merge")
    ap.add_argument("--merge", action="store_true")
    main(ap.parse_args())
