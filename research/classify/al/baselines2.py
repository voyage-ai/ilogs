"""More fast CPU baselines on the 8 Luxical 2.0 tasks (user, 2026-12-22). Same splits and metric code as every other row
(al.run_api.score); every choice is made on validation; mean of 3 seeds where training is random. train_sec is one seed.

model2vec   Model2Vec (minishlab/potion-base-32M, static token embeddings, whole text) + the paper's MLP head on the frozen vectors,
            as Luxical-Two (al.probe)
blink-8m    the same with minishlab/blink-8M (user, 2026-12-23)
shimmer     the same with minishlab/shimmer: sparse document vectors over its 30,000 tokens, made dense batch by batch for the MLP head
blink-8m-ft the same static model with its token embeddings trained on each task, by Model2Vec's own trainer at its
            defaults (StaticModelForClassification: one hidden layer, Adam lr 1e-3, early stopping on our validation split), whole text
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
from functools import partial

import numpy as np

from al.run_api import ROOT, score, targets
from al.tasks import TASKS, WORK, load_split

METHODS = ("model2vec", "blink-8m", "shimmer", "blink-8m-ft", "minilm", "vw", "xgboost", "naive-bayes")
SEEDS = (0, 1, 2)
MINILM = "nreimers/MiniLM-L6-H384-uncased"
ENCODERS = {"minilm": (MINILM, 1e-4)}  # (model, learning rate)
POTION = "minishlab/potion-base-32M"
STATIC = {"model2vec": POTION, "blink-8m": "minishlab/blink-8M", "shimmer": "minishlab/shimmer"}  # Minish Lab's static models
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


# ---- Minish Lab's static embeddings
def load_static(method):
    if method == "shimmer":
        from model2vec.sparse import SparseStaticModel as M
    else:
        from model2vec import StaticModel as M
    return M.from_pretrained(STATIC[method], force_download=False)


def run_sparse_probe(task, E, y):
    """al.probe.run_probe (same MLP head, optimizer, early stopping and metrics) on sparse vectors: embeval batches row numbers, and
    the head looks up those rows of the CSR matrix on the GPU and makes them dense."""
    import torch

    import al.probe as P
    M, X, off = [], {}, 0
    for k, m in E.items():
        X[k] = np.arange(off, off + m.shape[0], dtype=np.float32)[:, None]
        off += m.shape[0]
        M.append(m)
    assert off < 2**24  # float32 holds these row numbers exactly
    ptr = np.concatenate([[0], np.cumsum(np.concatenate([np.diff(m.indptr) for m in M]).astype(np.int64))])
    ptr = torch.from_numpy(ptr).cuda()
    idx = torch.from_numpy(np.concatenate([m.indices for m in M]).astype(np.int32)).cuda()
    val = torch.from_numpy(np.concatenate([m.data for m in M]).astype(np.float32)).cuda()
    dim = M[0].shape[1]

    class Dense(P.OnDevice):
        def forward(self, x):
            i = x[:, 0].long().cuda()
            n = ptr[i + 1] - ptr[i]
            row = torch.repeat_interleave(torch.arange(len(i), device="cuda"), n)
            pos = torch.arange(len(row), device="cuda") - torch.repeat_interleave(torch.cumsum(n, 0) - n, n) + ptr[i][row]
            d = torch.zeros(len(i), dim, device="cuda")
            d[row, idx[pos].long()] = val[pos]
            return self.inner(d).cpu()

    real, mods = P.OnDevice, (P.bin_eval, P.mc_eval, P.ml_eval)
    build = [m.build_two_layer_relu for m in mods]

    def widen(f):  # the head's input is the sparse vector, not the row number
        return lambda cfg, *, input_dim, **k: f(cfg, input_dim=dim, **k)
    P.OnDevice = Dense
    for m, f in zip(mods, build):
        m.build_two_layer_relu = widen(f)
    try:
        return P.run_probe(task, X, y, head="mlp", std=False)
    finally:
        P.OnDevice = real
        for m, f in zip(mods, build):
            m.build_two_layer_relu = f


# ---- the same models, token embeddings trained too
def fit_static_ft(kind, X, y, val, classes, seed, task, base):
    from model2vec.train import StaticModelForClassification
    names = classes if kind == "multiclass" else np.array(["0", "1"]) if kind == "binary" else np.array([f"{j:05d}" for j in range(y.shape[1])])

    def lab(v):
        if kind == "multilabel":
            return [[str(names[j]) for j in np.flatnonzero(r)] for r in v]
        return [str(int(a)) for a in v] if kind == "binary" else [str(a) for a in v]
    Xv, yv = list(val[0]), val[1]
    keep = np.isin(yv, classes) if kind == "multiclass" else np.ones(len(yv), bool)  # the trainer rejects labels unseen in train
    m = StaticModelForClassification.from_pretrained(base, max_length=None)
    m.fit(list(X), lab(y), X_val=[t for t, k in zip(Xv, keep) if k], y_val=lab(yv[keep]), device="cuda", random_seed=seed)
    m.eval()
    col = [list(m.classes_).index(str(c)) for c in names]

    def f(texts):
        s = m.encode(list(texts)).astype(np.float64)[:, col]
        return s[:, 1] - s[:, 0] if kind == "binary" else s
    return Model(f, classes), {}


# ---- MiniLM
def fit_encoder(kind, X, y, val, classes, seed, task, name="minilm"):
    import torch
    from transformers import AutoTokenizer
    torch.manual_seed(seed)
    n = 1 if kind == "binary" else y.shape[1] if kind == "multilabel" else len(classes)
    hf, lr = ENCODERS[name]
    tok = AutoTokenizer.from_pretrained(hf)
    m = load_encoder(hf, n).cuda()
    ids = tok(list(X), truncation=True, max_length=512)["input_ids"]
    T = torch.tensor(np.searchsorted(classes, y) if kind == "multiclass" else np.asarray(y, np.float32))
    ep_n, bs = 10 if len(X) < 50_000 else 3, 128
    steps = ep_n * -(-len(X) // bs)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01, fused=True)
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


def load_encoder(hf, n):
    from transformers import AutoModelForSequenceClassification
    return AutoModelForSequenceClassification.from_pretrained(hf, num_labels=n)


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
    if a.method in STATIC:
        from al.probe import run_probe
        m = load_static(a.method)
        t0 = time.time()
        E = {"train": m.encode(Xtr, max_length=None)}
        emb_sec = time.time() - t0
        E |= {"validation": m.encode(Xva, max_length=None), "test": m.encode(Xte, max_length=None)}
        Y = {"train": ytr, "validation": yva, "test": yte}
        t0 = time.time()
        if a.method == "shimmer":
            r = run_sparse_probe(a.task, E, Y)
        else:
            r = run_probe(a.task, {k: np.asarray(v, np.float32) for k, v in E.items()}, Y, head="mlp", std=False)
        r["model"] = STATIC[a.method]
        r |= {"embed_sec": emb_sec, "probe_sec_3_seeds": time.time() - t0, "train_sec": emb_sec + (time.time() - t0) / 3}
    else:
        ytr, labels = targets(a.task, ytr)
        yva, _ = targets(a.task, yva, labels)
        yte, _ = targets(a.task, yte, labels)
        classes = np.array(sorted(set(ytr))).astype(str) if kind == "multiclass" else None
        fit = {"vw": fit_vw, "xgboost": fit_xgb, "naive-bayes": fit_nb, "minilm": fit_encoder,
               "blink-8m-ft": partial(fit_static_ft, base=STATIC["blink-8m"])}[a.method]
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
