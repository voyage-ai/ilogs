"""Classical baselines of Luxical 2.0 Table 2, rerun to time their training: sklearn TF-IDF + linear model, fastText.

Settings from the paper (Appendix D.1, "Classical baselines"): sublinear word 1-2-gram TF-IDF (max_features=100,000,
min_df=2); early-stopped SGD log-loss (alpha=2.5e-6) on the five single-label tasks; One-vs-Rest LogisticRegression
(C=1.0, max_iter=2000) on the three multi-label tasks (threshold chosen on validation, as for every other method).
Scored with the same metric code as the other rows (al.run_api.score). SGD: mean of 3 seeds; LogisticRegression is
deterministic (one fit).

fastText, as in the Luxical repo (projects/eval_luxical/evaluations/fasttext_baseline.py): wordNgrams=2,
bucket=500,000, minCount=5, lr=1.0, softmax loss (one-vs-all for multi-label), other settings fastText defaults;
text lowercased, newlines -> " <NEW_LINE> ", whitespace collapsed; train lines shuffled once per seed; epochs
searched on validation (1, 2, 4, ... 32, doubling while the validation score does not drop). train_sec includes the
whole epoch search. 12 threads (the repo uses 1). Mean of 3 seeds.

Writes results/probe/<sklearn-tfidf|fasttext>/<task>__<tfidf|fasttext>.json with train_sec (one model, CPU,
--threads cores) and test_inference_sec.
Usage: python -m al.baselines --task goemotions [--method tfidf|fasttext] [--threads 12]
"""

import argparse
import json
import re
import time

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.multiclass import OneVsRestClassifier

from al.run_api import ROOT, score, targets
from al.tasks import TASKS, load_split




class Scored:
    """Adapter: decision_function on raw texts (vectorizer + classifier), classes_ as score() expects."""

    def __init__(self, vec, clf):
        self.vec, self.clf = vec, clf
        self.classes_ = getattr(clf, "classes_", None)

    def decision_function(self, texts):
        return self.clf.decision_function(self.vec.transform(texts))


class FastTextScored:
    """Adapter for score(): decision_function = class scores in classes_ order (logits of the one-vs-all
    probabilities for multi-label tasks, as score() applies a sigmoid)."""

    def __init__(self, model, kind, classes):
        self.m, self.kind, self.classes_ = model, kind, classes
        self.col = {f"__label__{_lab(c)}": j for j, c in enumerate(classes)}

    def decision_function(self, texts):
        labs, probs = self.m.predict([_clean(t) for t in texts], k=-1, threshold=0.0)
        P = np.zeros((len(texts), len(self.classes_)), np.float64)
        for i, (ls, ps) in enumerate(zip(labs, probs)):
            for l, p in zip(ls, ps):
                if l in self.col:
                    P[i, self.col[l]] = p
        if self.kind == "binary":
            return P[:, 1]
        if self.kind == "multilabel":
            P = np.clip(P, 1e-7, 1 - 1e-7)
            return np.log(P / (1 - P))
        return P


def _clean(t):
    return " ".join(re.sub(r"\r?\n", " <NEW_LINE> ", t).split()).lower()


def _lab(c):
    return "_".join(str(c).split())


def main_fasttext(a):
    import os
    import tempfile

    import fasttext

    kind = TASKS[a.task][0]
    (Xtr, ytr_raw), (Xva, yva), (Xte, yte) = (load_split(a.task, s) for s in ("train", "validation", "test"))
    ytr, labels = targets(a.task, ytr_raw)
    yva, _ = targets(a.task, yva, labels)
    yte, _ = targets(a.task, yte, labels)
    if kind == "binary":
        classes = np.array([0, 1])
        lab = [[str(int(v))] for v in ytr]
    elif kind == "multiclass":
        classes = np.array(sorted(set(ytr)), dtype=object).astype(str)
        lab = [[v] for v in ytr]
    else:
        classes = np.array(labels, dtype=object)
        lab = [[labels[j] for j in np.flatnonzero(r)] for r in ytr]
    runs = []
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as td:
        for seed in (0, 1, 2):
            f = os.path.join(td, f"train{seed}.txt")
            t0 = time.time()
            with open(f, "w") as fh:
                for i in np.random.RandomState(seed).permutation(len(Xtr)):
                    if lab[i]:
                        fh.write(" ".join(f"__label__{_lab(l)}" for l in sorted(set(lab[i]))) + " " + _clean(Xtr[i]) + "\n")
            best = None
            for ep in (1, 2, 4, 8, 16, 32):  # epoch search on validation, as the Luxical repo does
                model = fasttext.train_supervised(f, epoch=ep, lr=1.0, wordNgrams=2, minCount=5, bucket=500_000,
                                                  thread=a.threads, seed=seed, verbose=0,
                                                  loss="ova" if kind == "multilabel" else "softmax")
                m = FastTextScored(model, kind, classes)
                v, thr = score(a.task, m, Xva, yva)
                if best is not None and v < best[0]:
                    break
                best = (v, thr, m, ep)
            train_sec = time.time() - t0
            v, thr, m, ep = best
            t1 = time.time()
            t, _ = score(a.task, m, Xte, yte, thr)
            runs.append({"seed": seed, "validation": float(v), "test": float(t), "train_sec": train_sec, "epochs": ep,
                         "test_inference_sec": time.time() - t1})
            print(json.dumps(runs[-1]), flush=True)
    return runs


def main(a):
    if a.method.startswith("fasttext"):
        runs = main_fasttext(a)
        _write(a, a.method, runs)
        return
    kind = TASKS[a.task][0]
    (Xtr, ytr), (Xva, yva), (Xte, yte) = (load_split(a.task, s) for s in ("train", "validation", "test"))
    ytr, labels = targets(a.task, ytr)
    yva, _ = targets(a.task, yva, labels)
    yte, _ = targets(a.task, yte, labels)
    runs = []
    seeds = (0,) if kind == "multilabel" else (0, 1, 2)
    t0 = time.time()
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=100_000, min_df=2, sublinear_tf=True)
    F = vec.fit_transform(Xtr)
    t_vec = time.time() - t0
    for seed in seeds:
        t0 = time.time() - t_vec  # train_sec = vectorizer fit (once) + this classifier fit
        if kind == "multilabel":
            clf = OneVsRestClassifier(LogisticRegression(C=1.0, max_iter=2000), n_jobs=a.threads)
        else:
            clf = SGDClassifier(loss="log_loss", alpha=2.5e-6, early_stopping=True, random_state=seed)
        clf.fit(F, ytr.astype(int) if kind == "binary" else ytr)
        train_sec = time.time() - t0
        m = Scored(vec, clf)
        v, thr = score(a.task, m, Xva, yva)
        t1 = time.time()
        t, _ = score(a.task, m, Xte, yte, thr)
        runs.append({"seed": seed, "validation": float(v), "test": float(t), "train_sec": train_sec,
                     "vectorize_sec": t_vec, "test_inference_sec": time.time() - t1})
        print(json.dumps(runs[-1]), flush=True)
    _write(a, "tfidf", runs)


def _write(a, method, runs):
    name = {"tfidf": "sklearn-tfidf", "fasttext": "fasttext"}[method]
    r = {"method": name, "task": a.task, "threads": a.threads,
         "test": float(np.mean([x["test"] for x in runs])), "test_std": float(np.std([x["test"] for x in runs])),
         "validation": float(np.mean([x["validation"] for x in runs])),
         "train_sec": float(np.mean([x["train_sec"] for x in runs])), "runs": runs}
    out = ROOT / "results" / "probe" / name / f"{a.task}__{method}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(r, indent=1))
    print(json.dumps({k: v for k, v in r.items() if k != "runs"}), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=list(TASKS))
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--method", default="tfidf", choices=["tfidf", "fasttext"])
    main(ap.parse_args())
