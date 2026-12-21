"""Text normalization ablation for the final ilogs-classifier lookups: lowercase or stem (Snowball) every token.

No refit: each member dictionary is folded onto normalized keys (n-grams whose tokens normalize to the same key are
merged, scores s and idf weights a averaged with weight 1 + document frequency in the category's fit texts), and texts
are normalized the same way before the lookup. Scored on dev/test (all rows and unseen-dataset rows), and timed on the
eval texts against the unnormalized lookup in the same process (normalization time included).

  SC_V3=1 python -m sc.norm toxicity     # writes results/safety_norm<SUF>/<cat>.json
"""
import json
import sys
import time

import numpy as np
from sklearn.metrics import roc_auc_score

from sc.augx import SUF, dev_mask, load
from sc.sources import license_family
from sc.wsp import ROOT, load_members, scorer

RES = ROOT / "results" / f"safety_norm{SUF}"


def normalizers():
    import Stemmer
    from imodelsx.auglinear.fastdict import TOKEN_RE
    st = Stemmer.Stemmer("english")
    cache = {}

    def stem_tok(t):
        r = cache.get(t)
        if r is None:
            r = cache[t] = st.stemWord(t.lower())
        return r

    def stem_text(x):  # tokens re-joined by spaces: FastDict tokenizes the result into the same tokens
        return " ".join(stem_tok(t) for t in TOKEN_RE.findall(x))
    return {"lower": (str.lower, str.lower),
            "stem": (lambda k: " ".join(stem_tok(t) for t in k.split(" ")), stem_text)}


def fold(g, z, df, key):
    keys = [key(x) for x in g]
    uk, inv = np.unique(np.array(keys, dtype=object), return_inverse=True)
    w = 1.0 + df
    W = np.bincount(inv, weights=w, minlength=len(uk))
    z2 = []
    for x in z:
        y = dict(x)
        y["s"] = np.bincount(inv, weights=w * x["s"], minlength=len(uk)) / W
        if "a" in x:
            y["a"] = (np.bincount(inv, weights=w * x["a"], minlength=len(uk)) / W).astype(x["a"].dtype)
        z2.append(y)
    return np.array(list(uk), dtype=object), z2


def timed(f, texts, reps=3):
    f(texts[:1000])  # warm up (numba compile, caches)
    best = 1e9
    for _ in range(reps):
        t = time.perf_counter()
        out = f(texts)
        best = min(best, time.perf_counter() - t)
    return out, best


def main(cat):
    from imodelsx.auglinear.fast import count_ngrams
    g, z = load_members(cat)
    fit, _, ev = load(cat, 64)
    df = np.asarray((count_ngrams(list(fit.text), vocab={x: j for j, x in enumerate(g)}) > 0).sum(0)).ravel()
    fams = {license_family(x) for x in fit.source.unique()}
    un = ~ev.source.map(license_family).isin(fams).values
    d, y = dev_mask(ev), ev.label.values
    M = {"dev": d, "dev_unseen": d & un, "test": ~d, "test_unseen": ~d & un}
    texts = list(ev.text)
    auc = lambda s: {q: (float(roc_auc_score(y[m], s[m])) if len(set(y[m])) == 2 else None) for q, m in M.items()}
    base = scorer(g, z)
    s0, t0 = timed(base, texts)
    out = {"category": cat, "n_texts": len(texts), "n_ngrams": int(len(g)),
           "none": {"auc": auc(s0), "sec": t0, "n_ngrams": int(len(g))}}
    for name, (key, norm) in normalizers().items():
        g2, z2 = fold(g, z, df, key)
        sc = scorer(g2, z2)
        s, t = timed(lambda xs: sc([norm(x) for x in xs]), texts)
        _, tn = timed(lambda xs: [norm(x) for x in xs], texts)
        out[name] = {"auc": auc(s), "sec": t, "sec_normalize": tn, "n_ngrams": int(len(g2))}
        print(cat, name, f"{len(g2):,} keys", {q: round(100 * (out[name]["auc"][q] - out["none"]["auc"][q]), 2)
                                                 for q in M if out["none"]["auc"][q] is not None},
              f"time x{t / t0:.2f}", flush=True)
    RES.mkdir(parents=True, exist_ok=True)
    (RES / f"{cat}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
