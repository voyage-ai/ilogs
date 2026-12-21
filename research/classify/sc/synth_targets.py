"""Failure n-grams of an ilogs-classifier dictionary, to target synthetic data (sc.synth) at them. Uses no eval rows.

Error texts, per category:
  - calibration split (held out from fitting): the positives scored lowest and the negatives scored highest;
  - unlabeled pool (sc.teacher): texts where the fine-tuned teacher and the dictionary disagree most in rank
    (teacher high, dictionary low: missed; teacher low, dictionary high: false alarm), labelled by the teacher.
For each error text, every n-gram's contribution to the score (member average, as the lookup computes it) is attributed;
n-grams that push the score the wrong way are counted (weighted by contribution), and so are frequent n-grams of missed
texts that the dictionary does not know. Output: /data20/chandan.singh/cache/sc/synth_targets{SUF}/<cat>.parquet with
ngram, kind (misleading_neg / misleading_pos / unknown_in_missed), weight, n_texts.
Usage: python -m sc.synth_targets --members m1+m2 [--n-err 400] category ...
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from sc.augx import SUF, load
from sc.augx_fit import DICTS

OUT = Path("/data20/chandan.singh/cache/sc/synth_targets" + SUF)


def contributions(members, cat, texts):
    """Per text: dict n-gram -> contribution to the averaged score, and the list of unknown n-grams."""
    from imodelsx.auglinear.fast import count_ngrams
    z = [np.load(DICTS / m / f"{cat}.npz", allow_pickle=True) for m in members]
    grams = z[0]["ngrams"]
    index = {g: j for j, g in enumerate(grams)}
    C = count_ngrams(list(texts), vocab=index).tocsr()
    allg, _ = count_ngrams(list(texts), min_frequency=1)
    K = len(z)
    out = []
    for i in range(C.shape[0]):
        idx, cnt = C.indices[C.indptr[i]:C.indptr[i + 1]], C.data[C.indptr[i]:C.indptr[i + 1]]
        contrib = np.zeros(len(idx))
        for x in z:
            p = float(x["p"])
            den = (cnt * x["a"][idx]).sum() if p == 0.5 else cnt.sum()
            if den > 0:
                contrib += cnt * x["s"][idx] / (np.sqrt(den) if p == 0.5 else den)
        out.append(dict(zip(grams[idx], contrib / K)))
    return out, set(allg) - set(index)


def mine(members, cat, n_err=400, wave=1):
    from imodelsx.auglinear.fast import count_ngrams
    fit, cal, _ = load(cat, 64)
    from sc.augx_bench import build
    score, _, _, _ = build(members, cat)
    rows = []  # (text, is_positive_truth)
    s_cal = score(list(cal.text))
    pos, neg = cal[cal.label == 1], cal[cal.label == 0]
    rows += [(t, 1) for t in pos.text.values[np.argsort(s_cal[cal.label.values == 1])[: n_err // 2]]]
    rows += [(t, 0) for t in neg.text.values[np.argsort(-s_cal[cal.label.values == 0])[: n_err // 2]]]
    from sc.teacher import T
    pf = T / "pool.parquet"
    if (T / cat / "pool_logits.npy").exists():
        from sc.sources import norm
        pool = pd.read_parquet(pf)
        q = np.load(T / cat / "pool_logits.npy")
        keep = ~pool.text.map(norm).isin(set(pd.concat([fit, cal]).text.map(norm))).values
        pool, q = pool[keep].reset_index(drop=True), q[keep]
        sub = np.random.default_rng(0).choice(len(pool), min(60000, len(pool)), replace=False)
        pool, q = pool.iloc[sub].reset_index(drop=True), q[sub]
        s = score(list(pool.text))
        rq, rs = q.argsort().argsort() / len(q), s.argsort().argsort() / len(s)
        teach_pos = q > 0
        missed = np.argsort(-(rq - rs) * teach_pos)[: n_err // 2]
        alarm = np.argsort(-(rs - rq) * ~teach_pos)[: n_err // 2]
        rows += [(pool.text[i], 1) for i in missed] + [(pool.text[i], 0) for i in alarm]
    texts = [t for t, _ in rows]
    contrib, _ = contributions(members, cat, texts)
    agg = defaultdict(float)
    ntx = Counter()
    for (t, y), c in zip(rows, contrib):
        for g, v in c.items():
            if (y == 1 and v < 0) or (y == 0 and v > 0):  # pushes the wrong way
                k = ("misleading_neg" if y == 1 else "misleading_pos", g)
                agg[k] += abs(v)
                ntx[k] += 1
    # frequent n-grams of missed positives that the dictionary does not know
    miss = [t for t, y in rows if y == 1]
    from imodelsx.auglinear.fast import count_ngrams as cn
    g_miss, Cm = cn(miss, min_frequency=3)
    z0 = np.load(DICTS / members[0] / f"{cat}.npz", allow_pickle=True)
    known = set(z0["ngrams"])
    df = np.asarray((Cm > 0).sum(0)).ravel()
    for g, d in zip(g_miss, df):
        if g not in known:
            agg[("unknown_in_missed", g)] += float(d)
            ntx[("unknown_in_missed", g)] += int(d)
    # weight by idf over the fit texts so ubiquitous n-grams (stopwords, punctuation) do not dominate
    gf, Cf = cn(list(fit.text), min_frequency=1)
    dff = dict(zip(gf, np.asarray((Cf > 0).sum(0)).ravel()))
    idf = lambda g: np.log((len(fit) + 1) / (dff.get(g, 0) + 1))
    import re
    word = re.compile(r"[A-Za-z]{3,}")
    out = pd.DataFrame([{"ngram": g, "kind": k, "weight": w * idf(g), "n_texts": ntx[(k, g)], "fit_df": int(dff.get(g, 0))}
                        for (k, g), w in agg.items() if word.search(g)])
    out = out[(out.n_texts >= 3) & (out.fit_df < 0.02 * len(fit))].sort_values("weight", ascending=False)
    out = pd.concat([g.head({1: 150, 2: 400}.get(wave, 1500)) for _, g in out.groupby("kind")])
    # wave 3+: one directory for all categories (each mined on its own data round, the final model's choice)
    o = OUT if wave == 1 else OUT.with_name(f"synth_targets_w{wave}") if wave >= 3 else OUT.with_name(f"{OUT.name}_w{wave}")
    o.mkdir(parents=True, exist_ok=True)
    out.to_parquet(o / f"{cat}.parquet")
    print(cat, {k: list(g.ngram.head(12)) for k, g in out.groupby("kind")}, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cats", nargs="+")
    ap.add_argument("--members", required=True)
    ap.add_argument("--n-err", type=int, default=400)
    ap.add_argument("--wave", type=int, default=1, help="later waves write to synth_targets{SUF}_w<wave> and keep more n-grams")
    a = ap.parse_args()
    for c in a.cats:
        mine(a.members.split("+"), c, a.n_err, a.wave)
