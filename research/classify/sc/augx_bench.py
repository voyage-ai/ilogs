"""Inference benchmark for Aug-Linear candidates, as we iterate (one job, one node, same process for every method).

Every candidate is an equal-weight average of saved member dictionaries (sc.augx_fit --save-dict) with the same n-gram
keys. Members with idf weights and p = 0.5 share their weights a_g, so any such average folds into one FastDict lookup with
at most 3 values per n-gram: [sum of idf members' s_g, sum of mean members' s_g, a_g]; score = (sum of constants +
S_idf / sqrt(A) + S_mean / n_seen) / K. A single member needs 2 or 1 values. The script checks the lookup reproduces the
averaged member scores, then times scoring the category's eval texts (best of 3 after a warm-up) on this process's CPUs.
The baselines (TF-IDF, fastText, Luxical-Two; default settings) are refit and timed in the same process.

Usage: python -m sc.augx_bench --cands "m1+m2+m3,m4" [--cap 64] [--no-baselines] category ...
Writes results/safety{SUF}_cap{cap}_bench/<category>.json: {candidate: {auc, mib_s, entries, cols, max_err}, ...}.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from sc.augx import SUF, load
from sc.augx_fit import DICTS

ROOT = Path(__file__).resolve().parents[1] / "results"


def timed(score, texts):
    score(texts[:200])
    ts = []
    for _ in range(3):
        t0 = time.time()
        s = score(texts)
        ts.append(time.time() - t0)
    return np.asarray(s, np.float64), min(ts)


def build(members, cat):
    from imodelsx.auglinear.fastdict import FastDict
    z = [np.load(DICTS / m / f"{cat}.npz", allow_pickle=True) for m in members]
    g = z[0]["ngrams"]
    for x in z[1:]:
        assert np.array_equal(x["ngrams"], g)
    idf = [x for x in z if float(x["p"]) == 0.5]
    mean = [x for x in z if float(x["p"]) == 1.0]
    assert len(idf) + len(mean) == len(z)
    for x in idf[1:]:
        assert np.allclose(x["a"], idf[0]["a"])
    cols = ([sum(x["s"] for x in idf), idf[0]["a"]] if idf else []) + ([sum(x["s"] for x in mean)] if mean else [])
    fd = FastDict(list(g), np.stack(cols, 1).astype(np.float32), np.zeros(len(cols), np.float32), mean=False)
    const = sum(float(x["const"]) for x in z)
    K = len(z)
    ref = sum(x["eval_scores"] for x in z) / K

    def score(texts):
        o, n = fd.score(texts)
        s = np.full(len(texts), const, np.float64)
        if idf:
            A = o[:, 1]
            s += np.where(A > 0, o[:, 0] / np.sqrt(np.maximum(A, 1e-12)), 0.0)
        if mean:
            s += np.where(n > 0, o[:, -1] / np.maximum(n, 1), 0.0)
        return s / K
    return score, ref, len(g), len(cols)


def main(cands, cat, cap, baselines, out_dir=None, tuned=False):
    fit, cal, ev = load(cat, cap)
    texts, y = list(ev.text), ev.label.values
    mib = sum(len(t.encode()) for t in texts) / 2 ** 20
    out = {"category": cat, "eval_mib": mib, "cands": {}}
    for c in cands:
        score, ref, n, k = build(c.split("+"), cat)
        s, sec = timed(score, texts)
        out["cands"][c] = {"auc": float(roc_auc_score(y, s)), "mib_s": mib / sec, "entries": n, "cols": k,
                           "max_err": float(np.max(np.abs(s - ref)))}
        print(f"{cat} {c}: AUC {out['cands'][c]['auc']:.4f} {mib / sec:.0f} MiB/s ({n:,} entries, {k} values; "
              f"|lookup-ref| {out['cands'][c]['max_err']:.1e})", flush=True)
    if baselines:
        from sc.train import METHODS
        out["baselines"] = {}
        out["baselines_version"] = "tuned" if tuned else "default"  # --tuned: the tuned versions (the picked recipe since 2026-12-22)
        for name in ("tfidf", "fasttext", "luxical-two"):
            f = METHODS[name + "-tuned" if tuned else name]
            s, sec = timed(f(fit, cal), texts)
            out["baselines"][name] = {"auc": float(roc_auc_score(y, s)), "mib_s": mib / sec}
            print(f"{cat} {name}: {mib / sec:.1f} MiB/s", flush=True)
    d = ROOT / (out_dir or (f"safety{SUF}_cap{cap}_bench" if cap else f"safety{SUF}_bench"))
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{cat}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cats", nargs="+")
    ap.add_argument("--cands", required=True, help="comma-separated; members of an average joined with +")
    ap.add_argument("--cap", type=int, default=64)
    ap.add_argument("--no-baselines", action="store_true")
    ap.add_argument("--tuned", action="store_true", help="time the tuned baselines (sc.train *-tuned) instead of the defaults")
    ap.add_argument("--out", help="results/ subdirectory to write to (default safety<SUF>_cap<cap>_bench)")
    a = ap.parse_args()
    for c in a.cats:
        main(a.cands.split(","), c, a.cap, not a.no_baselines, a.out, a.tuned)


def export(cap, names):
    """Copy candidates of the bench files into per-method result files (results/safety{SUF}_cap{cap}/<name>/<cat>.json with
    auroc, eval_mib, eval_sec), for the report tables. names: {candidate: method name}."""
    d = ROOT / (f"safety{SUF}_cap{cap}_bench" if cap else f"safety{SUF}_bench")
    for f in sorted(d.glob("*.json")):
        b = json.loads(f.read_text())
        for c, name in names.items():
            r = b["cands"][c]
            o = ROOT / (f"safety{SUF}_cap{cap}" if cap else f"safety{SUF}") / name
            o.mkdir(parents=True, exist_ok=True)
            (o / f.name).write_text(json.dumps({"method": name, "category": b["category"], "members": c.split("+"),
                                                "auroc": r["auc"], "eval_mib": b["eval_mib"], "eval_sec": b["eval_mib"] / r["mib_s"],
                                                "dict_entries": r["entries"], "values_per_ngram": r["cols"],
                                                "lookup_max_abs_err": r["max_err"], "source": "sc.augx_bench"}, indent=1))
