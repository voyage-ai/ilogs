"""Improved Aug-Linear for the safety tables: the average of three frozen-encoder Aug-Linear models stored as ONE dictionary
lookup, scored and timed next to the baselines in the same process (same node, same CPUs).

Members (sc.augx_fit --save-dict, capped data of Table 3, no fine-tuning):
  I   frozen Qwen3-Embedding-0.6B with the category's task instruction; idf weights, sqrt-length normalization, lexical
      residual, FineWeb vocabulary (idf1-p05-resid-ext@cap64-frozen-instr)
  B   frozen Qwen3-Embedding-4B, same recipe (idf1-p05-resid-ext@cap64-4b-frozen)
  Im  as I with plain mean pooling (mean-resid-ext@cap64-frozen-instr)
All share the same n-gram keys, so one FastDict holds 3 values per n-gram: s_I + s_B, s_Im and the idf weight a; the
lookup also returns the number of known n-grams n. score = (2 c0 + (S_IB / A^0.5) + S_Im / n) / 3 with the constants
folded into c0 (A = sum of a over the text's known n-grams; texts with none score the constants).
Checks the lookup against the members' own eval scores, then times: this dictionary, TF-IDF, fastText and Luxical-Two
(each refit on the same capped training data) scoring the eval set, best of 3 after a warm-up.
Writes results/safety_cap64/auglinear-ens/<cat>.json and results/safety_cap64_timing/<cat>.json.
Usage: python -m sc.augx_final <category> [...]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from sc.augx import AUGX, SUF, load
from sc.augx_fit import DICTS

ROOT = Path(__file__).resolve().parents[1] / "results"
# rounds 6-7: picked on the dev half of the eval sets by sc.augx_ens (results/safety_augx_ens/best.json); the round-5 average
# (I = 0.6B+instruction, B = 4B, Im = 0.6B+instruction mean; picked on full eval means) is in results/safety_cap64/auglinear-ens-r5
import os
CAP = int(os.environ.get("AUGX_CAP", 64))  # 0: full text (Table 2 setting); members use the "full" tags
SET = f"cap{CAP}" if CAP else "full"
MEMBERS = {"I": f"idf1-p05-resid-ext@{SET}-4b-frozen-instr-v2", "B": f"idf1-p05-resid-ext@{SET}-frozen-instr2-v2",
           "Im": f"mean-resid-ext@{SET}-frozen-instr-v2"}


def build(cat):
    from imodelsx.auglinear.fastdict import FastDict
    z = {k: np.load(DICTS / v / f"{cat}.npz", allow_pickle=True) for k, v in MEMBERS.items()}
    g = z["I"]["ngrams"]
    for k in ("B", "Im"):
        assert np.array_equal(z[k]["ngrams"], g), k
    assert np.array_equal(z["I"]["a"], z["B"]["a"]) and float(z["I"]["p"]) == float(z["B"]["p"]) == 0.5 and float(z["Im"]["p"]) == 1.0
    coef = np.stack([z["I"]["s"] + z["B"]["s"], z["Im"]["s"], z["I"]["a"]], 1).astype(np.float32)
    fd = FastDict(list(g), coef, np.zeros(3, np.float32), mean=False)
    c_ib, c_m = float(z["I"]["const"]) + float(z["B"]["const"]), float(z["Im"]["const"])
    ref = (z["I"]["eval_scores"] + z["B"]["eval_scores"] + z["Im"]["eval_scores"]) / 3

    def score(texts):
        o, n = fd.score(texts)
        A = o[:, 2]
        ib = np.where(A > 0, o[:, 0] / np.sqrt(np.maximum(A, 1e-12)), 0.0)
        m = np.where(n > 0, o[:, 1] / np.maximum(n, 1), 0.0)
        return (c_ib + c_m + ib + m) / 3
    return score, ref, len(g)


def timed(score, texts):
    score(texts[:200])
    ts = []
    for _ in range(3):
        t0 = time.time()
        s = score(texts)
        ts.append(time.time() - t0)
    return np.asarray(s, np.float64), min(ts)


def main(cat):
    from sc.train import fit_fasttext, fit_luxical, fit_tfidf, split_train
    fit, cal, ev = load(cat, CAP)
    texts, y = list(ev.text), ev.label.values
    mib = sum(len(t.encode()) for t in texts) / 2**20
    score, ref, n_entries = build(cat)
    s, sec = timed(score, texts)
    err = float(np.max(np.abs(s - ref)))
    metas = [json.loads((AUGX / v.split("@")[1] / cat / "meta.json").read_text()) for v in MEMBERS.values()]
    r = {"method": "auglinear-ens", "category": cat, "cap_words": CAP or None, "members": MEMBERS, "auroc": float(roc_auc_score(y, s)),
         "auprc": float(average_precision_score(y, s)), "pos_rate": float(y.mean()), "eval_sec": sec, "eval_mib": mib,
         "dict_entries": n_entries, "lookup_max_abs_err": err,
         "embed_sec": {m["checkpoint"] + (" " + m["prefix"][:40] if m.get("prefix") else ""): m["timings_sec"]["embed"] for m in metas}}
    o = ROOT / (f"safety{SUF}_cap64" if CAP == 64 else f"safety{SUF}" + (f"_cap{CAP}" if CAP else "")) / "auglinear-ens"
    o.mkdir(parents=True, exist_ok=True)
    (o / f"{cat}.json").write_text(json.dumps(r, indent=1))
    timing = {"auglinear-ens": mib / sec}
    for name, f in (("tfidf", fit_tfidf), ("fasttext", fit_fasttext), ("luxical-two", fit_luxical)):
        sc_ = f(fit, cal)
        _, t = timed(sc_, texts)
        timing[name] = mib / t
    t = ROOT / ((f"safety{SUF}_cap{CAP}" if CAP else f"safety{SUF}") + "_timing")
    t.mkdir(parents=True, exist_ok=True)
    (t / f"{cat}.json").write_text(json.dumps({"category": cat, "eval_mib": mib, "mib_s": timing}, indent=1))
    print(f"{cat}: AUROC {r['auroc']:.4f} AUPRC {r['auprc']:.4f} |lookup-ref| {err:.1e} entries {n_entries:,} "
          + " ".join(f"{k} {v:.1f}" for k, v in timing.items()) + " MiB/s", flush=True)


if __name__ == "__main__":
    for c in sys.argv[1:]:
        main(c)
