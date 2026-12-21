"""Effect of training on synthetic pairs: the same ilogs-classifier member fitted without and with them, AUC on the dev and
test halves (all rows and unseen-dataset rows), mean over categories, plus AUC on the held-out synthetic contrast pairs
(n-grams never trained on; sc.synth_targeted). No choice is made here, so test numbers are only reported.

Usage: SC_V3=1 python -m sc.syn_effect --name syn20w2 base@tag:with@tag [base2@tag2:with2@tag2 ...]
Writes results/safety_syn_effect<SUF>/<name>.json.
"""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from sc.augx import CATS, dev_mask, load
from sc.augx_ens import OUT
from sc.augx_fit import DICTS
from sc.sources import license_family
from sc.synth import SYNTH

PARTS = ("dev", "dev_unseen", "test", "test_unseen")
RES = OUT.parent / OUT.name.replace("safety_augx_ens", "safety_syn_effect")


def contrast_auc(member, cat, waves=None):
    """AUC on the synthetic contrast pairs, scored with the member's dictionary (sc.augx_bench.build)."""
    f = SYNTH / f"targeted_{cat}.parquet"
    if not f.exists():
        return None
    s = pd.read_parquet(f)
    s = s[(s.split == "contrast") & (s.wave.isin(waves) if waves else True)]
    if s.label.nunique() < 2:
        return None
    from sc.augx_bench import build
    score, *_ = build([member], cat)
    return float(roc_auc_score(s.label, score(list(s.text))))


def main(pairs, name, waves=None):
    out = {"pairs": {}}
    for p in pairs:
        base, syn = p.split(":")
        per = {}
        for c in CATS:
            if not all((DICTS / m / f"{c}.npz").exists() for m in (base, syn)):
                continue  # member not fitted for this category
            fit, _, ev = load(c, 64)
            fams = {license_family(x) for x in fit.source.unique()}
            un = ~ev.source.map(license_family).isin(fams).values
            d, y = dev_mask(ev), ev.label.values
            M = {"dev": d, "dev_unseen": d & un, "test": ~d, "test_unseen": ~d & un}
            r = {}
            for k, m in (("without", base), ("with", syn)):
                s = np.load(DICTS / m / f"{c}.npz", allow_pickle=True)["eval_scores"]
                r[k] = {q: (float(roc_auc_score(y[M[q]], s[M[q]])) if len(set(y[M[q]])) == 2 else None) for q in PARTS}
                r[k]["contrast"] = contrast_auc(m, c, waves)
            per[c] = r
            print(c, {k: {q: round(100 * v, 1) for q, v in r[k].items() if v is not None} for k in r}, flush=True)
        mean = {k: {q: float(np.mean([per[c][k][q] for c in per if per[c][k][q] is not None]))
                    for q in PARTS + ("contrast",)} for k in ("without", "with")}
        out["pairs"][p] = {"per_cat": per, "mean": mean, "contrast_waves": waves}
        print(p, {k: {q: round(100 * v, 2) for q, v in mean[k].items()} for k in mean}, flush=True)
    RES.mkdir(parents=True, exist_ok=True)
    (RES / f"{name}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pairs", nargs="+")
    ap.add_argument("--name", required=True)
    ap.add_argument("--contrast-waves", type=int, nargs="*", help="score only these waves' contrast pairs (default all)")
    a = ap.parse_args()
    main(a.pairs, a.name, a.contrast_waves)
