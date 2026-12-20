"""Eval scores of the baselines on the capped data (Table 3 setting), saved for dev/test comparisons with Aug-Linear
ensembles (sc.augx_ens). Same fits as sc.train (TF-IDF, fastText, Luxical-Two + MLP).
Writes /data20/chandan.singh/cache/sc/base_scores/<method>/<category>.npy.
Usage: python -m sc.base_scores [category ...]
"""
import sys
from pathlib import Path

import numpy as np

from sc.augx import CATS, load
from sc.train import fit_fasttext, fit_luxical, fit_tfidf

from sc.augx import SUF
OUT = Path("/data20/chandan.singh/cache/sc/base_scores" + SUF)

if __name__ == "__main__":
    for c in sys.argv[1:] or CATS:
        fit, cal, ev = load(c, 64)
        for name, f in (("tfidf", fit_tfidf), ("fasttext", fit_fasttext), ("luxical-two", fit_luxical)):
            (OUT / name).mkdir(parents=True, exist_ok=True)
            np.save(OUT / name / f"{c}.npy", np.asarray(f(fit, cal)(ev.text), np.float64))
        print(c, "saved", flush=True)
