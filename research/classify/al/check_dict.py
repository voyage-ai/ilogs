"""Exactness check of the imodelsX n-gram dictionary (imodelsx.auglinear.fastdict) on task test splits.

Random per-n-gram scores over each task's train n-grams; the compiled scorer (str path and UTF-8 bytes path) must
match a plain Python tokenizer + dict (fastdict.reference) on every document.

Usage: python -m al.check_dict [tasks...] [--n 5000]
"""

import argparse

import numpy as np
from imodelsx.auglinear import fastdict as fd_mod
from imodelsx.auglinear.fast import count_ngrams

from al.tasks import load_split


def check(task: str, C: int = 3, n: int | None = None) -> bool:
    grams = count_ngrams(load_split(task, "train")[0])[0]  # the train n-grams, as AugLinear(fast_inference=True) keeps
    rng = np.random.default_rng(0)
    coef = rng.standard_normal((len(grams), C)).astype(np.float32)
    const = rng.standard_normal(C).astype(np.float32)
    texts = load_split(task, "test")[0][:n]
    fd = fd_mod.FastDict(grams, coef, const)
    ref, nr = fd_mod.reference(texts, grams, coef, const)
    assert fd_mod.STR_OK, "str layout check failed: the in-place str path would not be tested"
    ok = True
    for name, (fast, nf) in (("str", fd.score(texts)), ("utf8", fd.score_bytes(*fd_mod.to_buffer(texts)))):
        same_n = int((nf == nr).sum())
        err = float(np.abs(fast - ref).max() / (np.abs(ref).max() + 1e-9))
        print({"task": task, "path": name, "docs": len(texts), "dict_ngrams": len(grams),
               "n_seen_equal": f"{same_n}/{len(texts)}", "max_rel_err": err}, flush=True)
        ok &= same_n == len(texts) and err < 1e-3
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tasks", nargs="*", default=["fineweb_edu"])
    ap.add_argument("--n", type=int, default=None)
    a = ap.parse_args()
    ok = fd_mod._check_fold()
    for t in a.tasks:
        ok &= check(t, n=a.n)
    print("ALL OK" if ok else "MISMATCH")
