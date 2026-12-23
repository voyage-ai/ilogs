"""Fit a probe on saved embeddings: results/probe/<emb>/<task>__<head>[__tag].json

Embeddings: WORK/emb/<emb>/<task>/<split>.npy (rows aligned with the task parquet; for Aug-Linear, sums over the
n-gram dictionary of train n-grams, from the earlier pipeline in al/legacy/embed_ngrams.py).
Usage: python -m al.run_probe --emb luxical-two --task arxiv_subject --head mlp
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from al.probe import run_probe
from al.tasks import SPLITS, WORK, load_split

RESULTS = Path(__file__).resolve().parents[1] / "results" / "probe"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--head", default="linear", choices=["linear", "mlp"])  # mlp: Luxical-Two baseline only
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--l2norm", action="store_true", help="L2-normalize embeddings before the probe")
    ap.add_argument("--norm", default="none", choices=["none", "len", "sqrt", "l2"],
                    help="len: divide the n-gram sum by the document's n-gram count (mean; keeps one coefficient per"
                         " n-gram); sqrt: divide by sqrt(count); l2: unit-normalize each document vector")
    ap.add_argument("--std", type=int, default=None, help="standardize features (default: on for linear head and"
                    " for Aug-Linear sums, off for Luxical as in the paper)")
    ap.add_argument("--feat", default="", help="feature suffix for all splits, e.g. _tfidf")
    ap.add_argument("--tag", default="")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    out = RESULTS / a.emb / f"{a.task}__{a.head}{'__' + a.tag if a.tag else ''}.json"
    if out.exists() and not a.force:
        print("exists", out)
        raise SystemExit
    # --emb a+b concatenates the per-n-gram vectors of several encoders (still one linear coefficient per n-gram)
    X, y = {}, {}
    for s in SPLITS:
        parts = []
        for e in a.emb.split("+"):
            d = WORK / "emb" / e / a.task
            f = d / f"{s}{a.feat}.npy"
            x = np.load(f).astype(np.float32)
            if a.l2norm or a.norm == "l2":
                x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-9
            elif a.norm in ("len", "sqrt"):
                n = np.maximum(np.load(d / f"{s}_len.npy"), 1).astype(np.float32)
                x /= (n if a.norm == "len" else np.sqrt(n))[:, None]
            parts.append(x)
        X[s] = np.concatenate(parts, 1) if len(parts) > 1 else parts[0]
        y[s] = load_split(a.task, s)[1]
    t0 = time.time()
    std = bool(a.std) if a.std is not None else (a.head == "linear" or not a.emb.startswith("luxical"))
    r = run_probe(a.task, X, y, head=a.head, lr=a.lr, weight_decay=a.wd, std=std)
    r |= {"emb": a.emb, "task": a.task, "feat": a.feat, "l2norm": a.l2norm, "norm": a.norm, "dim": int(X["train"].shape[1]),
          "probe_sec": time.time() - t0}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(r, indent=1))
    print(json.dumps({k: v for k, v in r.items() if k != "runs"}))
