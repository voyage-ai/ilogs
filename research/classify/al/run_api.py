"""One task end to end through the imodelsX API (pip install imodelsx): fine-tune the encoder on n-gram bags, embed
the train n-grams, fit the linear model, compile the n-gram dictionary, and score validation and test documents
with the dictionary only (no LM at test time).

The linear model follows the Luxical 2.0 probe protocol (embeval trainer: AdamW, batch 4,096, early stopping with
patience 10 on validation loss, 3 seeds; multi-label threshold tuned on validation), passed to imodelsX as
`linear_model`. Learning rates 1e-2, 3e-3, 1e-3 are refit on the stored features (AugLinear.fit_linear); report 01
picks one per task on validation (al.select).

Writes results/probe/<out>/<task>__linear__<tag>.json (tags len, len_lr3e-3, len_lr1e-3) and
results/api/<out>/<task>.json (timings, cost, inference speed).

Usage: python -m al.run_api --task goemotions --model qwen3-emb-0.6b --out qwen3-emb-0.6b-bag-api \\
           --finetune ngram_bags --ft-lr 5e-5 [--optim adamw8bit]
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.base import BaseEstimator

import embeval.tasks.binary_classification.eval as bin_eval
import embeval.tasks.multiclass_classification.eval as mc_eval
import embeval.tasks.multilabel_classification.eval as ml_eval
from embeval.small_nn_modeling import TrainConfig
from imodelsx import AugLinearClassifier

from al.probe import DEVICE, MAX_EPOCHS, PATIENCE, LinearHead, OnDevice
from al.tasks import TASKS, load_split

ROOT = Path(__file__).resolve().parents[1]
MODELS = {  # key -> (HF id, token pooling, Matryoshka dims kept)
    "qwen3-emb-0.6b": ("Qwen/Qwen3-Embedding-0.6B", "last", None),
    "qwen3-emb-4b": ("Qwen/Qwen3-Embedding-4B", "last", 1024),
}
LRS = {"len": 1e-2, "len_lr3e-3": 3e-3, "len_lr1e-3": 1e-3}
SEEDS = (0, 1, 2)
MOD = {"binary": bin_eval, "multiclass": mc_eval, "multilabel": ml_eval}


class EmbevalLinear(BaseEstimator):
    """Linear layer trained by the embeval probe trainer (the Luxical 2.0 protocol), as an imodelsX linear_model."""

    def __init__(self, kind="multiclass", lr=1e-2, seed=0):
        self.kind = kind
        self.lr = lr
        self.seed = seed

    def fit(self, X, y, eval_set=None):
        Xv, yv = eval_set
        cast = (lambda a: np.asarray(a, np.int64)) if self.kind == "multiclass" else (lambda a: np.asarray(a, np.float32))
        out = 1 if self.kind == "binary" else (int(np.max(y)) + 1 if self.kind == "multiclass" else y.shape[1])
        model = OnDevice(LinearHead(X.shape[1], out, self.seed), DEVICE, out)
        cfg = TrainConfig(num_epochs=MAX_EPOCHS, optimizer_lr=self.lr, optimizer_weight_decay=0.0,
                          batch_size=min(4096, len(X) // 4), seed=self.seed, early_stopping_patience=PATIENCE)
        r = MOD[self.kind].train(config=cfg, model=model, X=X, y=cast(y), X_val=Xv, y_val=cast(yv))
        self.epochs_ = r.epochs_trained
        self.coef_ = model.inner.lin.weight.detach().cpu().numpy().astype(np.float64)
        self.intercept_ = model.inner.lin.bias.detach().cpu().numpy().astype(np.float64)
        return self


def targets(task, ys, labels=None):
    """Targets as imodelsX takes them: 0/1 (binary), label strings (multiclass), 0/1 matrix (multi-label, labels
    from train as in embeval)."""
    kind = TASKS[task][0]
    if kind == "binary":
        return np.asarray(ys, np.float32), None
    if kind == "multiclass":
        return np.asarray(ys, dtype=object).astype(str), None
    labels = labels or tuple(sorted({l for y in ys for l in y}))
    return ml_eval.encode_label_lists(ys, labels, "labels"), labels


def score(task, m, texts, y, thr=None):
    """Metric of Table 2 from the dictionary's scores; multi-label: threshold chosen on validation (thr=None)."""
    kind = TASKS[task][0]
    s = m.decision_function(texts)
    if kind == "binary":
        return bin_eval.binary_classification_gini(y.astype(np.int32), s), None
    if kind == "multiclass":
        idx = np.searchsorted(m.classes_, y)
        ok = (idx < len(m.classes_)) & (m.classes_[np.minimum(idx, len(m.classes_) - 1)] == y)
        idx = np.where(ok, idx, -1)  # labels unseen in train count as errors
        return mc_eval.multiclass_scores(idx, s.argmax(1), len(m.classes_))[0], None
    p = 1 / (1 + np.exp(-s))
    thr = ml_eval.choose_decision_threshold(y, p) if thr is None else thr
    return ml_eval._score_split(y, p, thr)[0], thr


def main(a):
    hf, pool, dim = MODELS[a.model]
    kind = TASKS[a.task][0]
    (Xtr, ytr), (Xva, yva), (Xte, yte) = (load_split(a.task, s) for s in ("train", "validation", "test"))
    ytr, labels = targets(a.task, ytr)
    yva, _ = targets(a.task, yva, labels)
    yte, _ = targets(a.task, yte, labels)
    ft = None if a.finetune == "none" else a.finetune
    # fine-tuning settings of report 01: bags get at least 600 steps; documents one epoch at lr 3e-5, 256 tokens
    ft_lr = a.ft_lr if a.ft_lr else (3e-5 if ft == "documents" else 5e-5)
    min_steps = 600 if ft == "ngram_bags" else 0
    m = AugLinearClassifier(
        checkpoint=hf, ngrams=2, all_ngrams=True, fast_inference=True, min_frequency=a.min_frequency, ngram_pooling=a.ngram_pooling,
        embedding_pooling=pool, embedding_dim=dim, embedding_prefix="", finetune=ft,
        finetune_kwargs=dict(**json.loads(a.ft_kwargs), epochs=a.ft_epochs, lr=ft_lr, batch_size=a.ft_bs, bag_size=64, min_steps=min_steps, optimizer=a.optim, max_length=256,
                             grad_checkpointing=a.grad_ckpt or a.task == "language_id", compile=True),  # as in report 01's runs
        linear_model=EmbevalLinear(kind, LRS["len"], 0), random_state=a.seed)
    t0 = time.time()
    m.fit(Xtr, ytr, eval_set=(Xva, yva))
    fit_sec = time.time() - t0
    out_dir = ROOT / "results" / "probe" / a.out
    out_dir.mkdir(parents=True, exist_ok=True)
    lin_sec = 0.0
    lrs = LRS if a.ngram_pooling == "mean" else {"sum": LRS["len"]}  # sum pooling: report 01 row 1 (lr 1e-2 only)
    for tag, lr in lrs.items():
        runs = []
        for seed in SEEDS:
            t1 = time.time()
            m.fit_linear(EmbevalLinear(kind, lr, seed), eval_set=(Xva, yva))
            lin_sec += time.time() - t1
            v, thr = score(a.task, m, Xva, yva)
            t, _ = score(a.task, m, Xte, yte, thr)
            runs.append({"seed": seed, "validation": float(v), "test": float(t), "epochs": m.linear.epochs_})
        r = {"head": "linear", "lr": lr, "norm": "len" if a.ngram_pooling == "mean" else "sum", "standardize": True, "emb": a.out, "task": a.task,
             "test": float(np.mean([x["test"] for x in runs])), "test_std": float(np.std([x["test"] for x in runs])),
             "validation": float(np.mean([x["validation"] for x in runs])), "runs": runs, "via": "imodelsx",
             "dim": int(m.ngram_embs_.shape[1])}
        (out_dir / f"{a.task}__linear__{tag}.json").write_text(json.dumps(r, indent=1))
        print(json.dumps({k: v for k, v in r.items() if k != "runs"}), flush=True)
    # inference speed of the compiled dictionary on the test texts (this node's CPUs, all threads)
    m.decision_function(Xte[:2000])
    t1 = time.time()
    m.decision_function(Xte)
    inf_sec = time.time() - t1
    mib = sum(len(t.encode()) for t in Xte) / 2**20
    info = {"task": a.task, "model": a.model, "finetune": ft, "ft_lr": ft_lr, "ngram_pooling": a.ngram_pooling, "optim": a.optim, "ft_kwargs": json.loads(a.ft_kwargs), "seed": a.seed, "ft_epochs": a.ft_epochs, "min_frequency": a.min_frequency,
            "n_train": len(Xtr), "n_ngrams": len(m.ngrams_list_), "timings_sec": m.timings_, "fit_sec": fit_sec,
            "refit_9_linear_sec": lin_sec, "finetune_info": getattr(m, "finetune_info_", None),
            "test_mib": mib, "test_inference_sec": inf_sec, "gpus": torch.cuda.device_count()}
    d = ROOT / "results" / "api" / a.out
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{a.task}.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=list(TASKS))
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--finetune", default="ngram_bags", choices=["none", "ngram_bags", "documents"])
    ap.add_argument("--ft-lr", type=float, default=None, help="default 5e-5 (n-gram bags), 3e-5 (documents)")
    ap.add_argument("--ngram-pooling", default="mean", choices=["mean", "sum"])
    ap.add_argument("--ft-bs", type=int, default=128)
    ap.add_argument("--optim", default="adamw", choices=["adamw", "adamw8bit"])
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--ft-epochs", type=float, default=1.0, help="passes over the train documents when fine-tuning")
    ap.add_argument("--min-frequency", type=int, default=1, help="drop n-grams seen fewer times in train")
    ap.add_argument("--seed", type=int, default=0, help="fine-tuning seed (n-gram sampling, head init)")
    ap.add_argument("--ft-kwargs", default="{}", help="JSON of extra finetune_encoder arguments")
    main(ap.parse_args())
