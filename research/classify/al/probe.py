"""Classification probes on frozen embeddings, following Luxical 2.0 Appendix D.1.

head="mlp":    the paper's protocol, via the luxical repo's embeval (2-hidden-layer ReLU MLP, width 384,
               AdamW lr 1e-2, batch 4096, early stopping patience 10 on validation loss, 3 seeds; multilabel
               threshold tuned on validation on a 0.01 grid).
head="linear": Aug-Linear's linear model. Same embeval trainer and metrics, with the MLP swapped for a
               single nn.Linear on standardized features (Aug-Linear standardizes the summed n-gram
               embeddings before its logistic regression). Because the model is linear in the summed
               embeddings, it collapses to one coefficient per n-gram (Aug-Linear's cached form).
"""

import numpy as np
import pyarrow as pa
import torch
from torch import nn

import embeval.tasks.binary_classification.eval as bin_eval
import embeval.tasks.multiclass_classification.eval as mc_eval
import embeval.tasks.multilabel_classification.eval as ml_eval
from embeval.small_nn_modeling import TrainConfig
from al.tasks import TASKS

MAX_EPOCHS = 200
PATIENCE = 10


class OnDevice(nn.Module):
    """Runs the wrapped head on `device` while embeval feeds CPU batches and computes losses on CPU."""

    def __init__(self, inner: nn.Module, device: str, output_dim: int) -> None:
        super().__init__()
        self.inner = inner.to(device)
        self.device = device
        self.config = getattr(inner, "config", None) or _Cfg(output_dim)

    def forward(self, x):
        return self.inner(x.to(self.device, non_blocking=True)).cpu()


class _Cfg:
    def __init__(self, output_dim):
        self.output_dim = output_dim


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class LinearHead(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, seed: int) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.lin = nn.Linear(input_dim, output_dim)
        nn.init.normal_(self.lin.weight, std=input_dim**-0.5 * 0.01, generator=g)
        nn.init.zeros_(self.lin.bias)

    def forward(self, x):
        return self.lin(x)


def _table(X: np.ndarray, y, kind: str) -> pa.Table:
    emb = pa.FixedSizeListArray.from_arrays(pa.array(X.astype(np.float32).ravel()), X.shape[1])
    if kind == "binary":
        return pa.table({"embedding": emb, "label": pa.array(np.asarray(y, np.float32))})
    if kind == "multiclass":
        return pa.table({"embedding": emb, "label": pa.array([str(v) for v in y])})
    return pa.table({"embedding": emb, "labels": pa.array([list(map(str, v)) for v in y], pa.list_(pa.string()))})


def standardize(Xtr, *others):
    mu = Xtr.mean(0, dtype=np.float64).astype(np.float32)
    sd = Xtr.std(0, dtype=np.float64).astype(np.float32) + 1e-6
    return [(X - mu) / sd for X in (Xtr, *others)]


def run_probe(task: str, X: dict, y: dict, head: str = "mlp", seeds=(0, 1, 2), lr: float = 1e-2,
              weight_decay: float = 0.0, std: bool | None = None) -> dict:
    """X, y: dicts keyed by train/validation/test. Returns per-seed and mean test/validation metric."""
    kind = TASKS[task][0]
    if std is None:
        std = head == "linear"
    Xs = [X["train"], X["validation"], X["test"]]
    if std:
        Xs = standardize(*Xs)
    tabs = [_table(Xi, y[s], kind) for Xi, s in zip(Xs, ("train", "validation", "test"))]
    n_train = Xs[0].shape[0]
    bs = min(4096, n_train // 4)
    mod = {"binary": bin_eval, "multiclass": mc_eval, "multilabel": ml_eval}[kind]
    orig_build = mod.build_two_layer_relu
    runs = []
    try:
        for seed in seeds:
            if head == "linear":
                mod.build_two_layer_relu = lambda cfg, *, input_dim, output_dim, default_init_seed=0: OnDevice(
                    LinearHead(input_dim, output_dim, default_init_seed), DEVICE, output_dim)
            else:
                mod.build_two_layer_relu = lambda cfg, *, input_dim, output_dim, default_init_seed=0: OnDevice(
                    orig_build(cfg, input_dim=input_dim, output_dim=output_dim, default_init_seed=default_init_seed),
                    DEVICE, output_dim)
            cfg = TrainConfig(num_epochs=MAX_EPOCHS, optimizer_lr=lr, optimizer_weight_decay=weight_decay,
                              batch_size=bs, seed=seed, early_stopping_patience=PATIENCE)
            fn = {"binary": "evaluate_binary_classification", "multiclass": "evaluate_multiclass_classification",
                  "multilabel": "evaluate_multilabel_classification"}[kind]
            r = getattr(mod, fn)(train_embeddings=tabs[0], validation_embeddings=tabs[1], test_embeddings=tabs[2],
                                 train_config=cfg)
            runs.append(_metric(kind, r) | {"seed": seed, "epochs": r.epochs_trained})
    finally:
        mod.build_two_layer_relu = orig_build
    return {
        "device": DEVICE,
        "head": head, "lr": lr, "weight_decay": weight_decay, "standardize": std,
        "test": float(np.mean([r["test"] for r in runs])),
        "test_std": float(np.std([r["test"] for r in runs])),
        "validation": float(np.mean([r["validation"] for r in runs])),
        "runs": runs,
    }


def _metric(kind, r) -> dict:
    if kind == "binary":
        return {"test": r.gini_score_test, "validation": r.gini_score_validation}
    m = "macro_f1" if kind == "multiclass" else "micro_f1"
    return {"test": getattr(r, f"{m}_test"), "validation": getattr(r, f"{m}_validation")}
