"""The 8 Luxical 2.0 classification tasks (arXiv 2612.17639, Table 2 / Appendix D.1).

Splits are built by the unmodified luxical repo prepare scripts into ~/.cache/embeval_tasks/<task>/
(a symlink into /data20). StackOverflow Tags is built from an approximate StackSample (see
scripts/build_stacksample_approx.py) because Kaggle StackSample is not mirrored.
"""

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

CACHE = Path.home() / ".cache" / "embeval_tasks"
WORK = Path("/data20/chandan.singh/cache/aug-linear")
SPLITS = ("train", "validation", "test")

# task -> (task type, metric name as in Table 2)
TASKS = {
    "fineweb_edu": ("binary", "Gini"),
    "amazon_products": ("multiclass", "Macro-F1"),
    "arxiv_subject": ("multiclass", "Macro-F1"),
    "language_id": ("multiclass", "Macro-F1"),
    "programming_language_id": ("multiclass", "Macro-F1"),
    "book_genres": ("multilabel", "Micro-F1"),
    "goemotions": ("multilabel", "Micro-F1"),
    "stackoverflow_tags": ("multilabel", "Micro-F1"),
}
TASK_NAMES = {
    "fineweb_edu": "Binarized FineWeb-Edu",
    "amazon_products": "Amazon Products",
    "arxiv_subject": "arXiv Subject",
    "language_id": "Language ID",
    "programming_language_id": "Prog. Language ID",
    "book_genres": "Book Genres",
    "goemotions": "GoEmotions",
    "stackoverflow_tags": "StackOverflow Tags",
}


def available_tasks() -> list[str]:
    return [t for t in TASKS if all((CACHE / t / f"{s}.parquet").exists() for s in SPLITS)]


def load_split(task: str, split: str) -> tuple[list[str], list]:
    """Return (texts, targets). Targets: float 0/1 (binary), str (multiclass), list[str] (multilabel)."""
    t = pq.read_table(CACHE / task / f"{split}.parquet", columns=["text", "target"])
    texts = t["text"].to_pylist()
    target = t["target"].to_pylist()
    if TASKS[task][0] == "binary":
        target = list(np.asarray(target, dtype=np.float32))
    return texts, target
