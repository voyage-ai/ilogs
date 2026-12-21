"""Validation-selected probe results: for each (emb, head, family) pick, per task, the tag with the best validation score."""

import glob
import json
from pathlib import Path

from al.tasks import TASK_NAMES

RES = Path(__file__).resolve().parents[1] / "results" / "probe"
LR_TAGS = {"len": 1e-2, "len_lr3e-3": 3e-3, "len_lr1e-3": 1e-3}  # mean pooling, linear-head learning rates


def load(emb):
    out = {}
    for f in glob.glob(str(RES / emb / "*.json")):
        d = json.load(open(f))
        out[Path(f).stem.split("__", 1)[1]] = out.get(Path(f).stem.split("__", 1)[1], {}) | {d["task"]: d}
    return out


def select(emb, head="linear", tags=LR_TAGS):
    """-> {task: (test, validation, chosen tag)} using validation only."""
    P = load(emb)
    res = {}
    for t in TASK_NAMES:
        c = [(P[f"{head}__{g}"][t]["validation"], P[f"{head}__{g}"][t]["test"], g) for g in tags if t in P.get(f"{head}__{g}", {})]
        if c:
            v, te, g = max(c)
            res[t] = (te, v, g)
    return res


if __name__ == "__main__":
    for e in ["qwen3-emb-0.6b", "qwen3-emb-4b", "qwen3-emb-8b", "qwen3-emb-0.6b-ft", "qwen3-emb-0.6b-bag", "voyage-4-nano-ft"]:
        r = select(e)
        print(e.ljust(22), " ".join(f"{r[t][0]:.3f}" if t in r else "  -  " for t in TASK_NAMES),
              f"mean {sum(x[0] for x in r.values()) / len(r):.4f} ({len(r)})" if r else "", [r[t][2][4:] or "1e-2" for t in TASK_NAMES if t in r])


def select_multi(embs, head="linear", tags=LR_TAGS):
    """Per task, choose among several encoders (e.g. document- vs bag-fine-tuned) and learning rates on validation."""
    per = {e: select(e, head, tags) for e in embs}
    res = {}
    for t in TASK_NAMES:
        c = [(per[e][t][1], per[e][t][0], e + ":" + per[e][t][2]) for e in embs if t in per[e]]
        if c:
            v, te, g = max(c)
            res[t] = (te, v, g)
    return res
