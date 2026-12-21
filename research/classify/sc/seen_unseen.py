"""AUC on the two parts of each eval set (64-word setting, v1 data): rows from datasets that have a training split
("seen": their held-out test splits) and rows from datasets with no training split ("unseen"). Per category, then the
mean over the categories whose part has both classes. Scores: saved eval scores of each method (sc.base_scores,
sc.teacher, Aug-Linear member dictionaries, averaged as in sc.augx_ens).
Writes results/safety_seen_unseen.json.
"""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from sc.augx import CATS, load
from sc.augx_fit import DICTS
from sc.sources import license_family

ROOT = Path(__file__).resolve().parents[1] / "results"
B = Path("/data20/chandan.singh/cache/sc/base_scores")
AUG = {"auglinear-ens": json.loads((ROOT / "safety_augx_ens" / "r67.json").read_text())["members"],
       "auglinear-dist": ["idf1-p05-rext-ext-dist03@cap64-frozen-instr2-v2", "idf1-p05-rext-ext-dist@cap64-frozen-instr2-v2",
                          "mean-resid-ext@cap64-4b-frozen-instr2-v2"]}
BASE = ["tfidf", "fasttext", "luxical-two", "teacher-0.6b"]

if __name__ == "__main__":
    out = {"members": AUG, "per_cat": {}, "rows": {}}
    for c in CATS:
        fit, _, ev = load(c, 64)
        fams = {license_family(s) for s in fit.source.unique()}
        seen = ev.source.map(license_family).isin(fams).values
        y = ev.label.values
        S = {k: sum(np.load(DICTS / m / f"{c}.npz", allow_pickle=True)["eval_scores"] for m in v) for k, v in AUG.items()}
        S.update({b: np.load(B / b / f"{c}.npy") for b in BASE})
        pc = {}
        for part, msk in (("seen", seen), ("unseen", ~seen), ("all", np.ones(len(y), bool))):
            out["rows"].setdefault(c, {})[part] = {"rows": int(msk.sum()), "pos": int(y[msk].sum())}
            if len(set(y[msk])) == 2:
                pc[part] = {k: float(roc_auc_score(y[msk], s[msk])) for k, s in S.items()}
        out["per_cat"][c] = pc
    out["mean"] = {}
    for part in ("seen", "unseen", "all"):
        cs = [c for c in CATS if part in out["per_cat"][c]]
        out["mean"][part] = {"cats": cs, **{k: float(np.mean([out["per_cat"][c][part][k] for c in cs])) for k in list(AUG) + BASE}}
    (ROOT / "safety_seen_unseen.json").write_text(json.dumps(out, indent=1))
    for part, m in out["mean"].items():
        print(part, len(m["cats"]), {k: round(100 * v, 1) for k, v in m.items() if k != "cats"})
