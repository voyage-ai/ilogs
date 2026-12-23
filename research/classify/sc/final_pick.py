"""Final pick of every method on seen data only (user decision 2026-12-22, via auglinear-reports: no choice may use the
unseen datasets; sc/seen.py). Reads no test-half row and no unseen-dataset row.

Candidates per category (fixed before any scoring; results/lodo_pick.json "candidates_per_category"), all on v3 data:
  tfidf, fasttext, luxical-two   plain, syn1, syn5, syn20, tuned          (cache/sc/base_scores_v3/<name>/<cat>.npy)
  teacher-0.6b, teacher-4b       plain, syn1, syn5, syn20 (fine-tuned Qwen3-Embedding; same dir)
  ilogs-classifier               8 single members on the 4B frozen instr2 encoder (cache/sc/augx_dicts_v3/<member>/<cat>.npz)
pii has no synthetic pairs, so only its plain / tuned / non-syn candidates exist.

Selection score of a candidate for a category: AUC on the dev half of the eval rows whose dataset is in the category's
training data (sc.seen.seen_rows); for pii, whose seen eval rows have no positives, AUC on the calibration split.
Two pick procedures are recorded for every method:
  per_category  each category takes its best candidate;
  shared        one candidate (recipe) for all categories, the best mean selection score over the 9 categories.
Which one is used was decided on held-out training datasets (results/lodo_pick.json "decision"), not by these scores.

A category without a candidate (pii has no synthetic pairs) uses that recipe's version without pairs in the shared mean, so
every candidate is averaged over the same 9 categories. The frozen v3 picks were made before this fix (2026-12-22): their
means covered 8 categories for the synthetic candidates and 9 for the others, which changed one pick (teacher-4b: plain was
taken, syn1 is best over equal categories).

  python -m sc.run_round v3 sc.final_pick   -> results/final_pick.json      (refuses to overwrite frozen picks)
  python -m sc.run_round v4 sc.final_pick   -> results/final_pick_v4.json   (teachers: plain only, user decision; also
                                               scores the v3 calibration rows, a prefix of v4's, to compare the rounds)
"""
import json
import os
from pathlib import Path

import numpy as np

from sc.augx import CATS, load
from sc.categories import V4
from sc.seen import auc, seen_rows

ROOT = Path(__file__).resolve().parents[1]
RND = "_v4" if V4 else "_v3"
N_CAL_V3_PII = 26462  # v4 calibration = the v3 rows first, then the added sources (checked 2026-12-22)
BASE = Path("/data20/chandan.singh/cache/sc/base_scores" + RND)
DICTS = Path("/data20/chandan.singh/cache/sc/augx_dicts" + RND)
TEACH = {"teacher-0.6b": Path("/data20/chandan.singh/cache/sc/teacher" + RND), "teacher-4b": Path("/data20/chandan.singh/cache/sc/teacher" + RND + "_4b")}
TAG = "cap64-4b-frozen-instr2-v2"
MEMBERS = [f"{n}-rext-ext-{t}{y}@{TAG}" for n in ("idf1-p05", "mean") for t in ("dist", "dist4b") for y in ("", "-syn20w2")]


def candidates(method, cat):
    if method == "ilogs-classifier":
        return [m for m in MEMBERS if not (cat == "pii" and "syn" in m)]
    syn = [] if cat == "pii" or (V4 and method.startswith("teacher")) else [f"{method}-syn{k}" for k in (1, 5, 20)]
    return [method] + syn + ([f"{method}-tuned"] if not method.startswith("teacher") else [])


def no_pairs(k):
    return k.replace("-syn20w2", "").split("-syn")[0]


def eval_scores(method, cand, cat):
    if method == "ilogs-classifier":
        return np.load(DICTS / cand.replace("@", "@") / f"{cat}.npz", allow_pickle=True)["eval_scores"]
    return np.load(BASE / cand / f"{cat}.npy")


def cal_scores(method, cand, cat, fit, cal):
    """Calibration-split scores (used for pii only)."""
    if method == "ilogs-classifier":
        import sc.augx_bench as B
        B.DICTS = DICTS
        score, *_ = B.build([cand], cat)
        return np.asarray(score(list(cal.text)), np.float64)
    if method.startswith("teacher"):
        f = BASE / cand / f"{cat}_cal.npy"
        return np.load(f) if f.exists() else np.load(TEACH[method] / cat / "cal_scores.npy")
    from sc.train import METHODS
    return np.asarray(METHODS[cand](fit, cal)(cal.text), np.float64)  # pii: refit (no synthetic pairs; deterministic data)


def main():
    methods = ("tfidf", "fasttext", "luxical-two", "teacher-0.6b", "teacher-4b", "ilogs-classifier")
    p = ROOT / "results" / f"final_pick{RND if V4 else ''}.json"
    if p.exists() and "frozen" in json.loads(p.read_text()):
        raise SystemExit(f"{p} holds frozen picks; not overwriting")
    sel = {m: {} for m in methods}
    on_v3_cal = {m: {} for m in methods}
    for c in CATS:
        fit, cal, ev = load(c, 64)
        msk = seen_rows(fit, cal, ev)
        use_cal = c == "pii" or ev.label[msk].sum() == 0
        for m in methods:
            sel[m][c] = {}
            for k in candidates(m, c):
                if use_cal:
                    cs = cal_scores(m, k, c, fit, cal)
                    assert len(cs) == len(cal), (m, k, c, len(cs), len(cal))
                    sel[m][c][k] = auc(cal.label, cs)
                    if V4:
                        on_v3_cal[m][k] = auc(cal.label[:N_CAL_V3_PII], cs[:N_CAL_V3_PII])
                else:
                    s = eval_scores(m, k, c)
                    assert len(s) == len(ev), (m, k, c, len(s), len(ev))
                    sel[m][c][k] = auc(ev.label[msk], s[msk])
            print(m, c, "cal" if use_cal else "seen_dev", {k.split("@")[0]: round(100 * v, 2) for k, v in sel[m][c].items()}, flush=True)
    out = {"rule": __doc__.split("\n\n")[2].strip(), "selection_metric": {c: "cal" if c == "pii" else "seen_dev" for c in CATS},
           "selection_scores": sel, "pii_auc_on_v3_cal_rows": on_v3_cal, "per_category": {}, "shared": {}}
    for m in methods:
        out["per_category"][m] = {c: max(sel[m][c], key=sel[m][c].get) for c in CATS}
        # shared recipe: candidates named without the category; ilogs members by variant, baselines by option
        opts = {k for c in CATS for k in sel[m][c]}
        mean = {k: float(np.mean([sel[m][c][k if k in sel[m][c] else no_pairs(k)] for c in CATS])) for k in opts}
        best = max(mean, key=mean.get)
        out["shared"][m] = {"recipe": best, "mean_selection": mean,
                            "choice": {c: best if best in sel[m][c] else no_pairs(best) for c in CATS}}
        print(m, "per_category", {c: v.split("@")[0] for c, v in out["per_category"][m].items()}, "| shared", best.split("@")[0], flush=True)
    lp = ROOT / "results" / "lodo_pick.json"
    out["decision"] = json.loads(lp.read_text()).get("decision") if lp.exists() else None
    p.with_suffix(".tmp").write_text(json.dumps(out, indent=1))
    os.replace(p.with_suffix(".tmp"), p)


if __name__ == "__main__":
    main()
