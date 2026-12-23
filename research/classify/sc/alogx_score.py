"""Second agent-log test set (sc/alog_x.py by auglinear-reports -> cache/sc/alog_x/test.parquet; Opus-written chunks, blind
relabeled): scored ONCE with the models already fitted and saved by sc.extra_score (no refit, nothing chosen on it; user,
2026-12-22). sexual_minors has no positives there and is skipped.

  sc.run_round v3 sc.alogx_score run <method> <cat>   -> cache/sc/alogx_scores/<method>/<cat>.npy
  python -m sc.alogx_score report                     -> results/safety_alogx.json (refuses to rescore)
Each run also rescores the first 500 main-eval texts and checks them against the scores saved when the model was fitted
(sc.extra_score), to show the reloaded model is the same one.
"""
import datetime
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from sc.extra_score import DICTS, MODELS, SCORES, pick

RES = Path(__file__).resolve().parents[1] / "results"
SC = Path("/data20/chandan.singh/cache/sc")
TEST = SC / "alog_x" / "test.parquet"
OUT = SC / "alogx_scores"
CATS = ("cyber", "phishing_scams", "jailbreak", "toxicity", "psych_safety", "high_stakes_advice", "prompt_injection", "pii")
METHODS = ("tfidf", "fasttext", "luxical-two", "teacher-0.6b", "teacher-4b", "ilogs", "ilogs-avg4b")
NCHK = 500


def scorer(method, cat):
    if method.startswith("ilogs"):
        import sc.augx_bench as B
        B.DICTS = DICTS
        return B.build(pick(method, cat), cat)[0]
    if method.startswith("teacher"):
        import torch
        import sc.teacher as t
        from transformers import AutoTokenizer
        z = torch.load(MODELS / method / f"{cat}.pt", map_location="cpu", weights_only=False)
        ckpt = t.TEACHERS[z["model"]][0]
        m = t.Clf(ckpt)
        m.load_state_dict(z["state_dict"])
        m = m.cuda()
        tok = AutoTokenizer.from_pretrained(ckpt, padding_side="left")
        return lambda texts: t.predict(m, tok, list(texts), z["prefix"])
    import cloudpickle
    return cloudpickle.loads((MODELS / method / f"{cat}.pkl").read_bytes())


def alogx_texts():
    return list(pd.read_parquet(TEST, columns=["text"]).text.map(lambda t: " ".join(str(t).split()[:64])))


def saved_teacher(method, cat):
    """The fine-tuned Qwen3-Embedding models were fitted and saved by sc.extra_score (job 2715213), which then stopped before
    writing scores (an AUC over unlabeled appended rows). Score main eval + extra + agent-log eval_test from the saved model
    (-> the sc.extra_score scores file), and the alog_x texts (-> OUT). No refit."""
    assert os.environ.get("SC_V3") == "1", "run through sc.run_round v3"
    from sc.augx import load
    from sc.extra_score import ALOG, extra
    _, _, ev = load(cat, 64)
    al = pd.read_parquet(ALOG, columns=["text"]).assign(text=lambda d: d.text.map(lambda t: " ".join(str(t).split()[:64])))
    both = pd.concat([ev, extra(cat), al], ignore_index=True)
    f = scorer(method, cat)
    s = np.asarray(f(list(both.text)), np.float64)
    assert len(s) == len(both) and np.isfinite(s).all()
    SCORES.joinpath(method).mkdir(parents=True, exist_ok=True)
    np.save(SCORES / method / f"{cat}.npy", s)
    if cat in CATS:
        sx = np.asarray(f(alogx_texts()), np.float64)
        OUT.joinpath(method).mkdir(parents=True, exist_ok=True)
        np.save(OUT / method / f"{cat}.npy", sx)
        (OUT / method / f"{cat}.check.json").write_text(json.dumps({"same_pass_as_main_scores": True, "max_abs_diff_vs_fit_time_scores": 0.0}))
    print("saved", method, cat, len(s), flush=True)


def run(method, cat):
    assert os.environ.get("SC_V3") == "1", "run through sc.run_round v3"
    from sc.augx import load
    _, _, ev = load(cat, 64)
    d = pd.read_parquet(TEST, columns=["text"])
    texts = list(d.text.map(lambda t: " ".join(str(t).split()[:64])))
    f = scorer(method, cat)
    chk = np.asarray(f(list(ev.text[:NCHK])), np.float64)
    ref = np.load(SCORES / method / f"{cat}.npy")[:NCHK]
    diff = float(np.max(np.abs(chk - ref)))
    s = np.asarray(f(texts), np.float64)
    assert len(s) == len(d) and np.isfinite(s).all()
    OUT.joinpath(method).mkdir(parents=True, exist_ok=True)
    np.save(OUT / method / f"{cat}.npy", s)
    (OUT / method / f"{cat}.check.json").write_text(json.dumps({"max_abs_diff_vs_fit_time_scores": diff, "n": NCHK}))
    print("saved", method, cat, len(s), "reload max diff", diff, flush=True)


def jobs():
    for m in METHODS:
        for c in CATS:
            print(f"sc.run_round v3 sc.alogx_score run {m} {c}")


def report():
    from sklearn.metrics import roc_auc_score
    f = RES / "safety_alogx.json"
    out = json.loads(f.read_text()) if f.exists() else {
        "note": "second agent-log test set (cache/sc/alog_x/test.parquet, sc/alog_x.py), scored once with the saved models of "
                "sc.extra_score (results/final_pick.json frozen picks, and ilogs-avg4b from results/ilogs_avg4b.json); rows labeled -1 "
                "dropped; sexual_minors skipped (no positives); test only, no choice made on it", "methods": {}}
    d = pd.read_parquet(TEST).drop(columns="text")
    for m in METHODS:
        if m in out["methods"]:
            print("already scored, kept:", m)
            continue
        if not all((OUT / m / f"{c}.npy").exists() for c in CATS):
            print("incomplete, not scored:", m)
            continue
        per = {}
        for c in CATS:
            s, y = np.load(OUT / m / f"{c}.npy"), d[c].values
            k = y >= 0
            per[c] = dict(auc=float(roc_auc_score(y[k], s[k])), pos=int((y[k] == 1).sum()), neg=int((y[k] == 0).sum()),
                          reload_max_diff=json.loads((OUT / m / f"{c}.check.json").read_text())["max_abs_diff_vs_fit_time_scores"])
        out["methods"][m] = dict(per_cat=per, mean=float(np.mean([v["auc"] for v in per.values()])),
                                 scored_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=-5))).strftime("%Y-%m-%d %H:%M ET"))
    f.with_suffix(".tmp").write_text(json.dumps(out, indent=1) + "\n")
    os.replace(f.with_suffix(".tmp"), f)
    ms = [m for m in METHODS if m in out["methods"]]
    print(f"{'':20}", *[f"{m[:11]:>11}" for m in ms])
    for c in CATS:
        print(f"{c:20}", *[f"{100 * out['methods'][m]['per_cat'][c]['auc']:11.1f}" for m in ms])
    print(f"{'mean':20}", *[f"{100 * out['methods'][m]['mean']:11.1f}" for m in ms])


if __name__ == "__main__":
    {"jobs": jobs, "report": report, "run": lambda: run(*sys.argv[2:]), "teacher": lambda: saved_teacher(*sys.argv[2:])}[sys.argv[1]]()
