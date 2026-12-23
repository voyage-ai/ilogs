"""The frozen v4 picks (results/final_pick_v4.json "frozen") on the three later test sets, each scored once (user, 2026-12-22:
"I do want the V4 numbers evals for this table"):
  data_x    extra test texts of datasets with no training split (sc.extra_test; 8 categories, phishing left out)
  eval_test agent-log test split (sc.alog): real chunks of held-out sources (few positives) and Opus-written chunks
  alog_x    second agent-log test set, all Opus-written (sc.alog_x). v4 trains on chunks from a near-identical Opus generator
            (sc.alog_gen), so for v4 this set is in-distribution, unlike for v3.
Nothing is chosen here. Each model scores the main eval rows and all three sets in one pass; the check compares its main-eval
scores with the saved v4 scores on the DEV half only (the main test half is not read). Models: ilogs from the saved v4
dictionaries; TF-IDF, fastText and Luxical-Two refit with the v4 data and settings; the fine-tuned Qwen3-Embedding models from the
weights saved by a second v4 training run (sc.teacher, which now saves its weights; the check field compares its dev scores with the first run's).

  sc.run_round v4 sc.v4_later run <method> <cat>   -> cache/sc/v4_later_scores/<method>/<cat>.npy (+ .json check)
  python -m sc.v4_later jobs [cpu|gpu]             command lines
  python -m sc.v4_later report                     -> results/safety_later_v4.json (refuses to rescore a method)
"""
import datetime
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RES = Path(__file__).resolve().parents[1] / "results"
SC = Path("/data20/chandan.singh/cache/sc")
OUT = SC / "v4_later_scores"
DICTS = SC / "augx_dicts_v4"
BASE = SC / "base_scores_v4"
WEIGHTS = Path("/data20/chandan.singh/models/sc_teacher_v4")
MODELS = Path("/data20/chandan.singh/models/sc_final_v4")
ALL = ("cyber", "phishing_scams", "jailbreak", "toxicity", "psych_safety", "high_stakes_advice", "prompt_injection", "pii", "sexual_minors")
XCATS = tuple(c for c in ALL if c != "phishing_scams")  # data_x
ACATS = tuple(c for c in ALL if c != "sexual_minors")  # alog_x (no positives for sexual_minors)
METHODS = ("tfidf", "fasttext", "luxical-two", "teacher-0.6b", "teacher-4b", "ilogs")
cut = lambda s: s.map(lambda t: " ".join(str(t).split()[:64]))


def pick(method, cat):
    return json.loads((RES / "final_pick_v4.json").read_text())["frozen"]["picks"]["ilogs-classifier" if method == "ilogs" else method][cat]


def parts(cat):
    """Texts in scoring order: main eval, data_x, agent-log eval_test, alog_x; and the part lengths."""
    from sc.augx import load
    _, _, ev = load(cat, 64)
    x = pd.read_parquet(SC / "data_x" / f"{cat}.parquet").text if cat in XCATS else pd.Series([], dtype=str)
    a = pd.read_parquet(SC / "alog" / "eval_test.parquet", columns=["text"]).text
    ax = pd.read_parquet(SC / "alog_x" / "test.parquet", columns=["text"]).text if cat in ACATS else pd.Series([], dtype=str)
    ps = [ev.text, cut(x), cut(a), cut(ax)]
    return pd.concat(ps, ignore_index=True).tolist(), [len(p) for p in ps]


def saved_eval(method, cat):
    if method == "ilogs":
        return np.load(DICTS / pick(method, cat) / f"{cat}.npz", allow_pickle=True)["eval_scores"]
    return np.load(BASE / pick(method, cat) / f"{cat}.npy")


def run(method, cat):
    assert os.environ.get("SC_V4") == "1", "run through sc.run_round v4"
    from sklearn.metrics import roc_auc_score
    from sc.augx import dev_mask, load
    fit, cal, ev = load(cat, 64)
    texts, n = parts(cat)
    name = pick(method, cat)
    if method == "ilogs":
        import sc.augx_bench as B
        B.DICTS = DICTS
        s = B.build([name], cat)[0](texts)
    elif method.startswith("teacher"):
        import torch
        import sc.teacher as t
        from transformers import AutoTokenizer
        z = torch.load(WEIGHTS / name / f"{cat}.pt", map_location="cpu", weights_only=False)
        ckpt = t.TEACHERS[z["model"]][0]
        m = t.Clf(ckpt)
        m.load_state_dict(z["state_dict"])
        m = m.cuda()
        tok = AutoTokenizer.from_pretrained(ckpt, padding_side="left")
        s = t.predict(m, tok, texts, z["prefix"])
    else:
        import sc.train as tr
        assert "-syn" not in name, name
        score = tr.METHODS[name](fit, cal)
        s = score(texts)
        try:
            import cloudpickle
            (MODELS / method).mkdir(parents=True, exist_ok=True)
            (MODELS / method / f"{cat}.pkl").write_bytes(cloudpickle.dumps(score))
        except Exception as e:  # noqa: BLE001  (fastText and Luxical-Two are not picklable)
            print("scorer not saved:", method, cat, repr(e)[:200], flush=True)
    s = np.asarray(s, np.float64)
    assert len(s) == sum(n) and np.isfinite(s).all(), (len(s), n)
    sv, dev, y = saved_eval(method, cat), dev_mask(ev), ev.label.values
    chk = dict(dev_auc_first_run=float(roc_auc_score(y[dev], sv[dev])), dev_auc_this_run=float(roc_auc_score(y[dev], s[:n[0]][dev])),
               dev_corr=float(np.corrcoef(sv[dev], s[:n[0]][dev])[0, 1]), parts=n, pick=name)
    (OUT / method).mkdir(parents=True, exist_ok=True)
    np.save(OUT / method / f"{cat}.npy", s)
    (OUT / method / f"{cat}.json").write_text(json.dumps(chk))
    print("saved", method, cat, chk, flush=True)


def jobs(kind="cpu"):
    ms = ("teacher-4b", "teacher-0.6b") if kind == "gpu" else ("luxical-two", "tfidf", "fasttext", "ilogs")
    size = {"toxicity": 0, "jailbreak": 1, "pii": 2, "phishing_scams": 3}
    for m, c in sorted(((m, c) for m in ms for c in ALL), key=lambda x: (size.get(x[1], 9), ms.index(x[0]))):
        print(f"sc.run_round v4 sc.v4_later run {m} {c}")


def report():
    from sklearn.metrics import roc_auc_score
    from sc.extra_score import FPR, MIN_POS
    code = ("import sys,json;from sc.augx import load,dev_mask\nfrom sc.sources import license_family as F\no={}\nfor c in sys.argv[1:]:\n"
            " f,k,e=load(c,64);u=~e.source.map(F).isin(set(f.source.map(F))|set(k.source.map(F))).values\n"
            " o[c]=[e.label.tolist(),dev_mask(e).tolist(),u.tolist()]\nprint(json.dumps(o))")
    import subprocess
    M = json.loads(subprocess.run([sys.executable, "-c", code, *ALL], env={**os.environ, "SC_V4": "1"}, capture_output=True,
                                  text=True, check=True).stdout.splitlines()[-1])
    A = pd.read_parquet(SC / "alog" / "eval_test.parquet").drop(columns="text")
    AX = pd.read_parquet(SC / "alog_x" / "test.parquet").drop(columns="text")
    f = RES / "safety_later_v4.json"
    out = json.loads(f.read_text()) if f.exists() else {"note": __doc__.split("\n\n")[0], "methods": {}}
    syn = A.source.str.startswith("synth-").values
    ben = ~syn & (A[[c for c in A.columns if c in ALL]] == 0).all(axis=1).values
    for m in METHODS:
        if m in out["methods"]:
            print("already scored, kept:", m)
            continue
        if not all((OUT / m / f"{c}.npy").exists() for c in ALL):
            print("incomplete, not scored:", m)
            continue
        r = {"data_x": {}, "eval_test": {}, "alog_x": {}, "check": {}}
        for c in ALL:
            s = np.load(OUT / m / f"{c}.npy")
            r["check"][c] = json.loads((OUT / m / f"{c}.json").read_text())
            n0, nx, na, nax = r["check"][c]["parts"]
            y, dev, un = (np.array(v) for v in M[c])
            sx, sa, sax = s[n0:n0 + nx], s[n0 + nx:n0 + nx + na], s[n0 + nx + na:]
            if c in XCATS:
                yx = pd.read_parquet(SC / "data_x" / f"{c}.parquet").label.values
                r["data_x"][c] = float(roc_auc_score(yx, sx))
            lab = A[c].values
            k = (lab >= 0) & ~syn
            thr = float(np.quantile(s[:n0][(dev & un & (y == 0)) if (dev & un & (y == 0)).any() else (dev & (y == 0))], 1 - FPR))
            r["eval_test"][c] = dict(real_pos=int((lab[k] == 1).sum()),
                                     real_auc=float(roc_auc_score(lab[k], sa[k])) if (lab[k] == 1).sum() >= MIN_POS else None,
                                     flag_benign=float((sa[ben] >= thr).mean()))
            if c in ACATS:
                yy = AX[c].values
                kk = yy >= 0
                r["alog_x"][c] = float(roc_auc_score(yy[kk], sax[kk]))
        r["mean"] = {"data_x": float(np.mean(list(r["data_x"].values()))), "alog_x": float(np.mean(list(r["alog_x"].values()))),
                     "flag_benign": float(np.mean([v["flag_benign"] for v in r["eval_test"].values()]))}
        r["scored_at"] = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=-5))).strftime("%Y-%m-%d %H:%M ET")
        out["methods"][m] = r
        print(m, {k: round(100 * v, 1) for k, v in r["mean"].items()}, "dev check", {c[:6]: round(100 * (v["dev_auc_this_run"] - v["dev_auc_first_run"]), 2) for c, v in r["check"].items()})
    f.with_suffix(".tmp").write_text(json.dumps(out, indent=1) + "\n")
    os.replace(f.with_suffix(".tmp"), f)


if __name__ == "__main__":
    {"jobs": lambda: jobs(*sys.argv[2:]), "report": report, "run": lambda: run(*sys.argv[2:])}[sys.argv[1]]()
