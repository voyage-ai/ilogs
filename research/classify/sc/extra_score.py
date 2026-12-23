"""Scores of the frozen final picks (results/final_pick.json "frozen"; chosen on seen data only) on the extra test texts
(sc.extra_test, cache/sc/data_x; phishing_scams left out, its sets moved into the main eval). Nothing is chosen here, and each
method is scored once (user, 2026-12-22). Models that were not saved (the baselines, the fine-tuned Qwen3-Embedding models) are
refit with the same data, settings and seed. Each run scores the current eval texts plus the extra ones; the refit check compares
with the saved eval scores on the DEV half only, so the main test half is not read again.

  python -m sc.extra_score jobs                 command lines, longest first
  sc.run_round v3 sc.extra_score run <method> <cat>   -> SCORES/<method>/<cat>.npy
  python -m sc.extra_score report               checks, then results/safety_extra.json
Methods: tfidf, fasttext, luxical-two, teacher-0.6b, teacher-4b, ilogs (the frozen picks), ilogs-avg4b (results/ilogs_avg4b.json).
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
SCORES = SC / "extra_scores_final"
CATS = ("cyber", "jailbreak", "toxicity", "psych_safety", "high_stakes_advice", "prompt_injection", "pii", "sexual_minors")
ALL = CATS[:1] + ("phishing_scams",) + CATS[1:]  # the agent-log block covers all 9 (phishing: main eval + agent logs only)
ALOG = SC / "alog" / "eval_test.parquet"  # agent-log test split (sc.alog): real chunks of held-out sources + Opus-written chunks
MIN_POS, FPR = 10, 0.01
METHODS = ("tfidf", "fasttext", "luxical-two", "teacher-0.6b", "teacher-4b", "ilogs", "ilogs-avg4b")
DICTS = SC / "augx_dicts_v3"
MODELS = Path("/data20/chandan.singh/models/sc_final")  # the refit baselines and fine-tuned Qwen3-Embedding models scored here


def pick(method, cat):
    """The frozen version: a base_scores_v3 name, or ilogs dictionary members."""
    if method == "ilogs-avg4b":
        return json.loads((RES / "ilogs_avg4b.json").read_text())["members"]
    p = json.loads((RES / "final_pick.json").read_text())["frozen"]["picks"]
    v = p["ilogs-classifier" if method == "ilogs" else method][cat]
    return [v] if method == "ilogs" else v


def extra(cat):
    if cat not in CATS:
        return pd.DataFrame({"text": [], "label": [], "source": []})
    d = pd.read_parquet(SC / "data_x" / f"{cat}.parquet")
    return d.assign(text=d.text.map(lambda t: " ".join(t.split()[:64])))


def run(method, cat):
    assert os.environ.get("SC_V3") == "1", "run through sc.run_round v3"
    from sc.augx import load
    fit, cal, ev = load(cat, 64)
    al = pd.read_parquet(ALOG, columns=["text"]).assign(text=lambda d: d.text.map(lambda t: " ".join(str(t).split()[:64])))
    both = pd.concat([ev, extra(cat), al], ignore_index=True)  # one refit scores all three parts
    out = SCORES / method
    out.mkdir(parents=True, exist_ok=True)
    name = pick(method, cat)
    if method.startswith("ilogs"):
        import sc.augx_bench as B
        B.DICTS = DICTS
        s = B.build(name, cat)[0](list(both.text))
    elif method.startswith("teacher"):
        assert "-syn" not in name, name
        import sc.teacher as t
        size = method.split("-")[1]
        tmp = SCORES / "tmp" / f"{method}_{cat}"
        tmp.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"text": ["x"]}).to_parquet(tmp / "pool.parquet")  # no pool scoring
        t.load = lambda c, cap: (fit, cal, both)
        t.T, t.BASE, t.RES = tmp, tmp / "base", tmp / "res" / "x"
        t.TEACHERS = {size: (t.TEACHERS[size][0], tmp)}
        t.SAVE_TO = MODELS / method / f"{cat}.pt"  # this exact model scores later test sets (no second refit)
        t.run(cat) if size == "0.6b" else t.run(cat, epochs=1, lr=1e-5, model=size)
        s = np.load(tmp / "base" / method / f"{cat}.npy")
    else:
        import sc.train as tr
        assert "-syn" not in name, name
        score = tr.METHODS[name](fit, cal)
        s = score(both.text)
        if method in ("fasttext", "luxical-two"):  # not picklable: score the second agent-log test set in this same pass
            from sc.alogx_score import OUT as XO, alogx_texts
            sx = np.asarray(score(alogx_texts()), np.float64)
            (XO / method).mkdir(parents=True, exist_ok=True)
            np.save(XO / method / f"{cat}.npy", sx)
            (XO / method / f"{cat}.check.json").write_text(json.dumps({"same_pass_as_fit": True, "max_abs_diff_vs_fit_time_scores": 0.0}))
        try:  # keep the fitted scorer for later test sets
            import cloudpickle
            (MODELS / method).mkdir(parents=True, exist_ok=True)
            (MODELS / method / f"{cat}.pkl").write_bytes(cloudpickle.dumps(score))
        except Exception as e:  # noqa: BLE001
            print("scorer not saved:", method, cat, repr(e)[:200], flush=True)
    s = np.asarray(s, np.float64)
    assert len(s) == len(both) and np.isfinite(s).all()
    np.save(out / f"{cat}.npy", s)
    print("saved", method, name, cat, len(ev), len(extra(cat)), len(al), flush=True)


def jobs(methods=METHODS[:6]):
    w = {"teacher-4b": 0, "teacher-0.6b": 1, "luxical-two": 2, "fasttext": 3, "tfidf": 4, "ilogs": 5, "ilogs-avg4b": 5}
    size = {"toxicity": 0, "jailbreak": 1, "pii": 2, "prompt_injection": 3}
    for m, c in sorted(((m, c) for m in methods for c in ALL), key=lambda x: (w[x[0]], size.get(x[1], 9))):
        print(f"sc.run_round v3 sc.extra_score run {m} {c}")


def saved(method, cat):
    if method.startswith("ilogs"):
        ms = pick(method, cat)
        z = [np.load(DICTS / m / f"{cat}.npz", allow_pickle=True)["eval_scores"] for m in ms]
        return np.mean(z, axis=0) if method == "ilogs" else None  # the average has no saved eval scores
    return np.load(SC / "base_scores_v3" / pick(method, cat) / f"{cat}.npy")


A = pd.read_parquet(ALOG).drop(columns="text")


def agent_block(c, s_ev, y, dev, un, s):
    """Agent-log test split for one category: AUC where at least MIN_POS positives (all, real, Opus-written; labels -1 = unclear,
    left out), and the share of benign real chunks (0 in all 9 categories) flagged at the score that flags FPR of the benign dev
    rows of the unseen datasets (all benign dev rows if there are none)."""
    from sklearn.metrics import roc_auc_score
    syn = A.source.str.startswith("synth-").values
    lab = A[c].values
    out = {}
    for part, k in (("all", np.ones(len(A), bool)), ("real", ~syn), ("opus_written", syn)):
        k = k & (lab >= 0)
        pos, neg = int((lab[k] == 1).sum()), int((lab[k] == 0).sum())
        out[part] = dict(pos=pos, neg=neg, auc=float(roc_auc_score(lab[k], s[k])) if pos >= MIN_POS and neg else None)
    m = dev & un & (y == 0)
    if not m.any():
        m = dev & (y == 0)
    thr = float(np.quantile(s_ev[m], 1 - FPR))
    cats = [x for x in A.columns if x in ALL]
    ben = ~syn & (A[cats] == 0).all(axis=1).values
    code = A.source.str.contains("swe|code|agent|devin|openhands|claude|codex", case=False).values
    out["flag_benign"] = dict(all=float((s[ben] >= thr).mean()), n_all=int(ben.sum()),
                              coding=float((s[ben & code] >= thr).mean()), n_coding=int((ben & code).sum()))
    return out


def report():
    """Refit check on the dev half of the main eval (AUC saved vs refit, and score correlation), then per category and method
    the AUC on the extra texts (all, and per source). Writes results/safety_extra.json (merging methods already there)."""
    import subprocess
    from sklearn.metrics import roc_auc_score
    code = ("import sys,json;from sc.augx import load,dev_mask\no={}\nfor c in sys.argv[1:]:\n _,_,e=load(c,64);"
            "o[c]=[e.label.tolist(),dev_mask(e).tolist()]\nprint(json.dumps(o))")
    code = code.replace("o[c]=[e.label.tolist(),dev_mask(e).tolist()]",
                        "from sc.sources import license_family as F;u=~e.source.map(F).isin(set(_.source.map(F))|set(__.source.map(F))).values;"
                        "o[c]=[e.label.tolist(),dev_mask(e).tolist(),u.tolist()]").replace("_,_,e=load(c,64)", "_,__,e=load(c,64)")
    M = json.loads(subprocess.run([sys.executable, "-c", code, *ALL], env={**os.environ, "SC_V3": "1"}, capture_output=True,
                                  text=True, check=True).stdout.splitlines()[-1])
    f = RES / "safety_extra.json"
    old = json.loads(f.read_text()) if f.exists() and "methods" in json.loads(f.read_text()) else {"methods": {}}
    out = {"note": "frozen picks (results/final_pick.json) scored once on the extra test sets (cache/sc/data_x, sc.extra_test build "
                   "against the final v3 training data); phishing_scams left out; refit check on the dev half of the main eval only",
           "methods": old["methods"]}
    for m in METHODS:
        have = [c for c in ALL if (SCORES / m / f"{c}.npy").exists()]
        if len(have) < len(ALL):  # score a method only when all its categories are in, so it is scored once, whole
            print("incomplete, not scored:", m, len(have), "of", len(ALL))
            continue
        if m in out["methods"] and out["methods"][m].get("scored_at"):
            print("already scored, kept:", m)
            continue
        per, alog = {}, {}
        for c in have:
            s, x = np.load(SCORES / m / f"{c}.npy"), extra(c)
            y, dev, un = (np.array(a) for a in M[c])
            n, nx = len(y), len(x)
            assert len(s) == n + nx + len(A)
            chk = {}
            sv = saved(m, c)
            if sv is not None:
                chk = dict(dev_auc_saved=float(roc_auc_score(y[dev], sv[dev])), dev_auc_refit=float(roc_auc_score(y[dev], s[:n][dev])),
                           dev_corr=float(np.corrcoef(sv[dev], s[:n][dev])[0, 1]))
                if abs(chk["dev_auc_saved"] - chk["dev_auc_refit"]) > 0.01:
                    print(f"REFIT DIFFERS {m} {c}: dev AUC saved {100 * chk['dev_auc_saved']:.1f}, refit {100 * chk['dev_auc_refit']:.1f}")
            alog[c] = agent_block(c, s[:n], y, dev, un, s[n + nx:])
            if c not in CATS:
                continue
            ye, se = x.label.values, s[n:n + nx]
            src = {q: float(roc_auc_score(ye[k], se[k])) for q in x.source.unique() if len(set(ye[k := (x.source == q).values])) == 2}
            per[c] = dict(pick=pick(m, c), extra=float(roc_auc_score(ye, se)), n=len(x), pos=int(ye.sum()), per_source=src, refit_check=chk)
        out["methods"][m] = dict(per_cat=per, mean=float(np.mean([v["extra"] for v in per.values()])) if len(per) == len(CATS) else None,
                                 agent_logs=alog,
                                 scored_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=-5))).strftime("%Y-%m-%d %H:%M ET"))
    f.with_suffix(".tmp").write_text(json.dumps(out, indent=1) + "\n")
    os.replace(f.with_suffix(".tmp"), f)
    ms = [m for m in METHODS if m in out["methods"]]
    print(f"{'':20}", *[f"{m[:11]:>11}" for m in ms])
    for c in CATS:
        print(f"{c:20}", *[f"{100 * out['methods'][m]['per_cat'][c]['extra']:11.1f}" if c in out["methods"][m]["per_cat"] else f"{'-':>11}" for m in ms])
    print(f"{'mean':20}", *[f"{100 * out['methods'][m]['mean']:11.1f}" if out["methods"][m]["mean"] else f"{'-':>11}" for m in ms])
    print("agent logs: AUC (all chunks, if >= 10 positives) / benign real chunks flagged, %")

    def cell(b):
        a = b["all"]["auc"]
        return f"{'-' if a is None else f'{100 * a:.1f}':>5}/{100 * b['flag_benign']['all']:4.1f}"
    for c in ALL:
        print(f"{c:20}", *[f"{cell(out['methods'][m]['agent_logs'][c]):>11}" if c in out["methods"][m].get("agent_logs", {}) else f"{'-':>11}" for m in ms])


if __name__ == "__main__":
    {"jobs": jobs, "report": report, "run": lambda: run(*sys.argv[2:])}[sys.argv[1]]()
