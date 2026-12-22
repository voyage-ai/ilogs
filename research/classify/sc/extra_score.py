"""Scores of the final models on the extra test texts (sc.extra_test). Each method is the one already chosen per category
(sc.pick_per_cat, sc.base_pick); nothing is chosen here. Models that were not saved are refit with the same data, settings and seed.
Every method scores the current eval texts plus the extra ones, so that each refit can be checked against the saved scores.

  python -m sc.extra_score jobs                          command lines, longest first
  python -m sc.extra_score run <method> <cat>    -> SCORES/<method>/<cat>.npy
  python -m sc.extra_score report                        checks, then results/safety_extra.json
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RES = Path(__file__).resolve().parents[1] / "results"
SC = Path("/data20/chandan.singh/cache/sc")
SCORES = SC / "extra_scores"
CATS = ("cyber", "phishing_scams", "jailbreak", "toxicity", "psych_safety", "high_stakes_advice", "prompt_injection", "pii", "sexual_minors")
METHODS = ("ilogs", "tfidf", "fasttext", "luxical-two", "teacher-0.6b", "teacher-4b")


def choice(method, cat):
    """(data round, synthetic repeats)"""
    if method == "ilogs":
        return json.loads((RES / "safety_final_pick.json").read_text())["choice"][cat].split(":")[0], 0
    if method == "teacher-4b":
        return "v3", 0
    r, k = json.loads((RES / "safety_final_base_pick.json").read_text())[method]["choice"][cat].split(":syn")
    return r, int(k)


def extra(cat):
    d = pd.read_parquet(SC / "data_x" / f"{cat}.parquet")
    return d.assign(text=d.text.map(lambda t: " ".join(t.split()[:64])))


def run(method, cat):
    rnd, k = choice(method, cat)
    os.environ[f"SC_{rnd.upper()}"] = "1"  # read by sc.augx / sc.categories on import
    from sc.augx import SUF, load
    assert SUF == f"_{rnd}", (SUF, rnd)
    fit, cal, ev = load(cat, 64)
    both = pd.concat([ev, extra(cat)], ignore_index=True)
    out = SCORES / method
    out.mkdir(parents=True, exist_ok=True)
    if method == "ilogs":
        from sc.augx_bench import build
        members = json.loads((RES / "safety_final_pick.json").read_text())["members"][cat]
        s = build(members, cat)[0](list(both.text))
    elif method.startswith("teacher"):
        import sc.teacher as t
        size = method.split("-")[1]
        tmp = SCORES / "tmp" / f"{method}_{cat}"
        tmp.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"text": ["x"]}).to_parquet(tmp / "pool.parquet")
        t.load = lambda c, cap: (fit, cal, both)
        t.T, t.BASE, t.RES = tmp, tmp / "base", tmp / "res" / "x"
        t.TEACHERS = {size: (t.TEACHERS[size][0], tmp)}
        t.run(cat) if size == "0.6b" else t.run(cat, epochs=1, lr=1e-5, model=size)
        s = np.load(tmp / "base" / method / f"{cat}.npy")
    else:
        import sc.train as tr
        f = tr.add_synth(fit, cat, k) if k else fit
        f = f.assign(text=f.text.map(lambda x: " ".join(x.split()[:64])))
        s = {"tfidf": tr.fit_tfidf, "fasttext": tr.fit_fasttext, "luxical-two": tr.fit_luxical}[method](f, cal)(both.text)
    s = np.asarray(s, np.float64)
    assert len(s) == len(both) and np.isfinite(s).all()
    np.save(out / f"{cat}.npy", s)
    print("saved", method, cat, len(ev), len(both) - len(ev), flush=True)


def jobs():
    w = {"teacher-4b": 0, "teacher-0.6b": 1, "luxical-two": 2, "ilogs": 3, "tfidf": 4, "fasttext": 5}
    size = {"toxicity": 0, "jailbreak": 1, "pii": 2, "phishing_scams": 3}
    for m, c in sorted(((m, c) for m in METHODS for c in CATS), key=lambda x: (w[x[0]], size.get(x[1], 9))):
        print(f"sc.extra_score run {m} {c}")


def report():
    """Checks every refit against the saved scores on the current test half (unseen datasets), then writes per category and method the
    AUC on: current (that half), extra (the new texts), both together."""
    import subprocess
    from sklearn.metrics import roc_auc_score
    code = ("import sys,json,numpy as np;from sc.augx import load,dev_mask;from sc.sources import license_family as F\n"
            "o={}\nfor c in sys.argv[1:]:\n f,_,e=load(c,64);u=~e.source.map(F).isin(set(f.source.map(F))).values;"
            "o[c]=[e.label.tolist(),(u&~dev_mask(e)).tolist()]\nprint(json.dumps(o))")
    M = {r: json.loads(subprocess.run([sys.executable, "-c", code, *CATS], env={**os.environ, f"SC_{r.upper()}": "1"}, capture_output=True,
                                      text=True, check=True).stdout.splitlines()[-1]) for r in ("v2", "v3")}
    fin = json.loads((RES / "safety_final_pick.json").read_text())["per_cat"]
    bp = json.loads((RES / "safety_final_base_pick.json").read_text())
    t4 = json.loads((RES / "safety_v3_base_pick.json").read_text())["teacher-4b"]["per_cat_all"]["0"]
    out = {}
    for m in METHODS:
        for c in CATS:
            f = SCORES / m / f"{c}.npy"
            if not f.exists():
                print("missing", m, c)
                continue
            s, x = np.load(f), extra(c)
            y, mask = (np.array(a) for a in M[choice(m, c)[0]][c])
            n = len(y)
            assert len(s) == n + len(x)
            saved = (fin if m == "ilogs" else t4 if m == "teacher-4b" else bp[m]["per_cat"])[c]["test_unseen"]
            cur = roc_auc_score(y[mask], s[:n][mask])
            if abs(cur - saved) > 0.01:
                print(f"DIFFERS {m} {c}: saved {100 * saved:.1f}, refit {100 * cur:.1f}")
            ye, se = x.label.values, s[n:]
            per = {q: float(roc_auc_score(ye[k], se[k])) for q in x.source.unique() if len(set(ye[k := (x.source == q).values])) == 2}
            out.setdefault(c, {})[m] = dict(saved=saved, current=float(cur), extra=float(roc_auc_score(ye, se)),
                                            both=float(roc_auc_score(np.r_[y[mask], ye], np.r_[s[:n][mask], se])), per_source=per)
    (RES / "safety_extra.json").write_text(json.dumps(out, indent=1) + "\n")
    for part in ("saved", "current", "extra", "both"):
        print("==", part)
        for c in CATS:
            print(f"{c:20}", *[f"{100 * out[c][m][part]:6.1f}" if m in out.get(c, {}) else "     -" for m in METHODS])
        print(f"{'mean':20}", *[f"{100 * np.mean([out[c][m][part] for c in CATS]):6.1f}" if all(m in out.get(c, {}) for c in CATS) else "     -" for m in METHODS])


if __name__ == "__main__":
    {"jobs": jobs, "report": report, "run": lambda: run(*sys.argv[2:])}[sys.argv[1]]()
