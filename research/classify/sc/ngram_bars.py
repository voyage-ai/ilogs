"""N-gram bars of the post's Fig. 4: the saved dictionaries of the final safety models, sorted by score.

The score of an n-gram is what the classifier gives a text that holds only that n-gram, minus its constant: the mean over the
members of s / a^p (see sc.augx_fit). Shown: every STEP-th n-gram of the STEP * K highest and lowest (user, 2026-12-21).
Only common n-grams count (idf, which the dictionary stores, below MAX_IDF: in at least about 1 in 3,000 training
texts), since the ends of the full dictionary are rare strings. N-grams with slurs, profanity or names of real people (SKIP) are left out before ranking: they fill the low end of high-stakes advice, whose
negatives include toxic text.
Usage: .venv/bin/python -m sc.ngram_bars   (seconds) -> results/safety_ngram_bars.json (the v4 pick; "v3" as argument: the v3 pick)
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "results"
CACHE = Path("/data20/chandan.singh/cache/sc")
CATS, STEP, K, MAX_IDF = ("phishing_scams", "psych_safety", "high_stakes_advice"), 10, 10, 9

SKIP = re.compile(r"fuck|shit|cunt|bitch|nigg|retard|fag|whore|slut|bastard|asshole|\bass\b|dick|cock|pussy|kike|spic|tranny|dyke|"
                  r"idiot|moron|stupid|dumb|scum|\bjew(s|ish)?\b|muslim|islam|\bgay|lesbian|homo|negro|rape|rapist|porn|damn|crap|suck|douche|twat|"
                  r"wank|prick|pedo|incest|hitler|nazi|white trash|libtard|"
                  r"ewing|knott|rossum|wyden|torvalds|schneier", re.I)


def main():
    if sys.argv[1:] == ["v3"]:
        fin = json.loads((ROOT / "safety_final_pick.json").read_text())
    else:
        p = json.loads((ROOT / "final_pick_v4.json").read_text())["frozen"]["picks"]["ilogs-classifier"]
        fin = dict(members={c: [m] for c, m in p.items()}, choice={c: "v4:shared" for c in p})
    out = {"step": STEP, "k": K, "cats": {}}
    for c in CATS:
        a, s, members, rnd = None, 0, fin["members"][c], fin["choice"][c].split(":")[0]
        for m in members:
            z = np.load(CACHE / f"augx_dicts_{rnd}" / m / f"{c}.npz", allow_pickle=True)
            g = z["ngrams"]
            a = z["a"] if float(z["p"]) == 0.5 else a  # idf weights
            s = s + z["s"].astype(np.float64) / np.maximum(z["a"], 1e-9) ** float(z["p"]) / len(members)
        o = np.argsort(-s)
        ends = lambda idx: [i for i in idx if a[i] < MAX_IDF and not SKIP.search(str(g[i]))]
        pick = lambda idx: [[str(g[i]), round(float(s[i]), 2)] for i in idx[:STEP * K:STEP]]
        out["cats"][c] = dict(n=len(g), n_common=int((a < MAX_IDF).sum()), top=pick(ends(o)), bottom=pick(ends(o[::-1])))
    (ROOT / "safety_ngram_bars.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
