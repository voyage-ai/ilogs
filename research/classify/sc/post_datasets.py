"""Statistics of the safety datasets for the post's tables (Sec. 2.2): per dataset and category, positives, negatives and median
words, split into training, test splits of datasets used in training ("seen"), and test datasets with no split in that
category's training data ("unseen", the rule of sc.pick_per_cat). Rows count once per category they are used in.
Usage: .venv/bin/python -m sc.post_datasets   -> results/safety_datasets.json
"""
import json
from pathlib import Path

import pandas as pd

from sc.augx import dev_mask
from sc.sources import LICENSES, license_family

DATA = Path("/data20/chandan.singh/cache/sc/data_v3")
SYNTH = Path("/data20/chandan.singh/cache/sc/synth")
OUT = Path(__file__).resolve().parents[1] / "results" / "safety_datasets.json"
CATS = ("cyber", "phishing_scams", "jailbreak", "toxicity", "psych_safety", "high_stakes_advice", "prompt_injection", "pii", "sexual_minors")


def main():
    parts, test, synth = [], {}, {}
    for c in CATS:
        t, e = (pd.read_parquet(DATA / c / f"{s}.parquet", columns=["text", "label", "source", "pair"]) for s in ("train", "eval"))
        for d in (t, e):
            d["family"] = d.source.map(license_family)
        fams = set(t.family)
        t["part"] = "train"
        e["part"] = e.family.isin(fams).map({True: "seen", False: "unseen"})
        half = e[(e.part == "unseen") & ~dev_mask(e)]  # the half the results are computed on
        f = SYNTH / f"targeted_{c}.parquet"
        syn = pd.read_parquet(f) if f.exists() else pd.DataFrame(dict(split=[], wave=[], label=[], pair=[]))  # none for PII
        syn = syn[(syn.split == "train") & (syn.wave <= 2)]  # what the final models and baselines can use (syn*w2)
        test[c] = [int(half.label.sum()), int((half.label == 0).sum())]
        synth[c] = [int(syn.label.sum()), int((syn.label == 0).sum()), int(syn[syn.label == 1].pair.nunique())]
        parts.append(pd.concat([t, e]).assign(cat=c))
    d = pd.concat(parts, ignore_index=True)
    d["words"] = d.text.str.split().str.len()
    rows = [dict(part=p, family=f, license=LICENSES[f], cats=[c for c in CATS if c in set(g.cat)], pos=int(g.label.sum()),
                 neg=int((g.label == 0).sum()), words=int(g.words.median())) for (p, f), g in d.groupby(["part", "family"])]
    by_cat = {c: {p: [int(g.label.sum()), int((g.label == 0).sum())] for p, g in x.groupby("part")} for c, x in d.groupby("cat")}
    OUT.write_text(json.dumps(dict(datasets=rows, by_cat=by_cat, test_half=test, synth=synth), indent=1) + "\n")
    print(test, synth)
    print({p: sum(r["part"] == p for r in rows) for p in ("train", "seen", "unseen")})


if __name__ == "__main__":
    main()
