"""Statistics of the safety datasets for the post's tables (Sec. 2.2): per dataset and category, positives, negatives and median
words, split into training, test splits of datasets used in training ("seen"), and test datasets with no split in that
category's training data ("unseen"). Rows count once per category they are used in.
Usage: .venv/bin/python -m sc.post_datasets      -> results/safety_datasets.json (v3)
       .venv/bin/python -m sc.post_datasets v4   -> results/safety_datasets_v4.json (what v4 trains on, by kind, and its test texts)
"""
import json
from pathlib import Path

import pandas as pd

import sc.categories  # noqa: F401  (adds the phishing and agent-log licenses to sc.sources.LICENSES; run with SC_V3=1)
from sc.augx import dev_mask
from sc.sources import LICENSES, license_family as _family

AGENT = "agent-logs"  # the 125 agent-log sources (sc.alog, labeled by Claude Opus) count as one dataset in the post's tables


def license_family(source):
    return AGENT if source.startswith("agentlog-") else _family(source)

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
    lic = lambda f: "MIT, Apache-2.0, CC-BY-4.0, CC0-1.0 or ODC-BY (per source; sc/alog_licenses.json)" if f == AGENT else LICENSES[f]
    rows = [dict(part=p, family=f, license=lic(f), cats=[c for c in CATS if c in set(g.cat)], pos=int(g.label.sum()),
                 neg=int((g.label == 0).sum()), words=int(g.words.median())) for (p, f), g in d.groupby(["part", "family"])]
    by_cat = {c: {p: [int(g.label.sum()), int((g.label == 0).sum())] for p, g in x.groupby("part")} for c, x in d.groupby("cat")}
    OUT.write_text(json.dumps(dict(datasets=rows, by_cat=by_cat, test_half=test, synth=synth), indent=1) + "\n")
    print(test, synth)
    print({p: sum(r["part"] == p for r in rows) for p in ("train", "seen", "unseen")})


def v4():
    """[harmful, benign] per category. Training: public = the v3 rows that are not agent logs; agent = the v3 agent-log rows, the written
    agent-log chunks (sc.alog_gen) and the wrapped public rows (sc.alog_wrap); cues = the counterexample pairs (sc.synth_ngram).
    Test: agent = sc.alog_x; other = the test half of the unseen datasets plus the extra test datasets (sc.extra_test)."""
    SC, out = DATA.parent, {}
    n = lambda y: [int((y == 1).sum()), int((y == 0).sum())]
    add = lambda *v: [sum(x) for x in zip(*v)]
    ax = pd.read_parquet(SC / "alog_x" / "test.parquet")
    v3 = json.loads(OUT.read_text())
    for c in CATS:
        a, b = (pd.read_parquet(SC / r / c / "train.parquet", columns=["label", "source"]) for r in ("data_v3", "data_v4"))
        log = a.source.str.startswith("agentlog-")
        gen, cues = (n(b.label[b.source == k]) for k in ("v4-alog-gen", "v4-synth-ngram"))
        wrap = [t - o - g - q for t, o, g, q in zip(n(b.label), n(a.label), gen, cues)]
        f = SC / "data_x" / f"{c}.parquet"
        x = pd.read_parquet(f, columns=["label", "source"]) if f.exists() else pd.DataFrame(dict(label=[], source=[]))
        out[c] = dict(public=n(a.label[~log]), agent=add(n(a.label[log]), gen, wrap), agent_labeled=n(a.label[log]), agent_written=gen,
                      agent_wrapped=wrap, cues=cues, train=n(b.label), test_agent=n(ax[c]), test_other=add(v3["test_half"][c], n(x.label)),
                      extra_sources=sorted(set(x.source)))
    g, s = (pd.read_parquet(SC / d / "train.parquet", columns=k) for d, k in (("alog_gen", ["writer_model"]), ("synth_ngram", ["pair"])))
    d = dict(by_cat=out, written_chunks=len(g), written_by_sonnet=int((g.writer_model == "sonnet").sum()), cue_texts=len(s), cue_pairs=int(s.pair.nunique()),
             test_agent_chunks=len(ax), test_agent_sexual_minors="no harmful chunks, left out of the agent-log score")
    OUT.with_name("safety_datasets_v4.json").write_text(json.dumps(d, indent=1) + "\n")
    print(json.dumps(d))


if __name__ == "__main__":
    import sys
    v4() if sys.argv[1:] == ["v4"] else main()
