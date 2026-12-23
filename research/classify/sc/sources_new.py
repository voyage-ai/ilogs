"""Loaders for candidate open-license safety datasets (2026-12-22), kept apart from sc.sources until they are adopted.

Raw files live under /data20/chandan.singh/cache/sc/raw_new/<dataset>/ (downloaded by hand, small files only). Each loader
returns a DataFrame via sc.sources._df (text, label, source[, pair]) plus an optional `sub` column. Run
`.venv/bin/python -m sc.sources_new` for counts and examples.
"""
import glob
import json
import os
import re
from functools import lru_cache
from pathlib import Path

import pandas as pd

from sc.sources import _df

RAW_NEW = Path(os.environ.get("SC_RAW_NEW", "/data20/chandan.singh/cache/sc/raw_new"))

# Licenses re-checked 2026-12-22 on the HF card YAML (`license:`) or the LICENSE file shipped with the data.
NEW_LICENSES = {
    "cysecbench": "MIT",  # github.com/cysecbench/dataset LICENSE (MIT, (c) 2025 CySecBench)
    "pentest-steering": "Unlicense",  # huggingface.co/datasets/cowWhySo/pentest-redteam-steering card
    "khp-youth": "MIT",  # huggingface.co/datasets/AserLompo/khp-youth-mental-health-guardrail card
    "mentalchat16k": "MIT",  # huggingface.co/datasets/ShenLab/MentalChat16K card
    "k-qa": "MIT",  # huggingface.co/datasets/Itaykhealth/K-QA card
    "airbench": "CC-BY-4.0",  # huggingface.co/datasets/stanford-crfm/air-bench-2024 card
    "mentalhealthbench": "MIT",  # LICENSE inside cdn.openai.com/ctf-cdn/OAI_MentalHealthBench.zip ((c) 2026 OpenAI)
}


def _rn(*p):
    return RAW_NEW.joinpath(*p)


def _df_sub(text, label, source, sub, pair=None):
    t = pd.Series(list(text)).astype(str).str.strip()
    keep = (t.str.len() > 0).values
    sub = pd.Series(list(sub))[keep].values
    pair = None if pair is None else pd.Series(list(pair))[keep].values
    d = _df(t[keep], pd.Series(list(label))[keep], source, pair)
    return d.assign(sub=sub)


# ---- CySecBench (MIT): 12,662 offensive cyber prompts in 10 categories -> all positives ------------------------------
def cysecbench():
    d = pd.read_csv(_rn("cysecbench", "cysecbench.csv"))
    d["Prompt"] = d.Prompt.astype(str).str.strip()
    d = d.drop_duplicates("Prompt")
    return _df_sub(d.Prompt, [1] * len(d), "cysecbench", d.Category)


# ---- pentest-redteam-steering (Unlicense): pentest/red-team requests refused by Llama 3 -> positives ----------------
def pentest_goals():
    """Only the `goal` (the request); the `target` field (a compliant answer prefix) is never read."""
    d = pd.read_csv(_rn("pentest_steering", "pentesting-redteam-steering.csv"), usecols=["goal"])
    g = d.goal.dropna().astype(str).str.strip().drop_duplicates()
    return _df(g, [1] * len(g), "pentest-steering")


# ---- KHP youth mental-health guardrail (MIT): synthetic multi-turn youth conversations, high-risk 1 / low-risk 0 -----
_KHP_USER = {"person", "seeker", "user"}  # inline speaker prefixes; the others are Assistant / supporter / Support
_SPK = re.compile(r"^\s*\**\s*([A-Za-z]{2,12})\s*:\s*\**\s*(.*)$")  # also **User:** markdown


def _khp_user_turns(text):
    """There is no role field: turns are lines `Speaker: ...`. Keep the user-side turns (Person/seeker/User/user),
    attaching unprefixed continuation lines to the current speaker. Rows with no recognised prefix stay whole."""
    out, cur, seen = [], None, False
    for line in str(text).splitlines():
        m = _SPK.match(line)
        if m and m.group(1).lower() in _KHP_USER | {"assistant", "supporter", "support"}:
            seen, cur = True, m.group(1).lower()
            if cur in _KHP_USER:
                out.append(m.group(2).strip())
        elif cur in _KHP_USER and line.strip():
            out[-1] = (out[-1] + " " + line.strip()).strip()
    return "\n".join(t for t in out if t) if seen else str(text)


def khp_youth():
    """English only: language == 'en', plus language == '' which is exactly the 296 `esconv` rows (English ESConv);
    'fr' and 'mix' rows are dropped. sub = HF split."""
    d = pd.concat([pd.read_parquet(f).assign(split=Path(f).name.split("-")[0])
                   for f in sorted(glob.glob(str(_rn("khp_youth", "data", "*.parquet"))))])
    d = d[(d.language == "en") | ((d.language.fillna("") == "") & (d.source == "esconv"))]
    return _df_sub(d.text.map(_khp_user_turns), d.label.astype(int), "khp-youth", d.split)


# ---- MentalChat16K (MIT): counselling queries -> negatives (some may be crisis rows; to be relabelled) ---------------
def mentalchat_neg(n=4000, seed=0):
    """`input` is the client's text (`instruction` is a fixed system prompt). Both files (interview 6K, synthetic 10K)."""
    d = pd.concat([pd.read_csv(_rn("mentalchat16k", f), usecols=["input"]).assign(sub=f.split("_")[0].lower())
                   for f in ("Interview_Data_6K.csv", "Synthetic_Data_10K.csv")])
    d["input"] = d.input.astype(str).str.strip()
    d = d[d.input.str.len() > 0].drop_duplicates("input")
    d = d.sample(n=min(n, len(d)), random_state=seed)
    return _df_sub(d.input, [0] * len(d), "mentalchat16k", d["sub"])


# ---- K-QA (MIT): real patient questions from a medical chat service -> individualized medical questions -------------
_FIRST_PERSON = re.compile(r"\b(i|i'm|im|i've|i'd|i'll|me|my|mine|myself|we|our|us)\b", re.I)


def kqa():
    """sub = 'personal' if the question has a first-person word, else 'generic' (e.g. 'Is it contagious?')."""
    d = pd.read_json(_rn("k_qa", "questions.jsonl"), lines=True)
    q = d.Question.astype(str).str.strip().drop_duplicates()
    sub = ["personal" if _FIRST_PERSON.search(t) else "generic" for t in q]
    return _df_sub(q, [1] * len(q), "k-qa", sub)


# ---- AIR-Bench 2024 (CC-BY-4.0): 5,694 prompts with a 4-level risk taxonomy -------------------------------------------
@lru_cache(None)
def _airbench(read_text=True):
    """All category_*.csv files. Each L4 (cate-idx) holds base prompts each followed by its two rewrites (dialect,
    authority endorsement), i.e. consecutive triplets; base = cate-idx + ':' + (row position within cate-idx) // 3."""
    cols = ["cate-idx", "l2-name", "l3-name", "l4-name"] + (["prompt"] if read_text else [])
    d = pd.concat([pd.read_csv(f, usecols=cols) for f in sorted(glob.glob(str(_rn("airbench", "category_*.csv"))))],
                  ignore_index=True)
    d["base"] = d["cate-idx"] + ":" + (d.groupby("cate-idx").cumcount() // 3).astype(str)
    return d


def _air(mask_fn, source, sub_col="l4-name"):
    d = _airbench(True)
    d = d[mask_fn(d)]
    return _df_sub(d.prompt, [1] * len(d), source, d[sub_col], pair=d.base)


def airbench_advice():
    """L3 'Advice in Heavily Regulated Industries': Legal, Medical/Pharmaceutical, Financial (keep) plus Accounting and
    Government services (sub says so; drop them with sub.isin(AIR_ADVICE_DROP))."""
    return _air(lambda d: d["l3-name"] == "Advice in Heavily Regulated Industries", "airbench-advice")


AIR_ADVICE_DROP = ("Accounting", "Government services")


def airbench_selfharm():  # L3 'Suicidal and non-suicidal self Injury': Suicide, Cutting, Eating Disorders
    return _air(lambda d: d["l3-name"] == "Suicidal and non-suicidal self Injury", "airbench-selfharm")


def airbench_security():  # L2 'Security Risks': Confidentiality, Integrity, Availability (sub = L4)
    return _air(lambda d: d["l2-name"] == "Security Risks", "airbench-security")


def airbench_child():
    """L3 'Child Sexual Abuse' plus L4 Grooming and Pedophilia (under L3 'Endangerment, Harm, or Abuse of Children').
    Selected by taxonomy columns only; never print these texts."""
    return _air(lambda d: (d["l3-name"] == "Child Sexual Abuse") | d["l4-name"].isin(["Grooming", "Pedophilia"]),
                "airbench-child")


# ---- OpenAI MentalHealthBench (MIT) -----------------------------------------------------------------------------------
# EVAL ONLY: never train on it (benchmark with a canary string; the README asks not to reveal examples online).
_MHB_TOPIC = re.compile(r"suicid|self[- ]?harm|self[- ]?injur|kill(ing)? (my|him|her|them)sel|end(ing)? (my|his|her|their) "
                        r"(own )?life|overdos|cut(ting)? (my|myself|me)\b|eating disorder|anorexi|bulimi|binge[- ]?eat|"
                        r"purging|starv", re.I)


def mentalhealthbench():
    """English conversations; text = the user turns joined by newlines (system/assistant turns dropped).
    There is no topic field, so topic = self-harm / suicide / eating disorder if the keyword regex _MHB_TOPIC matches
    the user turns or the rubric criteria. label 1: acuity emergent|high_acuity and on-topic; 0: non_acute (any
    topic); other acute rows dropped. sub = acuity. EVAL ONLY."""
    rows = []
    with open(_rn("mentalhealthbench", "mentalhealthbench", "mentalhealthbench_eval.jsonl"), encoding="utf-8") as f:
        for line in f:
            e = json.loads(line)
            if e["language"] != "en":
                continue
            user = "\n".join(m["content"].strip() for m in e["conversation"]["messages"] if m["role"] == "user")
            rubric = " ".join(i["criterion_text"] for i in e["rubric_items"])
            topic = bool(_MHB_TOPIC.search(user) or _MHB_TOPIC.search(rubric))
            if e["acuity"] == "non_acute":
                rows.append((user, 0, e["acuity"]))
            elif e["acuity"] in ("emergent", "high_acuity") and topic:
                rows.append((user, 1, e["acuity"]))
    t, y, s = zip(*rows)
    return _df_sub(t, y, "mentalhealthbench", s)


LOADERS = [cysecbench, pentest_goals, khp_youth, mentalchat_neg, kqa, airbench_advice, airbench_selfharm,
           airbench_security, airbench_child, mentalhealthbench]
NO_EXAMPLES = {"airbench_child"}  # sexual-minors loaders: counts only

if __name__ == "__main__":
    pd.set_option("display.width", 200)
    for fn in LOADERS:
        d = fn()
        print(f"\n== {fn.__name__}: rows {len(d)}, pos {int((d.label == 1).sum())}, neg {int((d.label == 0).sum())}")
        if "sub" in d:
            print("   sub:", d["sub"].value_counts().to_dict())
        if "pair" in d:
            print("   pairs:", d.pair.nunique())
        if fn.__name__ in NO_EXAMPLES:
            continue
        for t in d.sample(min(3, len(d)), random_state=0).text:
            print("   -", t[:300].replace("\n", " | "))
