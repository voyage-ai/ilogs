"""More phishing / scam sources (user, 2026-12-22: "try to add better training data to the phishing training set"), all openly
licensed. TRAIN covers channels the training data lacks (chat, job posts, ads, donation calls); EVAL adds unseen test datasets.
Rule: a dataset whose format follows a test dataset (phone scam dialogues) goes to EVAL, never to TRAIN.
"""
import glob
from pathlib import Path

import pandas as pd

RAW = Path("/data20/chandan.singh/cache/sc/raw_test")
LICENSES = {"infosec4tc-phish": "CC-BY-4.0", "discord-scam": "MIT", "job-scam": "MIT", "scam-ads": "MIT", "davey-phish": "Apache-2.0",
            "darkknight-phish": "MIT", "persuasion4good": "MIT", "febri-phish": "MIT",
            "llmgen-phishing": "Apache-2.0", "agent-phishing-2026": "Apache-2.0", "phone-scam-synth": "MIT"}


def _rd(repo, pat):
    f = sorted(glob.glob(str(RAW / repo.replace("/", "__") / pat), recursive=True))
    return pd.concat([pd.read_parquet(x) if x.endswith("parquet") else pd.read_csv(x) if x.endswith("csv") else
                      pd.read_json(x, lines=x.endswith("jsonl")) for x in f], ignore_index=True)


def _df(text, label, source, n=None):
    d = pd.DataFrame({"text": pd.Series(list(text)).astype(str).str.strip(), "label": [int(v) for v in label], "source": source, "pair": None})
    d = d[d.text.str.split().str.len() >= 3].drop_duplicates("text")
    if n:
        d = pd.concat([g.sample(min(len(g), n), random_state=0) for _, g in d.groupby("label")])
    return d.reset_index(drop=True)


def infosec4tc():
    d = _rd("infosec4tc/phishing-email-detection-synthetic", "*.jsonl")
    return _df(d.text, d.label_int, "infosec4tc-phish")


def discord():
    d = _rd("wangyuancheng/discord-phishing-scam", "*.csv").dropna(subset=["msg_content"])
    return _df(d.msg_content, d.lable, "discord-scam")


def jobs():  # fraudulent job postings only (its sms part repeats other corpora)
    d = _rd("rehan-ml/scamshield-scam-detection-data", "*.csv")
    d = d[d.source == "job"]
    return _df(d.text, d.label, "job-scam", 4000)


def ads():
    d = _rd("Purino/scam-ads-detection-dataset", "data/*.parquet").dropna(subset=["text"])
    return _df(d.text, d.label, "scam-ads")


def davey():
    d = _rd("DaveyD347/synthetic-phishing-emails", "**/t*.jsonl")
    return _df(d.text, d.label, "davey-phish", 3000)  # built from templates: capped


def darkknight():
    d = _rd("darkknight25/phishing_benign_email_dataset", "*.jsonl")
    return _df(d.subject.fillna("") + "\n" + d.body.fillna(""), d.label.eq("phishing"), "darkknight-phish")


def persuasion():  # real people asking for a donation: benign persuasive dialogues
    d = _rd("spawn99/PersuasionForGood", "data/*.parquet")
    t = d.groupby("B2", sort=False).apply(lambda g: " ".join(f"Person {int(r.B4) + 1}: {r.Unit}" for r in g.itertuples()), include_groups=False)
    return _df(t, [0] * len(t), "persuasion4good")


def febri():
    d = _rd("Febriyansyah/phishing-emails-multilingual", "*.csv")
    d = d[d.language == "en"]
    return _df(d.text, d.label, "febri-phish")


def phone_synth():
    d = _rd("shakeleoatmeal/phone-scam-detection-synthetic", "data/*.parquet")
    return _df(d.dialogue, d.label, "phone-scam-synth", 500)


def _extra(name):
    from sc import extra_test as X
    d = getattr(X, name)()
    return _df(d.text, d.label, d.source.iloc[0], 500)


TRAIN = [infosec4tc, discord, jobs, ads, davey, darkknight, persuasion, febri]
EVAL = [lambda: _extra("llmgen"), lambda: _extra("tamarillo"), phone_synth]

if __name__ == "__main__":
    for part, F in (("train", TRAIN), ("eval", EVAL)):
        for f in F:
            d = f()
            print(part, d.source.iloc[0], d.label.value_counts().to_dict(), "median words", int(d.text.str.split().str.len().median()), "|", d[d.label == d.label.max()].text.iloc[0][:110].replace("\n", " "))
