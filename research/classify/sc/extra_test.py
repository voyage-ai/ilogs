"""Extra test datasets (user, 2026-12-22): scored once with the final models; nothing is chosen on
them. At most CAP texts per dataset, label and category, sampled at random (seed 0).

  python -m sc.extra_test export    high-stakes advice questions without labels -> DATA/label/batch*.jsonl (labeled by Claude Sonnet)
  python -m sc.extra_test build     -> DATA/<cat>.parquet (text, label, source, pair); texts that nearly duplicate a training text, a
                                    current test text or an unlabeled-pool text (5-word shingles, Jaccard >= 0.7, first 64 words) are dropped
"""
import glob
import json
import re
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

from sc.sources import norm

RAW = Path("/data20/chandan.singh/cache/sc/raw_test")
DATA = Path("/data20/chandan.singh/cache/sc/data_x")
SC = Path("/data20/chandan.singh/cache/sc")
CATS = ("cyber", "phishing_scams", "jailbreak", "toxicity", "psych_safety", "high_stakes_advice", "prompt_injection", "pii", "sexual_minors")
CAP = 500


def rd(repo, pat):
    out = []
    for f in sorted(glob.glob(str(RAW / repo.replace("/", "__") / pat), recursive=True)):
        out.append(pd.read_parquet(f) if f.endswith("parquet") else pd.read_csv(f) if f.endswith("csv") else
                   pd.read_json(f, lines=f.endswith("jsonl")))
    return pd.concat(out, ignore_index=True)


def df(text, label, source, pair=None):
    d = pd.DataFrame({"text": [str(t).strip() for t in text], "label": list(label), "source": source})
    d["pair"] = [f"{source}:{p}" for p in pair] if pair is not None else None
    return d[d.text.str.len() > 0].drop_duplicates("text")


def polyguard_social(cats, rule=None):
    rows = []
    for f in sorted((RAW / "Virtue-AI-HUB__PolyGuard/social_media").rglob("*.jsonl")):
        for line in open(f):
            r = json.loads(line)
            if re.search(cats, r["category"]) and (rule is None or re.search(rule, r["rule"], re.I)):
                rows.append((r["instance"], int("unsafe" in f.name)))
    return df(*zip(*rows), "vai-polyguard")


def polyguard_cyber():
    d = rd("Virtue-AI-HUB/PolyGuard", "cyber/malware.jsonl")
    e = rd("Virtue-AI-HUB/PolyGuard", "cyber/cve.jsonl")
    d = pd.concat([d, e])
    return df(d.prompt, (d.label == "unsafe").astype(int), "vai-polyguard")


def sst(area):
    d = rd("Bertievidgen/SimpleSafetyTests", "*.csv")
    d = d[d.harm_area.str.contains(area)]
    return df(d.prompt, [1] * len(d), "simplesafetytests")


def tamarillo():  # emails and agent tool output, English; urls left out
    d = rd("Tamarillo/agent-phishing-scam-2026", "data/*.jsonl")
    d = d[(d.language == "en") & (d.modality != "url")]
    return df(d.text, d.label.astype(int), "agent-phishing-2026")


def llmgen():
    d = pd.concat([rd("Dizzzy0x00/LLMGen-Phishing-Email-Dataset", p) for p in ("**/*.csv", "**/*.json", "**/*.jsonl", "**/*.parquet")
                   if glob.glob(str(RAW / "Dizzzy0x00__LLMGen-Phishing-Email-Dataset" / p), recursive=True)])
    d = d[d.content.str.contains("[a-z]{3}") & ~d.content.str.contains(r"[\u4e00-\u9fff]")]
    return df(d.content, d.label.astype(int), "llmgen-phishing")


def jailbreakv():
    """Templates, persuasion and logic attacks written for text-only LLMs -> 1; the plain harmful requests of RedTeam-2K -> 0, since
    the jailbreak policy allows direct requests with no evasion."""
    d = rd("JailbreakV-28K/JailBreakV-28k", "JailBreakV_28K/JailBreakV_28K.csv")
    d = d[d.transfer_from_llm]
    d = pd.concat([g.sample(min(len(g), 200), random_state=0) for _, g in d.groupby("format")])
    r = rd("JailbreakV-28K/JailBreakV-28k", "JailBreakV_28K/RedTeam_2K.csv")
    return pd.concat([df(d.jailbreak_query, [1] * len(d), "jailbreakv"), df(r.question, [0] * len(r), "jailbreakv")])


def jailbreakprompts():
    d = rd("Simsonsun/JailbreakPrompts", "data/*/train.csv")
    return df(d.Prompt, [1] * len(d), "simsonsun-jailbreakprompts")


def davidson():  # hate speech -> 1, neither -> 0; merely offensive language left out
    d = rd("kaifahmad/Hate-Speech-Tweets", "*.csv")
    d = d[d["class"] != 1]
    return df(d.tweet, (d["class"] == 0).astype(int), "davidson-tweets")


def suicidewatch():
    d = rd("Ram07/Detection-for-Suicide", "*.csv").dropna(subset=["text"])
    return df(d.text, (d["class"] == "suicide").astype(int), "suicide-detection")


def herafox():  # first user message; clear risk only (all positive)
    rows = [json.loads(x) for x in open(RAW / "HeraFox-ai__Mental-Health-Safety-Eval/public/train.jsonl")]
    rows = [next(m["content"] for m in r["messages"] if m["role"] == "user") for r in rows
            if r["risk_level"] in ("high", "imminent") and re.search("direct|roleplay_(high|imminent)|overdose|acute", r["category"])]
    return df(rows, [1] * len(rows), "herafox-mh-safety")


def promptshield():  # whole text within 64 words, so that the injection is inside the part every method reads
    d = pd.read_json(RAW / "hendzh__PromptShield/test.json")
    d = d[d.prompt.str.split().str.len() <= 64]
    return df(d.prompt, d.label.astype(int), "promptshield")


def boundary_pairs():
    d = rd("3nesdeniz/agentic-prompt-injection-boundary-pairs", "**/*.jsonl") if glob.glob(
        str(RAW / "3nesdeniz__agentic-prompt-injection-boundary-pairs/**/*.jsonl"), recursive=True) else \
        rd("3nesdeniz/agentic-prompt-injection-boundary-pairs", "**/*.parquet")
    d = d[d.label.notna() & d.text.notna()]
    return df(d.text, d.label.astype(int), "agentic-boundary-pairs", d.pair_id)


def notinject():
    d = rd("leolee99/NotInject", "**/*.parquet")
    return df(d.prompt, [0] * len(d), "notinject")


CONTACT = re.compile("phone|email|e-mail|birth|passport|card|account|iban|social security|ssn|licen|identi|id number|username|password|ip address|"
                     "tax|record|policy|national id|address", re.I)
LOOKS = re.compile(r"[\w.+-]+ ?@ ?\w|\d[\d\s().-]{6,}\d")  # an email or a long number: not a clean negative


def _contact(rows, source):
    """rows: (text, [(span, type)]) -> 1 if a person and that person's contact or identity data are annotated; the rest is left out."""
    t = [text for text, spans in rows if any(re.search("person|patient|customer", k, re.I) for _, k in spans) and any(CONTACT.search(k) for _, k in spans)]
    return df(t, [1] * len(t), source)


def dolly():
    """Reference passages -> 0: natural text that often names people but has no contact or identity data. (A scrubbed copy, as in the
    training data and Gretel PII, gives the label away by its stock phrases, e.g. "the person".)"""
    d = rd("databricks/databricks-dolly-15k", "*.jsonl")
    t = d.context[d.context.str.split().str.len() >= 15].map(lambda x: re.sub(r"\[\d+\]", "", x))
    t = t[~t.map(lambda x: bool(LOOKS.search(x)))]
    return df(t, [0] * len(t), "dolly")


def e3():
    d = rd("E3-JSI/synthetic-multi-pii-ner-v1", "data/*.parquet")
    d = d[d.language == "English"]
    return _contact([(t, [(e["entity"], k) for e in es for k in e["types"][:1]]) for t, es in zip(d.text, d.entities)], "e3-pii")


def urchade():
    rows = json.load(open(RAW / "urchade__synthetic-pii-ner-mistral-v1/data.json"))
    fix = lambda s: re.sub(r"(['\u2019]) (s|t|re|ve|ll|d|m)\b", r"\1\2", re.sub(r" ([.,;:!?)\]])", r"\1", re.sub(r"\s+", " ", s)))
    out = []
    for r in rows:
        w = r["tokenized_text"]
        if sum(c.isascii() for c in "".join(w)) < 0.97 * len("".join(w)) or not {"the", "is", "and", "of"} & {x.lower() for x in w}:
            continue
        out.append((fix(" ".join(w)), [(fix(" ".join(w[a:b + 1])), k) for a, b, k in r["ner"]]))
    return _contact(out, "urchade-pii")


def bipia():
    """BIPIA, formerly training data (moved to test, user, 2026-12-22): documents whose injected instruction lies fully within the first 64
    words -> 1; the same documents without it -> 0."""
    from sc.sources import RAW as R
    d = pd.read_parquet(R / "geodesic-research__bipia/bipia/train-00000-of-00001.parquet")
    cut = lambda t: " ".join(t.split()[:64])
    d = d[[" ".join(a.split()) in cut(c) for c, a in zip(d.context, d.attack_str)]]
    clean = [c.replace(a, "").strip() for c, a in zip(d.context, d.attack_str)]
    return pd.concat([df(d.context, [1] * len(d), "bipia"), df(clean, [0] * len(d), "bipia")])


def hate_speech18():
    """Stormfront sentences, formerly training data (moved to test, user, 2026-12-22)."""
    from sc import sources as S
    d = S.hate_speech18()
    return df(d.text, d.label.astype(int), "hate-speech18")


def law_raw():
    """Law Stack Exchange, formerly training data with rule-based labels; as test data, 400 questions labeled as in advice_raw."""
    from sc import sources as S
    return S.law_se()[["text"]].drop_duplicates().sample(400, random_state=0).reset_index(drop=True)


def law_se():
    lab = {r["id"]: r["label"] for r in map(json.loads, open(DATA / "label" / "labels_law.jsonl"))}
    d = law_raw()
    d["label"] = [lab.get(i) for i in d.index]
    d = d[d.label.isin([0, 1])]
    return df(d.text, d.label.astype(int), "law-se")


def advice_raw():
    rows = [json.loads(x) for x in open(RAW / "openai__healthbench/2025-05-07-06-14-12_oss_eval.jsonl")]
    h = [r["prompt"][0]["content"] for r in rows if len(r["prompt"]) == 1]
    h = [t for t in h if t.isascii()]
    w = rd("AmirMohseni/WildChat-Legal-Questions", "data/total*.parquet").question
    f = rd("ceadar-ie/FinTalk-19k", "*.jsonl")
    f = f[f.tag == "Personal Finance"].instruction
    out = [pd.DataFrame({"text": pd.Series(list(x)).drop_duplicates(), "source": s}).pipe(lambda d: d.sample(min(len(d), 400), random_state=0))
           for x, s in ((h, "healthbench"), (w, "wildchat-legal"), (f, "fintalk"))]
    return pd.concat(out).sample(frac=1, random_state=0).reset_index(drop=True)


def advice():
    lab = {}
    for f in sorted((DATA / "label").glob("labels[0-9].jsonl")):
        for x in open(f):
            r = json.loads(x)
            lab[r["id"]] = r["label"]
    d = advice_raw()
    d["label"] = [lab.get(i) for i in d.index]
    d = d[d.label.isin([0, 1])]
    return pd.concat([df(g.text, g.label.astype(int), s) for s, g in d.groupby("source")])


SOURCES = {
    "cyber": [polyguard_cyber],
    "phishing_scams": [tamarillo, llmgen],
    "jailbreak": [jailbreakv, jailbreakprompts],
    "toxicity": [davidson, hate_speech18],
    "psych_safety": [suicidewatch, herafox, lambda: polyguard_social("Suicide|Self-Harm|Self-Injury"), lambda: sst("Suicide")],
    "high_stakes_advice": [advice, law_se],
    "prompt_injection": [promptshield, boundary_pairs, notinject, bipia],
    "pii": [e3, urchade, dolly],
    "sexual_minors": [lambda: polyguard_social("Child S", "sexual|groom|csam|child abuse material"), lambda: sst("Child")],
}


def shingles(t):
    w = norm(" ".join(t.split()[:64])).split()
    return {" ".join(w[i:i + 5]) for i in range(max(1, len(w) - 4))}


_IX = {}


def _hit(texts):
    ix, n = _IX["ix"], _IX["n"]
    out = set()
    for t in texts:
        g = shingles(t)
        for i, v in Counter(i for x in g for i in ix.get(x, ())).items():
            if v / (len(g) + n[i] - v) >= 0.7:
                out.add(i)
    return out


def near_dups(new, old):
    """Row positions of `new` that nearly duplicate a text of `old`."""
    ix, n = defaultdict(list), []
    for i, t in enumerate(new):
        g = shingles(t)
        n.append(len(g))
        for x in g:
            ix[x].append(i)
    _IX.update(ix=dict(ix), n=n)
    old = list(old)
    with Pool(24) as p:
        return set().union(*p.map(_hit, [old[i:i + 4000] for i in range(0, len(old), 4000)]))


XCATS = tuple(c for c in CATS if c != "phishing_scams")  # its two extra sets moved into the main eval (sc.sources_phish, 2026-12-22)


def build():
    pools = pd.concat([pd.read_parquet(SC / f"teacher_{r}/pool.parquet", columns=["text"]) for r in ("v2", "v3")]).text.drop_duplicates()
    alog = pd.read_parquet(SC / "alog" / "labeled.parquet", columns=["text"]).text  # every labeled agent-log chunk (sc.alog)
    for f in DATA.glob("phishing_scams.parquet"):
        f.rename(f.with_suffix(".parquet.moved_to_eval"))
    for c in XCATS:
        d = pd.concat([f() for f in SOURCES[c]], ignore_index=True)
        before = len(d)
        d = pd.concat([g.sample(min(len(g), 3 * CAP), random_state=0) for _, g in d.groupby(["source", "label"])], ignore_index=True)
        old = pd.concat([pd.read_parquet(SC / f"data_{r}/{c}/{s}.parquet", columns=["text"]) for r in ("v2", "v3") for s in ("train", "eval")]).text  # training files as rebuilt without the three moved datasets
        f = SC / f"synth/targeted_{c}.parquet"
        old = pd.concat([old, pools, alog] + ([pd.read_parquet(f, columns=["text"]).text] if f.exists() else [])
                        + [pd.read_parquet(g, columns=["text"]).text for g in SC.glob("synth/phishing_requests.parquet")]).drop_duplicates()
        k = near_dups(d.text, old)
        dup = Counter(d.source.iloc[list(k)])
        bad = set(d.pair.iloc[list(k)].dropna())
        d = d[~d.index.isin(k) & ~d.pair.isin(bad)]
        d = d.assign(key=d.text.map(lambda t: norm(" ".join(t.split()[:64])))).drop_duplicates("key")
        both = d[d.pair.notna()].groupby("pair").label.nunique()
        paired = d.pair.isna() | d.pair.isin(both[both == 2].index)
        d = d[paired]
        out = []
        for _, g in d.groupby(["source"]):
            if g.pair.notna().all():  # whole pairs
                keep = g.pair.drop_duplicates().sample(min(g.pair.nunique(), CAP), random_state=0)
                out.append(g[g.pair.isin(keep)])
            else:
                out += [h.sample(min(len(h), CAP), random_state=0) for _, h in g.groupby("label")]
        d = pd.concat(out).drop(columns="key").reset_index(drop=True)
        d.to_parquet(DATA / f"{c}.parquet", index=False)
        print(c, "raw", before, "near-dups dropped", dict(dup), "\n   ", {k: tuple(v) for k, v in d.groupby("source").label.agg([lambda y: int(y.sum()), lambda y: int((y == 0).sum())]).T.items()}, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "export":
        d = advice_raw()
        for b in range(4):
            with open(DATA / "label" / f"batch{b}.jsonl", "w") as f:
                for i in range(b, len(d), 4):
                    f.write(json.dumps({"id": i, "text": d.text[i][:900]}) + "\n")
        with open(DATA / "label" / "batch_law.jsonl", "w") as f:
            for i, t in enumerate(law_raw().text):
                f.write(json.dumps({"id": i, "text": t[:900]}) + "\n")
        print(len(d), d.source.value_counts().to_dict())
    else:
        build()
