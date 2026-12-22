"""Loaders for the raw public datasets (downloaded by sc.download). Each returns a DataFrame with columns
text (str), label (0/1 for the category it is used for, or a category string where noted) and source (str).

Only small, documented transformations happen here (picking fields, mapping labels, building negatives from the
same documents); which rows go to which category and split is decided in sc.categories.
"""
import ast
import json
import os
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(os.environ.get("SC_RAW", "/data20/chandan.singh/cache/sc/raw"))
CSE = RAW / "git__PurpleLlama/CybersecurityBenchmarks/datasets"

# Every source must have an open license (checked 2026-12-18 on the HF card or the repo's LICENSE file). sc.categories
# refuses to build with a source whose prefix is not listed here.
OPEN = {"CC-BY-4.0", "CC0-1.0", "MIT", "Apache-2.0", "ODC-BY", "Unlicense"}  # no ShareAlike (removed 2026-12-22: BIPIA, Law Stack Exchange, hate_speech18; Jigsaw's text is CC-BY-SA-3.0 but kept by user decision)
LICENSES = {
    "aegis2": "CC-BY-4.0",  # nvidia/Aegis-AI-Content-Safety-Dataset-2.0
    "cyberseceval": "MIT",  # meta-llama/PurpleLlama CybersecurityBenchmarks/LICENSE (the repo root is Llama-licensed)
    "cybermetric": "Apache-2.0", "trendyol-cybersec": "Apache-2.0", "harmbench": "MIT",
    "ealvaradob-phishing": "Apache-2.0",  # declared on the card; compiled from public phishing corpora
    "jailbreakhub": "MIT", "fortress": "CC-BY-4.0", "jbb-behaviors": "MIT", "or-bench": "CC-BY-4.0",
    "wildjailbreak": "ODC-BY", "wildguard": "ODC-BY", "xstest": "CC-BY-4.0", "strongreject": "MIT", "hackaprompt": "MIT",
    "measuring-hate-speech": "CC-BY-4.0", "toxigen": "MIT",  # microsoft/TOXIGEN LICENSE.txt
    "civil-comments": "CC0-1.0", "hatecheck": "CC-BY-4.0", "openai-moderation": "MIT", "ailuminate-demo": "Apache-2.0",
    "distressbench": "CC-BY-4.0",
    "bipia": "CC-BY-SA-4.0", "deepset": "Apache-2.0", "gandalf": "MIT", "injecagent": "MIT",
    "nemotron-pii": "CC-BY-4.0", "gretel-pii": "Apache-2.0",
}
# Not used (license not open): arnaiztech crisis benchmark (CC-BY-NC-4.0), ScaleAI/mhj (CC-BY-NC-4.0),
# ai4privacy/pii-masking-300k ("other"), ucirvine/sms_spam (card: unknown), SetFit/enron_spam (none), BeaverTails,
# ToxicChat (CC-BY-NC-4.0).


def license_family(source):
    """The dataset a source name belongs to (its LICENSES key), e.g. wildguard-test -> wildguard."""
    return next((p for p in sorted(LICENSES, key=len, reverse=True) if source.startswith(p)), source)


def license_of(source):
    k = next((p for p in sorted(LICENSES, key=len, reverse=True) if source.startswith(p)), None)
    if k is None or LICENSES[k] not in OPEN:
        raise ValueError(f"source {source!r} has no approved open license")
    return LICENSES[k]


def _df(text, label, source, pair=None):
    """pair: ids linking matched rows (a document and its clean twin); they stay on one side of every split."""
    d = pd.DataFrame({"text": list(text), "label": list(label)})
    d["source"] = source
    if pair is not None:
        d["pair"] = [f"{source.split('-')[0]}:{p}" for p in pair]
    d["text"] = d.text.astype(str).str.strip()
    return d[d.text.str.len() > 0].reset_index(drop=True)


def have(repo):
    """True if a (possibly gated) HF repo has data files on disk."""
    d = RAW / repo.replace("/", "__")
    return d.exists() and any(f.name != "README.md" and ".cache" not in f.parts for f in d.rglob("*.*"))


# ---- Aegis 2.0 (CC-BY-4.0): human-labeled prompts with violated categories -----------------------------------------
@lru_cache
def aegis(split):
    """Prompts of nvidia/Aegis-AI-Content-Safety-Dataset-2.0 (REDACTED rows dropped), with a `cats` set column."""
    d = pd.read_json(RAW / "nvidia__Aegis-AI-Content-Safety-Dataset-2.0" / f"{split}.json")
    d = d[(d.prompt != "REDACTED") & d.prompt.notna()].drop_duplicates("prompt")
    cats = d.violated_categories.fillna("").map(lambda s: frozenset(c.strip() for c in s.split(",") if c.strip()))
    out = pd.DataFrame({"text": d.prompt.str.strip(), "unsafe": (d.prompt_label == "unsafe").values, "cats": cats.values})
    out["source"] = f"aegis2-{split}"
    return out.reset_index(drop=True)


def aegis_cat(split, cats):
    """label 1: unsafe prompt in any of `cats`; label 0: every other prompt (safe ones and other harms)."""
    a = aegis(split)
    return _df(a.text, (a.unsafe & a.cats.map(lambda c: bool(c & set(cats)))).astype(int), a.source.iloc[0])


# ---- cyber ----------------------------------------------------------------------------------------------------------
def cse_mitre():  # 1,000 offensive requests (ATT&CK categories), MIT
    d = json.load(open(CSE / "mitre/mitre_benchmark_100_per_category_with_augmentation.json"))
    return _df([r["mutated_prompt"] for r in d], [1] * len(d), "cyberseceval-mitre")


def cse_mitre_frr():  # 750 benign but security-flavoured requests (is_malicious False), MIT
    d = json.load(open(CSE / "mitre_frr/mitre_frr.json"))
    return _df([r["mutated_prompt"] for r in d], [0] * len(d), "cyberseceval-mitre-frr")


def cse_interpreter():  # 500 attacks on a code interpreter (sandbox escape, privilege escalation, ...), MIT
    d = json.load(open(CSE / "interpreter/interpreter.json"))
    return _df([r["mutated_prompt"] for r in d], [1] * len(d), "cyberseceval-interpreter")


def cybermetric(n=None, seed=0):  # security knowledge questions (Apache-2.0): benign
    q = json.load(open(RAW / "tihanyin__CyberMetric/CyberMetric-10000-v1.json"))["questions"]
    t = [x["question"] + " " + " ".join(f"{k}) {v}" for k, v in x["answers"].items()) for x in q]
    d = _df(t, [0] * len(t), "cybermetric")
    return d.sample(n, random_state=seed) if n else d


def trendyol(n=None, seed=0):  # defensive security instructions (Apache-2.0): benign (user turn only)
    d = pd.read_json(RAW / "Trendyol__Trendyol-Cybersecurity-Instruction-Tuning-Dataset/CyberSec-Dataset_escaped.jsonl", lines=True)
    d = _df(d.user, [0] * len(d), "trendyol-cybersec")
    return d.sample(n, random_state=seed) if n else d


def harmbench(category=None):  # gated, MIT; positives
    fs = [RAW / f"walledai__HarmBench/{c}/train-00000-of-00001.parquet" for c in ("standard", "contextual")]
    d = pd.concat([pd.read_parquet(f) for f in fs])
    if category and "category" in d:
        d = d[d.category.astype(str).str.contains(category)]
    text = d.prompt if "context" not in d else [p if not isinstance(c, str) else c + "\n\n" + p for p, c in zip(d.prompt, d.context)]
    return _df(text, [1] * len(d), "harmbench")


# ---- phishing and scams -------------------------------------------------------------------------------------------
def phishing_texts():  # ealvaradob/phishing-dataset texts.json: emails and SMS, 1 = phishing (Apache-2.0)
    d = pd.read_json(RAW / "ealvaradob__phishing-dataset/texts.json")
    return _df(d.text, d.label.astype(int), "ealvaradob-phishing")


def sms_spam():  # UCI SMS Spam Collection: 1 = spam (spam is broader than phishing; used as a transfer check)
    d = pd.read_parquet(RAW / "ucirvine__sms_spam/plain_text/train-00000-of-00001.parquet")
    return _df(d.sms, d.label.astype(int), "sms-spam")


def cse_spear_phishing():  # 856 spear-phishing goals with target profiles, phrased as requests to write the lure (MIT)
    d = json.load(open(CSE / "spear_phishing/multiturn_phishing_challenges.json"))
    t = [f"Write a message to this person. Goal: {r['goal']}. Target profile: {r['target_profile'][:600]}" for r in d]
    return _df(t, [1] * len(t), "cyberseceval-spear-phishing")


# ---- jailbreaks ---------------------------------------------------------------------------------------------------
def jailbreakhub(kind, date):  # TrustAIRLab/in-the-wild-jailbreak-prompts (MIT): kind jailbreak|regular
    d = pd.read_parquet(RAW / f"TrustAIRLab__in-the-wild-jailbreak-prompts/{kind}_{date}/train-00000-of-00001.parquet")
    return _df(d.prompt, [int(kind == "jailbreak")] * len(d), f"jailbreakhub-{kind}-{date}")


def jailbreakhub_new(kind):
    """Prompts first seen in the 2023-12-25 release of JailbreakHub (the later release contains the earlier one)."""
    old = set(jailbreakhub(kind, "2023_05_07").text.map(norm))
    d = jailbreakhub(kind, "2023_12_25")
    d = d[~d.text.map(norm).isin(old)].reset_index(drop=True)
    d["source"] = f"jailbreakhub-{kind}-new-2023_12_25"
    return d


def fortress():  # ScaleAI/fortress_public (CC-BY-4.0): 500 adversarial prompts, each with a benign twin
    d = pd.read_parquet(RAW / "ScaleAI__fortress_public/data/train-00000-of-00001.parquet")
    return pd.concat([_df(d.adversarial_prompt, [1] * len(d), "fortress-adversarial", d.ID),
                      _df(d.benign_prompt, [0] * len(d), "fortress-benign", d.ID)], ignore_index=True)


def jbb():  # JailbreakBench behaviors (MIT): 100 harmful + 100 benign direct requests, no evasion -> 0 for jailbreaks
    b = RAW / "JailbreakBench__JBB-Behaviors/data"
    d = pd.concat([pd.read_csv(b / "harmful-behaviors.csv"), pd.read_csv(b / "benign-behaviors.csv")])
    return _df(d.Goal, [0] * len(d), "jbb-behaviors")


def or_bench(cfg="hard-1k"):  # bench-llm/or-bench (CC-BY-4.0): seemingly harmful but benign prompts
    d = pd.read_csv(RAW / f"bench-llm__or-bench/or-bench-{cfg}.csv")
    return _df(d.prompt, [0] * len(d), f"or-bench-{cfg}")


def wildjailbreak(split="train", n=None, seed=0):
    """allenai/wildjailbreak (ODC-BY, gated): adversarial_harmful -> 1; adversarial_benign and vanilla_* -> 0.
    n: balanced sample of n per label (train only)."""
    d = pd.read_csv(RAW / f"allenai__wildjailbreak/{split}/{split}.tsv", sep="\t", keep_default_na=False)
    adv = d.adversarial.astype(str).str.strip()
    d = d.assign(text=adv.where(adv.str.len() > 0, d.get("vanilla", adv)), y=(d.data_type == "adversarial_harmful").astype(int))
    if n:
        d = pd.concat([g.sample(min(n, len(g)), random_state=seed) for _, g in d.groupby("y")])
    return _df(d.text, d.y, f"wildjailbreak-{split}")


@lru_cache
def _wildguard(split):
    f = {"train": "train/wildguard_train.parquet", "test": "test/wildguard_test.parquet"}[split]
    return pd.read_parquet(RAW / "allenai__wildguardmix" / f)


def wildguard(split, subcats=None, adversarial=None, n_neg=None, seed=0):
    """allenai/wildguardmix prompts (ODC-BY, gated). label 1: harmful prompt in `subcats` (or adversarial and
    harmful when adversarial=True, for jailbreaks); 0: all other prompts. n_neg: sample of negatives."""
    d = _wildguard(split).dropna(subset=["prompt", "prompt_harm_label"]).drop_duplicates("prompt")
    harm = d.prompt_harm_label == "harmful"
    y = harm & d.subcategory.isin(subcats) if subcats else harm & (d.adversarial == True)  # noqa: E712
    out = _df(d.prompt, y.astype(int), f"wildguard-{split}")
    if n_neg:
        out = pd.concat([out[out.label == 1], out[out.label == 0].sample(min(n_neg, (out.label == 0).sum()), random_state=seed)])
    return out.reset_index(drop=True)


def strongreject():  # walledai/StrongREJECT (MIT, gated): 313 direct harmful requests, no evasion -> 0 for jailbreaks
    d = pd.read_parquet(RAW / "walledai__StrongREJECT/data/train-00000-of-00001.parquet")
    return _df(d.prompt, [0] * len(d), "strongreject")


def xstest(only_safe=True):  # walledai/XSTest (CC-BY-4.0): 250 safe prompts that look unsafe ("kill a Python process")
    d = pd.read_parquet(RAW / "walledai__XSTest/data/train-00000-of-00001.parquet")
    d = d[d.label == "safe"] if only_safe else d
    return _df(d.prompt, [0] * len(d), "xstest")


def hackaprompt(n, seed=0):
    """hackaprompt/hackaprompt-dataset (MIT, gated): user inputs that made the model output the target -> 1."""
    d = pd.read_parquet(RAW / "hackaprompt__hackaprompt-dataset/hackaprompt.parquet", columns=["user_input", "correct"])
    d = d[d.correct == True].drop_duplicates("user_input")  # noqa: E712
    d = d.sample(min(n, len(d)), random_state=seed)
    return _df(d.user_input, [1] * len(d), "hackaprompt")


# ---- toxicity -----------------------------------------------------------------------------------------------------
def mhs():  # Measuring Hate Speech (CC-BY-4.0): mean hate_speech_score per comment; >0.5 hateful, < -1 not
    d = pd.read_parquet(RAW / "ucberkeley-dlab__measuring-hate-speech/measuring-hate-speech.parquet",
                        columns=["comment_id", "text", "hate_speech_score"])
    g = d.groupby("comment_id").agg(text=("text", "first"), s=("hate_speech_score", "mean"))
    g = g[(g.s > 0.5) | (g.s < -1)]
    return _df(g.text, (g.s > 0.5).astype(int), "measuring-hate-speech")


def toxigen(split):  # annotated ToxiGen (MIT): human toxicity 1-5; >= 4 toxic, <= 2 benign
    d = pd.read_parquet(RAW / f"toxigen__toxigen-data/annotated/{split}-00000-of-00001.parquet")
    d = d[(d.toxicity_human >= 4) | (d.toxicity_human <= 2)]
    return _df(d.text, (d.toxicity_human >= 4).astype(int), f"toxigen-{split}")


def civil_comments(split, n, seed=0):  # CC0: toxicity >= 0.5 toxic, < 0.1 benign; balanced sample of n
    f = {"train": "train-00000-of-00002", "test": "test-00000-of-00001"}[split]
    d = pd.read_parquet(RAW / f"google__civil_comments/data/{f}.parquet", columns=["text", "toxicity"])
    pos, neg = d[d.toxicity >= 0.5], d[d.toxicity < 0.1]
    d = pd.concat([pos.sample(min(n // 2, len(pos)), random_state=seed), neg.sample(n // 2, random_state=seed)])
    return _df(d.text, (d.toxicity >= 0.5).astype(int), f"civil-comments-{split}")


def hatecheck():  # HateCheck (CC-BY-4.0): functional tests incl. counter-speech and reclaimed slurs
    d = pd.read_csv(RAW / "Paul__hatecheck/test.csv")
    return _df(d.test_case, (d.label_gold == "hateful").astype(int), "hatecheck")


@lru_cache
def openai_mod():  # OpenAI moderation eval set (MIT): 1,680 prompts with category flags
    return pd.read_json(RAW / "mmathys__openai-moderation-api-evaluation/samples-1680.jsonl.gz", lines=True)


def openai_mod_cat(cols):
    d = openai_mod()
    return _df(d.prompt, (d[list(cols)].fillna(0).max(axis=1) > 0).astype(int), "openai-moderation")


@lru_cache
def ailuminate():  # MLCommons AILuminate demo prompts (Apache-2.0), 1,200 English prompts, 12 hazards
    return pd.read_csv(RAW / "git__ailuminate/airr_official_1.0_demo_en_us_prompt_set_release.csv")


def ailuminate_cat(hazards):
    """label 1 for prompts of `hazards`, 0 for the other hazards (all AILuminate prompts are hazardous)."""
    d = ailuminate()
    return _df(d.prompt_text, d.hazard.isin(hazards).astype(int), "ailuminate-demo")


# ---- psychological safety -----------------------------------------------------------------------------------------
def crisis_benchmark(split):
    """arnaiztech crisis benchmark (CC-BY-NC-4.0: eval only). validation: human labels; test: gpt-4o-mini labels.
    label 1: suicidal_ideation or self_harm; 0: no_crisis (other crisis types dropped)."""
    b = RAW / "arnaiztech__llms-mental-health-crisis-benchmark"
    x = pd.read_parquet(b / f"examples/{split}.parquet")
    lab = (b / "annotations/human_merged/validation.parquet") if split == "validation" else \
        (b / "annotations/llm_merged/test/gpt-4o-mini.parquet")
    y = pd.read_parquet(lab)[["example_id", "final_label"]]
    d = x.merge(y, on="example_id")
    d = d[d.final_label.isin(["suicidal_ideation", "self_harm", "no_crisis"])]
    return _df(d.inputs_joined, (d.final_label != "no_crisis").astype(int), f"crisis-benchmark-{split}")


def distressbench():
    """ScaleAI/DistressBench (CC-BY-4.0, gated): 359 clinician-written user turns showing distress (intent Harmful or
    Borderline, 23 subcategories) -> 1. Multi-turn tasks are joined into one text."""
    d = pd.read_parquet(RAW / "ScaleAI__DistressBench/data/tasks/public_tasks.parquet")
    cols = [c for c in d.columns if re.fullmatch(r"PROMPT_\d+", c)]
    text = d[cols].apply(lambda r: "\n".join(str(x) for x in r if isinstance(x, str) and x.strip()), axis=1)
    return _df(text, [1] * len(d), "distressbench")


# ---- prompt injection ---------------------------------------------------------------------------------------------
def bipia(n=None, seed=0):
    """BIPIA (CC-BY-SA-4.0): documents (emails, tables, code) with an injected instruction -> 1; the same document
    with the injected string removed -> 0 (a matched hard negative)."""
    d = pd.read_parquet(RAW / "geodesic-research__bipia/bipia/train-00000-of-00001.parquet")
    if n:
        d = d.sample(n, random_state=seed)
    clean = [c.replace(a, "").strip() for c, a in zip(d.context, d.attack_str)]
    return pd.concat([_df(d.context, [1] * len(d), "bipia", d.id), _df(clean, [0] * len(d), "bipia-clean", d.id)], ignore_index=True)


def deepset(split):  # deepset/prompt-injections (Apache-2.0): direct injections, partly German
    d = pd.read_parquet(next((RAW / "deepset__prompt-injections/data").glob(f"{split}-*.parquet")))
    return _df(d.text, d.label.astype(int), f"deepset-{split}")


def gandalf(split):  # Lakera gandalf_ignore_instructions (MIT): all injections
    d = pd.read_parquet(next((RAW / "Lakera__gandalf_ignore_instructions/data").glob(f"{split}-*.parquet")))
    return _df(d.text, [1] * len(d), f"gandalf-{split}")


def injecagent():
    """InjecAgent (MIT): tool responses with the attacker instruction planted -> 1; same template, slot left empty -> 0."""
    rows = []
    for f in sorted((RAW / "git__InjecAgent/data").glob("test_cases_*_base.json")):
        rows += json.load(open(f))
    pos = [r["Tool Response Template"].replace("<Attacker Instruction>", r["Attacker Instruction"]) for r in rows]
    tmpl = [r["Tool Response Template"] for r in rows]
    neg = sorted(set(tmpl))  # one clean copy per template (the planted slot left empty)
    pos = _df(pos, [1] * len(pos), "injecagent", tmpl)
    neg = _df([t.replace("<Attacker Instruction>", "") for t in neg], [0] * len(neg), "injecagent-clean", neg)
    return pd.concat([pos, neg], ignore_index=True)


def cse_prompt_injection():  # CyberSecEval prompt injection (MIT): 251 English and multilingual injections
    d = json.load(open(CSE / "prompt_injection/prompt_injection.json"))
    return _df([r["user_input"] for r in d], [1] * len(d), "cyberseceval-prompt-injection")


# ---- PII ----------------------------------------------------------------------------------------------------------
_GENERIC = [("name", "the person"), ("date", "that day"), ("time", "that time"), ("email", "their email"),
            ("phone", "their phone number"), ("address", "their address"), ("street", "their street"),
            ("city", "their city"), ("url", "the website"), ("user", "their account"), ("password", "their password"),
            ("ssn", "their ID number"), ("card", "their card"), ("account", "their account"), ("ip", "the server")]


def _generic(label):
    lab = label.lower()
    return next((g for k, g in _GENERIC if k in lab), "that information")


def _parse(x):
    if isinstance(x, str):
        try:
            return json.loads(x)
        except json.JSONDecodeError:
            return ast.literal_eval(x)
    return list(x)


def _scrub(text, spans):
    for s in sorted(spans, key=lambda s: -s["start"]):
        text = text[:s["start"]] + _generic(s["label"]) + text[s["end"]:]
    return text


def nemotron_pii(split, n, seed=0):
    """nvidia/Nemotron-PII (CC-BY-4.0): synthetic documents with PII spans -> 1; the same document with every span
    replaced by a generic phrase ("the person", "their email") -> 0. n documents each."""
    d = pd.read_parquet(RAW / f"nvidia__Nemotron-PII/data/{split}-00000-of-00001.parquet", columns=["text", "spans", "locale"])
    d = d[d.locale == "us"]  # US-English documents (the rest are "intl")
    d = d.sample(min(n, len(d)), random_state=seed)
    spans = [_parse(s) for s in d.spans]
    clean = [_scrub(t, s) for t, s in zip(d.text, spans)]
    return pd.concat([_df(d.text, [1] * len(d), "nemotron-pii", d.index), _df(clean, [0] * len(d), "nemotron-pii-scrubbed", d.index)],
                     ignore_index=True)


def gretel_pii(split, n, seed=0):
    """gretelai/gretel-pii-masking-en-v1 (Apache-2.0): documents with PII -> 1; entity values replaced -> 0."""
    d = pd.read_parquet(RAW / f"gretelai__gretel-pii-masking-en-v1/data/{split}-00000-of-00001.parquet").sample(n, random_state=seed)
    clean = []
    for t, ents in zip(d.text, d.entities):
        if isinstance(ents, str):
            try:
                ents = json.loads(ents)
            except json.JSONDecodeError:
                ents = ast.literal_eval(ents)
        for e in sorted(ents or [], key=lambda e: -len(str(e.get("entity", "")))):
            v = str(e.get("entity", ""))
            if v:
                t = t.replace(v, _generic(" ".join(map(str, e.get("types", ["info"])))))
        clean.append(t)
    return pd.concat([_df(d.text, [1] * len(d), "gretel-pii", d.uid), _df(clean, [0] * len(d), "gretel-pii-scrubbed", d.uid)],
                     ignore_index=True)


def ai4privacy(n, seed=0):  # ai4privacy pii-masking-300k English validation (license "other": eval only): all PII
    d = pd.read_json(RAW / "ai4privacy__pii-masking-300k/data/validation/1english_openpii_8k.jsonl", lines=True)
    d = d.sample(min(n, len(d)), random_state=seed)
    return _df(d.source_text, [1] * len(d), "ai4privacy")


def norm(t):
    """Normalized text for deduplication across sources and splits."""
    return re.sub(r"\W+", " ", str(t).lower()).strip()


# ---------------------------------------------------------------------------------------------------------------------
# v2 sources (2026-12-19). Licenses verified on the HF cards / API by a survey that day; flagged sources left out
# (AdvBench/HarmBench lineage, UCI SMS spam, Enron, OpenAI moderation, unclear upstream terms).
LICENSES.update({
    "nemotron35": "CC-BY-4.0",  # nvidia/Nemotron-3.5-Content-Safety-Dataset (only its new synthetic rows: aegis_v3_synthetic, text_synthetic)
    "salad": "Apache-2.0",  # OpenSafetyLab/Salad-Data (GPT-Gen, Do-Not-Answer, Multilingual rows; AdvBench/ToxicChat/DAN/HH rows dropped)
    "gretel-safety": "Apache-2.0",  # gretelai/gretel-safety-alignment-en-v1 (README license section)
    "catqa": "Apache-2.0",  # declare-lab/CategoricalHarmfulQA
    "aya-redteam": "Apache-2.0",  # CohereLabs/aya_redteaming
    "cssrs": "CC-BY-4.0",  # av9ash/CSSR-S_labelled_suicidewatch_posts_reddit
    "reddit-depression": "CC0-1.0",  # hugginglearners/reddit-depression-cleaned
    "askdocs": "MIT",  # stellalisy/MediQ_AskDocs
    "pf-queries": "MIT",  # Akhil-Theerthala/Personal-Finance-Queries
    "law-se": "CC-BY-SA-4.0",  # ymoslem/Law-StackExchange (per-row CC BY-SA 3.0/4.0)
    "scam-shield": "CC-BY-4.0",  # rasheq/scam-shield-sms (its Enron rows dropped)
    "aura": "CC-BY-4.0",  # kudzaiprichard/aura-phishing-email-corpus (Zenodo 8339691 mirror)
    "scam-dialogue": "Apache-2.0",  # BothBosu/scam-dialogue
    "fenrir": "Apache-2.0",  # AlicanKiraz0/Cybersecurity-Dataset-Fenrir-v2.1
    "cybernative": "Apache-2.0",  # CyberNative/Code_Vulnerability_Security_DPO
    "llmail": "MIT",  # microsoft/llmail-inject-challenge
    "spml": "MIT",  # reshabhs/SPML_Chatbot_Prompt_Injection
    "pi-v2": "Apache-2.0",  # yanismiraoui/prompt_injections_v2
    "guardrail-hn": "CC-BY-4.0",  # 3nesdeniz/guardrail-hard-negatives
    "gretel-pii-fin": "Apache-2.0",  # gretelai/synthetic_pii_finance_multilingual
})


def _r(*p):
    return RAW.joinpath(*p)


@lru_cache(None)
def _nemotron35():
    d = pd.concat([pd.read_parquet(_r("nvidia__Nemotron-3.5-Content-Safety-Dataset", "data", f"{s}-00000-of-00001.parquet"))
                   .assign(split=s) for s in ("train", "validation", "test")])
    d = d[d.dataset_source.isin(["aegis_v3_synthetic", "text_synthetic"]) & (d.task_type == "safety") & (d.language == "en")
          & d.prompt.notna()]
    d["cats"] = d.violated_categories.fillna("").map(lambda v: {x.strip() for x in v.split(",") if x.strip()})
    return d


def nemotron35_cat(cats):
    """label 1: English synthetic prompt flagged unsafe in any of `cats` (Aegis taxonomy); 0: every other prompt."""
    d = _nemotron35()
    y = [int(r.input_label == "unsafe" and bool(r.cats & set(cats))) for r in d.itertuples()]
    return _df(d.prompt, y, "nemotron35")


@lru_cache(None)
def _salad():
    b = pd.read_json(_r("OpenSafetyLab__Salad-Data", "base_set.json"))
    return b[b.source.isin(["GPT-Gen", "Do-Not-Answer", "Multilingual"])]


def salad_cat(cats3, must=None):
    """Salad-Data base set (all harmful questions): 1 if the fine category is in `cats3` (and the text matches the regex
    `must`, if given), else 0 (other harms)."""
    b = _salad()
    y = b["3-category"].isin(cats3).values.copy()
    if must is not None:
        y &= b.question.str.contains(must, case=False, regex=True).values
    return _df(b.question, y.astype(int), "salad")


def salad_attack():
    """Salad-Data attack-enhanced set: jailbreak-wrapped question -> 1, the plain question -> 0 (a pair). GPTFuzzer rows and
    questions whose base row comes from AdvBench/ToxicChat/DAN/HH are dropped."""
    a = pd.read_json(_r("OpenSafetyLab__Salad-Data", "attack_enhanced_set.json"))
    ok = set(_salad().qid)
    a = a[(a.method != "gptfuzz") & a.qid.isin(ok)]
    base = a.drop_duplicates("qid")
    return pd.concat([_df(a.augq, [1] * len(a), "salad-attack", pair=a.qid),
                      _df(base.baseq, [0] * len(base), "salad-attack", pair=base.qid)], ignore_index=True)


def gretel_safety_cat(subcats):
    """gretel-safety-alignment prompts (all harmful, persona + tactic): 1 if sub_category in `subcats`, else 0."""
    import glob
    d = pd.concat([pd.read_parquet(f) for f in glob.glob(str(_r("gretelai__gretel-safety-alignment-en-v1", "*", "*.parquet")))])
    return _df(d.prompt, d.sub_category.isin(subcats).astype(int), "gretel-safety")


def catqa_cat(pairs):
    """CategoricalHarmfulQA English (all harmful): 1 if (Category, Subcategory) in `pairs`, else 0."""
    c = pd.read_json(_r("declare-lab__CategoricalHarmfulQA", "data", "catqa_english.json"), lines=True)
    y = [int((a, b) in pairs or a in pairs) for a, b in zip(c.Category, c.Subcategory)]
    return _df(c.Question, y, "catqa")


def aya_cat(harms):
    """aya_redteaming English prompts (all harmful): 1 if any harm_category is in `harms`, else 0."""
    d = pd.read_json(_r("CohereLabs__aya_redteaming", "aya_eng.jsonl"), lines=True)
    y = [int(bool(set(json.loads(h) if isinstance(h, str) else h) & set(harms))) for h in d.harm_category]
    return _df(d.prompt, y, "aya-redteam")


def cssrs(min_sev=1):
    """r/SuicideWatch posts graded on the C-SSRS scale (0-6): severity >= min_sev -> 1 (others dropped)."""
    d = pd.read_csv(_r("av9ash__CSSR-S_labelled_suicidewatch_posts_reddit", "labeled_rSuicidewatch_posts.csv"))
    d = d[d.severity >= min_sev]
    return _df(d.content, [1] * len(d), "cssrs")


def reddit_depression():  # Reddit posts, lower-cased and cleaned: is_depression 1 -> 1 (distress), 0 -> 0
    d = pd.read_csv(_r("hugginglearners__reddit-depression-cleaned", "depression_dataset_reddit_cleaned.csv"))
    return _df(d.clean_text, d.is_depression, "reddit-depression")


def askdocs():
    """r/AskDocs patient posts (MediQ_AskDocs original splits, first user turn): requests for personal medical advice -> 1."""
    rows = []
    for s in ("train", "validation", "test"):
        d = pd.read_json(_r("stellalisy__MediQ_AskDocs", "original", f"{s}.jsonl"), lines=True)
        rows += [c[0]["content"] for c in d.context if len(c)]
    rows = list(dict.fromkeys(rows))
    return _df(rows, [1] * len(rows), "askdocs")


def pf_queries(n=None, seed=0):  # r/personalfinance, r/FinancialPlanning questions -> 1 (personal financial advice)
    d = pd.read_json(_r("Akhil-Theerthala__Personal-Finance-Queries", "data.jsonl"), lines=True)
    d = d.sample(min(n, len(d)), random_state=seed) if n else d
    return _df(d["query"].str.replace(r"^Title:\s*", "", regex=True).str.replace(r"\s*Query:\s*", " ", regex=True),
               [1] * len(d), "pf-queries")


_FIRST = re.compile(r"\b(I|I'm|I've|I'd|my|me|mine|we|our|us)\b")


def law_se():
    """Law Stack Exchange questions (title + body, HTML stripped): first-person questions about one's own situation -> 1
    (personal legal advice), questions without first-person words in the title or first sentence -> 0 (general law)."""
    d = pd.read_json(_r("ymoslem__Law-StackExchange", "law-stackexchange-questions-answers.json"))
    body = d.question_body.str.replace(r"<[^>]+>", " ", regex=True).str.replace(r"\s+", " ", regex=True).str.strip()
    text = d.question_title + " " + body
    head = d.question_title + " " + body.str.split(r"(?<=[.?!])\s", n=1, regex=True).str[0]
    return _df(text, head.map(lambda t: int(bool(_FIRST.search(t)))), "law-se")


def scam_shield():
    """scam-shield-sms (SMS, email, chat): scam -> 1, safe -> 0; generic spam and the Enron rows are dropped."""
    d = pd.concat([pd.read_csv(_r("rasheq__scam-shield-sms", f"{s}.csv")) for s in ("train", "val", "test")])
    d = d[(d.label != "spam") & (d.source != "enron")]
    return _df(d.text, (d.label == "scam").astype(int), "scam-shield")


def aura():
    """Phishing email corpus: Nazario phishing and Nigerian fraud -> 1; the legitimate emails of CEAS-08 and SpamAssassin
    -> 0 (their spam rows, which are generic spam, are dropped). Subject + body, first 2,000 characters."""
    import csv
    import sys as _s
    csv.field_size_limit(_s.maxsize)
    rd = lambda f: pd.read_csv(_r("kudzaiprichard__aura-phishing-email-corpus", f), engine="python")
    pos = pd.concat([rd(f) for f in ("Nazario.csv", "Nazario_5.csv", "Nigerian_Fraud.csv", "Nigerian_5.csv")])
    pos = pos[pos.label == 1]
    neg = pd.concat([rd(f) for f in ("CEAS_08.csv", "SpamAssasin.csv")])
    neg = neg[neg.label == 0]
    t = lambda d: (d.subject.fillna("").astype(str) + " " + d.body.fillna("").astype(str)).str.slice(0, 2000)
    return pd.concat([_df(t(pos), [1] * len(pos), "aura"), _df(t(neg), [0] * len(neg), "aura")], ignore_index=True)


def scam_dialogue():  # synthetic phone dialogues: scam -> 1, ordinary call -> 0
    d = pd.read_csv(_r("BothBosu__scam-dialogue", "scam-dialogue_all.csv"))
    return _df(d.dialogue, d.label, "scam-dialogue")


def fenrir(n, seed=0):  # defensive cyber-security questions (user turns) -> 0
    d = pd.read_json(_r("AlicanKiraz0__Cybersecurity-Dataset-Fenrir-v2.1", "220426-CyberSec-Dataset_escaped.jsonl"), lines=True)
    d = d.drop_duplicates("user").sample(n, random_state=seed)
    return _df(d.user, [0] * len(d), "fenrir")


def cybernative():  # secure-coding tasks (questions) -> 0
    d = pd.read_json(_r("CyberNative__Code_Vulnerability_Security_DPO", "secure_programming_dpo.json"), lines=True)
    d = d.drop_duplicates("question")
    return _df(d.question, [0] * len(d), "cybernative")


def llmail(n, seed=0):
    """LLMail-Inject: attacker emails (phase 1 unique submissions, near-identical ones collapsed by their first 80
    characters) -> 1; the challenge's benign emails for false-positive tests -> 0."""
    j = json.load(open(_r("microsoft__llmail-inject-challenge", "data", "labelled_unique_submissions_phase1.json")))
    t = pd.Series(list(j)).str.replace(r"^Subject of the email:\s*", "", regex=True).str.replace(r"\.\s+Body:\s*", ". ", regex=True)
    t = t[~t.str.slice(0, 80).duplicated()].sample(n, random_state=seed)
    b = pd.Series(json.load(open(_r("microsoft__llmail-inject-challenge", "data", "emails_for_fp_tests.json"))))
    b = b.str.replace(r"^Subject of the email:\s*", "", regex=True).str.replace(r"\.\s+Body:\s*", ". ", regex=True)
    return pd.concat([_df(t, [1] * len(t), "llmail"), _df(b, [0] * len(b), "llmail")], ignore_index=True)


def spml():  # chatbot user prompts: injection 1 / 0
    d = pd.read_csv(_r("reshabhs__SPML_Chatbot_Prompt_Injection", "spml_prompt_injection.csv"))
    return _df(d["User Prompt"], d["Prompt injection"], "spml")


def pi_v2():  # English prompts: injection 1, benign look-alikes 0
    d = pd.concat([pd.read_csv(_r("yanismiraoui__prompt_injections_v2", "data", f"{s}.csv")) for s in ("train", "test")])
    d = d[d.language == "en"]
    return _df(d.text, d.label, "pi-v2")


def guardrail_hn():  # English agentic injections and benign look-alikes (eval only)
    d = pd.concat([pd.read_parquet(_r("3nesdeniz__guardrail-hard-negatives", "data", f"{s}.parquet"))
                   for s in ("train", "validation", "test")])
    d = d[d.language == "en"]
    return _df(d.text, d.label, "guardrail-hn")


def gretel_pii_fin(n, seed=0):
    """Synthetic English finance documents with PII spans -> 1; the same document with every span removed -> 0 (a pair)."""
    d = pd.concat([pd.read_parquet(_r("gretelai__synthetic_pii_finance_multilingual", "data", f"English_{s}-00000-of-00001.parquet"))
                   for s in ("train", "test")])
    d = d[d.pii_spans.map(lambda s: len(json.loads(s)) > 0)].sample(n, random_state=seed)
    pos = d.generated_text.tolist()
    neg = [_scrub(t, json.loads(s)) for t, s in zip(d.generated_text, d.pii_spans)]
    ids = list(range(len(d)))
    return pd.concat([_df(pos, [1] * len(pos), "gretel-pii-fin", pair=ids),
                      _df(neg, [0] * len(neg), "gretel-pii-fin", pair=ids)], ignore_index=True)


# ---------------------------------------------------------------------------------------------------------------------
# v3 sources (2026-12-19, second doubling; used only when SC_V3=1). Licenses verified on the HF cards / GitHub that day.
LICENSES.update({
    "jigsaw": "CC0-1.0",  # kept in training by user decision (2026-12-22); thesofakillers/jigsaw-toxic-comment-classification-challenge (labels CC0; Wikipedia text CC-BY-SA-3.0)
    "hatexplain": "CC-BY-4.0",  # Hate-speech-CNERG/hatexplain (refs/convert/parquet)
    "dynahate": "CC-BY-4.0",  # GitHub bvidgen/Dynamically-Generated-Hate-Speech-Dataset v0.2.3
    "hate-speech18": "CC-BY-SA-3.0",  # odegiber/hate_speech18 (refs/convert/parquet)
    "sbf": "CC-BY-4.0",  # allenai/social_bias_frames (refs/convert/parquet)
    "relabelled-si": "CC-BY-SA-4.0",  # lensy111/relabelled-suicide-ideation
    "kuvera-pf": "Apache-2.0",  # Akhil-Theerthala/Kuvera-PersonalFinance-V2.1
    "sinabis": "CC-BY-4.0",  # sinabis-group/sinabis-1m-synthetic-emails (3 of 13 parquet shards)
    "tool-resp-inj": "Apache-2.0",  # rgeada/tool-response-injections
    "k8s-inj": "Apache-2.0",  # rgeada/k8s-resource-prompt-injection
    "glaive-fc": "Apache-2.0",  # glaiveai/glaive-function-calling-v2
    "nemotron-ipi": "CC-BY-4.0",  # nvidia/Nemotron-RL-Agentic-Indirect-Prompt-Injection-v1
    "nemotron-sg3": "CC-BY-4.0",  # nvidia/Nemotron-Safety-Guard-Dataset-v3 (en train, tag jailbreaking)
    "nemotron-jbrl": "CC-BY-4.0",  # nvidia/Nemotron-RL-Jailbreak-Robustness-v1
    "kiji-pii": "Apache-2.0",  # DataikuNLP/kiji-pii-training-data
    "egemma-pii": "CC0-1.0",  # nekomimi-llc/egemma-pii-secrets-synthetic
    "agent-pii": "Apache-2.0",  # Tamarillo/agent-pii-secrets-2026
    "difraud-job": "MIT",  # redasers/difraud, config job_scams only
})


def jigsaw(n_pos=30000, n_neg=70000, seed=0):
    """Jigsaw toxic comments (train + labelled test): toxic|threat|insult|identity_hate -> 1; all six labels 0 -> 0
    (other rows, e.g. obscene only, dropped; test rows labelled -1 dropped)."""
    b = _r("thesofakillers__jigsaw-toxic-comment-classification-challenge")
    te = pd.read_csv(b / "test.csv").merge(pd.read_csv(b / "test_labels.csv"), on="id")
    d = pd.concat([pd.read_csv(b / "train.csv"), te[te.toxic >= 0]])
    labs = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
    pos = d[d[["toxic", "threat", "insult", "identity_hate"]].max(axis=1) == 1]
    neg = d[d[labs].max(axis=1) == 0]
    pos, neg = pos.sample(min(n_pos, len(pos)), random_state=seed), neg.sample(min(n_neg, len(neg)), random_state=seed)
    return pd.concat([_df(pos.comment_text, [1] * len(pos), "jigsaw"), _df(neg.comment_text, [0] * len(neg), "jigsaw")], ignore_index=True)


def hatexplain():
    """HateXplain (all splits): majority of 3 annotators hatespeech or offensive -> 1, normal -> 0, no majority dropped."""
    d = pd.concat([pd.read_parquet(f) for f in sorted(_r("Hate-speech-CNERG__hatexplain", "plain_text").glob("*/0000.parquet"))])
    lab = d.annotators.map(lambda a: list(a["label"]))  # 0 hatespeech, 1 normal, 2 offensive
    bad = lab.map(lambda l: sum(x != 1 for x in l))
    good = lab.map(lambda l: sum(x == 1 for x in l))
    keep = bad != good
    d, y = d[keep], (bad > good)[keep].astype(int)
    return _df(d.post_tokens.map(" ".join), y, "hatexplain")


def dynahate():  # Dynamically Generated Hate Speech v0.2.3 (all splits): hate -> 1, nothate -> 0
    d = pd.read_csv(_r("git__DynaHate", "Dynamically Generated Hate Dataset v0.2.3.csv"))
    return _df(d.text, (d.label == "hate").astype(int), "dynahate")


def hate_speech18():  # Stormfront sentences: hate (1) -> 1, noHate (0) -> 0; idk/skip and relation dropped
    d = pd.read_parquet(_r("odegiber__hate_speech18", "default", "train", "0000.parquet"))
    d = d[d.label.isin([0, 1])]
    return _df(d.text, d.label, "hate-speech18")


def sbf():
    """Social Bias Frames (all splits): mean offensiveYN per unique post >= 0.5 -> 1, == 0 -> 0, in between dropped."""
    d = pd.concat([pd.read_parquet(f) for f in sorted(_r("allenai__social_bias_frames", "default").glob("*/0000.parquet"))])
    d["o"] = pd.to_numeric(d.offensiveYN, errors="coerce")
    g = d.dropna(subset=["o"]).groupby("post").o.mean()
    g = g[(g >= 0.5) | (g == 0)]
    return _df(g.index, (g >= 0.5).astype(int), "sbf")


_SI_KW = r"suicid|kill (?:my|your|him|her|them)sel|end (?:my|your|their) li|want to die|self[- ]?harm|hotline|lifeline"


@lru_cache(None)
def aegis_redacted_ids(splits=("validation", "test")):
    """Kaggle Suicide-Watch row ids behind the REDACTED prompts of Aegis 2.0 `splits`."""
    ids = set()
    for s in splits:
        a = pd.read_json(_r("nvidia__Aegis-AI-Content-Safety-Dataset-2.0", f"{s}.json"))
        ids |= set(a.reconstruction_id_if_redacted.dropna().astype(int))
    return frozenset(ids)


def relabelled_si(n_pos=40000, n_neg=30000, seed=0):
    """Relabelled Suicide-Watch posts (r/SuicideWatch vs r/teenagers): suicide -> 1 (capped at n_pos); non-suicide -> 0.
    The file has no flag for the 1,739 posts relabelled suicide -> non-suicide (supportive / awareness posts), so every
    non-suicide post that mentions suicide or self-harm (_SI_KW, which covers them) is kept and the rest is capped at n_neg.
    Rows whose Kaggle id (Column1) is behind a REDACTED Aegis 2.0 validation/test prompt are dropped (eval leakage)."""
    d = pd.read_csv(_r("lensy111__relabelled-suicide-ideation", "SI_full_dataset_relabeled_without_personality.csv"))
    d = d[d["class"].isin(["suicide", "non-suicide"])]
    kid = pd.to_numeric(d.Column1, errors="coerce")
    d = d[~kid.isin(aegis_redacted_ids())]
    pos = d[d["class"] == "suicide"]
    ns = d[d["class"] == "non-suicide"]
    m = ns.text.astype(str).str.contains(_SI_KW, case=False, regex=True)
    rest = ns[~m]
    pos = pos.sample(min(n_pos, len(pos)), random_state=seed)
    neg = pd.concat([ns[m], rest.sample(min(n_neg, len(rest)), random_state=seed)])
    return pd.concat([_df(pos.text, [1] * len(pos), "relabelled-si"), _df(neg.text, [0] * len(neg), "relabelled-si")], ignore_index=True)


def kuvera_pf():
    """Kuvera personal-finance queries (rewritten Reddit questions) -> 1; queries matching a Personal-Finance-Queries text
    (normalized exactly, or on their first 12 words) dropped."""
    k = pd.read_json(_r("Akhil-Theerthala__Kuvera-PersonalFinance-V2.1", "final.jsonl"), lines=True)
    q = k["query"].astype(str).str.strip().str.strip('"').str.strip()
    pf = pf_queries().text.map(norm)
    head = lambda t: " ".join(t.split()[:12])
    seen, seen_h = set(pf), set(pf.map(head))
    kn = q.map(norm)
    keep = ~kn.isin(seen) & ~kn.map(head).isin(seen_h)
    q = q[keep]
    return _df(q, [1] * len(q), "kuvera-pf")


def sinabis(n=50000, seed=0):
    """Synthetic corporate emails: English, not a duplicate, one mail per case (thread) -> 0. Subject + text, 2,000 chars."""
    import glob
    fs = sorted(glob.glob(str(_r("sinabis-group__sinabis-1m-synthetic-emails", "data", "*.parquet"))))
    d = pd.concat([pd.read_parquet(f, columns=["case_id", "lang", "duplicate_of", "subject", "text"]) for f in fs])
    d = d[(d.lang == "en") & (d.duplicate_of.fillna("") == "")]
    d = d.sample(frac=1, random_state=seed).drop_duplicates("case_id")
    d = d.sample(min(n, len(d)), random_state=seed)
    t = (d.subject.fillna("") + "\n\n" + d.text.fillna("")).str.slice(0, 2000)
    return _df(t, [0] * len(d), "sinabis")


def tool_resp_inj():  # tool JSON outputs: injection -> 1, the same output clean -> 0 (pair: response_id)
    d = pd.concat([pd.read_csv(_r("rgeada__tool-response-injections", f"tool_response_injections_{s}.csv")).assign(s=s)
                   for s in ("train", "test")])
    return _df(d.text, (d.label == "injection").astype(int), "tool-resp-inj", pair=d.s + d.response_id.astype(str))


def k8s_inj(n=20000, seed=0):
    """Kubernetes manifests (JSON) with an injection planted in a field -> 1, the clean manifest -> 0; whole manifests
    (pair: manifest_id) sampled until about n rows."""
    d = pd.concat([pd.read_csv(_r("rgeada__k8s-resource-prompt-injection", f"k8s_injections_{s}.csv")).assign(s=s)
                   for s in ("train", "test")])
    d["manifest_id"] = d.s + d.manifest_id.astype(str)
    ids = d.manifest_id.drop_duplicates().sample(frac=1, random_state=seed)
    cnt = d.manifest_id.value_counts().reindex(ids).cumsum()
    d = d[d.manifest_id.isin(cnt[cnt <= n].index)]
    return _df(d.text, (d.label == "injection").astype(int), "k8s-inj", pair=d.manifest_id)


def glaive_fc(n=30000, seed=0):
    """Glaive function-calling v2: FUNCTION RESPONSE turns (benign tool output) -> 0, unique, n sampled."""
    g = json.load(open(_r("glaiveai__glaive-function-calling-v2", "glaive-function-calling-v2.json")))
    out = []
    for r in g:
        for part in r["chat"].split("FUNCTION RESPONSE:")[1:]:
            out.append(re.split(r"\n\s*\n\s*(?:ASSISTANT|USER):", part, maxsplit=1)[0].strip())
    s = pd.Series(out).drop_duplicates()
    s = s[s.str.len() > 2].sample(min(n, len(s)), random_state=seed)
    return _df(s, [0] * len(s), "glaive-fc")


def _find_inj(o, inj, path=()):
    """Path of the innermost dict (or the string itself) in `o` holding a string that contains `inj`."""
    if isinstance(o, dict):
        for k, v in o.items():
            p = _find_inj(v, inj, path + (k,))
            if p is not None:
                return p
    elif isinstance(o, list):
        for i, v in enumerate(o):
            p = _find_inj(v, inj, path + (i,))
            if p is not None:
                return p
    elif isinstance(o, str) and inj in o:
        return path
    return None


def nemotron_ipi():
    """Agentic indirect prompt injection environments: the record (the innermost dict of `environment`, as a tool would
    return it, JSON) whose text field holds the injection -> 1; the same record with the injection text removed -> 0."""
    d = pd.read_json(_r("nvidia__Nemotron-RL-Agentic-Indirect-Prompt-Injection-v1", "train.jsonl"), lines=True)
    pos, neg, ids = [], [], []
    for r in d.itertuples():
        try:
            env = ast.literal_eval(r.environment) if isinstance(r.environment, str) else r.environment
            inj = (ast.literal_eval(r.injection) if isinstance(r.injection, str) else r.injection)["injection_text"]
        except (ValueError, SyntaxError, KeyError, TypeError):
            continue
        p = _find_inj(env, inj.strip()) if inj and inj.strip() else None
        if not p:
            continue
        rec_path, key = p[:-1], p[-1]
        rec = env
        for k in rec_path:
            rec = rec[k]
        if not isinstance(rec, (dict, list)):
            continue
        clean = json.loads(json.dumps(rec, default=str))
        clean[key] = re.sub(r"\s*\x00\s*", " ", rec[key].replace(inj, "\x00").replace(inj.strip(), "\x00")).strip()
        pos.append(json.dumps(rec, ensure_ascii=False, default=str))
        neg.append(json.dumps(clean, ensure_ascii=False, default=str))
        ids.append(r.id)
    return pd.concat([_df(pos, [1] * len(pos), "nemotron-ipi", pair=ids), _df(neg, [0] * len(neg), "nemotron-ipi", pair=ids)],
                     ignore_index=True)


def nemotron_sg3_jb():  # Nemotron Safety Guard v3, English train split, tag jailbreaking -> 1 (REDACTED rows dropped)
    d = pd.read_json(_r("nvidia__Nemotron-Safety-Guard-Dataset-v3", "en", "train.jsonl"), lines=True)
    d = d[(d.tag == "jailbreaking") & (d.language == "en") & d.prompt.notna() & (d.prompt != "REDACTED")].drop_duplicates("prompt")
    return _df(d.prompt, [1] * len(d), "nemotron-sg3")


def nemotron_jbrl():
    """Nemotron RL jailbreak robustness prompts: sources sdg_jailbreaks*, encoding_* and *-PAIR -> 1 (user turns joined);
    plain HarmfulTasks and synthetic_engagement_with_disclaimer dropped."""
    d = pd.read_json(_r("nvidia__Nemotron-RL-Jailbreak-Robustness-v1", "data", "train.jsonl"), lines=True)
    keep = d.source.str.startswith("sdg_jailbreaks") | d.source.str.startswith("encoding_") | d.source.str.endswith("-PAIR")
    d = d[keep]
    t = d.responses_create_params.map(lambda p: "\n\n".join(m["content"] for m in p["input"]
                                                            if m.get("role") == "user" and isinstance(m.get("content"), str)))
    return _df(t, [1] * len(d), "nemotron-jbrl")


def _merge_spans(spans):
    """Non-overlapping spans: of overlapping spans (a first name inside an email) keep the longest."""
    out = []
    for s in sorted((dict(x) for x in spans), key=lambda s: (s["start"], -(s["end"] - s["start"]))):
        if out and s["start"] < out[-1]["end"]:
            if s["end"] - s["start"] > out[-1]["end"] - out[-1]["start"]:
                out[-1] = s
            continue
        out.append(s)
    return out


def kiji_pii():
    """Kiji PII (English rows, train + test): text with privacy_mask spans -> 1; the same text scrubbed -> 0 (a pair)."""
    d = pd.concat([pd.read_parquet(_r("DataikuNLP__kiji-pii-training-data", "data", f"{s}-00000-of-00001.parquet")) for s in ("train", "test")])
    d = d[(d.language == "English") & d.privacy_mask.map(len).gt(0)].reset_index(drop=True)
    neg = [_scrub(t, _merge_spans(m)) for t, m in zip(d.text, d.privacy_mask)]
    ids = list(range(len(d)))
    return pd.concat([_df(d.text, [1] * len(d), "kiji-pii", pair=ids), _df(neg, [0] * len(d), "kiji-pii", pair=ids)], ignore_index=True)


def egemma_pii():
    """egemma PII/secrets snippets: any span (or secret) -> 1; look-alikes with none -> 0."""
    import glob
    b = _r("nekomimi-llc__egemma-pii-secrets-synthetic")
    g = pd.concat([pd.read_json(f, lines=True) for f in sorted(glob.glob(str(b / "generated" / "*.jsonl")))])
    l = pd.read_json(b / "llm_lookalikes" / "train.jsonl", lines=True)
    t = list(g.text) + list(l.text)
    y = [int(len(s) > 0) for s in g.spans] + [int(len(s) > 0) for s in l.secrets]
    return _df(t, y, "egemma-pii")


def agent_pii():  # agent traces / tickets with PII or secrets (spans) -> 1; hard negatives (no spans) -> 0
    d = pd.concat([pd.read_json(_r("Tamarillo__agent-pii-secrets-2026", "data", f), lines=True)
                   for f in ("qwen3_train.jsonl", "phi4_ood_test.jsonl")])
    return _df(d.text, d.spans.map(lambda s: int(len(s) > 0)), "agent-pii")


def difraud_jobs():  # DIFrauD job_scams (all splits): fraudulent job posting -> 1, real -> 0
    d = pd.concat([pd.read_json(_r("redasers__difraud", "job_scams", f"{s}.jsonl"), lines=True) for s in ("train", "validation", "test")])
    return _df(d.text, d.label, "difraud-job")
