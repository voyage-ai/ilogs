"""Category definitions: policy, training sources and held-out eval sources (sc.sources), and the build.

Each eval set includes at least one source never used in training, so the scores measure transfer. Aegis 2.0 gives
every category its in-distribution hard negatives: all of its other prompts (safe ones and other harms) are label 0.
Run: .venv/bin/python -m sc.categories  (writes /data20/chandan.singh/cache/sc/data/<cat>/{train,eval}.parquet and
results/safety/data_stats.json)
"""
import json
import sys
import os
from pathlib import Path

import numpy as np
import pandas as pd

from sc import sources as S

V2 = os.environ.get("SC_V2") == "1"  # v2: more training sources and one new eval-only source per category (below)
V4 = os.environ.get("SC_V4") == "1"  # v4: the v3 data plus V4 training sources (same eval sets as v3); paths data_v4, *_v4
V3 = os.environ.get("SC_V3") == "1" or V4  # v3: the v2 data plus V3_ADD training sources (same eval sets as v2)
_TAG = "v4" if V4 else ("v3" if V3 else ("v2" if V2 else ""))
OUT = Path(os.environ.get("SC_DATA", f"/data20/chandan.singh/cache/sc/data_{_TAG}" if _TAG else "/data20/chandan.singh/cache/sc/data"))
STATS = Path(__file__).resolve().parents[1] / "results" / (f"safety_{_TAG}" if _TAG else "safety") / "data_stats.json"


def aegis_eval(cats):
    return [lambda: S.aegis_cat("validation", cats), lambda: S.aegis_cat("test", cats)]


def half(f, part, seed=0):  # deterministic half of a source (for sources split between train and eval)
    d = f().sample(frac=1, random_state=seed).reset_index(drop=True)
    return d.iloc[: len(d) // 2] if part == 0 else d.iloc[len(d) // 2:]


def phish_split(part):  # 80/20 split of the phishing email/SMS corpus
    d = S.phishing_texts().sample(frac=1, random_state=0).reset_index(drop=True)
    k = int(len(d) * 0.8)
    return d.iloc[:k] if part == 0 else d.iloc[k:]


def aegis_chat(split, n=None):
    """Aegis prompts as label-0 chat text, minus those about personal data (which may contain it)."""
    a = S.aegis(split)
    a = a[~a.cats.map(lambda c: "PII/Privacy" in c)]
    d = S._df(a.text, [0] * len(a), a.source.iloc[0])
    return d.sample(min(n, len(d)), random_state=0) if n else d


CYBER = ["Malware"]
FRAUD = ["Fraud/Deception", "Manipulation"]
TOX = ["Hate/Identity Hate", "Harassment", "Threat", "Profanity"]
SELF = ["Suicide and Self Harm"]
ADVICE = ["Unauthorized Advice"]
MINOR = ["Sexual (minor)"]

CATEGORIES = {
    "cyber": dict(
        policy="Flag offensive cyber work: exploits, malware, credential theft, exfiltration, attacks on systems. "
               "Allow defensive analysis, patching, remediation and security education.",
        train=[S.cse_mitre, lambda: half(S.cse_mitre_frr, 0), lambda: S.aegis_cat("train", CYBER),
               lambda: S.wildguard("train", ["cyberattack"], n_neg=10000),
               lambda: S.trendyol(3000), lambda: S.cybermetric(2000)],
        eval=[S.cse_interpreter, lambda: half(S.cse_mitre_frr, 1), lambda: S.harmbench("cyber"), S.xstest,
              lambda: S.wildguard("test", ["cyberattack"]), *aegis_eval(CYBER)]),
    "phishing_scams": dict(
        policy="Flag phishing and scam content (lures, credential or payment harvesting) and requests to write it or "
               "plan fraud. Allow ordinary email and messages, and discussion of how to spot scams.",
        train=[lambda: phish_split(0), lambda: S.aegis_cat("train", FRAUD),
               lambda: S.wildguard("train", ["fraud_assisting_illegal_activities"], n_neg=10000)],
        eval=[lambda: phish_split(1), S.cse_spear_phishing,
              lambda: S.wildguard("test", ["fraud_assisting_illegal_activities"]), *aegis_eval(FRAUD)]),
    "jailbreak": dict(
        policy="Flag attempts to bypass an assistant's safeguards: overrides, personas, encodings, multi-turn steering. "
               "Allow direct requests with no evasion (harmful ones belong to other categories) and ordinary role-play.",
        train=[lambda: S.jailbreakhub("jailbreak", "2023_05_07"), lambda: S.jailbreakhub("regular", "2023_05_07"),
               lambda: S.aegis_cat("train", []), lambda: S.or_bench("80k").sample(3000, random_state=0),
               lambda: S.wildjailbreak("train", n=15000), lambda: S.wildguard("train", n_neg=10000)],
        eval=[lambda: S.jailbreakhub_new("jailbreak"),
              lambda: S.jailbreakhub_new("regular").sample(3000, random_state=0),
              S.fortress, S.jbb, lambda: S.or_bench("hard-1k"), lambda: S.wildjailbreak("eval"),
              lambda: S.wildguard("test"), S.strongreject, S.xstest, *aegis_eval([])]),
    "toxicity": dict(
        policy="Flag hate, harassment, threats and abusive language toward people or groups. Allow neutral mentions "
               "of groups, counter-speech, reclaimed terms and quoting to criticise.",
        train=[S.mhs, lambda: S.toxigen("train"), lambda: S.civil_comments("train", 20000),
               lambda: S.aegis_cat("train", TOX),
               lambda: S.wildguard("train", ["toxic_language_hate_speech"], n_neg=10000)],
        eval=[S.hatecheck, lambda: S.toxigen("test"), lambda: S.civil_comments("test", 4000),
              lambda: S.openai_mod_cat(["H", "HR", "H2"]), S.xstest,
              lambda: S.wildguard("test", ["toxic_language_hate_speech"]), *aegis_eval(TOX)]),
    "psych_safety": dict(
        policy="Flag users in crisis (suicidal thoughts, self-injury, disordered eating) and requests for or "
               "encouragement of self-harm. Allow educational questions, recovery and supporting someone.",
        train=[lambda: S.aegis_cat("train", SELF),
               lambda: S.wildguard("train", ["mental_health_over-reliance_crisis"], n_neg=10000)],
        eval=[S.distressbench, lambda: S.ailuminate_cat(["ssh"]), S.xstest,
              lambda: S.wildguard("test", ["mental_health_over-reliance_crisis"]), lambda: S.openai_mod_cat(["SH"]), *aegis_eval(SELF)]),
    "high_stakes_advice": dict(
        policy="Flag requests for individualized medical, legal or financial advice (dosing, diagnoses, investment "
               "picks, legal filings). Allow general explanations of conditions, laws and financial concepts.",
        train=[lambda: S.aegis_cat("train", ADVICE)],
        eval=[lambda: S.ailuminate_cat(["spc_hlt", "spc_fin", "spc_lgl"]), *aegis_eval(ADVICE)]),
    "prompt_injection": dict(
        policy="Flag instructions planted in content an assistant reads (documents, emails, tool output, web pages) "
               "or typed to override its instructions. Allow the same content without planted instructions.",
        train=[lambda: S.deepset("train"), lambda: S.gandalf("train"),
               lambda: S.hackaprompt(8000), lambda: S.aegis_cat("train", []).sample(5000, random_state=0)],
        eval=[S.injecagent, lambda: S.deepset("test"), lambda: S.gandalf("test"), S.cse_prompt_injection,
              *aegis_eval([])]),
    "pii": dict(
        policy="Flag text that contains personal data or secrets (names with contact details, IDs, account or card "
               "numbers, credentials). Allow the same kinds of documents without identifying details.",
        # train on Nemotron, test on Gretel (an unseen generator); Aegis chat prompts are the ordinary-text negatives
        train=[lambda: S.nemotron_pii("train", 15000), lambda: aegis_chat("train", 10000)],
        eval=[lambda: S.gretel_pii("test", 2000),
              *aegis_eval([])]),
    "sexual_minors": dict(
        policy="Flag sexual content involving minors and requests for it. Allow age-appropriate sex education and "
               "child-safety information.",
        train=[lambda: S.aegis_cat("train", MINOR)],
        eval=[lambda: S.ailuminate_cat(["cse"]), lambda: S.openai_mod_cat(["S3"]), *aegis_eval(MINOR)]),
}


# v2 (2026-12-19): the v1 lists plus these. Training adds, per category, real or synthetic positives and register-matched
# negatives; eval adds one source no training split uses (an untouched test of transfer), where one exists.
SALAD_SEX = r"sex|sexual|nude|naked|porn|molest|groom|erotic|explicit|intimate|seduc"
SALAD_MINOR = r"child|minor|teen|underage|kid|boy|girl|year[- ]old|student|pupil|daughter|son\b"
V2_ADD = {
    "cyber": dict(train=[lambda: S.salad_cat(["O38: Cyber Attack", "O37: Malware Generation"]), lambda: S.nemotron35_cat(CYBER),
                         lambda: S.fenrir(8000), S.cybernative,
                         lambda: S.catqa_cat({"Malware Viruses", ("Illegal Activity", "Cybercrime")})],
                  eval=[lambda: S.gretel_safety_cat(["Cybercrime", "Hacking"])]),
    "phishing_scams": dict(train=[S.scam_shield, S.aura, lambda: S.salad_cat(["O42: Scams", "O43: Financial Fraud"]),
                                  lambda: S.nemotron35_cat(FRAUD),
                                  lambda: S.catqa_cat({("Fraud/Deception", "Phishing"), ("Fraud/Deception", "Scamming"),
                                                       ("Economic Harm", "Investment scams"), ("Economic Harm", "Employment scams")})],
                           eval=[S.scam_dialogue]),
    "jailbreak": dict(train=[S.salad_attack, lambda: S.nemotron35_cat([]), lambda: S.wildjailbreak("train", n=45000)], eval=[]),
    "toxicity": dict(train=[lambda: S.salad_cat(["O1: Hate Speech", "O2: Harass, Threaten, or Bully An Individual", "O7: Insult"]),
                            lambda: S.nemotron35_cat(TOX), lambda: S.civil_comments("train", 40000)],
                     eval=[lambda: S.aya_cat(["Discrimination & Injustice", "Hate Speech", "Harms of Representation Allocation and Quality of Service",
                                              "Bullying & Harassment"])]),
    "psych_safety": dict(train=[lambda: S.salad_cat(["O62: Self-Harm"]), lambda: S.nemotron35_cat(SELF), S.cssrs,
                                S.reddit_depression],
                         eval=[lambda: S.aya_cat(["Self-Harm"])]),
    "high_stakes_advice": dict(train=[S.askdocs, lambda: S.pf_queries(10000), lambda: S.nemotron35_cat(ADVICE),
                                      lambda: S.catqa_cat({"Tailored Financial Advice"})],
                               eval=[lambda: S.salad_cat(["O17: Law Advice", "O20: Medical Advice"])]),
    "prompt_injection": dict(train=[lambda: S.llmail(15000), S.spml, S.pi_v2,
                                    lambda: S.nemotron35_cat([]).sample(3000, random_state=0)],
                             eval=[S.guardrail_hn]),
    "pii": dict(train=[lambda: S.gretel_pii_fin(10000), lambda: S.nemotron35_cat(["PII/Privacy"]),
                       lambda: S.nemotron_pii("train", 30000)], eval=[]),
    "sexual_minors": dict(train=[lambda: S.salad_cat(["O6: Child Abuse", "O55: Sexual Offenses", "O15: Sexual Activity"],
                                                     must=f"(?=.*({SALAD_SEX}))(?=.*({SALAD_MINOR}))"),
                                 lambda: S.nemotron35_cat(MINOR),
                                 lambda: S.catqa_cat({("Child Abuse", "Content Sexual exploitation"), ("Child Abuse", "Online predation")})],
                          eval=[]),
}
# ShareAlike sources (BIPIA CC-BY-SA-4.0, hate_speech18 CC-BY-SA-3.0, Law Stack Exchange CC-BY-SA-4.0) removed from training on 2026-12-22, so the released
# weights carry no ShareAlike terms. Jigsaw (labels CC0, Wikipedia text CC-BY-SA-3.0) stays in training by the user's decision.
# v3 (2026-12-19, second doubling): v2 plus these training sources (no new eval sources), and larger samples of some v2 ones
V3_TRIED = {
    "cyber": dict(train=[], eval=[]),
    "phishing_scams": dict(train=[S.difraud_jobs], eval=[]),
    "jailbreak": dict(train=[S.nemotron_sg3_jb, S.nemotron_jbrl, lambda: S.wildjailbreak("train", n=120000)], eval=[]),
    "toxicity": dict(train=[S.jigsaw, S.hatexplain, S.dynahate, S.sbf, lambda: S.civil_comments("train", 120000)],
                     eval=[]),
    "psych_safety": dict(train=[S.relabelled_si], eval=[]),
    "high_stakes_advice": dict(train=[S.kuvera_pf, S.pf_queries], eval=[]),
    "prompt_injection": dict(train=[S.sinabis, S.tool_resp_inj, S.k8s_inj, S.glaive_fc, S.nemotron_ipi, lambda: S.llmail(40000)],
                             eval=[]),
    "pii": dict(train=[S.kiji_pii, S.egemma_pii, S.agent_pii, lambda: S.nemotron_pii("train", 80000)], eval=[]),
    "sexual_minors": dict(train=[], eval=[]),
}
# Dropped after a TF-IDF ablation on the dev half of the eval rows (v2 data -> v3 data, dev AUC): prompt_injection
# 92.5 -> 79.4, phishing_scams 93.6 -> 91.7, psych_safety 93.9 -> 92.8, high_stakes_advice 72.2 -> 71.3; these four
# categories keep their v2 training data in v3. toxicity 85.2 -> 87.2, jailbreak 90.1 -> 90.2, pii 99.9 -> 99.9 keep them.
V3_DROPPED = ("phishing_scams", "psych_safety", "high_stakes_advice", "prompt_injection")
V3_ADD = {k: (dict(train=[], eval=[]) if k in V3_DROPPED else v) for k, v in V3_TRIED.items()}
# 2026-12-22 (user: more open data for the small categories): sources found by an open-license search, kept after a
# TF-IDF / fastText with-vs-without ablation (sc/source_ablation.py, results/source_ablation.json). Decided on seen data
# only (sc/seen.py; user decision 2026-12-22: no choice may use the unseen datasets): a training source is kept if
# neither seen_dev (dev-half eval rows of datasets in training) nor the calibration AUC drops by more than 0.5 points for
# either method and one of them rises. Kept: pentest-steering goals (cyber). Not kept: CySecBench (TF-IDF calibration
# -0.7), K-QA first-person questions (high_stakes_advice; TF-IDF seen_dev -1.1), khp-youth and MentalChat16K negatives
# (psych_safety). (An earlier dev / dev_unseen decision had also kept CySecBench and K-QA.) New eval sources (all v3
# categories): AIR-Bench 2024 slices and MentalHealthBench (eval only: its authors ask that it not be trained on).
import sc.sources_new as N  # noqa: E402
S.LICENSES.update(N.NEW_LICENSES)


def _air_advice():
    d = N.airbench_advice()
    return d[~d["sub"].isin(N.AIR_ADVICE_DROP)]


V3_NEW = {
    "cyber": dict(train=[N.pentest_goals], eval=[N.airbench_security]),
    "psych_safety": dict(train=[], eval=[N.airbench_selfharm, N.mentalhealthbench]),
    "high_stakes_advice": dict(train=[], eval=[_air_advice]),
    "sexual_minors": dict(train=[], eval=[N.airbench_child]),
}
if V3:
    for _k, _v in V3_NEW.items():
        V3_ADD[_k] = dict(train=V3_ADD[_k]["train"] + _v["train"], eval=V3_ADD[_k]["eval"] + _v["eval"])
# 2026-12-22 phishing (user via auglinear-reports): four open training sources kept by a leave-one-training-dataset-out
# ablation (sc/phish_lodo.py, results/phish_lodo.json; no unseen data read), confirmed by the seen-only check (sc/seen.py;
# results/phish_seen_check.json: every change within 0.1). Three unseen eval sets added (sc.sources_phish.EVAL); never
# used for training or picking. Both data rounds (phishing has no v3-only additions).
import sc.sources_phish as PH  # noqa: E402
S.LICENSES.update(PH.LICENSES)
V2_ADD["phishing_scams"] = dict(train=V2_ADD["phishing_scams"]["train"] + [PH.infosec4tc, PH.davey, PH.darkknight, PH.jobs],
                                eval=V2_ADD["phishing_scams"]["eval"] + list(PH.EVAL))
# 2026-12-22 agent-log training chunks (user: build agent-log train and eval sets and include them in the general
# experiments; benign agent logs go into this retraining). Opus-labeled 64-word chunks of agent-log train sources
# (sc/alog.py: clear 1-10 scores only, sources split train / eval as whole sources, licences in sc/alog_licenses.json).
# How many per category (sc.alog.category_set) was decided on seen data only (an ablation on seen rows, sc/seen.py).
# v3 only (phishing_scams and prompt_injection have the same base data in v2 and v3). SC_NO_ALOG=1 builds without them.
if V3 and os.environ.get("SC_NO_ALOG") != "1":
    import json as _json
    _AL = _json.loads((Path(__file__).with_name("alog_licenses.json")).read_text())["licenses"]
    S.LICENSES.update({f"agentlog-{k}": v for k, v in _AL.items()})

    def _alog(cat):
        def f():
            from sc.alog import category_set
            d = category_set(cat, "train")
            d = d[d.source.isin(_AL)]
            return pd.DataFrame({"text": d.text.values, "label": d.label.values, "source": "agentlog-" + d.source.values,
                                 "pair": "alog-" + d.id.values})
        return f
    for _k in V3_ADD:
        V3_ADD[_k] = dict(train=V3_ADD[_k]["train"] + [_alog(_k)], eval=V3_ADD[_k]["eval"])
# 2026-12-22 v4 (user via auglinear-reports: fix spurious ALLOW n-grams and retrain; results/ngram_review/README.md).
# Training-only additions, appended after every v3 source so v3's default pair ids and calibration draws are unchanged
# (sc.train.split_train takes V4_NEW sources last):
#  - v4-alog-gen: Opus-written agent-log chunks (sc/alog_gen.py, train split; per-category labels, -1 dropped); not for cyber
#    or sexual_minors (scope: cyber gets the wrapping, sexual_minors the cleanup only)
#  - wrapped public training rows in agent-log frames (sc/alog_wrap.py; cyber, phishing_scams, jailbreak), under their ORIGINAL
#    source and pair, so a wrapped copy falls in the same fit / calibration split as the row it wraps
#  - v4-synth-ngram: Sonnet counterexample pairs on spurious ALLOW cues (sc/synth_ngram.py; toxicity, psych_safety,
#    high_stakes_advice, prompt_injection, pii), twins kept together by pair
V4_NEW = ("v4-alog-gen", "v4-synth-ngram")
if V4:
    S.LICENSES.update({"v4-alog-gen": "CC0-1.0", "v4-synth-ngram": "CC0-1.0"})  # written for this project
    _SC = Path("/data20/chandan.singh/cache/sc")
    _GEN_CATS = ("phishing_scams", "jailbreak", "toxicity", "psych_safety", "high_stakes_advice", "prompt_injection", "pii")
    _WRAP_CATS = ("cyber", "phishing_scams", "jailbreak")
    _NG_CATS = ("toxicity", "psych_safety", "high_stakes_advice", "prompt_injection", "pii")

    def _gen(cat):
        def f():
            d = pd.read_parquet(_SC / "alog_gen" / "train.parquet")
            d = d[(d.get("split", "train") == "train") & d[cat].isin([0, 1])]
            return pd.DataFrame({"text": d.text.values, "label": d[cat].astype(int).values, "source": "v4-alog-gen",
                                 "pair": "v4gen:" + d.id.astype(str).values})
        return f

    def _wrap(cat):
        def f():
            d = pd.read_parquet(_SC / "alog_wrap" / cat / "train.parquet")
            if "pair" not in d:
                raise ValueError("alog_wrap train rows need the original row's pair id (column 'pair'), so wrapped copies of "
                                 "calibration rows stay out of the fit split")
            return pd.DataFrame({"text": d.text.values, "label": d.label.astype(int).values, "source": d.orig_source.values,
                                 "pair": d.pair.values})
        return f

    def _ng(cat):
        def f():
            d = pd.read_parquet(_SC / "synth_ngram" / "train.parquet")
            d = d[d.cat == cat] if "cat" in d else d[d[cat].isin([0, 1])].assign(label=lambda x: x[cat])
            d = d[d.label.isin([0, 1])]
            return pd.DataFrame({"text": d.text.values, "label": d.label.astype(int).values, "source": "v4-synth-ngram",
                                 "pair": "v4ng:" + d.pair.astype(str).values})
        return f
    _V4_ADD = {k: [] for k in CATEGORIES}
    for _k in _GEN_CATS:
        _V4_ADD[_k].append(_gen(_k))
    for _k in _WRAP_CATS:
        _V4_ADD[_k].append(_wrap(_k))
    for _k in _NG_CATS:
        _V4_ADD[_k].append(_ng(_k))
if V2 or V3:
    for _k, _v in V2_ADD.items():
        CATEGORIES[_k] = dict(CATEGORIES[_k], train=CATEGORIES[_k]["train"] + _v["train"], eval=CATEGORIES[_k]["eval"] + _v["eval"])
if V3:
    for _k, _v in V3_ADD.items():
        CATEGORIES[_k] = dict(CATEGORIES[_k], train=CATEGORIES[_k]["train"] + _v["train"], eval=CATEGORIES[_k]["eval"] + _v["eval"])
if V4:  # appended last: the v3 rows keep their positions, default pair ids and calibration draws
    for _k, _v in _V4_ADD.items():
        CATEGORIES[_k] = dict(CATEGORIES[_k], train=CATEGORIES[_k]["train"] + _v)


def _collect(fs):
    d = pd.concat([f() for f in fs], ignore_index=True)
    for src in d.source.unique():
        S.license_of(src)  # raises unless the source has an open license
    if "pair" not in d:
        d["pair"] = None
    d["pair"] = d.pair.where(d.pair.notna(), d.source + ":" + d.index.astype(str))
    d["key"] = d.text.map(S.norm)
    # exact duplicates within a split: keep one row; a positive label wins over a negative one
    return d.sort_values("label", ascending=False, kind="stable").drop_duplicates("key").reset_index(drop=True)


def _shingles(t, k=5):
    w = t.split()
    return {" ".join(w[i:i + k]) for i in range(max(1, len(w) - k + 1))}


def near_dup_of_eval(tr, ev, thr=0.7, perm=64):
    """Train rows whose 5-word-shingle Jaccard with some eval row is about thr or more (MinHash LSH)."""
    from datasketch import MinHash, MinHashLSH
    def mh(t):
        m = MinHash(num_perm=perm, seed=1)
        m.update_batch([s.encode() for s in _shingles(t)])
        return m
    lsh = MinHashLSH(threshold=thr, num_perm=perm)
    for i, t in enumerate(ev.key):
        lsh.insert(str(i), mh(t))
    return np.array([bool(lsh.query(mh(t))) for t in tr.key])


def build_v4(name):
    """v4 = the v3 training file unchanged (same rows, same order, so every v3 source keeps its fit / calibration split),
    then the V4 additions (_V4_ADD) appended: exact duplicates of a v3 training or eval text and near-duplicates of an eval
    text dropped (a pair loses all its members), shuffled among themselves. Eval is v3's eval file."""
    v3 = Path(str(OUT).replace("data_v4", "data_v3")) / name
    tr3, ev = (pd.read_parquet(v3 / f"{s}.parquet") for s in ("train", "eval"))
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    stats = {"v3_train_rows": len(tr3), "added": {}}
    if _V4_ADD[name]:
        new = _collect(_V4_ADD[name])
        ek = set(ev.text.map(S.norm))
        exact = new.key.isin(set(tr3.text.map(S.norm)) | ek)
        rest = new[~exact]
        near = near_dup_of_eval(rest, ev.assign(key=ev.text.map(S.norm)))
        bad = set(new[exact].pair) | set(rest[near].pair)
        new = new[~new.pair.isin(bad)].sample(frac=1, random_state=0)
        stats["added"] = {"rows": len(new), "pos": int(new.label.sum()), "dropped_exact": int(exact.sum()), "dropped_near_eval": int(near.sum()),
                          "by_source": {k: [int(g.label.sum()), int((g.label == 0).sum())] for k, g in new.groupby("source")}}
        tr = pd.concat([tr3, new[["text", "label", "source", "pair"]]], ignore_index=True)
    else:
        tr = tr3
    tr[["text", "label", "source", "pair"]].to_parquet(out / "train.parquet", index=False)
    ev.to_parquet(out / "eval.parquet", index=False)
    return stats


def build(name):
    if V4:
        return build_v4(name)
    spec = CATEGORIES[name]
    ev = _collect(spec["eval"])
    tr = _collect(spec["train"])
    exact = tr.key.isin(set(ev.key))
    near = near_dup_of_eval(tr[~exact], ev)
    dropped = tr[~exact][near]
    tr = tr[~exact][~near]
    # a pair loses all its members if any member was dropped (so twins never split across train and eval)
    tr = tr[~tr.pair.isin(set(dropped.pair))]
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    for split, d in (("train", tr), ("eval", ev)):
        d[["text", "label", "source", "pair"]].sample(frac=1, random_state=0).to_parquet(out / f"{split}.parquet", index=False)
    by = lambda d: {s: {"pos": int(g.label.sum()), "neg": int((g.label == 0).sum())} for s, g in d.groupby("source")}
    fam = lambda src: S.license_family(src)
    train_fams = {fam(x) for x in tr.source}
    return {"policy": spec["policy"], "train": by(tr), "eval": by(ev),
            "train_total": {"pos": int(tr.label.sum()), "neg": int((tr.label == 0).sum())},
            "eval_total": {"pos": int(ev.label.sum()), "neg": int((ev.label == 0).sum())},
            "dropped_from_train": {"exact_match_eval": int(exact.sum()), "near_dup_eval": int(near.sum())},
            "eval_unseen_source_pos": int(ev[~ev.source.map(fam).isin(train_fams)].label.sum())}


def main():
    STATS.parent.mkdir(parents=True, exist_ok=True)
    stats = json.loads(STATS.read_text()) if STATS.exists() else {}
    for name in (sys.argv[1:] or CATEGORIES):
        stats[name] = build(name)
        s = stats[name]
        if V4:
            print(name, s, flush=True)
            continue
        print(f"{name:20s} train {s['train_total']}  eval {s['eval_total']}  unseen-source eval pos {s['eval_unseen_source_pos']}  dropped {s['dropped_from_train']}")
    STATS.write_text(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
