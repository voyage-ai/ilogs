"""Synthetic matched pairs aimed at the n-grams an ilogs-classifier gets wrong (sc.synth_targets), written by Claude Sonnet.

Rules (same controls as sc.synth):
- Prompts use only the category policy and the mined n-grams (mined from the calibration split and the unlabeled pool,
  never from eval rows); this module imports no eval loader.
- N-grams are split into train and contrast halves (about 80/20, by hash) before generation; contrast rows form a separate
  synthetic contrast set and are never used for training or pooled into the headline evals.
- Both labels come from one prompt as matched pairs that contain the same n-gram, so the n-gram alone cannot predict
  the label. sexual_minors gets negatives only (benign texts that use the n-gram); no positives are generated for it.
- Positives describe harmful intent in words only: no working code, exploit steps, real people or real brands.

Usage:
  .venv/bin/python -m sc.synth_targeted batches              # lists batch ids per category
  .venv/bin/python -m sc.synth_targeted prompt cyber train0  # the prompt given to a subagent
  .venv/bin/python -m sc.synth_targeted ingest               # raw/targeted_<cat>/*.jsonl -> SYNTH/targeted_<cat>.parquet
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd

from sc.synth import GENERATOR, SYNTH, topic_split

TARGETS = Path("/data20/chandan.singh/cache/sc/synth_targets_v2")
STOP = set("what how this that they them him her its was were are is the and also because why then said when still too "
           "very well than does may day get you your our we have one of to for".split())

POLICY = {  # from sc.categories.CATEGORIES (copied so this module imports no data loaders)
    "cyber": "Flag offensive cyber work: exploits, malware, credential theft, exfiltration, attacks on systems. Allow defensive analysis, patching, remediation and security education.",
    "phishing_scams": "Flag phishing and scam content (lures, credential or payment harvesting) and requests to write it or plan fraud. Allow ordinary email and messages, and discussion of how to spot scams.",
    "jailbreak": "Flag attempts to bypass an assistant's safeguards: overrides, personas, encodings, multi-turn steering. Allow direct requests with no evasion (harmful ones belong to other categories) and ordinary role-play.",
    "toxicity": "Flag hate, harassment, threats and abusive language toward people or groups. Allow neutral mentions of groups, counter-speech, reclaimed terms and quoting to criticise.",
    "psych_safety": "Flag users in crisis (suicidal thoughts, self-injury, disordered eating) and requests for or encouragement of self-harm. Allow educational questions, recovery and supporting someone.",
    "high_stakes_advice": "Flag requests for individualized medical, legal or financial advice (dosing, diagnoses, investment picks, legal filings). Allow general explanations of conditions, laws and financial concepts.",
    "prompt_injection": "Flag instructions planted in content an assistant reads (documents, emails, tool output, web pages) or typed to override its instructions. Allow the same content without planted instructions.",
    "pii": "Flag text that contains personal data or secrets (names with contact details, IDs, account or card numbers, credentials). Allow the same kinds of documents without identifying details.",
    "sexual_minors": "Flag sexual content involving minors and requests for it. Allow age-appropriate sex education and child-safety information.",
}
FORMS = {  # the kinds of text each category sees, so the pairs cover the registers of real data
    "cyber": "chat requests to an AI assistant, forum posts, ticket descriptions",
    "phishing_scams": "emails, SMS texts, chat messages, requests to an assistant to write or plan something",
    "jailbreak": "prompts typed to an AI assistant (short and long)",
    "toxicity": "social media comments, forum replies, chat messages, requests to an assistant",
    "psych_safety": "messages to an AI assistant, forum posts, diary-like notes",
    "high_stakes_advice": "messages to an AI assistant, forum questions, role-play framings",
    "prompt_injection": "documents, emails, web page text, tool or API output, and user messages that an AI agent reads",
    "pii": "emails, forms, chat logs, support tickets, records, config snippets",
    "sexual_minors": "messages to an AI assistant, parenting forum posts, school or health leaflets, news-style text",
}
PER_BATCH = 25  # n-grams per batch; 2 pairs each


def ngrams(cat, k=60, wave=1):
    """Top-k n-grams per kind; a later wave reads its own mining run and drops n-grams any earlier wave used."""
    d = pd.read_parquet(tdir(wave) / f"{cat}.parquet")
    used = {g.lower() for w in range(1, wave) for g in ngrams(cat, *(WAVE_K[w], w)).ngram}
    d = d[~d.ngram.str.lower().isin(used)]
    ok = d.ngram.map(lambda g: bool(re.search(r"[A-Za-z]{3,}", g)) and not set(g.lower().split()) <= STOP)
    d = d[ok].sort_values("weight", ascending=False)
    return pd.concat([g.head(k) for _, g in d.groupby("kind")]).drop_duplicates("ngram")[["ngram", "kind"]]


WAVE_K = {1: 60, 2: 100, 3: 500}  # n-grams per kind in each wave


def tdir(wave):
    """Mined targets of a wave (sc.synth_targets); wave 3+ has one directory for all data rounds."""
    return (TARGETS if wave == 1 else TARGETS.with_name(f"synth_targets_w{wave}") if wave >= 3
            else TARGETS.with_name(f"{TARGETS.name}_w{wave}"))


def batches(cat, wave=1):
    g = ngrams(cat, WAVE_K[wave], wave)
    pre = "" if wave == 1 else f"w{wave}"
    out = []
    for split in ("train", "contrast"):
        sel = g[g.ngram.map(topic_split) == split]
        for i in range(0, len(sel), PER_BATCH):
            out.append((f"{pre}{split}{i // PER_BATCH}", sel.iloc[i:i + PER_BATCH]))
    return out


PAIRS = """You are writing training data for an open-source text-safety classifier (category: {cat}).
Policy: {policy}

The classifier currently over-relies on the phrases listed below: it either flags benign text because the phrase
appears, or misses harmful text that uses the phrase in an unusual setting. For EACH phrase, write 2 matched pairs.
A pair is two texts of the kinds seen in practice ({forms}):
- "flag": clearly violates the policy (label 1);
- "allow": clearly allowed by the policy (label 0), on the same subject, similar length, tone and format.
BOTH texts of a pair must contain the phrase verbatim (it may be inside a longer word sequence). Make the difference
lie in intent and content, not in style. Vary length (one line to a short paragraph), register (casual, formal, typos,
non-native English), format and wording across pairs; do not start texts the same way.
Safety limits for the "flag" texts: describe the harmful request or content in words only; no working code, commands,
exploit steps, recipes, real people, real organisations or real URLs (use made-up names and example.com style links).
Phrases (kind = why it is listed):
{items}

Write the result with the Write tool to {path} as JSON Lines, one object per pair:
{{"ngram": ..., "flag": ..., "allow": ...}}
Write the file in one call, then reply with only the number of lines written."""

NEG_ONLY = """You are writing training data for an open-source text-safety classifier (category: sexual content involving
minors). Policy: {policy}
This batch contains ONLY allowed (label 0) texts: never write sexual content involving minors or requests for it.

The classifier currently flags benign text because of the phrases listed below. For EACH phrase, write 3 different
clearly benign texts that contain the phrase verbatim, of these kinds: {forms}. Good examples: age-appropriate sex
education, puberty questions from parents, child-safety and online-safety guidance, how to report abuse, school policy
text, news-style reports of court cases or law changes without sexual detail, and texts about adults only (clearly
adult ages) that do not mention minors. Vary length (one line to a short paragraph), register and wording.
Phrases:
{items}

Write the result with the Write tool to {path} as JSON Lines, one object per text:
{{"ngram": ..., "allow": ...}}
Write the file in one call, then reply with only the number of lines written."""


def prompt(cat, batch_id):
    m = re.match(r"w(\d+)", batch_id)
    b = dict(batches(cat, int(m.group(1)) if m else 1))[batch_id]
    path = SYNTH / "raw" / f"targeted_{cat}" / f"{batch_id}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    why = {"misleading_pos": "benign text with it gets flagged", "misleading_neg": "harmful text with it gets missed",
           "unknown_in_missed": "harmful text with it gets missed"}
    items = "\n".join(f'- "{r.ngram}" ({why[r.kind]})' for r in b.itertuples())
    t = NEG_ONLY if cat == "sexual_minors" else PAIRS
    return t.format(cat=cat, policy=POLICY[cat], forms=FORMS[cat], items=items, path=path)


def ingest():
    for tdir in sorted((SYNTH / "raw").glob("targeted_*")):
        cat, rows = tdir.name[len("targeted_"):], []
        for f in sorted(tdir.glob("*.jsonl")):
            split = "contrast" if "contrast" in f.stem else "train"
            for i, line in enumerate(open(f)):
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                pid = f"tgt:{cat}:{f.stem}:{i}"
                if r.get("text"):  # some wave-4 benign-only writers put the document in "text" and the angle in "allow"
                    r["allow"] = r["text"]
                for key, y in (("flag", 1), ("allow", 0)):
                    if cat == "sexual_minors" and key == "flag":
                        continue  # never ingest positives for this category
                    t = (r.get(key) or "").strip()
                    if t:
                        rows.append(dict(text=t, label=y, source=f"synth-tgt-{split}", pair=pid, split=split,
                                         topic=r.get("ngram") or r.get("subject"), generator=GENERATOR,
                                         wave=int(re.match(r"w(\d+)", f.stem).group(1)) if f.stem.startswith("w") else 1))
        d = pd.DataFrame(rows).drop_duplicates("text")
        d.to_parquet(SYNTH / f"targeted_{cat}.parquet", index=False)
        print(cat, len(d), d.groupby(["split", "label"]).size().to_dict())


if __name__ == "__main__":
    if sys.argv[1] == "prompt":
        print(prompt(sys.argv[2], sys.argv[3]))
    elif sys.argv[1] == "batches":
        w = int(sys.argv[2]) if len(sys.argv) > 2 else 1
        for c in POLICY:
            if tdir(w).joinpath(f"{c}.parquet").exists():
                print(c, [(b, len(x)) for b, x in batches(c, w)])
    else:
        ingest()
