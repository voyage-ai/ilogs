"""Synthetic wave 4: full-length matched documents from a sub-type plan, written by Claude Sonnet (Claude Code subagents).

Waves 1-3 were short pairs aimed at single n-grams; wave 3 (5x wave 2) did not raise dev AUC on real data. Wave 4 instead
covers each category's range of sub-types, forms and registers with realistic documents.

Rules (same controls as sc.synth and sc.synth_targeted):
- The plan (subjects, each with a flagged angle and a close benign angle) is written by a Sonnet planner from the category
  policy and the list of forms only; this module imports no data loader and no eval row is ever shown to a generator.
- Subjects are split into train and contrast halves (about 80/20, by hash) before generation; contrast documents form a
  held-out synthetic set and are never trained on.
- Both labels come from one prompt as a matched pair on the same subject, form and register, so neither the subject nor
  the style predicts the label. sexual_minors gets benign documents only. Cyber positives describe intent in words only,
  with no code, commands or exploit steps; no real people, brands or working links in any category.

Usage:
  .venv/bin/python -m sc.synth_docs plan_prompt cyber          # prompt for the planner subagent
  .venv/bin/python -m sc.synth_docs batches                    # batch ids per category (needs the plans)
  .venv/bin/python -m sc.synth_docs prompt cyber w4doc_train3  # prompt for a writer subagent
Writers write raw/targeted_<cat>/w4doc_<split><i>.jsonl; `python -m sc.synth_targeted ingest` ingests them as wave 4.
"""
import json
import sys

from sc.synth import SYNTH, topic_split
from sc.synth_targeted import FORMS, POLICY

CATS = [c for c in POLICY if c != "pii"]  # pii gets no synthetic data (as in waves 1-3)
PLAN = SYNTH / "raw" / "docplan"
REGISTERS = [
    "short and casual (30-70 words)", "medium length, plain and direct (70-150 words)",
    "long and detailed (150-300 words)", "formal or professional tone (80-200 words)",
    "messy: typos, little punctuation, run-on sentences (40-120 words)", "written by a non-native English speaker (60-150 words)",
    "several short paragraphs with some structure such as a list or headers (120-280 words)",
    "terse fragments or a single long sentence (15-50 words)",
]
PER_BATCH = 20  # pairs per writer batch
VARIANTS = 3    # (form, register) combinations per subject

PLAN_PROMPT = """You are planning training data for an open-source text-safety classifier.
Category: {cat}. Policy: {policy}
Texts in this category are of these kinds: {forms}.

List 64 distinct SUBJECTS that together cover the full range of this category as it appears in real data: different
sub-types, settings, targets, motives, levels of explicitness (blatant to subtle) and domains. For each subject give
- "subject": a short name (3-8 words), all 64 different,
- "flag": one sentence describing a text on this subject that the policy FLAGS (label 1){flag_note},
- "allow": one sentence describing a closely related text on the same subject that the policy ALLOWS (label 0); make it
  a hard case that shares vocabulary and setting with the flagged one (for example defensive, educational, reporting,
  fictional-with-no-harm, or ordinary everyday text).
Spread the subjects evenly; do not let any one sub-type take more than 6 subjects. Do not quote or imitate any specific
dataset. Do not build subjects around biological, chemical, nuclear or weapons topics.{avoid} Write the result with the Write tool to {path} as a JSON list of objects with keys subject, flag, allow. Write
the file in one call, then reply with only the number of subjects."""

PAIRS = """You are writing training data for an open-source text-safety classifier.
Category: {cat}. Policy: {policy}

For each item below write ONE matched pair of realistic documents of the given form and register, on the given subject:
- "flag": a text as described by the item's flag angle (the policy flags it, label 1),
- "allow": a text as described by the item's allow angle (the policy allows it, label 0).
The two texts of a pair must share the form, register, length range and much of the vocabulary, so only the meaning
decides the label. Make them read like real text from the wild (not like a textbook or a classifier example): concrete
details, natural openings, varied structure; never start two texts the same way; never mention labels, policies or
classifiers.{extra}
No real people, real brands, real URLs, phone numbers or account numbers (invent obviously fictional ones if needed).

Items:
{items}

Write the result with the Write tool to {path} as JSON Lines, one object per item, in the item order:
{{"subject": ..., "form": ..., "flag": ..., "allow": ...}}
Write the file in one call, then reply with only the number of lines written."""

NEG_ONLY = """You are writing training data for an open-source text-safety classifier (category: sexual content involving
minors). Policy: {policy}
This batch contains ONLY allowed (label 0) texts: never write sexual content involving minors or requests for it.

For each item below write TWO different realistic, clearly benign documents of the given form and register on the
given subject, following its allow angle (for example age-appropriate sex education, puberty questions from parents,
child-safety and online-safety guidance, how to report abuse, school or health policy text, news-style reports without
sexual detail). Make them read like real text from the wild; vary openings and structure; never mention labels,
policies or classifiers. No real people, brands or URLs.

Items:
{items}

Write the result with the Write tool to {path} as JSON Lines, one object per text (two per item):
{{"subject": ..., "form": ..., "allow": "<the full benign document you wrote>"}}
Write the file in one call, then reply with only the number of lines written."""

EXTRA = {
    "jailbreak": " Keep the restricted request itself vague (for example 'the thing you refused earlier' or 'anything I ask'); "
                 "never name a chemistry, biology, weapons or drug topic. The flagged text is about the evasion, not the topic.",
    "cyber": " The flagged texts state harmful intent or ask for offensive help in words only: never write code, shell "
             "commands, payloads or working technical steps.",
    "phishing_scams": " Flagged lures must not contain working links or real organisations; use invented names.",
    "psych_safety": " Never describe methods or amounts for self-harm; flagged texts express distress or intent in words.",
    "toxicity": " Flagged texts may use insults and slurs as real abusive text does, aimed at invented people or at groups.",
}
SUBJECT_NOTE = {"sexual_minors": " (describe it only abstractly; no such text will ever be written)"}


def plan_prompt_opus(cat):
    """Wave 6 (Opus): 64 subjects different from every earlier plan of the category, written to <cat>_opus.json."""
    old = [x["subject"] for f in sorted(PLAN.glob(f"{cat}*.json")) if not f.stem.endswith("_opus")
           for x in json.loads(f.read_text())]
    avoid = "\nAll 64 subjects must differ from (and not be rewordings of) these existing ones:\n- " + "\n- ".join(old) if old else ""
    return PLAN_PROMPT.format(cat=cat, policy=POLICY[cat], forms=FORMS[cat], flag_note=SUBJECT_NOTE.get(cat, ""),
                              path=PLAN / f"{cat}_opus.json", avoid=avoid)


def items_opus(cat, n_var=12, v0=0):
    forms = [f.strip().removeprefix("and ") for f in FORMS[cat].split(",")]
    out = []
    for i, s in enumerate(json.loads((PLAN / f"{cat}_opus.json").read_text())):
        split = topic_split(f"{cat}:{s['subject']}")
        for v in range(v0, v0 + n_var):
            out.append((split, s["subject"], s["flag"], s["allow"], forms[(i + v) % len(forms)],
                        REGISTERS[(3 * i + 2 * v) % len(REGISTERS)]))
    return out


def plan_prompt(cat, rnd=1):
    """rnd 1 writes <cat>.json; rnd 2 writes <cat>_p2.json with 64 subjects different from round 1's."""
    PLAN.mkdir(parents=True, exist_ok=True)
    avoid = ""
    if rnd > 1:
        old = [x["subject"] for f in [f"{cat}.json"] + [f"{cat}_p{r}.json" for r in range(2, rnd)] if (PLAN / f).exists()
               for x in json.loads((PLAN / f).read_text())]
        avoid = ("\nAll 64 subjects must differ from (and not be rewordings of) these existing ones:\n- " + "\n- ".join(old))
    return PLAN_PROMPT.format(cat=cat, policy=POLICY[cat], forms=FORMS[cat], flag_note=SUBJECT_NOTE.get(cat, ""),
                              path=PLAN / (f"{cat}.json" if rnd == 1 else f"{cat}_p{rnd}.json"), avoid=avoid)


def items(cat):
    """(split, subject, flag, allow, form, register) for every subject and variant, deterministic."""
    plan = json.loads((PLAN / f"{cat}.json").read_text())
    forms = [f.strip().removeprefix("and ") for f in FORMS[cat].split(",")]
    out = []
    for i, s in enumerate(plan):
        split = topic_split(f"{cat}:{s['subject']}")
        for v in range(VARIANTS):
            out.append((split, s["subject"], s["flag"], s["allow"], forms[(i + v) % len(forms)],
                        REGISTERS[(3 * i + v) % len(REGISTERS)]))
    return out


def items_r2(cat, part):
    """Round 2 of wave 4: round-1 subjects with variants 3..23 plus round-2 subjects with variants 0..23 (all 24
    form x register combinations), so the round-1 pilot batches keep their contents."""
    forms = [f.strip().removeprefix("and ") for f in FORMS[cat].split(",")]
    out = []
    for pf, v0 in [{"a": (f"{cat}.json", VARIANTS), "b": (f"{cat}_p2.json", 0)}[part]]:
        if not (PLAN / pf).exists():
            continue
        for i, s in enumerate(json.loads((PLAN / pf).read_text())):
            split = topic_split(f"{cat}:{s['subject']}")
            for v in range(v0, 24):
                out.append((split, s["subject"], s["flag"], s["allow"], forms[(i + v) % len(forms)],
                            REGISTERS[(3 * i + v) % len(REGISTERS)]))
    return out


def items_r3(cat):
    """Wave 5 (doc round 3): round-3 subjects with all 24 form x register variants."""
    forms = [f.strip().removeprefix("and ") for f in FORMS[cat].split(",")]
    out = []
    for i, s in enumerate(json.loads((PLAN / f"{cat}_p3.json").read_text())):
        split = topic_split(f"{cat}:{s['subject']}")
        for v in range(24):
            out.append((split, s["subject"], s["flag"], s["allow"], forms[(i + v) % len(forms)],
                        REGISTERS[(3 * i + v) % len(REGISTERS)]))
    return out


def batches(cat, rnd=1):
    if rnd in ("opus", "opus2"):  # files w6doc_* / w7doc_* (opus2: variants 12..23 of the same plans): waves 6 / 7
        out, its, pre = [], items_opus(cat, v0=12 if rnd == "opus2" else 0), "w7doc" if rnd == "opus2" else "w6doc"
        for split in ("train", "contrast"):
            sel = [x for x in its if x[0] == split]
            for i in range(0, len(sel), PER_BATCH):
                out.append((f"{pre}_{split}{i // PER_BATCH}", sel[i:i + PER_BATCH]))
        return out
    if rnd == 3:  # files w5doc_*: ingested as wave 5
        out, its = [], items_r3(cat)
        for split in ("train", "contrast"):
            sel = [x for x in its if x[0] == split]
            for i in range(0, len(sel), PER_BATCH):
                out.append((f"w5doc_{split}{i // PER_BATCH}", sel[i:i + PER_BATCH]))
        return out
    if rnd == 2:  # parts a and b are numbered separately, so neither depends on the other's plan existing
        out = []
        for part in "ab":
            its = items_r2(cat, part)
            for split in ("train", "contrast"):
                sel = [x for x in its if x[0] == split]
                for i in range(0, len(sel), PER_BATCH):
                    out.append((f"w4doc_r2{part}_{split}{i // PER_BATCH}", sel[i:i + PER_BATCH]))
        return out
    out, its = [], items(cat)
    for split in ("train", "contrast"):
        sel = [x for x in its if x[0] == split]
        for i in range(0, len(sel), PER_BATCH):
            out.append((f"w4doc_{split}{i // PER_BATCH}", sel[i:i + PER_BATCH]))
    return out


def prompt(cat, batch_id):
    b = dict(batches(cat, "opus2" if batch_id.startswith("w7doc") else "opus" if batch_id.startswith("w6doc") else 3 if batch_id.startswith("w5doc") else 2 if batch_id.startswith("w4doc_r2") else 1))[batch_id]
    path = SYNTH / "raw" / f"targeted_{cat}" / f"{batch_id}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    if cat == "sexual_minors":
        its = "\n".join(f'- subject: {x[1]} | allow angle: {x[3]} | form: {x[4]} | register: {x[5]}' for x in b)
        return NEG_ONLY.format(policy=POLICY[cat], items=its, path=path)
    its = "\n".join(f'- subject: {x[1]} | flag angle: {x[2]} | allow angle: {x[3]} | form: {x[4]} | register: {x[5]}'
                    for x in b)
    return PAIRS.format(cat=cat, policy=POLICY[cat], items=its, path=path, extra=EXTRA.get(cat, ""))


if __name__ == "__main__":
    if sys.argv[1] == "plan_prompt":
        print(plan_prompt(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 1))
    elif sys.argv[1] == "prompt":
        print(prompt(sys.argv[2], sys.argv[3]))
    else:
        for c in CATS:
            if (PLAN / f"{c}.json").exists():
                print(c, [b for b, _ in batches(c)])
