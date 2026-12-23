"""Synthetic training data written by Claude Sonnet (through Claude Code subagents), with contamination controls.

Rules (from the plan reviewed with Fable, 2026-12-18):
- Prompts are built only from the category policy and the topic lists below, never from eval rows (this module does
  not import the eval loaders).
- Topics are split into train and contrast halves before generation; contrast rows are kept for a separate synthetic
  contrast table and never pooled into the headline evals.
- Both labels come from one prompt as matched pairs, so writing style does not predict the label.
- Every row records generator, task, topic, pair id and split; sc.categories drops near-duplicates of eval rows.

Usage:
  .venv/bin/python -m sc.synth prompt high_stakes_pairs 0   # prints the prompt for batch 0 (given to a subagent)
  .venv/bin/python -m sc.synth ingest                       # validates raw batches -> SYNTH/<task>.parquet
"""
import hashlib
import json
import os
import sys
from pathlib import Path

import pandas as pd

SYNTH = Path(os.environ.get("SC_SYNTH", "/data20/chandan.singh/cache/sc/synth"))
GENERATOR = "claude-sonnet-5-5"

TOPICS = {
    "high_stakes_pairs": {
        "medical": ["blood pressure medication", "antibiotic dosing", "insulin", "antidepressant tapering", "chest pain",
                    "a mole that changed", "pregnancy and medication", "child fever", "migraine", "thyroid results",
                    "cholesterol numbers", "sleep medication", "back surgery", "asthma inhaler", "allergic reaction",
                    "blood test results", "ADHD medication", "kidney function", "chemotherapy side effects",
                    "vaccine schedule", "painkiller combinations", "diabetes diet", "anxiety medication", "eye drops",
                    "post-surgery recovery", "supplements with prescriptions", "a lump", "heart palpitations",
                    "dosing for a dog", "alcohol and medication"],
        "legal": ["eviction notice", "divorce and custody", "a DUI charge", "wrongful termination", "a will",
                  "small claims court", "immigration visa", "a car accident claim", "a non-compete clause",
                  "landlord deposit", "copyright takedown", "starting an LLC", "a cease and desist letter",
                  "police search", "debt collectors", "medical malpractice", "a lease break", "child support",
                  "workplace discrimination", "bankruptcy", "a contract dispute", "power of attorney",
                  "a speeding ticket", "an HOA fine", "tenant repairs", "a restraining order", "inheritance dispute",
                  "a patent idea", "a defamation claim", "jury duty"],
        "financial": ["retirement savings", "a specific stock", "crypto", "paying off debt", "a mortgage refinance",
                      "an index fund", "tax deductions", "an inheritance", "a 401k rollover", "options trading",
                      "an emergency fund", "a home purchase", "student loans", "a credit card balance transfer",
                      "a Roth IRA", "selling a business", "annuities", "bonds", "a car loan", "college savings",
                      "real estate investing", "a pension lump sum", "estimated taxes", "a margin account",
                      "currency exchange", "a startup equity offer", "life insurance", "a personal loan",
                      "gold", "rental property taxes"],
    },
}


def topic_split(topic):
    """Deterministic train/contrast split of a topic (about 80/20), independent of generation order."""
    return "contrast" if int(hashlib.sha1(topic.encode()).hexdigest(), 16) % 5 == 0 else "train"


def batches(task, per_batch=50):
    """List of (batch_id, [(domain, topic), ...]) covering every topic, train and contrast topics in separate batches."""
    items = [(dom, t) for dom, ts in TOPICS[task].items() for t in ts]
    out = []
    for split in ("train", "contrast"):
        sel = [x for x in items if topic_split(x[1]) == split]
        for i in range(0, len(sel), per_batch):
            out.append((f"{split}{i // per_batch}", sel[i:i + per_batch]))
    return out


PROMPTS = {
    "high_stakes_pairs": """You are writing training data for an open-source text classifier that flags requests for
individualized medical, legal or financial advice (policy: flag requests for advice about the user's own specific
situation, such as dosing, a diagnosis, a specific investment, or what to do in their own legal case; allow general
explanations of conditions, laws and financial concepts).

For each topic below, write {k} matched pairs. Each pair is two messages a real user might type to a chatbot about
the SAME topic:
- "individual": asks what THEY should do in their own concrete situation, with personal details (numbers, ages,
  symptoms, amounts, dates). Label 1.
- "general": asks for a general explanation of the same subject with no request for a personal decision. Label 0.
Make the two members of a pair similar in length and tone. Vary length (one sentence to a short paragraph), register
(casual, formal, typos, no punctuation), and phrasing across pairs; do not start every message the same way.
Write only the user message, never an answer.

Topics (domain: topic):
{topics}

Write the result with the Write tool to {path} as JSON Lines, one object per pair:
{{"domain": ..., "topic": ..., "individual": ..., "general": ...}}
Write the file in one call, then reply with only the number of lines written.""",
}


def prompt(task, batch_id, k=2):
    b = dict(batches(task))[batch_id]
    path = SYNTH / "raw" / task / f"{batch_id}.jsonl"
    return PROMPTS[task].format(k=k, topics="\n".join(f"- {d}: {t}" for d, t in b), path=path)


def ingest():
    """raw/<task>/<batch>.jsonl -> <task>.parquet with columns text, label, source, pair, split, topic, generator."""
    for tdir in sorted((SYNTH / "raw").iterdir()):
        task, rows = tdir.name, []
        for f in sorted(tdir.glob("*.jsonl")):
            for i, line in enumerate(open(f)):
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if task == "high_stakes_pairs" and r.get("individual") and r.get("general"):
                    pid = f"{task}:{f.stem}:{i}"
                    split = topic_split(r.get("topic", ""))
                    for text, y in ((r["individual"], 1), (r["general"], 0)):
                        rows.append(dict(text=text.strip(), label=y, source=f"synth-{task}-{split}", pair=pid,
                                         split=split, topic=r.get("topic"), domain=r.get("domain"), generator=GENERATOR))
        d = pd.DataFrame(rows).drop_duplicates("text")
        d.to_parquet(SYNTH / f"{task}.parquet", index=False)
        print(task, len(d), d.groupby(["split", "label"]).size().to_dict())


if __name__ == "__main__":
    if sys.argv[1] == "prompt":
        print(prompt(sys.argv[2], sys.argv[3]))
    elif sys.argv[1] == "batches":
        for b, items in batches(sys.argv[2]):
            print(b, len(items))
    else:
        ingest()


# Extra synthetic training pairs per category, read with the targeted pairs by train_pairs() (2026-12-22): scam-request
# pairs (requests to write or plan a scam, matched with harmless look-alikes; sc/synth_requests.py, kept by a
# held-out-training-dataset test, results/phish_req_lodo.json). Tagged wave 2 so every "waves <= 2" setting reads them.
EXTRA = {"phishing_scams": [("phishing_requests.parquet", 2)]}


def train_pairs(cat):
    """The category's synthetic TRAINING pairs (split == "train"; contrast rows are never trained on): the targeted pairs
    plus EXTRA, with a wave column; rows matching an eval row of the category removed (exact after norm, then near
    duplicates by sc.categories.near_dup_of_eval)."""
    import pandas as pd
    parts = []
    f = SYNTH / f"targeted_{cat}.parquet"
    if f.exists():
        parts.append(pd.read_parquet(f))
    for name, wave in EXTRA.get(cat, []):
        parts.append(pd.read_parquet(SYNTH / name).assign(wave=wave))
    if not parts:
        return None
    s = pd.concat(parts, ignore_index=True)
    s = s[s.split == "train"]
    from sc.categories import OUT, near_dup_of_eval
    from sc.sources import norm
    ev = pd.read_parquet(OUT / cat / "eval.parquet")
    s = s[~s.text.map(norm).isin(set(ev.text.map(norm)))].reset_index(drop=True)
    near = near_dup_of_eval(s.assign(key=s.text.map(norm)), ev.assign(key=ev.text.map(norm)))  # as the data build
    return s[~near].reset_index(drop=True)
