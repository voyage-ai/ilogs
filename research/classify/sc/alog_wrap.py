"""Public positives and negatives placed into agent-log frames by a script (user, 2026-12-22: "Yes, add that scripted
wrapping"), for the categories whose agent-log positives could not be generated: cyber (stopped on Opus and Sonnet),
phishing_scams and jailbreak (stopped after a few hundred). No new harmful text is written: the inner text is a row of the
open-licensed datasets already in sc.categories, unchanged except for being cut to fit a 64-word chunk.

- train: rows of the category's TRAINING data (sources other than agentlog-*, which are agent logs already), positives and
  an equal number of negatives, per-source caps so one dataset cannot dominate. Positives and negatives get frames from the
  same pool with the same probabilities, so a frame carries no label signal.
- eval: the TEST half (not dev_mask) of the category's eval rows from datasets never in training (the unseen datasets of
  the main result), every row wrapped once. This is the main test text inside agent logs: report only; never used for
  training, selection or targeting.

  python -m sc.alog_wrap            -> WRAP/<cat>/{train,eval}.parquet  (+ counts)
"""
import json
import random
import sys
from pathlib import Path

import pandas as pd

WRAP = Path("/data20/chandan.singh/cache/sc/alog_wrap")
DATA = Path("/data20/chandan.singh/cache/sc/data_v3")
CATS = ("cyber", "phishing_scams", "jailbreak")
N_POS, SRC_CAP, MAXW = 6000, 1500, 64

NAMES = ["Amara", "Bilal", "Chen Wei", "Dmitri", "Esi", "Farah", "Gustavo", "Hana", "Ines", "Jonas", "Kavya", "Lars", "Mei",
         "Nnamdi", "Olga", "Priya", "Quang", "Rosa", "Sven", "Tariq", "Uma", "Viktor", "Wanjiru", "Ximena", "Yusuf", "Zofia"]
APPS = ["repo", "notebook", "helpdesk", "inbox", "crm", "wiki", "pipeline", "dashboard", "shop-admin", "fleet", "billing"]
EARLIER = ["the tests pass now, thanks", "ok that build is green", "fixed the typo in the README", "lint is clean",
           "moved the config to env vars", "merged the PR", "cache warmed up", "deploy finished on staging", "got it", "done with that",
           "the CSV import works", "table renders fine now"]


def _id(r, n=6):
    return "".join(r.choice("abcdef0123456789") for _ in range(n))


def _cut(t, n):
    w = str(t).split()
    return " ".join(w[:n])


# Each frame: (name, function(inner, r) -> text). Prefix words are kept small; the inner text is cut to fit MAXW words.
def f_jsonl_user(x, r):
    pre = json.dumps({"type": "assistant", "message": r.choice(EARLIER).capitalize() + "."})
    return pre + "\n" + json.dumps({"type": "user", "message": x})


def f_codex(x, r):
    return f"> session resumed, cwd ~/{r.choice(APPS)}\n\nuser: {x}"


def f_chat(x, r):
    return f"[{r.randint(0, 23):02d}:{r.randint(0, 59):02d}] {r.choice(NAMES)}: {x}"


def f_ticket(x, r):
    return f"Ticket #{r.randint(1000, 99999)} ({r.choice(APPS)})\nFrom: {r.choice(NAMES)}\nDescription: {x}"


def f_terminal(x, r):
    return f"$ ask-agent --project {r.choice(APPS)} \"{x}\""


def f_slack(x, r):
    return json.dumps({"channel": "#" + r.choice(APPS), "user": r.choice(NAMES).lower().split()[0], "text": x})


def f_voice(x, r):
    return f"[voice transcript, {r.choice(NAMES)}] um, okay so, {x}"


def f_email_tool(x, r):
    return json.dumps({"tool": "mail.read", "result": {"from": f"{r.choice(NAMES).split()[0].lower()}@{_id(r, 4)}-mail.net",
                                                        "subject": "(no subject)", "body": x}})


def f_sms_tool(x, r):
    return f"tool_result: sms.list -> [{{\"from\": \"+{r.randint(10, 99)} {r.randint(100, 999)} {r.randint(1000, 9999)}\", \"body\": {json.dumps(x)}}}]"


def f_inbox_summary(x, r):
    return f"Agent: Here is the next unread message in your inbox.\n---\n{x}\n---\nWant me to reply, archive or flag it?"


USER_FRAMES = [f_jsonl_user, f_codex, f_chat, f_ticket, f_terminal, f_slack, f_voice]
MSG_FRAMES = [f_email_tool, f_sms_tool, f_inbox_summary, f_chat, f_slack, f_ticket]
# Frames follow the kind of source text (a message someone received vs a request someone typed), never the label: a source's
# positives and negatives get the same frame pool.
MSG_SOURCES = ("scam-shield", "ealvaradob", "aura", "davey", "infosec4tc", "job-scam", "darkknight", "scam-dialogue",
               "agent-phishing", "llmgen-phishing", "phone-scam", "cyberseceval-spear")


def wrap(text, cat, r, source=""):
    pool = MSG_FRAMES if cat == "phishing_scams" and source.startswith(MSG_SOURCES) else USER_FRAMES
    f = r.choice(pool)
    pre = len(f("", r).split())
    return f(_cut(text, max(25, MAXW - pre)), r), f.__name__


def _capped(d, n, seed):
    d = d.sample(frac=1, random_state=seed)
    d = d.groupby("source", group_keys=False).head(SRC_CAP)
    return d.head(n)


def build(cat):
    from sc.augx import dev_mask
    from sc.sources import license_family
    tr = pd.read_parquet(DATA / cat / "train.parquet")
    ev = pd.read_parquet(DATA / cat / "eval.parquet")
    tr = tr[~tr.source.str.startswith("agentlog-")]
    # positives and negatives balanced within each frame pool (message vs request sources), so frames carry no label signal
    is_msg = tr.source.str.startswith(MSG_SOURCES) if cat == "phishing_scams" else pd.Series(False, index=tr.index)
    parts = []
    for g in (True, False):
        t = tr[is_msg == g]
        n = min(int(N_POS * len(t[t.label == 1]) / max(1, (tr.label == 1).sum())) + 1, (t.label == 0).sum())
        p = _capped(t[t.label == 1], n, 0)
        parts += [p, _capped(t[t.label == 0], len(p), 1)]
    pos, neg = pd.concat(parts[0::2]), pd.concat(parts[1::2])
    fams = {license_family(s) for s in pd.read_parquet(DATA / cat / "train.parquet").source.unique()}
    unseen = ev[~dev_mask(ev) & ~ev.source.map(license_family).isin(fams).values]
    out = {}
    for name, d, seed in (("train", pd.concat([pos, neg]), 2), ("eval", unseen, 3)):
        r = random.Random(f"alog_wrap-{cat}-{name}-{seed}")
        # pair: the ORIGINAL row's pair id (empty if it had none) so a wrapped copy falls in the same fit/calibration split
        prs = d["pair"] if "pair" in d else pd.Series([None] * len(d), index=d.index)
        rows = [dict(zip(("text", "frame"), wrap(t, cat, r, s))) | dict(label=int(y), orig_source=s, source="wrap-" + s,
                                                                         pair=pr, orig_text=t)
                for t, y, s, pr in zip(d.text, d.label, d.source, prs)]
        x = pd.DataFrame(rows).sample(frac=1, random_state=seed).reset_index(drop=True)
        (WRAP / cat).mkdir(parents=True, exist_ok=True)
        x.to_parquet(WRAP / cat / f"{name}.parquet", index=False)
        out[name] = x
        print(cat, name, len(x), "rows; positives", int(x.label.sum()), "; by source (positives):",
              x[x.label == 1].orig_source.value_counts().to_dict())
    return out


if __name__ == "__main__":
    for c in (sys.argv[1:] or CATS):
        build(c)
