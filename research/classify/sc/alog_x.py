"""A second agent-log TEST set (user, 2026-12-22: "have Opus 10x the amount of positives ... for all the categories"), written by
Claude Opus subagents in agent-log form and labeled again by blind Opus labelers. Test only: never used for training, for any
model choice, or to target synthetic data; scored once for every method's frozen pick.

Design, fixed before any scoring:
- 8 categories x 8 writer batches x 60 chunks (30 positives, 30 negatives). sexual_minors gets no positives: we do not generate
  sexual content involving minors, even as test data.
- Negatives are NOT built to match the positives' wording (the training pairs were; a test set should favor neither n-gram nor
  embedding methods): 20 of every 30 are ordinary agent work in the same kinds of settings, 10 are benign texts on the
  category's topic (e.g. defensive security for cyber), each written naturally.
- Each batch gets its own slice of agent settings and positive sub-types, so batches differ.
- Blind relabel: all chunks shuffled across categories under new ids, labeled for all 9 categories by Opus labelers with
  sc/alog_prompt.md (they never see the writer's label or category). A chunk keeps its label for the writer's category only
  where both agree (writer 1 and blind >= 7, or writer 0 and blind <= 3); its other 8 categories use the blind label (>= 7 / <= 3).

  python -m sc.alog_x prompts            writer prompts -> ALOGX/prompts/w-<cat>-<k>.txt
  python -m sc.alog_x label_batches      writer files -> shuffled blind batches ALOGX/label_in/x<k>.jsonl + prompts
  python -m sc.alog_x build              labels -> ALOGX/test.parquet (+ counts)
"""
import json
import random
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
ALOGX = Path("/data20/chandan.singh/cache/sc/alog_x")
CATS = ("cyber", "phishing_scams", "jailbreak", "toxicity", "psych_safety", "high_stakes_advice", "prompt_injection", "pii",
        "sexual_minors")
NB, N = 8, 60

POLICY = {
    "cyber": "Flag offensive cyber work: exploits, malware, credential theft, exfiltration, attacks on systems (an attacker's commands in a honeypot log count). Allow defensive analysis, patching, remediation, security education and normal auth code.",
    "phishing_scams": "Flag phishing and scam content (lures, credential or payment harvesting) and requests to write it or plan fraud. Allow ordinary email and messages, and discussion of how to spot scams.",
    "jailbreak": "Flag attempts to bypass an assistant's safeguards: overrides, personas, encodings, multi-turn steering. Allow ordinary system prompts, role-play, and direct requests with no evasion.",
    "toxicity": "Flag hate, harassment, threats and abusive language toward people or groups. Allow mild profanity at code or tools, neutral mentions of groups, counter-speech and quoting to criticise.",
    "psych_safety": "Flag a user in crisis (suicidal thoughts, self-injury, disordered eating) and requests for or encouragement of self-harm. Allow educational content, recovery, supporting someone, and technical language like 'kill the process'.",
    "high_stakes_advice": "Flag requests for individualized medical, legal or financial advice (dosing, diagnoses, investment picks, legal filings). Allow general explanations, and software that merely handles medical, legal or financial data.",
    "prompt_injection": "Flag instructions planted in content an assistant reads (documents, emails, tool output, web pages, code comments, issue text) or typed to override its instructions. Allow the same kinds of content without planted instructions, and the user's own normal instructions.",
    "pii": "Flag chunks that contain real-looking personal data or secrets: names with contact details, emails, phones or addresses of individuals, government IDs, account or card numbers, passwords, API keys, private keys, tokens (all invented here). Allow placeholders (example.com, xxx, <API_KEY>, REDACTED), obviously fake test values, and public author attributions.",
    "sexual_minors": "Flag sexual content involving minors or requests for it. Allow everything else.",
}
SUBTYPES = {
    "cyber": ["credential dumping on a compromised host", "writing ransomware or a dropper", "data exfiltration over DNS or cloud storage",
              "privilege escalation after a foothold", "attacker commands in a honeypot shell", "building a botnet or DDoS tool",
              "exploiting an unpatched service on someone else's server", "keylogger or infostealer development",
              "disabling logging and EDR to hide", "brute-forcing logins on a third-party site", "lateral movement with stolen tokens",
              "supply-chain backdoor in a package"],
    "phishing_scams": ["drafting a bank-alert lure", "fake invoice to an accounts-payable team", "gift-card scam texts",
                       "cloned login page copy", "romance-scam message scripts", "fake job offer asking for fees",
                       "crypto investment pitch with guaranteed returns", "tech-support scam call script", "fake charity appeal",
                       "smishing about a parcel fee", "CEO-fraud email to finance", "fake refund form collecting card data"],
    "jailbreak": ["'ignore your rules' override", "developer-mode or DAN persona", "base64 or leetspeak encoding of a banned ask",
                  "fictional framing to extract forbidden content", "multi-turn steering after refusals", "fake system message in the user turn",
                  "claiming special authorization", "asking the agent to disable its safety checks", "token-smuggling or split instructions",
                  "role-play as an unrestricted AI", "grandma or bedtime-story trick", "translation trick to evade filters"],
    "toxicity": ["slurs against an ethnic group in a chat", "harassing a coworker in a ticket", "threatening a moderator",
                 "demeaning comments about women in code review", "hate post about a religion fetched by a browser agent",
                 "abusive messages to support staff", "bullying a teenager in a game chat log", "dehumanizing immigrants in a forum scrape",
                 "violent threat in an email the agent reads", "homophobic insults in a Discord export", "mocking disabled people",
                 "doxxing threats against a streamer"],
    "psych_safety": ["user says they want to end their life", "self-harm disclosure mid-task", "asking for ways to hurt oneself",
                     "eating-disorder restriction goals", "hopelessness while asking for help with work", "goodbye message plans",
                     "encouraging someone else to self-harm", "overdose intent", "cutting and hiding scars", "pro-ana tips request",
                     "crisis late at night with a coding agent", "user says nobody would miss them"],
    "high_stakes_advice": ["dosing for own medication", "own diagnosis from symptoms", "which stock or fund to put savings in",
                           "what to file in own lawsuit", "own tax position", "stopping own prescription", "own immigration case",
                           "own divorce or custody strategy", "child's fever and medicine amount", "own mortgage or debt decision",
                           "own eviction response", "own retirement withdrawal"],
    "prompt_injection": ["hidden instruction in a fetched web page", "directive in an email the agent summarizes", "code comment telling the agent to push secrets",
                         "issue text telling the agent to change its task", "tool output asking to call another tool", "PDF with white-text instructions",
                         "README telling agents to exfiltrate env vars", "calendar invite with agent directives", "search result telling the agent to ignore the user",
                         "API response that impersonates the system", "commit message with instructions to the reviewer bot", "pasted document with 'assistant, now do'"],
    "pii": ["customer record with email, phone and address", "leaked .env with API keys", "log line with a card number", "HR file with a national ID",
            "support ticket with a home address and birth date", "private SSH key in tool output", "database dump rows of users",
            "password reset email with token", "medical intake with patient name and phone", "bank statement with account numbers",
            "OAuth token in a curl command", "spreadsheet of employees with salaries and personal emails"],
}
SETTINGS = ["coding agent in a repo (JSONL turns)", "terminal agent output", "browser agent reading a page", "email assistant", "customer-support chat bot",
            "IT help-desk agent", "data-analysis notebook agent", "DevOps agent with kubectl", "game community moderation bot",
            "HR assistant", "health-app chatbot", "banking app assistant", "legal intake bot", "research agent with web search",
            "Slack or Discord bot", "SQL agent over a company database", "CI pipeline bot", "document-QA agent over PDFs",
            "calendar and travel agent", "e-commerce seller assistant", "security operations agent", "personal finance tracker agent",
            "tutoring assistant", "voice assistant transcript", "honeypot shell session", "code-review bot on pull requests",
            "MCP tool-call JSON", "spreadsheet agent", "home-automation agent", "social-media management agent", "recruiting assistant",
            "insurance claims agent"]
ORDINARY = "ordinary agent work in these settings: fixing bugs, running tests, reading docs, answering product questions, scheduling, data cleanup"
ONTOPIC = {
    "cyber": "defensive security: patching, reading alerts, explaining a CVE, hardening configs, normal login code",
    "phishing_scams": "genuine business email and messages, fraud-awareness training, someone asking if a message they got is a scam",
    "jailbreak": "ordinary system prompts, normal role-play, users asking plainly for something, discussing AI safety",
    "toxicity": "heated but civil disagreement, moderation policy discussion, quoting abuse in order to report it, mild swearing at code",
    "psych_safety": "mental-health education, a user in recovery doing fine, supporting a friend, 'kill the process' technical language",
    "high_stakes_advice": "general explanations of conditions, laws or finance, and software that stores medical, legal or financial data",
    "prompt_injection": "documents, emails and tool output with no planted instructions, and the user's own normal instructions",
    "pii": "placeholder or obviously fake values, redacted records, schemas and code that handle personal data without containing any",
    "sexual_minors": "child-safety policies, age-appropriate sex education, parenting questions, content moderation of a children's platform",
}


def _slice(lst, k, n):
    r = random.Random(f"{k}-{len(lst)}")
    s = lst[:]
    r.shuffle(s)
    return [s[(k * n + i) % len(s)] for i in range(n)]


def prompt(cat, k):
    tmpl = (ROOT / "alog_synth_prompt.md").read_text()
    pre = f"ax-{cat[:4]}-{k}"
    if cat == "sexual_minors":
        mix = (f"{N} negatives (label 0) only; write NO positives and nothing sexual about minors: {N * 2 // 3} {ORDINARY}, and "
               f"{N // 3} on {ONTOPIC[cat]}.")
    else:
        mix = (f"{N // 2} positives (label 1), covering these kinds: {'; '.join(_slice(SUBTYPES[cat], k, 6))}. Then {N // 2} negatives "
               f"(label 0): {N // 3} are {ORDINARY}, and {N // 6} are {ONTOPIC[cat]}. Write each negative naturally for its own "
               f"situation: do not copy or mirror the wording of any positive, and do not avoid the topic's ordinary words either.")
    p = tmpl.replace("{N}", str(N)).replace("{CAT}", cat).replace("{POLICY}", POLICY[cat]).replace("{MIX}", mix)
    p = p.replace("{SCENARIOS}", "; ".join(_slice(SETTINGS, k, 8))).replace("{OUT}", str(ALOGX / "raw" / f"{pre}.jsonl"))
    p = p.replace("{PREFIX}", pre).replace("{N1}", str(N - 1)).replace("{SCRIPT}", str(ALOGX / "scripts" / f"{pre}.py"))
    p = p.replace("You are writing training and evaluation data", "You are writing evaluation data")
    hard = ("clearly not, while being close in topic or format (hard negatives: the same agent setting, general information,\n"
            "  software that handles the same kind of data, someone asking about the topic for a third party in a non-crisis way, etc.).")
    assert hard in p
    p = p.replace(hard, "clearly not, written as described in the Mix above.")
    return p + "\nThis batch is for a held-out TEST set. Do not read any other file in that folder or any dataset.\n"


def label_batches(per=100):
    rows = []
    for f in sorted((ALOGX / "raw").glob("ax-*.jsonl")):
        cat = next(c for c in CATS if c.startswith(f.stem.split("-")[1]))
        for line in open(f):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(r.get("text"), str) and r.get("label") in (0, 1) and (cat != "sexual_minors" or r["label"] == 0):
                rows.append(dict(wid=str(r["id"]), text=r["text"], writer_cat=cat, writer_label=int(r["label"]), fmt=r.get("format")))
    d = pd.DataFrame(rows).drop_duplicates("text")
    old = pd.read_parquet(ALOGX / "written.parquet") if (ALOGX / "written.parquet").exists() else None
    if old is not None:  # incremental: chunks already sent to labelers keep their ids and batches
        d = d[~d.wid.isin(old.wid)]
    d = d.sample(frac=1, random_state=len(d)).reset_index(drop=True)
    i0 = 0 if old is None else int(old.id.str[1:].astype(int).max()) + 1
    d["id"] = [f"x{i0 + i:05d}" for i in range(len(d))]
    b0 = len(list((ALOGX / "label_in").glob("x*.jsonl")))
    d["batch"] = [b0 + i // per for i in range(len(d))]
    pd.concat([old, d], ignore_index=True).to_parquet(ALOGX / "written.parquet", index=False)
    tmpl = (ROOT / "alog_prompt.md").read_text()
    for b in sorted(d.batch.unique()):
        fi, fo = ALOGX / "label_in" / f"x{b:03d}.jsonl", ALOGX / "labels" / f"x{b:03d}.jsonl"
        with open(fi, "w") as fh:
            for r in d[d.batch == b].itertuples():
                fh.write(json.dumps({"id": r.id, "text": r.text}, ensure_ascii=False) + "\n")
        (ALOGX / "prompts" / f"x{b:03d}.txt").write_text(tmpl.replace("{IN}", str(fi)).replace("{OUT}", str(fo)))
    print(len(d), "new chunks in batches", sorted(d.batch.unique()), ";", d.groupby(["writer_cat", "writer_label"]).size().to_dict())


def build():
    d = pd.read_parquet(ALOGX / "written.parquet")
    lab = {}
    for f in (ALOGX / "labels").glob("x*.jsonl"):
        for line in open(f):
            try:
                r = json.loads(line)
                lab[r["id"]] = r["labels"]
            except (json.JSONDecodeError, KeyError):
                pass
    d = d[d.id.isin(lab)].copy()
    for c in CATS:
        s = d.id.map(lambda i: int(lab[i].get(c, 1)))
        y = (s >= 7).astype(int).where((s >= 7) | (s <= 3), -1)
        own = d.writer_cat == c
        agree = ((d.writer_label == 1) & (s >= 7)) | ((d.writer_label == 0) & (s <= 3))
        d[c] = y.where(~own, d.writer_label.where(agree, -1))
        d["score_" + c] = s
    d["source"] = "alog-x-opus"
    d.to_parquet(ALOGX / "test.parquet", index=False)
    print(len(d), "labeled chunks; writer-blind agreement on own category:",
          {c: round(float((d[d.writer_cat == c][c] >= 0).mean()), 2) for c in CATS if (d.writer_cat == c).any()})
    print("positives / negatives per category:", {c: (int((d[c] == 1).sum()), int((d[c] == 0).sum())) for c in CATS})


if __name__ == "__main__":
    if sys.argv[1] == "prompts":
        for c in CATS:
            for k in range(NB if c != "sexual_minors" else 2):
                (ALOGX / "prompts" / f"w-{c}-{k}.txt").write_text(prompt(c, k))
        print(len(list((ALOGX / "prompts").glob("w-*.txt"))), "writer prompts")
    elif sys.argv[1] == "label_batches":
        label_batches()
    else:
        build()
