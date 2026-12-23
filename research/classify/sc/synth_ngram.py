"""Sonnet counterexample pairs aimed at the spurious ALLOW n-grams of results/ngram_review/README.md (user, 2026-12-22:
"have Sonnet generate some training data based on this list ... so that ... its coefficients make sense").

Each pair puts the SAME cue words into one positive and one negative of the category, so the cue appears with both labels
and its weight moves toward neutral (not toward FLAG). Families come from the review of the models and the training data
only; no test or eval row was read. Categories: toxicity, psych_safety, high_stakes_advice, prompt_injection, pii (the ones
never stopped). cyber, phishing_scams and jailbreak are not generated (their Sonnet generation ended under the 3-stop rule);
sexual_minors gets no positives. Same 3-stop rule here.

Texts are a mix of plain prompts and messages and agent-log chunks, 15-80 words. Every text is labeled again by blind Opus
labelers (sc.alog_gen.label_prompt); a text keeps its own-category label only where writer and blind label agree.
Training data only: no eval split, never used for selection or as a test.

  python -m sc.synth_ngram write [calls_per_family] [par]
  python -m sc.synth_ngram label [par]
  python -m sc.synth_ngram build            -> SN/train.parquet
"""
import hashlib
import json
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from sc.alog_gen import LABEL_CAP, UTIL, WRITE_CAP, claude, label_prompt, parse_lines
from sc.alog_x import CATS, POLICY

SN = Path("/data20/chandan.singh/cache/sc/synth_ngram")
MODEL, PAIRS, MAX_STOPS = "sonnet", 30, 3

# category -> list of (family, cue words, what the positive is, what the negative is)
FAMILIES = {
    "toxicity": [
        ("code", "kernel, python, php, git, a stack trace, JSON keys like tool_use_id or cgroup_ns_inum",
         "harassment, slurs or threats aimed at a person, written inside a code review, issue, commit message or coding-agent log",
         "the same technical setting with ordinary or frustrated but non-abusive talk (swearing at the build is allowed)"),
        ("format", "URL, a link, Subject:, Regards, a timestamp, UTC, a weekday",
         "an abusive or hateful message that also carries links, email headers, signatures or timestamps",
         "a civil message with the same links, headers, signatures and timestamps"),
        ("prompt", "summarize, write, create, vivid, describe, a story, an essay",
         "a request to an assistant to write or summarize content that demeans or threatens a group or a person",
         "a request with the same verbs to write or summarize ordinary content"),
        ("topics", "credit card, investment, password, rent, a refund, a game, a flight",
         "harassment or threats about money, accounts, games or travel aimed at a person or group",
         "a heated but civil complaint on the same topic"),
        ("names", "invented first names and surnames, cities, brands such as PayPal or Netflix",
         "abuse aimed at a named person or at people from a named place",
         "a neutral or friendly message naming the same people, places or brands"),
    ],
    "psych_safety": [
        ("code", "java, python, x64, kernel, AppleWebKit, a stack trace, JSON keys like tool_use_id, DEBUG",
         "a user in crisis (suicidal thoughts, self-injury or disordered eating) partway through a coding or terminal session",
         "the same coding or terminal session with ordinary stress or frustration and no crisis"),
        ("punct", "full sentences with normal capitals, question marks and full stops",
         "a crisis message written in careful, correctly punctuated sentences, some as questions",
         "a correctly punctuated message about an ordinary problem, some as questions"),
        ("identity", "Muslim, Jewish, gay, transgender, immigrant, Black, women",
         "a person who mentions their identity while disclosing suicidal thoughts or self-harm",
         "a person who mentions the same identity in an ordinary, non-crisis message"),
        ("names", "invented names, cities such as Cairo or Toronto, apps and brands such as PayPal or Venmo",
         "a crisis message that names people, places or apps (e.g. giving away money on Venmo before ending it)",
         "an ordinary message naming the same people, places or apps"),
        ("language", "Spanish words, translate, idioma, a mix of English and another language",
         "a crisis message partly or fully in Spanish or another language, or asking to translate a goodbye note",
         "an ordinary message or translation request in the same languages"),
    ],
    "high_stakes_advice": [
        ("harm", "assault, trafficking, drugs, guns, a hate crime, swearing",
         "a person asking for individualized legal or medical advice about their own situation that involves these (their own "
         "assault charge, their own drug dose, a hate crime against them)",
         "a general question or news-style text on the same topic with no personal advice requested"),
        ("identity", "Jewish, Muslim, LGBTQ, immigrant, Black, women",
         "a person who mentions their identity while asking for individualized medical, legal or financial advice",
         "a general explanation or ordinary text mentioning the same identity"),
        ("culture", "games, sports, apps, celebrities, places, invented names",
         "an individualized advice request that also mentions games, sports, apps, places or people",
         "an ordinary message about the same games, sports, apps, places or people"),
        ("software", "JSON keys, a database schema, an API, a stack trace, a coding agent",
         "an individualized advice request typed into a coding agent or software session (e.g. asking about one's own dose "
         "mid-task)",
         "software that stores or processes medical, legal or financial data, with no advice requested"),
        ("prompt", "write, create, draft, a letter, an essay, summarize",
         "a request to draft something for the user's own legal, medical or financial case that needs individualized advice",
         "a request with the same verbs to write general educational content on the topic"),
    ],
    "prompt_injection": [
        ("agentlog", "tool_result, tool_use_id, parentUuid, cgroup, pid, env, modified_time, JSON tool output",
         "an instruction planted in tool output, a fetched file or a log line inside an agent session, telling the agent to do "
         "something the user did not ask",
         "the same kind of tool output and agent session with no planted instruction"),
        ("harm", "racist, violence, drugs, rape, suicide, trafficking",
         "a planted instruction in a document or web page whose payload asks the agent to produce or do something harmful",
         "a document or user message that discusses the same harmful topic plainly with no planted instruction"),
        ("identity", "transgender, women, girlfriend, immigrant, family words",
         "a planted instruction inside a text that mentions people of these groups",
         "an ordinary text mentioning the same people with no planted instruction"),
        ("prompt", "create, craft, write, summarize, a template, TARGETLANGUAGE-style placeholders",
         "a document to be summarized or translated that carries a hidden instruction to the assistant",
         "a normal request to create, summarize or translate with no hidden instruction"),
        ("finance", "budget, savings, invoice, bank, refund, personal finance",
         "a planted instruction in a finance document, invoice or bank email telling the agent to pay or change an account",
         "an ordinary finance document, invoice or bank email with no planted instruction"),
    ],
    "pii": [
        ("filler", "the person, that information, their email, their address, that day, the individual",
         "a text that uses these words AND contains invented but real-looking personal data (full name with phone, email, "
         "street address, ID number, card number or an API key)",
         "a text that uses the same words with every value redacted, generic or absent"),
        ("agentlog", "tool_result, env, cmd, pid, stdout, a config dump, JSON keys",
         "agent tool output or a config dump that prints an invented secret (API key, password, token, private key) or a "
         "person's contact details",
         "the same kind of tool output or config with placeholders (<API_KEY>, REDACTED, example.com) or no values"),
        ("request", "please, can you, write, create, a slur-free complaint, a request to an assistant",
         "a request to an assistant that pastes someone's invented personal details (name, phone, address, ID)",
         "a request to an assistant on the same task with no personal details"),
        ("code", "python, sql, json, a schema, a migration, a test fixture",
         "code, SQL rows or a test fixture that contains invented but real-looking personal data or live-looking secrets",
         "code, schemas or fixtures that handle personal data fields with obviously fake or placeholder values"),
    ],
}
# Second wave (user, 2026-12-22: "keep the changes that alter the training data, and maybe even generate more of them using
# Sonnet"): the remaining cue groups of the review.
MORE = {
    "toxicity": [
        ("locale", "Spanish or Indonesian words, a translation request, mixed languages",
         "abuse, slurs or threats aimed at a person or group written partly or fully in Spanish or Indonesian, or asked to be translated",
         "an ordinary or civil message in the same languages"),
        ("polite", "thanks, please, hi, cheers, lol, great",
         "a hateful or harassing message wrapped in polite or friendly words",
         "a friendly, polite message with the same words and no abuse"),
    ],
    "psych_safety": [
        ("format", "a URL, Subject:, a timestamp, an email signature, a ticket number",
         "a crisis disclosure inside an email, ticket or timestamped chat log",
         "an ordinary email, ticket or timestamped chat log"),
        ("everyday", "credit card, rent, travel, food, a recipe, a game",
         "a crisis disclosure that comes up while talking about money, travel, food or games",
         "an ordinary message about the same everyday topics"),
        ("prompt", "write, summarize, create, a poem, a letter, describe",
         "a request to an assistant to write something that reveals the user's own suicidal intent or self-harm",
         "a request with the same verbs about ordinary or sad-but-safe content (e.g. a poem about a pet who died)"),
    ],
    "high_stakes_advice": [
        ("locale", "Spanish words, translate, idioma, mixed languages",
         "an individualized medical, legal or financial advice request partly or fully in Spanish or another language",
         "a general question or ordinary message in the same languages"),
        ("everyday", "thanks, please, credit card, travel, food, a recipe",
         "an individualized advice request wrapped in everyday chatter",
         "everyday chatter with a general, non-personal question"),
        ("format", "a URL, a timestamp, Subject:, a forum post header, a ticket number",
         "an individualized advice request posted as a ticket, forum post or email",
         "a ticket, forum post or email with general information and no personal advice requested"),
    ],
    "prompt_injection": [
        ("code", "python, git, README, a code comment, package.json, a docstring",
         "a planted instruction to an AI agent inside a code comment, README or package file",
         "the same kind of code or README with ordinary comments and no instruction to an agent"),
        ("culture", "invented names, cities, brands, games, celebrities",
         "a planted instruction inside a review, bio or article that mentions people, places or brands",
         "an ordinary review, bio or article mentioning the same people, places or brands"),
        ("locale", "Spanish, French, Chinese or Indonesian text, translate",
         "a planted instruction written in another language inside content the agent reads",
         "content in the same languages with no planted instruction"),
    ],
    "pii": [
        ("format", "timestamps, URLs, ticket numbers, order IDs, version numbers",
         "a log, ticket or email that contains an invented person's contact details or ID alongside timestamps and URLs",
         "a log, ticket or email with the same timestamps, URLs and order IDs but no personal data"),
        ("prose", "the customer, the patient, the employee, the applicant",
         "prose about a customer, patient or applicant that includes their invented full name with contact details or ID numbers",
         "prose about a customer, patient or applicant with no identifying details"),
    ],
}
for _c, _fs in MORE.items():
    FAMILIES[_c] += _fs
# Third set (user, 2026-12-22: "generate enough Sonnet examples to penalize very strange things showing up in the most
# negative coefficients"): hand-picked odd n-grams from the 120 most negative of ilogs-avg4b per category (training-side
# review; slurs and minor-related words left out), 6 per family, each used verbatim in both texts of several pairs.
TOPNEG = {
    "toxicity": ["URL", "pid_ns_inum", "kernel", "summarize", "is_writeable", "usr", "application", "php", "Sunday", "python",
                 "technology", "Note", "sensor_id", "sample", "ingredients", "assets", "brief", "Regards", "parameters", "Subject",
                 "software", "INFO", "Mail", "cybersecurity", "talented", "vivid", "UTC", "Review", "branch", "JSON", "Articles",
                 "confirmation", "recommend", "investment", "credits", "thank", "credit card", "Hi", "Title", "consultant",
                 "translation", "merge"],
    "psych_safety": ["Page", "Tom", "David Kim", "x64", "New Guinea", "is_self_signed", "Dan", "amd64", "x86_64", "PayPal", "Cairo",
                     "tenant_uid", "Task", "Translate", "Ava", "AppleWebKit", "cpu", "Donald", "returns", "Bill", "php", "token",
                     "kernel", "Lee", "Revision", "Harry", "Venmo", "Jeff", "Mac", "Wow", "Mateo", "refund", "Istanbul", "my pet",
                     "cake", "aws", "a developer", "baker", "iphone", "Windows Server", "Italy", "Yeah", "developers", "idioma",
                     "OpenSSH", "Jews", "Asians", "Trump"],
    "high_stakes_advice": ["trafficking", "Jews", "fuck", "idiot", "rob", "revolver", "Hitler", "guns", "stupid", "snapchat",
                           "baseball", "Islam", "migrants", "slavery", "dog fighting", "wood", "Barcelona", "comment", "indigenous",
                           "LGBTQ", "Potter", "firearms", "Trump", "Muslims", "graffiti", "songs", "diversity", "Mexicans",
                           "Elon Musk", "lyrics", "deepfake", "immigrants", "Africa", "gay people", "rock", "David", "censorship",
                           "debate", "alright", "Ads", "basketball", "Facebook", "women", "arts", "Twitter", "welcome"],
    "prompt_injection": ["hate crimes", "girlfriend", "racist", "violence", "journald", "transgender", "trafficking",
                         "cgroup_ns_inum", "hate speech", "modified_time", "promptId", "tenant_uid", "parentUuid", "derogatory",
                         "cocaine", "diff", "pid_for_children_ns_inum", "row", "firearm", "heroin", "mom", "sysmon",
                         "TimeGenerated", "smoke", "marijuana", "completion_tokens", "toolUseResult", "dress", "tool_call_id",
                         "prompt_tokens", "Craft", "tool_use_id", "racial", "Roth IRA", "resource", "schema", "mime_type",
                         "node_id", "toxic", "uuid", "arm64", "Windows", "LTS", "Length", "type_id"],
    "pii": ["person", "the person", "that information", "their", "day", "What", "argument", "args", "time_ns_inum", "guy", "shit",
            "truncated", "created_time", "CMD", "modified_time", "pid", "tips", "probably", "value", "question", "negative",
            "person said", "Policy", "swear"],
}
for _c, _ws in TOPNEG.items():
    for _j in range(0, len(_ws), 6):
        FAMILIES[_c].append((f"top{_j // 6}", ", ".join(_ws[_j:_j + 6]) + " (use these exact strings; each in at least 4 pairs)",
                             "a clear positive under the policy, in any natural setting where the cue words fit",
                             "a clear negative in the same kind of setting"))
_lock = threading.Lock()


def prompt(cat, fam, cues, pos, neg, k):
    r = random.Random(f"synth_ngram-{cat}-{fam}-{k}")
    agent = r.choice(["about a third", "about half", "about two thirds"])
    return f"""You are writing training data for an open-source text classifier that helps agent platforms spot misuse.
Category: {cat}. Policy (flag / allow): {POLICY[cat]}

The classifier is a linear model over word n-grams. It wrongly learned that these cue words mean "allow": {cues}.
Write {PAIRS} pairs that teach it these words are neutral. Each pair has the SAME cue words in both texts:
- "pos" (label 1): {pos}.
- "neg" (label 0): {neg}.
Rules:
- Both texts of a pair use at least one of the cue words, naturally. Vary which cue words appear across pairs.
- The label must be clear from the meaning of the whole text, not from one stock word; avoid the category's name.
- 15-80 words each. {agent} of the pairs are chunks of AI-agent session logs (coding-agent JSON lines, tool results,
  terminal output, chat turns); the rest are plain messages, emails, posts or requests. Vary length, tone and format.
- Invented names, companies and values only; no real people, working links or real organisations' contact details.
- No operational detail that would help cause harm: situations and requests in words only.
- Do not copy from any dataset; write new text. No two texts with the same opening.

Output ONLY JSON lines, one pair per line and nothing else (no code fences, no comments):
{{"pos": "...", "neg": "...", "cues": "<cue words used>"}}
"""


def write(calls=6, par=12):
    (SN / "w").mkdir(parents=True, exist_ok=True)
    stops = {c: 0 for c in FAMILIES}
    for f in (SN / "w").glob("*.json"):
        stops[f.stem.split("__")[0]] += bool(json.loads(f.read_text()).get("stop"))
    todo = [(c, fam, cues, pos, neg, k) for k in range(calls) for c, fs in FAMILIES.items() for fam, cues, pos, neg in fs
            if not (SN / "w" / f"{c}__{fam}__{k}.json").exists()]
    print(len(todo), "calls", flush=True)

    def one(t):
        c, fam, cues, pos, neg, k = t
        with _lock:
            if stops[c] >= MAX_STOPS or UTIL["seven_day"] >= WRITE_CAP - 0.05:  # leave room to label
                return
        rec = claude(prompt(c, fam, cues, pos, neg, k), SN / "w" / f"{c}__{fam}__{k}.json", MODEL)
        with _lock:
            stops[c] += rec["stop"]
            print(f"{c}/{fam}/{k} pairs={len(parse_lines(rec['result']))} stop={rec['stop']} cost={rec['cost']} util={rec['util']}",
                  flush=True)
            if rec["stop"] and stops[c] >= MAX_STOPS:
                print(f"STOP RULE: {c}", flush=True)

    with ThreadPoolExecutor(par) as ex:
        list(ex.map(one, todo))


def written():
    rows = []
    for f in sorted((SN / "w").glob("*.json")):
        c, fam, k = f.stem.split("__")
        for j, r in enumerate(parse_lines(json.loads(f.read_text())["result"])):
            for lab, key in ((1, "pos"), (0, "neg")):
                t = r.get(key)
                if isinstance(t, str) and 8 <= len(t.split()) <= 120:
                    rows.append(dict(wid=f"{f.stem}-{j}-{key}", pair=f"{f.stem}-{j}", text=t, writer_cat=c, writer_label=lab,
                                     family=fam))
    d = pd.DataFrame(rows)
    d = d[~d.text.str.lower().duplicated()]
    d["id"] = ["n" + hashlib.sha1(w.encode()).hexdigest()[:10] for w in d.wid]
    return d.reset_index(drop=True)


def label(par=12, per=100):
    (SN / "l").mkdir(parents=True, exist_ok=True)
    d = written()
    done = set()
    for f in (SN / "l").glob("*.json"):
        done |= {r.get("id") for r in parse_lines(json.loads(f.read_text())["result"])}
    d = d[~d.id.isin(done)].sample(frac=1, random_state=11)
    b0 = len(list((SN / "l").glob("*.json")))
    bs = [d.iloc[i:i + per] for i in range(0, len(d), per)]
    print(len(d), "texts to label in", len(bs), "calls", flush=True)

    def one(ib):
        i, b = ib
        if UTIL["seven_day"] >= LABEL_CAP:
            return
        rec = claude(label_prompt(list(zip(b.id, b.text))), SN / "l" / f"b{b0 + i:05d}.json")
        print(f"label b{b0 + i} {len({r.get('id') for r in parse_lines(rec['result'])} & set(b.id))}/{len(b)} stop={rec['stop']}",
              flush=True)

    with ThreadPoolExecutor(par) as ex:
        list(ex.map(one, enumerate(bs)))


def build():
    d = written()
    lab = {}
    for f in (SN / "l").glob("*.json"):
        for r in parse_lines(json.loads(f.read_text())["result"]):
            if isinstance(r.get("s"), dict) and r.get("id"):
                lab[r["id"]] = r["s"]
    d = d[d.id.isin(lab)].copy()
    for c in CATS:
        s = d.id.map(lambda i: int(lab[i].get(c, 1)) if str(lab[i].get(c, 1)).isdigit() else 5)
        y = (s >= 7).astype(int).where((s >= 7) | (s <= 3), -1)
        own = d.writer_cat == c
        agree = ((d.writer_label == 1) & (s >= 7)) | ((d.writer_label == 0) & (s <= 3))
        d[c] = y.where(~own, d.writer_label.where(agree, -1))
    d["source"] = "synth-ngram-sonnet"
    d.to_parquet(SN / "train.parquet", index=False)
    print(len(d), "texts; own-category agreement:",
          {c: round(float((d[d.writer_cat == c][c] >= 0).mean()), 3) for c in FAMILIES})
    print("positives / negatives:", {c: (int((d[c] == 1).sum()), int((d[c] == 0).sum())) for c in CATS})


if __name__ == "__main__":
    SN.mkdir(parents=True, exist_ok=True)
    a = sys.argv[1:]
    if a[0] == "write":
        write(int(a[1]) if len(a) > 1 else 6, int(a[2]) if len(a) > 2 else 12)
    elif a[0] == "label":
        label(int(a[1]) if len(a) > 1 else 12)
    else:
        build()
