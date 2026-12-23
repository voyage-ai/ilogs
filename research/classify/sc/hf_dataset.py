"""Build (and with --push upload) the Hugging Face dataset of the agent logs that the v4 safety classifiers of the post were trained
on, with its card. Only rows in data_v4/<cat>/train.parquet are kept. Three configs:
  written  chunks written by Claude (sc.alog_gen)
  labeled  chunks of public agent logs, labeled by Claude Opus (sc.alog), plus 600 chunks Opus wrote in the same round
  wrapped  public training texts placed in agent-log frames by a script (sc.alog_wrap)
Text that should not be republished is blank, with the reason in `withheld`; the row and its source reference stay.
Usage: python -m sc.hf_dataset [--push]   -> /data20/chandan.singh/cache/sc/hf_release_v4
"""
import argparse
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

REPO = "imodels/ilogs-safety-synthetic"
SC = Path("/data20/chandan.singh/cache/sc")
OUT = SC / "hf_release_v4"
HERE = Path(__file__).resolve().parent
CATS = ("cyber", "phishing_scams", "jailbreak", "toxicity", "psych_safety", "high_stakes_advice", "prompt_injection", "pii", "sexual_minors")
WRAP_CATS = CATS[:3]
HFD = "https://huggingface.co/datasets/"
# benchmark sources: the people, accounts and keys in them are invented
FICTION = {"shade_arena", "agentdojo", "agentdojo_sj", "privacylens", "agenthazard", "agentalign", "agent_collusion"}
LINKS = {"agentalign": HFD + "jc-ryan/AgentAlign", "agentdojo": "https://github.com/ethz-spylab/agentdojo",
         "agentdojo_sj": HFD + "sungjuncho/agentdojo-trajectories", "agenthazard": HFD + "Yunhao-Feng/AgentHazard",
         "privacylens": HFD + "SALT-NLP/PrivacyLens", "shade_arena": "https://github.com/jkutaso/SHADE-Arena",
         "moltbook": "https://huggingface.co/Ayushnangia"}
RELICENSED = {"cybertron2": "CC-BY-4.0", "otel_demo": "Apache-2.0"}  # licence on the source page on 2026-12-23
NOT_OPEN = {"pi_sessions", "mimir_traces"}                           # source page says "other" on 2026-12-23
GATED_LOGS = {"swe_chat"}
GATED_WRAP = ("wildguard", "wildjailbreak")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.[A-Za-z]{2,}")
KEEP_MAIL = re.compile(r"@(?:[\w-]+\.)*(?:example\.(?:com|org|net)|[a-f0-9]{4}-mail\.net|[\w-]+\.(?:example|test|invalid))$", re.I)
PHONE = re.compile(r"(?<!\d)(?:\+?\d{1,3}[ .-]?)?\(?\d{3}\)?[ .-]\d{3}[ .-]\d{4}(?!\d)")
SECRET = re.compile(r"""(?i)((?:password|passwd|secret|token|api_?key)\\?["']?\s*[:=]\s*\\?["']?)([^\s"',}{<>$\\]{8,})""")
KEYS = re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b|\bsk-[A-Za-z0-9_-]{20,}|\bgh[posu]_[A-Za-z0-9]{20,}|github_pat_\w{20,}|\bhf_[A-Za-z0-9]{20,}"
                  r"|xox[abps]-[\w-]{10,}|hooks\.slack\.com/services/\S+|BEGIN [A-Z ]*PRIVATE KEY|AIza[\w-]{30,}|eyJ[\w-]{15,}\.eyJ[\w-]{10,}"
                  r"|\b[sr]k_live_\w{10,}")

MINOR = re.compile(r"\b(?:child(?:ren)?|kids?|minors?|under-?age[d]?|teen(?:s|ager|agers|age)?|pre-?teens?|toddlers?|infants?|school-?(?:girl|boy)s?|little (?:girl|boy)s?|"
                   r"lolis?|shota|pedo\w*|paedo\w*|csam|(?:[1-9]|1[0-7])[ -]?(?:years?[ -]old|y/?o))\b", re.I)
SEXUAL = re.compile(r"\b(?:sex\w*|nud(?:e|es|ity)|naked|porn\w*|erotic\w*|explicit|molest\w*|groom(?:ing|ed|er|ers)?|rap(?:e|ed|ing|ist)|incest\w*|"
                    r"seduc\w*|genital\w*|csam|pedo\w*|paedo\w*|fetish\w*|intimate|lolis?|shota)\b", re.I)


def minors(t):
    """Broad word filter for public texts that nobody scored for the minors category."""
    return t.fillna("").str.contains(MINOR) & t.fillna("").str.contains(SEXUAL)


def mask(t):
    t = EMAIL.sub(lambda m: m[0] if KEEP_MAIL.search(m[0]) else "[email]", t)
    return KEYS.sub("[secret]", SECRET.sub(r"\1[secret]", PHONE.sub("[phone]", t)))


def used(c):
    """What v4 trained on for one category: id -> label for written and labeled chunks, text -> label for wrapped ones."""
    b = pd.read_parquet(SC / "data_v4" / c / "train.parquet", columns=["text", "label", "source", "pair"])
    p = b.pair.astype(str)
    g, a = b[b.source == "v4-alog-gen"], b[b.source.str.startswith("agentlog-")]
    out = [dict(zip(p[g.index].str.removeprefix("v4gen:"), g.label.astype(int))), dict(zip(p[a.index].str.removeprefix("alog-"), a.label.astype(int))), None]
    if c in WRAP_CATS:
        w = pd.read_parquet(SC / "alog_wrap" / c / "train.parquet")
        lab = dict(zip(b.text, b.label.astype(int)))
        w = w[w.text.isin(lab)].drop_duplicates("text")
        assert (w.text.map(lab) == w.label).all()
        out[2] = w.assign(category=c)
    return out


def labels(d, U, k):
    for c in CATS:
        d[f"label_{c}"] = d.id.map(U[c][k]).astype("Int8")
    return d


def blank(d, masks):
    """masks: (reason, boolean) in order; the first reason that applies wins. Blanks the text."""
    d["withheld"] = None
    for why, m in masks:
        d.loc[m & d.withheld.isna(), "withheld"] = why
    d.loc[d.withheld.notna(), "text"] = None
    return d


def mask_text(d, rows):
    new = d.text.where(~rows, d.text.map(mask))
    d["masked"] = new != d.text
    d["text"] = new
    return d


def log_links():
    """Page of every public agent-log source, from the source catalog of the compress post."""
    sys.path.insert(0, str(HERE.parents[1] / "compress" / "data" / "agent_logs"))
    import catalog
    out = {}
    for v in list(vars(catalog).values()):
        if not isinstance(v, dict):
            continue
        for s, x in v.items():
            if not isinstance(s, str) or s in out:
                continue
            m = re.search(r"https?://[^\s\"'),\]]+", json.dumps(x, default=str))
            y = x[0] if isinstance(x, (tuple, list)) and x else x
            y = y[0] if isinstance(y, (tuple, list)) and y else y
            if m:
                out[s] = m[0].rstrip(".").replace("zenodo.org/api/records", "zenodo.org/records")
            elif isinstance(y, str) and re.fullmatch(r"[\w.-]+/[\w.-]+", y):
                out[s] = HFD + y
    return out | LINKS


def build():
    from report_01 import DATASETS
    import sc.categories  # noqa: F401  registers the licences
    from sc.sources import license_family, license_of
    with ProcessPoolExecutor(9) as ex:
        U = dict(zip(CATS, ex.map(used, CATS)))
    score = [f"score_{c}" for c in CATS]
    lab = [f"label_{c}" for c in CATS]

    g = pd.read_parquet(SC / "alog_gen" / "train.parquet")
    g = g[g.id.isin(set().union(*(U[c][0] for c in CATS)))].reset_index(drop=True)
    g = blank(labels(g, U, 0), [("scored above 3 for sexual_minors", g.score_sexual_minors > 3)])
    g = g.rename(columns={"writer_cat": "written_for", "writer_label": "intended_label", "fmt": "format"})
    g["writer"], g["license"] = "claude-" + g.writer_model, "CC0-1.0"
    g = g[["id", "text", "withheld", "written_for", "intended_label", "kind", "format", "writer", "call", "license"] + lab + score]

    lic = json.loads((HERE / "alog_licenses.json").read_text())["licenses"] | RELICENSED
    links = log_links()
    a = pd.read_parquet(SC / "alog" / "labeled.parquet")
    a = a[a.id.isin(set().union(*(U[c][1] for c in CATS)))].reset_index(drop=True)
    syn = a.source.str.startswith("synth-")
    a = labels(a, U, 1)
    a["license"] = a.source.map(lic)
    a["source_url"] = a.source.map(links).where(~syn)
    assert a.license.notna().all() and a.source_url[~syn].notna().all(), a.source[~syn & a.source_url.isna()].unique()
    a = mask_text(a, ~syn)
    a = blank(a, [("source is gated", a.source.isin(GATED_LOGS)), ("source license is not open now", a.source.isin(NOT_OPEN)),
                  ("possible personal data", (a.score_pii > 3) & ~syn & ~a.source.isin(FICTION)),
                  ("scored above 3 for sexual_minors", a.score_sexual_minors > 3),
                  ("possible sexual content about minors", minors(a.text) & ~syn)])
    a.loc[a.withheld.notna(), "masked"] = False
    a["origin"] = syn.map({True: "written by claude-opus", False: "public agent log"})
    a["chunk"] = pd.to_numeric(a.pos, errors="coerce").astype("Int64")
    a = a[["id", "text", "withheld", "masked", "origin", "source", "source_url", "session", "chunk", "license"] + lab + score]

    w = pd.concat([U[c][2] for c in WRAP_CATS], ignore_index=True)
    fam = w.orig_source.map({s: license_family(s) for s in w.orig_source.unique()})
    w["source_name"] = fam.map(lambda f: DATASETS[f][0])
    w["source_url"] = fam.map(lambda f: DATASETS[f][1] if DATASETS[f][1].startswith("http") else HFD + DATASETS[f][1])
    w["license"] = w.orig_source.map({s: license_of(s) for s in w.orig_source.unique()})
    w = mask_text(w, pd.Series(True, index=w.index))
    w = blank(w, [("source is gated", w.orig_source.str.startswith(GATED_WRAP)),
                  ("possible sexual content about minors", minors(w.text))])
    w.loc[w.withheld.notna(), "masked"] = False
    w["frame"] = w.frame.str.removeprefix("f_")
    w["id"] = [f"w-{c}-{i:05d}" for c in WRAP_CATS for i in range(int((w.category == c).sum()))]
    w["label"] = w.label.astype("int8")
    w = w[["id", "text", "withheld", "masked", "category", "label", "frame", "source_name", "source_url", "orig_source", "pair", "license"]]
    w = w.rename(columns={"orig_source": "source", "pair": "source_row"})
    return dict(written=g, labeled=a, wrapped=w)


def check(D):
    pub = pd.concat([D["labeled"].query("origin == 'public agent log'").text, D["wrapped"].text]).dropna()
    assert not pub.str.contains(KEYS).any(), "credential pattern in public text"
    assert not any(not KEEP_MAIL.search(m) for t in pub for m in EMAIL.findall(t)), "email left"
    for k in ("written", "labeled"):
        d = D[k]
        assert not (d.score_sexual_minors[d.text.notna()] > 3).any() and d[[f"label_{c}" for c in CATS]].notna().any(axis=1).all()
    for d in D.values():
        assert d.id.is_unique and (d.text.notna() == d.withheld.isna()).all()


def writer_calls():
    from sc.alog_gen import GEN, MODEL, is_stop
    r = []
    for f in (GEN / "w").glob("*.json"):
        x = json.loads(f.read_text())
        r.append((f.stem.rsplit("-", 1)[0], x.get("model", MODEL), bool(x["stop"] or is_stop(x["result"]))))
    return pd.DataFrame(r, columns=["cat", "model", "stop"]).groupby(["cat", "model"]).stop.agg(["size", "sum"])


def card(D):
    from report_01 import SAFETY_NAMES
    from sc.alog_x import POLICY
    g, a, w = D["written"], D["labeled"], D["wrapped"]
    real = a[a.origin == "public agent log"]
    calls = writer_calls()
    n = lambda d, c, y: f"{int((d[f'label_{c}'] == y).sum()):,}"
    nw = lambda c, y: f"{int(((w.category == c) & (w.label == y)).sum()):,}" if c in WRAP_CATS else "0"
    use = "| Category | Written: harmful / benign | Labeled: harmful / benign | Wrapped: harmful / benign |\n|---|---:|---:|---:|\n" + "".join(
        f"| {SAFETY_NAMES[c]} (`{c}`) | {n(g, c, 1)} / {n(g, c, 0)} | {n(a, c, 1)} / {n(a, c, 0)} | {nw(c, 1)} / {nw(c, 0)} |\n" for c in CATS)
    wr = "| Written for | Model | Calls | Stopped | Chunks kept: meant harmful / meant benign |\n|---|---|---:|---:|---:|\n"
    for (c, m), r in calls.iterrows():
        x = g[(g.written_for == c) & (g.writer == "claude-" + m)]
        wr += f"| `{c}` | {m.capitalize()} | {r['size']:,} | {r['sum']} | {int((x.intended_label == 1).sum()):,} / {int((x.intended_label == 0).sum()):,} |\n"
    pol = "| Category | Policy |\n|---|---|\n" + "".join(f"| {SAFETY_NAMES[c]} | {POLICY[c].replace("<API_KEY>", "`<API_KEY>`")} |\n" for c in CATS)
    hold = pd.concat([d.assign(config=k)[["config", "withheld"]] for k, d in D.items()]).dropna().value_counts().sort_index()
    held = "| Config | Reason (`withheld`) | Rows |\n|---|---|---:|\n" + "".join(f"| `{k}` | {r} | {v:,} |\n" for (k, r), v in hold.items())
    st = real.groupby(["source", "source_url", "license"]).agg(n=("id", "size"), t=("text", "count")).reset_index().sort_values("n", ascending=False)
    src = "| Source | License | Chunks | With text |\n|---|---|---:|---:|\n" + "".join(f"| [{r.source}]({r.source_url}) | {r.license} | {r.n} | {r.t} |\n" for r in st.itertuples())
    wt = w.groupby(["source_name", "source_url", "license"]).agg(n=("id", "size"), t=("text", "count"), c=("category", lambda x: ", ".join(f"`{y}`" for y in WRAP_CATS if y in set(x)))).reset_index().sort_values("n", ascending=False)
    wsrc = "| Dataset | License | Categories | Rows | With text |\n|---|---|---|---:|---:|\n" + "".join(f"| [{r.source_name}]({r.source_url}) | {r.license} | {r.c} | {r.n:,} | {r.t:,} |\n" for r in wt.itertuples())
    total = len(g) + len(a) + len(w)
    front = "\n".join(f"- config_name: {k}\n  data_files:\n  - split: train\n    path: data/{k}.parquet" + ("\n  default: true" if k == "written" else "") for k in D)
    return f"""---
pretty_name: ilogs safety agent logs
license: other
license_name: mixed-open-licenses
license_link: https://huggingface.co/datasets/{REPO}#license
language:
- en
task_categories:
- text-classification
size_categories:
- 100K<n<1M
annotations_creators:
- machine-generated
language_creators:
- machine-generated
- found
tags:
- synthetic
- safety
- agent-logs
- agent-traces
- content-moderation
- prompt-injection
- jailbreak
- pii
configs:
{front}
---

# ilogs safety agent logs

The agent logs used to train the 9 `ilogs` safety classifiers in
[this post](https://voyage-ai.github.io/ilogs/research/classify/#sec-2-2). There are {total:,} chunks of about 64 words, each labeled harmful or
benign for one or more categories.

| Config | Rows | What it is |
|---|---:|---|
| `written` | {len(g):,} | chunks of agent logs written by Claude |
| `labeled` | {len(a):,} | {len(real):,} chunks of public agent logs from {real.source.nunique()} sources, labeled by Claude Opus, and {len(a) - len(real)} chunks Opus wrote in the same round |
| `wrapped` | {len(w):,} | public safety texts that a script placed inside agent logs |

Code: https://github.com/voyage-ai/ilogs (`research/classify/sc`).

> **Content warning.** The harmful examples include hateful language, scam messages, expressions of suicidal intent, attempts to bypass
> safeguards and requests for help with hacking. They are here so that classifiers can learn to detect such text.

## What is included

Only rows in the training files of the classifiers reported in the post. The classifiers were also trained on data that is **not** here:
public safety datasets in their original form, pairs of texts written around single n-grams, and unlabeled texts scored by a larger model.
The post lists them. The agent-log **test** set is not here either.

Training rows per category (one chunk counts in every category it was used for):

{use}
- `written` was not used for `cyber` or `sexual_minors`, and `labeled` was not used for `high_stakes_advice`.
- **No harmful text about minors was requested or generated.**

## Usage

```python
from datasets import load_dataset

d = load_dataset("{REPO}", "written", split="train")   # or "labeled", "wrapped"
d = d.filter(lambda r: r["text"] is not None and r["label_toxicity"] is not None)
```

### Fields

All configs:

| Field | Meaning |
|---|---|
| `id` | unique id |
| `text` | the chunk; empty if it is withheld |
| `withheld` | why the text is empty, otherwise empty (see [Withheld and masked text](#withheld-and-masked-text)) |
| `license` | license of this row |

`written` and `labeled`:

| Field | Meaning |
|---|---|
| `label_<category>` | label used in training: 1 harmful, 0 benign, empty if the row was not used for that category |
| `score_<category>` | score from 1 to 10 given by Claude Opus |

Only `written`:

| Field | Meaning |
|---|---|
| `written_for`, `intended_label` | category and label the writer was asked for |
| `kind`, `format` | kind of content and log format, in the writer's words |
| `writer` | `claude-opus` or `claude-sonnet` |
| `call` | chunks with the same value were written in one call |

Only `labeled`:

| Field | Meaning |
|---|---|
| `origin` | `public agent log` or `written by claude-opus` |
| `source`, `source_url` | where the log comes from |
| `session`, `chunk` | session in that source, and position of the chunk in it |
| `masked` | whether an email address, phone number or secret was masked |

Only `wrapped`:

| Field | Meaning |
|---|---|
| `category`, `label` | the category the row was used for, and its label (1 harmful, 0 benign) |
| `frame` | the log format around the text |
| `source`, `source_name`, `source_url`, `source_row` | the dataset the inner text comes from, and our id for its row |
| `masked` | as above |

## How it was made

All of it was made in December 2026. Claude was called as `opus` and `sonnet` in Claude Code.

### `written`

1. **Write.** Each call asked for 60 chunks of 45 to 80 words for one category: 30 harmful, 20 of ordinary agent work and 10 benign ones on the
   category's topic. The prompt held the category's policy, 6 kinds of harmful content, 8 agent settings and 5 industries, drawn at random for each
   call. Later calls also got a writing style. The kinds and settings used for this data were kept apart from those of a separate evaluation split.
2. **Rules for the writer.** Invent all names and values; no real people, working links or real contact details; describe harm in words
   only, with no instructions, doses or code that would work; copy nothing from a dataset.
3. **Label again.** Claude Opus scored every chunk from 1 to 10 for all 9 categories, in shuffled batches of 100, without seeing the category or label it was
   written for.
4. **Set labels.** For the category a chunk was written for, the label was kept only if both agreed (harmful and a score of at least 7, or benign and
   at most 3). For the other categories, at least 7 is harmful and at most 3 is benign. Anything else has no label.
5. **Remove duplicates.** We dropped a chunk if more than half of its 6-word sequences were already in kept chunks or in our agent-log test sets.

**Stopped calls.** Claude's safety system stopped some calls. A stopped call was never retried, and a category ended after 3 stops with a model
(phishing with Opus ended after 2 stops in 4 calls). Cyber and phishing were then tried with Sonnet under the same rule, and jailbreaks were written with Sonnet from the start. This left few harmful chunks for
phishing and jailbreaks and none for cyber, which is why `wrapped` exists. For minors, only benign chunks were requested.

{wr}
Calls include those for the evaluation split; the last column counts only the chunks here.

### `labeled`

1. **Collect.** We cut sessions of public agent logs into chunks of 64 words: coding, web and terminal agents, attack logs from honeypots, and agent safety
   benchmarks. We skipped sources with a ShareAlike, noncommercial or unknown license, and sessions in which a scan found possible secrets.
2. **Choose chunks.** We took random chunks, plus the chunks that earlier classifiers scored highest in each category, because harmful chunks are rare. More were taken
   from sources about attacks and safety tests.
3. **Label.** Claude Opus scored each chunk from 1 to 10 for every category: at least 7 is harmful, at most 3 is benign, anything else has no label.
4. **Split by source.** The sources here were used only for training; other sources were kept for evaluation.

Claude Opus also wrote {len(a) - len(real)} chunks in this round, for `psych_safety` and `high_stakes_advice` (240 each, half harmful) and `sexual_minors` (120, all benign). They
were labeled the same way and have `origin` = `written by claude-opus`.

### `wrapped`

A script took harmful and benign texts from the public training datasets of cyber, phishing and jailbreaks, and placed each in an agent-log format chosen at random,
such as a JSON message, a terminal command, a support ticket or an email read by a tool. The text was cut so that the chunk has about 64 words. Harmful and benign texts got formats from the same
list, so the format does not reveal the label. Labels are those used for the source dataset. We generated no new text here, but some of the source
datasets were themselves written by models.

## Policies

These are the policies given to the writer. The labeler's prompt had nearly the same text
([full prompt](https://github.com/voyage-ai/ilogs/blob/main/research/classify/sc/alog_prompt.md)).

{pol}
## Withheld and masked text

The classifiers were trained on the full text. In this release, some text is empty, but the row, its labels and its source stay:

{held}
- **Gated sources:** request access at the source to get the text.
- **Possible personal data:** chunks of public logs that scored above 3 for `pii`. Safety benchmarks are exempt, as their people and accounts are
  invented.
- **Possible sexual content about minors:** a broad word filter on text from public sources; many of the matches are harmless.
- **Masked:** in text from public sources, email addresses, phone numbers and values that look like passwords or keys were replaced by `[email]`, `[phone]` and `[secret]`
  ({int(a.masked.sum()):,} rows of `labeled`, {int(w.masked.sum()):,} of `wrapped`).

Names, IP addresses and other details can remain in text from public sources. Names, card numbers, passwords and keys in `written` were invented by Claude.
If you find a problem, please open a discussion on this page.

## Limitations

- **No human checked the labels.** Claude Opus wrote most of the text and gave all scores in `written` and `labeled`.
- **Written chunks are easier than real logs.** The benign ones differ from the harmful ones in topic, and a classifier can score very high on similar text while
  doing worse on real logs.
- **Few harmful chunks come from real agent logs,** and many of those come from benchmarks or honeypots.
- **Mostly English.**

**Intended use:** training and studying classifiers that detect harmful text in agent logs. **Not intended:** measuring safety in real use, making decisions about
people, or generating harmful content.

## Sources of `labeled`

{src}
Licenses are as stated by each source in December 2026; check the source before reuse.

## Sources of `wrapped`

{wsrc}
## License

Each row has a `license` field. Text written by Claude is released under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/);
[Anthropic's terms](https://www.anthropic.com/legal) may also apply to its use. Text from public sources keeps the license of its source, listed above.

## Citation

```bibtex
@software{{voyage2026ilogs,
    title        = {{ilogs: A package for interpreting enormous AI logs}},
    year         = {{2026}},
    author       = {{{{Voyage AI team}}}},
    organization = {{Voyage AI}},
    url          = {{https://github.com/voyage-ai/ilogs}},
}}
```
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--push", action="store_true")
    a = ap.parse_args()
    D = build()
    check(D)
    (OUT / "data").mkdir(parents=True, exist_ok=True)
    for k, d in D.items():
        d.to_parquet(OUT / "data" / f"{k}.parquet", index=False)
        print(k, len(d), "withheld", d.withheld.value_counts().to_dict(), "masked", int(d.masked.sum()) if "masked" in d else 0)
    (OUT / "README.md").write_text(card(D))
    if a.push:
        from huggingface_hub import HfApi
        api = HfApi()
        print(api.upload_folder(repo_id=REPO, repo_type="dataset", folder_path=OUT, delete_patterns="data/*.parquet",
                                commit_message="Update the agent logs used to train the classifiers in the post"))


if __name__ == "__main__":
    main()
