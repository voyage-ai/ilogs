"""Render research/classify/index.html from the result JSONs, then rebuild reports/index.html.

Inputs (all under research/classify/results/):
  probe/<emb>/<task>__<head>[__tag].json   classification probes (al.run_probe)
  speed/*.json                              throughput (al.speed, job ilal01-speed)
  costs.json                                GPU seconds / MFU per stage (collected by this script from /data20 when present)
  ngram_stats.json                          unique n-grams per task (collected from /data20 when present)
  .venv/bin/python report_01.py
"""

import datetime
import glob
import html
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
OUT = HERE / "index.html"
WORK = Path("/data20/chandan.singh/cache/aug-linear")
MODELS_DIR = Path("/data20/chandan.singh/models/aug-linear")
E = html.escape

TASKS = ["fineweb_edu", "amazon_products", "arxiv_subject", "language_id", "programming_language_id", "book_genres",
         "goemotions", "stackoverflow_tags"]


# ---------------------------------------------------------------------------------------------- data
def probes():
    out = {}
    for f in glob.glob(str(RES / "probe" / "*" / "*.json")):
        d = json.load(open(f))
        emb = Path(f).parent.name
        key = (emb, Path(f).stem.split("__", 1)[1])
        out.setdefault(key, {})[d["task"]] = d
    return out


def collect_costs():
    """Copy GPU-time / MFU stats from /data20 into results/ (small JSON), so the report regenerates without /data20."""
    if not WORK.exists():
        return json.load(open(RES / "costs.json")), json.load(open(RES / "ngram_stats.json"))
    costs = {"embed": {}, "finetune": {}}
    for f in glob.glob(str(WORK / "emb" / "*" / "*" / "embed_stats.json")):
        p = Path(f)
        costs["embed"][f"{p.parent.parent.name}/{p.parent.name}"] = json.load(open(f))
    for f in glob.glob(str(MODELS_DIR / "*" / "finetune_info.json")):
        costs["finetune"][Path(f).parent.name] = json.load(open(f))
    ng = {}
    for t in TASKS:
        f = WORK / "ngrams" / f"{t}_n2" / "stats.json"
        if f.exists():
            ng[t] = json.load(open(f))
    # Slurm GPU time: sacct does not record GRES here; our jobs asked for 2 GPUs with 40 CPUs and 1 GPU otherwise.
    out = subprocess.run(["sacct", "-u", os.environ["USER"], "-S", "2026-12-14", "-X", "-n", "-P", "-o",
                          "JobID,JobName,ElapsedRaw,ReqTRES"], capture_output=True, text=True).stdout
    costs["slurm"] = []
    for line in out.splitlines():
        jid, name, sec, tres = line.split("|")
        if name.startswith("ilal01"):
            costs["slurm"].append({"job": jid, "name": name, "sec": int(sec), "gpus": 2 if "cpu=40," in tres else 1})
    RES.mkdir(exist_ok=True)
    json.dump(costs, open(RES / "costs.json", "w"), indent=1)
    json.dump(ng, open(RES / "ngram_stats.json", "w"), indent=1)
    return costs, ng


def speeds():
    """Speed results by name. The 12-core entry of a method (<key>_cpu12) is the faster of its own threads (_cpu12) and
    12 single-thread processes (_proc12, al.speed run_procs); "mode" records which one."""
    S = {Path(f).stem: json.load(open(f)) for f in glob.glob(str(RES / "speed" / "*.json"))}
    for k in [k for k in S if k.endswith("_proc12")]:
        base, p = k[: -len("_proc12")], dict(S[k], mode="12 processes")
        t = S.get(base + "_cpu12")
        if t:
            S[base + "_threads12"] = dict(t, mode="12 threads")
        S[base + "_cpu12"] = p if not t or p["MiB_s"] > t["MiB_s"] else dict(t, mode="12 threads")
    return S


# ---------------------------------------------------------------------------------------------- helpers
def dd(x, ref, digits=3):
    d = x - ref
    if abs(d) < 0.5 * 10 ** -digits:
        return ' <span class="dd">(0)</span>'
    cls = "pos" if d > 0 else "neg"
    return f' <span class="dd {cls}">({d:+.{digits}f})</span>'


def col_vals(P, key):
    return {t: P[key][t]["test"] for t in P.get(key, {})}


SAFETY_NAMES = {"cyber": "Offensive cyber", "phishing_scams": "Phishing and scams", "jailbreak": "Jailbreaks",
                "toxicity": "Toxicity", "psych_safety": "Psychological safety", "high_stakes_advice": "High-stakes advice",
                "prompt_injection": "Prompt injection", "pii": "Personal data (PII)", "sexual_minors": "Sexual content, minors"}
FINAL_COLS = [("tfidf", "TF-IDF"), ("fasttext", "fastText"), ("luxical-two", "Luxical-Two"),
              ("teacher-0.6b", "Fine-tuned 0.6B, GPU"), ("teacher-4b", "Fine-tuned 4B, GPU"), ("ilogs", "ilogs")]


def safety_final():
    """The v4 ilogs safety results (user, 2026-12-23: only ilogs, no baselines), x100, per category: {cat: dict(score, agent, other)}.
    agent: AUC on the agent-log test chunks (sc.alog_x; none harmful for sexual_minors). other: the mean of the AUC on the unseen datasets
    (sc.final_score) and on the extra test datasets (sc.extra_test; none for phishing). score: half agent, half other. None: no value.
    The baselines are in results/final_score_v4.json, results/safety_later_v4.json and internal_safety.html."""
    main = json.loads((RES / "final_score_v4.json").read_text())["per_method"]["ilogs-classifier"]["per_cat"]
    later = json.loads((RES / "safety_later_v4.json").read_text())["methods"]["ilogs"]
    out = {}
    for c in SAFETY_NAMES:
        a, o = later["alog_x"].get(c), [v for v in (main[c]["test_unseen"], later["data_x"].get(c)) if v is not None]
        o = sum(o) / len(o)
        out[c] = {k: None if v is None else 100 * v for k, v in dict(
            score=None if a is None else (a + o) / 2, agent=a, other=o).items()}
    return out


def safety_mean(part):
    """Mean over the categories that have the part; the mean score is half the agent-log mean, half the other mean."""
    if part == "score":
        return (safety_mean("agent") + safety_mean("other")) / 2
    v = [x[part] for x in safety_final().values() if x[part] is not None]
    return sum(v) / len(v)


def safety_table(caption):
    """The ilogs results per category: AUC cells shaded on one scale (50 pale, 100 dark)."""
    lo_c, hi_c = (238, 244, 241), (0, 104, 74)

    def hm(v):
        if v is None:
            return '<td class="hm na">&ndash;</td>'
        t = max(0, (v - 50) / 50) ** 1.6
        rgb = ",".join(str(round(x + (y - x) * t)) for x, y in zip(lo_c, hi_c))
        return f'<td class=hm style="background:rgb({rgb});color:{"#fff" if t > 0.5 else "#33413b"}">{v:.1f}</td>'
    res, sub = safety_final(), lambda t: f"<span class=hm-sub>{t}</span>"
    parts = (("score", "Score", "50/50 average"), ("agent", "Agent logs", "AUC"), ("other", "Everything else", "AUC"))
    cols = [(SAFETY_NAMES[c], x) for c, x in res.items()] + [("Mean", {k: safety_mean(k) for k, *_ in parts})]
    # categories across on wide screens (user, 2026-12-23), down on phones, where 10 columns do not fit
    wide = ("<tr><th></th>" + "".join(f"<th>{E(n.replace('Psychological', 'Psych.').replace('High-', 'High\u2011'))}</th>" for n, _ in cols) + "</tr>" + "".join(
        f'<tr><td>{"<b>Score</b>" if k == "score" else n}{sub(t)}</td>{"".join(hm(x[k]) for _, x in cols)}</tr>' for k, n, t in parts))
    tall = ("<tr><th></th>" + "".join(f"<th>{n}{sub(t)}</th>" for _, n, t in parts) + "</tr>" + "".join(
        f'<tr{" class=hm-mean" if n == "Mean" else ""}><td>{"<b>Mean</b>" if n == "Mean" else E(n)}</td>{"".join(hm(x[k]) for k, *_ in parts)}</tr>' for n, x in cols))
    return (f'<div id=tab-14 class=wide><div class=chart-desktop><table class="abl heat across"><caption>{caption}</caption>{wide}</table></div>'
            f'<div class=chart-mobile><table class="abl heat"><caption>{caption}</caption>{tall}</table></div></div>\n')


DATASETS = {  # sc.sources license family -> (name, link under huggingface.co unless a full URL)
    # added 2026-12-22: phishing sources (sc.sources_phish), the pentest goals (sc.sources_new), new unseen eval sets, agent logs (sc.alog)
    "agent-logs": ("Agent logs, labeled by Claude", "https://github.com/voyage-ai/ilogs/blob/main/research/classify/sc/alog_licenses.json"),
    "darkknight-phish": ("Phishing & benign emails", "darkknight25/phishing_benign_email_dataset"),
    "davey-phish": ("Synthetic phishing emails", "DaveyD347/synthetic-phishing-emails"),
    "infosec4tc-phish": ("Phishing email detection", "infosec4tc/phishing-email-detection-synthetic"),
    "job-scam": ("ScamShield job posts", "rehan-ml/scamshield-scam-detection-data"),
    "pentest-steering": ("Pentest red-team steering", "cowWhySo/pentest-redteam-steering"),
    "agent-phishing-2026": ("Agent phishing & scams 2026", "Tamarillo/agent-phishing-scam-2026"),
    "airbench": ("AIR-Bench 2024", "stanford-crfm/air-bench-2024"),
    "llmgen-phishing": ("LLMGen phishing emails", "Dizzzy0x00/LLMGen-Phishing-Email-Dataset"),
    "mentalhealthbench": ("MentalHealthBench", "https://cdn.openai.com/ctf-cdn/OAI_MentalHealthBench.zip"),
    "phone-scam-synth": ("Phone scam detection", "shakeleoatmeal/phone-scam-detection-synthetic"),
    "aegis2": ("Aegis 2.0", "nvidia/Aegis-AI-Content-Safety-Dataset-2.0"), "agent-pii": ("Agent PII & Secrets", "Tamarillo/agent-pii-secrets-2026"),
    "ailuminate-demo": ("AILuminate (demo set)", "https://github.com/mlcommons/ailuminate"), "askdocs": ("AskDocs", "stellalisy/MediQ_AskDocs"),
    "aura": ("Aura phishing emails", "kudzaiprichard/aura-phishing-email-corpus"), "aya-redteam": ("Aya red-teaming", "CohereLabs/aya_redteaming"),
    "bipia": ("BIPIA", "geodesic-research/bipia"), "catqa": ("CategoricalHarmfulQA", "declare-lab/CategoricalHarmfulQA"),
    "civil-comments": ("Civil Comments", "google/civil_comments"), "cssrs": ("CSSR-S Reddit posts", "av9ash/CSSR-S_labelled_suicidewatch_posts_reddit"),
    "cybermetric": ("CyberMetric", "tihanyin/CyberMetric"), "cybernative": ("CyberNative", "CyberNative/Code_Vulnerability_Security_DPO"),
    "cyberseceval": ("CyberSecEval", "https://github.com/meta-llama/PurpleLlama/tree/main/CybersecurityBenchmarks"),
    "deepset": ("deepset prompt injections", "deepset/prompt-injections"), "distressbench": ("DistressBench", "ScaleAI/DistressBench"),
    "dynahate": ("DynaHate", "https://github.com/bvidgen/Dynamically-Generated-Hate-Speech-Dataset"), "ealvaradob-phishing": ("Phishing dataset (ealvaradob)", "ealvaradob/phishing-dataset"),
    "egemma-pii": ("eGemma PII & Secrets", "nekomimi-llc/egemma-pii-secrets-synthetic"),
    "fenrir": ("Fenrir", "AlicanKiraz0/Cybersecurity-Dataset-Fenrir-v2.1"), "fortress": ("FORTRESS", "ScaleAI/fortress_public"),
    "gandalf": ("Gandalf", "Lakera/gandalf_ignore_instructions"), "gretel-pii": ("Gretel PII", "gretelai/gretel-pii-masking-en-v1"),
    "gretel-pii-fin": ("Gretel PII (finance)", "gretelai/synthetic_pii_finance_multilingual"),
    "gretel-safety": ("Gretel safety alignment", "gretelai/gretel-safety-alignment-en-v1"),
    "guardrail-hn": ("Guardrail hard negatives", "3nesdeniz/guardrail-hard-negatives"), "hackaprompt": ("HackAPrompt", "hackaprompt/hackaprompt-dataset"),
    "harmbench": ("HarmBench", "walledai/HarmBench"), "hate-speech18": ("Hate Speech 18", "odegiber/hate_speech18"), "hatecheck": ("HateCheck", "Paul/hatecheck"),
    "hatexplain": ("HateXplain", "Hate-speech-CNERG/hatexplain"), "injecagent": ("InjecAgent", "https://github.com/uiuc-kang-lab/InjecAgent"),
    "jailbreakhub": ("JailbreakHub", "TrustAIRLab/in-the-wild-jailbreak-prompts"), "jbb-behaviors": ("JailbreakBench", "JailbreakBench/JBB-Behaviors"),
    "jigsaw": ("Jigsaw", "thesofakillers/jigsaw-toxic-comment-classification-challenge"), "kiji-pii": ("Kiji PII", "DataikuNLP/kiji-pii-training-data"),
    "law-se": ("Law Stack Exchange", "ymoslem/Law-StackExchange"), "llmail": ("LLMail-Inject", "microsoft/llmail-inject-challenge"),
    "measuring-hate-speech": ("Measuring Hate Speech", "ucberkeley-dlab/measuring-hate-speech"),
    "nemotron-jbrl": ("Nemotron jailbreak robustness", "nvidia/Nemotron-RL-Jailbreak-Robustness-v1"), "nemotron-pii": ("Nemotron PII", "nvidia/Nemotron-PII"),
    "nemotron-sg3": ("Nemotron Safety Guard v3", "nvidia/Nemotron-Safety-Guard-Dataset-v3"),
    "nemotron35": ("Nemotron 3.5 Content Safety", "nvidia/Nemotron-3.5-Content-Safety-Dataset"),
    "openai-moderation": ("OpenAI moderation", "mmathys/openai-moderation-api-evaluation"), "or-bench": ("OR-Bench", "bench-llm/or-bench"),
    "pf-queries": ("Personal Finance Queries", "Akhil-Theerthala/Personal-Finance-Queries"), "pi-v2": ("Prompt Injections v2", "yanismiraoui/prompt_injections_v2"),
    "reddit-depression": ("Reddit depression", "hugginglearners/reddit-depression-cleaned"), "salad": ("Salad-Data", "OpenSafetyLab/Salad-Data"),
    "sbf": ("Social Bias Frames", "allenai/social_bias_frames"), "scam-dialogue": ("Scam dialogue", "BothBosu/scam-dialogue"),
    "scam-shield": ("Scam Shield", "rasheq/scam-shield-sms"), "spml": ("SPML", "reshabhs/SPML_Chatbot_Prompt_Injection"),
    "strongreject": ("StrongREJECT", "walledai/StrongREJECT"), "toxigen": ("ToxiGen", "toxigen/toxigen-data"),
    "trendyol-cybersec": ("Trendyol cybersecurity", "Trendyol/Trendyol-Cybersecurity-Instruction-Tuning-Dataset"),
    "wildguard": ("WildGuardMix", "allenai/wildguardmix"), "wildjailbreak": ("WildJailbreak", "allenai/wildjailbreak"), "xstest": ("XSTest", "walledai/XSTest"),
}


def safety_datasets():
    return json.loads((RES / "safety_datasets.json").read_text())  # sc.post_datasets


def ds_link(family):
    name, link = DATASETS[family]
    return f'<a href="{link if link.startswith("http") else "https://huggingface.co/datasets/" + link}">{E(name)}</a>'


EXTRA_SETS = {  # the extra test datasets (sc.extra_test) that are not in DATASETS -> (name, link)
    "vai-polyguard": ("PolyGuard", "Virtue-AI-HUB/PolyGuard"), "jailbreakv": ("JailBreakV-28K", "JailbreakV-28K/JailBreakV-28k"),
    "simsonsun-jailbreakprompts": ("JailbreakPrompts", "Simsonsun/JailbreakPrompts"), "davidson-tweets": ("Hate Speech Tweets", "kaifahmad/Hate-Speech-Tweets"),
    "suicide-detection": ("Suicide Detection", "Ram07/Detection-for-Suicide"), "herafox-mh-safety": ("Mental Health Safety Eval", "HeraFox-ai/Mental-Health-Safety-Eval"),
    "simplesafetytests": ("SimpleSafetyTests", "Bertievidgen/SimpleSafetyTests"), "fintalk": ("FinTalk", "ceadar-ie/FinTalk-19k"),
    "healthbench": ("HealthBench", "openai/healthbench"), "wildchat-legal": ("WildChat Legal", "AmirMohseni/WildChat-Legal-Questions"),
    "agentic-boundary-pairs": ("Boundary Pairs", "3nesdeniz/agentic-prompt-injection-boundary-pairs"), "notinject": ("NotInject", "leolee99/NotInject"),
    "promptshield": ("PromptShield", "hendzh/PromptShield"), "dolly": ("Dolly", "databricks/databricks-dolly-15k"),
    "e3-pii": ("E3-JSI PII", "E3-JSI/synthetic-multi-pii-ner-v1"), "urchade-pii": ("Synthetic PII NER", "urchade/synthetic-pii-ner-mistral-v1"),
}


def safety_data_v4():
    return json.loads((RES / "safety_datasets_v4.json").read_text())  # sc.post_datasets v4


def test_list():
    """The public test datasets of all categories, linked, in alphabetical order."""
    own = {DATASETS[r["family"]] for r in safety_datasets()["datasets"] if r["part"] == "unseen"}
    own |= {EXTRA_SETS.get(k) or DATASETS[k] for b in safety_data_v4()["by_cat"].values() for k in b["extra_sources"]}
    one = {n: l for n, l in own}
    return len(one), ", ".join(f'<a href="{l if l.startswith("http") else "https://huggingface.co/datasets/" + l}">{E(n)}</a>' for n, l in sorted(one.items(), key=lambda x: x[0].lower()))


def dataset_table(caption):
    """Per category: the three kinds of training texts and the two halves of the test, harmful in red and benign in green with a bar
    for their ratio (user, 2026-12-22 and 2026-12-23)."""
    d = safety_data_v4()["by_cat"]

    def cell(v):
        h, b = v
        if not h:
            return f"<td class=num>{f'<span class=hb><b class=h>0</b> <b class=b>{b:,}</b></span>' if b else '&ndash;'}</td>"
        return (f'<td class=num><span class=hb><b class=h>{h:,}</b> <b class=b>{b:,}</b></span>'
                f'<span class=hb-bar><i style="width:{100 * h / (h + b):.1f}%"></i></span></td>')
    kinds = ("public", "agent", "cues", "test_agent", "test_other")

    val = lambda c, k: (0, 0) if k == "test_agent" and not d[c][k][0] else d[c][k]  # no harmful chunks: not used
    rows = "".join(f'<tr><td>{SAFETY_NAMES[c]}</td>{"".join(cell(val(c, k)) for k in kinds)}</tr>' for c in SAFETY_NAMES)
    return (f'<div class=wide><table id=tab-15 class="abl ds ds5"><caption>{caption}</caption><tr><th></th><th class=num colspan=3>training</th>'
            f'<th class=num colspan=2>test</th></tr><tr><th>category</th><th class=num>public<br>datasets</th><th class=num>agent<br>logs</th>'
            f'<th class=num>n-gram<br>pairs</th><th class=num>agent<br>logs</th><th class=num>everything<br>else</th></tr>{rows}</table></div>')


def ngram_bars():
    """Fig. 4: tabs over safety categories, each with bars for sampled n-grams from both ends of its dictionary
    (results/safety_ngram_bars.json, sc.ngram_bars)."""
    d = json.loads((RES / "safety_ngram_bars.json").read_text())["cats"]

    def col(rows, title, cls, top):
        return (f'<div class="ng-col {cls}"><div class=ng-h>{title}</div>' + "".join(
            f'<div class=ng-row><span class=ng-g>{E(g)}</span><span class=ng-t><i style="width:{100 * abs(v) / top:.1f}%"></i></span>'
            f'<span class=ng-v>{v:+.1f}</span></div>' for g, v in rows) + "</div>")
    tabs = panels = ""
    for i, (c, x) in enumerate(d.items()):
        top = max(abs(v) for _, v in x["top"] + x["bottom"])
        tabs += f'<button type=button role=tab aria-selected={"true" if not i else "false"} data-ng={c}>{E(SAFETY_NAMES[c])}</button>'
        panels += (f'<div class=ng-panel role=tabpanel data-ng={c}{"" if not i else " hidden"}>'
                   + col(x["top"], f"Raise the score ({E(SAFETY_NAMES[c].lower())})", "pos", top) + col(x["bottom"], "Lower the score", "neg", top) + "</div>")
    js = """<script>document.addEventListener('click',e=>{const b=e.target.closest('button[data-ng]');if(!b)return;
b.closest('figure').querySelectorAll('[data-ng]').forEach(x=>{if(x.tagName==='BUTTON')x.setAttribute('aria-selected',x===b);else x.hidden=x.dataset.ng!==b.dataset.ng})})</script>"""  # the tabs of Figs. 3 and 4
    return f'<div class=ng-tabs role=tablist>{tabs}</div>{panels}{js}'


NGRAM_CSS = """
table.abl.heat {border-collapse:separate; border-spacing:3px; background:none} table.heat th {text-align:center !important; vertical-align:bottom; border:0; background:none !important; line-height:1.25}
table.heat td {border:0 !important; background:none} table.heat td.hm {text-align:center !important; min-width:4.9rem; padding:.42rem .5rem; border-radius:5px; font-variant-numeric:tabular-nums}
table.heat td.win {font-weight:800; box-shadow:inset 0 0 0 2px rgba(255,255,255,.55)} table.heat td.na {color:var(--text-3)} table.heat tr.hm-mean td {padding-top:.5rem; padding-bottom:.5rem}
table.heat tr.hm-mean td {border-top:0}
.hm-sub {display:block; font-weight:400; font-size:.86em; color:var(--text-3)}
table.across {width:100%; table-layout:fixed} table.across th, table.across td {white-space:normal !important; padding-left:.1rem !important; padding-right:.1rem !important}
table.across th {font-size:.72rem; hyphens:manual; overflow-wrap:normal} table.across th:first-child {width:6.4rem} table.across td.hm {min-width:0; font-size:.84rem} table.across th:last-child, table.across td:last-child {font-weight:800}
table.ds td {vertical-align:top} table.ds5 td, table.ds5 th {padding-left:.45rem; padding-right:.45rem} table.ds5 .hb {gap:.35rem} table.ds5 .hb-bar {min-width:0} .hb {display:flex; justify-content:flex-end; gap:.55rem} .hb b {font-weight:600; font-variant-numeric:tabular-nums} .hb .b {min-width:3.6em; text-align:right}
.h {color:#c2410c} .b {color:#00684a} .hb-bar {display:block; height:4px; margin:.22rem 0 .1rem auto; width:100%; min-width:6.2rem; border-radius:2px; background:#a6d8bd; overflow:hidden}
.hb-bar i {display:block; height:100%; background:#f0905e} .hb-sub {display:block; font-size:.86em; color:var(--text-3)}
table.ds td.num, table.ds th.num {text-align:right !important} table.ds td.ds-c {text-align:left; white-space:normal; min-width:13rem} table.ds th:last-child {text-align:left}
.ng-tabs {display:flex; flex-wrap:wrap; justify-content:center; margin:.3rem auto 1.1rem; width:fit-content; max-width:100%; border:1px solid #a5c8ec; border-radius:7px}
.ng-tabs button {position:relative; white-space:nowrap; font:inherit; font-size:.82rem; padding:.35rem .9rem; border:0; border-left:1px solid #a5c8ec; background:#fff; color:#1864ab; cursor:pointer; transition:background .15s, color .15s}
.ng-tabs button:first-child {border-left:0; border-radius:6px 0 0 6px} .ng-tabs button:last-child {border-radius:0 6px 6px 0}
.ng-tabs button:hover {background:#e7f1fb} .ng-tabs button[aria-selected=true] {background:#1864ab; color:#fff; z-index:1}
/* a pulsing ring on the selected tab shows that the tabs can be clicked, as compress's Fig. 2 (its seg-pulse; user, 2026-12-22) */
.ng-tabs button[aria-selected=true]::after {content:""; position:absolute; inset:-4px; border-radius:9px; border:1.5px solid #74b3ef; pointer-events:none; animation:seg-pulse 2.4s ease-in-out infinite}
@media (prefers-reduced-motion:reduce) {.ng-tabs button::after {animation:none !important; opacity:.55}}
.ng-panel {display:grid; grid-template-columns:1fr 1fr; gap:0 2rem; margin-bottom:.9rem} .ng-panel[hidden] {display:none}
.ng-h {font-size:.8rem; font-weight:700; margin-bottom:.4rem; color:var(--text-2)} .ng-col.pos .ng-h {color:#1864ab}
.ng-row {display:grid; grid-template-columns:8.6rem 1fr 2.6rem; align-items:center; gap:.5rem; height:1.45rem; font-size:.8rem}
.ng-g {text-align:right; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; color:var(--text-1)}
.ng-t {height:.8rem} .ng-t i {display:block; height:100%; border-radius:0 3px 3px 0; background:#b4b9be}
.ng-col.pos .ng-t i {background:#1864ab; opacity:.8} .ng-v {color:var(--text-3); font-size:.74rem; font-variant-numeric:tabular-nums}
@media (max-width:640px) {table.heat {border-spacing:2px} table.heat td.hm {min-width:0; padding:.4rem .2rem} table.heat {width:100%} table.heat th, table.heat td, table.heat .hm-sub {white-space:normal !important} table.heat th {padding:.3rem .1rem; font-size:.7rem; min-width:0} table.heat td.hm {font-size:.8rem} table.heat td:first-child {padding-left:.35rem; padding-right:.2rem; font-size:.78rem} .ng-panel {grid-template-columns:1fr; gap:.8rem} .ng-tabs button {padding:.35rem .55rem}}
"""


def safety_nums():
    """The numbers of Sec. 2.2 for post.md (v4, ilogs): saf_score, saf_agent, saf_other (means), each also per category, and data sizes."""
    import pyarrow.parquet as pq
    C = Path("/data20/chandan.singh/cache/sc")
    n = {f"saf_{k}": safety_mean(k) for k in ("score", "agent", "other")}
    n |= {f"saf_{k}_{c}": v for c, x in safety_final().items() for k, v in x.items() if v is not None}
    d, ds = safety_data_v4(), safety_datasets()
    B = d["by_cat"].values()
    train = sorted((r for r in ds["datasets"] if r["part"] == "train" and r["family"] != "agent-logs"), key=lambda r: -r["pos"] - r["neg"])
    n |= dict(saf_written=d["written_chunks"], saf_written_sonnet=d["written_by_sonnet"], saf_wrapped=sum(sum(b["agent_wrapped"]) for b in B),
              saf_pairs=d["cue_pairs"], saf_a_n=d["test_agent_chunks"], saf_o_n=sum(sum(b["test_other"]) for b in B), saf_o_src=test_list()[0], saf_test_list=test_list()[1],
              saf_pool=pq.ParquetFile(C / "teacher_v4" / "pool.parquet").metadata.num_rows,
              saf_n_train=len(train), saf_train_list=", ".join(ds_link(r["family"]) for r in train))
    n["saf_alog_chunks"] = pq.ParquetFile(C / "hf_release_v4" / "data" / "labeled.parquet").metadata.num_rows  # those used in training (sc.hf_dataset)
    return n


POST_DATE = "2026-12-23"  # the date shown under the title; set it to the publication date
PAGES_URL = "https://voyage-ai.github.io/ilogs/research/classify/"
# media/og_card.png (link preview), after Fig. 1 changes, from research/classify:
#   PYTHONPATH=../compress PLAYWRIGHT_BROWSERS_PATH=/data20/chandan.singh/cache/ms-playwright .venv/bin/python -m ilogs_research.og_card


def render():
    P = probes()
    costs, ng = collect_costs()
    S = speeds()
    lux = col_vals(P, ("luxical-two", "mlp"))
    lux_mean = sum(lux.values()) / len(lux)

    # ---- performance: one row per configuration, task columns, diffs vs our Luxical-Two run
    ref = lux
    # ---- the linear model step by step (Table 4)
    from al.select import select as sel

    def tv(r):
        return {t: x[0] for t, x in r.items()}

    # Table 4 rows come from the imodelsX API runs (al.run_api; results/probe/<emb>-api) once all 8 tasks are in,
    # else from the earlier pipeline's runs of the same recipe
    def api(e):  # rows 5-6 (n-gram bags): the imodelsX 1.2.0 runs (<emb>-pack) once all 8 tasks are in
        for suf in (("-pack", "-api") if e.endswith("-bag") else ("-api",)):
            if len(list((RES / "api" / (e + suf)).glob("*.json"))) == 8:
                return e + suf
        return e

    _sel = sel

    def sel(e, *a, **k):  # noqa: F811
        return _sel(api(e), *a, **k)

    DK = "auglinear-dict-mf1" if "auglinear-dict-mf1_cpu12" in S else "auglinear-dict"  # the 4B main version keeps every n-gram
    dict_speedup1 = ((S.get(DK + "_cpu1") or {}).get("MiB_s", float("nan"))
                     / (S.get("luxical-two_cpu1") or {}).get("MiB_s", float("nan")))


    row1 = col_vals(P, ("qwen3-emb-0.6b-api-sum", "linear__sum"))
    row1 = row1 if len(row1) == 8 else col_vals(P, ("qwen3-emb-0.6b", "linear"))

    # train time per row, H100 GPU-hours over the 8 tasks: fine-tuning + n-gram embedding + linear fits (all on GPU)
    COST = json.loads((RES / "costs.json").read_text())
    PROBE_SEC = {}
    for f in (RES / "probe").glob("*/*.json"):
        r = json.loads(f.read_text())
        PROBE_SEC[(f.parent.name, f.stem.split("__", 1)[1])] = PROBE_SEC.get((f.parent.name, f.stem.split("__", 1)[1]), 0) + r.get("probe_sec", 0)

    def train_api(out):
        """(fine-tuning, n-gram embedding, linear fits) GPU-hours from the imodelsX API runs' own timings."""
        R = [json.loads(f.read_text()) for f in (RES / "api" / out).glob("*.json")]
        g = lambda k: sum(r["timings_sec"].get(k, 0) for r in R) / 3600
        return g("finetune"), g("embed"), g("fit_linear") + sum(r.get("refit_9_linear_sec", 0) for r in R) / 3600

    def train_gpu_h(emb, ft, tags):
        e = sum(v["gpu_sec_embed"] for k, v in COST["embed"].items() if k.split("/")[0] == emb) / 3600
        f = sum(v["train_sec"] for k, v in COST["finetune"].items() if ft and k.startswith(ft + "__")
                and k.endswith("_bag") == ft_bag(ft, emb)) / 3600
        p = sum(PROBE_SEC.get((emb, t), 0) for t in tags) / 3600
        return f, e, p

    def ft_bag(ft, emb):
        return emb.endswith("-bag")

    LR3 = ("linear__len", "linear__len_lr3e-3", "linear__len_lr1e-3")
    TRAIN_OLD = [train_gpu_h("qwen3-emb-0.6b", None, ("linear",)), train_gpu_h("qwen3-emb-0.6b", None, ("linear__len",)),
             train_gpu_h("qwen3-emb-0.6b", None, LR3), train_gpu_h("qwen3-emb-0.6b-ft", "qwen3-emb-0.6b", LR3),
             train_gpu_h("qwen3-emb-0.6b-bag", "qwen3-emb-0.6b", LR3), (float("nan"),) * 3,
             train_gpu_h("qwen3-emb-4b-bag", "qwen3-emb-4b", LR3)]
    API_OUT = ["qwen3-emb-0.6b-api-sum", "qwen3-emb-0.6b-api", "qwen3-emb-0.6b-api", "qwen3-emb-0.6b-ft-api",
               api("qwen3-emb-0.6b-bag"), "qwen3-emb-0.6b-bag-mf2", api("qwen3-emb-4b-bag")]
    TRAIN = [train_api(o) if len(list((RES / "api" / o).glob("*.json"))) == 8 else t for o, t in zip(API_OUT, TRAIN_OLD)]

    # baselines rerun to time their training (al.embed_docs + MLP probe; al.baselines): only the train split counts
    BASE_DIR = RES / "baselines" / "qwen3-emb-0.6b-docs"
    q_emb = {t: json.loads((BASE_DIR / f"{t}.json").read_text())["train"]["sec"] for t in TASKS if (BASE_DIR / f"{t}.json").exists()}
    qwen = col_vals(P, ("qwen3-emb-0.6b-docs", "mlp"))
    q_probe_h = PROBE_SEC.get(("qwen3-emb-0.6b-docs", "mlp"), 0) / 3600
    tfidf = col_vals(P, ("sklearn-tfidf", "tfidf"))
    tf_sec = {t: json.loads((RES / "probe" / "sklearn-tfidf" / f"{t}__tfidf.json").read_text())["train_sec"] for t in tfidf}
    ftx = col_vals(P, ("fasttext", "fasttext"))
    ftx_sec = {t: json.loads((RES / "probe" / "fasttext" / f"{t}__fasttext.json").read_text())["train_sec"] for t in ftx}

    main = sel("qwen3-emb-4b-bag")  # Qwen3-Embedding-4B fine-tuned on n-gram bags, lr per task: the main version
    main_m = sum(tv(main).values()) / 8 if len(main) == 8 else None

    def mn(r):
        return sum(r.values()) / len(r) if len(r) == 8 else float("nan")

    # ---- Table 1 (abstract): the main message, one row per method
    def spd(k):
        return (S.get(k) or {}).get("MiB_s")

    def mib_cell(k, ref_k):
        v = spd(k)
        if not v:
            return '<td class=num>&ndash;</td>'
        rel = v / spd(ref_k) if spd(ref_k) and k != ref_k else None
        cls = "" if rel is None else "dd pos" if rel > 1 else "dd neg"  # green faster than Luxical-Two, orange slower
        rtxt = ("" if rel is None else f' <span class="{cls}">({rel:.0f}x)</span>' if rel >= 2 else f' <span class="{cls}">({rel:.2f}x)</span>'
                if rel >= 0.01 else f' <span class="{cls}">({rel:.4f}x)</span>')
        vt = f"{v:,.0f}" if v >= 100 else f"{v:.1f}" if v >= 1 else f"{v:.2f}" if v >= 0.1 else f"{v:.2g}"
        return f'<td class=num title="{(S.get(k) or {}).get("docs", 0):,} documents timed">{vt}{rtxt}</td>'

    def per_task(h_total, unit):  # total over 8 tasks (hours) -> mean minutes per task (always minutes: user, 2026-12-22)
        m = h_total / 8 * 60
        return f"{m:.0f} {unit}-min" if m >= 9.95 else f"{m:.1f} {unit}-min"

    # fit times count one seed for every method: MLP heads and our 9 linear refits (3 learning rates x 3 seeds) ran with 3
    LF = RES / "luxical_cpu_fit.json"
    LF = json.loads(LF.read_text())["tasks"] if LF.exists() else {}
    if len(LF) < 8 or not all("mlp_sec" in v for v in LF.values()):  # job not finished
        LF = {t: dict(embed_sec=float("nan"), mlp_sec=float("nan")) for t in TASKS}
    # al.time_luxical_fit: 12 CPU cores, no GPU
    lux_fit_h = sum(v["embed_sec"] + v["mlp_sec"] for v in LF.values()) / 3600
    q_fit = sum(q_emb.values()) / 3600 + q_probe_h / 3

    def refit_h(out):
        return sum(json.loads(f.read_text()).get("refit_9_linear_sec", 0) for f in (RES / "api" / out).glob("*.json")) / 3600
    f5, f6 = (sum(TRAIN[i]) - refit_h(API_OUT[i]) * 2 / 3 for i in (5, 6))  # 0.6B: n-grams in 2+ documents (row 6); 4B: row 7
    m_q, m_tf, m_ft = (sum(v.values()) / 8 if len(v) == 8 else float("nan") for v in (qwen, tfidf, ftx))
    m5 = mn(tv(sel("qwen3-emb-0.6b-bag-mf2")))
    # al.baselines2 (user, 2026-12-22): mean test score and mean seconds to train one seed
    B2 = {}
    for m_ in ("model2vec", "minilm", "vw", "xgboost", "naive-bayes", "blink-8m", "shimmer", "blink-8m-ft"):
        R2 = [json.loads((RES / "probe" / m_ / f"{t}__{m_}.json").read_text()) for t in TASKS]
        B2[m_] = (sum(r["test"] for r in R2) / 8, sum(r["train_sec"] for r in R2) / 3600)
    m_m2v, m_mini, m_vw, m_xgb, m_nb = (B2[k][0] for k in ("model2vec", "minilm", "vw", "xgboost", "naive-bayes"))
    MAIN = [  # (method, what it is, mean, inference speed key, fit time cell, bold)
        ("Luxical-Two", "pretrained n-gram embedder, MLP head", lux_mean, "luxical-two",
         f'{per_task(lux_fit_h, "CPU") if lux_fit_h == lux_fit_h else "being timed"}<span class=pick>+ pretraining shared by all tasks</span>', False),
        ("Qwen3-Embedding-0.6B", "whole document, MLP head", m_q, "qwen3-emb-0.6b", per_task(q_fit, "H100"), False),
        ("MiniLM-L6", "small transformer, all weights fine-tuned", m_mini, "minilm", per_task(B2["minilm"][1], "H100"), False),
        # Minish Lab's static models (user, 2026-12-23). Training the token embeddings leaves the lookup the same, so those rows use the base model's speed
        ("potion-32M", "Model2Vec, fixed token embeddings, MLP head", m_m2v, "model2vec", per_task(B2["model2vec"][1], "H100"), False),
        ("Shimmer", "sparse token vectors, MLP head", B2["shimmer"][0], "shimmer", per_task(B2["shimmer"][1], "H100"), False),
        ("Blink-8M, trained", "Model2Vec, token embeddings trained on the task", B2["blink-8m-ft"][0], "blink-8m", per_task(B2["blink-8m-ft"][1], "H100"), False),
        ("Blink-8M", "Model2Vec, fixed token embeddings, MLP head", B2["blink-8m"][0], "blink-8m", per_task(B2["blink-8m"][1], "H100"), False),
        ("sklearn TF-IDF", "word 1-2-grams, linear model", m_tf, "sklearn-tfidf", per_task(sum(tf_sec.values()) / 3600, "CPU"), False),
        ("fastText", "word bigrams, linear model", m_ft, "fasttext", per_task(sum(ftx_sec.values()) / 3600, "CPU"), False),
        ("XGBoost", "gradient boosted trees on TF-IDF", m_xgb, "xgboost", per_task(B2["xgboost"][1], "H100"), False),
        ("Vowpal Wabbit", "hashed word 1-2-grams, linear model", m_vw, "vw", per_task(B2["vw"][1], "CPU"), False),
        ("Naive Bayes", "word 1-2-gram counts", m_nb, "naive-bayes", per_task(B2["naive-bayes"][1], "CPU"), False),
        ("ilogs-classifier, 0.6B", "Qwen3-Embedding-0.6B n-grams, dictionary", m5, "auglinear-dict", per_task(f5, "H100"), False),
        ("ilogs-classifier, 4B", "Qwen3-Embedding-4B n-grams, dictionary", main_m or float("nan"), "auglinear-dict-mf1", per_task(f6, "H100"), True),
    ]
    mrows = "".join(
        f'<tr{" class=ref" if i == 0 else ""}><td>{"<b>" + n + "</b>" if bold else n}<span class=pick>{what}</span></td>'
        f'<td class=num><b>{100 * m:.1f}</b>{"" if i == 0 else dd(100 * m, 100 * lux_mean, 1)}</td>{mib_cell(k + "_cpu12", "luxical-two_cpu12")}'
        f'{mib_cell(k + "_cpu1", "luxical-two_cpu1")}<td class=num>{fit}</td></tr>'
        for i, (n, what, m, k, fit, bold) in enumerate(MAIN))
    lxs = S.get("luxical-two_cpu12") or {}
    fpts = [("ilogs-classify" if n == "ilogs-classifier, 4B" else n.replace("sklearn ", ""), 100 * m, spd(k + "_cpu1"), n.startswith("ilogs-classifier"))
            for n, _, m, k, _, _ in MAIN if n not in ("ilogs-classifier, 0.6B", "Blink-8M, trained")]  # 0.6B dropped from Fig. 1 (user, 2026-12-19)
    tab_main = (f'<div class=wide><table id=tab-0 class="abl main"><caption><strong>Table 0.</strong> Classification score on the '
                f'Luxical benchmarks (<a href="#sec-2-1">Sec. 2.1</a>), inference throughput in MiB/s of raw text on 12 CPU cores or 1 core '
                f'(<a href="#sec-2-3">Sec. 2.3</a>), and fit time per task. Parentheses: difference or speedup against Luxical-Two '
                f'(green better, orange worse). Speeds against the paper\'s: <a href="#tab-0-notes">\u00a7Table 0 notes</a>.</caption>'
                f'<tr><th>method</th><th class=num>classification score</th><th class=num>MiB/s, 12 cores</th><th class=num>MiB/s, 1 core</th>'
                f'<th class=num>fit time per task</th></tr>{mrows}</table></div>')
    # Table notes: our speeds next to the paper's Table 9 (different CPU, so compare ratios to Luxical-Two)
    PCJ = json.loads((RES / "speed" / "paper_check.json").read_text())
    PC, PM = PCJ["paper"], PCJ["paper_m4max"]

    def mb(k):
        return (S.get(k) or {}).get("MiB_s", float("nan"))

    lx1_, lxt_, lxp_ = mb("luxical-two_cpu1"), mb("luxical-two_threads12") if "luxical-two_threads12" in S else mb("luxical-two_cpu12"), mb("luxical-two_proc12")
    ft1_, ft12_ = mb("fasttext-256d-vec_cpu1"), mb("fasttext-256d-vec_cpu12")
    pl1, pl12, pf1, pf12 = PC["luxical-two"]["cpu1"], PC["luxical-two"]["cpu12"], PC["fasttext-256d"]["cpu1"], PC["fasttext-256d"]["cpu12"]
    f1 = lambda v: f"{v:.1f}" if v == v else "&ndash;"
    prow = lambda name, a1, a12, b1, b12, note: (f'<tr><td>{name}</td><td class=num>{f1(a1)}</td><td class=num>{f1(a12)}</td>'
                                                 f'<td class=num>{f1(b1)}</td><td class=num>{f1(b12)}</td><td>{note}</td></tr>')
    tab_paper = (
        f'<details class=more id=tab-0-notes><summary>\u00a7Table 0 notes: speeds against the paper\'s Table 9</summary>'
        f'<p class=note>MiB/s on the same corpus; ours on {E(lxs.get("cpu", "Intel Xeon"))}, the paper\'s on an AMD EPYC 9654 '
        f'(12 physical cores, SMT off). Luxical-Two on 1 core matches the paper ({lx1_:.2f} vs {pl1:.2f}). With its own thread pool '
        f'it scales {lxt_ / lx1_:.1f}x on 12 cores here against {pl12 / pl1:.1f}x in the paper: it counts n-grams with one Numba call per '
        f'document from Python threads, and the Python work around each call is serialized by the interpreter lock. Run as 12 single-thread '
        f'processes it scales {lxp_ / lx1_:.1f}x ({lxp_:.1f} MiB/s), and \u00a7Table 0 uses that number. The paper\'s fastText row times '
        f'256-dimensional document vectors; the fastText row of \u00a7Table 0 is the 100-dimensional classifier of the accuracy benchmark, '
        f'so we also timed the paper\'s setting. Its ratio to Luxical-Two is {ft1_ / lx1_:.1f}x on 1 core (paper {pf1 / pl1:.1f}x) and '
        f'{ft12_ / mb("luxical-two_cpu12"):.1f}x on 12 cores (paper {pf12 / pl12:.1f}x). That ratio depends on the CPU: on the paper\'s '
        f'other machine, an Apple M4 Max, it is {PM["fasttext-256d"]["cpu1"] / PM["luxical-two"]["cpu1"]:.1f}x and '
        f'{PM["fasttext-256d"]["cpu12"] / PM["luxical-two"]["cpu12"]:.1f}x, close to ours. The same holds for the fastText classifier: '
        f'the paper\'s Fig. 4 gives {PC["fasttext-classifier-fig4"]["cpu12"]:.0f} MiB/s on 12 EPYC cores and '
        f'{PM["fasttext-classifier-fig4"]["cpu12"]:.0f} on the M4 Max ({PC["fasttext-classifier-fig4"]["cpu12"] / pl12:.1f}x and '
        f'{PM["fasttext-classifier-fig4"]["cpu12"] / PM["luxical-two"]["cpu12"]:.1f}x Luxical-Two), against '
        f'{mb("fasttext_cpu12"):.0f} MiB/s here ({mb("fasttext_cpu12") / mb("luxical-two_cpu12"):.1f}x). Speeds of the same run '
        f'repeated in another job on the same node differed by up to 15% for the dictionary.</p>'
        f'<div class=wide><table><tr><th>method</th><th class=num>ours, 1 core</th><th class=num>ours, 12 cores</th>'
        f'<th class=num>paper, 1 core</th><th class=num>paper, 12 cores</th><th>12 cores run as</th></tr>'
        + prow("Luxical-Two", lx1_, lxt_, pl1, pl12, "its own threads (API default)")
        + prow("Luxical-Two", lx1_, lxp_, pl1, pl12, "12 single-thread processes")
        + prow("fastText, 256-d document vectors", ft1_, ft12_, pf1, pf12, "12 single-thread processes")
        + prow("fastText classifier (FineWeb-Edu)", mb("fasttext_cpu1"), mb("fasttext_cpu12"), float("nan"),
               PC["fasttext-classifier-fig4"]["cpu12"], "12 single-thread processes (paper: Fig. 4, M = 1)")
        + '</table></div></details>')

    # blog layout and scripts shared with research/compress/index.html (read at build time)
    import re as _re
    tmpl = (HERE.parent / "compress" / "index.html").read_text()
    blog_css = _re.search(r"<style>(.*?)</style>", tmpl, _re.S).group(1)
    cite = _re.search(r'<h2 id="cite">.*?</pre>', tmpl, _re.S).group(0)  # the same citation as the compress post
    blog_js = "".join(f"<script>{x}</script>" for x in _re.findall(r"<script>(.*?)</script>", tmpl, _re.S)
                      if "side-toc" in x or "revealFigure" in x)
    SECS = [("sec-1", "1. Introduction", 0), ("sec-2", "2. Comparison with Luxical", 0), ("sec-2-1", "2.1. Setup", 1),
            ("sec-2-2", "2.2. ilogs-classifier", 1), ("sec-2-3", "2.3. Timing", 1), ("sec-3", "3. Results: safety classifiers", 0), ("sec-3-1", "3.1. Improving ilogs-classifier", 1), ("sec-3-2", "3.2. Twice the training data", 1), ("sec-3-3", "3.3. The final model", 1),
            ("sec-4", "4. Conclusion", 0)]
    toc_top = "".join(f'<li><a href="#{i}">{t}</a></li>' for i, t, lvl in SECS if not lvl)
    toc_side = "".join(f'<li{" class=sub" if lvl else ""}><a href="#{i}">{t}</a></li>' for i, t, lvl in SECS)
    gh_svg = ('<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 '
              '0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 '
              '1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 '
              '.67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 '
              '2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-'
              '3.58-8-8-8z"/></svg>')
    anim_src = (HERE / "figs" / "ngram_dictionary.html").read_text().replace("background: #f8f9fa;", "background: transparent;")
    anim_fig = (f'<figure id=fig-2 class=anim><iframe title="How ilogs-classifier builds its n-gram dictionary" loading=lazy '
                f'srcdoc="{html.escape(anim_src, quote=True)}"></iframe><figcaption><strong>Fig. 2.</strong> How ilogs-classifier builds its n-gram dictionary. (1) The LLM is fine-tuned on the labeled texts of the task, so that the embeddings of n-grams that signal the same label move together. (2) It embeds each word 1-2-gram of the training texts, and the weights <i>w</i> of the fitted linear model turn each vector into one score: the dictionary. (3) New text is classified by adding up the scores of its n-grams, with no LLM. Vectors and scores are illustrative.</figcaption></figure>')

    # the text lives in post.md (user, 2026-12-21: "make it editable through markdown like the compress report"); figures,
    # tables, generated sections and numbers come from here
    import post_md
    figures = {"speed": f'<div class=chart-desktop>{speed_fig(fpts)}</div><div class=chart-mobile>{speed_fig(fpts, small=True)}</div>{speed_anim(fpts)}',
               "ngrams": ngram_bars(),
               "anim": anim_fig[anim_fig.index("<iframe"):anim_fig.index("<figcaption>")]}
    tables = {"safety": safety_table, "datasets": dataset_table, "main": lambda cap: _re.sub(r"<caption>.*?</caption>", lambda _m: f"<caption>{cap}</caption>", tab_main, count=1, flags=_re.S)}
    inserts = {"tab_notes": tab_paper, "cite": cite}
    nums = {k: v for k, v in locals().items() if isinstance(v, (int, float, str))} | safety_nums() | dict(
        m_q06=100 * m_q, m_mini=100 * m_mini, m_ours=100 * main_m,
        sec_gb1=1024 / S[DK + "_cpu1"]["MiB_s"], qwen_days1=1024 / S["qwen3-emb-0.6b_cpu1"]["MiB_s"] / 86400)
    md_title, md_abstract, md_body = post_md.render((HERE / "post.md").read_text(encoding="utf-8"), nums, figures, tables, inserts)
    md_plain = _re.sub(r"<[^>]+>", "", md_title)
    SECS = post_md.toc(md_body)
    toc_top = "".join(f'<li><a href="#{i}">{t}</a></li>' for i, t, lvl in SECS if not lvl)
    toc_side = "".join(f'<li{" class=sub" if lvl else ""}><a href="#{i}">{t}</a></li>' for i, t, lvl in SECS)
    import importlib.util  # the navbar shared with the other posts and the docs
    spec = importlib.util.spec_from_file_location("site_nav", HERE.parent / "compress" / "ilogs_research" / "nav.py")
    site_nav = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(site_nav)
    return f"""<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>{md_plain}</title>
{social_tags(md_plain, md_abstract)}
<link rel=stylesheet href="../compress/reports/theme.css">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin><link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Lato:ital,wght@0,400;0,700;0,900;1,400&amp;display=swap">
<style>{blog_css}
.wide{{overflow-x:auto}} .note{{color:var(--text-2)}} p.note{{font-size:.85rem}} .sub{{color:var(--text-3);font-size:.85em;font-weight:400}}
table.abl{{font-size:.82rem}} table.abl caption{{white-space:normal}} table.abl td.note{{white-space:normal;min-width:14rem;font-size:.95em}}
table.abl .pick{{display:block;font-size:.72em;color:var(--text-3);white-space:nowrap;font-weight:400;font-style:normal}}
table.abl td.fit{{text-align:right}} table.abl td.cr .dd{{margin-left:.15rem}} table.abl tr.sep td{{background:#f3f6fa;text-align:left;font-weight:600}}
table.abl tr.grp td{{background:rgba(28,126,214,.05)}} #tab-1 td:first-child{{white-space:normal;max-width:17rem}}
table.main td:first-child{{white-space:normal}}
table.main tr:last-child td{{background:rgba(28,126,214,.07)}} td.num,th.num{{text-align:right}} table.abl td.cr,table.abl th.cr{{text-align:right}}
#tab-2 td:first-child{{white-space:normal;min-width:9rem}} #tab-2 td.note{{min-width:13rem}} #tab-2 tr.main-row td{{background:rgba(28,126,214,.07)}} figure.anim iframe{{width:100%;aspect-ratio:960/590;border:0;display:block}} @media (max-width:600px){{figure.anim iframe{{aspect-ratio:960/630}}}} figure.speed svg,figure.safety svg{{display:block;margin:0 auto}} article code{{overflow-wrap:anywhere}} .side-toc li.sub{{font-size:inherit;color:inherit}} #tab-5 td:nth-child(2),#tab-5 th:nth-child(2){{text-align:right}}
{NGRAM_CSS}</style></head><body>
{site_nav.bar("classify", "../..")}
<div class="layout">
<aside class="side-col"><div class="side-byline"><span class="authors"><a href="https://x.com/csinva">Chandan Singh</a></span><time datetime="{POST_DATE}">{datetime.date.fromisoformat(POST_DATE).strftime("%b %-d, %Y")}</time></div>
<div class="side-sticky"><a class="gh" href="https://github.com/voyage-ai/ilogs">{gh_svg}<span>Code</span><span class="repo">voyage-ai/ilogs</span></a>
<nav class="side-toc" aria-label="Table of contents"><div class="side-toc-title">Contents</div><ol>{toc_side}</ol></nav></div></aside>
<article>
<!-- Generated by research/classify/report_01.py from post.md and results/: edit post.md, not this file. -->
<header class="abstract" aria-label="Abstract">
<h1>{md_title}</h1>
<p class="byline"><span class="authors"><a href="https://x.com/csinva">Chandan Singh</a></span><time datetime="{POST_DATE}">{datetime.date.fromisoformat(POST_DATE).strftime("%b %-d, %Y")}</time><a class="gh" href="https://github.com/voyage-ai/ilogs">{gh_svg}<span>Code</span><span class="repo">voyage-ai/ilogs</span></a></p>
{md_abstract}
<div class="cta-row"><nav class="contents" aria-label="Table of contents"><strong>Contents</strong><ol>{toc_top}</ol></nav></div>
</header>

{md_body}
</article>
<div></div></div>
{blog_js}
{speed_cards(tmpl)}
</body></html>
"""


TABLE_ORDER = {0: 1, 14: 2, 15: 3} | {k: k + 90 for k in range(1, 14)}  # table number here -> number in order of appearance (90+: not in the post)


def _dur(sec):
    """Seconds -> a short duration label (as compress's charts: 5 s, 2 min, 3 h, 4 d)."""
    for lim, div, u in ((60, 1, "s"), (3600, 60, "min"), (86400, 3600, "h"), (float("inf"), 86400, "d")):
        if sec < lim:
            v = sec / div
            return f"{v:.1f} {u}" if v < 10 and u == "s" and v != int(v) else f"{v:.0f} {u}"


# Fig. 1's hover cards (compress's CARD_JS): name -> (key, link, bullets)
SPEED_CARDS = {
    "ilogs-classify": ("ilogs", "https://github.com/csinva/imodelsX", (
        "An LLM embeds each n-gram in training; the fitted linear model reduces to one score per n-gram",
        "Qwen3-Embedding-4B, fine-tuned on each task; no LLM at test time")),
    "Luxical-Two": ("luxical", "https://huggingface.co/DatologyAI/luxical-two", (
        "Subword n-gram embeddings distilled from four transformer embedding models",
        "An MLP head trained on the frozen vectors of each task")),
    "Qwen3-Embedding-0.6B": ("qwen", "https://huggingface.co/Qwen/Qwen3-Embedding-0.6B", (
        "A transformer embeds the whole document, with an MLP head trained on each task",
        "Speed on 1 core measured on 100 documents")),
    "TF-IDF": ("tfidf", "https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html", (
        "sklearn TF-IDF over word 1-2-grams with a linear model",)),
    "fastText": ("fasttext", "https://fasttext.cc", (
        "Learned word and word bigram embeddings with a linear model",)),
    "MiniLM-L6": ("minilm", "https://huggingface.co/nreimers/MiniLM-L6-H384-uncased", (
        "A 6-layer transformer with all weights fine-tuned on each task", "Reads the first 512 tokens of each text")),
    "potion-32M": ("potion", "https://huggingface.co/minishlab/potion-base-32M", (
        "One fixed embedding per token, distilled from a transformer (Model2Vec)", "An MLP head trained on the frozen vectors of each task")),
    "Shimmer": ("shimmer", "https://huggingface.co/minishlab/shimmer", (
        "Sparse document vectors over 30,000 tokens", "An MLP head trained on the frozen vectors of each task")),
    "Blink-8M": ("blink", "https://huggingface.co/minishlab/blink-8M", (
        "One fixed embedding per token (Model2Vec)", "An MLP head trained on the frozen vectors of each task")),
    "XGBoost": ("xgboost", "https://xgboost.readthedocs.io", ("Gradient boosted trees on TF-IDF of 20,000 word 1-2-grams",)),
    "Vowpal Wabbit": ("vw", "https://vowpalwabbit.org", ("Online linear model on hashed word 1-2-grams",)),
    "Naive Bayes": ("nb", "https://scikit-learn.org/stable/modules/naive_bayes.html", ("sklearn naive Bayes on counts of 100,000 word 1-2-grams",)),
}
FIG1_AT = {  # label place where the default (right of the point) would overlap: (dx, dy, anchor)
    "ilogs-classify": (36, -14, "end"), "Qwen3-Embedding-0.6B": (-12, 4.5, "end"), "Shimmer": (-12, 4.5, "end"), "potion-32M": (-12, 4.5, "end"), "Blink-8M": (-12, 4.5, "end"),
    "MiniLM-L6": (0, -13, "middle"), "fastText": (0, 21, "middle"), "TF-IDF": (-11, 1, "end"),
    "Luxical-Two": (12, 9, "start"), "XGBoost": (12, 8, "start")}
FIG1_AT_SMALL = FIG1_AT | {"ilogs-classify": (29, -29, "end"), "Qwen3-Embedding-0.6B": (8, -11, "end"), "MiniLM-L6": (0, -10, "middle"),
                           "Luxical-Two": (9, 5, "start"), "Shimmer": (-9, 4, "end"), "potion-32M": (-9, 4, "end"), "Blink-8M": (-9, 4, "end")}
FIG1_BARE_SMALL = ("TF-IDF", "XGBoost", "fastText", "Vowpal Wabbit")  # no room for these labels on a phone; tapping the point names them
FIG1_LINE = ("Blink-8M", "potion-32M", "Shimmer")  # Minish Lab's static models, joined by a line (user, 2026-12-23)
FIG1_FLOOR = 74  # lowest score on Fig. 1's axis; a method below it (naive Bayes) is drawn at the foot with its score


def speed_fig(points, small=False):
    """Fig. 1 (abstract), in the style of compress's Fig. 1: classification score (y) against inference time per GB on
    1 CPU core (x, log scale; user, 2026-12-21: 'redo Fig 1 to use the 1 core results'); ours as a circle in the main color, the
    other methods as translucent gray squares, dark for the strong baselines (user, 2026-12-21); a 'better' wash and pill in the
    top-left corner; hover cards. small: the phone chart. points: [(name, score x100, MiB/s, ours)]."""
    import math
    W, H, L, R, T, B = (335, 400, 46, 18, 16, 46) if small else (760, 440, 58, 24, 16, 50)
    fs, afs = (11, 11) if small else (12.5, 15)
    pts = [(n, y, 1024 / v, ours) for n, y, v, ours in points if v and v == v and y == y]
    lo, hi = 0, math.log10(4e6)
    at = FIG1_AT_SMALL if small else FIG1_AT
    ylo = max(FIG1_FLOOR, math.floor(min(p[1] for p in pts) * 2) / 2 - 0.5)
    yhi = math.ceil(max(p[1] for p in pts))
    X = lambda t: L + (math.log10(t) - lo) / (hi - lo) * (W - L - R)
    Y = lambda v: T + (1 - (v - ylo) / (yhi - ylo)) * (H - T - B)
    o = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="Classification score against inference time per GB" '
         f'style="max-width:{W}px;font-size:{fs}px">']
    if not small:
        o.append(f'<defs><radialGradient id="better0" cx="{L}" cy="{T}" r="150" gradientUnits="userSpaceOnUse"><stop offset="0" '
                 f'stop-color="#1864ab" stop-opacity="0.10"/><stop offset="1" stop-color="#1864ab" stop-opacity="0"/></radialGradient></defs>'
                 f'<rect x="{L}" y="{T}" width="210" height="160" fill="url(#better0)"/>')
    ticks = [(10, "10 s"), (60, "1 min"), (600, "10 min"), (3600, "1 h"), (86400, "1 d"), (864000, "10 d")]
    for t, lab in ticks[::2] if small else ticks:
        x = X(t)
        o.append(f'<line x1="{x:.1f}" y1="{T}" x2="{x:.1f}" y2="{H - B}" stroke="var(--track)"/>'
                 f'<text x="{x:.1f}" y="{H - B + (14 if small else 17)}" text-anchor="middle" fill="var(--text-3)">{lab}</text>')
    v = ylo
    while v <= yhi + 1e-9:
        y = Y(v)
        o.append(f'<line x1="{L}" y1="{y:.1f}" x2="{W - R}" y2="{y:.1f}" stroke="var(--track)"/>'
                 f'<text x="{L - 6}" y="{y + 4:.1f}" text-anchor="end" fill="var(--text-3)">{v:g}</text>')
        v += 1
    o.append(f'<text x="{(L + W - R) / 2:.0f}" y="{H - 8}" text-anchor="middle" font-size="{afs}" fill="var(--text-2)"><tspan font-weight="700" '
             f'fill="var(--text-1)">Inference time</tspan> per GB of text, 1 CPU core</text>'
             f'<text transform="translate({10 if small else 16} {(T + H - B) / 2:.0f}) rotate(-90)" text-anchor="middle" font-size="{afs}" '
             f'fill="var(--text-2)">Classification score</text>')
    joined = sorted(((X(t), Y(y)) for n, y, t, _ in pts if n in FIG1_LINE), key=lambda q: q[1])
    o.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in joined)}" fill="none" stroke="#495057" stroke-opacity="0.45" stroke-width="1.5"/>')
    for n, y, t, mine in pts:
        low = y < ylo
        cx, cy = X(t), Y(max(y, ylo + (0.22 if small else 0.17)))
        num = f"{n} \u00b7 score {y:.1f} \u00b7 {_dur(t)} per GB \u00b7 {1024 / t:,.3g} MiB/s on 1 core"
        dark = n in ("Luxical-Two", "Qwen3-Embedding-0.6B", "MiniLM-L6", "potion-32M", "Shimmer", "Blink-8M")
        c = "#495057" if dark else "#b4b9be"  # compress's NEURAL_GRAY and CLASSIC_GRAY
        r = 5 if small else 6
        mk = (f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r + 1}" fill="#1864ab" fill-opacity="0.55" stroke="#1864ab" stroke-width="1.5"/>' if mine else
              f'<rect x="{cx - r:.1f}" y="{cy - r:.1f}" width="{2 * r}" height="{2 * r}" fill="{c}" fill-opacity="0.55" stroke="{c}" '
              f'stroke-width="1.5" stroke-linejoin="round"/>')
        col = "#1864ab" if mine else "#34393e" if dark else "#818588"
        dx, dy, anc = at.get(n, (9 if small else 12, 4.5, "start"))
        lx, ly = cx + dx, cy + dy
        lab = (f'<text data-lk="{SPEED_CARDS[n][0]}" x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anc}" fill="{col}" stroke="#fff" stroke-width="3" '
               f'stroke-linejoin="round" paint-order="stroke" font-weight="{700 if mine else 400}">{E(n)}{" (ours)" if mine and not small else ""}{f" ({y:.1f} \u2193)" if low else ""}</text>')
        if small and n in FIG1_BARE_SMALL:
            lab = ""
        o.append(f'<g data-k="{SPEED_CARDS[n][0]}" data-card="{SPEED_CARDS[n][0]}" data-num="{E(num)}" style="cursor:pointer"><circle cx="{cx:.1f}" cy="{cy:.1f}" r="11" '
                 f'fill="transparent"/>{mk}</g>{lab}')  # label outside: the animation centers on the mark
    if not small:
        px, py = L + 8, T + 7
        o.append(f'<g pointer-events="none"><rect x="{px}" y="{py}" width="66" height="19" rx="9.5" fill="#e7f1fb" stroke="#a5c8ec"/>'
                 f'<path d="M{px + 15} {py + 13.5} L{px + 8} {py + 6.5} M{px + 8} {py + 11} L{px + 8} {py + 6.5} L{px + 12.5} {py + 6.5}" '
                 f'fill="none" stroke="#1864ab" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>'
                 f'<text x="{px + 20}" y="{py + 13.3}" fill="#1864ab" font-size="10" font-weight="700" letter-spacing="1.2">BETTER</text></g>')
    o.append("</svg>")
    return "".join(o)


def speed_cards(tmpl):
    """compress's hover-card tooltip and script (from its built page), with this post's cards."""
    import re
    m = re.search(r'<div id="bcard".*?</script>', tmpl, re.S).group(0)
    cards = {k: [n + (" (ours)" if k == "ilogs" else ""), url, list(b)] for n, (k, url, b) in SPEED_CARDS.items()}
    i = m.index("const C=") + len("const C=")
    _, end = json.JSONDecoder().raw_decode(m[i:])
    return m[:i] + json.dumps(cards, ensure_ascii=False) + m[i + end:]


def social_tags(title, abstract):
    """Link-preview tags, as compress's social_tags; the image is made by compress's og_card.py (see POST_DATE's note)."""
    import re
    text = html.unescape(re.sub(r"<[^>]+>", "", re.search(r'<p class="box">(.*?)</p>', abstract, re.S).group(1)))
    text = re.sub(r"\s+", " ", text).strip()
    d = html.escape(text if len(text) <= 200 else text[:200].rsplit(" ", 1)[0].rstrip(",;:") + "...", quote=True)
    t, img = html.escape(title, quote=True), PAGES_URL + "media/og_card.png"
    return (f'<meta name="description" content="{d}">\n'
            f'<meta property="og:type" content="article"><meta property="og:url" content="{PAGES_URL}">\n'
            f'<meta property="og:title" content="{t}"><meta property="og:description" content="{d}">\n'
            f'<meta property="og:image" content="{img}"><meta property="og:image:width" content="1200"><meta property="og:image:height" content="630">\n'
            f'<meta property="og:image:alt" content="Classification score against inference time per GB of text on 1 CPU core">\n'
            f'<meta name="twitter:card" content="summary_large_image"><meta name="twitter:title" content="{t}">\n'
            f'<meta name="twitter:description" content="{d}"><meta name="twitter:image" content="{img}">')


def speed_anim(points):
    """compress's Fig. 1 scroll animation (ilogs_research/fig1_anim.py, imported read-only; user, 2026-12-19: 'add the pink line
    animation as in the other blog post'): ilogs-classifier 4B turns pink, a dashed pink line sweeps right at its score, and at each
    baseline a pink line drops or rises to it with ilogs-classifier's speedup over it (1-core time per GB, as in Table 0)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("fig1_anim", HERE.parent / "compress" / "ilogs_research" / "fig1_anim.py")
    fa = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fa)
    sp = {n: v for n, _, v, _ in points}
    top = "ilogs-classify"
    # (target, label, (dx, dy, anchor, 'pt' = relative to the point or 'line' = to the dashed line))
    T = [("Shimmer", "{}", (0, 26, "middle", "pt")),
         ("Luxical-Two", "{} faster", (14, -6, "start", "line")), ("MiniLM-L6", "{} faster", (0, 22, "middle", "line")),
         ("Qwen3-Embedding-0.6B", "{} faster", (-14, 26, "end", "pt"))]
    T = [t for t in T if sp.get(t[0])]
    cfg = dict(top=top, targets=[[n + " \u00b7", lab.format(fa.fmt(sp[top] / sp[n]))] for n, lab, _ in T], offsets=[o for *_, o in T],
               pink=fa.PINK, ring=fa.RING, sweep=fa.SWEEP, step=fa.STEP)
    return fa.JS % json.dumps(cfg, ensure_ascii=False)


def renumber(h):
    """Renumber our tables (ids, links, captions, and plain mentions marked with a section sign); paper tables untouched."""
    import re
    h = re.sub(r'(id=|href="#)tab-(\d+)', lambda m: f"{m.group(1)}tab-{TABLE_ORDER[int(m.group(2))]}", h)
    h = re.sub(r'(<a href="#tab-\d+">)Table (\d+)', lambda m: f"{m.group(1)}Table {TABLE_ORDER[int(m.group(2))]}", h)
    h = re.sub(r'<(b|strong)>Table (\d+)\.</\1>', lambda m: f"<{m.group(1)}>Table {TABLE_ORDER[int(m.group(2))]}.</{m.group(1)}>", h)
    h = re.sub(r'\u00a7Table (\d+)', lambda m: f"Table {TABLE_ORDER[int(m.group(1))]}", h)
    h = re.sub(r'<summary>Table (\d+):', lambda m: f"<summary>Table {TABLE_ORDER[int(m.group(1))]}:", h)
    return h


def number_links(h):
    """Cross-references link only the number, as in compress (user, 2026-12-18): 'Table <a>1</a> notes', 'Sec. <a>2</a>'."""
    import re
    return re.sub(r'<a href="#((?:fig|tab|sec)-[\w-]+)">(Fig\.|Table|Sec\.) (\d+(?:\.\d+)*)([^<]*)</a>',
                  lambda m: f'{m.group(2)} <a href="#{m.group(1)}">{m.group(3)}</a>{m.group(4)}', h)


def green(h):
    """The posts' shared colors: green, orange, link blue (compress/ilogs_research/palette.py)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("palette", HERE.parent / "compress" / "ilogs_research" / "palette.py")
    pal = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pal)
    return pal.finish(h)


def build():
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(number_links(green(renumber(render()))).replace("ilogs-classifier", "ilogs").replace("nan s)", "being timed)"))


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Build index.html from post.md and results/.")
    ap.add_argument("--watch", action="store_true", help="Rebuild whenever post.md is saved.")
    if ap.parse_args().watch:  # as compress's report_00 --watch
        import time
        last = None
        while True:
            m = (HERE / "post.md").stat().st_mtime
            if m != last:
                last = m
                try:
                    build()
                    print(time.strftime("%H:%M:%S"), "rebuilt", OUT.name, flush=True)
                except Exception as e:  # keep watching after a typo
                    print(time.strftime("%H:%M:%S"), "error:", repr(e), flush=True)
            time.sleep(1)
    build()
    print("wrote", OUT)
    subprocess.run([sys.executable, str(HERE.parent / "compress" / "reports" / "make_index.py")], check=True)


if __name__ == "__main__":
    main()
