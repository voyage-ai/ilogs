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
TNAME = {"fineweb_edu": "Binarized FineWeb-Edu", "amazon_products": "Amazon Products", "arxiv_subject": "arXiv Subject",
         "language_id": "Language ID", "programming_language_id": "Prog. Language ID", "book_genres": "Book Genres",
         "goemotions": "GoEmotions", "stackoverflow_tags": "StackOverflow Tags"}
TSHORT = {"fineweb_edu": "FW-Edu", "amazon_products": "Amazon", "arxiv_subject": "arXiv", "language_id": "Lang ID",
          "programming_language_id": "Prog Lang", "book_genres": "Books", "goemotions": "GoEmo", "stackoverflow_tags": "SO Tags"}
TMETA = {"fineweb_edu": (2, "binary", "Gini", "373,939 / 46,742 / 46,743"),
         "amazon_products": (9, "multiclass", "Macro-F1", "359,916 / 44,990 / 44,990"),
         "arxiv_subject": (40, "multiclass", "Macro-F1", "400,000 / 50,000 / 50,000"),
         "language_id": (10, "multiclass", "Macro-F1", "401,049 / 49,391 / 49,556"),
         "programming_language_id": (10, "multiclass", "Macro-F1", "400,049 / 49,156 / 50,781"),
         "book_genres": (16, "multilabel", "Micro-F1", "5,394 / 1,767 / 1,809"),
         "goemotions": (18, "multilabel", "Micro-F1", "29,367 / 6,276 / 6,283"),
         "stackoverflow_tags": (100, "multilabel", "Micro-F1", "400,000 / 50,000 / 50,000")}
PAPER = {  # Luxical 2.0 (arXiv 2612.17639) Table 2, test
    "Luxical-Two": [0.910, 0.689, 0.729, 0.988, 0.974, 0.671, 0.486, 0.696],
    "sklearn TF-IDF": [0.867, 0.704, 0.754, 0.982, 0.967, 0.633, 0.530, 0.654],
    "fastText": [0.867, 0.748, 0.740, 0.954, 0.977, 0.641, 0.516, 0.646],
    "Qwen3-Emb-0.6B": [0.913, 0.683, 0.764, 0.986, 0.974, 0.680, 0.525, 0.723],
}
MODELS = [("voyage-4-nano", "voyage-4-nano", "https://huggingface.co/voyageai/voyage-4-nano"),
          ("qwen3-emb-0.6b", "Qwen3-Emb-0.6B", "https://huggingface.co/Qwen/Qwen3-Embedding-0.6B")]
H100_NODE_GPUS = 8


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


def mean_cell(vals, n_all=8):
    if not vals:
        return "&ndash;", None
    m = sum(vals.values()) / len(vals)
    star = "" if len(vals) == n_all else f"<sup>{len(vals)}</sup>"
    return f"{m:.3f}{star}", m


def table_scores(P, cols, ref_key, cap, tid):
    """cols: list of (label, dict task->score or None, is_ref, link). Diffs vs ref column (our Luxical-Two)."""
    ref = col_vals(P, ref_key)
    head = "".join(f"<th>{lab}</th>" for lab, _, _ in cols)
    rows = []
    for t in TASKS:
        cells = []
        for lab, vals, is_ref in cols:
            if t not in vals:
                cells.append("<td>&ndash;</td>")
                continue
            v = vals[t]
            cls = ' class=rc' if is_ref else ""
            cells.append(f"<td{cls}>{v:.3f}{'' if is_ref or t not in ref else dd(v, ref[t])}</td>")
        rows.append(f"<tr><td>{TNAME[t]} <span class=note>({TMETA[t][2]})</span></td>{''.join(cells)}</tr>")
    mcells = []
    rm = sum(ref.values()) / len(ref) if len(ref) == 8 else None
    for lab, vals, is_ref in cols:
        txt, m = mean_cell(vals)
        # mean diffs only over the tasks both columns have
        common = [t for t in vals if t in ref]
        diff = "" if is_ref or not common else dd(sum(vals[t] for t in common) / len(common),
                                                   sum(ref[t] for t in common) / len(common))
        mcells.append(f"<td{' class=rc' if is_ref else ''}><b>{txt}</b>{diff}</td>")
    rows.append(f"<tr class=mean><td><b>Mean (classification score)</b></td>{''.join(mcells)}</tr>")
    return (f'<div class=wide><table id={tid}><caption>{cap}</caption><tr><th>task (metric)</th>{head}</tr>'
            f'{"".join(rows)}</table></div>')


# ---------------------------------------------------------------------------------------------- render
# ---------------------------------------------------------------------------------------------- Sec. 3: the final safety model
# (its development rounds: safety_dev.py -> internal_safety.html)
SAFETY_NAMES = {"cyber": "Offensive cyber", "phishing_scams": "Phishing and scams", "jailbreak": "Jailbreaks",
                "toxicity": "Toxicity", "psych_safety": "Psychological safety", "high_stakes_advice": "High-stakes advice",
                "prompt_injection": "Prompt injection", "pii": "Personal data (PII)", "sexual_minors": "Sexual content, minors"}
FINAL_COLS = [("tfidf", "TF-IDF"), ("fasttext", "fastText"), ("luxical-two", "Luxical-Two"),
              ("teacher-0.6b", "Fine-tuned 0.6B, GPU"), ("teacher-4b", "Fine-tuned 4B, GPU"), ("ilogs", "ilogs")]
SAFETY_CPU = ("tfidf", "fasttext", "luxical-two", "ilogs")  # the methods with a measured CPU speed


def safety_final():
    """The final safety results, from sc.pick_per_cat and sc.base_pick (AUC on the test half of the eval rows) and one speed
    benchmark job (results/safety_final_bench, sc.augx_bench): cats, auc(k, part, cat=None) x100, mib_s(k, cat=None)."""
    fin, bp, v3 = (json.loads((RES / f).read_text()) for f in
                   ("safety_final_pick.json", "safety_final_base_pick.json", "safety_v3_base_pick.json"))
    per = {k: bp[k]["per_cat"] for k in ("tfidf", "fasttext", "luxical-two", "teacher-0.6b")}
    per |= {"teacher-4b": v3["teacher-4b"]["per_cat_all"]["0"], "ilogs": fin["per_cat"]}
    B = {c: json.loads((RES / "safety_final_bench" / f"{c}.json").read_text()) for c in SAFETY_NAMES}
    cats = list(SAFETY_NAMES)

    def auc(k, part="test_unseen", c=None):  # unseen datasets only (user, 2026-12-22)
        v = [per[k][x][part] for x in ([c] if c else cats) if per[k][x][part] is not None]
        return 100 * sum(v) / len(v) if v else None

    def mib_s(k, c=None):  # all categories: total MiB over total time
        if k not in SAFETY_CPU:
            return None
        cs = [c] if c else cats
        one = lambda x: B[x]["cands"]["+".join(fin["members"][x])]["mib_s"] if k == "ilogs" else B[x]["baselines"][k]["mib_s"]
        return sum(B[x]["eval_mib"] for x in cs) / sum(B[x]["eval_mib"] / one(x) for x in cs)
    return cats, auc, mib_s


def safety_table(caption):
    """AUC per category and their mean, and speed, as a heat map shaded within each row (user, 2026-12-22): lowest pale, highest
    in the main color; speed is a separate band of bars."""
    cats, auc, mib_s = safety_final()
    lo_c, hi_c = (238, 244, 241), (0, 104, 74)  # pale -> main green

    def row(lab, vals, fmt, cls=""):
        have = [v for v in vals if v is not None]
        a, b = min(have), max(have)
        best = max(v for v in vals if v is not None)
        cells = ""
        for v in vals:
            if v is None:
                cells += '<td class="hm na">&ndash;</td>'
                continue
            t = ((v - a) / (b - a)) ** 1.25 if b > a else 1  # a little contrast near the top
            rgb = ",".join(str(round(x + (y - x) * t)) for x, y in zip(lo_c, hi_c))
            win = fmt(v) == fmt(best)
            cells += f'<td class="hm{" win" if win else ""}" style="background:rgb({rgb});color:{"#fff" if t > 0.5 else "#33413b"}">{fmt(v)}</td>'
        return f"<tr{cls}><td>{lab}</td>{cells}</tr>"
    ks = [k for k, _ in FINAL_COLS]
    one = lambda v: f"{v:.1f}"
    rows = "".join(row(SAFETY_NAMES[c], [auc(k, c=c) for k in ks], one) for c in cats)
    rows += row("<b>Mean</b>", [auc(k) for k in ks], one, cls=" class=hm-mean")
    # speed in its own band: orange bars (Fig. 1's color for speed), length proportional to MiB/s (user, 2026-12-22)
    sp = {k: mib_s(k) for k in ks}
    top = max(v for v in sp.values() if v)
    speed = "".join(
        '<td class="sp na">not measured</td>' if not v else
        f'<td class="sp{" win" if v == top else ""}"><span class=sp-v>{f"{v:,.0f}" if v >= 100 else f"{v:.1f}"}</span>'
        f'<span class=sp-b><i style="width:{max(100 * v / top, 1.5):.1f}%"></i></span></td>' for v in sp.values())
    rows += (f'<tr class=sp-gap><td colspan={len(ks) + 1}></td></tr>'
             f'<tr class=sp-row><td><b>Speed</b><span class=hm-sub>MiB/s, 12 CPU cores</span></td>{speed}</tr>')
    head = "".join(f'<th>{n.replace(", GPU", "<span class=hm-sub>GPU</span>").replace("Fine-tuned ", "Fine-tuned<br>Qwen3 ")}</th>' for _, n in FINAL_COLS)
    return f'<div class=wide><table id=tab-14 class="abl heat"><caption>{caption}</caption><tr><th></th>{head}</tr>{rows}</table></div>\n'


SAFETY_TABS = [None, "phishing_scams", "jailbreak", "toxicity", "high_stakes_advice"]  # Fig. 2's tabs; None: the mean


def safety_tabs():
    """Fig. 3: a tab for the mean over categories and one each for a few categories (user, 2026-12-21)."""
    tabs = "".join(f'<button type=button role=tab aria-selected={"false" if c else "true"} data-ng={c or "mean"}>'
                   f'{E(SAFETY_NAMES[c]) if c else "Mean of 9"}</button>' for c in SAFETY_TABS)
    return f'<div class=ng-tabs role=tablist>{tabs}</div>' + "".join(
        f'<div role=tabpanel data-ng={c or "mean"}{" hidden" if c else ""}><div class=chart-desktop>{safety_fig(c)}</div>'
        f'<div class=chart-mobile>{safety_fig(c, small=True)}</div></div>' for c in SAFETY_TABS)


def safety_fig(cat=None, small=False):
    """The safety figure, in Fig. 1's style (user, 2026-12-21): AUC on unseen datasets against inference time per GB on 12 CPU
    cores. cat None: each method's mean over the categories; else that category's values. Dotted lines: the AUC of fine-tuned Qwen3-Embedding, which has no CPU speed."""
    import math
    cats, auc, mib_s = safety_final()
    W, H, L, R, T, B = (335, 300, 40, 12, 16, 46) if small else (760, 370, 58, 24, 16, 50)
    fs, afs = (11, 11) if small else (12.5, 15)
    lo, hi = math.log10(0.4), math.log10(2400)
    vals = [auc(k, c=cat) for k, _ in FINAL_COLS]
    span = max(vals) - min(vals)
    ylo, yhi = min(vals) - 0.2 * span, max(vals) + 0.17 * span
    step = next(x for x in (1, 2, 5, 10, 20) if span / x <= 7)
    X = lambda t: L + (math.log10(t) - lo) / (hi - lo) * (W - L - R)
    Y = lambda v: T + (1 - (v - ylo) / (yhi - ylo)) * (H - T - B)
    o = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="AUC per safety category against inference time per GB" '
         f'style="max-width:{W}px;font-size:{fs}px">']
    if not small:
        o.append(f'<defs><radialGradient id="better3{cat or ""}" cx="{L}" cy="{T}" r="150" gradientUnits="userSpaceOnUse"><stop offset="0" '
                 f'stop-color="#1864ab" stop-opacity="0.10"/><stop offset="1" stop-color="#1864ab" stop-opacity="0"/></radialGradient></defs>'
                 f'<rect x="{L}" y="{T}" width="210" height="160" fill="url(#better3{cat or ""})"/>')
    for t, lab in ((1, "1 s"), (10, "10 s"), (60, "1 min"), (600, "10 min"), (1800, "30 min")):
        if small and t == 1800:
            continue
        o.append(f'<line x1="{X(t):.1f}" y1="{T}" x2="{X(t):.1f}" y2="{H - B}" stroke="var(--track)"/>'
                 f'<text x="{X(t):.1f}" y="{H - B + (14 if small else 17)}" text-anchor="middle" fill="var(--text-3)">{lab}</text>')
    for v in range(math.ceil(ylo / step) * step, min(100, math.floor(yhi)) + 1, step):
        o.append(f'<line x1="{L}" y1="{Y(v):.1f}" x2="{W - R}" y2="{Y(v):.1f}" stroke="var(--track)"/>'
                 f'<text x="{L - 6}" y="{Y(v) + 4:.1f}" text-anchor="end" fill="var(--text-3)">{v}</text>')
    o.append(f'<text x="{(L + W - R) / 2:.0f}" y="{H - 8}" text-anchor="middle" font-size="{afs}" fill="var(--text-2)"><tspan font-weight="700" '
             f'fill="var(--text-1)">Inference time</tspan> per GB of text, 12 CPU cores</text>'
             f'<text transform="translate({10 if small else 16} {(T + H - B) / 2:.0f}) rotate(-90)" text-anchor="middle" font-size="{afs}" '
             f'fill="var(--text-2)">AUC (x100)</text>')

    # the fine-tuned transformers: the higher line labeled above, the lower one below, in the gap between ours and the baselines
    q = sorted(((auc(k, c=cat), n) for k, n in (("teacher-0.6b", "0.6B"), ("teacher-4b", "4B"))), reverse=True)
    for i, (v, n) in enumerate(q):
        o.append(f'<line x1="{L}" y1="{Y(v):.1f}" x2="{W - R}" y2="{Y(v):.1f}" stroke="#495057" stroke-width="1.4" stroke-dasharray="1.5 4" '
                 f'stroke-linecap="round"><title>Fine-tuned Qwen3-Embedding-{n}: AUC {v:.1f}</title></line>'
                 f'<text x="{X(34 if small else 26):.1f}" y="{Y(v) + (-6 if not i else 11 if small else 15):.1f}" text-anchor="middle" fill="#34393e" stroke="#f7f7f5" '
                 f'stroke-width="3" stroke-linejoin="round" paint-order="stroke">{"Qwen3 " + n if small else "Fine-tuned Qwen3 " + n}</text>')

    def mark(k, name, what, y, sp):
        cx, cy, mine = X(1024 / sp), Y(y), k == "ilogs"
        dark = "#145591" if mine else "#212529" if k == "luxical-two" else "#818588"
        r = 6 if small else 7.5
        st = f'fill="{dark}" stroke="#fff" stroke-width="1.5"'
        m = (f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" {st}/>' if mine else
             f'<rect x="{cx - r:.1f}" y="{cy - r:.1f}" width="{2 * r}" height="{2 * r}" {st}/>')
        num = f"{what} \u00b7 AUC {y:.1f} \u00b7 {_dur(1024 / sp)} per GB \u00b7 {sp:,.3g} MiB/s on 12 cores"
        o.append(f'<g data-k="{k}" data-card="{"ilogs-safety" if mine else SPEED_CARDS[name][0]}" data-num="{E(num)}" style="cursor:pointer">'
                 f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="11" fill="transparent"/>{m}</g>')
        return cx, cy, dark
    N = {"tfidf": "TF-IDF", "fasttext": "fastText", "luxical-two": "Luxical-Two", "ilogs": "ilogs-classify"}
    for k in SAFETY_CPU:  # the means on top, labels above or below them so that neighbors do not overlap
        cx, cy, col = mark(k, N[k], SAFETY_NAMES[cat] if cat else "Mean of 9 categories", auc(k, c=cat), mib_s(k, cat))
        up, down = cy - (11 if small else 14), cy + (19 if small else 23)
        sides = (up, down) if k in ("tfidf", "ilogs") else (down, up)
        clear = lambda y: all(abs(y - 4 - Y(v)) >= 7 for v, _ in q)  # not on a dotted line
        ly = next((y for y in sides if clear(y)), sides[0]) if not small or k == "ilogs" else sides[0]
        o.append(f'<text data-lk="{k}" x="{cx:.1f}" y="{ly:.1f}" text-anchor="middle" fill="{col}" stroke="#fff" stroke-width="3" '
                 f'stroke-linejoin="round" paint-order="stroke" font-weight="{700 if k == "ilogs" else 400}">{N[k]}{" (ours)" if k == "ilogs" and not small else ""}</text>')
    if not small:
        px, py = L + 8, T + 7
        o.append(f'<g pointer-events="none"><rect x="{px}" y="{py}" width="66" height="19" rx="9.5" fill="#e7f1fb" stroke="#a5c8ec"/>'
                 f'<path d="M{px + 15} {py + 13.5} L{px + 8} {py + 6.5} M{px + 8} {py + 11} L{px + 8} {py + 6.5} L{px + 12.5} {py + 6.5}" '
                 f'fill="none" stroke="#1864ab" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>'
                 f'<text x="{px + 20}" y="{py + 13.3}" fill="#1864ab" font-size="10" font-weight="700" letter-spacing="1.2">BETTER</text></g>')
    o.append("</svg>")
    return "".join(o)


DATASETS = {  # sc.sources license family -> (name, link under huggingface.co unless a full URL)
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


def dataset_table(caption):
    """Per category: training texts, synthetic texts, and the unseen test texts, harmful in red and benign in green with a bar for
    their ratio, and the number of test datasets under the counts (user, 2026-12-22)."""
    d = safety_datasets()

    def cell(v, sub=""):
        h, b = v
        if not h + b:
            return "<td class=num>&ndash;</td>"
        return (f'<td class=num><span class=hb><b class=h>{h:,}</b> <b class=b>{b:,}</b></span>'
                f'<span class=hb-bar><i style="width:{100 * h / (h + b):.1f}%"></i></span>{f"<span class=hb-sub>{sub}</span>" if sub else ""}</td>')
    row = lambda lab, tr, syn, te, n, names, cls="": (
        f'<tr{cls}><td>{lab}</td>{cell(*tr)}{cell(syn)}{cell(te, f"{n} dataset" + "s" * (n != 1))}<td class=ds-c>{names}</td></tr>')
    R = d["datasets"]
    inp = lambda part, c: [r for r in R if r["part"] == part and c in r["cats"]]
    ntr = lambda c: f'{len(inp("train", c))} dataset' + "s" * (len(inp("train", c)) != 1)
    rows = "".join(row(SAFETY_NAMES[c], (d["by_cat"][c]["train"], ntr(c)), d["synth"][c][:2], d["test_half"][c], len(inp("unseen", c)),
                       ", ".join(ds_link(r["family"]) for r in inp("unseen", c))) for c in SAFETY_NAMES)
    tot = lambda vs: [sum(v[i] for v in vs) for i in (0, 1)]
    n = {p: sum(r["part"] == p for r in R) for p in ("train", "unseen")}
    rows += row("<b>Total</b>", (tot([x["train"] for x in d["by_cat"].values()]), f'{n["train"]} datasets'), tot(d["synth"].values()),
                tot(d["test_half"].values()), n["unseen"], "", " class=mean")
    return (f'<div class=wide><table id=tab-15 class="abl ds"><caption>{caption}</caption><tr><th>category</th><th class=num>training</th>'
            f'<th class=num>synthetic<br>training</th><th class=num>test</th><th>test datasets</th></tr>{rows}</table></div>')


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
table.heat tr.hm-mean td {border-top:0} table.heat tr.sp-gap td {height:.9rem; padding:0 !important; border-bottom:1px solid var(--border, #ddd) !important}
table.heat tr.sp-row td {padding-top:.8rem; vertical-align:top} table.heat td.sp {text-align:center !important; padding:.75rem .3rem .4rem; font-variant-numeric:tabular-nums; color:var(--text-2)}
table.heat td.sp.na {font-size:.86em; color:var(--text-3); font-style:italic} .sp-v {display:block} .sp-b {display:block; height:7px; margin-top:.35rem; border-radius:4px; background:#fbe6da; overflow:hidden}
.sp-b i {display:block; height:100%; border-radius:4px; background:#f0905e} table.heat td.sp.win {box-shadow:none; color:#c2410c; font-weight:800} table.heat td.sp.win .sp-b i {background:#c2410c}
.hm-sub {display:block; font-weight:400; font-size:.86em; color:var(--text-3)}
table.ds td {vertical-align:top} .hb {display:flex; justify-content:flex-end; gap:.55rem} .hb b {font-weight:600; font-variant-numeric:tabular-nums} .hb .b {min-width:3.6em; text-align:right}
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
@media (max-width:640px) {.ng-panel {grid-template-columns:1fr; gap:.8rem} .ng-tabs button {padding:.35rem .55rem}}
"""


def safety_nums():
    """The numbers of Sec. 3 for post.md (names starting with saf_)."""
    import pyarrow.parquet as pq
    cats, auc, mib_s = safety_final()
    C = Path("/data20/chandan.singh/cache/sc")
    tr = [pq.read_table(C / "data_v3" / c / "train.parquet", columns=["label", "source"]).to_pandas() for c in cats]
    ev = [pq.read_table(C / "data_v3" / c / "eval.parquet", columns=["source"]).to_pandas() for c in cats]
    short = {"tfidf": "tf", "fasttext": "ft", "luxical-two": "lx", "teacher-0.6b": "t06", "teacher-4b": "t4", "ilogs": "il"}
    n = {f"saf_{v}": auc(k) for k, v in short.items()} | {f"saf_{v}_{c}": auc(k, c=c) for k, v in short.items() for c in cats}
    n |= {f"saf_x_{short[k]}": mib_s("ilogs") / mib_s(k) for k in SAFETY_CPU if k != "ilogs"}
    n |= dict(saf_best=sum(auc("ilogs", c=c) >= max(auc(k, c=c) for k in SAFETY_CPU[:3]) for c in cats),
              saf_train=sum(map(len, tr)), saf_train_pos=int(sum(t.label.sum() for t in tr)), saf_eval=sum(map(len, ev)),
              saf_train_src=len(set().union(*(set(t.source) for t in tr))),
              saf_pool=pq.ParquetFile(C / "teacher_v3" / "pool.parquet").metadata.num_rows)
    ds = safety_datasets()
    n |= dict(saf_pairs=sum(v[2] for v in ds["synth"].values()), saf_syn_neg=ds["synth"]["sexual_minors"][1],
              saf_test_pos=sum(v[0] for v in ds["test_half"].values()), saf_test_neg=sum(v[1] for v in ds["test_half"].values()),
              saf_train_list=", ".join(ds_link(r["family"]) for r in sorted((r for r in ds["datasets"] if r["part"] == "train"), key=lambda r: -r["pos"] - r["neg"])))
    n |= {f"saf_n_{p}": sum(r["part"] == p for r in ds["datasets"]) for p in ("train", "seen", "unseen")}
    n |= {f"saf_k_{p}": sum(sum(x[p]) for x in ds["by_cat"].values()) / 1e3 for p in ("train", "seen", "unseen")}
    return n


POST_DATE = "2026-12-21"  # the date shown under the title; set it to the publication date
PAGES_URL = "https://voyage-ai.github.io/ilogs/research/classify/"
# media/og_card.png (link preview), after Fig. 1 changes, from research/classify:
#   PYTHONPATH=../compress PLAYWRIGHT_BROWSERS_PATH=/data20/chandan.singh/cache/ms-playwright .venv/bin/python -m ilogs_research.og_card


def render():
    P = probes()
    costs, ng = collect_costs()
    S = speeds()
    tz = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=-5))).strftime("%Y-%m-%d %H:%M")
    lux = col_vals(P, ("luxical-two", "mlp"))
    lux_mean = sum(lux.values()) / len(lux)

    # ---- performance: one row per configuration, task columns, diffs vs our Luxical-Two run
    ref = lux
    MLAB = {m: lab for m, lab, _ in MODELS}
    VAR = {"": "sum", "len": "mean", "l2": "sum, L2", "tfidf_l2": "TF-IDF, L2"}

    def cfg_label(emb, tag):
        base = emb.removesuffix("-ft")
        ft = "fine-tuned" if emb.endswith("-ft") else "base"
        return f"{MLAB.get(base, base)} <span class=note>{ft}, {VAR.get(tag, tag)}</span>"

    def row(label, vals, cls="", diff=True):
        cells = []
        for t in TASKS:
            if t not in vals:
                cells.append("<td>&ndash;</td>")
            else:
                cells.append(f"<td>{vals[t]:.3f}{dd(vals[t], ref[t]) if diff else ''}</td>")
        common = [t for t in vals if t in ref]
        if vals:
            m = sum(vals.values()) / len(vals)
            sup = "" if len(vals) == 8 else f"<sup>{len(vals)}</sup>"
            md = dd(m, sum(ref[t] for t in common) / len(common)) if diff and common else ""
            mc = f"<td class=cr><b>{m:.3f}</b>{sup}{md}</td>"
        else:
            mc = "<td class=cr>&ndash;</td>"
        return f"<tr{cls}><td>{label}</td>{mc}{''.join(cells)}</tr>"  # mean column first

    head = "".join(f"<th title='{TNAME[t]}'>{TSHORT[t]}<br><span class=note>{TMETA[t][2]}</span></th>" for t in TASKS)
    rows = [row("Luxical-Two <span class=note>ours, MLP head</span>", lux, " class=ref", diff=False),
            row("Luxical-Two <span class=note>paper</span>", dict(zip(TASKS, PAPER["Luxical-Two"])))]
    for k in ("Qwen3-Emb-0.6B", "sklearn TF-IDF", "fastText"):
        rows.append(row(f"{k} <span class=note>paper</span>", dict(zip(TASKS, PAPER[k]))))
    for lab, key in (("Qwen3-Emb-0.6B <span class=note>ours, MLP head</span>", ("qwen3-emb-0.6b-docs", "mlp")),
                     ("sklearn TF-IDF <span class=note>ours</span>", ("sklearn-tfidf", "tfidf")),
                     ("fastText <span class=note>ours</span>", ("fasttext", "fasttext"))):
        if col_vals(P, key):  # rerun with the paper's settings to time training (Table 4)
            rows.append(row(lab, col_vals(P, key)))
    P1_ENC = ("voyage-4-nano", "qwen3-emb-0.6b")
    groups = {"linear": []}
    for (emb, key) in P:
        if emb == "luxical-two":
            continue
        head_, _, tag = key.partition("__")
        if head_ != "linear":
            continue
        # Table 2 covers the phase-1 grid only; Sec. 3.2 runs (4B, 8B, bags, lr tags) have their own tables
        if emb.removesuffix("-ft") not in P1_ENC or tag not in ("", "len", "l2", "tfidf_l2"):
            continue
        groups[head_].append((emb, tag))
    order_m = {m: i for i, (m, _, _) in enumerate(MODELS)}
    order_t = {"": 0, "len": 1, "l2": 2, "tfidf_l2": 3}
    keyf = lambda x: (order_m.get(x[0].removesuffix("-ft"), 9), x[0].endswith("-ft"), order_t.get(x[1], 9))
    TOG = ("cursor:pointer;display:inline-block;min-width:1.1em;text-align:center;margin-left:.3em;padding:0 .25em;"
           "border:1px solid var(--accent);border-radius:4px;color:var(--accent);font-weight:700;line-height:1.2;user-select:none")

    def grp(key, title, items):
        """Collapsible block: header row = best configuration over all 8 tasks; + shows every configuration."""
        full = [(l, v) for l, v in items if len(v) == 8]
        if not full:
            return []
        bl, bv = max(full, key=lambda x: sum(x[1].values()))
        tog = (f"<span class=xtoggle title='show all {len(items)} configurations' style='{TOG}' "
               f"onclick=\"var o=this.textContent=='+';document.querySelectorAll('tr[data-g={key}]').forEach("
               f"function(r){{r.hidden=!o}});this.textContent=o?'\u2212':'+'\">+</span>")
        out = [f'<tr class=sep><td colspan=10>{title}{tog}</td></tr>',
               row(f"{bl} <span class=note>best of block</span>", bv, " class=grp")]
        out += [row(l, v, f" data-g={key} hidden") for l, v in items]
        return out

    g_lin = [(cfg_label(e, t), col_vals(P, (e, "linear" + (f"__{t}" if t else "")))) for e, t in sorted(groups["linear"], key=keyf)]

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
    dict_speedup = ((S.get(DK + "_cpu12") or {}).get("MiB_s", float("nan"))
                    / (S.get("luxical-two_cpu12") or {}).get("MiB_s", float("nan")))
    dict_speedup1 = ((S.get(DK + "_cpu1") or {}).get("MiB_s", float("nan"))
                     / (S.get("luxical-two_cpu1") or {}).get("MiB_s", float("nan")))
    ENC_SHORT = {"qwen3-emb-0.6b": "", "qwen3-emb-0.6b-ft": "0.6B doc", "qwen3-emb-0.6b-bag": "0.6B bags", "qwen3-emb-4b-bag": "4B bags"}
    LR_SHORT = {"len": "lr 1e-2", "len_lr3e-3": "lr 3e-3", "len_lr1e-3": "lr 1e-3"}

    def picks(r):
        """Per-task note of what validation picked: 'emb:tag' or 'tag' -> e.g. '4B bags, lr 1e-3'."""
        out = {}
        for t, (_, _, g) in r.items():
            e, tag = g.split(":") if ":" in g else ("", g)
            out[t] = ", ".join(x for x in (ENC_SHORT.get(e, e), LR_SHORT.get(tag, tag)) if x)
        return out

    row1 = col_vals(P, ("qwen3-emb-0.6b-api-sum", "linear__sum"))
    row1 = row1 if len(row1) == 8 else col_vals(P, ("qwen3-emb-0.6b", "linear"))
    # (name, setup, test scores, per-task picks or None, bold)
    ladder = [
        ("sum pooling", "Qwen3-Embedding-0.6B off the shelf embeds every word 1-2-gram seen in train; the document vector is the "
         "<b>sum</b> of its n-gram embeddings (as in the Aug-imodels paper); a linear model is trained on it with learning rate 1e-2 "
         "(the value Luxical's probe uses for its MLP head).", row1, None, False),
        ("mean pooling", "Divide the sum by the document's number of n-grams (<b>mean</b>), so long documents no longer get "
         "larger feature values. Still one coefficient per n-gram.", col_vals(P, (api("qwen3-emb-0.6b"), "linear__len")), None, False),
        ("learning rate per task", "Train the linear model with learning rates 1e-2, 3e-3 and 1e-3, and keep, for each task, "
         "the one with the best validation score (shown under each task).", tv(sel("qwen3-emb-0.6b")), picks(sel("qwen3-emb-0.6b")), False),
        ("fine-tune on documents", "Before embedding the n-grams, fine-tune the encoder on the task's train documents (whole "
         "documents truncated to 256 tokens, last-token pooling as for the n-grams, and a linear layer, one epoch at learning rate 3e-5), as in the Aug-imodels paper. Learning rate chosen as in row 3.",
         tv(sel("qwen3-emb-0.6b-ft")), picks(sel("qwen3-emb-0.6b-ft")), False),
        ("fine-tune on n-gram bags", "Instead of row 4, fine-tune the encoder as an ilogs-classifier: for each train document, "
         "64 of its n-grams are sampled in proportion to their counts, each embedded alone, averaged, then a linear layer. The "
         "encoder is trained on the same kind of input it sees when building features (single n-grams).",
         tv(sel("qwen3-emb-0.6b-bag")), picks(sel("qwen3-emb-0.6b-bag")), False),
        ("n-grams in 2+ documents", "Row 5, with the dictionary built only from the n-grams that occur in at least two train "
         "documents (min_frequency 2, the imodelsX default). N-grams seen in one document make up most of the vocabulary but "
         "add little, so the dictionary is several times smaller and fitting and inference are faster.",
         tv(sel("qwen3-emb-0.6b-bag-mf2")), picks(sel("qwen3-emb-0.6b-bag-mf2")), False),
        ("4B, n-gram bags (main version)", "Row 5 with the larger Qwen3-Embedding-4B as the encoder (every train n-gram kept). The main version of this "
         f"report (<a href=\"#tab-0\">Table 0</a>), {dict_speedup:.0f}x faster than Luxical-Two on 12 CPU cores ({dict_speedup1:.0f}x on 1 core).", tv(sel("qwen3-emb-4b-bag")),
         picks(sel("qwen3-emb-4b-bag")), True),
    ]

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
    SIZES = json.loads((RES / "text_sizes.json").read_text())
    total_mib = sum(v["MiB"] for d in SIZES.values() for v in d.values())
    lux_embed_min = total_mib / (S.get("luxical-two_cpu12") or {}).get("MiB_s", float("nan")) / 60
    lux_probe_h = PROBE_SEC.get(("luxical-two", "mlp"), 0) / 3600
    _api_cpu = [json.loads(f.read_text())["timings_sec"] for f in (RES / "api" / api("qwen3-emb-0.6b-bag")).glob("*.json")]
    count_min = sum(t.get("count_ngrams", 0) + t.get("tokenize", 0) for t in _api_cpu) / 60

    # baselines rerun to time their training (al.embed_docs + MLP probe; al.baselines): only the train split counts
    BASE_DIR = RES / "baselines" / "qwen3-emb-0.6b-docs"
    q_emb = {t: json.loads((BASE_DIR / f"{t}.json").read_text())["train"]["sec"] for t in TASKS if (BASE_DIR / f"{t}.json").exists()}
    qwen = col_vals(P, ("qwen3-emb-0.6b-docs", "mlp"))
    q_probe_h = PROBE_SEC.get(("qwen3-emb-0.6b-docs", "mlp"), 0) / 3600
    tfidf = col_vals(P, ("sklearn-tfidf", "tfidf"))
    tf_sec = {t: json.loads((RES / "probe" / "sklearn-tfidf" / f"{t}__tfidf.json").read_text())["train_sec"] for t in tfidf}
    ftx = col_vals(P, ("fasttext", "fasttext"))
    ftx_sec = {t: json.loads((RES / "probe" / "fasttext" / f"{t}__fasttext.json").read_text())["train_sec"] for t in ftx}
    lux_train_min = sum(SIZES[t]["train"]["MiB"] for t in TASKS) / (S.get("luxical-two_cpu12") or {}).get("MiB_s", float("nan")) / 60

    SHORT = ["Qwen3-Embedding-0.6B off the shelf; document = <strong>sum</strong> of its n-gram embeddings (as in the Aug-imodels paper); learning rate 1e-2",
             "<strong>Mean</strong> instead of sum, so long documents do not get larger features",
             "Learning rate 1e-2, 3e-3 or 1e-3, <strong>picked per task</strong> on validation",
             "<strong>Fine-tune</strong> the encoder on the task's documents first (as in the Aug-imodels paper)",
             "Fine-tune on <strong>bags of n-grams</strong> instead (<a href=\"#sec-3-2\">Sec. 3.2</a>)",
             "Keep only n-grams seen in <strong>2+ documents</strong> (the imodelsX default)",
             "Row 5 with <strong>Qwen3-Embedding-4B</strong>: the main version"]

    def fit_cell(main_txt, sub="", title=""):
        return f'<td class=fit title="{title}">{main_txt}{f"<span class=pick>{sub}</span>" if sub else ""}</td>'

    def mean_td(vals):
        m = sum(vals.values()) / len(vals)
        return f"<td class=cr><b>{m:.3f}</b>{'' if len(vals) == 8 else f'<sup>{len(vals)}</sup>'}{dd(m, lux_mean)}</td>"

    def tcell(f, e, p):  # GPU-hours summed over the 8 tasks -> mean H100 minutes per task
        f, e, p = (x * 60 / 8 for x in (f, e, p))
        return fit_cell(f"{f + e + p:.0f} H100-min", f"{f:.0f} + {e:.0f} + {p:.0f}",
                        f"mean per task: fine-tuning {f:.1f} + n-gram embedding {e:.1f} + linear fits {p:.1f} H100 minutes")

    BASE = [("Qwen3-Embedding-0.6B", qwen, fit_cell(f"{(sum(q_emb.values()) / 3600 + q_probe_h) * 60 / 8:.0f} H100-min", "",
                                                   "mean per task: embedding the train documents + MLP probes"),
             "Whole documents (first 512 tokens) embedded, MLP head; the encoder runs at test time"),
            ("sklearn TF-IDF", tfidf, fit_cell(f"{sum(tf_sec.values()) / 60 / 8:.1f} CPU-min", "", "mean per task, 12 CPU cores"),
             "Word 1-2-gram TF-IDF, linear model (the paper's settings)"),
            ("fastText", ftx, fit_cell(f"{sum(ftx_sec.values()) / 60 / 8:.1f} CPU-min", "", "mean per task, 12 CPU cores, epochs picked on validation"),
             "Word bigrams (the settings of the paper's code)")]
    t2 = [f'<tr class=ref><td>Luxical-Two</td><td class=cr><b>{lux_mean:.3f}</b></td>'
          f'{fit_cell(f"{lux_probe_h * 60 / 8:.1f} H100-min", "+ pretraining shared by all tasks", "MLP probes; plus CPU embedding of the train documents and the pretraining, see the notes")}'
          f'<td class=note>Luxical-Two vectors, 2-layer MLP head (the reference)</td></tr>']
    for i, (n, v, fc, what) in enumerate(BASE):
        if v:
            t2.append(('<tr class=sep><td colspan=4>Baselines of the Luxical 2.0 paper, rerun</td></tr>' if i == 0 else '')
                      + f'<tr><td>{n}</td>{mean_td(v)}{fc}<td class=note>{what}</td></tr>')
    for k, (name, _setup, vals, pk, bold) in enumerate(ladder):
        if vals:
            nm = f"<b>{k + 1}. {name}</b>" if bold else f"{k + 1}. {name}"
            t2.append(('<tr class=sep><td colspan=4>ilogs-classifier, one change per row</td></tr>' if k == 0 else '')
                      + f'<tr{" class=main-row" if bold else ""}><td>{nm}</td>{mean_td(vals)}{tcell(*TRAIN[k])}<td class=note>{SHORT[k]}</td></tr>')
    # per-task scores (notes)
    def prow(label, vals, pk=None, cls=""):
        if not vals:
            return ""
        cells = "".join(f"<td>{vals[t]:.3f}{dd(vals[t], ref[t]) if cls != ' class=ref' else ''}{f'<span class=pick>{pk[t]}</span>' if pk and t in pk else ''}</td>"
                        if t in vals else "<td>&ndash;</td>" for t in TASKS)
        return f"<tr{cls}><td>{label}</td>{cells}</tr>"
    per_task = (prow("Luxical-Two", lux, cls=" class=ref") + "".join(prow(n, v) for n, v, _, _ in BASE)
                + "".join(prow(f"{k + 1}. {r[0]}", r[2], r[3]) for k, r in enumerate(ladder)))
    tab6 = (f'<div class=wide><table id=tab-4 class=abl><caption><strong>Table 4.</strong> From a plain ilogs-classifier (row 1) to the main '
            f'version (row 7), one change per row, next to the baselines. Mean test score over the 8 tasks (diff against Luxical-Two in '
            f'parentheses; green higher, orange lower) and fit time per task (mean over the tasks; for ilogs-classifier split into fine-tuning + '
            f'n-gram embedding + linear-model fits). Learning rates are picked per task on validation and only test scores are shown. '
            f'Per-task scores: §Table 4 notes.</caption><thead><tr><th>Method</th><th class=cr>Mean score</th><th>Fit time per task</th>'
            f'<th style="text-align:left">What changes</th></tr></thead><tbody>{"".join(t2)}</tbody></table></div>'
            f'<details class=more><summary>§Table 4 notes: scores per task, and how fit time is counted</summary>'
            f'<p class=note>Each task is fit separately, from the base encoder, with nothing shared between tasks; times count the '
            f'train split only. Counting and tokenizing the n-grams on CPU adds {count_min / 8:.1f} min per task. Linear fits include all '
            f'learning rates and 3 seeds. Luxical-Two\'s per-task fit is its MLP probes ({lux_probe_h * 60 / 8:.1f} H100 minutes) plus '
            f'embedding the train documents on CPU ({lux_train_min / 8:.1f} min on 12 cores); its pretraining is '
            f'not counted. The paper reports no training times for its baselines, so they were rerun here and timed. '
            f'Below: test score per task (diff against Luxical-Two; small gray text: the learning rate picked on validation).</p>'
            f'<div class=wide><table class=abl><thead><tr><th>Method</th>{head}</tr></thead><tbody>{per_task}</tbody></table></div></details>')
    main = sel("qwen3-emb-4b-bag")  # Qwen3-Embedding-4B fine-tuned on n-gram bags, lr per task: the main version
    main_m = sum(tv(main).values()) / 8 if len(main) == 8 else None

    def mn(r):
        return sum(r.values()) / len(r) if len(r) == 8 else float("nan")

    s06, s4, s8 = mn(tv(sel("qwen3-emb-0.6b"))), mn(tv(sel("qwen3-emb-4b"))), mn(tv(sel("qwen3-emb-8b")))
    s06d = mn(col_vals(P, ("qwen3-emb-0.6b", "linear__len")))
    sft, sbag = mn(tv(sel("qwen3-emb-0.6b-ft"))), mn(tv(sel("qwen3-emb-0.6b-bag")))
    b8, b4 = sel("qwen3-emb-8b-bag"), sel("qwen3-emb-4b-bag")
    s8bag = ""
    if b8 and len(b8) < 8:
        s8bag = (" The same bag fine-tuning on Qwen3-Embedding-8B (bf16 weights with stochastic rounding, as fp32 weights do not fit "
                 "one GPU) was run first on " + " and ".join(f"{TNAME[t]} ({b8[t][0]:.3f}, against {b4[t][0]:.3f} for 4B)" for t in TASKS if t in b8)
                 + "; it did not improve on 4B there, so the other tasks were not run.")
    bag_better = ", ".join(TSHORT[t] for t in TASKS if t in sel("qwen3-emb-0.6b-bag") and sel("qwen3-emb-0.6b-bag")[t][0] > sel("qwen3-emb-0.6b-ft")[t][0])
    sec32 = f"""<p><a href="#tab-4">Table 4</a> builds the ilogs-classifier up one change at a time and compares it with Luxical-Two
and the baselines of the Luxical 2.0 paper, which we reran to time their training.</p>
<p><strong>Mean pooling and a tuned learning rate.</strong> Summing n-gram embeddings, as in the original Aug-imodels paper, gives
long documents larger features; taking the mean instead and picking the learning rate per task on validation lifts
Qwen3-Embedding-0.6B from {mn(row1):.3f} to {s06:.3f}.</p>
<p><strong>Fine-tuning on n-gram bags.</strong> Fine-tuning the encoder on whole documents, as in the Aug-imodels paper, gives
{sft:.3f}. Fine-tuning it as the ilogs-classifier itself, on bags of sampled n-grams, gives {sbag:.3f}, better on {bag_better}.</p>
<p><strong>A larger encoder.</strong> With Qwen3-Embedding-4B the same recipe reaches <b>{main_m or float('nan'):.3f}</b>, against
{lux_mean:.3f} for Luxical-Two. Off the shelf, larger encoders help less ({s06:.3f} for 0.6B, {s4:.3f} for 4B, {s8:.3f} for 8B).{s8bag}</p>
<details><summary>How n-gram bag fine-tuning works</summary><ul>
<li>For each training document, 64 n-grams are drawn with replacement in proportion to their counts, so the mean of their
embeddings is an unbiased estimate of the mean-pooled ilogs-classifier feature. Each n-gram is embedded alone (last-token pooling
after the end-of-text token, as at inference), the 64 vectors are averaged and a linear layer gives the logits; the encoder
and the layer are trained end to end with the same loss and optimizer settings as document fine-tuning (AdamW, lr 5e-5 for
0.6B and 3e-5 for 4B, 128 documents per step, one pass over the train split; small train sets get at least 600 steps, each
pass resampling the n-grams). The layer is then discarded and the fine-tuned encoder embeds every n-gram as before.</li>
<li>Throughput: the distinct n-grams of a batch are embedded once each, packed into rows of 16 tokens with a block-diagonal
attention mask; 4B uses 8-bit AdamW and activation checkpointing to fit one GPU.</li></ul></details>"""

    rows += grp("lin", "ilogs-classifier, linear model (one coefficient per n-gram)", g_lin)
    tab2 = (f'<div class=wide><table id=tab-2 class=abl><caption><strong>Table 2.</strong> Test scores on the 8 Luxical 2.0 tasks (Gini for '
            f'FineWeb-Edu, macro-F1 for single-label, micro-F1 for multilabel tasks; mean of 3 seeds). Shaded row: our Luxical-Two '
            f'run with the paper\'s protocol; every diff in parentheses is against it (green higher, orange lower). "paper" rows are '
            f'copied from Luxical 2.0 Table 2. ilogs-classifier rows: encoder, <i>base</i> (off the shelf) or <i>fine-tuned</i> (on '
            f'that task\'s train split), and how the n-gram embeddings are pooled: <i>sum</i> (as in the Aug-imodels paper), '
            f'<i>mean</i> (sum divided by the number of n-grams, still one coefficient per n-gram), <i>sum, L2</i> (unit-norm '
            f'document vector), <i>TF-IDF, L2</i> (each n-gram weighted by sublinear tf &times; train idf, as Luxical does). '
            f'Features are standardized on train. The ilogs-classifier block shows its best configuration by mean; click + to show all of them. All ilogs-classifier rows use '
            f'the linear model and the n-gram dictionary only: validation and test documents keep only the n-grams seen in train, '
            f'so the model is a fixed table of one coefficient per train n-gram and no LM runs at test time. A superscript on a mean gives the number '
            f'of tasks it covers when fewer than 8 (its diff is over the same tasks).</caption>'
            f'<tr><th>configuration</th><th class=cr>mean</th>{head}</tr>{"".join(rows)}</table></div>')

    # ---- speed table
    def fmib(v):
        return f"{v:,.0f}" if v >= 100 else f"{v:.1f}" if v >= 10 else f"{v:.2f}" if v >= 0.1 else f"{v:.3f}"

    def sp(name):
        return S.get(name)
    lx = sp("luxical-two_cpu12")
    lx1s = sp("luxical-two_cpu1")
    SPEED = [("luxical-two", "Luxical-Two", "256-d vector (MLP head not included)"),
             ("auglinear-dict", "ilogs-classifier, n-grams in 2+ documents", "imodelsx.auglinear.fastdict (default)"),
             ("auglinear-dict-mf1", "ilogs-classifier, every train n-gram", "imodelsx.auglinear.fastdict, min_frequency=1"),
             ("fasttext", "fastText", "prediction runs on one thread"),
             ("sklearn-tfidf", "sklearn TF-IDF", "transform and prediction run on one thread"),
             ("qwen3-emb-0.6b", "Qwen3-Embedding-0.6B", "first 1,000 / 100 documents; bf16, first 512 tokens; 1,024-d vector")]

    def rel_txt(v, r):
        x = v / r
        return f"{x:.0f}x" if x >= 10 else f"{x:.2f}x" if x >= 0.01 else f"{x:.4f}x"
    srows = []
    for key, lab, note in SPEED:
        a12, a1 = sp(key + "_cpu12"), sp(key + "_cpu1")
        if not a12:
            continue
        cls = " class=ref" if key == "luxical-two" else ""
        if "table_rows" in a12:
            note = f"{a12['table_rows'] / 1e6:.1f}M n-grams; {note}"
        r12 = "" if key == "luxical-two" else f' <span class=dd>({rel_txt(a12["MiB_s"], lx["MiB_s"])})</span>'
        r1 = "" if key == "luxical-two" or not a1 else f' <span class=dd>({rel_txt(a1["MiB_s"], lx1s["MiB_s"])})</span>'
        srows.append(f'<tr{cls}><td>{lab}</td><td class=cr>{fmib(a12["MiB_s"])}{r12}</td><td class=cr>{fmib(a1["MiB_s"]) if a1 else "&ndash;"}{r1}</td>'
                     f'<td class=note>{note}</td></tr>')
    host_cpu = lx["cpu"] if lx else "?"
    tab5 = (f'<div class=wide><table id=tab-3 class=abl><caption><strong>Table 3.</strong> Throughput in MiB/s of raw text, from a list of '
            f'Python strings to one output per document, on the Luxical 2.0 paper\'s speed corpus (the first 100,000 documents of FineWeb '
            f'sample-10BT, {lx["MiB"]:.0f} MiB), on 12 physical cores or 1 core of one machine ({E(host_cpu)}), all in one job; speedup '
            f'over Luxical-Two in parentheses. Setup: §Table 3 notes.</caption><thead><tr><th>Method</th><th class=cr>12 cores</th>'
            f'<th class=cr>1 core</th><th style="text-align:left">Notes</th></tr></thead><tbody>{"".join(srows)}</tbody></table></div>'
            f'<details class=more><summary>§Table 3 notes: setup</summary><p class=note>Whole node reserved; each method pinned with taskset '
            f'to 12 distinct physical cores of one socket (their SMT siblings idle) or to 1 core, as in the paper\'s runs. Model loading, '
            f'table building and compile warm-up are excluded; best of 3 runs (2 for TF-IDF and fastText). TF-IDF and fastText were fit on '
            f'FineWeb-Edu train in the same job (not timed). The ilogs-classifier dictionary (exact against a plain Python tokenizer and dict on all '
            f'8 tasks) reads the Python strings in place, tokenizes them with the same rules in a branch-free loop, and looks up 64-bit '
            f'hashes of the n-grams in two open-addressing tables (unigrams, bigrams) holding the coefficients, with software prefetch. '
            f'The paper reports 26.2 MiB/s (12 cores) and 3.08 MiB/s (1 core) for Luxical-Two on an AMD EPYC 9654.</p></details>')
    it_f = RES / "speed" / "fastdict_iterations.json"
    if it_f.exists():
        it = json.loads(it_f.read_text())

        def fmt(v):
            return f"{v[0]:.0f} &rarr; {v[1]:.0f}" if isinstance(v, list) else f"{v:.0f}" if isinstance(v, (int, float)) else ""

        irows = "".join(
            f"<tr><td>{k + 1}</td><td class=note>{E(x['step'])}{(' <i>(' + E(x['comment']) + ')</i>') if x.get('comment') else ''}</td>"
            f"<td>{'yes' if x['kept'] else 'no'}</td><td>{fmt(x.get('mib_s_12', x.get('kernel_mib_s_12')))}</td>"
            f"<td>{fmt(x.get('mib_s_1', x.get('kernel_mib_s_1')))}</td></tr>" for k, x in enumerate(it["steps"]))
        tab5 += (f'<details class=more><summary>§Table 3 notes: how the compiled dictionary was sped up</summary><p class=note>{E(it["note"])} '
                 f'"a &rarr; b": MiB/s before and after the change in the same run (step 3: the scoring kernel alone, from UTF-8 bytes).</p>'
                 f'<div class=wide><table><tr><th>#</th><th>change</th><th>kept</th><th>MiB/s, 12 threads</th><th>MiB/s, 1 thread</th></tr>'
                 f'{irows}</table></div></details>')

    pc_f = RES / "speed" / "paper_check.json"
    if pc_f.exists():
        pc = json.loads(pc_f.read_text())
        pp = pc["paper"]
        lx1 = (sp("luxical-two_cpu1") or {}).get("MiB_s", float("nan"))
        lx12 = (lx or {}).get("MiB_s", float("nan"))
        d1 = (sp("auglinear-dict_cpu1") or {}).get("MiB_s", float("nan"))
        d12 = (sp("auglinear-dict_cpu12") or {}).get("MiB_s", float("nan"))
        st = pc["luxical_stages_s"]; mm = pc["torch_matmul_gflops"]

        def crow(lab, a1, a12, src):
            return (f"<tr><td>{lab}</td><td>{fmib(a1)}</td><td>{fmib(a12)}</td><td>{a12 / a1:.1f}x</td><td class=note>{src}</td></tr>")
        crows = (crow("Luxical-Two (ours)", lx1, lx12, "§Table 3")
                 + crow("Luxical-Two (paper)", pp["luxical-two"]["cpu1"], pp["luxical-two"]["cpu12"], "paper Table 9, EPYC 9654")
                 + crow("fastText 256d (paper)", pp["fasttext-256d"]["cpu1"], pp["fasttext-256d"]["cpu12"], "paper Table 9")
                 + crow("Model2Vec potion-base-32M (paper)", pp["model2vec-potion-base-32M"]["cpu1"], pp["model2vec-potion-base-32M"]["cpu12"], "paper Table 9; token lookup and mean, Rust")
                 + crow("ilogs-classifier n-gram dictionary (ours)", d1, d12, "§Table 3"))
        sc = lambda k: st[k][0] / st[k][1]
        tab5 += (f'<details class=more><summary>§Table 3 notes: comparison with the paper\'s timings</summary>'
                 f'<div class=wide><table><tr><th>method</th><th>MiB/s, 1 core</th><th>MiB/s, 12 cores</th><th>scaling</th><th>source</th></tr>{crows}</table></div>'
                 f'<p class=note>{E(pc["note"])} On 1 core our Luxical-Two time agrees with the paper ({lx1:.2f} vs {pp["luxical-two"]["cpu1"]:.2f} MiB/s; the paper\'s Fig. 9 gives '
                 f'{pp["luxical-two"]["fig9_us_per_doc_cpu1"]:,} &micro;s per document on 1 EPYC core, {pp["luxical-two"]["fig9_featurize_share_cpu1"]:.0%} of it in n-gram TF-IDF featurization). '
                 f'On 12 cores it reaches {lx12:.1f} MiB/s, about half the paper\'s {pp["luxical-two"]["cpu12"]:.1f}: on this Xeon its n-gram counting step, which runs as Numba calls '
                 f'from a Python thread pool, speeds up {sc("featurize"):.1f}x on 12 cores ({st["featurize"][0]:.2f} s to {st["featurize"][1]:.2f} s for 8,192 documents), '
                 f'while the table lookup and MLP speed up {sc("lookup_mlp"):.1f}x and a plain PyTorch matmul {mm["cpu12"] / mm["cpu1"]:.1f}x. '
                 f'Larger dispatch chunks (64, 512 documents) did not change this. The 12-core "vs Luxical" ratio in §Table 3 is therefore about 2x higher than it would be '
                 f'with the paper\'s scaling; the 1-core ratio ({d1 / lx1:.0f}x) does not depend on it.</p>'
                 f'<p class=note>Estimate for the dictionary: {E(pc["estimate_dict"])} Measured: {d1:.0f} and {d12:,.0f} MiB/s. '
                 f'Model2Vec, which does one vector lookup and add per token, runs at {pp["model2vec-potion-base-32M"]["cpu1"]:.0f} MiB/s on 1 core in the paper; '
                 f'the dictionary reads one 16-byte slot per n-gram instead of a vector, so a few times faster is in line.</p></details>')

    # ---- task table
    trows = []
    for t in TASKS:
        n, kind, met, split = TMETA[t]
        s = ng.get(t, {})
        unseen = 1 - s["train_vocab"] / s["vocab"] if s else None
        trows.append(f"<tr><td>{TNAME[t]}</td><td>{n}</td><td>{kind}</td><td>{split}</td><td>{met}</td>"
                     f"<td>{s.get('vocab', 0) / 1e6:.1f}M</td><td>{unseen:.0%}</td></tr>" if s else
                     f"<tr><td>{TNAME[t]}</td><td>{n}</td><td>{kind}</td><td>{split}</td><td>{met}</td><td>&ndash;</td><td>&ndash;</td></tr>")
    tab1 = ('<div class=wide><table id=tab-1 class=abl><caption><strong>Table 1.</strong> The 8 tasks, built with the unmodified prepare scripts of the '
            '<a href="https://github.com/datologyai/luxical">luxical repo</a> (split sizes match the paper\'s Table 10 exactly). '
            '"n-grams" = unique word 1-2-grams over train+validation+test; "not in train" = share of those that never occur in '
            'a train document (ilogs-classifier drops these at test time).</caption><tr><th>task</th><th>labels</th><th>type</th><th>train / val / test</th>'
            f'<th>metric</th><th>n-grams</th><th>not in train</th></tr>{"".join(trows)}</table></div>')

    # ---- costs
    emb_gpu_s = sum(v["gpu_sec_embed"] for v in costs["embed"].values())
    emb_tok = sum(v["tokens"] for v in costs["embed"].values())
    emb_mfu = [v["mfu_mean"] for v in costs["embed"].values()]
    ft_gpu_s = sum(v["train_sec"] for v in costs["finetune"].values())
    ft_mfu = [v["mfu"] for v in costs["finetune"].values()]
    gpu_h = sum(j["sec"] * j["gpus"] for j in costs.get("slurm", [])) / 3600
    cost_rows = []
    for name, v in sorted(costs["finetune"].items()):
        cost_rows.append(f"<tr><td>{E(name.replace('__', ', '))}</td><td>{v['n_train']:,} docs, {v['tokens'] / 1e6:.0f}M tokens</td>"
                         f"<td>{v['train_sec'] / 60:.1f}</td><td>{v['mfu']:.1%}</td></tr>")
    API_GPU_H = {}
    for d in sorted(set((RES / "api").glob("*-api*")) | set((RES / "api").glob("*-pack*")) | set((RES / "api").glob("*-oldpath*"))):
        R = [json.loads(f.read_text()) for f in d.glob("*.json")]
        API_GPU_H[d.name] = sum(sum(r["timings_sec"].get(k, 0) for k in ("finetune", "embed", "fit_linear"))
                                + r.get("refit_9_linear_sec", 0) for r in R) / 3600
    api_gpu_h = sum(API_GPU_H.values())
    base_gpu_h = sum(sum(json.loads(f.read_text())[s_]["sec"] for s_ in ("train", "validation", "test"))
                     for f in (RES / "baselines" / "qwen3-emb-0.6b-docs").glob("*.json")) / 3600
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
    lux_mlp_s, lux_emb_s = (sum(v[k] for v in LF.values()) / len(LF) for k in ("mlp_sec", "embed_sec"))
    q_fit = sum(q_emb.values()) / 3600 + q_probe_h / 3

    def refit_h(out):
        return sum(json.loads(f.read_text()).get("refit_9_linear_sec", 0) for f in (RES / "api" / out).glob("*.json")) / 3600
    f5, f6 = (sum(TRAIN[i]) - refit_h(API_OUT[i]) * 2 / 3 for i in (5, 6))  # 0.6B: n-grams in 2+ documents (row 6); 4B: row 7
    m_q, m_tf, m_ft = (sum(v.values()) / 8 if len(v) == 8 else float("nan") for v in (qwen, tfidf, ftx))
    m5 = mn(tv(sel("qwen3-emb-0.6b-bag-mf2")))
    # al.baselines2 (user, 2026-12-22): mean test score and mean seconds to train one seed
    B2 = {}
    for m_ in ("model2vec", "minilm", "vw", "xgboost", "naive-bayes"):
        R2 = [json.loads((RES / "probe" / m_ / f"{t}__{m_}.json").read_text()) for t in TASKS]
        B2[m_] = (sum(r["test"] for r in R2) / 8, sum(r["train_sec"] for r in R2) / 3600)
    m_m2v, m_mini, m_vw, m_xgb, m_nb = (B2[k][0] for k in ("model2vec", "minilm", "vw", "xgboost", "naive-bayes"))
    MAIN = [  # (method, what it is, mean, inference speed key, fit time cell, bold)
        ("Luxical-Two", "pretrained n-gram embedder, MLP head", lux_mean, "luxical-two",
         f'{per_task(lux_fit_h, "CPU") if lux_fit_h == lux_fit_h else "being timed"}<span class=pick>+ pretraining shared by all tasks</span>', False),
        ("Qwen3-Embedding-0.6B", "whole document, MLP head", m_q, "qwen3-emb-0.6b", per_task(q_fit, "H100"), False),
        ("MiniLM-L6", "small transformer, all weights fine-tuned", m_mini, "minilm", per_task(B2["minilm"][1], "H100"), False),
        ("Model2Vec", "static token embeddings, MLP head", m_m2v, "model2vec", per_task(B2["model2vec"][1], "CPU") + "<span class=pick>MLP head on one H100</span>", False),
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
            for n, _, m, k, _, _ in MAIN if n != "ilogs-classifier, 0.6B"]  # 0.6B dropped from Fig. 1 (user, 2026-12-19)
    fig_speed = (f'<figure id=fig-1 class=speed><div class=chart-desktop>{speed_fig(fpts)}</div>'
                 f'<figcaption><strong>Fig. 1.</strong> Classification score on the Luxical benchmarks against inference time per GB '
                 f'of text on 12 CPU cores (log scale), from <a href="#tab-0">Table 0</a>. ilogs-classifier classifies with its n-gram '
                 f'dictionary only. Hover over a point for its values.</figcaption></figure>{speed_anim(fpts)}')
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
    affil = _re.search(r'<a class="affil".*?</a>', tmpl, _re.S).group(0)  # the Voyage AI leaf and name
    blog_js = "".join(f"<script>{x}</script>" for x in _re.findall(r"<script>(.*?)</script>", tmpl, _re.S)
                      if "side-toc" in x or "revealFigure" in x)
    SECS = [("sec-1", "1. Introduction", 0), ("sec-2", "2. Comparison with Luxical", 0), ("sec-2-1", "2.1. Setup", 1),
            ("sec-2-2", "2.2. ilogs-classifier", 1), ("sec-2-3", "2.3. Timing", 1), ("sec-3", "3. Results: safety classifiers", 0), ("sec-3-1", "3.1. Improving ilogs-classifier", 1), ("sec-3-2", "3.2. Twice the training data", 1), ("sec-3-3", "3.3. The final model", 1),
            ("sec-4", "4. Conclusion", 0)]
    PAPER_LUX = dict(zip(TASKS, PAPER["Luxical-Two"]))
    lux_d = {t: lux[t] - PAPER_LUX[t] for t in TASKS}
    n_equal = sum(abs(round(lux[t], 3) - PAPER_LUX[t]) < 5e-4 for t in TASKS)
    max_d = max(abs(v) for v in lux_d.values())
    paper_mean = sum(PAPER_LUX.values()) / 8
    toc_top = "".join(f'<li><a href="#{i}">{t}</a></li>' for i, t, lvl in SECS if not lvl)
    toc_side = "".join(f'<li{" class=sub" if lvl else ""}><a href="#{i}">{t}</a></li>' for i, t, lvl in SECS)
    sec32_txt, _, bag_how = sec32.partition("<details><summary>How n-gram bag fine-tuning works</summary>")
    sec32_txt = sec32_txt.replace("main version of this report", "main version of this post")
    d_sp = dict_speedup
    _mib = lambda k: (S.get(k + "_cpu12") or {}).get("MiB_s", float("nan"))
    _m1 = lambda k: S[k + "_cpu1"]["MiB_s"]
    sp1_m2v, sp1_mini, sp1_tf, sp1_ft = (_m1(DK) / _m1(k) for k in ("model2vec", "minilm", "sklearn-tfidf", "fasttext"))
    sp_tf, sp_ft = _mib(DK) / _mib("sklearn-tfidf"), _mib(DK) / _mib("fasttext")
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
               "safety": safety_tabs(),
               "ngrams": ngram_bars(),
               "anim": anim_fig[anim_fig.index("<iframe"):anim_fig.index("<figcaption>")]}
    tables = {"safety": safety_table, "datasets": dataset_table, "main": lambda cap: _re.sub(r"<caption>.*?</caption>", lambda _m: f"<caption>{cap}</caption>", tab_main, count=1, flags=_re.S)}
    inserts = {"tab_notes": tab_paper, "cite": cite}
    nums = {k: v for k, v in locals().items() if isinstance(v, (int, float, str))} | safety_nums() | dict(
        sec_gb1=1024 / S[DK + "_cpu1"]["MiB_s"], qwen_days1=1024 / S["qwen3-emb-0.6b_cpu1"]["MiB_s"] / 86400)
    md_title, md_abstract, md_body = post_md.render((HERE / "post.md").read_text(encoding="utf-8"), nums, figures, tables, inserts)
    md_plain = _re.sub(r"<[^>]+>", "", md_title)
    SECS = post_md.toc(md_body)
    toc_top = "".join(f'<li><a href="#{i}">{t}</a></li>' for i, t, lvl in SECS if not lvl)
    toc_side = "".join(f'<li{" class=sub" if lvl else ""}><a href="#{i}">{t}</a></li>' for i, t, lvl in SECS)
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
#tab-2 td:first-child{{white-space:normal;min-width:9rem}} #tab-2 td.note{{min-width:13rem}} #tab-2 tr.main-row td{{background:rgba(28,126,214,.07)}} figure.anim iframe{{width:100%;aspect-ratio:960/590;border:0;display:block}} figure.speed svg,figure.safety svg{{display:block;margin:0 auto}} article code{{overflow-wrap:anywhere}} .side-toc li.sub{{font-size:inherit;color:inherit}} #tab-5 td:nth-child(2),#tab-5 th:nth-child(2){{text-align:right}}
{NGRAM_CSS}</style></head><body>
<nav class=topnav><a href="../index.html">&larr; All posts</a></nav>
<div class="layout">
<aside class="side-col"><div class="side-byline"><span class="authors"><a href="https://x.com/csinva">Chandan Singh</a></span>{affil}<time datetime="{POST_DATE}">{datetime.date.fromisoformat(POST_DATE).strftime("%b %-d, %Y")}</time></div>
<div class="side-sticky"><a class="gh" href="https://github.com/voyage-ai/ilogs">{gh_svg}<span>Code</span><span class="repo">voyage-ai/ilogs</span></a>
<nav class="side-toc" aria-label="Table of contents"><div class="side-toc-title">Contents</div><ol>{toc_side}</ol></nav></div></aside>
<article>
<!-- Generated by research/classify/report_01.py from post.md and results/: edit post.md, not this file. -->
<header class="abstract" aria-label="Abstract">
<h1>{md_title}</h1>
<p class="byline"><span class="authors"><a href="https://x.com/csinva">Chandan Singh</a></span>{affil}<time datetime="{POST_DATE}">{datetime.date.fromisoformat(POST_DATE).strftime("%b %-d, %Y")}</time><a class="gh" href="https://github.com/voyage-ai/ilogs">{gh_svg}<span>Code</span><span class="repo">voyage-ai/ilogs</span></a></p>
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


TABLE_ORDER = {0: 1, 15: 2, 14: 3} | {k: k + 90 for k in range(1, 14)}  # table number here -> number in order of appearance (90+: not in the post)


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
    "Model2Vec": ("model2vec", "https://github.com/MinishLab/model2vec", (
        "One fixed embedding per token, distilled from a transformer (potion-base-32M)", "An MLP head trained on the frozen vectors of each task")),
    "XGBoost": ("xgboost", "https://xgboost.readthedocs.io", ("Gradient boosted trees on TF-IDF of 20,000 word 1-2-grams",)),
    "Vowpal Wabbit": ("vw", "https://vowpalwabbit.org", ("Online linear model on hashed word 1-2-grams",)),
    "Naive Bayes": ("nb", "https://scikit-learn.org/stable/modules/naive_bayes.html", ("sklearn naive Bayes on counts of 100,000 word 1-2-grams",)),
}
FIG1_LEFT = ("TF-IDF", "Qwen3-Embedding-0.6B")  # labels left of the point, so that neighbors do not overlap
FIG1_FLOOR = 74.5  # lowest score on Fig. 1's axis; a method below it (naive Bayes) is drawn at the foot with its score


def speed_fig(points, small=False):
    """Fig. 1 (abstract), in the style of compress's Fig. 1: classification score (y) against inference time per GB on
    1 CPU core (x, log scale; user, 2026-12-21: 'redo Fig 1 to use the 1 core results'); ours as a circle in the main color, the
    other methods as translucent gray squares, dark for the strong baselines (user, 2026-12-21); a 'better' wash and pill in the
    top-left corner; hover cards. small: the phone chart. points: [(name, score x100, MiB/s, ours)]."""
    import math
    W, H, L, R, T, B = (335, 290, 46, 18, 16, 46) if small else (760, 330, 58, 24, 16, 50)
    fs, afs = (11, 11) if small else (12.5, 15)
    pts = [(n, y, 1024 / v, ours) for n, y, v, ours in points if v and v == v and y == y]
    lo, hi = math.log10(0.5), math.log10(1.2e7)
    ylo = max(FIG1_FLOOR, math.floor(min(p[1] for p in pts) * 2) / 2 - 0.5)
    yhi = math.ceil(max(p[1] for p in pts) * 2) / 2 + 0.5
    X = lambda t: L + (math.log10(t) - lo) / (hi - lo) * (W - L - R)
    Y = lambda v: T + (1 - (v - ylo) / (yhi - ylo)) * (H - T - B)
    o = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="Classification score against inference time per GB" '
         f'style="max-width:{W}px;font-size:{fs}px">']
    if not small:
        o.append(f'<defs><radialGradient id="better0" cx="{L}" cy="{T}" r="150" gradientUnits="userSpaceOnUse"><stop offset="0" '
                 f'stop-color="#1864ab" stop-opacity="0.10"/><stop offset="1" stop-color="#1864ab" stop-opacity="0"/></radialGradient></defs>'
                 f'<rect x="{L}" y="{T}" width="210" height="160" fill="url(#better0)"/>')
    ticks = [(1, "1 s"), (10, "10 s"), (60, "1 min"), (600, "10 min"), (3600, "1 h"), (86400, "1 d"), (864000, "10 d"), (8640000, "100 d")]
    for t, lab in ticks[::2] + ticks[-1:] if small else ticks:
        x = X(t)
        o.append(f'<line x1="{x:.1f}" y1="{T}" x2="{x:.1f}" y2="{H - B}" stroke="var(--track)"/>'
                 f'<text x="{x:.1f}" y="{H - B + (14 if small else 17)}" text-anchor="middle" fill="var(--text-3)">{lab}</text>')
    v = ylo
    while v <= yhi + 1e-9:
        y = Y(v)
        o.append(f'<line x1="{L}" y1="{y:.1f}" x2="{W - R}" y2="{y:.1f}" stroke="var(--track)"/>'
                 f'<text x="{L - 6}" y="{y + 4:.1f}" text-anchor="end" fill="var(--text-3)">{v:g}</text>')
        v += 0.5
    o.append(f'<text x="{(L + W - R) / 2:.0f}" y="{H - 8}" text-anchor="middle" font-size="{afs}" fill="var(--text-2)"><tspan font-weight="700" '
             f'fill="var(--text-1)">Inference time</tspan> per GB of text, 1 CPU core</text>'
             f'<text transform="translate({10 if small else 16} {(T + H - B) / 2:.0f}) rotate(-90)" text-anchor="middle" font-size="{afs}" '
             f'fill="var(--text-2)">Classification score</text>')
    for n, y, t, mine in pts:
        low = y < ylo
        cx, cy = X(t), Y(max(y, ylo + (0.22 if small else 0.17)))
        num = f"{n} \u00b7 score {y:.1f} \u00b7 {_dur(t)} per GB \u00b7 {1024 / t:,.3g} MiB/s on 1 core"
        dark = n in ("Luxical-Two", "Qwen3-Embedding-0.6B", "MiniLM-L6", "Model2Vec")
        c = "#495057" if dark else "#b4b9be"  # compress's NEURAL_GRAY and CLASSIC_GRAY
        r = 5 if small else 6
        mk = (f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r + 1}" fill="#1864ab" fill-opacity="0.55" stroke="#1864ab" stroke-width="1.5"/>' if mine else
              f'<rect x="{cx - r:.1f}" y="{cy - r:.1f}" width="{2 * r}" height="{2 * r}" fill="{c}" fill-opacity="0.55" stroke="{c}" '
              f'stroke-width="1.5" stroke-linejoin="round"/>')
        col = "#1864ab" if mine else "#34393e" if dark else "#818588"
        right = n in FIG1_LEFT
        lx, ly, anc = (max(cx, L + 62), cy - 14, "middle") if mine else (cx, cy + (18 if small else 22), "middle") if n == "fastText" else (cx - 12, cy + 4.5, "end") if right else (cx + 12, cy + 4.5, "start")
        lab = (f'<text data-lk="{SPEED_CARDS[n][0]}" x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anc}" fill="{col}" stroke="#fff" stroke-width="3" '
               f'stroke-linejoin="round" paint-order="stroke" font-weight="{700 if mine else 400}">{E(n)}{" (ours)" if mine and not small else ""}{f" ({y:.1f} \u2193)" if low else ""}</text>')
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
    cards["ilogs-safety"] = ["ilogs-classify (ours)", "https://github.com/csinva/imodelsX", [
        "Up to three n-gram dictionaries averaged into one, from Qwen3-Embedding 0.6B and 4B embeddings",
        "One model per category; no LLM at test time"]]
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
    T = [("Model2Vec", "{}", (0, 26, "middle", "pt")), 
         ("Luxical-Two", "{} faster", (4, -10, "middle", "line")), ("MiniLM-L6", "{} faster", (0, 22, "middle", "line")),
         ("Qwen3-Embedding-0.6B", "{} faster", (-14, 26, "end", "pt"))]
    T = [t for t in T if sp.get(t[0])]
    cfg = dict(top=top, targets=[[n, lab.format(fa.fmt(sp[top] / sp[n]))] for n, lab, _ in T], offsets=[o for *_, o in T],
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
