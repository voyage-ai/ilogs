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
SAFETY_JOBS = "2703321"  # Slurm jobs still training safety classifiers (status line of Sec. 3)
SAFETY_METHODS = [  # (key, results/safety/<dir>, column name, speed key of Table 1)
    ("tfidf", "tfidf", "TF-IDF", "sklearn-tfidf"), ("fasttext", "fasttext", "fastText", "fasttext"),
    ("luxical-two", "luxical-two", "Luxical-Two", "luxical-two"),
    ("auglinear-0.6b", "auglinear-0.6b", "Aug-Linear, 0.6B", "auglinear-dict"),
    ("auglinear-4b", "auglinear-4b", "Aug-Linear, 4B", "auglinear-dict-mf1")]
SAFETY_NAMES = {"cyber": "Offensive cyber", "phishing_scams": "Phishing and scams", "jailbreak": "Jailbreaks",
                "toxicity": "Toxicity", "psych_safety": "Psychological safety", "high_stakes_advice": "High-stakes advice",
                "prompt_injection": "Prompt injection", "pii": "Personal data (PII)", "sexual_minors": "Sexual content, minors"}


CAP_WORDS = 64
CAP_METHODS = [("tfidf", "tfidf", "TF-IDF", None), ("fasttext", "fasttext", "fastText", None),
               ("luxical-two", "luxical-two", "Luxical-Two", None),
               ("auglinear-0.6b-full", "auglinear-0.6b-full", "Aug-Linear, 0.6B", None)]


def metric_table(R, methods, cats, tid, caption):
    """Safety table: AUROC then AUPRC (x100) per category and method (diff vs TF-IDF), unweighted means, and the
    inference throughput on the eval sets (all categories' eval MiB / scoring seconds, measured inside each run)."""
    def res(m, c):
        f = R / m / f"{c}.json"
        return json.loads(f.read_text()) if f.exists() else None
    head = "".join(f"<th class=num>{n}</th>" for _, _, n, _ in methods)
    out = []
    for metric, title in (("auroc", "AUROC (x100)"), ("auprc", "AUPRC (x100); in parentheses after the category: share of positives")):
        out.append(f'<tr class=sep><td colspan={len(methods) + 1}>{title}</td></tr>')
        vals = {k: [] for k, *_ in methods}
        for c in cats:
            ref = res("tfidf", c)
            pr = next((r["pos_rate"] for r in (res(d, c) for _, d, _, _ in methods) if r and "pos_rate" in r), None)
            name = SAFETY_NAMES[c] + (f' <span class=note>({100 * pr:.0f}%)</span>' if metric == "auprc" and pr is not None else "")
            cells = f"<td>{name}</td>"
            for k, d, _, _ in methods:
                r = res(d, c)
                if not r or metric not in r:
                    cells += f'<td class=num>{"running" if r is None else "&ndash;"}</td>'
                    continue
                v = r[metric]
                vals[k].append(v)
                ok_ref = ref is not None and metric in ref
                cells += f'<td class=num>{100 * v:.1f}{"" if d == "tfidf" or not ok_ref else dd(100 * v, 100 * ref[metric], 1)}</td>'
            out.append(f"<tr>{cells}</tr>")
        m_ref = sum(vals["tfidf"]) / len(cats) if len(vals["tfidf"]) == len(cats) else None
        mc = ""
        for k, *_ in methods:
            if len(vals[k]) == len(cats):
                m = sum(vals[k]) / len(cats)
                mc += f'<td class=num>{100 * m:.1f}{"" if k == "tfidf" or m_ref is None else dd(100 * m, 100 * m_ref, 1)}</td>'
            else:
                mc += "<td class=num></td>"
        out.append(f"<tr class=mean><td>Mean</td>{mc}</tr>")
    sc = ""
    for k, d, _, _ in methods:
        rs = [res(d, c) for c in cats]
        if all(r and "eval_sec" in r for r in rs):
            v = sum(r["eval_mib"] for r in rs) / sum(r["eval_sec"] for r in rs)
            sc += f'<td class=num>{v:,.0f}</td>' if v >= 100 else f'<td class=num>{v:.1f}</td>' if v >= 1 else f'<td class=num>{v:.2f}</td>'
        else:
            sc += "<td class=num>&ndash;</td>"
    out.append(f"<tr class=mean><td>Inference, MiB/s</td>{sc}</tr>")
    return (f'<div class=wide><table id={tid} class=abl><caption>{caption}</caption><tr><th>category</th>{head}</tr>'
            f'{"".join(out)}</table></div>')


def safety_section():
    """Sec. 3: safety classifiers (sc/), from results/safety/data_stats.json and results/safety/<method>/<category>.json."""
    import sys as _sys
    _sys.path.insert(0, str(HERE))
    from sc.sources import license_family
    R = RES / "safety"
    stats = json.loads((R / "data_stats.json").read_text())
    cats = [c for c in SAFETY_NAMES if c in stats]

    def res(m, c):
        f = R / m / f"{c}.json"
        return json.loads(f.read_text()) if f.exists() else None

    def unseen(c, r):  # flagged share of eval positives from datasets with no split in training
        fams = {license_family(x) for x in stats[c]["train"]}
        ps = [(v["flagged"], v["n_pos"]) for src, v in r["per_source"].items() if "n_pos" in v and license_family(src) not in fams]
        n = sum(k for _, k in ps)
        return sum(f * k for f, k in ps) / n if n else float("nan")

    k_ = lambda n: f"{n / 1000:.1f}k" if n >= 1000 else f"{n}"
    S = speeds()
    head = "".join(f'<th class=num>{n}</th>' for _, _, n, _ in SAFETY_METHODS)
    rows, ff_rows, au_rows, done = [], [], [], {k: 0 for k, *_ in SAFETY_METHODS}
    means = {k: [] for k, *_ in SAFETY_METHODS}
    for c in cats:
        st = stats[c]
        cells = f'<td>{SAFETY_NAMES[c]}</td><td class=num>{k_(st["eval_unseen_source_pos"])}</td>'
        ff = (f'<td>{SAFETY_NAMES[c]}</td><td class=num>{k_(st["train_total"]["pos"])} / {k_(st["train_total"]["neg"])}</td>'
              f'<td class=num>{k_(st["eval_total"]["pos"])} / {k_(st["eval_total"]["neg"])}</td>')
        au = f'<td>{SAFETY_NAMES[c]}</td>'
        ref = res("tfidf", c)
        for k, d, _, _ in SAFETY_METHODS:
            r = res(d, c)
            if not r:
                cells += f'<td class=num>{"&ndash;" if k in ("tfidf", "fasttext") else "running"}</td>'
                ff += '<td class=num>&ndash;</td>'
                au += f'<td class=num>{"&ndash;" if k in ("tfidf", "fasttext") else "running"}</td>'
                continue
            done[k] += 1
            u, ru = unseen(c, r), unseen(c, ref)
            means[k].append((r["auroc"], u, r["false_flags"]))
            isref = d == "tfidf"
            cells += f'<td class=num>{"&ndash;" if u != u else f"{100 * u:.0f}%"}{"" if isref or u != u else dd(100 * u, 100 * ru, 0)}</td>'
            ff += f'<td class=num>{100 * r["false_flags"]:.1f}%</td>'
            au += f'<td class=num>{100 * r["auroc"]:.1f}{"" if isref else dd(100 * r["auroc"], 100 * ref["auroc"], 1)}</td>'
        rows.append(f"<tr>{cells}</tr>")
        ff_rows.append(f"<tr>{ff}</tr>")
        au_rows.append(f"<tr>{au}</tr>")

    def mean_of(k, i):
        v = [x[i] for x in means[k] if x[i] == x[i]]
        return sum(v) / len(v) if len(means[k]) == len(cats) and v else None
    fl = lambda v, f: "" if v is None else f(v)
    mrow = ('<tr class=mean><td>Mean</td><td></td>' + "".join(
        f'<td class=num>{fl(mean_of(k, 1), lambda v: f"{100 * v:.0f}%")}</td>' for k, *_ in SAFETY_METHODS) + '</tr>')
    ref_m = mean_of("tfidf", 0)
    arow = ('<tr class=mean><td>Mean</td>' + "".join(
        f'<td class=num>{fl(mean_of(k, 0), lambda v: f"{100 * v:.1f}" + ("" if k == "tfidf" or ref_m is None else dd(100 * v, 100 * ref_m, 1)))}</td>'
        for k, *_ in SAFETY_METHODS) + '</tr>')

    def spd_cell(sk):
        v = (S.get(sk + "_cpu12") or {}).get("MiB_s")
        return "&ndash;" if not v else f"{v:,.0f}" if v >= 100 else f"{v:.1f}"
    srow = ('<tr class=mean><td>MiB/s, 12 cores</td>' + "".join(
        f'<td class=num>{spd_cell(sk)}</td>' for *_, sk in SAFETY_METHODS) + '</tr>')
    ffm = '<tr class=mean><td>Mean</td><td></td><td></td>' + "".join(
        f'<td class=num>{fl(mean_of(k, 2), lambda v: f"{100 * v:.1f}%")}</td>' for k, *_ in SAFETY_METHODS) + "</tr>"
    names = "".join(f"<th class=num>{n}</th>" for _, _, n, _ in SAFETY_METHODS)
    common = ('Parentheses: difference from TF-IDF (blue higher, red lower). AUROC ignores how rare positives are; AUPRC (average '
              'precision) rewards ranking the positives on top and drops when many negatives outscore them, so it is the stricter '
              'metric when positives are few (a random model scores the share of positives, given after each category name). Mean: '
              'unweighted over categories. Inference: throughput when scoring all eval sets (MiB of text per second, after a '
              'warm-up; each method on its own 12 CPU cores of one node, all methods in the same Slurm job; Luxical-Two\'s MLP head '
              'on one H100).')
    table = (metric_table(R, SAFETY_METHODS, cats, "tab-8",
             f'<strong>Table 8.</strong> Safety classifiers, one binary model per category, on full texts. Metrics on the '
             f'category\'s eval set, violations against benign prompts. Eval sets hold only text the models never fit on: the test '
             f'splits of the training datasets plus datasets with no split in training (FORTRESS, HarmBench, HateCheck, AILuminate '
             f'and others); training rows that duplicate or nearly duplicate an eval row are removed. {common} Data sizes, recall '
             f'on unseen datasets and false flags: <a href="#tab-8-notes">\u00a7Table 8 notes</a>.')
             + f'<details class=more id=tab-8-notes><summary>\u00a7Table 8 notes: data sizes, recall on unseen datasets and false flags</summary>'
             f'<p class=note>Recall on unseen datasets: share of the eval violations from datasets with no training split (count in '
             f'"new") that each model flags at a fixed threshold, the one that flags 2% of held-out benign training prompts (a tenth '
             f'of every training dataset); parentheses: difference from TF-IDF.</p>'
             f'<div class=wide><table><tr><th>category</th><th class=num>new</th>{names}</tr>{"".join(rows)}{mrow}</table></div>'
             f'<p class=note>Train and eval: positives / negatives after deduplication. False flags: share of eval negatives flagged '
             f'at the same threshold (ordinary chat, look-alike benign prompts such as XSTest and OR-Bench, and clean twins of injected '
             f'or PII documents).</p>'
             f'<div class=wide><table><tr><th>category</th><th class=num>train</th><th class=num>eval</th>'
             f'{"".join(f"<th class=num>false flags, {n}</th>" for _, _, n, _ in SAFETY_METHODS)}</tr>'
             f'{"".join(ff_rows)}{ffm}</table></div></details>')
    table_cap = metric_table(RES / f"safety_cap{CAP_WORDS}", CAP_METHODS, cats, "tab-9",
        f'<strong>Table 9.</strong> The same comparison with every method given the same data: each training and eval text '
        f'cut to its first {CAP_WORDS} words, for all methods. Aug-Linear fine-tunes on every n-gram of each (cut) text, the '
        f'same text the baselines fit on, instead of 64 sampled n-grams, and its dictionary keeps every training n-gram '
        f'(rare ones included). {common}')
    left = [n for k, _, n, _ in SAFETY_METHODS if done[k] < len(cats)]
    status = ("All methods are done for all categories." if not left else
              f"Still running in Slurm jobs {SAFETY_JOBS}: {', '.join(f'{n} ({done[k]} of {len(cats)} categories done)' for k, _, n, _ in SAFETY_METHODS if done[k] < len(cats))}.")
    return f"""
<h2 id=sec-3>3. Results: safety classifiers</h2>
<p>We train the fast classifiers of <a href="#tab-0">Table 0</a> (TF-IDF, fastText, Luxical-Two with its MLP head, and
Aug-Linear with Qwen3-Embedding-0.6B and 4B) for {len(cats)} safety categories, modelled on the monitors of
<a href="https://www.goodfire.com/research/kimi-k3-1-monitors">Goodfire's Kimi K3.1 card</a>: offensive cyber, phishing and scams,
jailbreaks, toxicity, psychological safety, high-stakes advice, prompt injection, personal data and sexual content involving minors.
Data come only from openly licensed datasets (CC-BY, CC-BY-SA, CC0, MIT, Apache-2.0, ODC-BY), from
<a href="https://huggingface.co/datasets/nvidia/Aegis-AI-Content-Safety-Dataset-2.0">Aegis 2.0</a>,
<a href="https://huggingface.co/datasets/allenai/wildguardmix">WildGuardMix</a>,
<a href="https://huggingface.co/datasets/allenai/wildjailbreak">WildJailbreak</a>,
<a href="https://github.com/meta-llama/PurpleLlama/tree/main/CybersecurityBenchmarks">CyberSecEval</a> and others.
Every eval set includes datasets that no training split comes from (FORTRESS, HarmBench, DistressBench, InjecAgent, Gretel PII,
HateCheck, AILuminate), and training rows that nearly duplicate an eval row are removed.</p>
{table}
<p>Long texts make the comparison uneven: the baselines fit on every word, while Aug-Linear fine-tunes on 64 n-grams sampled
from each text. For a first controlled comparison, <a href="#tab-9">Table 9</a> cuts every text to its first {CAP_WORDS} words
for all methods and fine-tunes Aug-Linear on all n-grams of each cut text.</p>
{table_cap}
<ul>
<li><b>Status</b>: {status} Next: a fine-tuned small
transformer as a reference, and synthetic training pairs written by Claude Sonnet for the thin categories (high-stakes advice,
psychological safety, cyber), kept out of every eval set; a pilot of 100 pairs is done.</li>
<li><b>Hard cases</b>: on datasets the models never saw, many violations go unflagged at a threshold with 2% false flags (<a href="#tab-8-notes">\u00a7Table 8 notes</a>): lexical models flag few
FORTRESS jailbreaks, HarmBench cyber requests or agent tool-output injections. A length-only control reaches AUROC 73-81 on several
categories but flags almost nothing at this threshold.</li>
</ul>
"""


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
         "<b>sum</b> of its n-gram embeddings (as in the Aug-Linear paper); a linear model is trained on it with learning rate 1e-2 "
         "(the value Luxical's probe uses for its MLP head).", row1, None, False),
        ("mean pooling", "Divide the sum by the document's number of n-grams (<b>mean</b>), so long documents no longer get "
         "larger feature values. Still one coefficient per n-gram.", col_vals(P, (api("qwen3-emb-0.6b"), "linear__len")), None, False),
        ("learning rate per task", "Train the linear model with learning rates 1e-2, 3e-3 and 1e-3, and keep, for each task, "
         "the one with the best validation score (shown under each task).", tv(sel("qwen3-emb-0.6b")), picks(sel("qwen3-emb-0.6b")), False),
        ("fine-tune on documents", "Before embedding the n-grams, fine-tune the encoder on the task's train documents (whole "
         "documents truncated to 256 tokens, last-token pooling as for the n-grams, and a linear layer, one epoch at learning rate 3e-5), as in the Aug-Linear paper. Learning rate chosen as in row 3.",
         tv(sel("qwen3-emb-0.6b-ft")), picks(sel("qwen3-emb-0.6b-ft")), False),
        ("fine-tune on n-gram bags", "Instead of row 4, fine-tune the encoder as an Aug-Linear model: for each train document, "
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

    SHORT = ["Qwen3-Embedding-0.6B off the shelf; document = <strong>sum</strong> of its n-gram embeddings (as in the Aug-Linear paper); learning rate 1e-2",
             "<strong>Mean</strong> instead of sum, so long documents do not get larger features",
             "Learning rate 1e-2, 3e-3 or 1e-3, <strong>picked per task</strong> on validation",
             "<strong>Fine-tune</strong> the encoder on the task's documents first (as in the Aug-Linear paper)",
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
            t2.append(('<tr class=sep><td colspan=4>Aug-Linear, one change per row</td></tr>' if k == 0 else '')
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
    tab6 = (f'<div class=wide><table id=tab-4 class=abl><caption><strong>Table 4.</strong> From a plain Aug-Linear model (row 1) to the main '
            f'version (row 7), one change per row, next to the baselines. Mean test score over the 8 tasks (diff against Luxical-Two in '
            f'parentheses; blue higher, red lower) and fit time per task (mean over the tasks; for Aug-Linear split into fine-tuning + '
            f'n-gram embedding + linear-model fits). Learning rates are picked per task on validation and only test scores are shown. '
            f'Per-task scores: §Table 4 notes.</caption><thead><tr><th>Method</th><th class=cr>Mean score</th><th>Fit time per task</th>'
            f'<th style="text-align:left">What changes</th></tr></thead><tbody>{"".join(t2)}</tbody></table></div>'
            f'<details class=more><summary>§Table 4 notes: scores per task, and how fit time is counted</summary>'
            f'<p class=note>Each task is fit separately, from the base encoder, with nothing shared between tasks; times count the '
            f'train split only. Counting and tokenizing the n-grams on CPU adds {count_min / 8:.1f} min per task. Linear fits include all '
            f'learning rates and 3 seeds. Luxical-Two\'s per-task fit is its MLP probes ({lux_probe_h * 60 / 8:.1f} H100 minutes) plus '
            f'embedding the train documents on CPU ({lux_train_min / 8:.1f} min on 12 cores); the paper does not report the cost of its '
            f'pretraining (distilling four embedding models over 500M documents, once for all tasks), which we estimate at roughly '
            f'600-1,200 H100 GPU-hours. The paper reports no training times for its baselines, so they were rerun here and timed. '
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
    sec32 = f"""<p><a href="#tab-4">Table 4</a> builds the Aug-Linear model up one change at a time and compares it with Luxical-Two
and the baselines of the Luxical 2.0 paper, which we reran to time their training.</p>
<p><strong>Mean pooling and a tuned learning rate.</strong> Summing n-gram embeddings, as in the original Aug-Linear paper, gives
long documents larger features; taking the mean instead and picking the learning rate per task on validation lifts
Qwen3-Embedding-0.6B from {mn(row1):.3f} to {s06:.3f}.</p>
<p><strong>Fine-tuning on n-gram bags.</strong> Fine-tuning the encoder on whole documents, as in the Aug-Linear paper, gives
{sft:.3f}. Fine-tuning it as the Aug-Linear model itself, on bags of sampled n-grams, gives {sbag:.3f}, better on {bag_better}.</p>
<p><strong>A larger encoder.</strong> With Qwen3-Embedding-4B the same recipe reaches <b>{main_m or float('nan'):.3f}</b>, against
{lux_mean:.3f} for Luxical-Two. Off the shelf, larger encoders help less ({s06:.3f} for 0.6B, {s4:.3f} for 4B, {s8:.3f} for 8B).{s8bag}</p>
<details><summary>How n-gram bag fine-tuning works</summary><ul>
<li>For each training document, 64 n-grams are drawn with replacement in proportion to their counts, so the mean of their
embeddings is an unbiased estimate of the mean-pooled Aug-Linear feature. Each n-gram is embedded alone (last-token pooling
after the end-of-text token, as at inference), the 64 vectors are averaged and a linear layer gives the logits; the encoder
and the layer are trained end to end with the same loss and optimizer settings as document fine-tuning (AdamW, lr 5e-5 for
0.6B and 3e-5 for 4B, 128 documents per step, one pass over the train split; small train sets get at least 600 steps, each
pass resampling the n-grams). The layer is then discarded and the fine-tuned encoder embeds every n-gram as before.</li>
<li>Throughput: the distinct n-grams of a batch are embedded once each, packed into rows of 16 tokens with a block-diagonal
attention mask; 4B uses 8-bit AdamW and activation checkpointing to fit one GPU.</li></ul></details>"""

    rows += grp("lin", "Aug-Linear, linear model (one coefficient per n-gram)", g_lin)
    tab2 = (f'<div class=wide><table id=tab-2 class=abl><caption><strong>Table 2.</strong> Test scores on the 8 Luxical 2.0 tasks (Gini for '
            f'FineWeb-Edu, macro-F1 for single-label, micro-F1 for multilabel tasks; mean of 3 seeds). Shaded row: our Luxical-Two '
            f'run with the paper\'s protocol; every diff in parentheses is against it (blue higher, red lower). "paper" rows are '
            f'copied from Luxical 2.0 Table 2. Aug-Linear rows: encoder, <i>base</i> (off the shelf) or <i>fine-tuned</i> (on '
            f'that task\'s train split), and how the n-gram embeddings are pooled: <i>sum</i> (as in the Aug-Linear paper), '
            f'<i>mean</i> (sum divided by the number of n-grams, still one coefficient per n-gram), <i>sum, L2</i> (unit-norm '
            f'document vector), <i>TF-IDF, L2</i> (each n-gram weighted by sublinear tf &times; train idf, as Luxical does). '
            f'Features are standardized on train. The Aug-Linear block shows its best configuration by mean; click + to show all of them. All Aug-Linear rows use '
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
             ("auglinear-dict", "Aug-Linear, n-grams in 2+ documents", "imodelsx.auglinear.fastdict (default)"),
             ("auglinear-dict-mf1", "Aug-Linear, every train n-gram", "imodelsx.auglinear.fastdict, min_frequency=1"),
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
            f'FineWeb-Edu train in the same job (not timed). The Aug-Linear dictionary (exact against a plain Python tokenizer and dict on all '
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
                 + crow("Aug-Linear n-gram dictionary (ours)", d1, d12, "§Table 3"))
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
            'a train document (Aug-Linear drops these at test time).</caption><tr><th>task</th><th>labels</th><th>type</th><th>train / val / test</th>'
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
        cls = "" if rel is None else "dd pos" if rel > 1 else "dd neg"  # blue faster than Luxical-Two, red slower
        rtxt = ("" if rel is None else f' <span class="{cls}">({rel:.0f}x)</span>' if rel >= 2 else f' <span class="{cls}">({rel:.2f}x)</span>'
                if rel >= 0.01 else f' <span class="{cls}">({rel:.4f}x)</span>')
        vt = f"{v:,.0f}" if v >= 100 else f"{v:.1f}" if v >= 1 else f"{v:.2f}" if v >= 0.1 else f"{v:.2g}"
        return f'<td class=num title="{(S.get(k) or {}).get("docs", 0):,} documents timed">{vt}{rtxt}</td>'

    def per_task(h_total, unit):  # total over 8 tasks (hours) -> mean per task
        h = h_total / 8
        return f"{h:.1f} {unit}-h" if h >= 1 else f"{h * 60:.0f} {unit}-min" if h * 60 >= 1 else f"{h * 3600:.0f} {unit}-s"

    q_fit = sum(q_emb.values()) / 3600 + q_probe_h
    f5, f6 = sum(TRAIN[5]), sum(TRAIN[6])  # 0.6B: n-grams in 2+ documents (row 6); 4B: row 7
    m_q, m_tf, m_ft = (sum(v.values()) / 8 if len(v) == 8 else float("nan") for v in (qwen, tfidf, ftx))
    m5 = mn(tv(sel("qwen3-emb-0.6b-bag-mf2")))
    MAIN = [  # (method, what it is, mean, inference speed key, fit time cell, bold)
        ("Luxical-Two", "pretrained n-gram embedder, MLP head", lux_mean, "luxical-two",
         f'{per_task(lux_probe_h, "H100")} + {per_task(lux_train_min / 60, "CPU")}<span class=pick>+ pretraining shared by all tasks<br>(~600-1,200 H100-h, once)</span>', False),
        ("Qwen3-Embedding-0.6B", "whole document, MLP head", m_q, "qwen3-emb-0.6b", per_task(q_fit, "H100"), False),
        ("sklearn TF-IDF", "word 1-2-grams, linear model", m_tf, "sklearn-tfidf", per_task(sum(tf_sec.values()) / 3600, "CPU"), False),
        ("fastText", "word bigrams, linear model", m_ft, "fasttext", per_task(sum(ftx_sec.values()) / 3600, "CPU"), False),
        ("Aug-Linear, 0.6B", "Qwen3-Embedding-0.6B n-grams, dictionary", m5, "auglinear-dict", per_task(f5, "H100"), False),
        ("Aug-Linear, 4B", "Qwen3-Embedding-4B n-grams, dictionary", main_m or float("nan"), "auglinear-dict-mf1", per_task(f6, "H100"), True),
    ]
    mrows = "".join(
        f'<tr{" class=ref" if i == 0 else ""}><td>{"<b>" + n + "</b>" if bold else n}<span class=pick>{what}</span></td>'
        f'<td class=num><b>{100 * m:.1f}</b>{"" if i == 0 else dd(100 * m, 100 * lux_mean, 1)}</td>{mib_cell(k + "_cpu12", "luxical-two_cpu12")}'
        f'{mib_cell(k + "_cpu1", "luxical-two_cpu1")}<td class=num>{fit}</td></tr>'
        for i, (n, what, m, k, fit, bold) in enumerate(MAIN))
    lxs = S.get("luxical-two_cpu12") or {}
    tab_main = (f'<div class=wide><table id=tab-0 class="abl main"><caption><strong>Table 0.</strong> Classification score: the paper\'s mean over its 8 '
                f'tasks of each task\'s test metric (Gini for FineWeb-Edu, Macro-F1 for the 4 multiclass tasks, Micro-F1 for the 3 '
                f'multilabel tasks), times 100 (diff against Luxical-Two in parentheses; blue higher, red lower); inference throughput in MiB/s '
                f'of raw text, as in the paper\'s Table 9 (its speed corpus: {E(lxs.get("corpus", "the first 100,000 FineWeb sample-10BT documents"))}, '
                f'{lxs.get("MiB", 0):.0f} MiB; text to per-document output; 12 physical cores or 1 core; all methods in one job on one '
                f'machine; on 12 cores Luxical-Two, TF-IDF and fastText run as the faster of their own threads or 12 single-thread processes; speedup over '
                f'Luxical-Two in parentheses, blue faster, red slower; comparison with the paper: <a href="#tab-0-notes">\u00a7Table 0 notes</a>); and fit time per task, mean over the 8 tasks (each task is fit '
                f'separately; H100 hours or CPU minutes on 12 cores). Both Aug-Linear rows classify with the n-gram dictionary only; the '
                f'0.6B dictionary keeps the n-grams seen in 2+ train documents, the 4B dictionary every train n-gram. Setup: '
                f'<a href="#sec-2">Sec. 2</a>.</caption>'
                f'<tr><th>method</th><th class=num>score</th><th class=num>MiB/s, 12 cores</th><th class=num>MiB/s, 1 core</th>'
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
    SECS = [("sec-1", "1. Introduction", 0), ("sec-2", "2. Methods", 0), ("sec-2-1", "2.1. Benchmark", 1),
            ("sec-2-2", "2.2. Aug-Linear", 1), ("sec-2-3", "2.3. Timing", 1), ("sec-3", "3. Results: safety classifiers", 0),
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
    gh_svg = ('<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 '
              '0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 '
              '1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 '
              '.67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 '
              '2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-'
              '3.58-8-8-8z"/></svg>')
    anim_src = (HERE / "figs" / "ngram_dictionary.html").read_text().replace("background: #f8f9fa;", "background: transparent;")
    anim_fig = (f'<figure id=fig-1 class=anim><iframe title="How Aug-Linear builds its n-gram dictionary" loading=lazy '
                f'srcdoc="{html.escape(anim_src, quote=True)}"></iframe><figcaption><strong>Fig. 1.</strong> How Aug-Linear builds its n-gram dictionary. (1) The LLM is fine-tuned on the labeled texts of the task, so that the embeddings of n-grams that signal the same label move together. (2) It embeds each word 1-2-gram of the training texts, and the weights <i>w</i> of the fitted linear model turn each vector into one score: the dictionary. (3) New text is classified by adding up the scores of its n-grams, with no LLM. Vectors and scores are illustrative.</figcaption></figure>')

    return f"""<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Way faster CPU text classification by using LLM embeddings only during training</title>
<link rel=stylesheet href="../compress/reports/theme.css">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin><link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Lato:ital,wght@0,400;0,700;0,900;1,400&amp;display=swap">
<style>{blog_css}
.wide{{overflow-x:auto}} .note{{color:var(--text-2)}} p.note{{font-size:.85rem}} .sub{{color:var(--text-3);font-size:.85em;font-weight:400}}
table.abl{{font-size:.82rem}} table.abl caption{{white-space:normal}} table.abl td.note{{white-space:normal;min-width:14rem;font-size:.95em}}
table.abl .pick{{display:block;font-size:.72em;color:var(--text-3);white-space:nowrap;font-weight:400;font-style:normal}}
table.abl td.fit{{text-align:right}} table.abl td.cr .dd{{margin-left:.15rem}} table.abl tr.sep td{{background:#f3f6fa;text-align:left;font-weight:600}}
table.abl tr.grp td{{background:rgba(28,126,214,.05)}} #tab-1 td:first-child{{white-space:normal;max-width:17rem}}
table.main{{margin:.4rem auto .2rem;background:white;border-radius:8px}} table.main td:first-child{{white-space:normal}}
table.main tr:last-child td{{background:rgba(28,126,214,.07)}} td.num,th.num{{text-align:right}} table.abl td.cr,table.abl th.cr{{text-align:right}}
#tab-2 td:first-child{{white-space:normal;min-width:9rem}} #tab-2 td.note{{min-width:13rem}} #tab-2 tr.main-row td{{background:rgba(28,126,214,.07)}} figure.anim iframe{{width:100%;aspect-ratio:960/590;border:0;display:block}} figure.anim figcaption{{font-weight:400}} #tab-5 td:nth-child(2),#tab-5 th:nth-child(2){{text-align:right}}
</style></head><body>
<nav class=topnav><a href="../index.html">&larr; All posts</a> &middot; <a href="../compress/reports/index.html">All reports</a></nav>
<div class="layout">
<aside class="side-col"><div class="side-byline"><span class="authors"><a href="https://x.com/csinva">Chandan Singh</a></span><time datetime="{tz[:10]}">{datetime.date.fromisoformat(tz[:10]).strftime("%b %-d, %Y")}</time></div>
<div class="side-sticky"><a class="gh" href="https://github.com/voyage-ai/ilogs">{gh_svg}<span>Code</span><span class="repo">voyage-ai/ilogs</span></a>
<nav class="side-toc" aria-label="Table of contents"><div class="side-toc-title">Contents</div><ol>{toc_side}</ol></nav></div></aside>
<article>
<!-- Generated by research/classify/report_01.py from results/: edit the script, not this file. -->
<header class="abstract" aria-label="Abstract">
<h1>Way faster CPU text classification by using LLM embeddings only during training</h1>
<p class="byline"><span class="authors"><a href="https://x.com/csinva">Chandan Singh</a></span><time datetime="{tz[:10]}">{datetime.date.fromisoformat(tz[:10]).strftime("%b %-d, %Y")}</time><a class="gh" href="https://github.com/voyage-ai/ilogs">{gh_svg}<span>Code</span><span class="repo">voyage-ai/ilogs</span></a></p>
<p class="box">Small CPU models such as <a href="https://arxiv.org/abs/2612.17639">Luxical 2.0</a> make text classification cheap at scale by
learning fast n-gram embeddings. We revisit <a href="https://www.nature.com/articles/s41467-023-43713-1">Aug-Linear</a>, which uses an LLM
to embed each n-gram seen in training and fits a linear model on top; the model reduces to one score per n-gram, so at test time it is a
dictionary lookup with no LLM at all.</p>
<ul>
<li>On Luxical 2.0's 8 classification tasks, Aug-Linear with Qwen3-Embedding-4B scores {100 * (main_m or float('nan')):.1f} (Luxical-Two: {100 * lux_mean:.1f}, out of 100) and
classifies text {d_sp:.0f}x faster on 12 CPU cores ({dict_speedup1:.0f}x on 1 core)</li>
<li>Fitting a task takes {f6 / 8:.1f} H100 GPU-hours on average with the 4B encoder, or {f5 / 8 * 60:.0f} minutes with 0.6B (score {100 * m5:.1f}); the code is in
<a href="https://github.com/csinva/imodelsX">imodelsX</a></li>
</ul>
{tab_main}
{tab_paper}
<div class="cta-row"><nav class="contents" aria-label="Table of contents"><strong>Contents</strong><ol>{toc_top}</ol></nav></div>
</header>

<h2 id=sec-1>1. Introduction</h2>
<p><a href="https://arxiv.org/abs/2612.17639">Luxical 2.0</a> (DatologyAI, Dec. 2026) classifies text on a CPU by embedding it with
Luxical-Two, a table of subword n-gram embeddings distilled from four transformer embedding models, followed by an MLP head. It is much
faster than a transformer encoder at nearly the same accuracy. <a href="https://www.nature.com/articles/s41467-023-43713-1">Aug-Linear</a>
(Singh et al., Nat. Commun. 2023) reaches a similar place from the other side: it embeds each n-gram with an LLM and fits a linear model,
which reduces to one score per n-gram (<a href="#fig-1">Fig. 1</a>). At test time it is a dictionary lookup, with no LLM. We run it on the
Luxical 2.0 benchmark, recreated exactly, and compare accuracy, speed and fit time (<a href="#tab-0">Table 0</a>).</p>
{anim_fig}

<h2 id=sec-2>2. Methods</h2>
<h3 id=sec-2-1>2.1. Benchmark</h3>
<p>We recreate the evaluation of <a href="https://arxiv.org/abs/2612.17639">Luxical 2.0</a> (its Appendix D) with the code of the
<a href="https://github.com/datologyai/luxical">luxical repo</a>:</p>
<ul>
<li><b>Tasks</b>: its 8 classification tasks (Binarized FineWeb-Edu, Amazon Products, arXiv Subject, Language ID, Programming Language ID,
Book Genres, GoEmotions, StackOverflow Tags), built with its unmodified prepare scripts; train, validation and test sizes match its
Table 10. StackOverflow Tags is rebuilt from a public copy of StackSample
(<a href="https://huggingface.co/datasets/mikex86/stackoverflow-posts">mikex86/stackoverflow-posts</a>).</li>
<li><b>Metrics</b>: test Gini for FineWeb-Edu, macro-F1 for single-label and micro-F1 for multi-label tasks (threshold tuned on
validation), mean of 3 seeds, through its <code>embeval</code> package.</li>
<li><b>Luxical-Two</b>: <a href="https://huggingface.co/DatologyAI/luxical-two">DatologyAI/luxical-two</a> embeds each document (256-d),
then a 2-layer ReLU MLP (width 384, AdamW, learning rate 1e-2, batch 4,096, early stopping on validation loss with patience 10) is
trained on the frozen vectors, as in its Appendix D.1.</li>
<li><b>Check</b>: our Luxical-Two scores equal the paper's Table 2 on {n_equal} of the 8 tasks and are within {100 * max_d:.1f} points (out of 100) on all of them
(mean {100 * lux_mean:.1f}, paper {100 * paper_mean:.1f}).</li>
<li><b>Baselines</b>: sklearn TF-IDF, fastText and Qwen3-Embedding-0.6B with an MLP head, rerun with the settings of the luxical repo
to time their training (the paper reports no fit times); their scores are within about 0.015 per task of the paper's.</li>
</ul>
<h3 id=sec-2-2>2.2. Aug-Linear</h3>
<ul>
<li><b>N-grams</b>: each document is split into words (runs of Unicode word characters and single punctuation marks, case kept); its
features are its word 1- and 2-grams. The dictionary holds the n-grams that occur in at least 2 train documents (the imodelsX default;
the 4B row of <a href="#tab-0">Table 0</a> keeps every train n-gram).</li>
<li><b>Fine-tuning</b>: the encoder (<a href="https://huggingface.co/Qwen/Qwen3-Embedding-0.6B">Qwen3-Embedding-0.6B</a> or 4B) is first
trained on the task as an Aug-Linear model. For each train document, 64 of its n-grams are sampled in proportion to their counts and
embedded one by one (last-token pooling); their mean goes through a linear layer, and encoder and layer are trained end to end on the
labels (one epoch, AdamW, learning rate 5e-5 for 0.6B and 3e-5 for 4B, 128 documents per step). The layer is then discarded.</li>
<li><b>Linear model</b>: the fine-tuned encoder embeds every dictionary n-gram once. A document's feature vector is the mean of the
embeddings of its n-grams, standardized on train; a linear layer is trained on it with the <code>embeval</code> trainer (logistic or
softmax regression, early stopping), with learning rate 1e-2, 3e-3 or 1e-3 picked per task on validation.</li>
<li><b>Dictionary</b>: because the model is linear in the mean embedding, it folds into one score per n-gram and class,
s(g) = w &middot; (e(g) / &sigma;), plus a bias. A document's score is the bias plus the mean of s(g) over its n-grams that are in the
dictionary. <code>imodelsx.auglinear.fastdict</code> compiles this into hashed tables read by a Numba kernel that tokenizes Python
strings in place.</li>
<li><b>Code</b>: <code>AugLinearClassifier(fast_inference=True, finetune="ngram_bags")</code> in
<a href="https://github.com/csinva/imodelsX">imodelsX</a>.</li>
</ul>
<h3 id=sec-2-3>2.3. Timing</h3>
<ul>
<li><b>Inference</b>: as in the paper's Table 9, MiB/s of raw text from a list of Python strings to one output per document, on its speed
corpus (the first 100,000 documents of FineWeb sample-10BT), on 12 physical cores or 1 core of one machine, all methods in one Slurm job. Luxical-Two, TF-IDF and fastText are also timed
as 12 single-thread processes, each scoring a contiguous twelfth of the documents, and the faster of the two is used; the dictionary
and Qwen3 use their own threads.
Model loading and warm-up are excluded. Qwen3-Embedding-0.6B is timed on the first 1,000 documents (100 on 1 core).</li>
<li><b>Fit time</b>: per task, on its train split, mean over the 8 tasks; every task is fit separately from the base encoder. Luxical-Two
also needs its pretraining, which the paper does not cost; from its recipe (four teacher models over 500M documents) we estimate
600-1,200 H100 GPU-hours, done once for all tasks.</li>
</ul>

{safety_section()}
<h2 id=sec-4>4. Conclusion</h2>
<p>A linear model over fine-tuned LLM n-gram embeddings matches Luxical-Two on its own benchmark ({100 * (main_m or float('nan')):.1f} vs
{100 * lux_mean:.1f} out of 100) while classifying as a dictionary lookup, {d_sp:.0f}x faster on 12 CPU cores. It needs no pretraining: each task is fit
from its own train split. The cost is a model that only knows n-grams seen in training and cannot combine them non-linearly.</p>

{cite}
</article>
<div></div></div>
{blog_js}
</body></html>
"""


TABLE_ORDER = {0: 1, 8: 2, 9: 3, 4: 4, 3: 5, 2: 6, 1: 7, 5: 8, 6: 9}  # table number in render() -> number in order of appearance


def renumber(h):
    """Renumber our tables (ids, links, captions, and plain mentions marked with a section sign); paper tables untouched."""
    import re
    h = re.sub(r'(id=|href="#)tab-(\d)', lambda m: f"{m.group(1)}tab-{TABLE_ORDER[int(m.group(2))]}", h)
    h = re.sub(r'(<a href="#tab-\d">)Table (\d)', lambda m: f"{m.group(1)}Table {TABLE_ORDER[int(m.group(2))]}", h)
    h = re.sub(r'<(b|strong)>Table (\d)\.</\1>', lambda m: f"<{m.group(1)}>Table {TABLE_ORDER[int(m.group(2))]}.</{m.group(1)}>", h)
    h = re.sub(r'\u00a7Table (\d)', lambda m: f"Table {TABLE_ORDER[int(m.group(1))]}", h)
    h = re.sub(r'<summary>Table (\d):', lambda m: f"<summary>Table {TABLE_ORDER[int(m.group(1))]}:", h)
    return h


def number_links(h):
    """Cross-references link only the number, as in compress (user, 2026-12-18): 'Table <a>1</a> notes', 'Sec. <a>2</a>'."""
    import re
    return re.sub(r'<a href="#((?:fig|tab|sec)-[\w-]+)">(Fig\.|Table|Sec\.) (\d+(?:\.\d+)*)([^<]*)</a>',
                  lambda m: f'{m.group(2)} <a href="#{m.group(1)}">{m.group(3)}</a>{m.group(4)}', h)


def green(h):
    """The published compress post's palette (user, 2026-12-18: same dark green as compress): every blue maps to a
    green of about the same step, main #1864ab -> MongoDB forest green #00684a, using wp_post.GREEN (read-only import);
    links and improvement numbers stay blue."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("wp_post", HERE.parent / "compress" / "ilogs_research" / "wp_post.py")
    wp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wp)
    h = wp.recolor(h)
    # links and improvements keep the usual blue (user, 2026-12-18); green stays the main color (titles, badge, boxes)
    keep_blue = ("<style>article a:not(.gh) {color:#1864ab} article a:not(.gh):hover {color:#145591} "
                 ".dd.pos, table.abl .dd.pos {color:#1c7ed6}</style>")
    return h.replace("</head>", keep_blue + "</head>", 1)


def main():
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(number_links(green(renumber(render()))))
    print("wrote", OUT)
    subprocess.run([sys.executable, str(HERE.parent / "compress" / "reports" / "make_index.py")], check=True)


if __name__ == "__main__":
    main()
