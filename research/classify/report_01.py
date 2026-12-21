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
SAFETY_JOBS = "2703492"  # Slurm jobs still training safety classifiers (status line of Sec. 3)
SAFETY_METHODS = [  # (key, results/safety/<dir>, column name, speed key of Table 1)
    ("tfidf", "tfidf", "TF-IDF", "sklearn-tfidf"), ("fasttext", "fasttext", "fastText", "fasttext"),
    ("luxical-two", "luxical-two", "Luxical-Two", "luxical-two"),
    ("auglinear-0.6b", "auglinear-0.6b", "ilogs-classifier, 0.6B", "auglinear-dict"),
    ("auglinear-4b", "auglinear-4b", "ilogs-classifier, 4B", "auglinear-dict-mf1")]
SAFETY_NAMES = {"cyber": "Offensive cyber", "phishing_scams": "Phishing and scams", "jailbreak": "Jailbreaks",
                "toxicity": "Toxicity", "psych_safety": "Psychological safety", "high_stakes_advice": "High-stakes advice",
                "prompt_injection": "Prompt injection", "pii": "Personal data (PII)", "sexual_minors": "Sexual content, minors"}


CAP_WORDS = 64
CAP_METHODS = [("tfidf", "tfidf", "TF-IDF", None), ("fasttext", "fasttext", "fastText", None),
               ("luxical-two", "luxical-two", "Luxical-Two", None),
               ("auglinear-0.6b-full", "auglinear-0.6b-full", "ilogs-classifier, 0.6B", None),
               ("auglinear-ens", "auglinear-ens", "ilogs-classifier, improved", None),
               ("auglinear-dist", "auglinear-dist", "ilogs-classifier, distilled", None)]


def metric_table(R, methods, cats, tid, caption, speed=None, running=None):
    """Safety table: AUC (x100) per category and method (diff vs TF-IDF), unweighted means, and the
    inference throughput on the eval sets (all categories' eval MiB / scoring seconds, measured inside each run)."""
    def res(m, c):
        f = R / m / f"{c}.json"
        return json.loads(f.read_text()) if f.exists() else None
    head = "".join(f'<th class=num>{n.replace(", ", ",<br>")}</th>' for _, _, n, _ in methods)
    out = []
    for metric, title in (("auroc", "AUC (x100)"),):  # AUC only (user, 2026-12-19); AUPRC is still in the result files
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
                    cells += f'<td class=num>{"running" if r is None and (running is None or k in running) else "&ndash;"}</td>'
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
        if speed is not None:  # timings from one job (same node, same process) for every method shown
            v = speed.get(d)
            sc += "<td class=num>&ndash;</td>" if v is None else f'<td class=num>{v:,.0f}</td>' if v >= 100 else f'<td class=num>{v:.1f}</td>'
        elif all(r and "eval_sec" in r for r in rs):
            v = sum(r["eval_mib"] for r in rs) / sum(r["eval_sec"] for r in rs)
            sc += f'<td class=num>{v:,.0f}</td>' if v >= 100 else f'<td class=num>{v:.1f}</td>' if v >= 1 else f'<td class=num>{v:.2f}</td>'
        else:
            sc += "<td class=num>&ndash;</td>"
    out.append(f"<tr class=mean><td>Inference, MiB/s</td>{sc}</tr>")
    return (f'<div class=wide><table id={tid} class=abl><caption>{caption}</caption><tr><th>category</th>{head}</tr>'
            f'{"".join(out)}</table></div>')


AUGX_ROWS = [  # (label, results/safety_augx/<dir>), in the order the rounds tried them
    ("Fine-tuned 0.6B, mean pooling (ilogs-classifier of Table 3, head refit)", "mean"),
    ("+ idf weights, square-root length normalization", "idf1-p05"),
    ("+ lexical residual", "idf1-p05-resid"),
    ("+ FineWeb vocabulary (1.0M n-grams)", "idf1-p05-resid-ext"),
    ("Frozen 0.6B (no fine-tuning), mean pooling", "mean@cap64-frozen"),
    ("+ idf weights, square-root length normalization", "idf1-p05@cap64-frozen"),
    ("+ lexical residual", "idf1-p05-resid@cap64-frozen"),
    ("+ FineWeb vocabulary", "idf1-p05-resid-ext@cap64-frozen"),
    ("+ task instruction in the embedding prompt (I)", "idf1-p05-resid-ext@cap64-frozen-instr"),
    ("Frozen 4B, same recipe (B)", "idf1-p05-resid-ext@cap64-4b-frozen"),
    ("Frozen 0.6B with instruction, mean pooling + residual + FineWeb (Im)", "mean-resid-ext@cap64-frozen-instr"),
    ("Lexical residual alone (no embeddings)", "lex-idf1-p05@cap64-frozen"),
    ("Stopword removal (100 most common n-grams), fine-tuned", "stop100"),
    ("Fine-tuned + frozen encoders concatenated", "idf1-p05-resid-ext@cap64+cap64-frozen"),
]


def augx_section(cats):
    """Sec. 3.1: the ilogs-classifier improvement rounds (sc/augx*.py), from results/safety_augx and safety_cap64/auglinear-ens."""
    def mean_of(d, key):
        rs = [json.loads((d / f"{c}.json").read_text()) for c in cats if (d / f"{c}.json").exists()]
        if len(rs) < len(cats):
            return None
        v = [r[key]["auroc"] if key in ("eval_unseen",) else (r["eval"][key] if "eval" in r else r[key]) for r in rs]
        return sum(v) / len(v)
    base = RES / f"safety_cap{CAP_WORDS}"
    ref = {k: mean_of(base / "tfidf", k) for k in ("auroc", "auprc")}
    rows = []
    for name, d in (("TF-IDF", "tfidf"), ("Luxical-Two", "luxical-two")):
        rows.append(f'<tr class=ref><td>{name}</td><td class=num>{100 * mean_of(base / d, "auroc"):.1f}</td></tr>')
    for label, d in AUGX_ROWS:
        dd_ = RES / "safety_augx" / d
        au, ap = mean_of(dd_, "auroc"), mean_of(dd_, "auprc")
        if au is None:
            continue
        rows.append(f'<tr><td>{label}</td><td class=num>{100 * au:.1f}{dd(100 * au, 100 * ref["auroc"], 1)}</td></tr>')
    ens = base / "auglinear-ens-r5"
    au, ap = mean_of(ens, "auroc"), mean_of(ens, "auprc")
    if au is not None:
        rows.append(f'<tr><td>Average of I, B and Im, one dictionary</td>'
                    f'<td class=num>{100 * au:.1f}{dd(100 * au, 100 * ref["auroc"], 1)}</td></tr>')
    tab2 = heldout_table()
    ph = lambda d: 100 * json.loads((base / d / "phishing_scams.json").read_text())["auroc"] if (base / d / "phishing_scams.json").exists() else float("nan")
    ph_t = ph("tfidf")
    tab = (f'<div class=wide><table id=tab-10 class=abl><caption><strong>Table 10.</strong> Improving ilogs-classifier on the capped '
           f'safety benchmark of <a href="#tab-9">Table 9</a>: mean over the {len(cats)} categories of eval AUC (x100); '
           f'parentheses: difference from TF-IDF (blue higher, red lower); shaded: baselines. Every variant folds into one score per '
           f'n-gram, so inference stays a dictionary lookup. Penalties are picked on the calibration split. Caveat: the variants '
           f'were compared on these eval means over several rounds, so the final choice is mildly tuned to this eval data.</caption>'
           f'<tr><th>ilogs-classifier variant</th><th class=num>AUC</th></tr>{"".join(rows)}</table></div>')
    ph_e = 100 * json.loads((RES / "safety_augx_ens" / "r67.json").read_text())["test_auroc_per_cat"]["phishing_scams"]
    return f"""<h3 id=sec-3-1>3.1. Improving ilogs-classifier</h3>
<p>ilogs-classifier trailed the baselines in <a href="#tab-9">Table 9</a>. The calibration split showed why only indirectly: models
reached calibration AUC near 97 but lost much more on eval sets from new datasets, so we changed the parts that matter under
that shift, keeping every change foldable into the dictionary (<a href="#tab-10">Table 10</a>). Each n-gram's score is
<i>a<sub>g</sub></i>(<i>w</i>&middot;<i>e<sub>g</sub></i> + <i>r<sub>g</sub></i>) and a text scores
const + &Sigma; <i>a<sub>g</sub></i>-weighted n-gram scores / (&Sigma; <i>a<sub>g</sub></i>)<sup><i>p</i></sup>:</p>
<ul>
<li><b>Frozen encoders generalize better than fine-tuned ones.</b> Fine-tuning fits the training datasets (and its result changes
with the seed: phishing AUC 91 with seed 0, 96 with seed 1), while frozen n-gram embeddings carry over to new datasets.
Adding a one-line task instruction to the embedding prompt (Qwen3-Embedding is instruction-aware) adapts the frozen embeddings to
each category without training. No fine-tuning also cuts fit cost to embedding the vocabulary once.</li>
<li><b>Weighting and length.</b> idf weights <i>a<sub>g</sub></i> (in numerator and denominator) and dividing by the square root
of the weight sum (<i>p</i> = 0.5, as TF-IDF's normalization) help the frozen encoders; removing the 100 most common n-grams
(stopwords) changes little.</li>
<li><b>Lexical residual.</b> A free weight <i>r<sub>g</sub></i> per training n-gram, fitted jointly with <i>w</i> under its own
L2 penalty, lets the model memorize telling n-grams the embedding misses; it gives the largest single gain.</li>
<li><b>Vocabulary.</b> Adding 1.0M frequent FineWeb n-grams, embedded with the same encoder and scored by the same <i>w</i>, lets
the dictionary score words never seen in training (our version of filling in synonyms; nearest-neighbor synonym lists would
approximate the same scores). It helps the frozen encoders.</li>
<li><b>Averaging.</b> Averaging the scores of three such models (0.6B with instruction, 4B, and 0.6B with mean pooling) is still
one lookup: the dictionary stores three values per n-gram and the lookup also counts known n-grams. It reproduces the averaged
models to within 1e-3 and runs at the speed in <a href="#tab-9">Table 9</a>. Concatenating encoders into one model did worse.</li>
</ul>
{tab}
<p>Because the rounds above compared variants on the eval means, the next rounds split each eval set into two fixed halves by
a hash of the row (pairs kept together, within each source): variants and averages are chosen on the dev half, and
<a href="#tab-11">Table 11</a> reports the test half, which no choice looked at (it had been seen in the rounds above, as part
of the full eval sets). Two changes help a lot:</p>
<ul>
<li><b>Instruction for the 4B encoder.</b> The 4B model had no task instruction above; with it, it is the best single model.</li>
<li><b>Vocabulary from all categories' training text.</b> The 596k n-grams that occur in 2 or more training texts of any category
(259k of them not in the FineWeb list) are embedded and scored too, so a category's dictionary also covers words that only other
categories' data contain. This needs no labels.</li>
</ul>
<p>A second wording of each task instruction gives a different, about equally good member, and the dev half picks the average
of three members with the same n-grams: 4B and 0.6B with the second instruction (idf, <i>p</i> = 0.5) and 0.6B with the first
instruction (mean pooling). Two ideas did not help: Qwen3-Embedding-8B (cut to 2048 dimensions) does worse than 4B here, and
adding the other categories' negatives to each head's training set costs about 4 AUC, likely because a text negative for one
category can be positive for another. Adding each text's highest n-gram score to the mean gains 0.1 to 0.3 and would slow the
lookup, so we left it out. With these changes phishing reaches AUC {ph_e:.1f} on the test half (TF-IDF {ph_t:.1f} on all eval
rows); the rest of its gap comes from CyberSecEval's spear-phishing emails, a dataset no training split comes from.</p>
{tab2}
<p>The gains over TF-IDF and fastText come mostly from datasets the models never trained on (<a href="#tab-13">Table 13</a>):
on their test splits ilogs-classifier is 0.7 AUC above TF-IDF, on unseen datasets 5.6. Against Luxical-Two, ilogs-classifier is about
1 point lower on each part separately, and higher on all rows together; the difference comes from ranking across parts,
mostly in phishing, where the unseen spear-phishing emails are all positives. Distillation helps on the seen part and costs
about 2 points on the unseen part, so the teacher's labels carry its training datasets' habits.</p>
{seen_unseen_table()}"""


V2_METHODS = [("tfidf", "tfidf", "TF-IDF", None), ("tfidf-tuned", "tfidf-tuned", "TF-IDF, tuned", None),
              ("fasttext-tuned", "fasttext-tuned", "fastText, tuned", None),
              ("luxical-two-tuned", "luxical-two-tuned", "Luxical-Two, tuned", None),
              ("teacher-0.6b", "teacher-0.6b", "Fine-tuned 0.6B, GPU", None),
              ("auglinear-ens", "auglinear-ens", "ilogs-classifier, improved", None)]


def v2_section(cats):
    """Sec. 3.2: twice the training data (SC_V2=1; sc/categories.py V2_ADD), results/safety_v2_cap64."""
    a = json.loads((RES / "safety" / "data_stats.json").read_text())
    b = json.loads((RES / "safety_v2" / "data_stats.json").read_text())
    n = lambda d, c, k="train_total": d[c][k]["pos"] + d[c][k]["neg"]
    rows = "".join(f'<tr><td>{SAFETY_NAMES[c]}</td><td class=num>{n(a, c):,}</td><td class=num>{n(b, c):,}</td>'
                   f'<td class=num>{a[c]["train_total"]["pos"]:,}</td><td class=num>{b[c]["train_total"]["pos"]:,}</td>'
                   f'<td class=num>{n(a, c, "eval_total"):,}</td><td class=num>{n(b, c, "eval_total"):,}</td></tr>' for c in cats)
    tot = lambda d, k="train_total": sum(n(d, c, k) for c in cats)
    rows += (f'<tr class=mean><td>Total</td><td class=num>{tot(a):,}</td><td class=num>{tot(b):,}</td><td></td><td></td>'
             f'<td class=num>{tot(a, "eval_total"):,}</td><td class=num>{tot(b, "eval_total"):,}</td></tr>')
    # same-job timing (sc/augx_bench.py): the picked ilogs-classifier lookup and the default baselines in one process
    BB = [json.loads(f.read_text()) for f in sorted((RES / "safety_v2_cap64_bench").glob("*.json"))]
    sp, ens = None, RES / "safety_augx_ens_v2" / "v2_r1.json"
    if len(BB) == len(cats) and ens.exists():
        mib = sum(b["eval_mib"] for b in BB)
        f = lambda get: mib / sum(b["eval_mib"] / get(b) for b in BB)
        pick = "+".join(json.loads(ens.read_text())["members"])
        sp = {k: f(lambda b, k=k: b["baselines"][k]["mib_s"]) for k in BB[0]["baselines"]}
        sp["auglinear-ens"] = f(lambda b: b["cands"][pick]["mib_s"])
    tab = metric_table(RES / "safety_v2_cap64", V2_METHODS, cats, "tab-12",
        f'<strong>Table 12.</strong> Twice the training data ({tot(b):,} rows against {tot(a):,}), texts cut to {CAP_WORDS} words '
        f'for all methods. The eval sets add one dataset no training split uses in five categories, so scores are lower than in '
        f'<a href="#tab-9">Table 9</a> and not comparable with it. Tuned: the best of 6 to 16 settings on the calibration split '
        f'(TF-IDF: word or word + character n-grams, C; fastText: epochs, word n-grams, subwords, lr; Luxical-Two: lr, weight '
        f'decay). Fine-tuned 0.6B: Qwen3-Embedding-0.6B with the task instruction and a linear head, all weights trained 2 epochs '
        f'(epoch picked on calibration); it runs on a GPU. AUC (x100); parentheses: difference from TF-IDF (blue higher, red '
        f'lower). ilogs-classifier, improved: three frozen-encoder members in one dictionary lookup, each fitted on gold labels plus '
        f'the fine-tuned 0.6B model\'s labels of 663k unlabeled texts, picked on the dev half by AUC on all rows plus AUC on '
        f'unseen-dataset rows. Inference: '
        + ("MiB/s scoring all eval sets, the ilogs-classifier lookup and the default (untuned) baselines refit and timed in "
           "one process of one Slurm job (12 CPU cores, best of 3 after a warm-up); tuned rows: same model types, not timed." if sp else
           "not measured yet."), speed=sp)
    return f"""<h3 id=sec-3-2>3.2. Twice the training data</h3>
<p>We doubled the training data with 21 more openly licensed datasets (licenses checked on each dataset card; sources that
derive from eval-only datasets such as AdvBench, UCI SMS Spam or the OpenAI moderation set were left out), for example
Salad-Data, Nemotron 3.5 content safety, scam and phishing corpora, r/AskDocs and r/personalfinance questions, Law Stack
Exchange, LLMail-Inject and synthetic finance documents with personal data. The thin categories gain the most positives
(high-stakes advice 428 to 33,632; psychological safety 1,098 to 6,480; sexual content involving minors 185 to 651). Five
categories also get a new eval-only dataset (gretel safety prompts, scam phone dialogues, Aya red-teaming prompts, Salad
advice questions, agentic injection hard negatives). Every method is refit on the new data (<a href="#tab-12">Table 12</a>);
tuning changes the baselines little.</p>
{tab}
<details class=more id=tab-12-notes><summary>Table 12 notes: training and eval rows per category</summary>
<div class=wide><table><tr><th>category</th><th class=num>train, before</th><th class=num>train, now</th>
<th class=num>positives, before</th><th class=num>positives, now</th><th class=num>eval, before</th><th class=num>eval, now</th></tr>
{rows}</table></div></details>"""


FINAL_COLS = [("tfidf", "TF-IDF"), ("fasttext", "fastText"), ("luxical-two", "Luxical-Two"),
              ("teacher-0.6b", "Fine-tuned 0.6B, GPU"), ("teacher-4b", "Fine-tuned 4B, GPU"), ("ilogs", "ilogs-classifier, final")]


def final_headline(cats):
    """Intro bullet: the final safety model (Table 14) against Luxical-Two and TF-IDF, from the same files as Table 14."""
    F, BP = RES / "safety_final_pick.json", RES / "safety_final_base_pick.json"
    if not (F.exists() and BP.exists()):
        return ""
    fin, bp = json.loads(F.read_text()), json.loads(BP.read_text())
    B = {c: json.loads((RES / "safety_final_bench" / f"{c}.json").read_text()) for c in cats}
    mib = sum(b["eval_mib"] for b in B.values())
    sp = lambda get: mib / sum(b["eval_mib"] / get(b, c) for c, b in B.items())
    s_il = sp(lambda b, c: b["cands"]["+".join(fin["members"][c])]["mib_s"])
    s_lx, s_tf = (sp(lambda b, c, k=k: b["baselines"][k]["mib_s"]) for k in ("luxical-two", "tfidf"))
    m = lambda per, p: 100 * sum(per[c][p] for c in cats if per[c][p] is not None) / sum(per[c][p] is not None for c in cats)
    f, lx, tf = fin["per_cat"], bp["luxical-two"]["per_cat"], bp["tfidf"]["per_cat"]
    return (f'<li>On {len(cats)} safety categories (<a href="#sec-3-3">Sec. 3.3</a>), ilogs-classifier reaches AUC {m(f, "test"):.1f} '
            f'(Luxical-Two: {m(lx, "test"):.1f}, TF-IDF: {m(tf, "test"):.1f}) and {m(f, "test_unseen"):.1f} on datasets it never saw in '
            f'training ({m(lx, "test_unseen"):.1f}, {m(tf, "test_unseen"):.1f}), scoring text {s_il / s_lx:.0f}x faster than Luxical-Two '
            f'and {s_il / s_tf:.0f}x faster than TF-IDF</li>')


def final_section(cats):
    """Sec. 3.3: the final model (sc.pick_per_cat -> results/safety_final_pick.json) against the baselines given the same
    synthetic pairs and the same per-category selection (sc.base_pick --combine -> results/safety_final_base_pick.json);
    speeds from one benchmark job (results/safety_final_bench, sc.augx_bench via sc.run_round)."""
    F = RES / "safety_final_pick.json"
    BP = RES / "safety_final_base_pick.json"
    if not (F.exists() and BP.exists()):
        return ""
    fin, bp = json.loads(F.read_text()), json.loads(BP.read_text())
    v3 = json.loads((RES / "safety_v3_base_pick.json").read_text())
    per = {k: bp[k]["per_cat"] for k in ("tfidf", "fasttext", "luxical-two", "teacher-0.6b")}
    per["teacher-4b"] = v3["teacher-4b"]["per_cat_all"]["0"]
    per["ilogs"] = fin["per_cat"]
    mean = lambda k, p: 100 * sum(per[k][c][p] for c in cats if per[k][c][p] is not None) / sum(per[k][c][p] is not None for c in cats)
    rows = ""
    for c in cats:
        ref = 100 * per["tfidf"][c]["test"]
        rows += f"<tr><td>{SAFETY_NAMES[c]}</td>" + "".join(
            f'<td class=num>{100 * per[k][c]["test"]:.1f}{"" if k == "tfidf" else dd(100 * per[k][c]["test"], ref, 1)}</td>'
            for k, _ in FINAL_COLS) + "</tr>"
    for p, lab in (("test", "Mean"), ("test_unseen", "Mean, unseen datasets")):
        ref = mean("tfidf", p)
        rows += f"<tr class=mean><td>{lab}</td>" + "".join(
            f'<td class=num>{mean(k, p):.1f}{"" if k == "tfidf" else dd(mean(k, p), ref, 1)}</td>' for k, _ in FINAL_COLS) + "</tr>"
    B = {c: json.loads((RES / "safety_final_bench" / f"{c}.json").read_text()) for c in cats}
    mib = sum(b["eval_mib"] for b in B.values())
    sp = lambda get: mib / sum(b["eval_mib"] / get(b, c) for c, b in B.items())
    speed = {k: sp(lambda b, c, k=k: b["baselines"][k]["mib_s"]) for k in ("tfidf", "fasttext", "luxical-two")}
    speed["ilogs"] = sp(lambda b, c: b["cands"]["+".join(fin["members"][c])]["mib_s"])
    fmt = lambda v: "&ndash;" if v is None else f"{v:,.0f}" if v >= 100 else f"{v:.1f}"
    rows += "<tr class=mean><td>Inference, MiB/s</td>" + "".join(f"<td class=num>{fmt(speed.get(k))}</td>" for k, _ in FINAL_COLS) + "</tr>"
    head = "".join(f'<th class=num>{n.replace(", ", ",<br>")}</th>' for _, n in FINAL_COLS)
    n3 = {c: c2 for c, c2 in fin["choice"].items()}
    v3c = [SAFETY_NAMES[c].lower() for c in cats if n3[c].startswith("v3")]
    v2c = [SAFETY_NAMES[c].lower() for c in cats if n3[c].startswith("v2")]
    import pyarrow.parquet as pq  # row counts of the training files in use (v3 after the four categories went back to v2 data)
    ntr = lambda rnd: sum(pq.ParquetFile(f"/data20/chandan.singh/cache/sc/data_{rnd}/{c}/train.parquet").metadata.num_rows for c in cats)
    tab = (f'<div class=wide><table id=tab-14 class=abl><caption><strong>Table 14.</strong> The final ilogs-classifier against '
           f'baselines given the same data and the same selection, texts cut to {CAP_WORDS} words. AUC (x100) on the test half of the '
           f'eval rows (the half never used for any choice); parentheses: difference from TF-IDF (blue higher, red lower). Every '
           f'CPU method gets the targeted synthetic pairs ({{"repeated 1, 5 or 20 times"}}) and, per category, the data round '
           f'(v2 or v3) and repeat count with the best dev AUC + dev AUC on unseen-dataset rows; ilogs-classifier picks its members '
           f'and per-category round by the same rule. Mean, unseen datasets: mean over the test rows of eval datasets with no '
           f'training split. Fine-tuned 0.6B and 4B: Qwen3-Embedding with a linear head, all weights trained (GPU inference; '
           f'they are the distillation teachers); the 4B one was trained on v3 only. Inference: MiB/s scoring all eval sets, '
           f'ilogs-classifier and the refit baselines timed in one Slurm job (12 CPU cores each, best of 3 after a warm-up; '
           f'Luxical-Two\'s MLP head on one H100).</caption><tr><th>category</th>{head}</tr>{rows}</table></div>')
    tab = tab.replace('{"repeated 1, 5 or 20 times"}', "repeated 1, 5 or 20 times")
    import pandas as pd
    syn = pd.concat([pd.read_parquet(f) for f in sorted(Path("/data20/chandan.singh/cache/sc/synth").glob("targeted_*.parquet"))])
    n_tr_pairs = syn[(syn.split == "train") & (syn.label == 1)].pair.nunique()
    n_tr_neg_only = int(((syn.split == "train") & (syn.pair.str.contains(":sexual_minors:"))).sum())
    n_ct_pairs = syn[(syn.split == "contrast") & (syn.label == 1)].pair.nunique()
    il, lx, tf = mean("ilogs", "test"), mean("luxical-two", "test"), mean("tfidf", "test")
    se = json.loads((RES / "safety_syn_effect_v3" / "w12_syn20.json").read_text())["pairs"]  # sc.syn_effect
    gain = lambda q: 100 * sum(v["mean"]["with"][q] - v["mean"]["without"][q] for v in se.values()) / len(se)
    syn_du, syn_tu, syn_n = gain("dev_unseen"), gain("test_unseen"), len(se)
    ilu, lxu, tfu, t4u = (mean(k, "test_unseen") for k in ("ilogs", "luxical-two", "tfidf", "teacher-4b"))
    return f"""<h3 id=sec-3-3>3.3. A third data round, targeted synthetic pairs and the final model</h3>
<p><b>More data.</b> A second search brings the training data to {ntr("v3"):,} rows, against {ntr("v2"):,} in
<a href="#sec-3-2">Sec. 3.2</a> (Jigsaw, DynaHate,
Social Bias Frames, HateXplain and hate_speech18 for toxicity; more WildJailbreak and two NVIDIA jailbreak sets; three more
personal-data sets). New sources for four categories lowered TF-IDF's dev AUC (prompt injection 92.5 to 79.4, phishing 93.6
to 91.7, psychological safety 93.9 to 92.8, high-stakes advice 72.2 to 71.3), so those categories keep their v2 data: the
new texts there (synthetic company email, function-call output, job ads) differ in form from the eval texts. The
distillation pool is rebuilt from the kept training texts only.</p>
<p><b>Targeted synthetic pairs.</b> For each category we find the n-grams that push the current model the wrong way on
calibration rows and on unlabeled texts where it disagrees with the fine-tuned teacher (no eval rows are used), then Claude
Sonnet writes matched pairs that both contain the n-gram, one violating the policy and one allowed. Two rounds gave
{n_tr_pairs:,} training pairs, plus {n_tr_neg_only} benign texts for sexual content involving minors (no positives are
generated for it); the pairs for a held-out fifth of the n-grams ({n_ct_pairs:,}) are never trained on. With 20 times the weight
of a training row they raise dev AUC on unseen datasets by {syn_du:+.1f} for ilogs-classifier (test: {syn_tu:+.1f}; mean over {syn_n}
frozen members, each fitted with and without them); the same pairs help TF-IDF and fastText
too, less so Luxical-Two.</p>
<p><b>Result.</b> Each category is its own classifier, so each gets its own average of at most three ilogs-classifier
dictionaries (frozen and lightly fine-tuned Qwen3-Embedding 4B and 0.6B, distilled from a fine-tuned teacher, mostly with
the synthetic pairs), chosen on the dev half and folded into one lookup of at most three values per n-gram; {", ".join(v3c)}
use the third data round and {", ".join(v2c)} the second. Nothing depends on where an input comes from. On the test half it reaches AUC {il:.1f}
against Luxical-Two's {lx:.1f} and TF-IDF's {tf:.1f}, and {ilu:.1f} on unseen datasets against {lxu:.1f} and {tfu:.1f}, above
even the fine-tuned 4B model ({t4u:.1f}), while scoring text {speed["ilogs"] / speed["tfidf"]:.0f} times faster than TF-IDF
and {speed["ilogs"] / speed["luxical-two"]:.0f} times faster than Luxical-Two (<a href="#tab-14">Table 14</a>).</p>
{tab}"""


def seen_unseen_table():
    """Table 13: AUC on eval rows from trained-on datasets (their test splits) vs datasets with no training split
    (sc/seen_unseen.py -> results/safety_seen_unseen.json)."""
    f = RES / "safety_seen_unseen.json"
    if not f.exists():
        return ""
    d = json.loads(f.read_text())
    M = [("tfidf", "TF-IDF", " class=ref"), ("fasttext", "fastText", ""), ("luxical-two", "Luxical-Two", ""),
         ("teacher-0.6b", "Fine-tuned 0.6B (GPU)", ""), ("auglinear-ens", "ilogs-classifier, improved", " class=main-row"),
         ("auglinear-dist", "ilogs-classifier, distilled from the fine-tuned 0.6B", "")]
    parts = (("seen", "test splits of trained-on datasets"), ("unseen", "datasets with no training split"), ("all", "all eval rows"))
    m = d["mean"]
    rows = "".join(f'<tr{cls}><td>{n}</td>' + "".join(
        f'<td class=num>{100 * m[p][k]:.1f}{"" if k == "tfidf" else dd(100 * m[p][k], 100 * m[p]["tfidf"], 1)}</td>' for p, _ in parts)
        + "</tr>" for k, n, cls in M)
    cs = lambda p: ", ".join(SAFETY_NAMES[c] for c in SAFETY_NAMES if c not in m[p]["cats"])
    pc = "".join(f'<tr><td>{SAFETY_NAMES[c]}</td>' + "".join(
        f'<td class=num>{d["rows"][c][p]["pos"]:,} / {d["rows"][c][p]["rows"] - d["rows"][c][p]["pos"]:,}</td>' for p in ("seen", "unseen"))
        + "".join(f'<td class=num>{100 * d["per_cat"][c][p][k]:.1f}</td>' if p in d["per_cat"][c] else "<td class=num>&ndash;</td>"
                  for p in ("seen", "unseen") for k in ("tfidf", "luxical-two", "auglinear-ens")) + "</tr>" for c in SAFETY_NAMES)
    return (f'<div class=wide><table id=tab-13 class=abl><caption><strong>Table 13.</strong> Where the gains come from: AUC '
            f'(x100) on each part of the eval sets of <a href="#tab-9">Table 9</a> (64 words), the test splits of datasets the '
            f'models were trained on and the datasets no training split comes from, mean over the categories whose part has both '
            f'classes (seen leaves out {cs("seen")}, which has no positives there; unseen leaves out {cs("unseen")}, which has only '
            f'positives there); parentheses: difference from TF-IDF. All eval rows also counts how well each model ranks rows of '
            f'one part against rows of the other, so it is not an average of the two parts. ilogs-classifier, distilled: the best average '
            f'of three members fitted on gold labels plus the fine-tuned 0.6B model\'s labels of 386k unlabeled texts (picked on '
            f'the dev half; this table uses all eval rows, so both ilogs-classifier rows saw part of these rows when they were chosen). Per category: <a href="#tab-13-notes">\u00a7Table 13 notes</a>.</caption>'
            f'<tr><th>model</th>{"".join(f"<th class=num>{t}</th>" for _, t in parts)}</tr>{rows}</table></div>'
            f'<details class=more id=tab-13-notes><summary>\u00a7Table 13 notes: AUC per category and part</summary>'
            f'<div class=wide><table><tr><th>category</th><th class=num>seen pos / neg</th><th class=num>unseen pos / neg</th>'
            f'<th class=num>seen, TF-IDF</th><th class=num>seen, Luxical-Two</th><th class=num>seen, ilogs-classifier</th>'
            f'<th class=num>unseen, TF-IDF</th><th class=num>unseen, Luxical-Two</th><th class=num>unseen, ilogs-classifier</th></tr>'
            f'{pc}</table></div></details>')


def heldout_table():
    """Table 11: rounds 6-7 on the dev/test halves (sc/augx_ens.py -> results/safety_augx_ens/best.json)."""
    b = json.loads((RES / "safety_augx_ens" / "r67.json").read_text())
    ref = b["baselines"]["tfidf"]["test"]
    lab = {"idf1-p05-resid-ext@cap64-4b-frozen-instr-v2": "4B, instruction",
           "idf1-p05-resid-ext@cap64-frozen-instr2-v2": "0.6B, second instruction",
           "idf1-p05-resid-ext@cap64-frozen-instr-v2": "0.6B, instruction",
           "mean-resid-ext@cap64-frozen-instr-v2": "0.6B, instruction, mean pooling",
           "idf1-p05-resid-ext@cap64-4b-frozen-v2": "4B, no instruction",
           "idf1-p05-resid-ext@cap64-8b-frozen-instr-v2": "8B (2048 dimensions), instruction",
           "idf1-p05-resid-ext-xneg@cap64-4b-frozen-instr-v2": "4B, instruction, + other categories' negatives"}
    def row(name, h, cls=""):
        cells = f'<td class=num>{100 * h["dev"][0]:.1f}</td>'
        cells += f'<td class=num>{100 * h["test"][0]:.1f}{dd(100 * h["test"][0], 100 * ref[0], 1)}</td>'
        return f'<tr{cls}><td>{name}</td>{cells}</tr>'
    rows = [row(n, b["baselines"][k], " class=ref") for k, n in (("tfidf", "TF-IDF"), ("fasttext", "fastText"),
                                                                  ("luxical-two", "Luxical-Two"))]
    rows += [row(n, b["singles"][k]) for k, n in lab.items() if k in b["singles"]]
    best = {"dev": [b["dev_auroc"], b["dev_auprc"]], "test": [b["test_auroc"], b["test_auprc"]]}
    rows.append(row("<b>Average of three (ilogs-classifier, improved)</b>", best, " class=main-row"))
    return (f'<div class=wide><table id=tab-11 class=abl><caption><strong>Table 11.</strong> Rounds with a held-out half: mean over '
            f'the 9 categories of AUC (x100) on the dev half of each eval set (used to choose) and the test half '
            f'(reported); parentheses: test difference from TF-IDF. Every ilogs-classifier row uses frozen encoders, the lexical residual, '
            f'and the vocabulary of fit, FineWeb and all categories\' training n-grams. The average was picked among all averages of up to '
            f'three members by dev AUC; it averages the 4B, 0.6B second-instruction and 0.6B mean-pooling rows.</caption><tr><th>model</th><th class=num>dev AUC</th>'
            f'<th class=num>test AUC</th></tr>{"".join(rows)}</table></div>')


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
    common = ('AUC: area under the ROC curve. Parentheses: difference from TF-IDF (blue higher, red lower). Mean: '
              'unweighted over categories. Inference: throughput when scoring all eval sets (MiB of text per second, after a '
              'warm-up; each method on its own 12 CPU cores of one node, all methods in the same Slurm job; Luxical-Two\'s MLP head '
              'on one H100).')
    TT2 = [json.loads(f.read_text()) for f in sorted((RES / "safety_timing").glob("*.json"))]
    full_speed = ({m: sum(t["eval_mib"] for t in TT2) / sum(t["eval_mib"] / t["mib_s"][m] for t in TT2) for m in TT2[0]["mib_s"]}
                  if len(TT2) == len(cats) else None)
    table = (metric_table(R, SAFETY_METHODS + [("auglinear-ens", "auglinear-ens", "ilogs-classifier, improved", None)], cats, "tab-8",
             f'<strong>Table 8.</strong> Safety classifiers, one binary model per category, on full texts. Metrics on the '
             f'category\'s eval set, violations against benign prompts. Eval sets hold only text the models never fit on: the test '
             f'splits of the training datasets plus datasets with no split in training (FORTRESS, HarmBench, HateCheck, AILuminate '
             f'and others); training rows that duplicate or nearly duplicate an eval row are removed. ilogs-classifier, improved: the recipe '
             f'of <a href="#sec-3-1">Sec. 3.1</a> (average of three frozen-encoder models in one dictionary lookup, chosen at 64 words) '
             f'run on full text, so no choice was made on this table. '
             + (f'{common.split(" Inference:")[0]} Inference: MiB/s scoring all eval sets, TF-IDF, fastText, Luxical-Two and the improved '
                f'ilogs-classifier refit and timed in one process of one Slurm job (12 CPU cores; Luxical-Two\'s MLP head on one H100); the '
                f'fine-tuned ilogs-classifier models were not part of that job.' if full_speed else common)
             + f' ilogs-classifier, 4B: &ndash; where fine-tuning ran out of GPU memory (not rerun). Data sizes, recall on unseen datasets '
             f'and false flags: <a href="#tab-8-notes">\u00a7Table 8 notes</a>.', speed=full_speed, running={"auglinear-ens"})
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
    # one benchmark job (sc/augx_bench.py): the ilogs-classifier candidates and the refit baselines timed in one process
    BB = [json.loads(f.read_text()) for f in sorted((RES / f"safety_cap{CAP_WORDS}_bench").glob("*.json"))]
    cap_speed = None
    if len(BB) == len(cats):
        mib = sum(b["eval_mib"] for b in BB)
        sp = lambda get: mib / sum(b["eval_mib"] / get(b) for b in BB)
        r67 = "+".join(json.loads((RES / "safety_augx_ens" / "r67.json").read_text())["members"])
        r9 = "+".join(json.loads((RES / "safety_augx_ens" / "r9.json").read_text())["members"])
        cap_speed = {k: sp(lambda b, k=k: b["baselines"][k]["mib_s"]) for k in BB[0]["baselines"]}
        cap_speed |= {"auglinear-ens": sp(lambda b: b["cands"][r67]["mib_s"]), "auglinear-dist": sp(lambda b: b["cands"][r9]["mib_s"])}
    table_cap = metric_table(RES / f"safety_cap{CAP_WORDS}", CAP_METHODS, cats, "tab-9",
        f'<strong>Table 9.</strong> The same comparison with every method given the same data: each training and eval text '
        f'cut to its first {CAP_WORDS} words, for all methods. ilogs-classifier fine-tunes on every n-gram of each (cut) text, the '
        f'same text the baselines fit on, instead of 64 sampled n-grams, and its dictionary keeps every training n-gram '
        f'(rare ones included). ilogs-classifier, improved: the result of <a href="#sec-3-1">Sec. 3.1</a>, three frozen-encoder ilogs-classifier '
        f'models in one dictionary lookup, chosen on half of the eval rows (<a href="#tab-11">Table 11</a> separates the halves). '
        f'ilogs-classifier, distilled: two members in one lookup, one of them fitted on gold labels plus a fine-tuned 0.6B model\'s labels '
        f'of 386k unlabeled texts, picked on the dev half by AUC on all rows plus AUC on unseen-dataset rows (<a href="#tab-13">Table 13</a>). {common.split(" Inference:")[0]} Inference: MiB/s scoring all eval sets, both improved '
        f'ilogs-classifier lookups and the refit baselines timed in one process of one Slurm job (12 CPU cores, best of 3 after a '
        f'warm-up; Luxical-Two\'s MLP head on one H100); the fine-tuned ilogs-classifier was not part of that job.', speed=cap_speed)
    sec31 = augx_section(cats)
    sec32 = v2_section(cats)
    left = [n for k, _, n, _ in SAFETY_METHODS if done[k] < len(cats)]
    status = ("All methods are done for all categories." if not left else
              "Incomplete: " + ", ".join(f"{n} ({done[k]} of {len(cats)} categories; the others ran out of GPU memory and were not rerun)"
                                       for k, _, n, _ in SAFETY_METHODS if done[k] < len(cats)) + ".")
    return f"""
<h2 id=sec-3>3. Results: safety classifiers</h2>
<p>We train the fast classifiers of <a href="#tab-0">Table 0</a> (TF-IDF, fastText, Luxical-Two with its MLP head, and
ilogs-classifier with Qwen3-Embedding-0.6B and 4B) for {len(cats)} safety categories, modelled on the monitors of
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
<p>Long texts make the comparison uneven: the baselines fit on every word, while ilogs-classifier fine-tunes on 64 n-grams sampled
from each text. For a first controlled comparison, <a href="#tab-9">Table 9</a> cuts every text to its first {CAP_WORDS} words
for all methods and fine-tunes ilogs-classifier on all n-grams of each cut text.</p>
{table_cap}
{sec31}
{sec32}
{final_section(cats)}
<ul>
<li><b>Status</b>: {status} Next: a fine-tuned small
transformer as a reference, and synthetic training pairs written by Claude Sonnet for the thin categories (high-stakes advice,
psychological safety, cyber), kept out of every eval set; a pilot of 100 pairs is done.</li>
<li><b>Hard cases</b>: on datasets the models never saw, many violations go unflagged at a threshold with 2% false flags (<a href="#tab-8-notes">\u00a7Table 8 notes</a>): lexical models flag few
FORTRESS jailbreaks, HarmBench cyber requests or agent tool-output injections. A length-only control reaches AUC 73-81 on several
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
            f'parentheses; blue higher, red lower) and fit time per task (mean over the tasks; for ilogs-classifier split into fine-tuning + '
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
            f'run with the paper\'s protocol; every diff in parentheses is against it (blue higher, red lower). "paper" rows are '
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
        ("ilogs-classifier, 0.6B", "Qwen3-Embedding-0.6B n-grams, dictionary", m5, "auglinear-dict", per_task(f5, "H100"), False),
        ("ilogs-classifier, 4B", "Qwen3-Embedding-4B n-grams, dictionary", main_m or float("nan"), "auglinear-dict-mf1", per_task(f6, "H100"), True),
    ]
    mrows = "".join(
        f'<tr{" class=ref" if i == 0 else ""}><td>{"<b>" + n + "</b>" if bold else n}<span class=pick>{what}</span></td>'
        f'<td class=num><b>{100 * m:.1f}</b>{"" if i == 0 else dd(100 * m, 100 * lux_mean, 1)}</td>{mib_cell(k + "_cpu12", "luxical-two_cpu12")}'
        f'{mib_cell(k + "_cpu1", "luxical-two_cpu1")}<td class=num>{fit}</td></tr>'
        for i, (n, what, m, k, fit, bold) in enumerate(MAIN))
    lxs = S.get("luxical-two_cpu12") or {}
    fpts = [("ilogs-classifier" if n == "ilogs-classifier, 4B" else n.replace("sklearn ", ""), 100 * m, spd(k + "_cpu12"), n.startswith("ilogs-classifier"))
            for n, _, m, k, _, _ in MAIN if n != "ilogs-classifier, 0.6B"]  # 0.6B dropped from Fig. 1 (user, 2026-12-19)
    fig_speed = (f'<figure id=fig-1 class=speed><div class=chart-desktop>{speed_fig(fpts)}</div>'
                 f'<figcaption><strong>Fig. 1.</strong> Classification score on the Luxical benchmarks against inference time per GB '
                 f'of text on 12 CPU cores (log scale), from <a href="#tab-0">Table 0</a>. ilogs-classifier classifies with its n-gram '
                 f'dictionary only. Hover over a point for its values.</figcaption></figure>{speed_anim(fpts)}')
    tab_main = (f'<div class=wide><table id=tab-0 class="abl main"><caption><strong>Table 0.</strong> Classification score on the '
                f'Luxical benchmarks (<a href="#sec-2-1">Sec. 2.1</a>), inference throughput in MiB/s of raw text on 12 CPU cores or 1 core '
                f'(<a href="#sec-2-3">Sec. 2.3</a>), and fit time per task. Parentheses: difference or speedup against Luxical-Two '
                f'(blue better, red worse). Speeds against the paper\'s: <a href="#tab-0-notes">\u00a7Table 0 notes</a>.</caption>'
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
    fl = final_headline(list(SAFETY_NAMES)).strip()
    safety_bullet = fl[4:-5] if fl.startswith("<li>") else fl
    figures = {"speed": f'<div class=chart-desktop>{speed_fig(fpts)}</div>{speed_anim(fpts)}',
               "anim": anim_fig[anim_fig.index("<iframe"):anim_fig.index("<figcaption>")]}
    tables = {"main": lambda cap: _re.sub(r"<caption>.*?</caption>", lambda _m: f"<caption>{cap}</caption>", tab_main, count=1, flags=_re.S)}
    inserts = {"tab_notes": tab_paper, "safety": safety_section(), "cite": cite}
    nums = {k: v for k, v in locals().items() if isinstance(v, (int, float, str))}
    md_title, md_abstract, md_body = post_md.render((HERE / "post.md").read_text(encoding="utf-8"), nums, figures, tables, inserts)
    md_plain = _re.sub(r"<[^>]+>", "", md_title)
    SECS = post_md.toc(md_body)
    toc_top = "".join(f'<li><a href="#{i}">{t}</a></li>' for i, t, lvl in SECS if not lvl)
    toc_side = "".join(f'<li{" class=sub" if lvl else ""}><a href="#{i}">{t}</a></li>' for i, t, lvl in SECS)
    return f"""<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>{md_plain}</title>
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
#tab-2 td:first-child{{white-space:normal;min-width:9rem}} #tab-2 td.note{{min-width:13rem}} #tab-2 tr.main-row td{{background:rgba(28,126,214,.07)}} figure.anim iframe{{width:100%;aspect-ratio:960/590;border:0;display:block}} figure.anim figcaption{{font-weight:400}} figure.speed svg{{display:block;margin:0 auto}} figure.speed figcaption{{font-weight:400}} #tab-5 td:nth-child(2),#tab-5 th:nth-child(2){{text-align:right}}
</style></head><body>
<nav class=topnav><a href="../index.html">&larr; All posts</a></nav>
<div class="layout">
<aside class="side-col"><div class="side-byline"><span class="authors"><a href="https://x.com/csinva">Chandan Singh</a></span><time datetime="{tz[:10]}">{datetime.date.fromisoformat(tz[:10]).strftime("%b %-d, %Y")}</time></div>
<div class="side-sticky"><a class="gh" href="https://github.com/voyage-ai/ilogs">{gh_svg}<span>Code</span><span class="repo">voyage-ai/ilogs</span></a>
<nav class="side-toc" aria-label="Table of contents"><div class="side-toc-title">Contents</div><ol>{toc_side}</ol></nav></div></aside>
<article>
<!-- Generated by research/classify/report_01.py from post.md and results/: edit post.md, not this file. -->
<header class="abstract" aria-label="Abstract">
<h1>{md_title}</h1>
<p class="byline"><span class="authors"><a href="https://x.com/csinva">Chandan Singh</a></span><time datetime="{tz[:10]}">{datetime.date.fromisoformat(tz[:10]).strftime("%b %-d, %Y")}</time><a class="gh" href="https://github.com/voyage-ai/ilogs">{gh_svg}<span>Code</span><span class="repo">voyage-ai/ilogs</span></a></p>
{md_abstract}
<div class="cta-row"><nav class="contents" aria-label="Table of contents"><strong>Contents</strong><ol>{toc_top}</ol></nav></div>
</header>

{md_body}
</article>
<div></div></div>
{blog_js}
</body></html>
"""


TABLE_ORDER = {0: 1, 8: 2, 9: 3, 10: 4, 11: 5, 13: 6, 12: 7, 14: 8, 4: 9, 3: 10, 2: 11, 1: 12, 5: 13, 6: 14}  # table number in render() -> number in order of appearance


def _dur(sec):
    """Seconds -> a short duration label (as compress's charts: 5 s, 2 min, 3 h, 4 d)."""
    for lim, div, u in ((60, 1, "s"), (3600, 60, "min"), (86400, 3600, "h"), (float("inf"), 86400, "d")):
        if sec < lim:
            v = sec / div
            return f"{v:.1f} {u}" if v < 10 and u == "s" and v != int(v) else f"{v:.0f} {u}"


def speed_fig(points):
    """Fig. 1 (abstract), in the style of compress's Fig. 1: classification score (y) against inference time per GB on
    12 CPU cores (x, log scale); ilogs-classifier as joined circles in the main color, the other methods as gray squares;
    a 'better' wash and pill in the top-left corner; <title> tooltips. points: [(name, score x100, MiB/s, ours)]."""
    import math
    W, H, L, R, T, B = 760, 330, 58, 24, 16, 50
    pts = [(n, y, 1024 / v, ours) for n, y, v, ours in points if v and v == v and y == y]
    lo, hi = math.log10(0.5), math.log10(2e6)
    ylo = math.floor(min(p[1] for p in pts) * 2) / 2 - 0.5
    yhi = math.ceil(max(p[1] for p in pts) * 2) / 2 + 0.5
    X = lambda t: L + (math.log10(t) - lo) / (hi - lo) * (W - L - R)
    Y = lambda v: T + (1 - (v - ylo) / (yhi - ylo)) * (H - T - B)
    o = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="Classification score against inference time per GB" '
         f'style="max-width:{W}px;font-size:12.5px">',
         f'<defs><radialGradient id="better0" cx="{L}" cy="{T}" r="150" gradientUnits="userSpaceOnUse"><stop offset="0" '
         f'stop-color="#1864ab" stop-opacity="0.10"/><stop offset="1" stop-color="#1864ab" stop-opacity="0"/></radialGradient></defs>'
         f'<rect x="{L}" y="{T}" width="210" height="160" fill="url(#better0)"/>']
    for t, lab in ((1, "1 s"), (10, "10 s"), (60, "1 min"), (600, "10 min"), (3600, "1 h"), (86400, "1 d"), (864000, "10 d")):
        x = X(t)
        o.append(f'<line x1="{x:.1f}" y1="{T}" x2="{x:.1f}" y2="{H - B}" stroke="#e9ecef"/>'
                 f'<text x="{x:.1f}" y="{H - B + 17}" text-anchor="middle" fill="#868e96">{lab}</text>')
    v = ylo
    while v <= yhi + 1e-9:
        y = Y(v)
        o.append(f'<line x1="{L}" y1="{y:.1f}" x2="{W - R}" y2="{y:.1f}" stroke="#e9ecef"/>'
                 f'<text x="{L - 8}" y="{y + 4:.1f}" text-anchor="end" fill="#868e96">{v:g}</text>')
        v += 0.5
    o.append(f'<text x="{(L + W - R) / 2:.0f}" y="{H - 8}" text-anchor="middle" font-size="15" fill="#495057"><tspan font-weight="700" '
             f'fill="#212529">Inference time</tspan> per GB of text, 12 CPU cores</text>'
             f'<text transform="translate(16 {(T + H - B) / 2:.0f}) rotate(-90)" text-anchor="middle" font-size="15" fill="#212529" '
             f'font-weight="700">Classification score</text>')
    ours = [p for p in pts if p[3]]
    if len(ours) > 1:
        o.append('<polyline fill="none" stroke="#1864ab" stroke-width="2" points="'
                 + " ".join(f"{X(t):.1f},{Y(y):.1f}" for _, y, t, _ in sorted(ours, key=lambda p: p[2])) + '"/>')
    for n, y, t, mine in pts:
        cx, cy = X(t), Y(y)
        tip = f"{n}: score {y:.1f}, {_dur(t)} per GB ({1024 / t:,.4g} MiB/s on 12 cores)"
        dark = n in ("Luxical-Two", "Qwen3-Embedding-0.6B")  # black (user, 2026-12-19); TF-IDF and fastText gray as compress's baselines
        mk = (f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="7.5" fill="#1864ab" fill-opacity=".85" stroke="#145591" stroke-width="1.5"/>' if mine else
              f'<rect x="{cx - 6:.1f}" y="{cy - 6:.1f}" width="12" height="12" rx="1.5" fill="{"#212529" if dark else "#b4b9be"}" '
              f'stroke="{"#000000" if dark else "#818588"}" stroke-width="1.2"/>')
        col = "#1864ab" if mine else "#212529" if dark else "#495057"
        right = cx > W - R - 190  # near the right edge: label left of the point; ours above it (the pink sweep runs at its height)
        lx, ly, anc = (cx, cy - 14, "middle") if mine else (cx - 12, cy + 4.5, "end") if right else (cx + 12, cy + 4.5, "start")
        lab = f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anc}" pointer-events="none" fill="{col}" font-weight="{700 if mine else 600 if dark else 400}">{E(n)}</text>'
        o.append(f'<g data-num="{E(n)}"><title>{E(tip)}</title>{mk}</g>{lab}')  # label outside: the animation centers on the mark
    px, py = L + 8, T + 7
    o.append(f'<g pointer-events="none"><rect x="{px}" y="{py}" width="66" height="19" rx="9.5" fill="#e7f1fb" stroke="#a5c8ec"/>'
             f'<path d="M{px + 15} {py + 13.5} L{px + 8} {py + 6.5} M{px + 8} {py + 11} L{px + 8} {py + 6.5} L{px + 12.5} {py + 6.5}" '
             f'fill="none" stroke="#1864ab" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>'
             f'<text x="{px + 20}" y="{py + 13.3}" fill="#1864ab" font-size="10" font-weight="700" letter-spacing="1.2">BETTER</text></g>')
    o.append("</svg>")
    return "".join(o)


def speed_anim(points):
    """compress's Fig. 1 scroll animation (ilogs_research/fig1_anim.py, imported read-only; user, 2026-12-19: 'add the pink line
    animation as in the other blog post'): ilogs-classifier 4B turns pink, a dashed pink line sweeps right at its score, and at each
    baseline a pink line drops or rises to it with ilogs-classifier's speedup over it (12-core time per GB, as in Table 0)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("fig1_anim", HERE.parent / "compress" / "ilogs_research" / "fig1_anim.py")
    fa = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fa)
    sp = {n: v for n, _, v, _ in points}
    top = "ilogs-classifier"
    # (target, label, (dx, dy, anchor, 'pt' = relative to the point or 'line' = to the dashed line))
    T = [("fastText", "{}", (0, 24, "middle", "pt")), ("TF-IDF", "{}", (0, 24, "middle", "pt")),
         ("Luxical-Two", "{} faster", (0, -10, "middle", "line")), ("Qwen3-Embedding-0.6B", "{} faster", (-14, 26, "end", "pt"))]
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


def build():
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(number_links(green(renumber(render()))))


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
