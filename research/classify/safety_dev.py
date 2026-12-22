"""Internal report on how the safety classifiers of the post were developed: every round, variant and table, moved out of the post
(user, 2026-12-21). Writes internal_safety.html, which the post and the posts index do not link to. Rebuild after report_01.py:
    .venv/bin/python safety_dev.py
"""
import json
import re
from pathlib import Path

from report_01 import E, FINAL_COLS, HERE, RES, SAFETY_NAMES, dd, green, number_links, speeds

SAFETY_JOBS = "2703492"  # Slurm jobs still training safety classifiers (status line of Sec. 3)
SAFETY_METHODS = [  # (key, results/safety/<dir>, column name, speed key of Table 1)
    ("tfidf", "tfidf", "TF-IDF", "sklearn-tfidf"), ("fasttext", "fasttext", "fastText", "fasttext"),
    ("luxical-two", "luxical-two", "Luxical-Two", "luxical-two"),
    ("auglinear-0.6b", "auglinear-0.6b", "ilogs-classifier, 0.6B", "auglinear-dict"),
    ("auglinear-4b", "auglinear-4b", "ilogs-classifier, 4B", "auglinear-dict-mf1")]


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


LATER = """<h2 id=sec-2>2. Later experiments, not in the final model</h2>
<ul>
<li><b>More data variants</b> (2026-12-21; results/safety_augx_v2 and _v3, names with w125, w1245 and w1246;
effects in results/safety_syn_effect_v2 and _v3): none beats the final pick.
The closest was phishing, 80.1 dev AUC on unseen datasets against the pick's 83.6.</li>
<li><b>Weight edits from the train split only</b> (sc/wsp.py xsrc; edits aimed at the unseen datasets): no gain on unseen rows
for any category, and large losses for phishing.</li>
<li><b>Weight edits</b> (results/safety_wsp_v2 and _v3, sc/wsp.py): about +4.4 AUC on unseen rows for phishing and +0.5 for high-stakes
advice. Not in the final model (decided 2026-12-21): the edits come from an agent reading training errors, not a repeatable method.</li>
<li><b>Use of the eval sets</b>: every pick uses the dev half only. The test half was printed in many rounds, so it informed the
design of later variants, and its unseen datasets are the same ones as on the dev half.</li>
</ul>"""
ORDER = {n: i + 1 for i, n in enumerate((8, 9, 10, 11, 13, 12, 14))}  # internal table number -> order of appearance


def main():
    h = safety_section()
    h = re.sub(r'<a href="#tab-0">Table 0</a>', '<a href="index.html#tab-1">Table 1 of the post</a>', h)
    h = re.sub(r"sec-3", "sec-1", h).replace("Sec. 3", "Sec. 1")
    h = re.sub(r"(<h[23] id=sec-1[^>]*>)3", r"\g<1>1", h).replace("Results: safety classifiers", "Development rounds")
    h = re.sub(r'(id=|href="#)tab-(\d+)', lambda m: f"{m[1]}tab-{ORDER[int(m[2])]}", h)
    h = re.sub(r'(<a href="#tab-\d+">|<strong>|\u00a7)Table (\d+)', lambda m: f"{m[1].replace(chr(167), '')}Table {ORDER[int(m[2])]}", h)
    post = (HERE / "index.html").read_text()
    css = "".join(re.findall(r"<style>.*?</style>", post, re.S))
    page = f"""<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<meta name=robots content=noindex><title>Internal: development of the safety classifiers</title>
<link rel=stylesheet href="../compress/reports/theme.css">{css}</head><body><article>
<!-- Generated by research/classify/safety_dev.py: edit the script, not this file. -->
<h1>Internal: development of the safety classifiers</h1>
<p>Working record of the rounds behind the safety classifiers of <a href="index.html">the post</a>, which reports only the final models.</p>
{h}
{LATER}
</article></body></html>"""
    (HERE / "internal_safety.html").write_text(number_links(green(page)))
    print("wrote", HERE / "internal_safety.html")


if __name__ == "__main__":
    main()
