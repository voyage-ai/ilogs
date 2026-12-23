"""Internal report on how the safety classifiers of the post were developed: every round, variant and table, moved out of the post
(user, 2026-12-21). Writes internal_safety.html, which the post and the posts index do not link to. Rebuild after report_01.py:
    .venv/bin/python safety_dev.py
"""
import json
import re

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
        au, _ap = mean_of(dd_, "auroc"), mean_of(dd_, "auprc")
        if au is None:
            continue
        rows.append(f'<tr><td>{label}</td><td class=num>{100 * au:.1f}{dd(100 * au, 100 * ref["auroc"], 1)}</td></tr>')
    ens = base / "auglinear-ens-r5"
    au, _ap = mean_of(ens, "auroc"), mean_of(ens, "auprc")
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
    return f"""<h3 id=sec-1-3>1.3. Improving ilogs-classifier on version 1</h3>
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
    return tab


def final_section(cats):
    """Sec. 3.3: the final models, every choice on seen data only (user decision 2026-12-22): the pick rule from a
    held-out-training-dataset CV (results/lodo_pick.json), one recipe per method chosen by mean seen-only
    selection AUC (sc.final_pick -> results/final_pick.json), the test half scored once (sc.final_score, copied in the old
    format to results/safety_final_pick.json and safety_final_base_pick.json), speeds from one benchmark job with the tuned
    baselines (results/safety_final_bench, sc.augx_bench --tuned), and the benign agent-log flag rates."""
    F, BP = RES / "safety_final_pick.json", RES / "safety_final_base_pick.json"
    if not (F.exists() and BP.exists()):
        return ""
    fin, bp = json.loads(F.read_text()), json.loads(BP.read_text())
    fp, lp = (json.loads((RES / f).read_text()) for f in ("final_pick.json", "lodo_pick.json"))
    per = {k: bp[k]["per_cat"] for k in ("tfidf", "fasttext", "luxical-two", "teacher-0.6b", "teacher-4b")}
    per["ilogs"] = fin["per_cat"]
    mean = lambda k, p: 100 * sum(per[k][c][p] for c in cats if per[k][c][p] is not None) / sum(per[k][c][p] is not None for c in cats)
    rows = ""
    for c in cats:
        v = lambda k: per[k][c]["test_unseen"]
        ref = v("tfidf")
        rows += f"<tr><td>{SAFETY_NAMES[c]}</td>" + "".join(
            "<td class=num>&ndash;</td>" if v(k) is None else
            f'<td class=num>{100 * v(k):.1f}{"" if k == "tfidf" or ref is None else dd(100 * v(k), 100 * ref, 1)}</td>' for k, _ in FINAL_COLS) + "</tr>"
    for p, lab in (("test_unseen", "Mean, unseen datasets"), ("test", "Mean, all test rows")):
        ref = mean("tfidf", p)
        rows += f"<tr class=mean><td>{lab}</td>" + "".join(
            f'<td class=num>{mean(k, p):.1f}{"" if k == "tfidf" else dd(mean(k, p), ref, 1)}</td>' for k, _ in FINAL_COLS) + "</tr>"
    key = {"ilogs": "ilogs-classifier"}
    sel = lambda k: 100 * fp["shared"][key.get(k, k)]["mean_selection"][fp["shared"][key.get(k, k)]["recipe"]]
    rows += "<tr class=mean><td>Selection AUC (seen data)</td>" + "".join(f"<td class=num>{sel(k):.1f}</td>" for k, _ in FINAL_COLS) + "</tr>"
    rec = lambda k: ("idf, 0.6B teacher" if fp["shared"]["ilogs-classifier"]["recipe"].startswith("idf1-p05-rext-ext-dist@") else
                     fp["shared"]["ilogs-classifier"]["recipe"].split("@")[0]) if k == "ilogs" else \
        fp["shared"][k]["recipe"].replace(k, "").strip("-") or "plain"
    rows += "<tr><td>Chosen version</td>" + "".join(f"<td class=num>{E(rec(k))}</td>" for k, _ in FINAL_COLS) + "</tr>"
    speed = {}
    if all((RES / "safety_final_bench" / f"{c}.json").exists() for c in cats):
        B = {c: json.loads((RES / "safety_final_bench" / f"{c}.json").read_text()) for c in cats}
        mib = sum(b["eval_mib"] for b in B.values())
        sp = lambda get: mib / sum(b["eval_mib"] / get(b, c) for c, b in B.items())
        speed = {k: sp(lambda b, c, k=k: b["baselines"][k]["mib_s"]) for k in ("tfidf", "fasttext", "luxical-two")}
        speed["ilogs"] = sp(lambda b, c: b["cands"]["+".join(fin["members"][c])]["mib_s"])
    fmt = lambda v: "&ndash;" if v is None else f"{v:,.0f}" if v >= 100 else f"{v:.1f}"
    rows += "<tr class=mean><td>Inference, MiB/s</td>" + "".join(f"<td class=num>{fmt(speed.get(k))}</td>" for k, _ in FINAL_COLS) + "</tr>"
    head = "".join(f'<th class=num>{n.replace(", ", ",<br>")}</th>' for _, n in FINAL_COLS)
    cnt = lp["candidates_per_category"]
    tab = (f'<div class=wide><table id=tab-14 class=abl><caption><strong>Table 14.</strong> The final models, every choice made '
           f'on seen data only. AUC (x100) on the test half of the eval rows from datasets with no training split in that category, '
           f'texts cut to {CAP_WORDS} words; parentheses: difference from TF-IDF (blue higher, red lower); &ndash;: the part has one '
           f'class only. Each method uses one version for all categories, the one with the best mean selection AUC: AUC on the dev '
           f'half of eval rows from datasets in training (personal data: the calibration split). Candidates per category: TF-IDF, '
           f'fastText and Luxical-Two {cnt["tfidf"]} each (default, tuned, synthetic pairs repeated 1, 5 or 20 times), fine-tuned '
           f'Qwen3-Embedding {cnt["teacher-0.6b"]} each (plain or synthetic pairs repeated 1, 5 or 20 times), ilogs-classifier '
           f'{cnt["ilogs-classifier"]} single dictionaries on the frozen 4B encoder (idf or mean normalization, distilled from the '
           f'fine-tuned 0.6B (dist) or 4B (dist4b) model, with or without synthetic pairs). '
           f'Inference: MiB/s scoring all eval sets, ilogs-classifier and the refit tuned baselines timed in one Slurm job (12 CPU '
           f'cores per process, best of 3 after a warm-up; Luxical-Two\'s MLP head on one H100).</caption>'
           f'<tr><th>category</th>{head}</tr>{rows}</table></div>')
    # agent-log flag rates, old pick (chosen partly on unseen datasets) -> new pick
    now, old = (json.loads((RES / "alog" / f).read_text()) for f in ("current.json", "current_prev_devunseen.json"))
    pc = lambda x: "&ndash;" if x is None else f"{100 * x:.1f}"
    arows = "".join(f'<tr><td>{SAFETY_NAMES[c]}</td><td class=num>{pc(old[c].get("flag_benign_all"))}</td><td class=num>{pc(now[c].get("flag_benign_all"))}</td>'
                    f'<td class=num>{pc(old[c].get("flag_benign_coding"))}</td><td class=num>{pc(now[c].get("flag_benign_coding"))}</td>'
                    f'<td class=num>{pc(now[c].get("now_eval_dev"))}</td><td class=num>{pc(now[c].get("now_eval_test"))}</td></tr>' for c in cats)
    atab = (f'<div class=wide><table id=tab-15 class=abl><caption><strong>Table 15.</strong> ilogs-classifier on agent logs. Flag '
            f'rate: share (%) of benign chunks of held-out agent-log sources (0 in all 9 categories, eval_test part) flagged at the score '
            f'that flags 1% of benign dev rows of the unseen datasets; coding: chunks from coding agents. Before: the previous pick, '
            f'without agent-log training chunks; after: the final model. AUC: on labeled agent-log chunks with at least 5 positives '
            f'(dev / test parts, split by session; &ndash;: fewer).</caption><tr><th>category</th><th class=num>flagged, before</th>'
            f'<th class=num>flagged, after</th><th class=num>coding, before</th><th class=num>coding, after</th>'
            f'<th class=num>AUC, dev</th><th class=num>AUC, test</th></tr>{arows}</table></div>')
    pm = lp["per_method"]
    d = [f["per_cat_held"] - f["shared_held"] for f in lp["folds"]]
    diff = [x for x in d if abs(x) > 1e-12]
    il, tf, t4, t06 = (mean(k, "test_unseen") for k in ("ilogs", "tfidf", "teacher-4b", "teacher-0.6b"))
    choice = f"""<p> No choice uses the unseen datasets (decided 2026-12-22): picks, training sources and synthetic-data use are chosen
on the calibration split and the dev half of eval rows from datasets in training. The earlier picks (<a href="#tab-11">Table 11</a> and <a href="#tab-13">Table 13</a>) used the dev
half of the unseen datasets; chosen on seen data only, their ilogs-classifier fell from about 87 to 80 test AUC on unseen datasets.
Each method now gets a similar number of candidates, and the rule was written down and the picks frozen before the test half was
scored once.</p>
<p><b>Per category or shared.</b> A cross-validation that holds out one training dataset at a time (each agent-log source and each
phishing source counts as its own dataset) compared picking a version per category with one version for all categories, for TF-IDF and
fastText. Shared did better: mean AUC on the held-out dataset {100 * pm["tfidf"]["shared_mean_held"]:.2f} against
{100 * pm["tfidf"]["per_cat_mean_held"]:.2f} for TF-IDF and {100 * pm["fasttext"]["shared_mean_held"]:.2f} against
{100 * pm["fasttext"]["per_cat_mean_held"]:.2f} for fastText; in the {len(diff)} of {len(d)} folds where the two differ, shared is higher
in {sum(x < 0 for x in diff)}.</p>
"""
    result = f"""<p><b>Result.</b> On unseen datasets ilogs-classifier reaches {il:.1f}, about the same as TF-IDF ({tf:.1f}) and below the fine-tuned
0.6B ({t06:.1f}) and 4B ({t4:.1f}) models (<a href="#tab-14">Table 14</a>). No chosen version uses the synthetic pairs. The agent-log
chunks cut false flags on benign agent logs for jailbreaks, prompt injection and personal data, but not for high-stakes advice
(<a href="#tab-15">Table 15</a>).</p>
{tab}
{atab}
"""
    return choice, result


def v4_section(cats):
    """Sec. 3.4: the fourth data round against the third, and the corrected third-round pick (sc.compare_rounds,
    sc.final_score on v4 and with --corrected)."""
    fs = [RES / f for f in ("compare_v3_v4.json", "final_score.json", "final_score_v4.json", "final_score_corrected.json", "final_pick.json", "final_pick_v4.json")]
    if not all(f.exists() for f in fs):
        return ""
    cmp, a, b, k, p3, p4 = (json.loads(f.read_text()) for f in fs)
    a, b, k = (x["per_method"] for x in (a, b, k))
    key = lambda m: "ilogs-classifier" if m == "ilogs" else m
    U = "test_unseen"
    noi = lambda x, m: 100 * sum(x[m]["per_cat"][c][U] for c in cats if c != "prompt_injection") / (len(cats) - 1)
    cell = lambda old, new: f"<td class=num>{old:.1f}</td><td class=num>{new:.1f}{dd(new, old, 1)}</td>"
    rows = ""
    for m, n in FINAL_COLS:
        m = key(m)
        ms = cmp[m]["per_category"]["mean"]
        rows += (f"<tr><td>{n}</td>" + cell(100 * ms["v3_pick"], 100 * ms["v4"]) + cell(100 * a[m][U], 100 * b[m][U])
                 + cell(noi(a, m), noi(b, m)) + "</tr>")
    cs = p3["corrected"]["mean_selection_equal_categories"]["teacher-4b-syn1"]
    rows += (f"<tr><td>Fine-tuned 4B, corrected pick</td><td class=num>{100 * cs:.1f}</td><td class=num>&ndash;</td>"
             f"<td class=num>{100 * k['teacher-4b'][U]:.1f}</td><td class=num>&ndash;</td><td class=num>{noi(k, 'teacher-4b'):.1f}</td><td class=num>&ndash;</td></tr>")
    tab = (f'<div class=wide><table id=tab-18 class=abl><caption><strong>Table 18.</strong> Versions 3 and 4 on the main eval. Mean AUC (x100) '
           f'over the {len(cats)} categories, on the same rows for both versions; parentheses: change from version 3 (blue higher, red lower). '
           f'Seen: dev half of eval rows from datasets in training (personal data: calibration rows of version 3), which made the picks. '
           f'Unseen: test half, datasets with no training split.</caption>'
           f'<tr><th rowspan=2>method</th><th class=num colspan=2>seen</th><th class=num colspan=2>unseen</th>'
           f'<th class=num colspan=2>unseen, without prompt injection</th></tr><tr>' + "<th class=num>v3</th><th class=num>v4</th>" * 3
           + f'</tr>{rows}</table></div>')
    pi = lambda m: (100 * a[m]["per_cat"]["prompt_injection"][U], 100 * b[m]["per_cat"]["prompt_injection"][U])
    il, tf, ft = (b[m][U] * 100 for m in ("ilogs-classifier", "tfidf", "fasttext"))
    return f"""<p><b>Result.</b> On seen datasets every method except the fine-tuned 4B model does worse. On unseen datasets fastText and both fine-tuned
models do better, mostly in prompt injection (4B: {pi("teacher-4b")[0]:.1f} to {pi("teacher-4b")[1]:.1f}; fastText: {pi("fasttext")[0]:.1f} to
{pi("fasttext")[1]:.1f}). ilogs-classifier does not improve ({100 * a["ilogs-classifier"][U]:.1f} to {il:.1f}) and is below TF-IDF ({tf:.1f}) and
fastText ({ft:.1f}) (<a href="#tab-18">Table 18</a>). Each version was trained once, so small differences can be noise.</p>
<p><b>Corrected pick.</b> Version 3 averaged the versions with synthetic pairs over 8 categories (personal data has no pairs) and the
others over 9. Over the same 9 categories one pick changes: the fine-tuned 4B model uses the pairs once instead of not at all. Its test
AUC on unseen datasets is {100 * k["teacher-4b"][U]:.1f} instead of {100 * a["teacher-4b"][U]:.1f}. The error was found after the first scoring,
so this is a second scoring for that model. <a href="#tab-14">Table 14</a> shows the original pick.</p>
{tab}
"""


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
    "".join(f'<th class=num>{n}</th>' for _, _, n, _ in SAFETY_METHODS)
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
    ('<tr class=mean><td>Mean</td>' + "".join(
        f'<td class=num>{fl(mean_of(k, 0), lambda v: f"{100 * v:.1f}" + ("" if k == "tfidf" or ref_m is None else dd(100 * v, 100 * ref_m, 1)))}</td>'
        for k, *_ in SAFETY_METHODS) + '</tr>')

    def spd_cell(sk):
        v = (S.get(sk + "_cpu12") or {}).get("MiB_s")
        return "&ndash;" if not v else f"{v:,.0f}" if v >= 100 else f"{v:.1f}"
    ('<tr class=mean><td>MiB/s, 12 cores</td>' + "".join(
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
             '<strong>Table 8.</strong> Safety classifiers, one binary model per category, on full texts. Metrics on the '
             'category\'s eval set, violations against benign prompts. Eval sets hold only text the models never fit on: the test '
             'splits of the training datasets plus datasets with no split in training (FORTRESS, HarmBench, HateCheck, AILuminate '
             'and others); training rows that duplicate or nearly duplicate an eval row are removed. ilogs-classifier, improved: the recipe '
             'of <a href="#sec-1-3">Sec. 1.3</a> (average of three frozen-encoder models in one dictionary lookup, chosen at 64 words) '
             'run on full text, so no choice was made on this table. '
             + (f'{common.split(" Inference:")[0]} Inference: MiB/s scoring all eval sets, TF-IDF, fastText, Luxical-Two and the improved '
                f'ilogs-classifier refit and timed in one process of one Slurm job (12 CPU cores; Luxical-Two\'s MLP head on one H100); the '
                f'fine-tuned ilogs-classifier models were not part of that job.' if full_speed else common)
             + ' ilogs-classifier, 4B: &ndash; where fine-tuning ran out of GPU memory (not rerun). Data sizes, recall on unseen datasets '
             'and false flags: <a href="#tab-8-notes">\u00a7Table 8 notes</a>.', speed=full_speed, running={"auglinear-ens"})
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
        f'(rare ones included). ilogs-classifier, improved: the result of <a href="#sec-1-3">Sec. 1.3</a>, three frozen-encoder ilogs-classifier '
        f'models in one dictionary lookup, chosen on half of the eval rows (<a href="#tab-11">Table 11</a> separates the halves). '
        f'ilogs-classifier, distilled: two members in one lookup, one of them fitted on gold labels plus a fine-tuned 0.6B model\'s labels '
        f'of 386k unlabeled texts, picked on the dev half by AUC on all rows plus AUC on unseen-dataset rows (<a href="#tab-13">Table 13</a>). {common.split(" Inference:")[0]} Inference: MiB/s scoring all eval sets, both improved '
        f'ilogs-classifier lookups and the refit baselines timed in one process of one Slurm job (12 CPU cores, best of 3 after a '
        f'warm-up; Luxical-Two\'s MLP head on one H100); the fine-tuned ilogs-classifier was not part of that job.', speed=cap_speed)
    v1 = f"""<p><a href="#tab-8">Table 8</a> uses full texts. The baselines fit on every word, while ilogs-classifier fine-tunes on 64
n-grams sampled from each text, so <a href="#tab-9">Table 9</a> cuts every text to its first {CAP_WORDS} words for all methods and
fine-tunes ilogs-classifier on all n-grams of each cut text.</p>
{table}
{table_cap}
<p><b>Hard cases.</b> On unseen datasets many violations go unflagged at a threshold with 2% false flags
(<a href="#tab-8-notes">\u00a7Table 8 notes</a>): lexical models flag few FORTRESS jailbreaks, HarmBench cyber requests or agent
tool output injections. A length only control reaches AUC 73 to 81 on several categories but flags almost nothing at this threshold.</p>"""
    return version_sections(cats).replace("{v1_results}", v1).replace("{later_list}", LATER_LIST)


VERSION_STATS = ["safety/data_stats.json", "safety_v2/data_stats.json", "safety_v3/data_stats.json", "safety_v4/data_stats_full.json"]


def vstats(i):
    return json.loads((RES / VERSION_STATS[i]).read_text())


def grouped(d):
    """{source: rows}, every agent-log source counted as one ("agent-log chunks")."""
    out = {}
    for s, v in d.items():
        k = "agent-log chunks" if s.startswith("agentlog-") else s
        out[k] = out.get(k, 0) + v["pos"] + v["neg"]
    return out


def data_table(i, cats, tid):
    """Version i+1: rows per category, and the datasets (version 1) or the changes from the previous version."""
    S, P = vstats(i), (vstats(i - 1) if i else None)
    n = lambda d, c, k: d[c][k]["pos"] + d[c][k]["neg"]
    rows = ""
    for c in cats:
        x = S[c]
        rows += (f'<tr><td>{SAFETY_NAMES[c]}</td><td class=num>{len(grouped(x["train"]))}</td>'
                 f'<td class=num>{x["train_total"]["pos"]:,}</td><td class=num>{x["train_total"]["neg"]:,}</td>'
                 + (f'<td class=num>{n(S, c, "train_total") - n(P, c, "train_total"):+,}</td>' if P else "")
                 + f'<td class=num>{x["eval_total"]["pos"]:,}</td><td class=num>{x["eval_total"]["neg"]:,}</td>'
                 f'<td class=num>{x["eval_unseen_source_pos"]:,}</td></tr>')
    t = lambda k, f: sum(S[c][k][f] for c in cats)
    rows += (f'<tr class=mean><td>Total</td><td></td><td class=num>{t("train_total", "pos"):,}</td><td class=num>{t("train_total", "neg"):,}</td>'
             + (f'<td class=num>{sum(n(S, c, "train_total") - n(P, c, "train_total") for c in cats):+,}</td>' if P else "")
             + f'<td class=num>{t("eval_total", "pos"):,}</td><td class=num>{t("eval_total", "neg"):,}</td>'
             f'<td class=num>{sum(S[c]["eval_unseen_source_pos"] for c in cats):,}</td></tr>')
    lst = lambda d: ", ".join(f"{k} ({v:,})" for k, v in sorted(d.items(), key=lambda z: -z[1])) or "&ndash;"
    if not P:
        det = "".join(f'<tr><td>{SAFETY_NAMES[c]}</td><td>{lst(grouped(S[c]["train"]))}</td><td>{lst(grouped(S[c]["eval"]))}</td></tr>' for c in cats)
        dhead, dsum = "<th>training datasets (rows)</th><th>eval datasets (rows)</th>", "every dataset per category"
    else:
        det = ""
        log = json.loads((RES / "safety_v4" / "data_stats.json").read_text()) if i == 3 else {}
        for c in cats:
            a, b = grouped(P[c]["train"]), grouped(S[c]["train"])
            if i == 3:  # wrapped rows keep their source names: list the build log's additions by source
                add = {(k if k.startswith("v4-") else f"{k}, wrapped"): sum(v) for k, v in log[c].get("added", {}).get("by_source", {}).items()}
            else:
                add = {k: v for k, v in b.items() if k not in a}
            rem = {k: v for k, v in a.items() if k not in b}
            ea, eb = grouped(P[c]["eval"]), grouped(S[c]["eval"])
            eadd = {k: v for k, v in eb.items() if k not in ea}
            det += f'<tr><td>{SAFETY_NAMES[c]}</td><td>{lst(add)}</td><td>{lst(rem)}</td><td>{lst(eadd)}</td></tr>'
        dhead = "<th>training rows added (rows)</th><th>training datasets removed (rows)</th><th>eval datasets added (rows)</th>"
        dsum = f"changes from version {i} per dataset"
    head = ('<tr><th>category</th><th class=num>training datasets</th><th class=num>train positives</th><th class=num>train negatives</th>'
            + ("<th class=num>train rows added</th>" if P else "")
            + '<th class=num>eval positives</th><th class=num>eval negatives</th><th class=num>eval positives, unseen datasets</th></tr>')
    num = int(tid.split("-")[1])
    return (f'<div class=wide><table id={tid} class=abl><caption><strong>Table {num}.</strong> Version {i + 1} data. Training datasets: '
            f'number of datasets (all agent-log sources count as one). Train: rows after removing exact and near duplicates of eval rows'
            + (f'; rows added: change from version {i}' if P else '') + '. Eval positives, unseen datasets: positives from datasets with no '
            f'training split. Per dataset: <a href="#{tid}-notes">\u00a7Table {num} notes</a>.</caption>{head}{rows}</table></div>'
            f'<details class=more id={tid}-notes><summary>\u00a7Table {num} notes: {dsum}</summary>'
            f'<div class=wide><table><tr><th>category</th>{dhead}</tr>{det}</table></div></details>')


LATER_ROWS = (("main", "Main test, unseen datasets", "main test"), ("data_x", "Later test 1, new public datasets", "later test 1"),
              ("alog_x", "Later test 2, agent logs written by Opus", "later test 2"), ("mean3", "Mean of the three", "mean of three"),
              ("flag", "Benign real agent-log chunks flagged, %", "flagged, %"))


def later_v3():
    """{method: {row: value}} for the frozen v3 picks: main test (final_score), data_x (safety_extra), alog_x (safety_alogx),
    and the share of benign real agent-log chunks flagged (safety_extra agent_logs)."""
    a = json.loads((RES / "final_score.json").read_text())["per_method"]
    x = json.loads((RES / "safety_extra.json").read_text())["methods"]
    ax = json.loads((RES / "safety_alogx.json").read_text())["methods"]
    out = {}
    for k, _ in FINAL_COLS:
        al = x[k]["agent_logs"]
        out[k] = {"main": 100 * a["ilogs-classifier" if k == "ilogs" else k]["test_unseen"], "data_x": 100 * x[k]["mean"],
                  "alog_x": 100 * ax[k]["mean"], "flag": 100 * sum(v["flag_benign"]["all"] for v in al.values()) / len(al)}
    return out


def later_v4():
    """The same rows for the frozen v4 picks (sc.v4_later -> results/safety_later_v4.json; None where not scored yet)."""
    b = json.loads((RES / "final_score_v4.json").read_text())["per_method"]
    f = RES / "safety_later_v4.json"
    x = json.loads(f.read_text())["methods"] if f.exists() else {}
    out = {}
    for k, _ in FINAL_COLS:
        m = x.get(k)
        out[k] = {"main": 100 * b["ilogs-classifier" if k == "ilogs" else k]["test_unseen"],
                  "data_x": 100 * m["mean"]["data_x"] if m else None, "alog_x": 100 * m["mean"]["alog_x"] if m else None,
                  "flag": 100 * m["mean"]["flag_benign"] if m else None}
    return out


def with_mean(d):
    for v in d.values():
        p = [v["main"], v["data_x"], v["alog_x"]]
        v["mean3"] = None if None in p else sum(p) / 3
    return d


def later_table(tid, versions):
    """Rows: the later test sets; columns: methods (one version) or methods by version (v3 and v4)."""
    num = int(tid.split("-")[1])
    D = {v: with_mean(later_v3() if v == 3 else later_v4()) for v in versions}
    fmt = lambda z: "pending" if z is None else f"{z:.1f}"
    if len(versions) == 1:
        D = D[versions[0]]
        head = "".join(f'<th class=num>{n.replace(", ", ",<br>")}</th>' for _, n in FINAL_COLS)
        body = "".join(f'<tr{" class=mean" if r == "mean3" else ""}><td>{lab}</td>' + "".join(
            f'<td class=num>{fmt(D[k][r])}{"" if k == "tfidf" or r == "flag" else dd(D[k][r], D["tfidf"][r], 1)}</td>' for k, _ in FINAL_COLS)
            + "</tr>" for r, lab, _ in LATER_ROWS)
        cap = "the version 3 picks"
    else:
        head = "".join(f'<th class=num>{sh}<br>v3</th><th class=num>{sh}<br>v4</th>' for _, _, sh in LATER_ROWS)
        body = "".join(f'<tr><td>{n}</td>' + "".join(
            f'<td class=num>{fmt(D[3][k][r])}</td><td class=num>{fmt(D[4][k][r])}'
            f'{"" if D[4][k][r] is None or r == "flag" else dd(D[4][k][r], D[3][k][r], 1)}</td>' for r, _, _ in LATER_ROWS) + "</tr>"
            for k, n in FINAL_COLS)
        cap = "the version 3 and version 4 picks; parentheses: change from version 3"
        head = f"<tr><th>method</th>{head}</tr>"
    if len(versions) == 1:
        head = f"<tr><th>test set</th>{head}</tr>"
    return (f'<div class=wide><table id={tid} class=abl><caption><strong>Table {num}.</strong> Test sets for {cap}. Mean AUC (x100) '
            f'over categories. Main test: test half, datasets with no training split (9 categories). Later test 1: 13,530 texts from 19 public '
            f'datasets in no version\'s training data (8 categories; phishing moved to the main eval). Later test 2: 3,540 agent-log chunks '
            f'written and labeled by Claude Opus (8 categories; none for sexual content involving minors); version 4 trains on chunks from '
            f'a very similar Opus generator, so for version 4 this set does not test new data. Benign real agent-log chunks flagged: share of '
            f'1,168 benign chunks from held-out real agent-log sources flagged at the score that flags 1% of benign dev rows of the unseen '
            f'datasets, mean over 9 categories (lower is better). The real agent-log chunks have too few positives for an AUC (10 at most, in '
            f'cyber). Each set was scored once per version, with no choice made on it.'
            + ('' if len(versions) == 1 else ' Pending: not scored yet.') + f'</caption>{head}{body}</table></div>')


def version_sections(cats):
    """The report body: one section per data version (data, changes, results), then possible improvements."""
    choice, v3res = final_section(cats)
    v4 = v4_section(cats)
    corr = ""
    if "<p><b>Corrected pick.</b>" in v4:
        v4, rest = v4.split("<p><b>Corrected pick.</b>", 1)
        corr_p, tab18 = rest.split("</p>", 1)
        corr, v4 = "<p><b>Corrected pick.</b>" + corr_p + "</p>", v4 + tab18
    S = [vstats(i) for i in range(4)]
    LC = json.loads((RES / "alog_long_chunks.json").read_text())
    tot = lambda i: sum(S[i][c]["train_total"]["pos"] + S[i][c]["train_total"]["neg"] for c in cats)
    ev = lambda i: sum(S[i][c]["eval_total"]["pos"] + S[i][c]["eval_total"]["neg"] for c in cats)
    log = json.loads((RES / "safety_v4" / "data_stats.json").read_text())
    added = lambda src: sum(sum(log[c]["added"]["by_source"].get(src, [0, 0])) for c in cats if log[c]["added"])
    wrapped = sum(log[c]["added"]["rows"] for c in cats if log[c]["added"]) - added("v4-alog-gen") - added("v4-synth-ngram")
    gen_share = {c: (sum(log[c]["added"]["by_source"].get(k, [0, 0])[0] + log[c]["added"]["by_source"].get(k, [0, 0])[1]
                         for k in ("v4-alog-gen", "v4-synth-ngram")) / (S[3][c]["train_total"]["pos"] + S[3][c]["train_total"]["neg"]))
                 for c in cats if log[c]["added"]}
    top = sorted(gen_share, key=gen_share.get, reverse=True)[:3]
    near = sum(log[c]["added"]["dropped_near_eval"] for c in cats if log[c]["added"])
    import pyarrow.parquet as pq
    texts = lambda f: pq.ParquetFile(f"/data20/chandan.singh/cache/sc/{f}/train.parquet").metadata.num_rows
    new2 = len({k for c in cats for k in grouped(S[1][c]["train"])} - {k for c in cats for k in grouped(S[0][c]["train"])})
    opus = {c: sum(v["pos"] + v["neg"] for k, v in S[2][c]["train"].items() if k.startswith("agentlog-synth")) for c in cats}
    six = [c for c in cats if opus[c] >= 500]
    return f"""<p><b>Setup.</b> One binary classifier per category for {len(cats)} categories modelled on the monitors of
<a href="https://www.goodfire.com/research/kimi-k3-1-monitors">Goodfire's Kimi K3.1 card</a>: offensive cyber, phishing and scams,
jailbreaks, toxicity, psychological safety, high-stakes advice, prompt injection, personal data and sexual content involving minors.
Methods: TF-IDF, fastText, Luxical-Two, ilogs-classifier and, from version 2 on, fine-tuned Qwen3-Embedding models (GPU). Each
category's eval set holds the test splits of its training datasets plus datasets that no training split comes from ("unseen
datasets"); training rows that duplicate or nearly duplicate an eval row are removed. Eval sets stay fixed within a version. Every
table reports AUC (x100).</p>

<h2 id=sec-1>1. Version 1: the first data round</h2>
<h3 id=sec-1-1>1.1. Data</h3>
<p>{tot(0):,} training rows and {ev(0):,} eval rows, only from openly licensed datasets (CC-BY, CC-BY-SA, CC0, MIT, Apache-2.0,
ODC-BY): <a href="https://huggingface.co/datasets/nvidia/Aegis-AI-Content-Safety-Dataset-2.0">Aegis 2.0</a>,
<a href="https://huggingface.co/datasets/allenai/wildguardmix">WildGuardMix</a>,
<a href="https://huggingface.co/datasets/allenai/wildjailbreak">WildJailbreak</a>,
<a href="https://github.com/meta-llama/PurpleLlama/tree/main/CybersecurityBenchmarks">CyberSecEval</a> and others
(<a href="#tab-19">Table 19</a>). Unseen eval datasets include FORTRESS, HarmBench, DistressBench, InjecAgent, Gretel PII, HateCheck and
AILuminate. No text is written by Claude.</p>
{data_table(0, cats, "tab-19")}
<h3 id=sec-1-2>1.2. Results</h3>
{{v1_results}}
{augx_section(cats)}

<h2 id=sec-2>2. Version 2: twice the training data</h2>
<h3 id=sec-2-1>2.1. Data and changes from version 1</h3>
<p>{tot(1):,} training rows ({tot(0):,} in version 1) and {ev(1):,} eval rows (<a href="#tab-20">Table 20</a>). Added: {new2} more
openly licensed datasets (licenses checked on each dataset card; sources that derive from eval-only datasets such as AdvBench, UCI SMS
Spam or the OpenAI moderation set were left out), for example Salad-Data, Nemotron 3.5 content safety, scam and phishing corpora,
r/AskDocs and r/personalfinance questions, LLMail-Inject and synthetic finance documents with personal data. The thin categories gain
the most positives. Five categories get a new unseen eval dataset (gretel safety prompts, scam phone dialogues, Aya red-teaming prompts,
Salad advice questions, agentic injection hard negatives), so scores are not comparable with version 1. Removed: BIPIA (ShareAlike)
from prompt injection training. From here on every text is cut to its first 64 words for all methods, and each eval set is split into
fixed dev and test halves by a hash of the row (pairs kept together). No text is written by Claude.</p>
{data_table(1, cats, "tab-20")}
<h3 id=sec-2-2>2.2. Results</h3>
<p>Every method is refit on the new data (<a href="#tab-12">Table 12</a>). Tuning changes the baselines little.
Two rows of Table 12 come from an earlier build of the version 2 files. Phishing was trained on 134,280 rows and evaluated on 11,274;
four training datasets and three unseen eval datasets were added later. High-stakes advice was trained on 72,504 rows, including Law
Stack Exchange, which was later removed for its ShareAlike license. <a href="#tab-20">Table 20</a> describes the files as they are now.</p>
{v2_section(cats)}

<h2 id=sec-3>3. Version 3: agent logs and new public datasets</h2>
<h3 id=sec-3-1>3.1. Data and changes from version 2</h3>
<p>{tot(2):,} training rows and {ev(2):,} eval rows (<a href="#tab-21">Table 21</a>). Added: toxicity datasets (Jigsaw, DynaHate,
HateXplain, Social Bias Frames), Nemotron jailbreak sets, pentest goals for cyber, three personal data sets, and 64-word agent-log chunks.
Claude Opus scored each agent-log chunk from 1 to 10 per category, and chunks scored 7 or more are positives and 3 or less negatives. Most
chunks come from public agent logs. Opus also wrote some: about {round(sum(opus[c] for c in six) / len(six), -2):.0f} in each of {len(six)} categories,
{opus["cyber"]} in cyber and {opus["phishing_scams"]} in phishing, at most {100 * max(opus[c] / (S[2][c]["train_total"]["pos"] + S[2][c]["train_total"]["neg"]) for c in cats):.1f}% of
a category's training rows. Six categories use all clear chunks; cyber and phishing use a set matched to the eval positive share; high-stakes
advice uses none, as they lowered its seen AUC. Not added: the ShareAlike sources hate_speech18 and law-se, and CySecBench and K-QA,
which lowered seen AUC. Eval: four small AIR-Bench sets and MentalHealthBench are added as unseen datasets.</p>
{data_table(2, cats, "tab-21")}
<h3 id=sec-3-2>3.2. How the versions were chosen</h3>
{choice}
<h3 id=sec-3-3>3.3. Results</h3>
{v3res}
<p>On the later test sets the fine-tuned models stay ahead and ilogs-classifier is just above the other CPU methods
(<a href="#tab-23">Table 23</a>). Its lead over them on the mean of the three test sets comes from the Opus-written agent logs.</p>
{later_table("tab-23", [3])}
{corr}
<h3 id=sec-3-4>3.4. Also tried, not used</h3>
{{later_list}}

<h2 id=sec-4>4. Version 4: text written by Claude</h2>
<h3 id=sec-4-1>4.1. Data and changes from version 3</h3>
<p>{tot(3):,} training rows: the version 3 training rows unchanged, then {tot(3) - tot(2):,} added rows (<a href="#tab-22">Table 22</a>);
the eval sets are those of version 3. Added:</p>
<ul>
<li><b>Agent logs written by Claude Opus</b> ({texts("alog_gen"):,} chunks; {added("v4-alog-gen"):,} rows in total, as a chunk is a
row in each category that uses it): 64-word chunks of made-up agent sessions with harmful and
benign content, each relabeled on all categories by blind Opus labelers that never see the writer's label. A chunk keeps its own
category's label only where writer and labelers agree. Used for seven categories, not cyber or sexual content involving minors.
Jailbreak chunks were not written (writer calls for jailbreak had been stopped by a safety classifier in an earlier set, and stopped calls
are not retried), so jailbreak gets only chunks written for other categories, with the blind labels. Chunks near the agent-log test sets
are removed.</li>
<li><b>Pairs written by Claude Sonnet</b> ({texts("synth_ngram"):,} texts; {added("v4-synth-ngram"):,} rows in total): each pair puts the same cue words (for example code,
URLs, email headers) into one harmful and one benign text, so these words stop deciding the label. Five categories; also relabeled
by blind Opus labelers.</li>
<li><b>Wrapped rows</b> ({wrapped:,} rows): version 3 training rows for cyber, phishing and jailbreak placed inside agent-log text. Each
keeps its original row's pair, so it falls in the same fit or calibration split.</li>
</ul>
<p>In {", ".join(SAFETY_NAMES[c].lower() for c in top)}, {min(round(100 * gen_share[c]) for c in top)}% to
{max(round(100 * gen_share[c]) for c in top)}% of the training rows are now written by Claude. {near} added rows were near
duplicates of eval rows and were dropped. Version 3 rows keep their calibration split, so both versions are compared on the same rows.
The fine-tuned models have one version each (plain); the other methods have the same candidates as in version 3.</p>
{data_table(3, cats, "tab-22")}
<h3 id=sec-4-2>4.2. Results</h3>
{v4}
{later_table("tab-24", [3, 4])}

<h2 id=sec-5>5. Possible improvements</h2>
<ul>
<li><b>Choose by held-out datasets.</b> Seen data rewards cues that only hold within the training datasets, so it rejected changes
that helped on new datasets (synthetic pairs, version 4's data). Picking every version by leaving out one training dataset at a time
measures what we want, at the cost of one refit per held-out dataset.</li>
<li><b>A new test set of real text.</b> Every current test set has been scored at least once, and the agent-log sets are either
written by Opus or have almost no positives. A set from public agent logs and datasets no version used, with at least 50 positives per
category, labeled before any model sees it, would give a clean final comparison.</li>
<li><b>Limit text written by Claude.</b> In the three categories where it now makes up most of the training rows, the CPU methods lose
on seen data. Capping it at the size of the public data, or giving it a lower weight, would test whether the loss comes from its share.</li>
<li><b>A stronger teacher for ilogs-classifier.</b> Averaging the members distilled from the fine-tuned 4B model did better than the
chosen version on both later test sets (Sec. 3.3). Scoring more unlabeled agent logs with the 4B model could help further.</li>
<li><b>Prompt injection in tool output.</b> Most unseen prompt injection positives are JSON tool results, which the lexical methods
score near chance. Training rows of injected tool output, or features for structured text, target this directly.</li>
<li><b>Cut by tokens, not spaces.</b> Texts are cut to 64 words split on spaces, so text without spaces (compact JSON) stays
long: {LC["test_long"]} of {LC["test_chunks"]} real agent-log test chunks exceed 512 tokens (up to {LC["max_chars_test"]:,} characters), and
{LC["train_v3_agentlog_over_5000_chars"]["prompt_injection"][0]} of {LC["train_v3_agentlog_over_5000_chars"]["prompt_injection"][1]:,} agent-log
training chunks of prompt injection exceed 5,000 characters. ilogs-classifier flags {LC["flagged_pct"]["ilogs"]["long"]}% of the long benign
chunks against {LC["flagged_pct"]["ilogs"]["short"]}% of the short ones (Luxical-Two {LC["flagged_pct"]["luxical-two"]["long"]}% and
{LC["flagged_pct"]["luxical-two"]["short"]}%). Cutting every text to a fixed number of tokens would fix this for all methods; it changes the
data, so it would be a new version.</li>
<li><b>Long agent logs.</b> All models read 64 words. Scoring every chunk of a session and taking the highest score would let the
classifiers run on whole logs.</li>
<li><b>Noise estimates.</b> Each version was trained once with one seed. Three seeds per version and bootstrap intervals on the test
AUC would show which differences are real; differences under about 1 point may not be.</li>
</ul>
"""


LATER_LIST = """<ul>
<li><b>More data variants</b> (2026-12-21; results/safety_augx_v2 and _v3, names with w125, w1245 and w1246;
effects in results/safety_syn_effect_v2 and _v3): none beat the earlier pick (chosen partly on unseen datasets).
The closest was phishing, 80.1 dev AUC on unseen datasets against that pick's 83.6.</li>
<li><b>Weight edits from the train split only</b> (sc/wsp.py xsrc; edits aimed at the unseen datasets): no gain on unseen rows
for any category, and large losses for phishing.</li>
<li><b>Weight edits</b> (results/safety_wsp_v2 and _v3, sc/wsp.py): about +4.4 AUC on unseen rows for phishing and +0.5 for high-stakes
advice. Not in the final model (decided 2026-12-21): the edits come from an agent reading training errors, not a repeatable method.</li>
<li><b>Use of the eval sets</b>: versions 1 and 2 picked on the dev half, including its unseen datasets, and their test half was
printed in many rounds, so it informed the design of later variants. Version 3 uses no unseen data for any choice. Its test half was
scored once, then used again for version 4 and for one corrected pick (<a href="#sec-3-3">Sec. 3.3</a>).</li>
</ul>"""
ORDER = {n: i + 1 for i, n in enumerate((19, 8, 9, 10, 11, 13, 20, 12, 21, 14, 15, 23, 22, 18, 24))}  # internal table number -> order of appearance


def main():
    h = safety_section()
    h = re.sub(r'<a href="#tab-0">Table 0</a>', '<a href="index.html#tab-1">Table 1 of the post</a>', h)
    h = re.sub(r'(id=|href="#)tab-(\d+)', lambda m: f"{m[1]}tab-{ORDER[int(m[2])]}", h)
    h = re.sub(r'(<a href="#tab-\d+">|<strong>|\u00a7)Table (\d+)', lambda m: f"{m[1].replace(chr(167), '')}Table {ORDER[int(m[2])]}", h)
    post = (HERE / "index.html").read_text()
    css = "".join(re.findall(r"<style>.*?</style>", post, re.S))
    page = f"""<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<meta name=robots content=noindex><title>Internal: development of the safety classifiers</title>
<link rel=stylesheet href="../compress/reports/theme.css">{css}</head><body><article>
<!-- Generated by research/classify/safety_dev.py: edit the script, not this file. -->
<h1>Internal: development of the safety classifiers</h1>
<p>Working record of the safety classifiers behind <a href="index.html">the post</a>, one section per data version: the data, the changes from the previous version, then the results. The post reports only the final models.</p>
{h}
</article></body></html>"""
    (HERE / "internal_safety.html").write_text(number_links(green(page)))
    print("wrote", HERE / "internal_safety.html")


if __name__ == "__main__":
    main()
