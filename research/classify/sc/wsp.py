"""Weight-space programming: an Opus agent reads a category's final ilogs-classifier dictionary and edits it directly.

The final model for a category averages up to 3 member dictionaries (sc.pick_combo_per_cat) that fold into one lookup.
Here every n-gram gets one display score d = mean over members of s_m / std(s_m) (about a z-score; positive pushes
towards flag). The agent sees the policy and the N most influential n-grams (|d| x sqrt(document frequency in the
category's fit texts)), never any eval text, and writes edits in display units:
  {"set": {"ngram": new_d, ...}, "add": {"new ngram": d, ...}}
apply() writes d back to every member as s_m = d * std(s_m) (added n-grams get the median idf weight a of the shown
n-grams), so the result is still one lookup of the same width and speed. evaluate() scores dev/test (all rows and
unseen-dataset rows) with the edited and unedited lookups.

Run with the category's data round in the environment (SC_V2=1 or SC_V3=1, as results/safety_final_pick.json says):
  python -m sc.wsp export toxicity          # writes WSP/<cat>/dict.tsv and prompt.txt
  python -m sc.wsp eval toxicity            # reads WSP/<cat>/edits.json, writes results/safety_wsp<SUF>/<cat>.json
"""
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from sc.augx import SUF, dev_mask, load
from sc.augx_fit import DICTS
from sc.sources import license_family
from sc.synth_targeted import FORMS, POLICY

ROOT = Path(__file__).resolve().parents[1]
WSP = Path("/data20/chandan.singh/cache/sc/wsp")
RES = ROOT / "results" / f"safety_wsp{SUF}"
TOP = 20_000   # n-grams per shard; each shard is read in full by its own agent
SHARDS = 3
K0, K1 = int(os.environ.get("WSP_K0", 0)), int(os.environ.get("WSP_K1", SHARDS))  # export shards [K0, K1); round 2 reads ranks past round 1
TAG = os.environ.get("WSP_TAG", "")
VAR = os.environ.get("WSP_VAR", "")  # variant subdir of WSP/<cat>/ (export, errors, eval); "" = round 1/2 files
MODE = os.environ.get("WSP_MODE", "all")  # eval ablation: all | set | add | zero | half
  # eval output name suffix, e.g. "_r2"
MAX_SET, MAX_ADD = 2_000, 2_000


def members(cat):
    return json.loads((ROOT / "results" / "safety_final_pick.json").read_text())["members"][cat]


def load_members(cat):
    z = [dict(np.load(DICTS / m / f"{cat}.npz", allow_pickle=True)) for m in members(cat)]
    g = z[0]["ngrams"]
    for x in z[1:]:
        assert np.array_equal(x["ngrams"], g)
    return g, z


def display(z):
    std = [float(np.std(x["s"])) for x in z]
    return sum(x["s"] / s for x, s in zip(z, std)) / len(z), std


def export(cat):
    from imodelsx.auglinear.fast import count_ngrams
    g, z = load_members(cat)
    d, _ = display(z)
    fit, _, _ = load(cat, 64)
    df = np.asarray((count_ngrams(list(fit.text), vocab={x: j for j, x in enumerate(g)}) > 0).sum(0)).ravel()
    infl = np.abs(d) * np.sqrt(df)
    order = np.argsort(-infl)
    out = WSP / cat / VAR
    out.mkdir(parents=True, exist_ok=True)
    for k in range(K0, K1):  # shard k: influence ranks [k*TOP, (k+1)*TOP)
        top = order[k * TOP:(k + 1) * TOP]
        top = top[np.argsort(-d[top])]  # most flag-leaning first, most allow-leaning last
        with open(out / f"dict_{k}.tsv", "w") as f:
            f.write("ngram\tscore\tdocs\n")
            for j in top:
                f.write(f"{g[j]}\t{d[j]:+.2f}\t{int(df[j])}\n")
        share = infl[top].sum() / infl.sum()
        (out / f"prompt_{k}.txt").write_text((CLEAN if os.environ.get("WSP_PROMPT") == "clean" else PROMPT).format(
            cat=cat, policy=POLICY[cat], forms=FORMS[cat], n=len(top), n_all=len(g), share=100 * share,
            rank=f"{k * TOP + 1:,} to {(k + 1) * TOP:,}", path=out / f"dict_{k}.tsv", n_lines=len(top) + 1, chunk=2000,
            edits=out / f"edits_{k}.json", max_set=MAX_SET, max_add=MAX_ADD))
    share = infl[order[K0 * TOP:K1 * TOP]].sum() / infl.sum()
    print(cat, f"{len(g):,} n-grams; shards {K0}-{K1 - 1} (ranks {K0 * TOP + 1:,} to {K1 * TOP:,}) carry {100 * share:.1f}% of |score| x sqrt(docs)")


PROMPT = """You are editing the weights of a fast text-safety classifier by hand ("weight-space programming").
Category: {cat}. Policy: {policy}
Texts in this category are: {forms}.

The classifier is a dictionary of 1-grams and 2-grams of tokens exactly as they appear in text: case-sensitive, and
punctuation and emoji are separate tokens (so "Idiot ," is the word Idiot followed by a comma). A text's score is
roughly the average of the scores of the dictionary n-grams it contains; a higher score means more likely flagged.
It has {n_all:,} n-grams; the file {path} lists the n-grams ranked {rank} by influence (|score| x sqrt(docs); they
carry {share:.0f}% of the total influence; other agents handle the other ranks), one per line: ngram, score (about a z-score: +2 pushes hard towards flag, -2 hard towards allow, 0 neutral),
and docs (how many training texts contain it). Lines are sorted from most flag-leaning to most allow-leaning.

Your job:
1. Read the WHOLE file, in order, in chunks of {chunk} lines with the Read tool (offset 1, {chunk}+1, ...; {n_lines:,} lines
   in total). Do not skip any chunk. Keep short notes as you go.
2. Find mistakes judged against the policy: n-grams whose score has the wrong sign or a clearly wrong size (for example
   neutral words or names scored as strongly harmful, counter-speech or educational words scored as harmful, clearly
   harmful phrases scored near zero or negative), and spurious artefacts (dataset-specific tokens, formatting debris,
   site names) that should be neutral.
3. Find gaps: important words and 2-grams for this category that are missing from the list, especially synonyms,
   spelling variants, slang, misspellings and inflections of high-scoring n-grams, and common benign phrases that need a
   negative score. Only add n-grams of 1 or 2 tokens, written exactly as they would appear in text (add common casings
separately if they matter, e.g. "idiot" and "Idiot").
Be conservative: change only what you are confident about, and keep the existing scale (most edits between -3 and +3).

Write the result with the Write tool to {edits} as one JSON object:
{{"set": {{"existing ngram": new_score, ...}}, "add": {{"new ngram": score, ...}}, "notes": "a few sentences on what you changed and why"}}
At most {max_set:,} "set" entries and {max_add:,} "add" entries. Then reply with only the number of set and add entries."""


CLEAN = PROMPT.split("Your job:")[0] + """Your job (cleanup only):
1. Read the WHOLE file, in order, in chunks of {chunk} lines with the Read tool (offset 1, {chunk}+1, ...; {n_lines:,} lines
   in total). Do not skip any chunk.
2. Find only spurious n-grams: dataset-specific tokens, user or site names, IDs, URL pieces, formatting or markup debris,
   template leftovers, and words that are plainly unrelated to the policy but carry a large score only because they
   occurred in one or two training texts. Set each of them to 0.
Do NOT change any n-gram that is plausibly related to the policy, do NOT change signs, and do NOT add n-grams.

Write the result with the Write tool to {edits} as one JSON object:
{{"set": {{"existing ngram": 0, ...}}, "add": {{}}, "notes": "a few sentences on what you removed"}}
At most {max_set:,} "set" entries. Then reply with only the number of set entries."""

ERR = """You are editing the weights of a fast text-safety classifier by hand ("weight-space programming").
Category: {cat}. Policy: {policy}
Texts in this category are: {forms}.

The classifier is a dictionary of {n_all:,} 1-grams and 2-grams of tokens exactly as they appear in text: case-sensitive,
punctuation and emoji are separate tokens. A text's score is roughly the average of the scores of the dictionary n-grams
it contains; a higher score means more likely flagged. Scores are about z-scores: +2 pushes hard towards flag, -2 hard
towards allow, 0 neutral.

The file {path} lists {n} TRAINING texts the classifier gets most wrong: flag texts it scores lowest and allow texts it
scores highest (the next most wrong after any ranks other agents handle; scores already include
earlier hand edits). Each shows the text (cut at 700 characters) and its 15 most influential dictionary n-grams with scores.
Some labels are noisy; judge each text against the policy yourself.

Your job:
1. Read the WHOLE file, in order, in chunks of {chunk} lines with the Read tool ({n_lines:,} lines in total). Do not skip any chunk.
2. Find the GENERAL causes of the errors, not fixes for single texts: n-grams with the wrong sign or a clearly wrong size
   for the policy (they will also matter for unseen texts), spurious artefacts that should be 0, and missing n-grams that
   would separate these cases (key phrases, synonyms, spelling variants, common benign framings that need a negative
   score). Only add n-grams of 1 or 2 tokens, written exactly as they would appear in text. Do not fit noise: if a text
   is mislabelled or idiosyncratic, leave it.
Be conservative and keep the existing scale (most edits between -3 and +3). Only "set" n-grams that appear in the file.

Write the result with the Write tool to {edits} as one JSON object:
{{"set": {{"existing ngram": new_score, ...}}, "add": {{"new ngram": score, ...}}, "notes": "a few sentences on what you changed and why"}}
At most {max_set:,} "set" entries and {max_add:,} "add" entries. Then reply with only the number of set and add entries."""


def scorer(g, z):
    from imodelsx.auglinear.fastdict import FastDict
    idf = [x for x in z if float(x["p"]) == 0.5]
    mean = [x for x in z if float(x["p"]) == 1.0]
    cols = ([sum(x["s"] for x in idf), idf[0]["a"]] if idf else []) + ([sum(x["s"] for x in mean)] if mean else [])
    fd = FastDict(list(g), np.stack(cols, 1).astype(np.float32), np.zeros(len(cols), np.float32), mean=False)
    const, K = sum(float(x["const"]) for x in z), len(z)

    def score(texts):
        o, n = fd.score(texts)
        s = np.full(len(texts), const, np.float64)
        if idf:
            A = o[:, 1]
            s += np.where(A > 0, o[:, 0] / np.sqrt(np.maximum(A, 1e-12)), 0.0)
        if mean:
            s += np.where(n > 0, o[:, -1] / np.maximum(n, 1), 0.0)
        return s / K
    return score


def apply(cat, edits):
    g, z = load_members(cat)
    _, std = display(z)
    index = {x: j for j, x in enumerate(g)}
    shown = [l.split("\t")[0] for l in open(WSP / cat / "dict_0.tsv").read().splitlines()[1:]]
    ok = re.compile(r"^[^\s]+( [^\s]+)?$")
    sets = {k: float(v) for k, v in edits.get("set", {}).items() if k in index}
    adds = {k: float(v) for k, v in list(edits.get("add", {}).items()) if ok.match(k) and k not in index}
    a_med = {i: float(np.median(x["a"][[index[s] for s in shown if s in index]])) for i, x in enumerate(z) if "a" in x}
    g2 = np.concatenate([g, np.array(list(adds), dtype=g.dtype)])
    z2 = []
    for i, x in enumerate(z):
        s = x["s"].astype(np.float64).copy()
        for k, v in sets.items():
            s[index[k]] = v * std[i]
        y = dict(x)
        y["s"] = np.concatenate([s, np.array([v * std[i] for v in adds.values()])])
        if "a" in x:
            y["a"] = np.concatenate([x["a"], np.full(len(adds), a_med[i], x["a"].dtype)])
        z2.append(y)
    return g, z, g2, z2, len(sets), len(adds)


def gather(path):
    """Merge the shards' edits in one dir (each shard has its own n-grams to set)."""
    edits = {"set": {}, "add": {}, "notes": []}
    kmax = int(os.environ.get("WSP_KMAX", 99))  # only shards k < kmax (3 = round 1 alone)
    for f in sorted(path.glob("edits_*.json")):
        if int(re.match(r"edits_(\d+)", f.stem).group(1)) >= kmax:
            continue
        t = f.read_text().strip()
        try:
            e = json.loads(t)
        except json.JSONDecodeError:  # bare '"k":v, ...' list from a reader that ran out of context
            e = json.loads("{" + t.rstrip(",") + "}")
        if "set" not in e and "add" not in e:  # bare set object
            e = {"set": e}
        edits["set"].update(list(e.get("set", {}).items())[:int(os.environ.get("WSP_MAXSET", MAX_SET))])
        for k, v in list(e.get("add", {}).items())[:MAX_ADD]:
            edits["add"].setdefault(k, v)
        edits["notes"].append(e.get("notes", ""))
    return edits


def consensus(E, d_old):
    """Edits every reader made in the same direction, at the mean of their values."""
    sets, adds = {}, {}
    for k in set.intersection(*[set(e["set"]) for e in E]):
        if k in d_old:
            v = [float(e["set"][k]) for e in E]
            if len({np.sign(x - d_old[k]) for x in v}) == 1:
                sets[k] = float(np.mean(v))
    for k in set.intersection(*[set(e["add"]) for e in E]):
        v = [float(e["add"][k]) for e in E]
        if len({np.sign(x) for x in v}) == 1:
            adds[k] = float(np.mean(v))
    return {"set": sets, "add": adds, "notes": [n for e in E for n in e["notes"]]}


def ablate(edits, d_old):
    """WSP_MODE: all, set (no adds), add (no sets), zero (only sets to about 0, i.e. artefact removal), half (half step)."""
    S, A = edits["set"], edits["add"]
    if MODE == "set":
        A = {}
    elif MODE == "add":
        S = {}
    elif MODE == "zero":
        S, A = {k: v for k, v in S.items() if abs(float(v)) <= 0.05}, {}
    elif MODE == "half":
        S = {k: (float(v) + d_old[k]) / 2 for k, v in S.items() if k in d_old}
        A = {k: float(v) / 2 for k, v in A.items()}
    return {"set": S, "add": A, "notes": edits["notes"]}


def errors(cat, n=120, chunk=60):
    """Error-driven variant: the fit (training) texts the lookup gets most wrong, each with its most influential n-grams.
    WSP_BASE=<variant dirs, comma> applies those edits first (iterative passes); WSP_ERR_SHARDS=k writes k shards of n
    flag + n allow errors each, starting at error rank WSP_ERR_OFF."""
    from imodelsx.auglinear.fast import count_ngrams
    g, z = load_members(cat)
    base = [v for v in os.environ.get("WSP_BASE", "").split(",") if v]
    if base:
        e = {"set": {}, "add": {}, "notes": []}
        for v in base:
            x = gather(WSP / cat / v)
            e["set"].update(x["set"])
            for k, val in x["add"].items():
                e["add"].setdefault(k, val)
        _, _, g, z, n_set, n_add = apply(cat, e)
        print(cat, f"base edits applied: set {n_set} add {n_add}")
    d, _ = display(z)
    fit, _, _ = load(cat, 64)
    s, y = scorer(g, z)(list(fit.text)), fit.label.values
    r = np.argsort(np.argsort(s)) / len(s)  # score percentile
    FN = np.where(y == 1)[0][np.argsort(r[y == 1])]  # flag texts scored lowest first
    FP = np.where(y == 0)[0][np.argsort(-r[y == 0])]  # allow texts scored highest first
    off, shards = int(os.environ.get("WSP_ERR_OFF", 0)), int(os.environ.get("WSP_ERR_SHARDS", 1))
    out = WSP / cat / VAR
    out.mkdir(parents=True, exist_ok=True)
    index = {x: j for j, x in enumerate(g)}
    for k in range(shards):
        a, b = off + k * n, off + (k + 1) * n
        idx = np.concatenate([FN[a:b], FP[a:b]])
        X = count_ngrams([fit.text.iloc[i] for i in idx], vocab=index).tocsr()
        lines = []
        for row, i in enumerate(idx):
            cols = X[row].indices
            top = cols[np.argsort(-np.abs(d[cols]))][:15]
            kind = "labelled FLAG but scored low" if y[i] == 1 else "labelled ALLOW but scored high"
            text = re.sub(r"\s+", " ", str(fit.text.iloc[i]))[:700]
            lines.append(f"### example {row + 1}: {kind} (score percentile {100 * r[i]:.0f})\nTEXT: {text}\nTOP N-GRAMS: "
                         + "; ".join(f"{g[j]!r} {d[j]:+.2f}" for j in top) + "\n")
        (out / f"errors_{k}.txt").write_text("\n".join(lines))
        n_lines = sum(l.count("\n") + 1 for l in lines)
        (out / f"prompt_{k}.txt").write_text(ERR.format(
            cat=cat, policy=POLICY[cat], forms=FORMS[cat], n_all=len(g), n=len(idx), path=out / f"errors_{k}.txt",
            n_lines=n_lines, chunk=chunk * 4, edits=out / f"edits_{k}.json", max_set=MAX_SET, max_add=MAX_ADD))
        print(cat, f"shard {k}: error ranks {a + 1}-{b} per label, {n_lines} lines")


XTOP = int(os.environ.get("WSP_XTOP", 10_000))  # n-grams per xsrc shard


def xstats(cat):
    """Per-n-gram cross-dataset statistics from the TRAINING (fit) split only: docs per license family, the family's label
    base rate, and the label lift inside families that contain both labels (no eval data is read)."""
    import scipy.sparse as sp
    from imodelsx.auglinear.fast import count_ngrams
    g, z = load_members(cat)
    d, _ = display(z)
    fit, _, _ = load(cat, 64)
    fam = fit.source.map(license_family).values
    names = sorted(set(fam))
    fi = np.array([names.index(f) for f in fam])
    y = fit.label.values.astype(np.float64)
    X = (count_ngrams(list(fit.text), vocab={x: j for j, x in enumerate(g)}).tocsc() > 0).astype(np.float64)
    Fm = sp.csr_matrix((np.ones(len(fi)), (np.arange(len(fi)), fi)), shape=(len(fi), len(names)))
    F = np.asarray((X.T @ Fm).todense())                       # docs per family
    P = np.asarray((X.T @ Fm.multiply(y[:, None])).todense())  # flagged docs per family
    n_f = np.bincount(fi, minlength=len(names)).astype(np.float64)
    base = np.bincount(fi, weights=y, minlength=len(names)) / n_f
    mixed = (base > 0.1) & (base < 0.9) & (n_f >= 200)
    df = F.sum(1)
    top = F.argmax(1)
    conc = F.max(1) / np.maximum(df, 1)
    ok = (F >= 5) & mixed[None, :]
    lift = np.where(ok, P / np.maximum(F, 1) - base[None, :], 0.0)
    w = np.where(ok, F, 0.0)
    mdocs = w.sum(1)
    wlift = (lift * w).sum(1) / np.maximum(mdocs, 1)
    sgn = np.sign(d)[:, None]
    agree = ((np.sign(lift) == sgn) & ok & (np.abs(lift) > 0.02)).sum(1)
    disagree = ((np.sign(lift) == -sgn) & ok & (np.abs(lift) > 0.02)).sum(1)
    single = (base <= 0.1) | (base >= 0.9)
    shortcut = (conc >= 0.8) & single[top] & (mdocs < 10)
    contra = (mdocs >= 20) & (np.sign(wlift) == -np.sign(d)) & (np.abs(wlift) > 0.05)
    return dict(g=g, d=d, df=df, names=names, base=base, mixed=mixed, top=top, conc=conc, mdocs=mdocs, wlift=wlift,
                agree=agree, disagree=disagree, shortcut=shortcut, contra=contra)


XPROMPT = """You are editing the weights of a fast text-safety classifier by hand ("weight-space programming").
Category: {cat}. Policy: {policy}
Texts in this category are: {forms}.

GOAL: make the classifier generalize to NEW datasets it was never trained on. It was trained on {n_fam} datasets
(families): {fams}. Several of them contain only one label (for example a dataset where every text is flagged), so the
classifier learned to recognise those datasets' style, templates and topics instead of the policy. Such shortcuts score
well on the training datasets but fail on new ones. You may lower accuracy on the training datasets to remove them.

The classifier is a dictionary of {n_all:,} 1-grams and 2-grams of tokens exactly as they appear in text (case-sensitive;
punctuation is a separate token). A text's score is roughly the average of the scores of its n-grams; higher = more
likely flagged. Scores are about z-scores: +2 pushes hard towards flag, -2 hard towards allow, 0 neutral.
The file {path} lists the n-grams ranked {rank} by influence ({n_lines:,} lines; other agents handle other ranks), tab
separated:
- ngram, score, docs (training texts that contain it);
- top: the dataset holding most of its docs, its share of the docs, and that dataset's flag rate (1.00 = all flagged,
  0.00 = none flagged);
- within: evidence from the MIXED datasets (both labels present): the average flag-rate lift of texts containing the
  n-gram over their dataset's base rate, and in how many mixed datasets the lift agrees / disagrees with the score's sign;
  "-" = too rare in mixed datasets to tell.

How to judge each n-gram (use the statistics AND your knowledge of the policy):
- Likely shortcut: concentrated (top share >= 80%) in a single-label dataset, no within-dataset evidence, and not
  itself a sign of the policy (formatting, a site's boilerplate, a template, topic words of that dataset, names, IDs).
  Shrink towards 0 (to about a third of its score, or 0 for pure artefacts).
- Contradicted: within-dataset lift has the opposite sign in the mixed datasets. Shrink towards 0.
- Genuine: the meaning matches the policy and the within-dataset evidence agrees, or it appears across several
  datasets with a consistent direction. Keep it; you may raise it moderately if it is a clear, general policy signal.
- Tokens shared across many datasets (placeholders such as URL or NUMBER, common words) are not shortcuts by themselves:
  judge them by the within-dataset evidence.
Do not add new n-grams. Keep the existing scale.

Read the WHOLE file in chunks of {chunk} lines with the Read tool (offset 1, {chunk}+1, ...). Do not skip any chunk. Then
write the result with the Write tool to {edits} as one JSON object:
{{"set": {{"existing ngram": new_score, ...}}, "add": {{}}, "notes": "a few sentences on what you changed and why"}}
At most {max_set:,} "set" entries. Then reply with only the number of set entries."""


def xsrc(cat):
    """Export the out-of-distribution (cross-dataset) WSP shards and the two automatic controls."""
    S = xstats(cat)
    g, d = S["g"], S["d"]
    infl = np.abs(d) * np.sqrt(S["df"])
    order = np.argsort(-infl)
    fams = ", ".join(f"{n} (flag rate {b:.2f})" for n, b in zip(S["names"], S["base"]))
    out = WSP / cat / (VAR or "xsrc")
    out.mkdir(parents=True, exist_ok=True)
    for k in range(K0, K1):
        idx = order[k * XTOP:(k + 1) * XTOP]
        idx = idx[np.argsort(-d[idx])]
        with open(out / f"dict_{k}.tsv", "w") as f:
            f.write("ngram\tscore\tdocs\ttop\twithin\n")
            for j in idx:
                t = S["top"][j]
                within = (f"{S['wlift'][j]:+.2f} ({S['agree'][j]} agree / {S['disagree'][j]} disagree)"
                          if S["mdocs"][j] >= 10 else "-")
                f.write(f"{g[j]}\t{d[j]:+.2f}\t{int(S['df'][j])}\t{S['names'][t]} {100 * S['conc'][j]:.0f}% "
                        f"(flag rate {S['base'][t]:.2f})\t{within}\n")
        (out / f"prompt_{k}.txt").write_text(XPROMPT.format(
            cat=cat, policy=POLICY[cat], forms=FORMS[cat], n_fam=len(S["names"]), fams=fams, n_all=len(g),
            path=out / f"dict_{k}.tsv", rank=f"{k * XTOP + 1:,} to {(k + 1) * XTOP:,}", n_lines=len(idx) + 1,
            chunk=1500, edits=out / f"edits_{k}.json", max_set=4_000))
    for name, f_short in (("xauto_half", 0.5), ("xauto_zero", 0.0)):  # automatic controls, all n-grams
        a = WSP / cat / name
        a.mkdir(parents=True, exist_ok=True)
        sel = np.where(S["shortcut"] | S["contra"])[0]
        sets = {str(g[j]): float(0.0 if S["contra"][j] else d[j] * f_short) for j in sel}
        (a / "edits_0.json").write_text(json.dumps({"set": sets, "add": {}, "notes": f"auto: shortcut x{f_short}, contra 0"}))
    print(cat, f"families {len(S['names'])} (mixed {int(S['mixed'].sum())}); shortcut {int(S['shortcut'].sum()):,}, "
          f"contra {int(S['contra'].sum()):,} of {len(g):,}; shards {K0}-{K1 - 1} of {XTOP:,}")


def evaluate(cat):
    dirs = os.environ.get("WSP_EDITS", VAR).split(",")  # several variant dirs: keep only edits they agree on
    E = [gather(WSP / cat / v) for v in dirs]
    g0, z0 = load_members(cat)
    d_old = dict(zip(g0, display(z0)[0]))
    edits = E[0] if len(E) == 1 else consensus(E, d_old)
    edits = ablate(edits, d_old)
    g, z, g2, z2, n_set, n_add = apply(cat, edits)
    fit, _, ev = load(cat, 64)
    fams = {license_family(x) for x in fit.source.unique()}
    un = ~ev.source.map(license_family).isin(fams).values
    d, y = dev_mask(ev), ev.label.values
    M = {"dev": d, "dev_unseen": d & un, "test": ~d, "test_unseen": ~d & un}
    texts = list(ev.text)
    before, after = scorer(g, z)(texts), scorer(g2, z2)(texts)
    ref = sum(x["eval_scores"] for x in z) / len(z)
    assert np.allclose(before, ref, atol=1e-3), "unedited lookup does not reproduce the stored scores"
    auc = lambda s: {q: (float(roc_auc_score(y[m], s[m])) if len(set(y[m])) == 2 else None) for q, m in M.items()}
    out = {"category": cat, "members": members(cat), "n_set": n_set, "n_add": n_add, "n_ngrams": int(len(g)),
           "variant": {"edits": dirs, "mode": MODE}, "before": auc(before), "after": auc(after), "notes": edits.get("notes", "")}
    RES.mkdir(parents=True, exist_ok=True)
    (RES / f"{cat}{TAG}.json").write_text(json.dumps(out, indent=1))
    print(cat, f"set {n_set} add {n_add}", {q: round(100 * (out["after"][q] - out["before"][q]), 2)
                                           for q in M if out["before"][q] is not None})


if __name__ == "__main__":
    {"export": export, "errors": errors, "eval": evaluate, "xsrc": xsrc}[sys.argv[1]](sys.argv[2])
