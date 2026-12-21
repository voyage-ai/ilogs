#!/usr/bin/env python3
"""Generate research/hutter_prize/reports/02_examples_of_failure.html (never hand-edit the HTML): where the shipped
fx2-cmix-T transformer (6m-q4) spends its nats on the whole enwik9 stream, which repeated failures stand out, and three
attempts at an exact or guaranteed gain (unit merges / phrase codes, per-cluster weight deltas, a timestamp side column),
with Fable's critique (notes/fail_critique.md).

Inputs (research/hutter_prize/): results/fail_profile.json (scripts/fail/03_analyze.py), results/clus.jsonl (per-cluster
delta runs, logic of scripts/clus_table.py), results/phrase_probe/sel_B_L*.tsv (scripts/phrase_probe/), rows ts_* of
results/score.jsonl (timestamp arms), and the numbers of notes/fail_critique.md Sec. 2 and 4 (copied into the constants
below, marked CRITIQUE). Reruns research/compress/reports/make_index.py.
Run:  python3 research/hutter_prize/report_02.py
"""
import csv, html, json, math, os, re, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RES = os.path.join(HERE, "results")
OUT = os.path.join(HERE, "reports/02_examples_of_failure.html")
LN2 = math.log(2)
KB = 8000 * LN2          # nats per KB of transformer code (pass-through 1)
PT = 0.76                # share of a transformer gain that reaches the archive (report 01 Sec. 3.10)
SD_KB = 130              # retraining sd of the whole-stream code, KB (CRITIQUE Sec. 1)
NEIF2_S = 93_388_956

# CRITIQUE Sec. 2: header block by field, shipped model (n, nats per line, KB)
HDR = [("revision id", 243_425, 10.88, 477.8), ("timestamp", 243_425, 9.02, 396.1), ("page id delta", 243_425, 5.73, 251.4),
       ("user name, seen before", 185_891, 5.14, 172.4), ("IP address", 38_028, 17.59, 120.7),
       ("user name, first time", 19_506, 23.29, 81.9), ("contributor id, first time", 19_506, 13.48, 47.4),
       ("contributor id, user seen before", 185_891, 0.01, 0.2), ("structure lines", 730_275, 0.00, 0.2)]
# CRITIQUE Sec. 4: timestamp transform
TS = dict(moved=155_612, column=89_396, bits_each=4.60, decoder=3_900, old_kb=209.8, stay_kb=11.0, ctr_none=357.7, ctr_del=368.8,
          next_line_del=346.8)
CAUSAL = [("plain delta to the previous timestamp", 139.1), ("delta, with the revision id step as context", 109.1),
          ("delta against the slope of the last 9 records (as in cmix-neif 2.0)", 88.9),
          ("interpolation from both neighbours (this report's column)", 89.4)]
# sacct (TZ=America/New_York sacct -u chandan.singh -S 2026-12-04 -X): job -> (name, start ET, elapsed s, cpus, gpus)
JOBS = {2657101: ("ilhp01-fail", "2026-12-05 22:41", 7097, 4, 0),
        2657178: ("ilhp01-ts-ppmd (cancelled, full stream too slow)", "2026-12-05 22:56", 3431, 8, 0),
        2657484: ("ilhp01-ts-ppmd", "2026-12-05 23:54", 27, 8, 0), 2657493: ("ilhp01-ts-ppmd", "2026-12-06 00:01", 1924, 8, 0),
        2657636: ("ilhp01-ts-ppmd", "2026-12-06 00:39", 1966, 8, 0),
        2657485: ("ilhp01-ts-score", "2026-12-05 23:54", 258, 8, 4), 2657494: ("ilhp01-ts-score", "2026-12-06 00:33", 268, 8, 4),
        2657637: ("ilhp01-ts-score", "2026-12-06 01:12", 362, 8, 4),
        2656760: ("ilhp01-c01smoke", "2026-12-05 20:27", 78, 10, 1), 2656813: ("ilhp01-c01a", "2026-12-05 21:02", 1909, 96, 8),
        2656814: ("ilhp01-c01b", "2026-12-05 21:05", 2025, 96, 8)}
SUBSET = {"c0": "first 5% (data-5)", "c40": "consecutive, 25M tokens at 40%", "c40s": "consecutive, 5M tokens at 40%",
          "c80": "consecutive, 25M tokens at 80% (cheap region)", "giant": "the last article (header and link blocks, 31.6M)",
          "q2": "consecutive quarter of the stream", "r146": "random articles, a quarter of the stream",
          "r25": "random articles, 25M tokens", "r5": "random articles, 5M tokens"}
ARM = {"lora4x2": "LoRA rank 4, MLP of blocks 5-6", "lora16x2": "LoRA rank 16, MLP of blocks 5-6", "lora4": "LoRA rank 4, all MLPs",
       "lora16": "LoRA rank 16, all MLPs", "lora8att": "LoRA rank 8, attention value / output", "bias": "biases (MLP up, embeddings)",
       "gains": "norm gains", "emb": "embeddings", "mlp1": "one full MLP", "full": "all weights"}


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []


def now():
    return subprocess.run(["date", "+%Y-%m-%d %H:%M"], capture_output=True, text=True,
                          env={**os.environ, "TZ": "America/New_York"}).stdout.strip()


def dd(x, fmt="{:+.4f}", good_low=True):
    cls = "pos" if (x < 0) == good_low and x != 0 else ("neg" if x != 0 else "")
    return f'<span class="dd {cls}">({fmt.format(x)})</span>'


def col(x, fmt="{:+.2f}", good_low=True):
    cls = "posb" if (x < 0) == good_low and x != 0 else ("negb" if x != 0 else "")
    return f'<b class="{cls}">{fmt.format(x)}</b>'


def e(s):
    return html.escape(s.replace("\n", "\\n"))


def snip(t, words=3):
    """last few words of a text example (enwik9 is public, but only short snippets are shown)"""
    w = re.sub(r"\s+", " ", t).strip().split(" ")
    return e(" ".join(w[-words:])[-32:])


def clus_rows():
    """scripts/clus_table.py: best lr per (subset, arm); net MB = delta bytes / share - (gain - control gain) / 0.0124"""
    STREAM, PER_MB = 586_215_331, 0.0124
    runs = {os.path.basename(r["out"]): r for r in jl(f"{RES}/clus.jsonl") if "gain" in r}
    ctrl = {}
    for n, r in runs.items():
        if re.match(r"c01_W\d+_", n):
            for s, g in r["gain"].items():
                ctrl[s] = max(ctrl.get(s, 0.0), g)
    best = {}
    for n, r in runs.items():
        m = re.match(r"c01_([a-z0-9]+)_([a-z0-9]+)_(lr\w+)$", n)
        if not m or "_W" in n:
            continue
        sub, arm, _ = m.groups()
        s0 = next(iter(r["evals"]))
        share = r["evals"][s0]["tokens"] / STREAM
        g = r["gain"][s0]
        x = dict(run=n, sub=sub, arm=arm, params=r["trainable_params"], kb=r["delta_bytes"] / 1e3, share=share, gain=g,
                 ctrl=ctrl.get(s0, 0.0), net=r["delta_bytes"] / share / 1e6 - (g - ctrl.get(s0, 0.0)) / PER_MB,
                 gpu_s=r.get("train_wall_s", 0) + r.get("eval_s", 0))
        if (sub, arm) not in best or g > best[(sub, arm)]["gain"]:
            best[(sub, arm)] = x
    return sorted(best.values(), key=lambda x: x["net"]), ctrl, len(runs)


def render():
    F = json.load(open(f"{RES}/fail_profile.json"))
    tot, nu = F["total_nats"], F["units"]
    sc = {r["tag"]: r for r in jl(f"{RES}/score.jsonl") if r.get("tag", "").startswith("ts_")}
    tb = {k: v["transformer_only_code_bytes"] for k, v in sc.items()}

    # ---- Table 1: unit kinds
    kinds = F["kinds"]
    word = sum(k[2] for k in kinds if "word code" in k[0])
    t1 = "".join(f"<tr><td>{e(k)}</td><td class=r>{n:,}</td><td class=r>{n / nu * 100:.1f}</td><td class=r>{na / n:.3f}</td>"
                 f"<td class=r>{na / KB:,.0f}</td><td class=r>{100 * na / tot:.1f}</td></tr>" for k, n, na, _ in kinds)
    # ---- Tables 2-3: costliest units, highest mean
    t2 = "".join(f"<tr><td><code>{e(u)}</code></td><td>{e(k)}</td><td class=r>{n:,}</td><td class=r>{m:.3f}</td><td class=r>{na / KB:,.0f}</td></tr>"
                 for u, k, n, na, m in F["top_total"][:12])
    t3 = "".join(f"<tr><td><code>{e(u)}</code></td><td>{e(k)}</td><td class=r>{n:,}</td><td class=r>{m:.2f}</td><td class=r>{na / KB:,.1f}</td></tr>"
                 for u, k, n, na, m in F["top_mean"][:10])
    # ---- Table 4: repeated failures (the 'id >' row mixes header fields; Table 7 replaces it, per the critique)
    ex = [x for x in F["excess"] if x["ctx"] != "id >"]
    rare_sp = sum(x["excess"] for x in F["excess"] if x["next"] == "<rare spelled>")
    t4 = "".join(f"<tr><td><code>{e(x['ctx'])}</code> &rarr; <code>{e(x['next'])}</code></td><td class=r>{x['count']:,}</td>"
                 f"<td class=r>{x['model']:.2f}</td><td class=r>{x['oracle']:.2f}</td><td class=r>{x['excess'] / KB:,.0f}</td>"
                 f"<td><i>{snip(x['text'])}</i></td></tr>" for x in ex[:14])
    idrow = next(x for x in F["excess"] if x["ctx"] == "id >")
    # ---- Table 5: merge candidates (units)
    ph = F["phrases"]
    us = next(p for p in ph if p["text"] == "U.S")
    us_rest = next(p for p in ph if p["text"] == "u.S")
    t5 = "".join(f"<tr><td><code>{e(p['text'])}</code></td><td class=r>{p['n'] - 1}</td><td class=r>{p['count']:,}</td><td class=r>{p['inner'] / KB:.2f}</td>"
                 f"<td class=r>{p['B95'] / KB:.2f}</td><td class=r>{p['B99'] / KB:.2f}</td></tr>" for p in ph[:10])
    b99_kb = F["phrases_B99_total"] / KB
    # phrase probe (byte level, greedy): B nats of the selected phrases
    pp = {}
    for L in (2, 8):
        r = list(csv.DictReader(open(f"{RES}/phrase_probe/sel_B_L{L}.tsv"), delimiter="\t"))
        pp[L] = (len(r), sum(float(x["B"]) for x in r) / KB)
    # ---- Table 6: cluster deltas
    CR, ctrl, nclus = clus_rows()
    t6 = "".join(f"<tr><td>{e(SUBSET.get(x['sub'], x['sub']))}</td><td>{e(ARM.get(x['arm'], x['arm']))}</td><td class=r>{x['params']:,}</td>"
                 f"<td class=r>{x['kb']:,.1f}</td><td class=r>{x['share']:.3f}</td><td class=r>{x['gain']:+.5f}</td><td class=r>{x['ctrl']:+.5f}</td>"
                 f"<td class=r>{col(x['net'])}</td></tr>" for x in CR)
    clus_best = CR[0]
    # ---- Table 7: header fields; Table 8: timestamp arms
    t7 = "".join(f"<tr><td>{f}</td><td class=r>{n:,}</td><td class=r>{p:.2f}</td><td class=r>{k:,.1f}</td></tr>" for f, n, p, k in HDR)
    arms = [("true", "unedited", "full history (training data)"), ("none", "unedited (control)", "PPMd started 60M symbols before the tail"),
            ("del", "modern timestamp lines deleted", "same as control"), ("const", "lines replaced by a fixed legacy time", "same as control")]
    t8 = ""
    for a, what, pri in arms:
        c = []
        for m in ("6mq4", "v1"):
            v, ref = tb[f"ts_{a}_{m}"], tb[f"ts_none_{m}"]
            c.append(f"<td class=r>{v:,.0f}" + (f" {dd(v - ref, '{:+,.0f}')}" if a != "none" else "") + "</td>")
        t8 += f"<tr><td><b>{a}</b>: {what}</td><td>{pri}</td>{''.join(c)}</tr>"
    net = {m: tb[f"ts_del_{m}"] - tb[f"ts_none_{m}"] + TS["column"] + TS["decoder"] for m in ("6mq4", "v1")}  # change of S, frozen weights
    re_kb1 = -(TS["old_kb"] - TS["stay_kb"]) + (TS["column"] + TS["decoder"]) / 1e3          # after retraining, pass-through 1
    re_kb = -(TS["old_kb"] - TS["stay_kb"]) * PT + (TS["column"] + TS["decoder"]) / 1e3      # at pass-through 0.76
    t9 = "".join(f"<tr><td>{d}</td><td class=r>{k:.1f}</td></tr>" for d, k in CAUSAL)

    # ---- cost
    cpu_h = sum(s * c for n, _, s, c, g in JOBS.values() if g == 0) / 3600
    gpu_ts = sum(s * g for n, _, s, c, g in JOBS.values() if "ts-score" in n) / 3600
    gpu_cl = sum(s * g for n, _, s, c, g in JOBS.values() if "c01" in n) / 3600
    cl_run_h = sum(r.get("train_wall_s", 0) + r.get("eval_s", 0) for r in jl(f"{RES}/clus.jsonl")) / 3600
    jt = "".join(f"<tr><td>{j}</td><td>{n}</td><td>{st}</td><td class=r>{s / 60:.0f}</td><td class=r>{c}</td><td class=r>{g}</td></tr>"
                 for j, (n, st, s, c, g) in JOBS.items())

    summary = (
        f"<ul><li><b>Question</b>: which symbols does the shipped fx2-cmix-T transformer (6m-q4) code worst on the whole enwik9 stream, and can "
        f"merging units, weight deltas per article cluster or a header transform remove that loss with a guaranteed gain? The stream was cut into {nu / 1e6:.0f}M units "
        f"(dictionary words, spelled letters, flags, digits, spaces, punctuation) carrying {tot / 1e6:.1f}M nats ({tot / KB / 1e3:.1f} MB of transformer code).</li>"
        f"<li><b>Where the loss is</b> (Table <a href='#tab-1'>1</a>): dictionary words take {100 * word / tot:.1f}% of the nats, spelled letters (words outside the "
        f"dictionary, names) {100 * kinds[3][2] / tot:.1f}%, punctuation {100 * kinds[4][2] / tot:.1f}%, digits {100 * kinds[5][2] / tot:.1f}%. The largest repeated failure is "
        f"the first word after a capital flag when it is not in the dictionary ({ex[0]['count'] / 1e6:.2f}M times at {ex[0]['model']:.1f} nats, a counting oracle "
        f"{ex[0]['oracle']:.1f}; Table <a href='#tab-4'>4</a>). Most of this is information (names, numbers), not a fixable habit.</li>"
        f"<li><b>Merges do not pay</b> (Sec. <a href='#sec-4'>4</a>): the best candidate, <code>U.S</code>, can remove at most {us_rest['inner'] / KB:.1f} KB ({us['B99'] / KB:.1f} KB by the B99 bound); all "
        f"{F['n_phrase_candidates']:,} candidates together {b99_kb:.1f} KB by B99, against a retraining sd of about {SD_KB} KB. <b>Cluster deltas</b> lose in every one of the "
        f"{len(CR)} subset and arm pairs: S grows by {col(clus_best['net'], '{:+.2f}')} to {col(CR[-1]['net'], '{:+.1f}')} MB (Sec. <a href='#sec-5'>5</a>).</li>"
        f"<li><b>Timestamp side column</b> (Sec. <a href='#sec-6'>6</a>): exact (identical text after the round trip), {TS['moved']:,} timestamps move into a "
        f"{TS['column']:,} B column. With frozen weights S grows by {col(net['6mq4'] / 1e3, '{:+,.1f}')} KB (6m-q4) and {col(net['v1'] / 1e3, '{:+,.1f}')} KB (v1), because "
        f"the models never saw a record without a timestamp line; after retraining about {col(re_kb, '{:+.0f}')} KB is expected at pass-through {PT}. "
        f"cmix-neif 2.0 already has a causal equivalent, which costs about the same with our coder (88.9 vs 89.4 KB).</li>"
        f"<li><b>Takeaway</b>: the transformer's loss is spread over real content, so no merge or exact preprocessing change found here gives a guaranteed gain; "
        f"on the new base cmix-neif 2.0 (S = {NEIF2_S:,} B) none of these findings is a new saving (Sec. <a href='#sec-7'>7</a>). Generated {now()} ET.</li></ul>")

    return f"""<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Hutter Prize 02: examples of failure</title><link rel=stylesheet href="../../compress/reports/theme.css">
<style>.dd{{font-size:.68rem;color:var(--text-2);font-weight:400}} .dd.pos{{color:var(--accent)}} .dd.neg{{color:var(--bad)}}
td,th{{text-align:left}} td.r{{text-align:right;font-variant-numeric:tabular-nums}} .posb{{color:var(--accent)}} .negb{{color:var(--bad)}}
ul{{margin:.3em 0 .6em}} li{{margin:.1em 0}} h2{{margin-top:1.1em}} h3{{margin-top:.9em}}</style>
<script>addEventListener('DOMContentLoaded',()=>{{const o=()=>{{const t=document.getElementById(location.hash.slice(1));
if(t){{let d=t.closest('details');while(d){{d.open=true;d=d.parentElement.closest('details');}}}}}};o();addEventListener('hashchange',o);}});</script>
</head><body>
<nav class=topnav><a href="../../compress/reports/index.html">&larr; All reports</a></nav>
<h1>02. Hutter Prize: examples of failure (where the fx2-cmix-T transformer loses nats, and three attempts at a guaranteed gain)</h1>
<div class=box><b>Summary.</b> {summary}</div>

<h2 id=sec-1>1. Setup</h2>
<ul>
<li><b>Stream</b>: the record's preprocessed enwik9 (586,459,020 symbols after the word dictionary transform; <code>scripts/fail/01_stream.py</code> re-encodes the
cleaned text and checks it equals the training stream), with the shipped model's nats per symbol from its probabilities over the whole stream (report 01 Sec. <a href="01_runs_hutter.html#sec-3-10">3.10</a>).</li>
<li><b>Units</b> (<code>scripts/fail/02_profile.py</code>): dictionary codes of 1 to 3 bytes, escaped bytes, runs of spelled lowercase letters, the capital flags
(<code>&lt;Cap&gt;</code> = next word capitalised, <code>&lt;CAPS&gt;</code> = all caps), digit runs, space runs, newline runs, single other bytes. A unit's cost is the sum of its symbols' nats.
Units outside the vocabulary of the n-gram tables are labelled by kind, e.g. <code>&lt;rare spelled&gt;</code> (a spelled word seen too rarely) or <code>&lt;rare digits&gt;</code>.</li>
<li><b>Sizes</b>: KB = nats / (8000 ln 2), i.e. transformer code at pass-through 1. Report 01 Sec. <a href="01_runs_hutter.html#sec-3-10">3.10</a> measured that about {PT} of a transformer gain reaches the archive.
Change of S: <b>negative = smaller S = better</b> (blue), positive = worse (red).</li>
<li><b>Critique</b>: Fable reviewed the plan and the merge numbers (<code>notes/fail_critique.md</code>); its corrections are used throughout (the bound for merges in Sec. <a href="#sec-4">4</a>, the header fields in Table <a href="#tab-7">7</a>).</li>
</ul>

<h2 id=sec-2>2. Where the nats go</h2>
<table id=tab-1><caption><b>Table 1.</b> Loss of the shipped model by unit kind, whole stream. Share of nats = share of the transformer's code.</caption>
<tr><th>unit kind</th><th>units</th><th>% of units</th><th>nats / unit</th><th>KB</th><th>% of nats</th></tr>{t1}</table>
<p>Spaces are {100 * kinds[6][1] / nu:.0f}% of units but {100 * kinds[6][2] / tot:.1f}% of nats; dictionary words and spelled words carry {100 * (word + kinds[3][2]) / tot:.0f}%.
Table <a href="#tab-2">2</a> lists the units with the largest total cost: frequent function words, punctuation and the capital flag.
Table <a href="#tab-3">3</a> lists frequent units with the highest mean cost: common adverbs and adjectives that can follow almost any context, i.e. free word choice.</p>
<table id=tab-2><caption><b>Table 2.</b> Costliest units by total nats.</caption>
<tr><th>unit</th><th>kind</th><th>count</th><th>nats / unit</th><th>KB</th></tr>{t2}</table>
<details id=sec-2-1><summary>Frequent units with the highest mean cost (Table 3)</summary>
<table id=tab-3><caption><b>Table 3.</b> Units with count &ge; 20,000 and the highest nats per occurrence.</caption>
<tr><th>unit</th><th>kind</th><th>count</th><th>nats / unit</th><th>KB</th></tr>{t3}</table></details>

<h2 id=sec-3>3. Repeated failures</h2>
<p>For each context of two units (seen &ge; 2,000 times) and next unit, the model's nats are compared with a counting oracle that predicts the next unit by its
frequency after those two units. The oracle is fitted on the same data, so its cost is a lower bound and the excess an upper bound on what a better model of that pattern could save.
Over all contexts the model beats the oracle by {-F['excess_total_all'] / 1e6:.0f}M nats (it sees far more than two units); the 5,000 contexts where it loses most sum to
{F['excess_total_top5000'] / KB / 1e3:.1f} MB ({100 * F['excess_total_top5000'] / tot:.1f}% of all nats).</p>
<table id=tab-4><caption><b>Table 4.</b> Contexts with the largest excess over the oracle. <code>&lt;Cap&gt;</code> = capital flag; double spaces are word separators of the dictionary transform.
Example = the last words of the first occurrence. The row <code>id &gt; &rarr; &lt;rare digits&gt;</code> ({idrow['count']:,} times, {idrow['excess'] / KB:,.0f} KB) is left out: it mixes
revision ids, legacy ids and contributor ids, which Table <a href="#tab-7">7</a> separates.</caption>
<tr><th>context &rarr; next</th><th>count</th><th>model nats</th><th>oracle nats</th><th>excess KB</th><th>example</th></tr>{t4}</table>
<ul>
<li><b>Rare words after a capital or a bracket</b>: contexts whose next unit is a rare spelled word hold {rare_sp / sum(x['excess'] for x in F['excess']) * 100:.0f}% of the excess of the 60 top rows of the profile.
The oracle only knows that some rare word follows, not which one, so its 2.8 nats is not reachable; the model has to spell the word letter by letter. These are names and foreign words.</li>
<li><b>Numbers</b>: ids, ISBNs and ratios cost 9 to 15 nats where the oracle pays 0.3 to 1.2, again because the oracle counts the class, not the digits.</li>
<li>No row is a pattern that a text rule could make predictable without side information.</li></ul>

<h2 id=sec-4>4. Merges and phrase codes</h2>
<p>A merged code for an n-gram still has to pay for choosing that n-gram, so only the nats on units that are already forced by their prefix can disappear (chain rule).
B99 / B95 = nats on units that follow their prefix in &ge; 99% / 95% of its occurrences; "inner" = nats of units 2 to n, a hard ceiling (Fable's B measure, on units).</p>
<table id=tab-5><caption><b>Table 5.</b> Best merge candidates (unit n-grams from a word start to a word end, count &ge; 5,000), ranked by B99. KB of transformer code.</caption>
<tr><th>n-gram</th><th>units after the first</th><th>count</th><th>inner KB</th><th>B95 KB</th><th>B99 KB</th></tr>{t5}</table>
<ul>
<li><b><code>U.S</code></b>: inner {us['inner'] / KB:.1f} KB, but {(us['inner'] - us_rest['inner']) / KB:.1f} KB of it is the <code>u</code> after <code>&lt;Cap&gt;</code>, a real choice among capitalised words that the merged code still makes.
What is left for <code>. &lt;Cap&gt; s</code> is {us_rest['inner'] / KB:.1f} KB; B99 = {us['B99'] / KB:.1f} KB. The merge removes 1.46M symbols (0.25% of the stream), so a longer effective context adds a few KB at most.</li>
<li><b>All {F['n_phrase_candidates']:,} candidates</b>: B99 sums to {b99_kb:.1f} KB. The byte level phrase probe of report 01 (Sec. <a href="01_runs_hutter.html#sec-3-9">3.9</a>, greedy selection) finds {pp[2][0]} phrases with B = {pp[2][1]:.1f} KB
({pp[8][0]} phrases of length &ge; 8: {pp[8][1]:.1f} KB) before the cost of the phrase list.</li>
<li><b>Verdict</b>: no merge is measurable against a retraining sd of about {SD_KB} KB, so none was built. A run of cmix without the transformer would show a gain, but it would not transfer:
low order models gain from merges exactly where the transformer already pays about 0.006 nats per unit.</li></ul>

<h2 id=sec-5>5. Weight deltas per article cluster</h2>
<p>Instead of fixing the text, adapt the model: fit a small weight delta (LoRA, biases, gains, or all weights) to one subset of articles from the bf16 parent
(<code>models/6m.tch</code>), store it in the archive, and use it only on that subset. Net change of S if the whole stream were tiled with such clusters:
delta bytes / subset share &minus; (gain &minus; control gain) / 0.0124 nats per token per MB, where the control continues training the shared model on the whole stream for the same steps.
Delta bytes count two copies. These runs are paired (same process, before and after), fitted and scored on the subset itself.</p>
<table id=tab-6><caption><b>Table 6.</b> Deltas per article cluster, best learning rate per subset and arm ({nclus} runs in total), sorted by net. Gains in nats/token on the subset.</caption>
<tr><th>subset</th><th>delta</th><th>params</th><th>KB of S</th><th>share</th><th>gain</th><th>control gain</th><th>net MB</th></tr>{t6}</table>
<p>Every delta costs more bytes than it saves. The smallest loss is {clus_best['net']:+.2f} MB ({e(ARM[clus_best['arm']])} on a {e(SUBSET[clus_best['sub']])}).
Small deltas on large subsets gain about what the shared model gains from more training ({max(ctrl.values()):.5f} nats/token); large deltas gain more but cost far more bytes.
The int4 stage from v1 (sweep c01c) did not run (its job was cancelled before it started, when the base switched to cmix-neif 2.0 and all fx2 training jobs were stopped).</p>

<h2 id=sec-6>6. Timestamp side column</h2>
<p>The header block (after the body: one record per page with page id delta, revision id, timestamp, contributor) is 15.7M symbols and costs 1.55 MB. Table <a href="#tab-7">7</a> splits it by field.
For the 155,612 "modern" revisions (id &ge; 17M) the timestamp grows with the revision id (16 inversions in 143,791 above 25M), so it can be predicted from the ids around it.</p>
<table id=tab-7><caption><b>Table 7.</b> Header block by field, shipped model (from <code>notes/fail_critique.md</code> Sec. 2).</caption>
<tr><th>field</th><th>lines</th><th>nats / line</th><th>KB</th></tr>{t7}</table>
<ul>
<li><b>Method</b> (<code>scripts/fail/ts_transform.py</code>, C++ decoder <code>ts_column.cpp</code>): delete the timestamp line of each modern record; store the times, sorted by revision id,
in a column next to the cmix output, coded by binary subdivision (each value interpolated from both neighbours). The column is {TS['column']:,} B ({TS['bits_each']} bits per timestamp); the whole text round trip is exact.</li>
<li><b>Measure</b>: the tail (header and link blocks, 31.59M symbols) is scored with frozen weights, 6m-q4 and v1, under four arms (Table <a href="#tab-8">8</a>).
PPMd priors for edited streams take about 7 h per full stream, so the control and the edits start PPMd 60M symbols before the tail; this costs +3.5% against the full history, equally for all arms.</li></ul>
<table id=tab-8><caption><b>Table 8.</b> Transformer code bytes of the tail by arm (nats / (8 ln 2)); diffs against the control <i>none</i>, red = more bytes.</caption>
<tr><th>arm</th><th>PPMd priors</th><th>6m-q4</th><th>v1</th></tr>{t8}</table>
<ul>
<li><b>Frozen weights</b>: change of S = del &minus; none + column + decoder ({TS['decoder']:,} B, an upper bound) = {col(net['6mq4'], '{:+,.0f}')} B (6m-q4) and {col(net['v1'], '{:+,.0f}')} B (v1).
The modern timestamps' {TS['old_kb']} KB disappear, but the line after a modern revision id now costs {TS['next_line_del']} KB: the models pay about 16 nats on every record without a timestamp line,
a layout they never saw. Contributor lines of modern records go from {TS['ctr_none']} to {TS['ctr_del']} KB (they lose the time as context).</li>
<li><b>After retraining</b> (not run): if the {TS['old_kb']} KB go away and up to {TS['stay_kb']:.0f} KB stay, change of S = &minus;({TS['old_kb']} &minus; {TS['stay_kb']:.0f}) &times; pass-through + column + decoder
= {col(re_kb1, '{:+.0f}')} KB at pass-through 1, {col(re_kb, '{:+.0f}')} KB at {PT}. This is below the retraining sd and needs a stream rebuild.</li>
<li><b>cmix-neif 2.0</b> (<code>header_sort.h</code>, <code>timestamp_algebra.h</code>, README 4.7) already sorts timestamps by revision id and writes each modern one as a delta to the previous,
with a forecast from the slope of the last 9 records fed to the models. With the same coder, the causal forecast costs about what the column costs (Table <a href="#tab-9">9</a>), so the column adds nothing there.
What neif 2.0 actually pays for these deltas was not measured.</li></ul>
<table id=tab-9><caption><b>Table 9.</b> Cost of the modern timestamps under different predictors, same adaptive coder, KB.</caption>
<tr><th>predictor</th><th>KB</th></tr>{t9}</table>

<h2 id=sec-7>7. What transfers to cmix-neif 2.0</h2>
<p>cmix-neif 2.0 (S = {NEIF2_S:,} B) builds its own dictionary from enwik9, switches the transformer off in the metadata blocks and already has the timestamp forecast, ISBN check digits and title rules
(<code>notes/neif2_overview.md</code>, <code>notes/exact_savings.md</code> Sec. B), so only the methods transfer: the B bound that rules out merges, the delta accounting of Sec. <a href="#sec-5">5</a>, and the error profile scripts, which would need neif 2.0's per-symbol nats to say where its transformer fails.</p>

<details><summary>Computational cost</summary><ul>
<li>CPU: about {cpu_h:.0f} core-hours in slurm jobs (P4): the profile rerun (<code>ilhp01-fail</code>, 4 cores, 200 GB) and the PPMd passes of the timestamp arms (<code>ilhp01-ts-ppmd</code>, 8 cores; one full-stream attempt cancelled at 23k symbols/s).
The stream check and the n-gram tables (<code>01_stream.py</code>, <code>02_profile.py</code>, about 10 min on 40 cores) and Fable's checks ran interactively; the phrase probe is report 01's.</li>
<li>GPU: timestamp scoring {gpu_ts:.1f} H100-hours (<code>ilhp01-ts-score</code>, 4 H100s, 8 scores of 31.6M symbols each at about 1 min); cluster deltas {gpu_cl:.1f} H100-hours allocated ({gpu_cl / 8:.1f} node-hours;
<code>ilhp01-c01a/b</code>, 8 H100s, two runs per GPU), of which {cl_run_h:.1f} GPU-hours were training and scoring time summed over the {nclus} runs (bf16, about 10 min per run).</li></ul>
<table id=tab-c1><caption><b>Table C1.</b> Slurm jobs (sacct, ET; elapsed in minutes).</caption>
<tr><th>job</th><th>name</th><th>start</th><th>min</th><th>CPUs</th><th>GPUs</th></tr>{jt}</table></details>

<details><summary>Reproducibility</summary><pre>
Goal: reproduce Hutter Prize report 02 (ilogs repo, research/hutter_prize/reports/02_examples_of_failure.html): where the shipped
fx2-cmix-T transformer (6m-q4) loses nats on the whole enwik9 stream, and whether unit merges, weight deltas per article cluster or a
timestamp side column give a guaranteed gain. Large files under /data20/chandan.singh/hutter ($R).
Python: /data20/chandan.singh/venvs/hutter-fx2-fla061/bin/python ($PY). Working dir: /data/chandan.singh/misc/ilogs/research/hutter_prize.
1. Per-symbol nats of the shipped model: scripts/phrase_probe/01_nats.py (reads $R/probs/6mq4.v2.f16 and $R/train_data/ppmd-bytes.uint8;
   see report 01 step 7 for the probabilities) -> nats.f32 (the scripts expect it at the NATS path in scripts/fail/02_profile.py).
2. $PY scripts/fail/01_stream.py   (re-encode .ready4cmix with the WRT port, check against the training stream; $R/fail/wrt_full.bin)
3. $PY scripts/fail/02_profile.py  (units and n-gram tables in $R/fail/; about 10 min on 40 cores, 100 GB RAM)
4. sbatch scripts/ilhp01_fail.sbatch  (03_analyze.py -> results/fail_profile.json; about 2 h, 200 GB RAM)  -> Tables 1-5.
5. Merges: critique and bound in notes/fail_critique.md Sec. 1; byte level phrase probe in scripts/phrase_probe/README.txt
   (results/phrase_probe/sel_B_L*.tsv).
6. Cluster deltas (Table 6): python scripts/clus_make.py (subsets in $R/clus), then
   SWEEP=research/hutter_prize/sweeps/c01a.txt (and c01b.txt) DATA=$R/train_data RUNS=clus RESULTS=clus PER_GPU=2 MPS=1
   sbatch scripts/ilhp02_sweep.sbatch  (from the repo root; results/clus.jsonl; table logic = scripts/clus_table.py).
7. Timestamp column (Tables 8-9): $PY scripts/fail/ts_transform.py test (exact round trip; C++ check with ts_column.cpp);
   sbatch scripts/ilhp01_ts_ppmd.sbatch (tail data dirs $R/fail/ts/{{true,none,del,const}}, HISTORY=60000000), then
   LIST=research/hutter_prize/sweeps/s_ts.txt sbatch --job-name=ilhp01-ts-score scripts/ilhp01_score.sbatch (rows ts_* of results/score.jsonl).
   Header field costs (Table 7), the predictor comparison (Table 9) and the cmix-neif 2.0 check: notes/fail_critique.md Sec. 2 and 4
   (constants HDR, TS, CAUSAL in report_02.py).
8. python3 research/hutter_prize/report_02.py   (also reruns research/compress/reports/make_index.py)
Conventions: KB = nats / (8000 ln 2); pass-through {PT} from report 01 Sec. 3.10; change of S negative = better (blue); only short text snippets.
</pre></details>
</body></html>
"""


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w").write(render())
    print("wrote", OUT)
    subprocess.run(["python3", os.path.join(ROOT, "research/compress/reports/make_index.py")], check=True)


if __name__ == "__main__":
    main()
