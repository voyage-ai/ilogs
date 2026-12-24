#!/usr/bin/env python3
"""reports/index.html, generated: one card per numbered report (newest number first). Title = the report's <h1>,
a project may keep its own numbered series in a folder (e.g. research/hutter_prize/reports/NN_name.html, listed under its own heading, see SERIES); description = CARDS below, highlight = the sentences of its summary box (<p class=box> or <div class=box>) after "Summary.", date = the
report file's last git commit (its modification time if uncommitted). Every report generator calls this; run it after
any other report change:  python3 reports/make_index.py
"""
import glob, html, os, re, subprocess, time

REP = os.path.dirname(os.path.abspath(__file__))
CARDS = {
    "../index.html": "The original gptzip algorithm (LM probabilities driving a range coder, one forward per token) and every "
        "change ilogs made to it, with the measured effect of each on size and zip / unzip time.",
    "01_runs.html": "Figures: compression ratio against zip and unzip time per GB for every ilogs version, the classical "
        "compressors, the original gptzip loop and a plain vLLM coder (tables in report 01b).",
    "01b_plan.html": "Plan and handoff (state, next steps, sessions, how to run, the MacBook), every table behind report 01's "
        "figures, and the history of versions v2 to v16.",
    "../../hutter_prize/reports/01_runs_hutter.html": "Hutter Prize: reproduction of the record fx2-cmix-T (cmix with a 6M-parameter transformer) on "
        "1 H100, faster training (exact math), checks of GPU scoring against the compressor's C++ inference, and looped transformers.",
    "../../hutter_prize/reports/02_examples_of_failure.html": "Hutter Prize: where the fx2-cmix-T transformer loses nats on enwik9 (by unit kind, "
        "repeated failures), and unit merges, weight deltas per article cluster and a timestamp side column as attempts at a guaranteed gain.",
    "02_finetune_qwen_log_compression.html": "Training data for the coder model: long raw AI-agent logs (real coding sessions, agent swarms, long benchmark "
        "runs, deep-research agents) found on Hugging Face and GitHub, and a fast LoRA fine-tuning pipeline for Qwen3-0.6B-Base.",
    "03_xcompatibility.html": "Cross-platform bit-exact compression: an integer Qwen3-0.6B-Base (exact fp32 GEMMs under a 2^24 "
        "bound, integer everything else) so a file zipped on Linux or Mac, CPU, CUDA or MPS unzips identically on any of them.",
    "../../congruent_decoding/reports/01_congruent_gpt2.html": "Congruent decoding at small scale: GPT-2-XL's nucleus with GPT-2 choosing the token, on SWE-bench "
        "Verified issue prompts and LAMBADA; compression under GPT-2 coding against degeneration and accuracy.",
    "../../classify/index.html": "Aug-Linear (a linear model on LLM embeddings of word n-grams, run as a dictionary of n-gram "
        "scores) against Luxical 2.0 on its 8 classification tasks: accuracy, CPU throughput and fit time of every method; and safety classifiers for 9 categories, tested on agent logs and public datasets (blog post).",
    "../../search/reports/00_plan.html": "Plan for a search engine for agent logs with the features of turbopuffer (vector, full text, "
        "filters, aggregations, object storage) and exact substring search, and the design choices that make it much faster.",
    "../../search/reports/01_exact_search.html": "Search a large text corpus for any byte string (count and surrounding "
        "text), CPU only: infini-gram mini against ilogs, an FM-index, on 46 GB of FineWeb-Edu; index size, fit time and query "
        "latency, and the iterations that made ilogs faster.",
}
SERIES = {"../../hutter_prize/reports": "Hutter Prize", "../../congruent_decoding/reports": "Congruent decoding",
          "../../classify/index.html": "Aug-Linear vs Luxical", "../../search/reports": "Fast search"}  # folder or single page (relative to reports/) -> heading on the index


def date(path):
    r = subprocess.run(["git", "log", "-1", "--format=%cs", "--", path], cwd=REP, capture_output=True, text=True)
    return r.stdout.strip() or time.strftime("%Y-%m-%d", time.localtime(os.path.getmtime(path)))


def card(path):
    name = os.path.relpath(path, REP)
    s = open(path, encoding="utf-8").read()
    h1 = re.search(r"<h1[^>]*>(.*?)</h1>", s, re.S)
    title = re.sub(r"<[^>]+>", "", h1.group(1)).strip() if h1 else name
    box = re.search(r'<(p|div) class=box><b>Summary\.</b>(.*?)</\1>', s, re.S)  # a <div> box may hold a bullet list
    hl = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", box.group(2))).strip() if box else ""
    hl = re.sub(r"\s+([.,;:)])", r"\1", hl)
    hl = re.sub(r"\s*Generated [^.]*ET\.?", "", hl).strip()
    hl = re.sub(r"\(\s+", "(", hl)
    if len(hl) > 320:
        hl = hl[:320].rsplit(" ", 1)[0] + " ..."
    d = f'<div class="d">{CARDS[name]}</div>' if name in CARDS else ""
    h = f'<div class="h"><b>Highlight:</b> {hl}</div>' if hl else ""
    return (f'<a class="card" href="{name}">\n  <div class="t">{date(path)} &middot; {html.escape(title)}</div>\n'
            f'  <div class="f">{os.path.relpath(path, os.path.dirname(REP))}</div>\n  {d}\n  {h}\n</a>\n')


FRONT = os.path.normpath(os.path.join(REP, "..", "index.html"))  # the blog post (ilogs_research/report_00.py), the folder's own page


def main():
    reps = sorted(glob.glob(os.path.join(REP, "[0-9]*.html")), reverse=True) + ([FRONT] if os.path.exists(FRONT) else [])
    series = {d: ([os.path.normpath(os.path.join(REP, d))] if d.endswith(".html") and os.path.exists(os.path.join(REP, d))
                  else sorted(glob.glob(os.path.join(REP, d, "[0-9]*.html")), reverse=True)) for d in SERIES}
    extra = "".join(f"<h2>{SERIES[d]}</h2>\n" + "".join(card(p) for p in ps) for d, ps in series.items() if ps)
    now = subprocess.run(["date", "+%Y-%m-%d %H:%M"], capture_output=True, text=True,
                         env={**os.environ, "TZ": "America/New_York"}).stdout.strip()
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ilogs reports</title>
<link rel="stylesheet" href="theme.css"></head><body>
<h1>ilogs</h1>
<p class="lead">Compressing large-scale AI-agent logs with language models and arithmetic coding. Each report is self-contained; open it for methods, numbers, cost, and a reproducibility prompt. This page is generated by reports/make_index.py (last {now} ET).</p>
<h2>Reports</h2>
{''.join(card(p) for p in reps)}{extra}</body></html>
"""
    open(os.path.join(REP, "index.html"), "w").write(page)
    print("wrote", os.path.join(REP, "index.html"), len(reps) + sum(map(len, series.values())), "reports")
    posts_page()



POSTS = ["../../compress/index.html", "../../classify/index.html"]  # research/index.html lists these posts (relative to reports/)


def posts_page():
    """research/index.html: one entry per post, newest first (date, authors, title, summary box, read from the post itself)."""
    out = os.path.normpath(os.path.join(REP, "..", "..", "index.html"))
    cards, badge = [], ""
    for rel in reversed(POSTS):
        path = os.path.normpath(os.path.join(REP, rel))
        if not os.path.exists(path):
            continue
        s = open(path, encoding="utf-8").read()
        g = lambda pat: (re.search(pat, s, re.S) or [None, ""])[1]
        title = re.sub(r"<[^>]+>", "", g(r"<h1[^>]*>(.*?)</h1>")).strip()
        authors = re.sub(r"<[^>]+>", "", g(r'<span class="?authors"?>(.*?)</span>')).strip()
        day = g(r"<time[^>]*>(.*?)</time>")
        box = g(r'<p class="?box"?>(.*?)</p>')
        badge = badge or g(r'(<a class="gh".*?</a>)')  # the Code badge shared by the posts
        href = os.path.relpath(path, os.path.dirname(out))
        cards.append(f'<article class="post"><p class="meta"><time>{day}</time> &middot; {authors}</p>'
                     f'<h2><a href="{href}">{title}</a></h2><p>{box}</p><a class="read" href="{href}">Read &rarr;</a></article>')
    import importlib.util
    spec = importlib.util.spec_from_file_location("site_nav", os.path.join(REP, "..", "ilogs_research", "nav.py"))
    site_nav = importlib.util.module_from_spec(spec)  # the navbar shared with the posts and the docs
    spec.loader.exec_module(site_nav)
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ilogs research</title>
<link rel="stylesheet" href="compress/reports/theme.css">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin><link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Lato:ital,wght@0,400;0,700;0,900;1,400&amp;display=swap">
<style>
body {{font-family:Lato, system-ui, sans-serif; padding-block:0 3rem}} header h1 {{margin-top:1rem !important}}
main {{max-width:70ch; margin-inline:auto}}
a, a:hover {{text-decoration:none}} :root {{--accent:#1864ab}}
header h1 {{font-size:1.9rem; letter-spacing:-.03em; color:#182e3b; margin:0 0 .4rem}}
header p {{color:var(--text-2); margin:0 0 2rem; line-height:1.5}}
.post {{border-top:1px solid #e3e8eb; padding:1.4rem 0 1.5rem}}
.post .meta {{font-size:.85rem; color:var(--text-3, #8a959c); margin:0 0 .3rem; text-align:left}}
.post h2 {{font-size:1.3rem; letter-spacing:-.02em; margin:0 0 .5rem; border:0; padding:0; line-height:1.3}}
.post h2 a {{color:#182e3b}} .post h2 a:hover {{color:#1864ab}}
.post p {{line-height:1.6; margin:0 0 .6rem; color:#33424b}}
.post .read {{font-weight:700; font-size:.92rem; color:#1864ab}}
.post img, .post table, .post figure {{display:none}}
footer {{border-top:1px solid #e3e8eb; padding-top:1rem; font-size:.85rem; color:var(--text-2)}}
.gh {{display:inline-flex; align-items:center; gap:.45rem; padding:.35rem .75rem; border-radius:7px; background:#182e3b; color:#fff;
  font-size:.82rem; font-weight:600; text-decoration:none; transition:background .15s; white-space:nowrap; margin:0 0 2rem}}
.gh:hover {{background:#1864ab; color:#fff}} .gh:focus-visible {{outline:2px solid #1864ab; outline-offset:2px}}
.gh svg {{width:15px; height:15px; fill:currentColor}}
.gh .repo {{padding-left:.45rem; border-left:1px solid rgba(255,255,255,.28); color:#c3d3db; font-weight:500;
  font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:.74rem}}
header p {{margin-bottom:1rem}}
</style></head><body>
{site_nav.bar("blog", "..")}
<main>
<!-- Generated by compress/reports/make_index.py (posts_page): edit the script, not this file. -->
<header><h1>ilogs research</h1><p>Posts on fast text compression and classification with language models.
All reports: <a href="compress/reports/index.html">reports page</a>.</p>{badge}</header>
{"".join(cards)}
<footer>Code: <a href="https://github.com/voyage-ai/ilogs">voyage-ai/ilogs</a> &middot; <a href="https://github.com/csinva/imodelsX">csinva/imodelsX</a></footer>
</main></body></html>
"""
    # the published posts' green palette (user, 2026-12-18): every blue to the green of about the same step
    import importlib.util
    spec = importlib.util.spec_from_file_location("wp_post", os.path.join(REP, "..", "ilogs_research", "wp_post.py"))
    wp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wp)
    keep_blue = "<style>header p a, .post p a, .post .read, footer a {color:#1864ab}</style>"  # links stay blue
    open(out, "w").write(wp.recolor(page).replace("</head>", keep_blue + "</head>", 1))
    print("wrote", out, len(cards), "posts")

if __name__ == "__main__":
    main()
