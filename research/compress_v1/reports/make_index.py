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
    "../../aug-linear/reports/01_auglinear_vs_luxical.html": "Aug-Linear (summed LM embeddings of word n-grams + linear model) as a "
        "baseline for Luxical 2.0 on its 8 classification tasks: accuracy with voyage-4-nano, Qwen3-Embedding-0.6B and ModernBERT, "
        "off the shelf and fine-tuned, and CPU/GPU throughput.",
}
SERIES = {"../../hutter_prize/reports": "Hutter Prize", "../../congruent_decoding/reports": "Congruent decoding",
          "../../aug-linear/reports": "Aug-Linear vs Luxical"}  # folder (relative to reports/) -> heading on the index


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
    series = {d: sorted(glob.glob(os.path.join(REP, d, "[0-9]*.html")), reverse=True) for d in SERIES}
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


if __name__ == "__main__":
    main()
