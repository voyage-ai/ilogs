"""Render research/congruent_decoding/reports/01_congruent_gpt2.html from the GPT-2 / GPT-2-XL congruent-decoding results.

Inputs: /data20/chandan.singh/runs/gpt2_small/{gen_*_s[01].json, lambada_*_s0.json} (from research/congruent_decoding/gpt2_small.py) and
research/congruent_decoding/results/gpt2_small_code_check.json (from research/congruent_decoding/code_check.py). Then rebuilds reports/index.html.
  .venv/bin/python research/congruent_decoding/report_01.py
"""
import glob, html, json, os, re, statistics as st, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RUNS = "/data20/chandan.singh/runs/gpt2_small"
OUT = os.path.join(ROOT, "research", "congruent_decoding", "reports", "01_congruent_gpt2.html")
V = ["base", "poe1", "poe2", "poe4", "argmax", "small"]
NAME = {"greedy": "greedy (GPT-2-XL argmax)", "base": "base: nucleus sampling", "poe1": "congruent, &alpha; = 1",
        "poe2": "congruent, &alpha; = 2", "poe4": "congruent, &alpha; = 4", "argmax": "congruent, small argmax",
        "small": "GPT-2 alone (nucleus)"}
SHORT = {"base": "base", "poe1": "α=1", "poe2": "α=2", "poe4": "α=4", "argmax": "small argmax", "small": "GPT-2 alone"}
E = html.escape


def rep4(t):
    g = [tuple(t[i:i + 4]) for i in range(len(t) - 3)]
    return 1 - len(set(g)) / max(1, len(g))


def load():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("openai-community/gpt2")
    gen, lam = {}, {}
    for v in V:
        runs = [json.load(open(f)) for f in sorted(glob.glob(f"{RUNS}/gen_{v}_s[01].json"))]
        coll = [st.mean(rep4(tok(t)["input_ids"]) > 0.5 for t in r["all_texts"]) for r in runs]
        gen[v] = {k: st.mean(r[k] for r in runs) for k in
                  ["bits_per_token_gpt2", "bits_per_token_gpt2xl", "bits_per_byte_gpt2", "ppl_gpt2xl", "rep4",
                   "nucleus_size", "pick_is_big_argmax", "tokens_per_s", "gen_seconds", "n_prompts"]}
        gen[v]["bpt_range"] = [min(r["bits_per_token_gpt2"] for r in runs), max(r["bits_per_token_gpt2"] for r in runs)]
        gen[v]["collapsed"] = st.mean(coll)
        gen[v]["seeds"] = len(runs)
        gen[v]["samples"] = runs[0]["samples"]
    for v in ["greedy"] + V:
        lam[v] = json.load(open(f"{RUNS}/lambada_{v}_s0.json"))
    cc = json.load(open(os.path.join(ROOT, "research/congruent_decoding/results/gpt2_small_code_check.json")))
    return gen, lam, cc


def diff(x, ref, fmt, pct=False):
    d = x - ref
    s = (f"{d * 100:+.1f}" if pct else fmt.format(d)) if abs(d) > 1e-12 else "0"
    cls = "pos" if d > 0 else "neg" if d < 0 else ""
    return f' <span class="dd {cls}">({s})</span>'


def fig1(gen, lam):
    """Inline SVG scatter: x = bits/token under the GPT-2 coder, y = % continuations collapsed. Hover = <title>."""
    W, H, L, R, T, B = 640, 330, 58, 20, 16, 46
    xmax, ymax = 3.2, 1.0
    X = lambda x: L + x / xmax * (W - L - R)
    Y = lambda y: H - B - y / ymax * (H - T - B)
    o = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="Bits per token against share of collapsed continuations" '
         f'style="max-width:{W}px;font:12px system-ui,sans-serif">']
    for i in range(0, 7):
        x = i * 0.5  # ticks 0-3; axis runs to 3.2 so right-hand labels fit
        o.append(f'<line x1="{X(x):.1f}" y1="{T}" x2="{X(x):.1f}" y2="{H - B}" stroke="var(--track)" stroke-width="1"/>'
                 f'<text x="{X(x):.1f}" y="{H - B + 16}" text-anchor="middle" fill="var(--text-3)">{x:.1f}</text>')
    for i in range(0, 6):
        y = i * 0.2
        o.append(f'<line x1="{L}" y1="{Y(y):.1f}" x2="{W - R}" y2="{Y(y):.1f}" stroke="var(--track)" stroke-width="1"/>'
                 f'<text x="{L - 8}" y="{Y(y) + 4:.1f}" text-anchor="end" fill="var(--text-3)">{y:.0%}</text>')
    o.append(f'<text x="{(L + W - R) / 2}" y="{H - 8}" text-anchor="middle" fill="var(--text-2)">bits per generated token, GPT-2 coder (lower = smaller logs)</text>'
             f'<text transform="translate(14 {(T + H - B) / 2}) rotate(-90)" text-anchor="middle" fill="var(--text-2)">continuations collapsed into loops</text>')
    # Congruent points sit in one corner, so their labels go in a stacked column to the right with leader lines;
    # the two reference points are labelled directly above.
    cong = sorted(V[1:5], key=lambda v: -gen[v]["collapsed"] * 10 + gen[v]["bits_per_token_gpt2"])
    lx = X(0.95)
    for k, v in enumerate(V):
        g = gen[v]; cx, cy = X(g["bits_per_token_gpt2"]), Y(g["collapsed"])
        col = "var(--text-3)" if v in ("base", "small") else "var(--bar)"
        tip = (f'{SHORT[v]}: {g["bits_per_token_gpt2"]:.2f} bits/token, {g["collapsed"]:.0%} collapsed, '
               f'{g["rep4"]:.0%} repeated 4-grams, LAMBADA {lam[v]["accuracy"]:.1%}')
        lab = f'{E(SHORT[v])} <tspan fill="var(--text-3)">LAMBADA {lam[v]["accuracy"]:.0%}</tspan>'
        if v in cong:
            ly = Y(1.0) + 14 + 18 * cong.index(v)
            txt = (f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{lx - 4:.1f}" y2="{ly - 4:.1f}" stroke="var(--border)" stroke-width="1"/>'
                   f'<text x="{lx:.1f}" y="{ly:.1f}" fill="var(--text-1)">{lab}</text>')
        else:
            ty = cy - 12 if v == "base" else cy + 22  # base above, GPT-2 alone below: the two points are close
            txt = f'<text x="{cx:.1f}" y="{ty:.1f}" text-anchor="middle" fill="var(--text-1)">{lab}</text>'
        o.append(f'<g><title>{E(tip)}</title>{txt}<circle cx="{cx:.1f}" cy="{cy:.1f}" r="12" fill="transparent"/>'
                 f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5" fill="{col}" stroke="var(--surface-0)" stroke-width="2"/></g>')
    o.append("</svg>")
    return "".join(o)


def clean(s, n=420):
    s = re.sub(r"[^\x20-\x7e\n]", "�", s)[:n]
    return E(s).replace("\n", "<br>")


def render(gen, lam, cc):
    b = gen["base"]
    best = min(V[1:5], key=lambda v: gen[v]["bits_per_token_gpt2"])
    now = time.strftime("%Y-%m-%d %H:%M", time.localtime())
    tz = subprocess.run(["date", "+%Y-%m-%d %H:%M"], capture_output=True, text=True, env={**os.environ, "TZ": "America/New_York"}).stdout.strip()
    rows1 = []
    for v in ["greedy"] + V:
        a = lam[v]["accuracy"]
        if v == "greedy":
            rows1.append(f"<tr><td>{NAME[v]}</td><td colspan=6 class=note>reference for LAMBADA only</td><td>{a:.1%}{diff(a, lam['base']['accuracy'], '', True)}</td></tr>")
            continue
        g = gen[v]
        cells = [f"{g['bits_per_token_gpt2']:.2f}" + ("" if v == "base" else diff(g['bits_per_token_gpt2'], b['bits_per_token_gpt2'], "{:+.2f}")),
                 f"{g['bits_per_token_gpt2xl']:.2f}" + ("" if v == "base" else diff(g['bits_per_token_gpt2xl'], b['bits_per_token_gpt2xl'], "{:+.2f}")),
                 f"{g['ppl_gpt2xl']:.2f}" + ("" if v == "base" else diff(g['ppl_gpt2xl'], b['ppl_gpt2xl'], "{:+.2f}")),
                 f"{g['rep4']:.1%}" + ("" if v == "base" else diff(g['rep4'], b['rep4'], '', True)),
                 f"{g['collapsed']:.0%}" + ("" if v == "base" else diff(g['collapsed'], b['collapsed'], '', True)),
                 f"{g['pick_is_big_argmax']:.0%}",
                 f"{a:.1%}" + ("" if v == "base" else diff(a, lam['base']['accuracy'], '', True))]
        rows1.append(f"<tr{' class=ref' if v == 'base' else ''}><td>{NAME[v]}</td>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
    rows2 = []
    for v in V:
        c = cc[v]
        rows2.append(f"<tr><td>{NAME[v]}</td><td>{c['lm_gpt2_continuation_bytes_mean']:.0f} ({c['lm_gpt2_ratio']:.1f}x)</td>"
                     f"<td>{gen[v]['bits_per_token_gpt2'] * 256 / 8:.0f}</td><td>{'yes' if c['roundtrip_ok'] else 'NO'}</td>"
                     + "".join(f"<td>{c[k]:,} ({c['concat_raw_bytes'] / c[k]:.1f}x)</td>" for k in ["gzip9", "xz9e", "zstd19", "brotli11"])
                     + f"<td>{c['concat_raw_bytes']:,}</td></tr>")
    ex = []
    for v in ["base", "poe2", "argmax", "small"]:
        s = gen[v]["samples"][1]
        ex.append(f"<h4>{NAME[v]}</h4><pre class=ex>{clean(s['text'])}</pre>")
    prompt_tail = clean(gen["base"]["samples"][1]["prompt"][-300:], 300)
    tot_gpu_s = sum(json.load(open(f))["gen_seconds"] for f in glob.glob(f"{RUNS}/gen_*_s[01].json")) + \
        sum(json.load(open(f))["seconds"] for f in glob.glob(f"{RUNS}/lambada_*_s0.json"))
    tps = st.mean(gen[v]["tokens_per_s"] for v in V)
    mfu = 2 * (1.558e9 + 0.124e9) * tps / 989.4e12
    ratio_base = cc["base"]["lm_gpt2_ratio"]
    return f"""<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Congruent decoding, GPT-2 scale</title><link rel=stylesheet href="../../compress/reports/theme.css">
<style>.wide{{overflow-x:auto}} .dd{{font-size:.68rem;color:var(--text-2);font-weight:400}} .dd.pos{{color:var(--accent)}} .dd.neg{{color:var(--bad)}}
td.note{{color:var(--text-3)}} pre.ex{{white-space:pre-wrap;overflow-wrap:anywhere;font-size:.78rem;max-height:14em;overflow:auto}}</style></head><body>
<nav class=topnav><a href="../../compress/reports/index.html">&larr; All reports</a> &middot; <a href="https://github.com/voyage-ai/ilogs/blob/main/research/congruent_decoding/README.md">congruent decoding plan</a></nav>
<h1>01. Congruent decoding at GPT-2 scale: GPT-2-XL regularized by GPT-2</h1>
<p class=box><b>Summary.</b> Congruent decoding lets GPT-2 choose among GPT-2-XL's nucleus tokens. It cuts the cost of coding the generated text
with GPT-2 from {b['bits_per_token_gpt2']:.2f} to {gen[best]['bits_per_token_gpt2']:.2f}-{gen['poe1']['bits_per_token_gpt2']:.2f} bits per token
(5x to 9x smaller), but {min(gen[v]['collapsed'] for v in V[1:5]):.0%} to {max(gen[v]['collapsed'] for v in V[1:5]):.0%} of its continuations collapse into
repetition loops, against {b['collapsed']:.0%} for plain nucleus sampling, so most of the gain comes from degenerate text. LAMBADA accuracy does not drop
({lam['base']['accuracy']:.1%} for nucleus sampling, {min(lam[v]['accuracy'] for v in V[1:5]):.1%} to {max(lam[v]['accuracy'] for v in V[1:5]):.1%} congruent).
Plain arithmetic coding with GPT-2 already works well: {ratio_base:.1f}x on GPT-2-XL text, against {cc['base']['concat_raw_bytes'] / cc['base']['gzip9']:.1f}x for gzip
and {cc['base']['concat_raw_bytes'] / cc['base']['brotli11']:.1f}x for brotli. Generated {tz} ET.</p>
<ul class=lead>
<li><b>Arithmetic coding with the small model works</b>: real ilogs output matches the ideal code length within 2 bytes per continuation, and all 60 round trips decode exactly (<a href="#tab-2">Table 2</a>).</li>
<li><b>Congruent decoding compresses by degenerating</b> at this scale (<a href="#fig-1">Fig. 1</a>, <a href="#tab-1">Table 1</a>). gzip also shrinks its output about 4x more than nucleus samples, which points to repetition and not to text that is only easier for GPT-2.</li>
<li><b>Short answers are not hurt</b>: the product-of-experts variants gain about 5 points on LAMBADA, so the cost shows up in long generations. For agents, check long trajectories and task success, not per-token metrics.</li>
<li><b>This is not a SWE-bench Verified evaluation</b>: GPT-2 cannot act as a coding agent, so SWE-bench Verified issue text is used only as prompts (<a href="#sec-2">Sec. 2</a>). The real test with Qwen3.8-2.4T-A95B and Qwen3.5-0.8B is on hold: its 5-node job (2647166) was cancelled on 2026-12-03 before it started.</li>
</ul>

<h2 id=sec-1>1. Background</h2>
<p>ilogs compresses text with a language model plus arithmetic coding: a token costs about -log<sub>2</sub> p<sub>small</sub>(token | context) bits
under the coding model. Congruent decoding shapes text when it is generated so that it is cheap to code later. The large model's usual
sampler (top-k ∩ top-p) defines an allowed set S at each step, and a small model with the same tokenizer decides which token in S to prefer.
Every token still comes from the large model's nucleus, so the hypothesis is that the text drifts toward what the small model finds likely without
losing meaningful quality.</p>
<p>Questions: (1) does arithmetic coding with a small model compress large-model text well, (2) does congruent decoding make it cheaper to code, and
(3) does it cost quality? This report answers them at GPT-2 scale before the large Qwen runs.</p>

<h2 id=sec-2>2. Experiment design</h2>
<ul>
<li><b>Models</b>: large <a href="https://huggingface.co/openai-community/gpt2-xl">GPT-2-XL</a> (1.56B), small <a href="https://huggingface.co/openai-community/gpt2">GPT-2</a> (124M); identical vocabularies (checked in code). fp32 with TF32 matmuls.</li>
<li><b>Allowed set S</b>: top-k 50 ∩ top-p 0.95 of GPT-2-XL at temperature 1 (the top token always kept). Mean |S| was {b['nucleus_size']:.1f} tokens for nucleus sampling and {gen['poe2']['nucleus_size']:.1f} along congruent (&alpha; = 2) trajectories.</li>
<li><b>Variants</b>: <i>base</i> samples p<sub>large</sub> restricted to S; <i>congruent, &alpha;</i> samples &prop; p<sub>large</sub> &middot; p<sub>small</sub><sup>&alpha;</sup> within S (&alpha; = 1, 2, 4); <i>congruent, small argmax</i> takes argmax<sub>t &isin; S</sub> p<sub>small</sub>(t); <i>GPT-2 alone</i> is nucleus sampling from the small model (what the small model writes by itself); <i>greedy</i> is GPT-2-XL's argmax (LAMBADA only).</li>
<li><b>Compression corpus</b>: prompts are the first 192 GPT-2 tokens of each <a href="https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified">SWE-bench Verified</a> problem statement ({int(b['n_prompts'])} of the 500 are that long). Each prompt gets a 256-token continuation per variant, with 2 seeds. These continuations stand in for the model-written part of an agent log; there are no tool calls or environment observations.</li>
<li><b>Compression metrics</b>: ideal code length of each continuation given its prompt under the GPT-2 and GPT-2-XL coders; real ilogs output (<code>ilogs.ArithmeticCoder</code>, GPT-2, CPU) for 10 continuations per variant (bytes(prompt + continuation) minus bytes(prompt), round trip checked); gzip -9, xz -9e, zstd -19 and brotli -11 on all continuations of a variant concatenated as one file.</li>
<li><b>Quality metrics</b>: <a href="https://huggingface.co/datasets/EleutherAI/lambada_openai">LAMBADA</a> (OpenAI version, 5,153 passages) last-word accuracy with the word produced by the variant's sampler (up to 4 tokens, first word compared exactly); GPT-2-XL perplexity of the continuations; repeated 4-grams (1 - distinct/total token 4-grams per continuation); collapsed = share of continuations with more than 50% repeated 4-grams.</li>
</ul>

<h2 id=sec-3>3. Results</h2>
<figure id=fig-1><figcaption>Fig. 1. Compression against degeneration, one point per variant (2 seeds averaged; hover a point for its numbers). Congruent variants (blue) are far cheaper to code but nearly all collapse; nucleus sampling and GPT-2 alone (gray) do not.</figcaption>
{fig1(gen, lam)}</figure>

<div class=wide><table id=tab-1><caption><b>Table 1.</b> Generation results ({int(b['n_prompts'])} SWE-bench Verified prompts &times; 256 tokens, 2 seeds averaged; LAMBADA 5,153 passages, 1 seed, standard error about &plusmn;0.7 points). Diffs against nucleus sampling in parentheses (blue higher, red lower; percentage-point diffs for percentages). Seed ranges of bits/token: {', '.join(f"{SHORT[v]} {gen[v]['bpt_range'][0]:.2f}-{gen[v]['bpt_range'][1]:.2f}" for v in V)}.</caption>
<tr><th>variant</th><th>bits/token, GPT-2 coder</th><th>bits/token, GPT-2-XL coder</th><th>GPT-2-XL ppl</th><th>repeated 4-grams</th><th>collapsed</th><th>pick = GPT-2-XL argmax</th><th>LAMBADA acc</th></tr>
{''.join(rows1)}</table></div>

<div class=wide><table id=tab-2><caption><b>Table 2.</b> Real compression, seed 0. ilogs: mean bytes per continuation over the first 10 continuations, with the ratio to their raw UTF-8 size; "ideal" is the Table 1 bits/token &times; 256 / 8 over all continuations. Classical compressors: all {int(b['n_prompts'])} continuations of a variant concatenated, bytes (ratio).</caption>
<tr><th>variant</th><th>ilogs GPT-2 bytes (ratio)</th><th>ideal bytes</th><th>round trip</th><th>gzip -9</th><th>xz -9e</th><th>zstd -19</th><th>brotli -11</th><th>raw bytes</th></tr>
{''.join(rows2)}</table></div>

<details id=sec-3-1><summary>Example continuations of one prompt (seed 0; non-ASCII bytes shown as &#xfffd;)</summary>
<p>Prompt ends with:</p><pre class=ex>{prompt_tail}</pre>
{''.join(ex)}</details>

<h2 id=sec-4>4. Analysis</h2>
<ol>
<li><b>Small-model arithmetic coding is a strong baseline.</b> Coding GPT-2-XL's own nucleus samples with GPT-2 gives {ratio_base:.1f}x, about
{ratio_base / (cc['base']['concat_raw_bytes'] / cc['base']['brotli11']):.1f}x better than brotli -11 even though brotli sees all {int(b['n_prompts'])} continuations at once and ilogs codes each one alone (<a href="#tab-2">Table 2</a>). The coder adds almost nothing over the ideal code length, so better compression can only come from better probabilities or from changing the text.</li>
<li><b>At GPT-2 scale the small model's preference amplifies repetition.</b> When a loop starts, both models give the repeated token high probability,
and the product p<sub>large</sub> &middot; p<sub>small</sub><sup>&alpha;</sup> sharpens that further, so even &alpha; = 1 collapses {gen['poe1']['collapsed']:.0%} of continuations (<a href="#fig-1">Fig. 1</a>). The pick equals GPT-2-XL's own argmax {gen['poe2']['pick_is_big_argmax']:.0%} of the time at &alpha; = 2, so congruent decoding behaves close to greedy decoding, which GPT-2 models are known to degenerate under. The low GPT-2-XL perplexity of congruent text ({gen['poe2']['ppl_gpt2xl']:.2f} at &alpha; = 2) reflects the loops, not better text.</li>
<li><b>Quality depends on output length.</b> On LAMBADA (a few tokens) the congruent variants are as good or better than nucleus sampling, likely because the
reweighting makes sampling more mode-seeking. On 256-token continuations they mostly fail. For agents, the relevant test is task success on long trajectories.</li>
<li><b>Caveats.</b> GPT-2 models are far weaker than the Qwen agents this is meant for, and they degenerate more easily, so the size of the effect may not transfer. The continuations are not agent logs. LAMBADA is a single seed.</li>
</ol>

<h2 id=sec-5>5. Next steps</h2>
<ul>
<li><b>Guard against repetition before the large runs</b>: e.g. a repetition penalty applied before the nucleus is formed, a per-step minimum-entropy or KL budget between the congruent and nucleus distributions, or applying the small-model preference only when the nucleus has no clear winner. Rerun this grid with each guard: it takes minutes.</li>
<li><b>Measure the trade-off as a curve</b>: sweep &alpha; below 1 (e.g. 0.1, 0.3) and report bits/token against collapse and LAMBADA, to see whether any setting gains compression without degeneration.</li>
<li><b>Large-model run</b>: Qwen3.8-2.4T-A95B (FP8, 5 nodes) with Qwen3.5-0.8B on SWE-bench Verified agent trajectories, scored by resolved rate. That needs congruent sampling inside vLLM (both models' logits in the sampler, e.g. reusing the speculative-decoding draft-model path) and a way to run the SWE-bench test images (no Docker access; enroot or apptainer instead).</li>
</ul>

<details><summary>Computational cost</summary>
<ul>
<li>Local node, 8 H100s, no Slurm job. 12 generation runs and 7 LAMBADA runs: {tot_gpu_s:,.0f} GPU-seconds = {tot_gpu_s / 3600 / 8:.3f} H100 node-hours, one process per GPU. A first attempt at batch 200 ran out of memory and is not counted.</li>
<li>Throughput {min(gen[v]['tokens_per_s'] for v in V):,.0f}-{max(gen[v]['tokens_per_s'] for v in V):,.0f} generated tokens/s per GPU (batch 128, both models in lockstep), about {mfu:.1%} MFU against the BF16 dense peak (2 &times; 1.68B parameters per token). Batch-128 decoding of 1.5B and 124M models is latency-bound.</li>
<li>vLLM was not used: congruent sampling needs both models' logits inside the sampler at every step, which stock vLLM does not expose. For the Qwen runs this has to be a vLLM integration.</li>
<li>ilogs coding: 60 continuations plus prompts on 32 CPU processes (the coder is CPU-only for bit-exact decoding).</li>
</ul></details>

<details><summary>Reproducibility</summary>
<pre>
cd /data/chandan.singh/misc/ilogs    # venv .venv -> /data20/chandan.singh/venvs/ilogs (uv; torch, transformers, datasets, zstandard, brotli, pip install -e .)
export HF_HOME=/data20/chandan.singh/.cache/huggingface
bash research/congruent_decoding/run_gpt2_grid.sh                                   # 12 gen + 7 LAMBADA runs on 8 GPUs -> /data20/chandan.singh/runs/gpt2_small
.venv/bin/python research/congruent_decoding/code_check.py --runs /data20/chandan.singh/runs/gpt2_small --n 10 --procs 32 --out research/congruent_decoding/results/gpt2_small_code_check.json
.venv/bin/python research/congruent_decoding/summarize_gpt2.py && .venv/bin/python research/congruent_decoding/report_01.py   # this report + reports/index.html
</pre>
<p>Prompt for a coding agent: "In /data/chandan.singh/misc/ilogs, test congruent decoding at small scale: GPT-2-XL is the large model and GPT-2 the small
model. At each step take GPT-2-XL's top-k 50 ∩ top-p 0.95 set and pick the token by (a) sampling GPT-2-XL within it, (b) sampling
&prop; p_xl &middot; p_gpt2^&alpha; for &alpha; = 1, 2, 4, (c) GPT-2's argmax within it; also sample GPT-2 alone. Prompts: the first 192 GPT-2
tokens of each princeton-nlp/SWE-bench_Verified problem statement with at least that many tokens; generate 256 tokens, seeds 0 and 1
(research/congruent_decoding/gpt2_small.py, research/congruent_decoding/run_gpt2_grid.sh). Report bits per token under GPT-2 and GPT-2-XL coders, GPT-2-XL perplexity,
repeated 4-grams and the share of continuations above 50% repeats, LAMBADA (EleutherAI/lambada_openai) last-word accuracy per sampler,
and real ilogs GPT-2 bytes for 10 continuations per variant with round-trip checks, against gzip, xz, zstd and brotli on the
concatenated continuations (research/congruent_decoding/code_check.py). Render research/congruent_decoding/reports/01_congruent_gpt2.html with .venv/bin/python research/congruent_decoding/report_01.py."</p>
</details>
</body></html>
"""


def main():
    gen, lam, cc = load()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w").write(render(gen, lam, cc))
    print("wrote", OUT)
    subprocess.run([sys.executable, os.path.join(ROOT, "research", "compress", "reports", "make_index.py")], check=True)


if __name__ == "__main__":
    main()
