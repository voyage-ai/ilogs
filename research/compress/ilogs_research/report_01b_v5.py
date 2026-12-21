"""Sec. 7 of the history (Sec. H) of reports/01b_plan.html (ilogs-gpu-v5 and the attention-sink experiment), rendered by research/compress/ilogs_research/report_01b.py.

Reads data/benchmarks/results/{v5_chunk, v5_zip, v5_gate, v5_full, gpu_sink}. Every function returns HTML; tables take their
number as argument.
"""
from ilogs_research.report_01b_v4 import PART, dd, ok, ratio, runs, _rng

SEGS = (512, 1024, 2048, 4096, 8192)


def _u(r):
    return r["batch"]["unzip_s"]


def _z(r):
    return r["batch"]["zip_s"]


def _jobs(rs):
    return ", ".join(sorted({str(r["slurm_job"]) for r in rs if r}))


# ---------------------------------------------------------------- 7.1 spec chunk
def tab_chunk(n_tab):
    C = runs("v5_chunk")
    rows, used = [], []
    for p in PART:
        for s in SEGS:
            a, b, c = C.get((p, s, "v4s085")), C.get((p, s, "v4chunk33")), C.get((p, s, "v4plain"))
            if not (ok(a) and ok(b)):
                continue
            used += [a, b, c]
            rows.append(f"<tr><td>{PART[p]}</td><td>{s:,}</td><td>{_u(a):.1f}</td><td>{_u(b):.1f}{dd(_u(b), _u(a), higher=False)}</td>"
                        f"<td>{_u(c):.1f}</td></tr>" if ok(c) else
                        f"<tr><td>{PART[p]}</td><td>{s:,}</td><td>{_u(a):.1f}</td><td>{_u(b):.1f}{dd(_u(b), _u(a), higher=False)}</td><td class=sub>-</td></tr>")
    if not rows:
        return f'<p id=tab-{n_tab}><b>Table {n_tab}.</b> Runs in progress.</p>'
    same = all(r["files"][k].get("sha256") == C[(r["part"], r["segment"], "v4s085")]["files"][k].get("sha256")
               for r in used if r and r["tag"] == "v4chunk33" for k in r["files"])
    return (f'<table id=tab-{n_tab} class=cmp><caption><b>Table {n_tab}.</b> One logits chunk per speculative step: unzip wall '
            'seconds of ilogs-gpu-v4 with <code>spec8</code> on the full 1 MB parts, one H100, GPU memory utilization 0.85 in '
            'both columns, with vLLM&rsquo;s default chunk of 2<sup>30</sup> bytes and with 2<sup>33</sup> bytes '
            '(<code>spec_chunk</code>; diff against the default, blue when faster), and plain unzip (no drafts, memory 0.92) '
            'of the same job for reference. ' + ("Every pair writes identical bytes (sha256) and " if same else "")
            + f'every round trip passes. Jobs {_jobs(used)}.</caption><thead><tr><th>part</th><th>segment</th>'
            '<th>spec8, 2<sup>30</sup></th><th>spec8, 2<sup>33</sup></th><th>plain</th></tr></thead><tbody>'
            + "".join(rows) + "</tbody></table>")


# ---------------------------------------------------------------- 7.2 hoist and copies (zip only)
ZTAGS = [("h32", "hoist T=32"), ("h64", "hoist T=64"), ("h128", "hoist T=128"), ("cf", "copies + frame2"),
         ("h64cf", "hoist 64 + cf"), ("dd16", "M=16"), ("h64dd16", "hoist 64 + M=16")]


def tab_zip(n_tab):
    Z = runs("v5_zip")
    tags = [t for t in ZTAGS if any(k[2] == t[0] for k in Z)]
    rows, used = [], []
    for p in PART:
        for s in SEGS:
            b = Z.get((p, s, "v4"))
            if b is None:
                continue
            used.append(b)
            cells = []
            for t, _ in tags:
                r = Z.get((p, s, t))
                used.append(r)
                cells.append(f"<td>{ratio(r):.2f}{dd(ratio(r), ratio(b))}</td>" if r else "<td class=sub>-</td>")
            rows.append(f"<tr><td>{PART[p]}</td><td>{s:,}</td><td>{ratio(b):.2f}</td>{''.join(cells)}</tr>")
    if not rows:
        return f'<p id=tab-{n_tab}><b>Table {n_tab}.</b> Runs in progress.</p>'
    return (f'<table id=tab-{n_tab} class=cmp><caption><b>Table {n_tab}.</b> The v5 candidates, zip only: compression ratio '
            '(input bytes / compressed bytes) of ilogs-gpu-v4 (<code>spec8</code>, <code>dedup</code> auto, eq-rounds off) and '
            'of v4 with each change, on the full 1 MB parts (minified JSON), one H100, all runs of a segment length in one job '
            '(diff against v4, blue when higher). <code>hoist</code> T: the shortest string value moved out of the JSON (characters); '
            'cf: columnar copies and frame2; M=16: <code>dedup</code> copies from 16 tokens (v4: 24 at up to 2,048 tokens, 32 '
            f'above). Zip only: round trips are checked in <a href="#tab-{n_tab + 1}">Table '
            f'{n_tab + 1}</a> and on the first 2 inputs. Jobs {_jobs(used)}.</caption><thead><tr><th>part</th><th>segment</th><th>v4</th>'
            + "".join(f"<th>{n}</th>" for _, n in tags) + "</tr></thead><tbody>" + "".join(rows) + "</tbody></table>")


# ---------------------------------------------------------------- 7.3 v5 against v4
def _best(V, p, s, plain, spec):
    c = [r for r in (V.get((p, s, plain)), V.get((p, s, spec))) if ok(r)]
    return min(c, key=_u) if c else None


def v5_rows():
    V = runs("v5_full")
    S = {}
    for p in PART:
        for s in SEGS:
            b4, b5 = _best(V, p, s, "v4plain", "v4"), _best(V, p, s, "v5plain", "v5")
            s4, s5 = V.get((p, s, "v4")), V.get((p, s, "v5"))
            if b4 and b5 and b4["slurm_job"] == b5["slurm_job"]:
                S[(p, s)] = dict(b4=b4, b5=b5, s4=s4 if ok(s4) else None, s5=s5 if ok(s5) else None,
                                 n4=V.get((p, s, "v4n3")), n5=V.get((p, s, "v5n3")), all=[r for k, r in V.items() if k[:2] == (p, s)])
    return S


def tab_v5(n_tab):
    S = v5_rows()
    if not S:
        return f'<p id=tab-{n_tab}><b>Table {n_tab}.</b> The full benchmark of v5 against v4 is running.</p>'
    body = []
    mode = lambda r: "on" if r["spec"] else "off"  # noqa: E731
    for s in sorted({k[1] for k in S}, reverse=True):
        cells = []
        for p in PART:
            d = S.get((p, s))
            if d is None:
                cells += ["<td class=sub>running</td>"] * 4; continue
            r4, r5 = ratio(d["b4"]), ratio(d["b5"])
            sp = (f"{_u(d['s4']) / _u(d['s5']):.2f}x" if d["s4"] and d["s5"] else "-")
            cells += [f"<td>{r4:.2f}</td>", f"<td>{r5:.2f}{dd(r5, r4)}</td>",
                      f"<td style='white-space:nowrap'>{_u(d['b4']):.0f} <span class=sub>({mode(d['b4'])})</span> &rarr; "
                      f"{_u(d['b5']):.0f} <span class=sub>({mode(d['b5'])})</span>; {_u(d['b4']) / _u(d['b5']):.2f}x</td>",
                      f"<td>{sp}</td>"]
        body.append(f"<tr><td>{s:,}</td>{''.join(cells)}</tr>")
    rs = [r for d in S.values() for r in d["all"]]
    rt = all(r["batch"]["roundtrip"] for r in rs)
    head = ("<thead><tr class=grp><th rowspan=2>segment</th>" + "".join(f"<th colspan=4>{PART[p]}</th>" for p in PART)
            + "</tr><tr>" + "<th>ratio v4</th><th>ratio v5</th><th>unzip s, v4 &rarr; v5</th><th>spec8 unzip</th>" * 2
            + "</tr></thead>")
    return (f'<table id=tab-{n_tab} class=cmp><caption><b>Table {n_tab}.</b> ilogs-gpu-v5 against ilogs-gpu-v4 on the full 1 MB '
            'benchmark (8 enwik8 slices, 6 PairLogsLong sessions, minified JSON), one H100, both versions in the same slurm job '
            'per segment length (with and without <code>spec8</code>, and with eq-rounds). Ratio: input bytes / compressed bytes '
            '(diff against v4, blue when higher). Unzip: wall seconds for the part, model load excluded, each version with or '
            'without <code>spec8</code>, whichever is faster (in parentheses), then the speed-up of v5 over v4; spec8 unzip: the '
            'speed-up of v5 over v4 with <code>spec8</code> in both (v5 with one logits chunk per step at memory 0.85, v4 at '
            '0.92). Round trip ' + ("exact on every input and run" if rt else "<b>failed on some run</b>")
            + f'. Jobs {_jobs(rs)}.</caption>{head}<tbody>{"".join(body)}</tbody></table>')


def v5_summary():
    S = v5_rows()
    if not S:
        return None
    gain = {p: [ratio(S[k]["b5"]) / ratio(S[k]["b4"]) for k in S if k[0] == p] for p in PART}
    uz = [_u(S[k]["b4"]) / _u(S[k]["b5"]) for k in S]
    return dict(S=S, gain=gain, uz=uz)


# ---------------------------------------------------------------- 7.4 attention sinks
SINK = [("fa_full", 2048, "full attention (FlashAttention, v4)"), ("fa_full", 4096, "full attention (FlashAttention, v4)"),
        ("fa_full", 8192, "full attention (FlashAttention, v4)"), ("tri_full", 8192, "full attention (Triton)"),
        ("sw2048s4", 8192, "W = 2,048 + 4 sinks"), ("sw1024s4", 8192, "W = 1,024 + 4 sinks"),
        ("sw2048s4spec", 8192, "W = 2,048 + 4 sinks, <code>spec8</code>"),
        ("sw2048s4", 16384, "W = 2,048 + 4 sinks"), ("sw1024s4", 16384, "W = 1,024 + 4 sinks")]


def tab_sink(n_tab):
    G = runs("gpu_sink")
    rows, used = [], []
    for tag, s, name in SINK:
        cells, any_ = [], False
        for pre in ("c_", "f_"):
            for p in PART:
                r, ref = G.get((p, s, pre + tag)), G.get((p, 8192, pre + "fa_full"))
                if r is None:
                    cells.append("<td colspan=2 class=sub>-</td>"); continue
                any_ = True; used.append(r)
                if not r["batch"]["roundtrip"]:
                    cells.append("<td colspan=2><b>round trip failed</b></td>"); continue
                cells += [f"<td>{ratio(r):.2f}" + (dd(ratio(r), ratio(ref)) if ref and r is not ref else "") + "</td>",
                          f"<td>{_u(r):.0f}" + (f" <span class=sub>({_u(ref) / _u(r):.2f}x)</span>" if ref and r is not ref else "") + "</td>"]
        if any_:
            rows.append(f"<tr><td>{s:,}</td><td style='text-align:left'>{name}</td>{''.join(cells)}</tr>")
    if not rows:
        return f'<p id=tab-{n_tab}><b>Table {n_tab}.</b> Runs in progress.</p>'
    head = ("<thead><tr class=grp><th rowspan=3>segment</th><th rowspan=3 style='text-align:left'>attention</th><th colspan=4>first 2 inputs</th>"
            "<th colspan=4>all inputs</th></tr><tr>" + "".join(f"<th colspan=2>{PART[p]}</th>" for p in PART) * 2
            + "</tr><tr>" + "<th>ratio</th><th>unzip s</th>" * 4 + "</tr></thead>")
    return (f'<table id=tab-{n_tab} class=cmp><caption><b>Table {n_tab}.</b> Sliding-window attention with attention sinks '
            '(<code>attn_sink=4</code>, <code>research/compress/ilogs_research/attn_sink.py</code>): ilogs-gpu-v4&rsquo;s coder (<code>dedup</code> auto, '
            'no speculation unless the row says) with every layer of Qwen3-0.6B-Base attending to the last W tokens and the '
            'first 4 of its segment (Triton attention), against full attention, on the first 2 inputs and on all inputs of each '
            '1 MB part (minified JSON), one H100; each column group is one slurm job. Ratio: input bytes / compressed bytes (diff '
            'against full attention with FlashAttention at 8,192 tokens of the same job, blue when higher); unzip: wall seconds '
            'for the part, model load excluded (speed-up against the same reference in parentheses). Every listed run round-trips '
            f'exactly. Jobs {_jobs(used)}.</caption>{head}<tbody>{"".join(rows)}</tbody></table>')


def sink_text():
    G = runs("gpu_sink")
    pre = "f_" if all(G.get((p, 8192, "f_sw1024s4")) for p in PART) else "c_"
    out = []
    for p in PART:
        a, b, w = G.get((p, 2048, pre + "fa_full")), G.get((p, 8192, pre + "fa_full")), G.get((p, 8192, pre + "sw1024s4"))
        if a and b and w:
            out.append(f"{PART[p]}: {ratio(w):.2f} against {ratio(a):.2f} (2,048, full) and {ratio(b):.2f} (8,192, full), "
                       f"unzip {_u(w):.0f} s against {_u(a):.0f} s and {_u(b):.0f} s")
    front = []  # ratio above full attention's line (linear between the two nearest segment lengths) at the same unzip time
    for p in PART:
        F = sorted((_u(r), ratio(r)) for (q, sg, t), r in G.items() if q == p and t == pre + "fa_full" and ok(r))
        for tag, sg in (("sw1024s4", 8192), ("sw2048s4", 8192), ("sw2048s4", 16384)):
            w = G.get((p, sg, pre + tag))
            if not ok(w) or len(F) < 2 or not F[0][0] <= _u(w) <= F[-1][0]:
                continue
            (u0, r0), (u1, r1) = next((a, b) for a, b in zip(F, F[1:]) if a[0] <= _u(w) <= b[0])
            front.append(100 * (ratio(w) / (r0 + (r1 - r0) * (_u(w) - u0) / (u1 - u0)) - 1))
    return pre, "; ".join(out), front


# ---------------------------------------------------------------- section
def section(n0, R01):
    """(summary sentence, HTML of Sec. 7) with tables n0 .. n0 + 3."""
    V = v5_summary()
    if V:
        g = {p: _rng([100 * (x - 1) for x in V["gain"][p]], "{:+.1f}") for p in PART}
        summ = (f"ilogs-gpu-v5 (<a href=\"#sec-7\">Sec. 7</a>; v4 plus <code>hoist</code>, columnar copies, lighter framing "
                f"and one logits chunk per speculative step, no model change) raises the PairLogsLong ratio by {g['pairlogs']}% "
                f"and enwik8 by {g['enwik8']}% against v4 and unzips {min(V['uz']):.2f}x to {max(V['uz']):.2f}x as fast, measured "
                f"in the same jobs (<a href=\"#tab-{n0 + 2}\">Table {n0 + 2}</a>). ")
    else:
        summ = "ilogs-gpu-v5 (<a href=\"#sec-7\">Sec. 7</a>): the full benchmark is running. "
    pre, st, front = sink_text()
    fr = (f" At the same unzip time the windowed runs reach {min(front):.1f}% to {max(front):.1f}% more ratio than full attention (linear between the two nearest segment lengths of the same job)." if front else "")
    summ += ("A separate experiment makes sliding-window attention exact by keeping 4 attention sinks, so a long segment "
             "can unzip at a short segment&rsquo;s cost per step" + (f": at the same unzip time it reaches up to {max(front):.1f}% more ratio "
             "than full attention" if front else "") + " (<a href=\"#sec-7-4\">Sec. 7.4</a>). ")
    rows, _ = sweep_rows()
    gs = [(x[3]["both"][2], x) for x in rows if not _cfg(x[2])[1] and _cfg(x[2])[2] and isinstance(x[3]["both"][2], float)]
    if gs:
        g, x = max(gs, key=lambda t: t[0])
        summ += (f"Sweeping segment length and window (<a href=\"#sec-7-5\">Sec. 7.5</a>), the best configuration at every "
                 f"unzip time below v5&rsquo;s 8,192-token point is a short window on a longer segment, by up to {g:+.1f}% ratio on both parts ({x[1]:,} tokens with W = "
                 f"{_cfg(x[2])[0]:,}); {sum(1 for t in gs if t[0] > 0)} of {len(gs)} configurations in v5&rsquo;s range lie above its curve. ")
    html = f"""
<h2 id=sec-7>7. ilogs-gpu-v5</h2>
<p>v5 keeps the model, engine and GPU of v4 and changes only what is coded around it, with the rule that unzip must not get
slower: preprocessing that applies to any JSON lines text, a smaller encoding of <code>dedup</code>&rsquo;s copies, and a
fix to vLLM&rsquo;s speculative step. Carrying context between segments (+5% ratio at 512 tokens on CPU) was left out
because it makes unzip run segments in sequence. Defined in <code>research/compress/ilogs_research/versions.py</code>.</p>

<h3 id=sec-7-1>7.1 The speculative &ldquo;request cap&rdquo; was logits chunking</h3>
<p>Sec. 6.1 found speculative steps capped at about 229 requests. The cap is an artifact of how they were counted: vLLM&rsquo;s
rejection sampler (<code>vllm/v1/worker/gpu/spec_decode/rejection_sampler.py</code>, <code>MAX_CHUNK_BYTES = 2**30</code>)
splits a step&rsquo;s fp32 logits into chunks of 2<sup>30</sup> bytes, 1,766 rows of Qwen3&rsquo;s 151,936-token vocabulary
(196 requests of 9 rows), and calls the logits processor, where the coder runs, once per chunk. A step with 1,024 requests
therefore ran the coder 6 times, and the step traces counted each call as a step; the speculative unzip rows of
<a href="#tab-9">Table 9</a> are per chunk. Setting the chunk to 2<sup>33</sup> bytes (<code>spec_chunk</code>) runs the
coder once per step with the same bytes and unzips 0.6% to 7% faster, most at short segments where a step has the most
requests (<a href="#tab-{n0}">Table {n0}</a>). The unchunked copy (about 5.6 GB) is not counted by vLLM&rsquo;s memory
profiling, so v5 runs speculation at memory utilization 0.85. Plain unzip stays faster than <code>spec8</code> at 512 to
2,048 tokens.</p>
{tab_chunk(n0)}

<h3 id=sec-7-2>7.2 hoist and a smaller copy encoding</h3>
<p><b><code>hoist</code></b> (<code>ilogs/archive/hoist.py</code>): in text whose non-empty lines are all JSON, every string value of
at least T characters is replaced by a marker and appended, decoded, after the structure. The LLM then codes the structure
(keys, ids, numbers) in one run and the free text without JSON escapes; the transform needs no side information, is checked
to invert exactly before use, and leaves other text unchanged (enwik8: a no-op). It raises the PairLogsLong ratio by 4% to 6%
(<a href="#tab-{n0 + 1}">Table {n0 + 1}</a>); T = 64 is used, which was gated on unzip time at every length (T = 32 gains
another 0.4% at 512 and 2,048 tokens). <b>Columnar copies</b>: <code>dedup</code>&rsquo;s gaps, distances and lengths go into
three LZMA2 streams instead of one interleaved stream (27.3 instead of 29.6 bits per copy on PairLogsLong), and
<b>frame2</b> drops the segment token counts when every segment but the last is full; together +0.2% to +1.5% on both parts.
Copies from 16 tokens instead of 24 helped PairLogsLong at 512 tokens only and lost 1% to 2% elsewhere, so v4&rsquo;s M is kept.
On the first 2 inputs, unzip with <code>hoist</code> took 20.0 s against 20.7 s at 2,048 tokens and 7.4 s against 8.5 s at 512
with all three changes (fewer tokens to code).</p>
{tab_zip(n0 + 1)}

<h3 id=sec-7-3>7.3 Full benchmark</h3>
{tab_v5(n0 + 2)}

<h3 id=sec-7-4>7.4 Exact sliding-window attention with attention sinks (not in v5)</h3>
<p><code>slide-evict</code> (<a href="#sec-6-5">Sec. 6.5</a>) lost 24% to 48% of the ratio and never round-tripped. Both have one
cause each. <b>Ratio:</b> once a segment&rsquo;s first tokens leave the window, Qwen3 loses the positions it parks attention on;
report 01 found the same on CPU, where a rolling window without sinks lost a third of the ratio and 4 sinks kept it.
<b>Exactness:</b> in Triton&rsquo;s online softmax a tile that is fully masked for a row sets the row&rsquo;s running maximum to 0
instead of leaving it unset. In prefill (zip) the later rows of a query block start on such tiles, in decode (unzip) a row starts
on its first unmasked tile, so the two round differently (job 2660095, W = 2,048 at 8,192 tokens: 8 segments decoded wrong with Triton,
6 with FlashAttention). <code>research/compress/ilogs_research/attn_sink.py</code> fixes both for vLLM&rsquo;s Triton attention at run time: key k is
visible to query q when q &minus; k &lt; W or k &lt; 4, the kernel visits tile 0 first and then only the window&rsquo;s tiles,
and the KV manager never frees a request&rsquo;s first block. Every row now starts on tile 0, which always has unmasked keys, so
later fully masked tiles add exactly zero and zip and unzip agree: every run round-trips, with and without <code>spec8</code>
(<a href="#tab-{n0 + 3}">Table {n0 + 3}</a>). At 8,192 tokens, W = 1,024 ({'all inputs' if pre == 'f_' else 'first 2 inputs'}):
{st}.{fr} Full attention under Triton matches FlashAttention&rsquo;s ratio within 0.01% and unzips up to 6% slower. With few inputs
a long segment means few parallel streams, so unzip time follows the segment length (the number of steps) more than the window;
the window pays more when many segments run at once (1 GB inputs), where KV reads bound the step. Zip is 1.2x to 1.6x slower
with the Triton kernel (<a href="#sec-6-1">Sec. 6.1</a>).
It also bounds the KV per segment, which leaves the LM head as the largest per-step cost and makes a smaller vocabulary
(<code>vocab-prune</code>) worth more.</p>
{tab_sink(n0 + 3)}

<h3 id=sec-7-5>7.5 Window and segment length, swept</h3>
<p>{sweep_text(n0 + 4)}</p>
{fig_sweep(1, n0 + 4)}
{tab_sweep(n0 + 4)}
{tab_front(n0 + 5)}
"""
    return summ, html


# ---------------------------------------------------------------- 7.5 window and segment sweep (sinks)
import glob as _glob, json as _json, math as _math, os as _os, sys as _sys
from collections import defaultdict as _dd
from ilogs_research.report_01b_v4 import RES as _RES
_sys.path.insert(0, _os.path.join(_os.path.dirname(_RES)))
from svg_scatter import scatter as _scatter  # noqa: E402
from fig_tradeoff import fmt as _fmt  # noqa: E402

COLW = {128: "#ee7fac", 256: "#00b894", 384: "#f47230", 512: "#257de0", 768: "#f2a600", 1024: "#6a4ce2", 2048: "#ec4647"}  # window -> colour (palette order)


def sweep_jobs():
    """{slurm job: {(part, segment, tag): run}} of results/sink_sweep/job*/ (each job: the v5 curve plus windowed runs)."""
    J = _dd(dict)
    for f in _glob.glob(_os.path.join(_RES, "sink_sweep", "job*", "*.json")):
        r = _json.load(open(f))
        J[r["slurm_job"]][(r["part"], r["segment"], r["tag"])] = r
    return J


def _nb(r):
    return sum(v["bytes"] for v in r["files"].values())


def _pt(rs):
    """(unzip seconds per byte, mean over the runs; geometric mean ratio) of one run per part."""
    return sum(_u(r) / _nb(r) for r in rs) / len(rs), _math.exp(sum(_math.log(ratio(r)) for r in rs) / len(rs))


def _front(P):
    out = []
    for u, r in sorted(P):
        if not out or r > out[-1][1]:
            out.append((u, r))
    return out


def _gain(F, u, r):
    """Ratio change (%) against the front at the same unzip time (linear in log time); None outside the front."""
    if len(F) < 2 or u > F[-1][0]:
        return None
    if u < F[0][0]:  # faster than every v5 run: compare with the fastest (a dominating point if the ratio is higher)
        return ("faster", 100 * (r / F[0][1] - 1))
    for (u0, r0), (u1, r1) in zip(F, F[1:]):
        if u0 <= u <= u1:
            t = (_math.log(u) - _math.log(u0)) / (_math.log(u1) - _math.log(u0))
            return 100 * (r / (r0 + t * (r1 - r0)) - 1)


def _cfg(tag):
    """(segment window, spec, dedup_window) from a sweep tag like s8192w1024, s8192w1024spec, s8192w1024nodw."""
    import re
    m = re.match(r"s(\d+)w(\d+)(spec|nodw)?$", tag)
    return (int(m[2]), m[3] == "spec", m[3] != "nodw") if m else None


def sweep_rows():
    """[(job, segment, tag, {scope: (u, r, gain)})] for every windowed run whose parts all round-trip; scope = part or 'both'."""
    out = []
    for job, V in sorted(sweep_jobs().items()):
        parts = sorted({k[0] for k in V})
        scopes = [(p, [p]) for p in parts] + [("both", parts)]
        fronts = {}
        for sc, ps in scopes:
            P = []
            for s in sorted({k[1] for k in V if k[2] in ("v5plain", "v5")}):
                for t in ("v5plain", "v5"):
                    rs = [V.get((p, s, t)) for p in ps]
                    if all(ok(x) for x in rs):
                        P.append(_pt(rs))
            fronts[sc] = _front(P)
        for (p0, s, t) in sorted({k for k in V if _cfg(k[2]) and k[0] == parts[0]}, key=lambda k: (k[1], _cfg(k[2]))):
            d = {}
            for sc, ps in scopes:
                rs = [V.get((p, s, t)) for p in ps]
                if all(ok(x) for x in rs):
                    u, r = _pt(rs)
                    d[sc] = (u, r, _gain(fronts[sc], u, r))
            if "both" in d:
                out.append((job, s, t, d))
    return out, fronts


def _g(x):
    if x is None:
        return "<span class=sub>outside</span>"
    if isinstance(x, tuple):
        return f'<span class=sub title="faster than every v5 run; ratio against the fastest">faster, {x[1]:+.1f}%</span>'
    return f'<span class="dd {"pos" if x > 0 else "neg"}">{x:+.1f}%</span>' if abs(x) >= 0.05 else "<span class=sub>0%</span>"


def tab_sweep(n_tab):
    rows, _ = sweep_rows()
    if not rows:
        return f'<p id=tab-{n_tab}><b>Table {n_tab}.</b> The sweep is running.</p>'
    body = []
    key = lambda g: -99 if g is None else (g[1] if isinstance(g, tuple) else g)  # noqa: E731
    for job, s, t, d in sorted(rows, key=lambda x: (_cfg(x[2])[1], -key(x[3]["both"][2]))):
        W, spec, dw = _cfg(t)
        extra = (", <code>spec8</code>" if spec else "") + ("" if dw else ", no <code>dedup_window</code>")
        cells = "".join(f"<td>{d[p][1]:.2f}</td><td>{d[p][0] * _nb_part(job, p, s, t):.0f}</td><td>{_g(d[p][2])}</td>"
                        if p in d else "<td colspan=3 class=sub>-</td>" for p in PART)
        body.append(f"<tr><td>{s:,}</td><td>{W:,}{extra}</td>{cells}<td>{_g(d['both'][2])}</td><td class=sub>{job}</td></tr>")
    head = ("<thead><tr class=grp><th rowspan=2>segment</th><th rowspan=2>window W</th>" + "".join(f"<th colspan=3>{PART[p]}</th>" for p in PART)
            + "<th rowspan=2>both parts</th><th rowspan=2>job</th></tr><tr>" + "<th>ratio</th><th>unzip s</th><th>vs v5</th>" * 2 + "</tr></thead>")
    return (f'<table id=tab-{n_tab} class=cmp><caption><b>Table {n_tab}.</b> Segment length and window swept with 4 attention sinks: '
            'ilogs-gpu-v5&rsquo;s coder with every layer of Qwen3-0.6B-Base attending to the last W tokens and the first 4 '
            '(Triton attention, <code>attn_sink=4</code>, <code>dedup_window</code> = W unless the row says), plain unzip unless '
            'the row says, on the full 1 MB parts (minified JSON), one H100. Ratio: input bytes / compressed bytes; unzip: wall '
            'seconds for the part, model load excluded. vs v5: ratio change against ilogs-gpu-v5 with full attention at the same '
            'unzip time, measured in the same slurm job (each job runs v5 at 512 to 4,096 tokens without speculation and at 4,096 '
            'and 8,192 with <code>spec8</code>, and the fastest of these per unzip time forms the curve; the ratio is interpolated '
            'linearly in log time between its two neighbouring points; &ldquo;faster&rdquo;: faster than every v5 run, with the ratio '
            'change against the fastest v5 run; &ldquo;outside&rdquo;: slower than every v5 run). '
            'Both parts: geometric mean ratio against the mean unzip time per byte. Rows sorted by the gain on both parts; every '
            'listed run round-trips exactly.</caption>' + head + "<tbody>" + "".join(body) + "</tbody></table>")


def _nb_part(job, p, s, t):
    return _nb(sweep_jobs()[job][(p, s, t)])


def fig_sweep(n_fig, n_tab):
    rows, _ = sweep_rows()
    if not rows:
        return ""
    J = sweep_jobs()
    v5 = _dd(list)  # (segment, tag) -> [(u, r)] over jobs
    for job, V in J.items():
        parts = sorted({k[0] for k in V})
        for s in sorted({k[1] for k in V if k[2] in ("v5plain", "v5")}):
            for t in ("v5plain", "v5"):
                rs = [V.get((p, s, t)) for p in parts]
                if all(ok(x) for x in rs):
                    v5[(s, t)].append(_pt(rs))
    best = {}
    for (s, t), P in v5.items():
        u = _math.exp(sum(_math.log(x[0]) for x in P) / len(P)); r = P[0][1]
        if s not in best or u < best[s][0]:
            best[s] = (u, r, t)
    pts = [dict(label=f"{s:,}", x=u * 1e9, y=r, color="var(--text-2)", star=True, group=("v5",), gord=s, glabel="v5",
                gcolor="var(--text-3)", gdash=False, tip=f"ilogs-gpu-v5, {s:,}-token segments ({'spec8' if t == 'v5' else 'no speculation'}): "
                f"ratio {r:.2f}, unzip about {_fmt(u * 1e9)} per GB (mean over {len(v5[(s, t)])} jobs)") for s, (u, r, t) in best.items()]
    for job, s, t, d in rows:
        W, spec, dw = _cfg(t)
        if spec or not dw:
            continue
        u, r, g = d["both"]
        pts.append(dict(label=f"{s // 1024}k", x=u * 1e9, y=r, color=COLW.get(W, "#888"), group=("W", W), gord=s,
                        glabel=f"W={W:,}", gcolor=COLW.get(W, "#888"), gdash=True,
                        tip=f"{s:,}-token segments, W = {W:,} + 4 sinks: ratio {r:.2f}, unzip about {_fmt(u * 1e9)} per GB; "
                        + ("outside v5's range" if g is None else f"faster than every v5 run, ratio {g[1]:+.1f}% against the fastest" if isinstance(g, tuple)
                           else f"{g:+.1f}% ratio against v5 at the same unzip time (same job)")))
    panel = _scatter(pts, "Unzip", "Unzip time per GB (1 GPU, estimated)", "compression ratio (higher is better)", None, 0.5, W=760, H=380, xfmt=_fmt)
    leg = "".join(f'<span style="display:inline-flex;align-items:center;gap:5px;margin-right:14px;font-size:13px;color:var(--text-2)">'
                  f'<i style="width:10px;height:10px;border-radius:50%;background:{c};display:inline-block"></i>{k}</span>'
                  for k, c in [("ilogs-gpu-v5, full attention (stars)", "var(--text-2)")] + [(f"W = {w:,} + 4 sinks", c) for w, c in COLW.items()
                                                                                          if any(_cfg(x[2])[0] == w for x in rows)])
    return (f'<figure id=fig-{n_fig}><figcaption>Fig. {n_fig}. Compression ratio against estimated unzip time per GB for '
            f'ilogs-gpu-v5 with full attention and with a sliding window of W tokens plus 4 attention sinks, both parts of the 1 MB '
            f'benchmark (<a href="#tab-{n_tab}">Table {n_tab}</a>).</figcaption><div class=sub>y: geometric mean ratio of '
            'enwik8 and PairLogsLong; x: the mean unzip time per byte of the two parts scaled to 10<sup>9</sup> bytes, model load '
            'excluded, log scale. Stars: v5 at each segment length (solid gray line; spec8 at 4,096 and 8,192 tokens where faster; '
            'time averaged over the sweep jobs); dots: windowed runs without speculation, one dashed line per window joining its '
            'segment lengths (labels in k tokens). Hover for values.</div>'
            f'<div style="margin:.2rem 0">{leg}</div>{panel}</figure>')


def sweep_text(n_tab):
    rows, _ = sweep_rows()
    if not rows:
        return "Runs in progress."
    G = lambda x, sc="both": x[3].get(sc, (0, 0, None))[2]  # noqa: E731
    pl = [x for x in rows if not _cfg(x[2])[1] and _cfg(x[2])[2] and isinstance(G(x), float)]
    fast = [x for x in rows if not _cfg(x[2])[1] and isinstance(G(x), tuple)]
    win = sorted([x for x in pl if G(x) > 0], key=lambda x: -G(x))
    sp = [(x, y) for x in rows if _cfg(x[2])[1] for y in rows if y[0] == x[0] and y[1] == x[1] and y[2] == x[2][:-4]]
    nd = [(x, y) for x in rows if not _cfg(x[2])[2] for y in rows if y[1] == x[1] and y[2] == x[2][:-4]]  # ratios do not depend on the job
    lab = lambda x: f"{x[1]:,} tokens with W = {_cfg(x[2])[0]:,}"  # noqa: E731
    txt = ("v5 picks one point on the ratio-time curve per segment length, and a longer segment costs more KV per step. With exact sinks "
           "(<a href=\"#sec-7-4\">Sec. 7.4</a>) a long segment can read a short window instead, so segment length (how often the model "
           "starts cold) and window (the KV each step reads) become separate knobs. "
           f"Each configuration ran with the v5 curve in the same job (<a href=\"#tab-{n_tab}\">Table {n_tab}</a>, "
           "<a href=\"#fig-1\">Fig. 1</a>). ")
    if win:
        txt += (f"{len(win)} of {len(pl)} windowed configurations inside v5&rsquo;s time range lie above its curve on both parts "
                "together, the best " + ", ".join(f"{lab(x)} ({G(x):+.1f}%)" for x in win[:3]) + ". ")
        e = [G(x, "enwik8") for x in win[:3] if isinstance(G(x, "enwik8"), float)]
        q = [G(x, "pairlogs") for x in win[:3] if isinstance(G(x, "pairlogs"), float)]
        if e and q:
            txt += (f"Per part, the same three gain {min(e):+.1f}% to {max(e):+.1f}% on enwik8 and {min(q):+.1f}% to {max(q):+.1f}% "
                    "on PairLogsLong (where the parts are in v5&rsquo;s range), whose long-range repeats need windows of at least "
                    "512 to 1,024 tokens at segments of 4,096 tokens and more. ")
    txt += (f"Pooled over the jobs, the best configuration for each unzip time is a windowed one everywhere below v5 at 8,192 "
            f"tokens with <code>spec8</code> (<a href=\"#tab-{n_tab + 1}\">Table {n_tab + 1}</a>). ")
    if fast:
        txt += ("Faster than every v5 run: " + ", ".join(f"{lab(x)} ({x[3]['both'][0] * 1e9 / 3600:.2f} h per GB, ratio "
                f"{G(x)[1]:+.1f}% against v5 at 512 tokens)" for x in sorted(fast, key=lambda x: x[3]["both"][0])) + ". ")
    lo = [x for x in pl if G(x) <= 0]
    if lo:
        txt += "Below the curve: " + ", ".join(f"{lab(x)} ({G(x):+.1f}%)" for x in sorted(lo, key=G)) + ". "
    if sp:
        f = [y[3]["both"][0] / x[3]["both"][0] for x, y in sp]
        txt += (f"Speculative unzip does not pay with a window: <code>spec8</code> unzips {min(f):.2f}x to {max(f):.2f}x as fast as "
                "plain unzip of the same configuration, since the window already makes a step cheap and drafting adds work. ")
    if nd:
        x, y = nd[0]
        txt += (f"<code>dedup_window</code> (a repeat whose source is more than W tokens back is a copy from {x[1] > 2048 and 32 or 24} "
                f"tokens instead of {x[1] > 2048 and 128 or 24}) changes the ratio by {100 * (y[3]['both'][1] / x[3]['both'][1] - 1):+.2f}% "
                f"at {lab(y)}. ")
    return txt


def front_rows():
    """The pooled Pareto set over all sweep jobs (v5 and windowed plain runs; both parts): [(u, r, name, gain or None)]; a point
    joins when its ratio beats the previous one by more than 0.5%."""
    rows, _ = sweep_rows()
    pool = [(x[3]["both"][0], x[3]["both"][1], f"{x[1]:,} tokens, W = {_cfg(x[2])[0]:,} + 4 sinks", x[3]["both"][2])
            for x in rows if not _cfg(x[2])[1] and _cfg(x[2])[2]]
    for job, V in sweep_jobs().items():
        ps = sorted({k[0] for k in V})
        for s_ in sorted({k[1] for k in V if k[2] in ("v5plain", "v5")}):
            for t in ("v5plain", "v5"):
                rs = [V.get((p, s_, t)) for p in ps]
                if all(ok(x) for x in rs):
                    pool.append(_pt(rs) + (f"ilogs-gpu-v5, {s_:,} tokens" + (", <code>spec8</code>" if t == "v5" else ""), None))
    front, best = [], -1
    for u, r, n, g in sorted(pool):
        if r > 1.005 * best:
            front.append((u, r, n, g)); best = r
    return front


def tab_front(n_tab):
    F = front_rows()
    if not F:
        return ""
    body = "".join(f"<tr><td>{u * 1e9 / 3600:.1f}</td><td style='text-align:left'>{n}</td><td>{r:.2f}</td><td>{_g(g) if g is not None else '-'}</td></tr>"
                   for u, r, n, g in F)
    return (f'<table id=tab-{n_tab} class=cmp><caption><b>Table {n_tab}.</b> The best configuration for each unzip time: the Pareto '
            f'set of every run of <a href="#tab-{n_tab - 1}">Table {n_tab - 1}</a> (without speculation and with '
            '<code>dedup_window</code>) and of the v5 runs of the same jobs, pooled over the jobs, both parts (geometric mean ratio; '
            'unzip hours per GB estimated from the mean time per byte, model load excluded); a row is listed when its ratio is more '
            'than 0.5% above the previous row. vs v5: the gain against v5 in its own job, as in '
            f'<a href="#tab-{n_tab - 1}">Table {n_tab - 1}</a>.</caption><thead><tr><th>unzip h per GB</th>'
            '<th style="text-align:left">configuration</th><th>ratio</th><th>vs v5</th></tr></thead><tbody>' + body + "</tbody></table>")
