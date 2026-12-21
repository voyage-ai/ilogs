"""Sec. 6 of the history (Sec. H) of reports/01b_plan.html (ilogs-gpu-v4 and the v4 experiments), rendered by research/compress/ilogs_research/report_01b.py.

Reads data/benchmarks/results/{v3_trace/kernels, traffic_cuts, matchmix, v4_gate, v4_full, v4_kv, v4_slide, v4_slide_zip}.
Every function returns HTML; tables take their number as argument.
"""
import glob, json, os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "data", "benchmarks", "results")
KER = os.path.join(RES, "v3_trace", "kernels")
PART = {"enwik8": "enwik8", "pairlogs": "PairLogsLong"}
OURS = {"_hash", "_slot", "_draft", "_bit", "_normalize", "_accept", "_narrow", "_block_sums", "_partial", "_weights_of"}
CATS = ["fp8 linear", "LM head", "attention", "norm, quant, act", "coder kernels", "other"]


def dd(new, ref, nd=1, higher=True):
    """A diff cell in parentheses: blue when better."""
    x = 100 * (new / ref - 1)
    if abs(x) < 0.5 * 10 ** -nd:
        return ' <span class=sub>(0%)</span>'
    return f' <span class="dd {"pos" if (x > 0) == higher else "neg"}">({x:+.{nd}f}%)</span>'


def runs(exp):
    out = {}
    for f in glob.glob(os.path.join(RES, exp, "*.json")):
        r = json.load(open(f))
        out[(r["part"], r["segment"], r["tag"])] = r
    return out


def ratio(r):
    fs = r["files"].values()
    return sum(v["bytes"] for v in fs) / sum(v["zipped"] for v in fs)


def ok(r):
    return r is not None and r["batch"]["roundtrip"]


# ---------------------------------------------------------------- v3 profile
def kcat(n):
    if ("gemm" in n and "fp8" in n) or "scaled_mm" in n:
        return "fp8 linear"
    if n.startswith("matmul_kernel_persistent"):
        return "LM head"
    if "flash" in n.lower() or "attn" in n.lower() or "reshape_and_cache" in n or "unified_attention" in n:
        return "attention"
    if any(k in n for k in ("rms_norm", "fp8_quant", "act_and_mul", "rotary")) or n.startswith("triton_"):  # triton_: inductor fusions
        return "norm, quant, act"
    if n in OURS:
        return "coder kernels"
    return "other"


def kernel_rows():
    rows = []
    for phase, pat in (("zip", "{p}__seg{s}_min_v3plain_zip*_at10.json"), ("unzip", "{p}__seg{s}_spec8batch_min_v3eager_unzip*_at*.json")):
        for s in (512, 2048, 8192):
            for p in PART:
                fs = glob.glob(os.path.join(KER, pat.format(p=p, s=s)))
                if not fs:
                    continue
                f = max(fs, key=lambda x: int(x.rsplit("_at", 1)[1][:-5]))  # the latest window: long contexts at unzip
                d = json.load(open(f))
                c = dict.fromkeys(CATS, 0.0)
                for n, v in d["kernels"].items():
                    c[kcat(n)] += v["ms_per_step"]
                rows.append(dict(phase=phase, part=p, seg=s, at=d["at"], wall=d["wall_ms_per_step"], gpu=d["gpu_busy_ms_per_step"], cats=c))
    return rows


def tab_profile(n_tab):
    rows = kernel_rows()
    if not rows:
        return ""
    body = []
    for r in rows:
        tot = sum(r["cats"].values())
        body.append(f"<tr><td>{r['phase']}</td><td>{PART[r['part']]}</td><td>{r['seg']:,}</td><td>{r['at']:,}</td>"
                    f"<td>{r['wall']:.1f}</td><td>{r['gpu']:.1f}</td>" + "".join(f"<td>{100 * r['cats'][c] / tot:.0f}%</td>" for c in CATS) + "</tr>")
    return (f'<table id=tab-{n_tab} class=cmp><caption><b>Table {n_tab}.</b> Where a v3 step spends its GPU time: the '
            'share of kernel time per kind, from a PyTorch profiler window of 40 steps (<code>ILOGS_TRACE</code>, '
            '<code>ilogs/engine/step_trace.py</code>) on the full 1 MB parts, one H100. Zip: the 10th step (16,384 tokens per step). '
            'Unzip: speculative (<code>spec8</code>) with CUDA graphs off (<code>enforce_eager</code>; the profiler does not see '
            'kernels replayed from a graph), at the latest window of the run (step in column 4), when the segments still '
            'running are long. Wall and GPU: ms per step, wall clock and summed kernel time; for <code>spec8</code> unzip a &ldquo;step&rdquo; is one logits chunk of at most 1,766 rows, about a sixth of an engine step (<a href="#sec-7-1">Sec. 7.1</a>). LM head: the batch-invariant '
            'bf16 matmul; norm, quant, act: RMS norm, FP8 activation quantization, SiLU and rotary embedding, also when fused by '
            'torch.compile; other: copies, casts and reductions, most of them the coder&rsquo;s PyTorch work on the logits.'
            '</caption><thead><tr><th>phase</th><th>part</th><th>segment</th><th>step</th><th>wall</th><th>GPU</th>'
            + "".join(f"<th>{c}</th>" for c in CATS) + f'</tr></thead><tbody>{"".join(body)}</tbody></table>')


def timeline_stats():
    """Plain unzip of the full parts: per (part, segment) the peak requests per step and the share of time spent below
    half of that peak (the tail where few long segments run)."""
    out = {}
    for f in glob.glob(os.path.join(KER, "*__seg*_min_v3plain_unzip*_timeline.json")):
        b = json.load(open(f))
        a = np.array(b["blocks"] if isinstance(b, dict) else b, dtype=float)
        if len(a) < 4 or "first2" in f:
            continue
        p, s = os.path.basename(f).split("__")[0], int(os.path.basename(f).split("seg")[1].split("_")[0])
        dt = np.diff(np.concatenate([[0], a[:, 0]])); req = a[:, 1] / 16
        out[(p, s)] = dict(peak=req.max(), tail=dt[req < 0.5 * req.max()].sum() / dt.sum(), t=a[-1, 0])
    return out


# ---------------------------------------------------------------- traffic-cuts
def traffic_text():
    diffs = []
    for f in glob.glob(os.path.join(RES, "traffic_cuts", "*.json")):
        rows = json.load(open(f))["rows"]
        eq = {(r["segment"], r["spec"], r["n3"]): r for r in rows if r["cuts"] == "eq-rounds"}
        for r in rows:
            if r["cuts"] == "eq-traffic" and (r["segment"], r["spec"], r["n3"]) in eq:
                diffs.append(100 * (r["pred_s"] / eq[(r["segment"], r["spec"], r["n3"])]["pred_s"] - 1))
    if not diffs:
        return ""
    return (f"Simulated over both parts, every segment length and n3 from 0.1 to 1, cuts that equalize predicted time "
            f"(<code>eq-traffic</code>) change the predicted unzip time by {min(diffs):+.1f}% to {max(diffs):+.1f}% against "
            f"<code>eq-rounds</code> ({len(diffs)} settings; <code>data/benchmarks/traffic_cuts_sim.py</code>).")


# ---------------------------------------------------------------- dedup: full benchmark
def v4_rows():
    V = runs("v4_full")
    out = {}
    for (p, s, t) in V:
        if t != "v1":
            continue
        g = lambda tag: V.get((p, s, tag))  # noqa: E731
        v3s = [r for r in (g("v3"), g("v3plain")) if ok(r)]
        v4s = [r for r in (g("v4"), g("v4plain")) if ok(r)]
        if not v3s or not v4s:
            continue
        b3, b4 = min(v3s, key=lambda r: r["batch"]["unzip_s"]), min(v4s, key=lambda r: r["batch"]["unzip_s"])
        st = b4.get("dedup_stats") or {}
        out[(p, s)] = dict(v1=g("v1"), v3=b3, v4=b4, v4n3=g("v4n3"), v3n3=g("v3n3"),
                           kept=st.get("tokens_kept", b4["batch"]["tokens"]) / b4["batch"]["tokens"])
    return out


def tab_v4(n_tab):
    S = v4_rows()
    if not S:
        return f'<p id=tab-{n_tab}><b>Table {n_tab}.</b> The full benchmark of v4 against v1 and v3 is running.</p>'
    body = []
    for s in sorted({k[1] for k in S}, reverse=True):
        cells = []
        for p in PART:
            d = S.get((p, s))
            if d is None:
                cells += ["<td class=sub>running</td>"] * 5; continue
            r3, r4 = ratio(d["v3"]), ratio(d["v4"])
            u1, u3, u4 = d["v1"]["batch"]["unzip_s"], d["v3"]["batch"]["unzip_s"], d["v4"]["batch"]["unzip_s"]
            mode = lambda r: "on" if r["spec"] else "off"  # noqa: E731
            cells += [f"<td>{r3:.2f}</td>", f"<td>{r4:.2f}{dd(r4, r3)}</td>", f"<td>{100 * d['kept']:.0f}%</td>",
                      f"<td style='white-space:nowrap'>{d['v3']['batch']['zip_s']:.0f} &rarr; {d['v4']['batch']['zip_s']:.0f}</td>",
                      f"<td style='white-space:nowrap'>{u3:.0f} <span class=sub>({mode(d['v3'])})</span> &rarr; {u4:.0f} "
                      f"<span class=sub>({mode(d['v4'])})</span>; {u1 / u4:.2f}x v1</td>"]
        body.append(f"<tr><td>{s:,}</td>{''.join(cells)}</tr>")
    jobs = sorted({str(d["v4"]["slurm_job"]) for d in S.values()})
    rt = all(ok(d["v4"]) for d in S.values())
    head = ("<thead><tr class=grp><th rowspan=2>segment</th>" + "".join(f"<th colspan=5>{PART[p]}</th>" for p in PART)
            + "</tr><tr>" + "<th>ratio v3</th><th>ratio v4</th><th>tokens coded</th><th>zip s</th><th>unzip s, v3 &rarr; v4</th>" * 2
            + "</tr></thead>")
    return (f'<table id=tab-{n_tab} class=cmp><caption><b>Table {n_tab}.</b> ilogs-gpu-v4 (v3 plus <code>dedup</code>) on the '
            'full 1 MB benchmark (8 enwik8 slices, 6 PairLogsLong sessions, minified JSON), one H100, v1, v3 and v4 in the same '
            'slurm job per segment length. Ratio: input bytes / compressed bytes (higher is better; the diff in parentheses is '
            'against v3, blue when higher). Tokens coded: the share of tokens the LLM still codes after <code>dedup</code> '
            '(100% where an input keeps all tokens because <code>dedup</code> would remove less than 5%). Zip and unzip: wall '
            'seconds for the part, model load excluded; each version unzips with or without <code>spec8</code>, whichever is '
            'faster (in parentheses), and the speed-up against v1 of the same job follows. Round trip '
            + ("exact on every input" if rt else "<b>failed on some input</b>") + f'. Jobs {", ".join(jobs)}.</caption>{head}'
            f'<tbody>{"".join(body)}</tbody></table>')


def v4_summary():
    S = v4_rows()
    if not S:
        return None
    gain = {p: [ratio(S[k]["v4"]) / ratio(S[k]["v3"]) for k in S if k[0] == p] for p in PART}
    uz = {p: [S[k]["v3"]["batch"]["unzip_s"] / S[k]["v4"]["batch"]["unzip_s"] for k in S if k[0] == p] for p in PART}
    return dict(S=S, gain=gain, uz=uz)


# ---------------------------------------------------------------- match-mix (CPU simulation)
def tab_mm(n_tab):
    rows = []
    for p in PART:
        for s in (512, 2048, 8192):
            f3 = os.path.join(RES, "matchmix", f"ilogs_bits__{p}__{s}.json")
            fd = (glob.glob(os.path.join(RES, "matchmix", f"ilogs_bits_dd__{p}__{s}_dd24.json"))
                  or glob.glob(os.path.join(RES, "matchmix", f"ilogs_bits_dd__{p}__{s}.json")))
            if not os.path.exists(f3) or not fd:
                continue
            a, b = json.load(open(f3)), json.load(open(fd[0]))
            g = lambda d, G: d["llm_bits"] / next(c["mixed_bits"] for c in d["configs"] if c["G"] == G) - 1  # noqa: E731
            rows.append(f"<tr><td>{PART[p]}</td><td>{s:,}</td><td>{100 * g(a, 4):+.1f}%</td>"
                        + "".join(f"<td>{100 * g(b, G):+.1f}%</td>" for G in (2, 4, 8)) + "</tr>")
    if not rows:
        return ""
    return (f'<table id=tab-{n_tab} class=cmp><caption><b>Table {n_tab}.</b> <code>match-mix</code> simulated on CPU: the '
            'ratio gain from mixing a token match model into the LLM&rsquo;s distribution, from the per-token code lengths '
            'that zip wrote (<code>ILOGS_DUMP_BITS</code>; <code>data/benchmarks/matchmix_sim.py</code>). The match model '
            'follows a pointer into the residual tokens of earlier groups (G groups of segments per input, one barrier between '
            'groups) and of the segment itself, found by the last 8 tokens; the mixing weight per match-length bucket is the '
            'best in hindsight (an upper bound; zip could store such a table). Column 3: on v3&rsquo;s tokens; columns 4 to 6: on '
            'the tokens left after <code>dedup</code> (M = 24 at 512 and 2,048, 32 with near 128 at 8,192), the gain on top '
            'of <code>dedup</code>. Full 1 MB parts.</caption><thead><tr><th>part</th><th>segment</th><th>v3, G = 4</th>'
            f'<th>after dedup, G = 2</th><th>G = 4</th><th>G = 8</th></tr></thead><tbody>{"".join(rows)}</tbody></table>')


# ---------------------------------------------------------------- kv-snap and slide-evict
KV = [("fa_bf16", "FlashAttention, bf16 KV (v3)"), ("tri_bf16", "Triton attention, bf16 KV"), ("tri_fp8", "Triton attention, FP8 KV")]


def tab_kv(n_tab):
    V = runs("v4_kv")
    body = []
    for s in (2048, 8192):
        for p in PART:
            ref = V.get((p, s, "fa_bf16"))
            if not ok(ref):
                continue
            for t, name in KV:
                r = V.get((p, s, t))
                if r is None:
                    body.append(f"<tr><td>{PART[p]}</td><td>{s:,}</td><td>{name}</td><td colspan=4 class=sub>running</td></tr>"); continue
                if not ok(r):
                    body.append(f"<tr><td>{PART[p]}</td><td>{s:,}</td><td>{name}</td><td colspan=4 class=sub>round trip failed</td></tr>"); continue
                cls = " class=ref" if t == "fa_bf16" else ""
                z, u = r["batch"]["zip_s"], r["batch"]["unzip_s"]
                body.append(f"<tr{cls}><td>{PART[p]}</td><td>{s:,}</td><td>{name}</td><td>{'on' if r['spec'] else 'off'}</td>"
                            f"<td>{ratio(r):.3f}{'' if cls else dd(ratio(r), ratio(ref), 2)}</td>"
                            f"<td>{z:.1f}{'' if cls else dd(z, ref['batch']['zip_s'], 0, False)}</td>"
                            f"<td>{u:.0f}{'' if cls else dd(u, ref['batch']['unzip_s'], 0, False)}</td></tr>")
    if not body:
        return f'<p id=tab-{n_tab}><b>Table {n_tab}.</b> The <code>kv-snap</code> runs are running.</p>'
    jobs = sorted({str(r["slurm_job"]) for r in V.values()})
    return (f'<table id=tab-{n_tab} class=cmp><caption><b>Table {n_tab}.</b> <code>kv-snap</code>: v3 with other attention '
            'kernels and an FP8 KV cache on the full 1 MB parts, one H100, all rows of a segment length in one job. '
            'FlashAttention with an FP8 KV cache does not round-trip and FlashInfer is refused in batch-invariant mode, so '
            'Triton attention is the only FP8 option. spec8: speculative unzip. Ratio, zip and unzip seconds; diffs '
            'against the shaded FlashAttention row (blue when better: higher ratio, lower time). Jobs '
            f'{", ".join(jobs)}.</caption><thead><tr><th>part</th><th>segment</th><th>attention, KV cache</th><th>spec8</th>'
            f'<th>ratio</th><th>zip s</th><th>unzip s</th></tr></thead><tbody>{"".join(body)}</tbody></table>')


def tab_slide(n_tab):
    Z, V3, T = runs("v4_slide_zip"), runs("v3_full"), runs("v4_slide")
    body = []
    for s in (8192, 16384):
        for p in PART:
            ref = Z.get((p, s, "v3z")) or V3.get((p, s, "v3plain"))
            cells = []
            for W in (1024, 2048, 4096):
                r = Z.get((p, s, f"sw{W}z"))
                cells.append(f"<td>{ratio(r):.2f}{dd(ratio(r), ratio(ref)) if ref else ''}</td>" if r else "<td class=sub>n/a</td>")
            body.append(f"<tr><td>{PART[p]}</td><td>{s:,}</td><td>{f'{ratio(ref):.2f}' if ref else 'not run'}</td>{''.join(cells)}</tr>")
    spd = []
    for (p, s, t), r in sorted(T.items()):
        if ok(r) or r["batch"]["unzip_s"]:
            spd.append(f"{PART[p]} {s:,} <code>{t}</code>: ratio {ratio(r):.2f}, unzip {r['batch']['unzip_s']:.0f} s"
                       + ("" if ok(r) else " (round trip failed)"))
    spd.append("every run with a sliding window failed the round trip (8 to 36 segments decoded differently; jobs 2657049 and "
               "2657094), so no unzip time with a sliding window is reported")
    jobs = sorted({str(r["slurm_job"]) for r in list(Z.values()) + list(T.values())})
    note = (f'<details class=more><summary>Table {n_tab} notes: unzip runs</summary><ul>'
            + "".join(f"<li>{x}</li>" for x in spd) + "</ul></details>") if spd else ""
    return (f'<table id=tab-{n_tab} class=cmp><caption><b>Table {n_tab}.</b> <code>slide-evict</code>: ratio of v3 with every '
            'layer turned into sliding-window attention of W tokens (vLLM <code>hf_overrides</code> sliding_window and '
            'layer_types; the model is unchanged), zip only, full 1 MB parts, one H100. Column 3: v3 with full attention over '
            'the segment (the 16,384-token row was not run); the diff in parentheses is against it (blue when higher). '
            f'Jobs {", ".join(jobs)}.</caption><thead><tr><th>part</th><th>segment</th><th>full attention</th><th>W = 1,024</th>'
            f'<th>W = 2,048</th><th>W = 4,096</th></tr></thead><tbody>{"".join(body)}</tbody></table>{note}')


# ---------------------------------------------------------------- the section
def _rng(xs, f="{:.2f}"):
    a, b = f.format(min(xs)), f.format(max(xs))
    return a if a == b else f"{a} to {b}"


def kv_text():
    V = runs("v4_kv")
    out = []
    for t, name in KV[1:]:
        z, u, r = [], [], []
        for (p, s, tt), x in V.items():
            ref = V.get((p, s, "fa_bf16"))
            if tt == t and ok(x) and ok(ref):
                z.append(x["batch"]["zip_s"] / ref["batch"]["zip_s"]); u.append(x["batch"]["unzip_s"] / ref["batch"]["unzip_s"])
                r.append(100 * (ratio(x) / ratio(ref) - 1))
        if z:
            out.append(f"{name}: zip {_rng(z)}x and unzip {_rng(u)}x the time of FlashAttention, ratio {_rng(r, '{:+.2f}')}% "
                       f"({len(z)} runs)")
    return "; ".join(out)


def slide_text():
    Z, V3 = runs("v4_slide_zip"), runs("v3_full")
    loss = []
    for (p, s, t), r in Z.items():
        ref = Z.get((p, s, "v3z")) or V3.get((p, s, "v3plain"))
        if t.startswith("sw") and ref:
            loss.append(100 * (1 - ratio(r) / ratio(ref)))
    best = max((ratio(r), p, s, t) for (p, s, t), r in Z.items() if t.startswith("sw") and p == "pairlogs" and s == 16384) if Z else None
    v3_2k = V3.get(("pairlogs", 2048, "v3plain"))
    txt = f"A sliding window lowers the ratio by {_rng(loss, '{:.0f}')}% against full attention over the same segment" if loss else ""
    if best and v3_2k:
        txt += (f"; even the best setting on PairLogsLong (W = {int(best[3][2:-1]):,} in 16,384-token segments, ratio {best[0]:.2f}) is "
                f"below v3 with plain 2,048-token segments ({ratio(v3_2k):.2f}), which unzips faster")
    return txt


def section(n0, R01):
    """Sec. 6 (tables n0 to n0 + 4) and the summary sentence for the box."""
    T = timeline_stats(); K = {(r["phase"], r["part"], r["seg"]): r for r in kernel_rows()}
    sh = lambda k, c: 100 * K[k]["cats"][c] / sum(K[k]["cats"].values()) if k in K else float("nan")  # noqa: E731
    tail = lambda p, s: f"{100 * T[(p, s)]['tail']:.0f}%" if (p, s) in T else "n/a"  # noqa: E731
    S = v4_summary()
    if S:
        g, uz, V = S["gain"], S["uz"], S["S"]
        pct = lambda xs: _rng([100 * (x - 1) for x in xs], "{:+.1f}%")  # noqa: E731
        z = [V[k]["v3"]["batch"]["zip_s"] / V[k]["v4"]["batch"]["zip_s"] for k in V if k[0] == "pairlogs"]
        u1 = [V[k]["v1"]["batch"]["unzip_s"] / V[k]["v4"]["batch"]["unzip_s"] for k in V]
        eg = max(abs(x - 1) for x in g["enwik8"])
        res = (f"On the full 1 MB benchmark, against v3 in the same jobs, v4 raises PairLogsLong&rsquo;s ratio by {pct(g['pairlogs'])} "
               f"(most at short segments), unzips it {_rng(uz['pairlogs'], '{:.2f}x')} and zips it {_rng(z, '{:.2f}x')} as fast; enwik8 (prose) is "
               + ("unchanged" if eg < 0.0005 else f"within {100 * eg:.1f}%") + f", since an input that would lose less than 5% of "
               f"its tokens keeps them all. Against v1, v4 unzips {_rng(u1, '{:.2f}x')} as fast (<a href=\"#tab-{n0 + 1}\">Table {n0 + 1}</a>).")
    else:
        res = "The full benchmark is running; on the first 2 inputs at 2,048 tokens it raised PairLogsLong&rsquo;s ratio 13.7% and unzipped it 1.64x faster."
    summary = (f"ilogs-gpu-v4 (<a href=\"#sec-6\">Sec. 6</a>) adds <code>dedup</code> to v3: long repeats become copies "
               f"before the model, so the LLM codes fewer tokens; no fine-tuning and the same model. {res} Not integrated: "
               f"<code>match-mix</code> adds only 2% to 4% on top of <code>dedup</code> in simulation and would need barriers "
               f"that slow unzip; an FP8 KV cache (only exact with Triton attention) unzips 2,048-token segments 1.1x faster for "
               f"0.6% less ratio but 8,192-token segments 1.4x slower; sliding-window attention loses 24% to 48% of the ratio and "
               f"does not round-trip without attention sinks (fixed in <a href=\"#sec-7-4\">Sec. 7.4</a>); <code>traffic-cuts</code> cannot beat <code>eq-rounds</code> "
               f"(<a href=\"#sec-6\">Sec. 6</a>). ")
    html = f"""
<h2 id=sec-6>6. ilogs-gpu-v4: dedup, and the v4 experiments</h2>
<p>The brief for v4: no fine-tuning and no change to the model or the number of GPUs; try <code>traffic-cuts</code>,
<code>dedup</code> (with other preprocessing) and <code>match-mix</code>, then <code>kv-snap</code> and
<code>slide-evict</code> as separate experiments for a decision. The designs were worked out with a Claude Fable 5.2 agent
from the v3 profile below. Only <code>dedup</code> went into v4 (<code>research/compress/ilogs_research/versions.py</code>).</p>

<h3 id=sec-6-1>6.1 Where v3 spends its time</h3>
<ul>
<li><b>Zip</b> is bound by the model body: FP8 linear layers take {sh(('zip', 'pairlogs', 512), 'fp8 linear'):.0f}% of
kernel time at 512 tokens and {sh(('zip', 'pairlogs', 8192), 'fp8 linear'):.0f}% at 8,192, attention
{sh(('zip', 'pairlogs', 512), 'attention'):.0f}% and {sh(('zip', 'pairlogs', 8192), 'attention'):.0f}%; the coder&rsquo;s
Triton kernels {sh(('zip', 'pairlogs', 8192), 'coder kernels'):.0f}%, and its PyTorch work on the logits most of the
{sh(('zip', 'pairlogs', 8192), 'other'):.0f}% of other kernels (<a href="#tab-{n0}">Table {n0}</a>).</li>
<li><b>Unzip of long segments</b> is bound by attention reading the KV cache: {sh(('unzip', 'pairlogs', 8192), 'attention'):.0f}%
(PairLogsLong) and {sh(('unzip', 'enwik8', 8192), 'attention'):.0f}% (enwik8) of kernel time late in an 8,192-token run.
At 512 tokens the GPU is busy {K[('unzip', 'pairlogs', 512)]['gpu']:.1f} of {K[('unzip', 'pairlogs', 512)]['wall']:.1f} ms
per speculative step, so about {100 * (1 - K[('unzip', 'pairlogs', 512)]['gpu'] / K[('unzip', 'pairlogs', 512)]['wall']):.0f}%
of the step is host time.</li>
<li><b>The tail:</b> plain unzip spends {tail('pairlogs', 8192)} (PairLogsLong) and {tail('enwik8', 8192)} (enwik8) of its
time at 8,192 tokens, and {tail('pairlogs', 2048)} and {tail('enwik8', 2048)} at 2,048, with fewer than half of its peak
requests running. Reading the KV cache at full bandwidth would take PairLogsLong at 8,192 tokens about 263 s against 329 s
measured, so a better packed tail gains at most about 1.25x.</li>
<li><b>At 1 GB</b> many more segments wait, but the KV cache holds only about 650,000 tokens (memory 0.92), so the running
batch is limited by total context, not by the number of segments. In steady state a step reads every running token&rsquo;s
KV once, so throughput is about 3.2 TB/s / (mean context &times; 114,688 bytes per token): the segment length still sets the
speed. The per-GB estimates of <a href="{R01}#fig-2">report 01</a> extrapolate from 1 MB; they are at most about 1.3x
pessimistic for long segments, where the tail weighs most.</li>
<li><b>Speculative unzip seemed to run fewer requests</b> (at most about 229, 1,760 rows, per step at 512 tokens, where plain
unzip runs 1,024). Corrected in <a href="#sec-7-1">Sec. 7.1</a>: every step runs all requests, but vLLM&rsquo;s rejection sampler
hands the logits to the coder in chunks of at most 1,766 rows, and the traces counted chunks as steps.</li>
</ul>
{tab_profile(n0)}

<h3 id=sec-6-2>6.2 dedup (in v4)</h3>
<p>The LLM codes a repeat whose source lies in its own segment for a few bits, but a repeat of an earlier segment costs
nearly as much as new text: in PairLogsLong at 2,048 tokens, 37% of the tokens sit in repeats of 24 or more tokens and cost
36% of the output. <code>dedup</code> (<code>ilogs/archive/dedup.py</code>, parse in <code>ilogs/native/dedup.c</code>) parses
each input left to right and replaces every repeat of at least M tokens by a copy (gap, distance, length) in original
token coordinates: M = 24 at segments of up to 2,048 tokens, and at longer segments M = 32, or 128 when the source already
sits in the residual segment where the copy starts (the LLM sees it there and codes it cheaply). Copies are stored as
varints compressed with LZMA2 after the input&rsquo;s token count; the remaining tokens are segmented and coded as in v3.
Unzip decodes the segments in one batch as before and expands the copies on the CPU in one pass, so segments stay
independent. An input where <code>dedup</code> would remove less than 5% of its tokens (prose) keeps them all, since it
lost about 0.5% ratio on enwik8. The parse takes 0.3 s per MB on one core. M = 32 at 2,048 tokens gave 1.5% more ratio on
PairLogsLong but coded 10% more tokens, a worse trade than a longer segment. JSON unescaping became v5&rsquo;s
<code>hoist</code> (<a href="#sec-7-2">Sec. 7.2</a>); a side coder for hex ids gained too little on closer estimates and was dropped.</p>
{tab_v4(n0 + 1)}

<h3 id=sec-6-3>6.3 match-mix (simulated, not built)</h3>
<p><code>match-mix</code> would mix a token match model into the LLM&rsquo;s distribution with integer arithmetic, so a
repeat of an earlier segment shorter than M also gets cheap. A segment&rsquo;s own history adds nothing (the LLM already
sees it), so the match model must read earlier segments, which means groups of segments decoded one after another with a
barrier between groups. On v3&rsquo;s tokens it would gain about as much ratio as <code>dedup</code> (11% to 16% on
PairLogsLong), but the LLM would still code every token. On the tokens left after <code>dedup</code> the simulated gain is small: about 2% to 3% on
PairLogsLong with 4 groups and under 0.5% on enwik8 (<a href="#tab-{n0 + 2}">Table {n0 + 2}</a>), an upper bound since the
mixing weights are chosen in hindsight. The barriers cost an estimated 8% of unzip time at 512 tokens and 10% to 35% at
8,192, where few segments per group cannot fill the GPU. A longer segment buys more ratio per unit of time (v3: +12% ratio
on PairLogsLong for about 25% more unzip time from 2,048 to 4,096 tokens), so <code>match-mix</code> was not built.</p>
{tab_mm(n0 + 2)}

<h3 id=sec-6-4>6.4 kv-snap: other attention kernels and an FP8 KV cache</h3>
<p>Unzip of long segments is bound by KV reads (<a href="#sec-6-1">Sec. 6.1</a>), so an FP8 KV cache would halve the bytes
read. In vLLM&rsquo;s batch-invariant mode FlashAttention with an FP8 cache does not round-trip (prefill attends the fresh
bf16 keys while decode reads FP8), FlashInfer is refused, and FlashAttention 4 is disabled, so Triton attention is the only
exact FP8 path. {kv_text() or "Runs in progress"} (<a href="#tab-{n0 + 3}">Table {n0 + 3}</a>).</p>
{tab_kv(n0 + 3)}

<h3 id=sec-6-5>6.5 slide-evict: sliding-window attention</h3>
<p>A sliding window of W tokens caps the KV each token reads, so long segments would unzip at the cost of short ones while
keeping long-segment context for the first W tokens. vLLM applies Qwen3&rsquo;s <code>sliding_window</code> only when
<code>layer_types</code> marks the layers as sliding, so both are overridden. {slide_text()}
(<a href="#tab-{n0 + 4}">Table {n0 + 4}</a>). It is also not exact: every unzip run with a sliding window (W = 2,048 at
8,192 tokens and W = 2,048 and 4,096 at 16,384, with and without <code>spec8</code>; jobs 2657049 and 2657094) decoded 8 to 36
segments differently from zip, so vLLM&rsquo;s sliding-window prefill and decode do not give identical logits in
batch-invariant mode. The model was trained with full attention: once the first tokens of a
segment (where Qwen3 parks attention, the attention sinks) leave the window, its predictions degrade. Keeping them needs a
prefix plus window mask, which in vLLM 0.31 only FlashAttention 4 has, and batch-invariant mode disables it. Not
integrated; <a href="#sec-7-4">Sec. 7.4</a> finds why the round trip fails and makes the window exact with 4 sinks.</p>
{tab_slide(n0 + 4)}

<details class="more fail"><summary>Unsuccessful: traffic-cuts (eq-rounds already minimizes KV traffic; not integrated)</summary>
<p><code>traffic-cuts</code> would place segment cuts to equalize predicted unzip time (step cost plus KV bytes read)
instead of rounds. Moving a cut between two neighbouring segments changes their total KV traffic by zero when their rounds
are equal, so <code>eq-rounds</code> already minimizes the traffic for a given number of segments. {traffic_text()} Snapping
cuts to line starts saves about 20 bits per cut (under 0.1%). The only lever is the number of segments (n3).</p></details>
"""
    return summary, html
