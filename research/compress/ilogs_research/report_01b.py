"""The version history (Sec. H) of reports/01b_plan.html, formerly report 01b_improvements: where GPU unzip and zip time goes after ilogs-gpu-v2, what v2 changed (each change
timed alone), and a ranked list of next speedups brainstormed with a Claude Fable 5.2 agent, with the experiments that test
them, what ilogs-gpu-v3 changed, and ilogs-gpu-v4 with its experiments (Sec. 6, research/compress/ilogs_research/report_01b_v4.py). Reads
data/benchmarks/results/{v2_where, vllm_step_cost, v2_profile, v2_full, v3_gate, v3_full} and the v4 results listed in
research/compress/ilogs_research/report_01b_v4.py. Then rebuilds reports/index.html.
  python -m ilogs_research.report_01b
"""
import glob, json, math, os, re, subprocess, sys, time

from ilogs_research import report_01b_v4, report_01b_v5, report_01b_v6, report_01b_v9, report_01b_v11, report_01b_v13, report_01b_v16

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "reports", "01b_plan.html")
RES = os.path.join(ROOT, "data", "benchmarks", "results")
R01 = "01_runs.html"
QWEN = '<a href="https://huggingface.co/Qwen/Qwen3-0.6B-Base">Qwen3-0.6B-Base</a>'
KV_TOKEN = 28 * 8 * 128 * 2 * 2  # bytes of KV cache per token: layers x KV heads x head dim x (K, V) x bf16
PART = {"enwik8": "enwik8", "pairlogs": "PairLogsLong"}


def load(*p):
    with open(os.path.join(RES, *p)) as f:
        return json.load(f)


def gm(xs):
    return math.exp(sum(map(math.log, xs)) / len(xs))


def cell(new, ref, smaller=True, nd=0):
    x = 100 * (new / ref - 1)
    if abs(x) < 0.5 * 10 ** -nd:
        return '<td class=sub>0%</td>'
    good = x < 0 if smaller else x > 0
    return f'<td class="dd {"pos" if good else "neg"}">{x:+.{nd}f}%</td>'


# ---------------------------------------------------------------- Sec. 1: where the time goes
def where_rows():
    """Profiled runs (ILOGS_PROFILE=1, first 2 inputs, minified): per run, ms per step and its split."""
    out = []
    for f in sorted(glob.glob(os.path.join(RES, "v2_where", "*.json"))):
        r = json.load(open(f))
        p, b = r["profile"], r["batch"]
        st = p["unzip_steps"]
        ms = lambda *ks: 1000 * sum(p.get(k, 0) for k in ks) / st
        spec = bool(r.get("spec"))
        coder = ms("unzip_window", "unzip_search", "unzip_host", "unzip_mask", "spec_draft", "spec_layout", "spec_bounds",
                   "spec_accept", "spec_waves")
        out.append(dict(part=r["part"], seg=r["segment"], tag=r["tag"], spec=spec, segs=b["segments"], tokens=b["tokens"],
                        steps=st, unzip=b["unzip_s"], zip=b["zip_s"], step=1000 * b["unzip_s"] / st, coder=coder,
                        search=ms("unzip_search", "spec_bounds", "spec_waves"), draft=ms("spec_draft", "spec_layout"),
                        host=ms("unzip_window", "unzip_host", "spec_accept"), mask=ms("unzip_mask"),
                        rows=p.get("unzip_rows", 0) / st if not spec else None, gpu_mem=r["gpu_mem"],
                        rounds=(r.get("spec_stats") or {}).get("rounds"), zcdf=p.get("zip_cdf", 0),
                        zlog=p.get("zip_logits", 0), zhost=p.get("zip_host", 0), job=r["slurm_job"], rt=b["roundtrip"]))
    order = {"v1": 0, "v2plain": 1, "v2": 2}
    return sorted(out, key=lambda x: (-x["seg"], x["part"], order.get(x["tag"], 9)))


def step_cost():
    """Plain vLLM decode (no coder), batch-invariant: {(seqs, tokens, kv): result}."""
    out = {}
    for f in glob.glob(os.path.join(RES, "vllm_step_cost", "bi1_*.json")):
        r = json.load(open(f))
        if r.get("proc", "none") == "none" and r.get("async_sched", -1) == -1:  # the logits-processor probes: probe_rows()
            out[(r["seqs"], r["tokens"], r.get("kv_dtype") or "auto")] = r
    return out


# ---------------------------------------------------------------- Sec. 2: ilogs-gpu-v3
PROBES = [("none", -1, "no logits processor (reference)"), ("none", 0, "no processor, vLLM async scheduling off"),
          ("noop", -1, "processor registered, returns the logits untouched"),
          ("write", -1, "writes one logit per row: <code>logits[idx, tok] = max</code> with a Python float and a row index "
           "built on the host (v2&rsquo;s <code>force-1</code>)"),
          ("gpuonly", -1, "the same write with the row index built on the GPU"),
          ("pinned", -1, "the same write, row index sent from pinned memory without blocking"),
          ("sync", -1, "the write plus a copy of a small tensor to the host each step"),
          ("gpuval", -1, "the write with the value a GPU tensor instead of a Python float (v3)")]


def probe_rows():
    out = {}
    for f in glob.glob(os.path.join(RES, "vllm_step_cost", "bi1_seqs512_tok512*.json")):
        r = json.load(open(f))
        if r.get("kv_dtype", "auto") == "auto":
            out[(r.get("proc", "none"), r.get("async_sched", -1))] = r
    return out


def tab_probe(n_tab):
    P = probe_rows()
    ref = P[("none", -1)]["ms_per_step"]
    rows, jobs = [], set()
    for proc, asy, what in PROBES:
        r = P.get((proc, asy))
        if r is None:
            continue
        jobs.add(str(r["slurm_job"]))
        ms = r["ms_per_step"]
        d = "" if (proc, asy) == ("none", -1) else f" (+{ms - ref:.1f})"
        rows.append(f"<tr{' class=ref' if d == '' else ''}><td><code>{proc}</code>{'' if asy < 0 else ', async off'}</td>"
                    f"<td>{what}</td><td>{ms:.1f}{d}</td></tr>")
    return (f'<table id=tab-{n_tab} class="cmp ideas"><caption><b>Table {n_tab}.</b> Why the v2 coder lost vLLM&rsquo;s '
            f'overlap: plain greedy decoding of 512 sequences of 512 tokens ({QWEN} in FP8, batch-invariant, one H100, '
            'memory 0.92) with a probe logits processor on every row, in ms per step (difference to the reference in '
            'parentheses). A probe that writes a Python float into the logits costs 8 ms per step, the same as switching '
            'vLLM&rsquo;s asynchronous scheduling off: PyTorch copies the float to the GPU with a blocking copy, which waits '
            'for the forward pass, so vLLM can no longer prepare the next step while the GPU runs this one. Written as a '
            f'GPU tensor, the probe costs 0.9 ms. Jobs {", ".join(sorted(jobs))}.</caption>'
            '<thead><tr><th>probe</th><th>what it does each step</th><th>ms per step</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table>')


GATE = [  # (segment, spec, tag, label): runs of results/v3_gate on the first 2 inputs of each part
    (512, 0, "base", "v2 (reference)"), (512, 0, "budget64k", "+ zip budget 65,536 tokens"),
    (512, 0, "kvfp8tri", "+ FP8 KV cache, Triton attention"), (512, 0, "fused", "+ <code>fused-cdf</code>"),
    (512, 0, "fusedzd", "+ <code>fused-cdf</code>, <code>zip-defer</code>"),
    (512, 0, "fusedgpu", "+ <code>fused-cdf</code>, <code>gpu-range</code>"),
    (512, 0, "v3a", "+ <code>fused-cdf</code>, <code>zip-defer</code>, <code>gpu-range</code>, zip budget 65,536"),
    (8192, 8, "base", "v2 with <code>spec8</code> (reference)"), (8192, 8, "kvfp8tri", "+ FP8 KV cache, Triton attention"),
    (8192, 8, "fused", "+ <code>fused-cdf</code>"),
    (8192, 8, "fusedgpu", "+ <code>fused-cdf</code>, <code>zip-defer</code>, <code>gpu-range</code> (host drafter)"),
    (8192, 0, "fusedgpu", "the same without <code>spec8</code>"),
    (8192, 8, "gpudraft", "+ <code>fused-cdf</code>, <code>zip-defer</code>, <code>gpu-range</code>, <code>gpu-draft</code> (v3)")]


def gate_rows():
    out = {}
    for f in glob.glob(os.path.join(RES, "v3_gate", "*__seg*__*.json")):
        r = json.load(open(f))
        if "batch" in r:
            out[(r["segment"], int(r.get("spec") or 0), r["tag"], r["part"])] = r
    return out


def tab_gate(n_tab):
    G = gate_rows()
    body, jobs = [], set()
    for seg in (512, 8192):
        body.append(f"<tr class=sep><td colspan=7>{seg:,}-token segments</td></tr>")
        ref = {p: G.get((seg, 8 if seg == 8192 else 0, "base", p)) for p in PART}
        for sg, sp, tag, label in GATE:
            if sg != seg or not all((sg, sp, tag, p) in G for p in PART):
                continue
            cells = []
            for p in PART:
                r, b = G[(sg, sp, tag, p)], ref[p]
                jobs.add(str(r["slurm_job"]))
                ratio, rb = gm([f["ratio"] for f in r["files"].values()]), gm([f["ratio"] for f in b["files"].values()])
                ok = "" if r["batch"]["roundtrip"] else " <b>round trip failed</b>"
                if tag == "base" and sp == (8 if seg == 8192 else 0):
                    cells += [f"<td>{ratio:.3f}</td>", f"<td>{r['batch']['zip_s']:.1f} s</td>", f"<td>{r['batch']['unzip_s']:.1f} s</td>"]
                else:
                    cells += [cell(ratio, rb, False, 1), cell(r["batch"]["zip_s"], b["batch"]["zip_s"]),
                              cell(r["batch"]["unzip_s"], b["batch"]["unzip_s"]).replace("</td>", ok + "</td>")]
            cls = " class=ref" if "reference" in label else ""
            body.append(f"<tr{cls}><td>{label}</td>{''.join(cells)}</tr>")
    head = ("<thead><tr class=grp><th rowspan=2>change</th>" + "".join(f"<th colspan=3>{PART[p]} (2 inputs)</th>" for p in PART)
            + "</tr><tr>" + "<th>ratio</th><th>zip</th><th>unzip</th>" * 2 + "</tr></thead>")
    return (f'<table id=tab-{n_tab} class=cmp><caption><b>Table {n_tab}.</b> Development runs of the v3 changes on the first 2 '
            f'inputs of each part ({QWEN} in FP8, one H100, minified JSON, memory 0.92): ratio and zip and unzip wall time of the '
            '2-input batch. Shaded rows: v2 at that segment length, absolute values; other rows: change against it (blue: '
            'higher ratio or faster). The rows ran in different jobs on the same GPU type, so differences of a few percent are '
            'within run-to-run spread; <a href="#tab-3">Table 3</a> has the same-job comparison. Every round trip passes and '
            'every change except the FP8 KV cache keeps the bytes. '
            f'Jobs {", ".join(sorted(jobs))}.</caption>{head}<tbody>{"".join(body)}</tbody></table>')


def load_v3full():
    out = {}
    for f in glob.glob(os.path.join(RES, "v3_full", "*.json")):
        r = json.load(open(f))
        out[(r["part"], r["segment"], r["tag"])] = r
    return out


def v3_summary():
    """Per (part, segment): the faster of v3 / v3plain against v1 and v2 of the same job (None if not finished)."""
    V, out = load_v3full(), {}
    for (p, sg, tag) in list(V):
        if tag != "v1":
            continue
        b, w = V[(p, sg, "v1")], V.get((p, sg, "v2"))
        c = [(V[(p, sg, t)], m) for t, m in (("v3", "on"), ("v3plain", "off")) if (p, sg, t) in V
             and V[(p, sg, t)]["slurm_job"] == b["slurm_job"] and V[(p, sg, t)]["batch"]["roundtrip"]]
        if not c or w is None:
            continue
        r, mode = min(c, key=lambda x: x[0]["batch"]["unzip_s"])
        n3 = V.get((p, sg, "v3n3"))
        sp = V.get((p, sg, "v3"))  # v3 with spec8, against v2 with spec8 (the same mode; the job has no v2 run without it)
        same = all(r["files"][k].get("sha256") == b["files"][k].get("sha256") for k in r["files"])
        out[(p, sg)] = dict(r=r, b=b, w=w, mode=mode, n3=n3, same=same,
                            zu1=b["batch"]["zip_s"] / r["batch"]["zip_s"], uu1=b["batch"]["unzip_s"] / r["batch"]["unzip_s"],
                            zu2=w["batch"]["zip_s"] / r["batch"]["zip_s"],
                            uu2=w["batch"]["unzip_s"] / sp["batch"]["unzip_s"] if sp and sp["batch"]["roundtrip"] else float("nan"),
                            v2u1=b["batch"]["unzip_s"] / w["batch"]["unzip_s"])
    return out


def tab_v3full(n_tab):
    S = v3_summary()
    if not S:
        return f'<p id=tab-{n_tab}><b>Table {n_tab}.</b> The full benchmark of v3 against v1 and v2 is running.</p>'
    segs = sorted({k[1] for k in S}, reverse=True)
    x = lambda v: f"<td>{v:.2f}x</td>"  # noqa: E731
    body = []
    for sg in segs:
        cells = []
        for p in PART:
            d = S.get((p, sg))
            if d is None:
                cells += ["<td class=sub>running</td>"] * 5; continue
            n3 = d["n3"]
            n3u = f"<td>{d['b']['batch']['unzip_s'] / n3['batch']['unzip_s']:.2f}x</td>" if n3 and n3["batch"]["roundtrip"] else "<td class=sub>n/a</td>"
            cells += [x(d["zu1"]), f"<td>{d['uu1']:.2f}x <span class=sub>({d['mode']})</span></td>",
                      f"<td style='white-space:nowrap'>{d['b']['batch']['unzip_s']:.0f} &rarr; {d['r']['batch']['unzip_s']:.0f}&nbsp;s</td>",
                      x(d["uu2"]), n3u]
        body.append(f"<tr><td>{sg:,}</td>{''.join(cells)}</tr>")
    jobs = sorted({str(d["r"]["slurm_job"]) for d in S.values()})
    same = all(d["same"] for d in S.values())
    head = ("<thead><tr class=grp><th rowspan=2>segment</th>" + "".join(f"<th colspan=5>{PART[p]}</th>" for p in PART) + "</tr><tr>"
            + "<th>zip vs v1</th><th>unzip vs v1 (spec8)</th><th>unzip v1 &rarr; v3</th><th>unzip vs v2, both spec8</th><th>+ eq-rounds vs v1</th>" * 2
            + "</tr></thead>")
    return (f'<table id=tab-{n_tab} class=cmp><caption><b>Table {n_tab}.</b> ilogs-gpu-v3 on the full 1 MB benchmark (8 enwik8 '
            'slices, 6 PairLogsLong sessions, minified JSON), speed-up factors against v1 and v2 measured in the same slurm job on '
            f'one H100 (higher is faster). Against v1, v3 uses <code>spec8</code> or not per part, whichever unzips faster (on or off '
            'in parentheses); against v2, both use <code>spec8</code> (the job has no v2 run without it; v2 without '
            '<code>spec8</code> is 1.03x to 1.08x faster than v1, <a href="#sec-3">Sec. 3</a>). Bytes are ' + ("identical to v1 on every input (sha256)" if same else "<b>not identical</b> to v1")
            + '; the last column is v3 with <code>eq-rounds</code> (25% more segments, a lower ratio as in <a href="'
            f'{R01}#v2-notes">report 01</a>). Jobs {", ".join(jobs)}.</caption>{head}<tbody>{"".join(body)}</tbody></table>')


def tab_where(n_tab):
    W = where_rows()
    name = {"v1": "ilogs-gpu-v1", "v2plain": "ilogs-gpu-v2", "v2": "ilogs-gpu-v2, <code>spec8</code>"}
    body = []
    for w in W:
        rows = f"{w['rows']:.0f}" if w["rows"] else "&ndash;"
        tpr = f" ({w['tokens'] / w['rounds']:.2f} tokens per round)" if w["rounds"] else ""
        body.append(f"<tr><td>{PART[w['part']]}</td><td>{w['seg']:,}</td><td>{name[w['tag']]}</td><td>{w['segs']:,}</td>"
                    f"<td>{rows}</td><td title='{w['tokens']:,} tokens{tpr}'>{int(w['steps']):,}</td><td>{w['unzip']:.0f} s</td>"
                    f"<td><b>{w['step']:.1f}</b></td><td>{w['coder']:.1f}</td><td>{w['search']:.1f}</td><td>{w['draft']:.1f}</td>"
                    f"<td>{w['host']:.1f}</td><td>{w['mask']:.1f}</td><td>{w['step'] - w['coder']:.1f}</td></tr>")
    jobs = sorted({str(w["job"]) for w in W})
    return (f'<table id=tab-{n_tab} class=cmp><caption><b>Table {n_tab}.</b> Where an unzip step&rsquo;s time goes, one H100, '
            f'{QWEN} in FP8, first 2 inputs of each part (minified). ms per step = unzip wall time / vLLM steps; coder = the '
            'coder&rsquo;s own work per step, timed with a GPU sync around each stage (<code>ILOGS_PROFILE=1</code>, so totals '
            'are a little above unprofiled runs), split into CDF bounds and token search, drafting, host range decoding, and '
            'forcing the token; vLLM = the rest (model forward, attention, scheduling). Rows per step: mean active segments '
            '(without drafts). v1 runs use <code>gpu_memory_utilization</code> 0.7, v2 runs 0.92. Hover the steps for token '
            f'counts. Jobs {", ".join(jobs)}.</caption><thead><tr><th>part</th><th>segment</th><th>coder</th><th>segments</th>'
            '<th>rows per step</th><th>steps</th><th>unzip</th><th>ms per step</th><th>coder</th><th>bounds, search</th>'
            '<th>draft</th><th>host</th><th>force</th><th>vLLM</th></tr></thead><tbody>' + "".join(body) + "</tbody></table>")


def tab_step(n_tab):
    S = step_cost()
    keys = [(64, 512, "auto"), (64, 2048, "auto"), (64, 8192, "auto"), (64, 8192, "fp8"), (256, 2048, "auto"),
            (414, 512, "auto")]
    base = S.get((64, 512, "auto"))
    body = []
    for k in keys:
        r = S.get(k)
        if not r:
            continue
        gb = k[0] * k[1] / 2 * KV_TOKEN / (2 if k[2] == "fp8" else 1) / 1e9  # mean KV read per step
        base_gb = 64 * 256 * KV_TOKEN / 1e9
        rate = (f"{(gb - base_gb) / (r['ms_per_step'] - base['ms_per_step']):.1f}"
                if base and k != (64, 512, "auto") and k[2] == "auto" and k[0] == 64 else "&ndash;")
        body.append(f"<tr><td>{k[0]}</td><td>{k[1]:,}</td><td>{'FP8' if k[2] == 'fp8' else 'bf16'}</td>"
                    f"<td><b>{r['ms_per_step']:.2f}</b></td><td>{gb:.1f}</td><td>{rate}</td><td>{r['slurm_job']}</td></tr>")
    return (f'<table id=tab-{n_tab} class=cmp><caption><b>Table {n_tab}.</b> Plain vLLM decoding with no coder '
            '(<code>data/benchmarks/vllm_step_cost.py</code>): greedy decoding of N sequences for T tokens each from a '
            f'2-token prompt, batch-invariant, {QWEN} in FP8, <code>gpu_memory_utilization</code> 0.92 (0.7 for the last row). '
            'ms per step = wall time / T. KV read per step: the mean context (T / 2) &times; N &times; 114.7 KB per token '
            '(28 layers &times; 8 KV heads &times; 128 &times; keys and values &times; 2 bytes; half with an FP8 KV cache). '
            'TB/s: extra KV read over the 64 &times; 512 row divided by the extra time, the bandwidth the step behaves '
            'as if it were bound by (H100 peak: 3.35 TB/s).</caption><thead><tr><th>sequences N</th><th>tokens T</th>'
            '<th>KV cache</th><th>ms per step</th><th>KV read per step (GB)</th><th>TB/s</th><th>job</th></tr></thead>'
            '<tbody>' + "".join(body) + "</tbody></table>")


# ---------------------------------------------------------------- Sec. 2: what v2 changed
V2 = os.path.join(RES, "v2_profile")
V2_WHAT = {"base": "v1 coder with <code>spec8</code> (Python drafter): reference of its job",
           "zn2": "+ <code>block-cdf</code>", "host": "+ <code>batch-dec</code>", "sparse": "+ <code>force-1</code>",
           "cdraft": "+ drafter in C", "skippad": "+ drafter in C, padded rows skipped",
           "plainbase": "v1 coder, no drafts: reference for the row below",
           "plainall": "+ <code>block-cdf</code>, <code>batch-dec</code>, <code>force-1</code>",
           "all": "+ all of the above", "allN3": "+ all, <code>eq-rounds</code>",
           "allCG": "+ all, <code>graphs</code> (v2 with <code>spec8</code>)", "allN3CG": "+ all, <code>graphs</code>, <code>eq-rounds</code>"}


def v2_rows():
    """{job letter: [(tag, {part: result})]} of results/v2_profile/*_<letter><i><name>__*.json (first 2 inputs, seg 8192)."""
    out = {}
    for f in sorted(glob.glob(os.path.join(V2, "*first2__seg8192*_[ABC][0-9]*__*.json"))):
        m = re.search(r"_([ABC])(\d)([A-Za-z0-9]+)__", os.path.basename(f))
        r = json.load(open(f))
        out.setdefault(m.group(1), {}).setdefault((int(m.group(2)), m.group(3)), {})[r["part"]] = r
    return {j: sorted(v.items()) for j, v in out.items()}


def tab_v2(n_tab):
    R = v2_rows()
    body, jobs = [], []
    for j, rows in sorted(R.items()):
        jobs.append(str(next(iter(rows[0][1].values())).get("slurm_job")))
        body.append(f'<tr class=sep><td colspan=9>slurm job {jobs[-1]}</td></tr>')
        base = {}
        for (i, name), d in rows:
            ref_name = "plainbase" if name == "plainall" else ("base" if name != "plainbase" else None)
            if name in ("base", "plainbase"):
                base[name] = d
            cells = []
            for p in ("enwik8", "pairlogs"):
                r = d.get(p)
                b, ratio = r["batch"], gm([f["ratio"] for f in r["files"].values()])
                ok = "" if b["roundtrip"] else " <b>round trip failed</b>"
                ref = base.get(ref_name, {}).get(p) if ref_name else None
                if ref is None or name in ("base", "plainbase"):
                    cells += [f"<td>{ratio:.3f}</td>", f"<td>{b['zip_s']:.1f} s</td>", f"<td>{b['unzip_s']:.1f} s{ok}</td>",
                              f"<td>{100 * b['unzip_mfu']:.2f}%</td>"]
                else:
                    rr = gm([f["ratio"] for f in ref["files"].values()])
                    cells += [cell(ratio, rr, False, 1), cell(b["zip_s"], ref["batch"]["zip_s"]),
                              cell(b["unzip_s"], ref["batch"]["unzip_s"]).replace("</td>", ok + "</td>"),
                              f"<td>{100 * b['unzip_mfu']:.2f}%</td>"]
            cls = " class=ref" if name in ("base", "plainbase") else ""
            body.append(f"<tr{cls}><td>{V2_WHAT.get(name, name)}</td>{''.join(cells)}</tr>")
    head = ("<thead><tr class=grp><th rowspan=2>change</th><th colspan=4>enwik8 (2 slices)</th><th colspan=4>PairLogsLong "
            "(2 sessions)</th></tr><tr>" + "<th>ratio</th><th>zip</th><th>unzip</th><th>unzip MFU</th>" * 2 + "</tr></thead>")
    return (f'<table id=tab-{n_tab} class=cmp><caption><b>Table {n_tab}.</b> Each ilogs-gpu-v2 change timed alone, one H100 '
            f'(vLLM 0.31.0, batch-invariant, {QWEN} in FP8, <code>gpu_memory_utilization</code> 0.92, minified JSON, 8,192-token '
            'segments, first 2 inputs of each part): ratio (original / compressed bytes, geometric mean), zip and unzip wall time '
            'of the 2-input batch, and unzip MFU (2 &times; 0.6B FLOPs per token against 989 TFLOP/s). Shaded rows: the '
            'reference of each job, absolute values; other rows: change against it (blue: higher ratio or faster). Shorthands '
            f'as in <a href="#sec-3">Sec. 3</a>. Jobs {", ".join(jobs)}.</caption>{head}<tbody>{"".join(body)}</tbody></table>')


SHORT = [
    ("block-cdf", "exact CDF bounds from 297 block sums of 512 vocabulary entries plus one partial block, instead of a "
     "151,936-entry int64 prefix sum per row; exact in float64 because every weight is an integer of at most 2<sup>24</sup>. "
     "Zip passes the bounds of a chunk of tokens to the range encoder in one native call."),
    ("batch-dec", "one native call per unzip step for all range decoders, instead of one Python call per segment."),
    ("force-1", "the decoded token is forced by setting its logit to the largest float instead of masking the whole row "
     "(greedy sampling makes this exact)."),
    ("graphs", "CUDA graphs captured for batches of up to 2,304 rows (vLLM&rsquo;s default stops at 512, so draft "
     "verification ran without graphs) and <code>gpu_memory_utilization</code> 0.92 instead of 0.7."),
    ("spec8", "speculative unzip: an n-gram model of the decoded tokens drafts up to 8 tokens, one forward pass checks them, "
     "and the range decoder accepts tokens while they match. Drafter in C; padded draft rows skipped. Never changes the bytes."),
    ("eq-rounds", "zip cuts each input into 25% more segments, placed so every segment needs about the same number of "
     "<code>spec8</code> rounds (a C simulator replays the drafter at zip time). Changes the bytes; a hyperparameter."),
]


SHORT3 = [
    ("fused-cdf", "the block sums of <code>block-cdf</code> in three Triton kernels that read each row of logits once instead of "
     "a dozen elementwise passes; bit-identical (exact float64 sums of integer weights; checked on GPU). 4x faster CDF work: "
     "2.3 to 0.6 ms per 512 rows for zip bounds, 2.5 to 1.0 ms for the unzip search (<code>data/benchmarks/fused_cdf_check.py</code>)."),
    ("zip-defer", "zip computes the rows of all segments of a step in one pass (1,024 rows per LM-head call instead of 256 per "
     "segment) and keeps the CDF bounds on the GPU; the range encoders run once after the batch."),
    ("gpu-range", "the range decoder on the GPU (<code>ilogs/engine/gpu_range.py</code>): each segment&rsquo;s interval, code value "
     "and bit position live in GPU memory, a Triton kernel narrows them with the C decoder&rsquo;s float64 arithmetic "
     "(windows identical at every step, <code>data/benchmarks/gpu_range_check.py</code>), and the token is forced with a GPU "
     "tensor. Each forced token is logged on the GPU and compared with vLLM&rsquo;s output after the batch."),
    ("gpu-draft", "the n-gram drafter of <code>spec8</code> on the GPU (<code>ilogs/engine/gpu_draft.py</code>: same orders and "
     "longest-match rule, direct-mapped hash tables), reading decoded tokens from the GPU log; draft verification checks every "
     "draft in one GPU pass. Drafts never change the bytes."),
    ("fast-cuts", "the <code>eq-rounds</code> cut search as a bisection over integer thresholds with a greedy pass in Python "
     "lists (identical cuts; 36 s to 0.14 s for 1,048 segments)."),
]


# ---------------------------------------------------------------- Sec. 4: next ideas
# (shorthand, what, expected gain, bytes, single GPU / MacBook, effort and risk, cheapest test, details)
IDEAS = [
    ("draft-head", "a small head on the model&rsquo;s last hidden state, trained to predict the next few tokens (MTP or "
     "EAGLE style), drafts whenever the n-gram match is short",
     "PairLogsLong 1.2x to 1.4x; enwik8 up to about 2x (unmeasured)", "same", "yes / own decode loop",
     "1 to 2 weeks plus training; vLLM&rsquo;s draft-head path may change the target&rsquo;s kernels",
     "replay the model&rsquo;s top-1 guesses from zip logits through <code>spec_sim.py</code> on the slowest tenth of segments",
     "A <code>spec8</code> step costs nearly the same whatever the drafts are (19 to 21 ms at 8,192 tokens, <a href=\"#tab-1\">"
     "Table 1</a>), so unzip time follows the number of rounds. n-gram drafts advance PairLogsLong 2.45 tokens per round and "
     "enwik8 only 1.36, which is why <code>spec8</code> loses on enwik8 (6,783 steps at 21.3 ms against 8,738 at 15.0 ms "
     "without drafts). On PairLogsLong the model&rsquo;s own top-1 guess is right 78% of the time with a mean correct run of 3.6 "
     "tokens (report 01 simulation), so a head that matches it gives up to about 1.5x fewer rounds there. enwik8&rsquo;s top-1 "
     "rate is not measured; prose is where a learned draft gains most over n-grams. A separate tiny draft model is worse: it "
     "runs k sequential passes with their own KV reads."),
    ("vocab-prune", "drop vocabulary entries the data never uses and renormalize over the rest, with an escape for unseen "
     "tokens", "zip 1.3x; unzip about 1.1x", "format change; ratio unchanged or slightly higher", "yes / helps most",
     "days", "count distinct tokens in the agent-log corpus and time the LM head and CDF at 64k entries",
     "The LM head and the CDF work grow with the vocabulary (151,936 entries). At about 64,000, zip&rsquo;s CDF plus logits "
     "time drops from about 4.3 to 1.8 s of 10 s. Overlaps with <code>fused-cdf</code> (together about 1.4x zip)."),
    ("traffic-cuts", "change <code>eq-rounds</code>&rsquo; objective from equal rounds to the predicted unzip time: about "
     "10 ms per step plus the KV bytes each round reads", "about 1.1x over <code>eq-rounds</code> at the same ratio loss",
     "as <code>eq-rounds</code>", "yes / yes", "1 to 2 days; none",
     "check on CPU that the predicted time ranks the measured uniform and <code>eq-rounds</code> runs correctly",
     "With step cost about 1.9 ms + 10 &micro;s per row + KV bytes / 3.2 TB/s (<a href=\"#sec-1\">Sec. 1</a>), long "
     "segments late in the run cost more per round than short ones, which equal rounds ignore."),
    ("spec-hint", "zip predicts with its simulator and the step-cost model whether <code>spec8</code> pays and stores one "
     "header byte; unzip follows it", "removes the 0.42x to 0.97x cases (enwik8, about 1,000 or more segments)",
     "one header byte", "yes / yes", "1 day; none",
     "predict on CPU for all Table 1 runs of report 01 and compare with the measured faster mode",
     "vLLM cannot drop draft rows mid-run, so the choice is made once per batch."),
    ("thin-model", "prune layers (28 to 14 to 20) and recover with a fine-tune", "1.2x (20 layers) to 1.45x (14 layers) at "
     "long segments; stacks with <code>kv-fp8</code>", "new model; ratio 3% to 6% lower (a guess)", "yes / helps most",
     "10 to 30 node-hours of training (needs approval)", "prune and fine-tune on the report 02 corpus, then the 2-input subset",
     "KV reads and the Mac&rsquo;s FLOPs both scale with layers."),
    ("dedup", "a CPU pass replaces long repeats from beyond the segment with references before the model",
     "zip and unzip faster in proportion to tokens removed", "format change; ratio about the same or higher", "yes / yes",
     "about a week", "count the share of tokens in repeats of 64 or more tokens (no model needed)", ""),
    ("step-graph", "capture the coder&rsquo;s GPU work of a step (about 40 small kernels: windows, search, narrow, force, "
     "drafts) in one CUDA graph", "a few % at short segments (a guess)", "same", "yes / n.a.", "2 to 3 days; the graph needs "
     "fixed shapes per batch size", "count kernel launches per step and time the coder with and without a captured graph",
     "With nothing waiting for the host, a step&rsquo;s host time (vLLM&rsquo;s own plus about 40 kernel launches by the "
     "coder) must stay under the GPU time for the overlap to hold; at 512-token segments the GPU step is about 10 ms."),
    ("admit-control", "start only as many segments as fit in KV memory, instead of letting vLLM preempt and re-prefill",
     "up to 5% where segments overflow memory", "same", "yes / n.a.", "1 day",
     "count steps against the longest segment", "v1 took 9,847 steps for 8,192-token segments at memory 0.7."),
]

NOT_PAY = [
    ("more-rows", "raise <code>max_num_seqs</code> above 1,024 at short segments: step cost is about linear in rows "
     "(10 &micro;s per row plus each row&rsquo;s KV reads), so larger batches buy little."),
    ("drop batch invariance", "custom deterministic kernels instead of vLLM&rsquo;s batch-invariant mode: its measured cost is "
     "19% (9.18 against 7.70 ms per step, 414 &times; 512) for a high exactness risk. Only worth it on a MacBook, where "
     "kernels with equal prefill and decode results must be written anyway."),
    ("context carry", "reusing KV or overlapping context across segments: each token costs in proportion to the context it "
     "attends, so borrowed context buys ratio at the price of a longer segment."),
    ("longer drafts, suffix-array drafter", "rounds are ended by misses, not by short matches; drafts already draw on every "
     "segment of the batch."),
    ("kv-fp8", "an FP8 KV cache: with FlashAttention the round trip fails (prefill attends fresh bf16 keys, decode reads the "
     "FP8 cache); with Triton attention it round-trips but zip is 1.7x and unzip 1.4x slower at 8,192 tokens and the ratio "
     "0.5% lower (<a href=\"#tab-5\">Table 5</a>)."),
    ("zip-budget", "65,536 zip tokens per step instead of 16,384: same bytes, zip within 3% (<a href=\"#tab-5\">Table 5</a>)."),
    ("tree verification, Jacobi decoding", "unchanged from the earlier round: little gain over a draft head."),
]

EARLIER = [
    ("KV headroom, skip padded rows, faster drafter", "done", "<code>graphs</code> (memory 0.92) and <code>spec8</code>&rsquo;s "
     "C drafter; KV headroom alone gave 1.05x without drafts and nothing with them"),
    ("Cut the fixed cost of each vLLM step (inside vLLM)", "done", "<code>batch-dec</code>, <code>force-1</code>, "
     "<code>graphs</code> (v2); v3 removes every host wait per step instead of a custom loop"),
    ("Equal-rounds segmentation at zip", "done", "<code>eq-rounds</code> (v2) with <code>fast-cuts</code> (v3); next: "
     "<code>traffic-cuts</code>"),
    ("Exact CDF bounds from block sums, batched encoding", "done", "<code>block-cdf</code> (v2), then <code>fused-cdf</code> (v3)"),
    ("One coder process per GPU", "dropped", "ilogs targets one GPU and a MacBook"),
    ("Draft head trained with the fine-tune", "promoted", "<code>draft-head</code>, now first"),
    ("Fine-tune, then spend the ratio gain on shorter segments", "open", "unchanged; stronger now that step cost follows "
     "context length"),
    ("FP8 KV cache", "failed", "round trip fails with FlashAttention, slower with Triton attention (<a href=\"#tab-5\">Table 5</a>)"),
    ("Faster model body, larger zip budget", "tried", "larger zip budget: no gain (<a href=\"#tab-5\">Table 5</a>)"),
    ("Vocabulary pruning, revised vocabulary", "open", "<code>vocab-prune</code>"),
    ("Long-range deduplication", "open", "<code>dedup</code>"),
    ("Layer pruning, distilled student", "open", "<code>thin-model</code>; now an unzip lever too"),
    ("Platform classes, golden files, MacBook replay", "open", "unchanged; see <a href=\"#sec-5\">Sec. 5</a>"),
    ("Factorized output head; tree verification; custom kernels on H100; shared primer", "dropped", "unchanged"),
]


def tab_ideas(n_tab):
    rows = "".join(f'<tr><td>{i + 1}</td><td><a href="#idea-{x[0]}"><code>{x[0]}</code></a></td><td>{x[1]}</td><td>{x[2]}</td>'
                   f'<td>{x[3]}</td><td>{x[4]}</td><td>{x[5]}</td></tr>' for i, x in enumerate(IDEAS))
    return (f'<table id=tab-{n_tab} class="cmp ideas"><caption><b>Table {n_tab}.</b> Next speedups, ranked by expected gain '
            'per effort, after v3. Gain: estimated factor on wall time, from the measurements of <a href="#sec-1">'
            'Sec. 1</a> against v2 (v3 removed the host waits, so ideas that cut GPU work, such as a draft head, now count in '
            'full; none is measured end to end). Bytes: whether the compressed files stay identical to v2 and v3. Single GPU / MacBook: whether the idea fits one H100 and a MacBook GPU '
            '(no vLLM there). Each shorthand links to its details and cheapest test below.</caption>'
            '<thead><tr><th>#</th><th>idea</th><th>what</th><th>expected gain</th><th>bytes</th><th>single GPU / MacBook</th>'
            f'<th>effort, risk</th></tr></thead><tbody>{rows}</tbody></table>')


def idea_blocks():
    out = []
    for x in IDEAS:
        out.append(f'<details class=more id=idea-{x[0]}><summary><b><code>{x[0]}</code></b>: {x[2]}</summary><ul>'
                   f'<li><b>Mechanism:</b> {x[1]}.</li>' + (f'<li><b>Estimate:</b> {x[7]}</li>' if x[7] else "") +
                   f'<li><b>Cheapest test:</b> {x[6]}.</li></ul></details>')
    return "".join(out)


def history_page():
    W = {(w["part"], w["seg"], w["tag"]): w for w in where_rows()}
    S = step_cost()
    s512, s8k, s8kf = (S[(64, t, k)]["ms_per_step"] for t, k in ((512, "auto"), (8192, "auto"), (8192, "fp8")))
    pv1, pv2 = W[("pairlogs", 8192, "v1")], W[("pairlogs", 8192, "v2")]
    e512 = W[("enwik8", 512, "v1")]
    now = time.strftime("%Y-%m-%d", time.localtime())
    short = "".join(f"<li><b><code>{a}</code></b>: {b}</li>" for a, b in SHORT)
    v3short = "".join(f"<li><b><code>{a}</code></b>: {b}</li>" for a, b in SHORT3)
    notpay = "".join(f"<li><b>{a}</b>: {b}</li>" for a, b in NOT_PAY)
    earlier = "".join(f"<tr><td>{a}</td><td>{b}</td><td>{c}</td></tr>" for a, b, c in EARLIER)
    V3 = v3_summary()
    rng = lambda k, ps=PART: (min(V3[x][k] for x in V3 if x[0] in ps), max(V3[x][k] for x in V3 if x[0] in ps))  # noqa: E731
    if V3:
        u1, z1 = rng("uu1"), rng("zu1")
        u2 = (min(V3[x]["uu2"] for x in V3 if V3[x]["uu2"] == V3[x]["uu2"]), max(V3[x]["uu2"] for x in V3 if V3[x]["uu2"] == V3[x]["uu2"]))
        pl = V3.get(("pairlogs", 8192)); e5 = V3.get(("enwik8", 512))
        v3sum = (f"ilogs-gpu-v3 (<a href=\"#sec-2\">Sec. 2</a>) writes the same bytes as v1 and v2 and, on the full 1 MB benchmark, "
                 f"unzips {u1[0]:.2f}x to {u1[1]:.2f}x faster than v1 at every segment length (speculative unzip on or off, whichever is "
                 f"faster), {u2[0]:.2f}x to {u2[1]:.2f}x faster than v2 with speculative unzip in both, and zips {z1[0]:.2f}x to "
                 f"{z1[1]:.2f}x faster than v1, all measured in the same jobs "
                 f"(<a href=\"#tab-3\">Table 3</a>)" + (f"; PairLogsLong at 8,192 tokens unzips in {pl['r']['batch']['unzip_s']:.0f} "
                 f"instead of {pl['b']['batch']['unzip_s']:.0f} s (v1) and {pl['w']['batch']['unzip_s']:.0f} s (v2)" if pl else "") + ". ")
    else:
        v3sum = ("ilogs-gpu-v3 (<a href=\"#sec-2\">Sec. 2</a>) writes the same bytes as v1 and v2; on the first 2 inputs of each part "
                 "it unzips 1.7x faster than v2 at 512 tokens and 1.35x to 1.39x at 8,192 (<a href=\"#tab-5\">Table 5</a>); the full "
                 "benchmark is running. ")
    v4sum, v4sec = report_01b_v4.section(9, R01)
    v5sum, v5sec = report_01b_v5.section(14, R01)
    v6sum, v6sec = report_01b_v6.section(20, 2, R01)
    v9sum, v9sec = report_01b_v9.section(27, R01)
    v11sec = report_01b_v11.section(42)
    v13sec = report_01b_v13.section(48)
    v16sec = report_01b_v16.section(53, report_01b_v16.PLAN)
    return f"""<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>01b. Faster unzip and zip: ilogs v2 to v10 and next steps</title><link rel=stylesheet href="theme.css"><style>
table.ideas td,table.ideas th{{text-align:left}} table.ideas td{{white-space:normal}} table.ideas td:nth-child(3){{min-width:24ch}} #tab-4 td:nth-child(2){{white-space:nowrap}}
details.more{{margin:.35rem 0}}</style></head><body>
<nav class=topnav><a href="index.html">&larr; All reports</a></nav>
<h1>01b. Faster unzip and zip: ilogs v2 to v10 and next steps</h1>
<p class=box><b>Summary.</b> {report_01b_v16.summary()}{report_01b_v13.summary_v13()}{report_01b_v11.summary_v12()}{report_01b_v11.summary()}{v9sum}{v6sum}{v5sum}{v4sum}Earlier: {v3sum}v3 removed every host wait from zip and unzip steps
(<a href="#sec-2">Sec. 2</a>); ilogs-gpu-v2 (<a href="#sec-3">Sec. 3</a>) writes v1&rsquo;s bytes 1.03x to 1.10x faster.
Unzip of long segments is bound by attention reading the KV cache (<a href="#sec-1">Sec. 1</a>, <a href="#sec-6-1">Sec. 6.1</a>).
Generated {now} ET.</p>
<ul class=lead>
<li><b>Goal:</b> faster unzip (the main cost) and zip on one GPU, with changes that can later run on a MacBook GPU.</li>
<li><b>Reference:</b> ilogs-gpu-v1, {QWEN} in FP8 on one H100, vLLM 0.31.0 in batch-invariant mode, minified JSON
(<a href="{R01}#v1-notes">report 01, v1 notes</a>); ilogs-gpu-v2 as defined in <code>research/compress/ilogs_research/versions.py</code>.</li>
<li><b>Data:</b> the 1 MB benchmark of report 01 (8 enwik8 slices, 6 PairLogsLong agent sessions); profiles and
per-change timings on the first 2 inputs of each part.</li>
<li><b>Method:</b> each v2 and v3 change timed on the first 2 inputs, then each version against v1 (and v3 against v2) in
the same job on the full benchmark; probe logits processors on plain decoding to find what blocks vLLM&rsquo;s overlap; a profile of v1 and v2 with the
coder&rsquo;s per-stage timers; plain vLLM decoding at several context lengths with and without an FP8 KV cache; the
Fable agent read the code and these numbers and proposed and re-ranked the ideas (read-only, no jobs). v4: <code>dedup</code> checked on CPU against a Python reference and on the
first 2 inputs, then v1, v3 and v4 in the same job per segment length on the full benchmark; <code>match-mix</code> simulated from
per-token code lengths; <code>kv-snap</code> and <code>slide-evict</code> run on the full parts (Sec. 6). v5: the candidates proposed with the Fable
agent (CPU estimates), each timed zip-only on the full parts and gated on unzip time on the first 2 inputs, then v4 and v5 in
the same job per segment length; the sink patch checked for exact round trips on the first 2 inputs, then on all inputs (Sec. 7).</li>
<li><b>Layout:</b> <a href="#sec-1">Sec. 1</a> where the time went in v2 (<a href="#tab-1">Tables 1</a>-<a href="#tab-2">2</a>),
<a href="#sec-2">Sec. 2</a> what v3 changed (<a href="#tab-3">Tables 3</a>-<a href="#tab-5">5</a>), <a href="#sec-3">Sec. 3</a>
what v2 changed (<a href="#tab-6">Table 6</a>), <a href="#sec-4">Sec. 4</a> next ideas (<a href="#tab-7">Table 7</a>),
<a href="#sec-5">Sec. 5</a> the earlier ideas (<a href="#tab-8">Table 8</a>), <a href="#sec-6">Sec. 6</a> ilogs-gpu-v4 and
the v4 experiments (<a href="#tab-9">Tables 9</a>-<a href="#tab-13">13</a>), <a href="#sec-7">Sec. 7</a> ilogs-gpu-v5 and
exact sliding-window attention with sinks and its window sweep (<a href="#tab-14">Tables 14</a>-<a href="#tab-19">19</a>, <a href="#fig-1">Fig. 1</a>), <a href="#sec-8">Sec. 8</a> ilogs-gpu-v6 and v7 with fine-tuned
models (<a href="#tab-20">Tables 20</a>-<a href="#tab-22">22</a>), <a href="#sec-9">Sec. 9</a> ilogs-gpu-v8, a coder without vLLM (<a href="#tab-23">Tables 23</a>-<a href="#tab-26">26</a>,
<a href="#fig-2">Fig. 2</a>), <a href="#sec-10">Sec. 10</a> ilogs-gpu-v9 to v13 and v14 and the v16 plan (<a href="#tab-27">Tables 27</a>-<a href="#tab-58">58</a>), <a href="#sec-11">Sec. 11</a> next experiments.</li>
</ul>

<h2 id=sec-1>1. Where the time went in v2</h2>
<ul>
<li><b>Long segments are bound by KV reads:</b> plain decoding grows from {s512:.1f} to {s8k:.1f} ms per step from 512 to
8,192 tokens of context (<a href="#tab-2">Table 2</a>), and 256 sequences of 2,048 tokens cost about the same as 64 of 8,192,
which read the same KV volume. The fitted rate is about 3.2 TB/s, near the H100&rsquo;s peak. A step costs about 1.9 ms +
10 &micro;s per row + KV bytes / 3.2 TB/s; at 8,192 tokens the KV part is about 9 of 15 ms of a v1 coder step.</li>
<li><b>The coder is a small part without drafts:</b> {pv1['coder']:.1f} of {pv1['step']:.1f} ms per step at 8,192 tokens and
{e512['coder']:.1f} of {e512['step']:.1f} ms at 512 (<a href="#tab-1">Table 1</a>). This is why MFU, which counts only weight
FLOPs, stays at 0.5% to 3% at unzip.</li>
<li><b>Speculative unzip makes a step dearer, not the attention:</b> {pv2['step']:.1f} ms per step, of which the coder is
{pv2['coder']:.1f} ms (bounds and decode waves 4 ms), but {pv1['steps'] / pv2['steps']:.1f}x fewer steps on PairLogsLong.
Since a step costs about the same whatever the drafts, unzip time follows rounds: 2.45 tokens per round on PairLogsLong and
1.36 on enwik8, where it loses.</li>
<li><b>Short segments had an unexplained gap:</b> at 512 tokens a step took {e512['step']:.0f} to 27 ms with 520 to 615 rows,
about 7 to 8 ms more than plain decoding of that shape plus the coder. It was lost overlap between host and GPU
(<a href="#sec-2">Sec. 2</a>, <a href="#tab-4">Table 4</a>).</li>
<li><b>Zip:</b> of 9 to 10.6 s for 2 inputs, CDF bounds take 3.1 to 3.9 s, the LM head 0.7 to 0.8 s and host range coding 0.3 to
0.65 s; the rest is the model body and engine.</li>
<li><b>Preemption:</b> v1 at memory 0.7 ran 8,738 and 9,847 steps for 8,192-token segments, so vLLM preempted and re-ran
segments; v2&rsquo;s memory 0.92 avoids it on this subset.</li>
</ul>
{tab_where(1)}
{tab_step(2)}

<h2 id=sec-2>2. What ilogs-gpu-v3 changed</h2>
<p>ilogs-gpu-v3 (<code>research/compress/ilogs_research/versions.py</code>) is v2 with five more switches of <code>ilogs.engine.vllm_coder.VllmCoder</code>,
none of which changes the bytes or the number of GPUs, and no training. Shorthands (also in <a href="{R01}#v3-notes">report
01&rsquo;s v3 notes</a>):</p>
<ul>{v3short}</ul>
{tab_v3full(3)}
<p><b>Why v2 waited.</b> With asynchronous scheduling vLLM prepares step t + 1 on the host while the GPU runs step t. A logits
processor that makes the host wait for the GPU breaks this. v2&rsquo;s unzip processor did so twice per step: it copied the
decoded bounds to the host for the C range decoders, and it forced the token with <code>logits[rows, tokens] = max</code>, a
Python float that PyTorch copies to the GPU with a blocking copy. <a href="#tab-4">Table 4</a> isolates the second: the probe
that writes a float costs as much as turning asynchronous scheduling off; the same write with a GPU tensor costs 0.9 ms.</p>
{tab_probe(4)}
<p><b>The changes, one at a time</b> (<a href="#tab-5">Table 5</a>, first 2 inputs). <code>fused-cdf</code> alone speeds zip 1.27x
and barely moves unzip, because unzip waited for the host anyway. <code>gpu-range</code> then gives 1.7x at 512 tokens.
At 8,192 tokens with <code>spec8</code> the host drafter still needed the tokens each step (1.14x over v2 on enwik8);
<code>gpu-draft</code> removes that last wait (1.35x on enwik8, 1.39x on PairLogsLong). Without <code>spec8</code>, v3 unzips
enwik8 at 8,192 tokens nearly as fast as with it, so speculation now pays mainly on repetitive text.</p>
{tab_gate(5)}
<details class="more fail"><summary>Unsuccessful: FP8 KV cache and a larger zip budget (no gain; <a href="#tab-5">Table 5</a>)</summary>
<ul><li><b>FP8 KV cache</b> (<code>kv_cache_dtype="fp8"</code>): with FlashAttention the round trip fails, because prefill
attends the fresh bf16 keys and values while decode reads them back from the FP8 cache, so zip and unzip see different
logits. With vLLM&rsquo;s Triton attention it round-trips, but Triton attention is slower than FlashAttention (zip 1.7x and
unzip 1.4x slower at 8,192 tokens), and the ratio drops 0.5%.</li>
<li><b>Zip budget 65,536</b> tokens per step instead of 16,384: same bytes, zip 3% faster alone and no faster with
<code>zip-defer</code>.</li></ul></details>

<h2 id=sec-3>3. What ilogs-gpu-v2 changed</h2>
<p>Each change is a switch of <code>ilogs.engine.vllm_coder.VllmCoder</code>; ilogs-gpu-v2 (<code>research/compress/ilogs_research/versions.py</code>) turns
them all on, with <code>spec8</code> used only where it is faster and <code>eq-rounds</code> as a hyperparameter. Every change
except <code>eq-rounds</code> writes the same bytes as v1 (sha256 checked on every input of the full benchmark). Shorthands
(also used in <a href="{R01}#v2-notes">report 01&rsquo;s v2 notes</a>):</p>
<ul>{short}</ul>
{tab_v2(6)}
<p><b>Full benchmark</b> (<a href="{R01}#tab-1">report 01 Table 1</a>): without drafts v2 zips 1.06x to 1.10x and unzips 1.03x to
1.08x faster than v1 in the same job at every length. With <code>spec8</code>, unzip is 1.59x (8,192) and 1.27x (4,096) faster
on PairLogsLong, but slower with about 1,000 or more segments and on enwik8 (0.42x to 0.97x). <code>eq-rounds</code> raises
PairLogsLong at 8,192 to 1.91x for a 1.7% lower ratio, but its zip-time simulation slows zip at short segments (0.44x at 512).
<code>block-cdf</code> gained 5% to 10% at zip, far below the earlier estimate of 1.35x.</p>

<h2 id=sec-4>4. Next speedups</h2>
<p>Brainstormed with a Claude Fable 5.2 agent given the code, the v2 results and then the profiles of <a href="#sec-1">Sec.
1</a>; the profiles reordered its first list (the draft head and overlapping host work moved up, more rows per step moved
down). Constraints: one GPU and later a MacBook GPU; ratio losses only as a labelled hyperparameter.</p>
{tab_ideas(7)}
{idea_blocks()}
<details class="more fail"><summary>Unsuccessful or not expected to pay ({len(NOT_PAY)} ideas)</summary><ul>{notpay}</ul></details>

<h2 id=sec-5>5. The earlier ideas</h2>
<details class=more><summary>What became of each idea of the earlier version of this report (<a href="#tab-8">Table 8</a>)</summary>
<table id=tab-8 class="cmp ideas"><caption><b>Table 8.</b> Ideas from the earlier version of this report (before v2), by
name: status and where each went.</caption><thead><tr><th>earlier idea</th><th>status</th><th>now</th></tr></thead>
<tbody>{earlier}</tbody></table></details>

{v4sec}
{v5sec}
{v6sec}
{v9sec}
{v11sec}
{v13sec}
{v16sec}
<h2 id=sec-11>11. Next experiments</h2>
<ol>
<li><b>A fast integer path on the Mac</b>: v12 decodes exactly on a MacBook CPU at about 20 tokens/s with the int64 reference;
Metal int8 kernels for the same integers would make it practical. On the H100 the int-v2 unzip step is 1.1-1.2x the FP8 one,
mostly four small elementwise kernels per layer that a fused requantization could remove.</li>
<li><b>Fewer global KV heads with a better init</b> (<a href="#tab-46">Table 46</a>): 1.65x faster unzip at 32,768 with 2 heads,
but a 2,000-step heal from pooled K/V costs 2% to 3.5% bits; an SVD init or a longer heal would have to close that.</li>
<li><b>The engine on a MacBook:</b> its kernels are plain Triton with fixed tiles; a Metal or MLX port of the same tile order
would keep the bytes exact across machines (<code>ilogs-xplat</code> work).</li>
<li><b><code>vocab-prune</code></b> (<a href="#tab-28">Table 28</a>, <a href="#tab-37">Table 37</a>): code each input over the tokens it uses, with the
LM head and CDF computed over that list; in the engine both sides compute the same rows, so this is exact. Gains 2% to 4%
ratio before a 4 to 6 KB header, so it pays on inputs larger than 1 MB; a ratio idea only, since a smaller head does not speed a
plain unzip step (<a href="#tab-35">Table 35</a>).</li>
<li><b>Sinks at scale</b> (<a href="#sec-7-4">Sec. 7.4</a>): time sliding window plus sinks on inputs large enough that many
segments run at once, where the KV reads bound the step, and with an FP8 KV cache, which the bounded window makes cheaper.</li>
<li><b>Lighter logits work at zip:</b> the coder&rsquo;s PyTorch copies, casts and reductions on the logits are most of the
other kernels in <a href="#tab-9">Table 9</a>, more than its Triton kernels; fold them into <code>fused-cdf</code>.</li>
<li><b><code>spec-hint</code></b> (<a href="#tab-7">Table 7</a>): unchanged.</li>
</ol>

<details><summary>Computational cost</summary><p>All on one H100 per job, P4. Sec. 1: profiles 2656253 and 2656254 (16 and 8
min) and plain decoding 2656259 (8 min), 0.53 GPU-hours; unzip at 0.5% to 3% MFU (weight FLOPs only; the KV reads run near
the memory bandwidth), zip at 8% to 9%. Sec. 2: per-change timings 2656096 and 2656102-2656106 (1.6 GPU-hours) and the full
benchmark 2656146-2656150 and 2656180-2656184 (4.7 GPU-hours; the first five ran out of memory in the speculative variants),
about 6.3 GPU-hours. Sec. 2 (v3): development and probe jobs 2656389-2656480 (21 jobs, 1.55 GPU-hours) and the full
benchmark 2656488-2656492 (v1, v2, v3 with and without <code>spec8</code>, v3 with <code>eq-rounds</code>; 32 to 67 min each,
3.68 GPU-hours), 5.23 GPU-hours; v3 unzip without drafts runs at 5% MFU at 512 tokens (v1: 3%), zip at 13% (v1: 8%).
Sec. 6 (v4): v3 traces and timelines 2656697-2656712 (1.67 GPU-hours), bits dumps 2656948 and 2657055-2657057 (0.47),
first <code>kv-snap</code>, <code>slide-evict</code> and request-cap probes 2656958-2656962 (1.64), the <code>dedup</code>
gate 2657046 (0.21), <code>slide-evict</code> 2657047-2657049 and 2657094 (1.2), <code>kv-snap</code> 2657095-2657096 (1.01),
three jobs that failed at container start (0.2) and the full benchmark 2657103-2657107 and 2657483 (v1, v3 and v4 with and
without <code>spec8</code> and <code>eq-rounds</code>; 35 to 69 min each, about 5.3), about 11.7 GPU-hours; MFU counts weight
FLOPs of the tokens the LLM codes, so v4&rsquo;s per-byte speed-up exceeds its MFU change. Sec. 7 (v5): zip-only candidates and unzip gates 2660053-2660059 (1.05 GPU-hours), <code>spec_chunk</code> 2660076-2660078
(0.91) and the full benchmark 2660105-2660109 (v4 and v5 with and without <code>spec8</code> and <code>eq-rounds</code>; 29 to
67 min each, 3.44), 5.4 GPU-hours; sinks 2660095, 2660101, 2660104 and 2660127 (1.73 GPU-hours); the window sweep 2660669, 2660670, 2660819, 2660820,
2660827 and 2660828 (the v5 curve and 5 to 8 windowed runs each; 52 to 97 min, 6.57) plus 2660520-2660521, cancelled because both
wrote one results directory (1.08), 7.65 GPU-hours. Sec. 8 (v6, v7): subset bring-up, dedup, hoist, eq-rounds and draft-head jobs 2661533-2662291 (29 jobs, 6.48 GPU-hours), the lm-0.02 subsets 2662453-2662455 (0.8) and the full benchmark 2662460-2662464 (v5, v6 and v7 with and without speculation; 39 to 125 min each, 4.07), 11.35 GPU-hours. Sec. 9 (engine): development, exactness, profile and subset jobs 2662485-2662584 (24 jobs, 0.79 GPU-hours) and the full benchmark 2662533-2662536 and 2662579 (vLLM v7 and the engine in the same job; 2662532 was rerun as 2662579 after its speculative runs overflowed int32 logits offsets), 1.53 GPU-hours; engine plain unzip runs at 2% (8,192 tokens) to 18% (512) MFU and zip at 11% to 25% (weight FLOPs; the KV reads run near the memory bandwidth). Sec. 10 (v9 probes): smoke test of <code>build("ilogs-gpu-v8")</code> 2662595, the KV and vocabulary probe 2662607, the zip attention checks 2662622, 2662630 and 2662631 and the context probe 2662623 (1 to 2 min each), and the zip tile A/B 2662626 (15 min), 0.4 GPU-hours. Sec. 10.1 (the engine for the hybrid model): exactness and kernel checks, end-to-end runs with windows, the ring cache, 4-bit V, drafts per step, the draft head and KV-head stand-ins, jobs 2662942-2663303 (13 jobs on one H100 each, 13 to 93 min), about 7.5 GPU-hours; the vocabulary tests of
<a href="#tab-35">Table 35</a> (truncated-vocabulary ratio 2663433, unzip times 2663434 and 2663443, and the stopped factored-head
runs 2663440-2663448), about 1 GPU-hour; the ring unzip profile 2663456, the attention kernel checks 2663464 and 2663471 and the
tile and split-K runs of <a href="#tab-36">Table 36</a> (2663476, 61 min), about 1.4 GPU-hours. Sec. 10.2 (v9, v10, v11 kernels): v9 against v8 2663889-2663890 (0.8 GPU-hours) and its report 01 Table 1 sweep 2664022-2664023 (0.8), v10 against v9 and v8 with its Table 1 sweep 2664026-2664028 (about 1.6), the GEMM and step-floor probes 2663908, 2663913 and 2663917, the strided-attention checks 2664032, 2664034 and the dense-span rerun, the lookup-table CDF probe 2664047 and the int8 GEMM checks 2664077 and its rerun (about 0.8), about 4 GPU-hours. In total about 67 GPU-hours, 8.4 node-hours; the finetune session&rsquo;s training jobs are counted in report 02. The Claude Fable 5.2 agent sessions (brainstorm, code audit of v3) used no GPU.</p></details>
<details><summary>Reproducibility</summary>
<pre class=prompt style="white-space:pre-wrap">In /data/chandan.singh/misc/ilogs, write the history of report 01b (Sec. H of reports/01b_plan.html) with the generator research/compress/ilogs_research/report_01b.py (python -m ilogs_research.report_01b, then it runs reports/make_index.py). Content: (1) where GPU unzip and zip time goes for ilogs-gpu-v1 and ilogs-gpu-v2 (research/compress/ilogs_research/versions.py): run data/benchmarks/vllm_long_bench.py with ILOGS_PROFILE=1 on the first 2 inputs of each 1 MB part (--size 1m --inputs 2 --minify --quantization fp8, Qwen/Qwen3-0.6B-Base) at segment 8192 (v1; v2 with --spec 8 --gpu-mem 0.92 --opts with all v2 switches) and 512 (v1; v2 without spec), OUT=data/benchmarks/results/v2_where, via slurm_scripts/il01_vllm_long.sbatch; and plain vLLM decoding with data/benchmarks/vllm_step_cost.py (--seqs 64 --gpu-mem 0.92 --quantization fp8; --tokens 512, 2048, 8192, 8192 with --kv-dtype fp8; --seqs 256 --tokens 2048) into data/benchmarks/results/vllm_step_cost. Tabulate ms per step, the coder's split and the KV read rate. (2) what v2 changed: each VllmCoder switch timed alone (results/v2_profile, jobs A/B/C) with shorthands block-cdf, batch-dec, force-1, graphs, spec8, eq-rounds, and the full benchmark summary (results/v2_full; report 01 Table 1). (3) Give the code and these numbers to a strong model (Claude Fable 5.2, read-only) to brainstorm next speedups for one GPU and a MacBook: mechanism, estimated gain with arithmetic, bytes, portability, effort, cheapest test; rank them and list ideas that do not pay. (4) ilogs-gpu-v3 (research/compress/ilogs_research/versions.py; switches fused_cdf, zip_defer, gpu_range, gpu_draft of ilogs/engine/vllm_coder.py with ilogs/engine/fused_cdf.py, ilogs/engine/gpu_range.py, ilogs/engine/gpu_draft.py): find what blocks vLLM's async scheduling with data/benchmarks/vllm_step_cost.py --seqs 512 --tokens 512 --proc {{none,noop,write,gpuonly,pinned,sync,gpuval}} (and --async-sched 0); check data/benchmarks/fused_cdf_check.py and data/benchmarks/gpu_range_check.py on GPU; time each change on the 2-input subset into results/v3_gate; then, per segment length 512 to 8192, one job with RUNS "--gpu-mem 0.7 --tag v1 | --spec 8 --gpu-mem 0.92 --tag v2 --opts {{v2 switches}} | --spec 8 --tag v3 --opts {{v2 + v3 switches}} | --tag v3plain (no spec) | --spec 8 --tag v3n3 (n3 0.25)" with SIZE=1m, --minify, OUT=data/benchmarks/results/v3_full; tabulate speed-ups against v1 and v2 in the same job and check sha256 against v1. Have a Fable agent audit the GPU decoder before the long job. (4b) ilogs-gpu-v4 = v3 + dedup="auto" (ilogs/archive/dedup.py, ilogs/native/dedup.c, VllmCoder dedup/dedup_near/dedup_min): profile v3 with ILOGS_TRACE=dir (ilogs/engine/step_trace.py; ILOGS_TRACE_AT steps, enforce_eager runs for unzip kernels), dump per-token bits with ILOGS_DUMP_BITS (zip only, --no-unzip) and simulate match-mix with data/benchmarks/matchmix_sim.py dump <dir> <part> <segment> [tag], simulate traffic-cuts with data/benchmarks/traffic_cuts_sim.py, then per segment length 512 to 8192 one job with RUNS "v1 | v3 (spec8) | v3n3 | v3plain | v4 (spec8, dedup auto) | v4n3 | v4plain" into results/v4_full; kv-snap: v3 with attention_config backend TRITON_ATTN and kv_cache_dtype fp8 at 2048 (no spec) and 8192 (spec8) into results/v4_kv; slide-evict: hf_overrides sliding_window W and layer_types ["sliding_attention"]*28, zip only (--no-unzip) at 8192 and 16384 into results/v4_slide_zip, and full runs into results/v4_slide. Sec. 6 is rendered by research/compress/ilogs_research/report_01b_v4.py. (5) The status of the earlier ideas, by name. (6) ilogs-gpu-v5 (research/compress/ilogs_research/versions.py; Sec. 7 rendered by research/compress/ilogs_research/report_01b_v5.py) = v4 + hoist=64 (ilogs/archive/hoist.py), dedup_cols and frame2 (ilogs/archive/dedup.py, VllmCoder) and spec_chunk=2**33 (vLLM rejection sampler MAX_CHUNK_BYTES) at --gpu-mem 0.85: zip-only candidates (v4, h32, h64, h128, cf, h64cf, dd16, h64dd16 via --opts, --no-unzip) per segment 512, 2048, 8192 into results/v5_zip; unzip gates on --inputs 2 into results/v5_gate; v4 spec8 at memory 0.85 with and without spec_chunk and v4plain at 512, 2048, 4096 into results/v5_chunk; then per segment 512 to 8192 one job with RUNS "v4 (spec8) | v4n3 | v4plain | v5 (spec8, spec_chunk, mem 0.85) | v5n3 | v5plain" into results/v5_full. Attention sinks (not in v5): research/compress/ilogs_research/attn_sink.py patches vLLM's Triton attention (mask q-k<W or k<4, tile 0 first, first KV block kept); VllmCoder option attn_sink=4 with attention_config backend TRITON_ATTN and hf_overrides sliding_window W and layer_types ["sliding_attention"]*28; exactness check (Triton and FlashAttention sliding window without sinks), then v4's coder with full attention (FlashAttention and Triton) at 2048, 4096, 8192 and W = 2048 and 1024 with sinks at 8192 and 16384 (and spec8), on --inputs 2 (tags c_*) and all inputs (tags f_*) into results/gpu_sink. Window sweep: VllmCoder dedup_window=W (ilogs/archive/dedup.py window: a near copy source must be within W residual tokens); six jobs, each with its own OUT results/sink_sweep/jobN, running the v5 curve (v5plain at 512-4096, v5 spec8 at 4096 and 8192) and windowed v5 runs tagged s{{segment}}w{{W}} (plain; spec and nodw variants) for segments 1024-16384 and W 128-2048; each windowed run is compared with the v5 curve of its own job (ratio interpolated in log unzip time), plus the pooled Pareto set. Report 01 Table 1 and Figs. 1-2 get a v5 block (data/benchmarks/long_bench_table.py; v5 times chained through v4 in both jobs). (7) ilogs-gpu-v6 and ilogs-gpu-v7 (research/compress/ilogs_research/versions.py; Sec. 8 rendered by research/compress/ilogs_research/report_01b_v6.py): v5's coder with the fine-tuned pruned models /data20/chandan.singh/models/ilogs-lm-0.01 (12 layers) and ilogs-lm-0.02 (14 layers) from the finetune session (report 02), FP8 at load, dedup 48 and dedup_near 192; subsets on --inputs 2 (results/v6_n3, v6_n3b, v6_pilot, v6_dedup, v6_head; v7 eq-rounds 0.25, 0.5, 1.0 at 2048, 8192 and 16384 into results/v7_lm002, with v5 at eq-rounds 0.25 in each job); then per segment 512 to 8192 one job (MODEL_DIR=ilogs-lm-0.01, SIZE=1m, --minify --gpu-mem 0.85) with RUNS v5n3 (Qwen3-0.6B-Base, spec8, n3 0.25), v5plain, v6plain, v6n3x0 (spec8), v6n3x025, v6n3x05, v7plain, v7n3x025, v7n3x05 (--model ilogs-lm-0.02) into results/v6_full; report 01 Table 1 and Figs. 1-2 get v6 and v7 blocks chained through v5 in the same jobs. (8) A coder without vLLM (Sec. 9): ilogs/engine/qwen3.py (Qwen3 forward in Triton: fixed GEMM tiles per weight shape, attention tiles of 8 positions of one segment with 64-key blocks in order, KV cache bf16 or FP8, fused norms, CUDA graphs) and ilogs/engine/coder.py (EngineCoder, VllmCoder's framing with plain and speculative unzip in CUDA graphs per row bucket); check exactness (zip vs decode vs verify rows) and step time with data/benchmarks/engine_check.py (--kv fp8 --fuse --split-gemm) into results/v8_engine; per-kernel profiles with data/benchmarks/engine_prof.py and ILOGS_ENGINE_PROF=1 (results/v8_prof); split-K GEMMs whose K chunks are summed in a fixed order, with chunked one-launch kernels of the same bits for large M, checked and timed by data/benchmarks/gemm_chunk_check.py, kernel per M chosen in ilogs/engine.gemm_plan; end to end with data/benchmarks/engine_bench.py (ilogs-lm-0.02, --size 1m --inputs 2 --minify, opts dedup 48 / 192, hoist 64, dedup_cols, frame2, kv fp8, fuse, split_gemm; spec 3 and 7, n3 0 to 0.5) into results/v8_engine; then per segment 512 to 8192 one job of slurm_scripts/il01_vllm_long.sbatch with RUNS v7plain and v7n3x05 (vLLM) and ENGINE_RUNS v8plain, v8s3n3x0, v8s3n3x05 (--kv-gb 55) into results/v8_full; Fig. 2 plots ratio against unzip time per GB for v5, v6, v7 and the engine. (9) Toward v9: data/benchmarks/v9_probe.py (teacher-forced bits per token of ilogs-lm-0.02 with the KV cache rounded to bf16, FP8, int8/int6/int4 per group, K8V4 and K4V8; per-input distinct tokens and the bits saved by coding over them) into results/v9_probe; the v8 unzip profile by kernel group from results/v8_prof; the draft head's accepted lengths from /data20/chandan.singh/models/ilogs-lm-0.02/draft/results.json and head timing from results/v6_head; data/benchmarks/ctx_probe.py (bits per token by position in 32k segments, lm-0.02 vs Qwen3-0.6B-Base, benchmark and held-out parts from data/benchmarks/make_heldout.py, long_bench sizes ho1m/ho4m) into results/v9_ctx; data/benchmarks/zip_attn_check.py, attn_diff_diag.py and attn_multi_check.py (attention tile exactness and timing) and engine_bench.py with ILOGS_QZIP=8/16 at 8192 on 1m and ho1m into results/v9_zip; a read-only Fable brainstorm on model/engine co-design; rank the plan (Sec. 10, research/compress/ilogs_research/report_01b_v9.py). (9b) The engine for a local/global hybrid model (Sec. 10.1): in ilogs/engine/qwen3.py, _attn2 (per-layer sliding window W plus 4 sinks: key block 0 first, then only the tile's window blocks; optional 4-bit V with fp16 scales per 32), a ring cache for windowed layers (ring_sizes, ring_rows; block 0 plus W + ring_rows - 1 positions), int64 slot offsets, the zip tile chosen from the query heads per KV head (Qwen3Engine.qzip); in ilogs/engine/coder.py the windows/ring_rows/draft_head/spec_adapt options, zip calls of at most ring_rows positions per segment, and accept counters; research/compress/ilogs_research/engine_head.py (the lm-0.02 draft head in the step graph with a Triton memory attention). Checks: data/benchmarks/engine_check.py (--window, --global-layers, --ring-rows, --kv fp8v4, --zip-qt), data/benchmarks/v4_attn_check.py, data/benchmarks/engine_head_check.py; end to end with data/benchmarks/engine_bench.py on 1m (and ho4m) with v8's options plus windows 1,024 on 12 of 14 layers (0 and 7 global), ring_rows 256, spec 0-3, spec_adapt, draft_head, into results/v9_win, v9_ringspec, v9_head, v9_acc, v9_adapt, v9_adapt32; KV-head stand-ins from data/benchmarks/make_kv_pooled.py into results/v9_kvheads; a smaller vocabulary (research/compress/ilogs_research/vocab.py, EngineCoder vocab=N): tokens per byte with data/benchmarks/vocab_trunc.py, teacher-forced ratio of the truncated tokenizer and head with data/benchmarks/vocab_trunc_bits.py, and engine_bench.py at 8192 with vocab 32768 vs the full head, all global and with windows + ring_rows 256, spec 0 and 3, lm-0.02 and the 4-KV-head stand-in, into results/v9_vocab (data/benchmarks/factored_head.py, a factored head, was stopped); unzip attention tiles of 16 rows (Qwen3Engine.qdec = 16 / G positions, ILOGS_QDEC=8 for the old tiles) and split-K attention of global layers (_attn2s + _attn_comb, option attn_split): data/benchmarks/attn_split_check.py into results/v9_split, engine_check.py (--attn-split; decode tiles qdec) and engine_bench.py at 8192 and 32768 with windows + ring for lm-0.02 and the 4-KV-head stand-in (tags kv*_q8_s0, qd_s0, qd_as_s0, qd_s3) into results/v9_split, the ring profile (ILOGS_ENGINE_PROF=1) into results/v9_ringprof; ctx_probe.py on /data20/chandan.singh/runs/lp03_ft/ctx_pilot14/merged. (9c) Sec. 10.2: ilogs-gpu-v9 (ilogs-lm-0.03) and ilogs-gpu-v10 (ilogs-lm-0.03h, windows from config.json) in research/compress/ilogs_research/versions.py; engine_bench.py at 8192 and 32768 on 1m and ho4m (v8 with spec 3 and n3 0.5 as reference; v9/v10 with spec 3 and spec_adapt) into results/v9_full and results/v10_full, and the report 01 Table 1 sweeps (v8plain anchor, v9/v10 plain and spec_adapt at 512-8192) into results/v9_t1 and results/v10_full; kernel headroom with data/benchmarks/gemm_small_m.py and step_floor.py into results/v9_gemm; strided global attention (research/compress/ilogs_research/engine_stride.py, data/benchmarks/stride_check.py, engine_bench_stride.py) into results/v11_stride with the finetune session's held-out evals (data/agent_logs/results/heldout/s2_main_h_s*.json); lookup-table CDF weights with data/benchmarks/lut_cdf_probe.py into results/v11_lut; the int8 GEMM of ilogs-int-v2 (ilogs/engine/int_kernels.py, data/benchmarks/igemm_check.py) into results/v11_int. (9d) Sec. 10.3 (research/compress/ilogs_research/report_01b_v11.py): integer attention ilogs/engine/int_attn.py (int8 K/V, q as two int8 halves, two passes, 12-bit P from a table or the integer cubic poly=(22671, 7610, 1327), P.V as two int8 halves) checked and timed against _attn2 by data/benchmarks/iattn_check.py into results/v11_int (iattn_check.json, iattn_poly.json); per-layer KV heads research/compress/ilogs_research/engine_gkv.py (GkvEngine: pooled stand-in or trained "ilogs_kv_heads", tiles cut to 32 / G positions with empty pieces at position 0, split-K _attn2s/_attn_comb over 2,048-key chunks) with data/benchmarks/engine_bench_gkv.py (ILOGS_GKV=1/2/4, ILOGS_GSPLIT) on ilogs-lm-0.03h, enwik8 1m, 8192 and 32768, plain and spec 3 spec_adapt, into results/v11_gkv; drafters: data/benchmarks/draft_sim.py (CPU; recent, chain, vote, vote2, mg) and the GPU majority drafter research/compress/ilogs_research/gpu_draft_mg.py (EngineCoder drafter="mg", v10 spec 3 and 7 spec_adapt on pairlogs and enwik8 1m at 8192) into results/v11_draft; ilogs-gpu-v11 (ilogs-lm-0.04h, the 20-layer hybrid from the finetune run s2_l20h) against v10 with engine_bench.py spec 3 spec_adapt at 8192 and 32768 on 1m (enwik8, pairlogs) and ho4m (code, mongo), plus the report 01 Table 1 sweep (v8plain anchor, v11plain and v11ad3 at 512-8192) into results/v11_full, with held-out evals data/agent_logs/results/heldout/s2_l20h.json vs s2_main_h.json; the int-v2 coder ilogs/engine/intv2_coder.py (IntV2Engine on IntV2Fast with ring caches, int-v2 CDF bounds and block search, fused Triton CDF kernels) via data/benchmarks/engine_bench_intv2.py (ILOGS_INTV2 integer checkpoint, --model for config and tokenizer) on 1m enwik8 and pairlogs at 8192 against v10 and the E4 float model in the same job into results/v11_intv2; E9 (2 global KV heads) gate from data/agent_logs/results/v11/e9/gate.json; cross-device: data/benchmarks/intv2_mac_check.py (Mac CPU hashes of the test vector) and data/benchmarks/intv2_xdevice.py (zip on the H100 with IntV2Engine + native encode_bounds; unzip on the Mac, ssh -p 2222 home@localhost, with intv2_ref.IntV2 plus a one-token KV-cache step and ilogs/native compiled by setup.py build_ext there) into results/v11_intv2 (mac_check.json, xdevice_*.json); ilogs-gpu-v12 (EngineCoder int_model=/data20/chandan.singh/models/ilogs-int-v2-l20h/model.safetensors with ilogs-lm-0.04h for config and tokenizer) against v11plain at 8192 on 1m pairlogs/enwik8 and ho4m code plus the H100 -> Mac round trip into results/v12_int, and the report 01 Table 1 sweep (v8plain anchor, v12plain 512-8192). (10) Next experiments. Follow AGENTS.md report rules.</pre></details>
<script>function openTo(h){{const el=h&&document.getElementById(h.slice(1));if(!el)return;for(let d=el.closest("details");d;d=d.parentElement.closest("details"))d.open=true;el.scrollIntoView();}}
addEventListener("hashchange",()=>openTo(location.hash));openTo(location.hash);
document.addEventListener("click",e=>{{const a=e.target.closest('a[href^="#"]');if(a)setTimeout(()=>openTo(a.getAttribute("href")),0);}});</script>
</body></html>
"""


from ilogs_research.report_01b_plan import page  # noqa: E402  (the plan page; history_page() above is its Sec. H)


def main():
    html = page()  # built before the file is opened: page() carries blocks over from the previous file
    with open(OUT, "w") as f:
        f.write(html)
    print("wrote", OUT)
    sys.path.insert(0, os.path.join(ROOT, "data", "benchmarks"))
    from report_blocks import fix_links
    fix_links()
    subprocess.run(["python3", os.path.join(ROOT, "reports", "make_index.py")], check=True)


if __name__ == "__main__":
    main()
