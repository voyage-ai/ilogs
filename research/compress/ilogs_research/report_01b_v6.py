"""Secs. 8-9 of the history (Sec. H) of reports/01b_plan.html: ilogs-gpu-v6 and v7 (fine-tuned, pruned models with v5's coder) and the
coder without vLLM (ilogs/engine/qwen3.py, ilogs/engine/coder.py; v8 work), rendered by research/compress/ilogs_research/report_01b.py.

Reads data/benchmarks/results/{v6_full, v7_lm002, v8_engine, v8_full}. Every function returns HTML; tables and figures take
their number as argument.
"""
import json, math, os, sys

from ilogs_research.report_01b_v4 import PART, RES, dd, ok, ratio, runs

sys.path.insert(0, os.path.dirname(RES))
from svg_scatter import scatter as _scatter  # noqa: E402
from fig_tradeoff import fmt as _fmt  # noqa: E402

SEGS = (512, 1024, 2048, 4096, 8192)
LM = "02_finetune_qwen_log_compression.html"
COL = {"v5": "#00b894", "v6": "#0f4a96", "v7": "#7a2e00", "eng": "#b0127f", "engs": "#ee7fac"}  # report 01's version colours


def _u(r):
    return r["batch"]["unzip_s"]


def _z(r):
    return r["batch"]["zip_s"]


def _jobs(rs):
    return ", ".join(sorted({str(r["slurm_job"]) for r in rs if r}))


def _x(a, b):
    """Speed-up of time b over time a (a / b) as a cell suffix, blue when faster."""
    x = a / b
    return f' <span class="dd {"pos" if x >= 1 else "neg"}">({x:.2f}x)</span>'


def _gm(xs):
    return math.exp(sum(map(math.log, xs)) / len(xs))


def _nb(r):
    return sum(v["bytes"] for v in r["files"].values())


# ---------------------------------------------------------------- 8. v6 and v7 on the full benchmark
MODES = (("off", {"v5": "v5plain", "v6": "v6plain", "v7": "v7plain"}),
         ("on", {"v5": "v5n3", "v6": "v6n3x05", "v7": "v7n3x05"}))


def tab_v67(n_tab):
    V = runs("v6_full")
    if not V:
        return f'<p id=tab-{n_tab}><b>Table {n_tab}.</b> The full benchmark of v6 and v7 is running.</p>'
    body, used = [], []
    for s in sorted({k[1] for k in V}, reverse=True):
        for mode, tags in MODES:
            cells = []
            for p in PART:
                rs = {v: V.get((p, s, t)) for v, t in tags.items()}
                used += [r for r in rs.values() if r]
                ref = rs["v5"] if ok(rs["v5"]) else None
                for v in ("v5", "v6", "v7"):
                    r = rs[v]
                    cells.append("<td class=sub>running</td>" if not ok(r) else
                                 f"<td>{ratio(r):.2f}</td>" if v == "v5" or ref is None else f"<td>{ratio(r):.2f}{dd(ratio(r), ratio(ref))}</td>")
                for v in ("v5", "v6", "v7"):
                    r = rs[v]
                    cells.append("<td class=sub>running</td>" if not ok(r) else
                                 f"<td>{_u(r):.0f}</td>" if v == "v5" or ref is None else f"<td>{_u(r):.0f}{_x(_u(ref), _u(r))}</td>")
            lab = f"{s:,}" if mode == "off" else "&nbsp;&nbsp;+ spec8, eq-rounds"
            body.append(f"<tr{' class=sep2' if mode == 'off' else ''}><td style='white-space:nowrap'>{lab}</td>{''.join(cells)}</tr>")
    rt = all(r["batch"]["roundtrip"] for r in used)
    head = ("<thead><tr class=grp><th rowspan=2>segment</th>" + "".join(f"<th colspan=6>{PART[p]}</th>" for p in PART)
            + "</tr><tr>" + "<th>ratio v5</th><th>v6</th><th>v7</th><th>unzip s v5</th><th>v6</th><th>v7</th>" * 2 + "</tr></thead>")
    return (f'<table id=tab-{n_tab} class=cmp><caption><b>Table {n_tab}.</b> ilogs-gpu-v6 (ilogs-lm-0.01, 12 layers) and '
            'ilogs-gpu-v7 (ilogs-lm-0.02, 14 layers) against ilogs-gpu-v5 (Qwen3-0.6B-Base, 28 layers) on the full 1 MB benchmark '
            '(8 enwik8 slices, 6 PairLogsLong sessions, minified JSON), vLLM 0.31.0 with FP8 weights on one H100, all three in the '
            'same slurm job per segment length. Per segment length a row without speculation and a row with <code>spec8</code> and '
            '<code>eq-rounds</code> (v5 at 0.25, its setting; v6 and v7 at 0.5). Ratio: input bytes / compressed bytes (diff against '
            'v5 in the same row, blue when higher). Unzip: wall seconds for the part, model load excluded (speed-up over v5 in the '
            'same row, blue when faster). Zip times: <a href="#tab-' + str(n_tab + 1) + '">Table ' + str(n_tab + 1) + '</a>. Round trip '
            + ("exact on every input and run" if rt else "<b>failed on some run</b>") + f'. Jobs {_jobs(used)}.</caption>{head}'
            f'<tbody>{"".join(body)}</tbody></table>')


def tab_v67zip(n_tab):
    V = runs("v6_full")
    if not V:
        return ""
    body = []
    for s in sorted({k[1] for k in V}, reverse=True):
        cells = []
        for p in PART:
            rs = {v: V.get((p, s, t)) for v, t in MODES[0][1].items()}
            ref = rs["v5"]
            for v in ("v5", "v6", "v7"):
                r = rs[v]
                cells.append("<td class=sub>running</td>" if not ok(r) else f"<td>{_z(r):.1f}</td>" if v == "v5" or not ok(ref)
                             else f"<td>{_z(r):.1f}{_x(_z(ref), _z(r))}</td>")
            l5, l6 = rs["v5"], rs["v6"]
            cells.append(f"<td>{l5['load_s']:.0f} / {l6['load_s']:.0f}</td>" if ok(l5) and ok(l6) else "<td class=sub>-</td>")
        body.append(f"<tr><td>{s:,}</td>{''.join(cells)}</tr>")
    head = ("<thead><tr class=grp><th rowspan=2>segment</th>" + "".join(f"<th colspan=4>{PART[p]}</th>" for p in PART)
            + "</tr><tr>" + "<th>zip s v5</th><th>v6</th><th>v7</th><th>load s v5 / v6</th>" * 2 + "</tr></thead>")
    return (f'<table id=tab-{n_tab} class=cmp><caption><b>Table {n_tab}.</b> Zip wall seconds per part for the runs without '
            f'speculation of <a href="#tab-{n_tab - 1}">Table {n_tab - 1}</a> (same jobs; speed-up over v5, blue when faster), and '
            'the vLLM engine start (model load, CUDA graph capture; excluded from zip and unzip) of v5 and v6.</caption>'
            f'{head}<tbody>{"".join(body)}</tbody></table>')


def v67_summary():
    V = runs("v6_full")
    out = {}
    for p in PART:
        for v in ("v6", "v7"):
            g = [ratio(V[(p, s, f"{v}plain")]) / ratio(V[(p, s, "v5plain")]) for s in SEGS
                 if ok(V.get((p, s, f"{v}plain"))) and ok(V.get((p, s, "v5plain")))]
            u = [_u(V[(p, s, "v5plain")]) / _u(V[(p, s, f"{v}plain")]) for s in SEGS
                 if ok(V.get((p, s, f"{v}plain"))) and ok(V.get((p, s, "v5plain")))]
            if g:
                out[(p, v)] = dict(g=(min(g), max(g)), u=(min(u), max(u)))
    return out


SUB7 = [("v5n3x025", "v5, spec8, eq-rounds 0.25"), ("v7d48plain", "v7, no speculation"),
        ("v7d48n3x025", "v7, spec8, eq-rounds 0.25"), ("v7d48n3x05", "v7, spec8, eq-rounds 0.5"),
        ("v7d48n3x10", "v7, spec8, eq-rounds 1.0")]


def tab_v7sub(n_tab):
    V = runs("v7_lm002")
    if not V:
        return ""
    body = []
    for s in sorted({k[1] for k in V}):
        for i, (t, name) in enumerate(SUB7):
            cells = []
            for p in PART:
                r, ref = V.get((p, s, t)), V.get((p, s, "v5n3x025"))
                if not ok(r):
                    cells += ["<td class=sub>-</td>"] * 2; continue
                cells += [f"<td>{ratio(r):.2f}" + ("" if t == "v5n3x025" else dd(ratio(r), ratio(ref))) + "</td>",
                          f"<td>{_u(r):.1f}" + ("" if t == "v5n3x025" else _x(_u(ref), _u(r))) + "</td>"]
            body.append(f"<tr{' class=sep2' if i == 0 else ''}><td>{s:,}</td><td>{name}</td>{''.join(cells)}</tr>")
    head = ("<thead><tr class=grp><th rowspan=2>segment</th><th rowspan=2>run</th>" + "".join(f"<th colspan=2>{PART[p]}</th>" for p in PART)
            + "</tr><tr>" + "<th>ratio</th><th>unzip s</th>" * 2 + "</tr></thead>")
    return (f'<table id=tab-{n_tab} class=cmp><caption><b>Table {n_tab}.</b> ilogs-lm-0.02 (v7) against v5 on the first 2 '
            'inputs of each 1 MB part, vLLM on one H100, one job per segment length: the eq-rounds fraction (extra segments that '
            'zip spends on equal simulated unzip rounds) trades ratio for unzip time. Diffs and speed-ups against v5 at its own '
            f'setting (first row of each length). Jobs {_jobs(V.values())}.</caption>{head}<tbody>{"".join(body)}</tbody></table>')


# ---------------------------------------------------------------- 9. the engine
CHECKS = [("bf16", "bf16 KV cache"), ("fp8", "FP8 KV cache"), ("fp8_fuse", "FP8 KV, fused norms and SiLU"),
          ("fp8_fuse_split", "FP8 KV, fused, split-K GEMMs")]


def tab_check(n_tab):
    rows = []
    for k, name in CHECKS:
        f = os.path.join(RES, "v8_engine", f"engine_check_ilogs-lm-0.02_{k}.json")
        if not os.path.exists(f):
            continue
        r = json.load(open(f))
        sp = {(x["S"], x["P"], x["rows_per_slot"]): x["graph_ms"] for x in r.get("speed", [])}
        cells = "".join(f"<td>{sp[c]:.2f}</td>" if c in sp else "<td class=sub>-</td>"
                        for c in ((170, 256, 1), (170, 1024, 1), (64, 4096, 1), (170, 1024, 8), (64, 4096, 8)))
        rows.append(f"<tr><td>{name}</td><td>{r['plain_rows_differing']} / {r['verify_rows_differing']} of {r['rows_checked']:,}</td>"
                    f"<td>{r['nll_engine']:.4f}</td>{cells}</tr>")
    if not rows:
        return ""
    head = ("<thead><tr class=grp><th rowspan=2>engine</th><th rowspan=2>rows differing (decode / verify)</th><th rowspan=2>NLL</th>"
            "<th colspan=3>ms per decode step (1 row per segment)</th><th colspan=2>ms per verify step (8 rows)</th></tr><tr>"
            "<th>170 &times; 256</th><th>170 &times; 1,024</th><th>64 &times; 4,096</th><th>170 &times; 1,024</th><th>64 &times; 4,096</th></tr></thead>")
    return (f'<table id=tab-{n_tab} class=cmp><caption><b>Table {n_tab}.</b> Exactness and step time of the engine '
            '(<code>ilogs/engine/qwen3.py</code>, ilogs-lm-0.02, bf16 weights) by <code>data/benchmarks/engine_check.py</code> on one H100. '
            'Rows differing: logits rows of 4 segments of 600 tokens computed one token per call (decode) and 1 to 8 tokens per '
            'call (verify, random), each compared bit for bit with the same rows computed in one forward (zip); 0 means zip and '
            'unzip see the same logits. NLL: nats per token on the first segment (transformers in bf16: 2.3218). Step: one '
            'forward plus the LM head as a CUDA graph for S segments at context P (S &times; P), median of 20, random KV cache; '
            f'not the coder.</caption>{head}<tbody>{"".join(rows)}</tbody></table>')


GEMM_NAMES = {(4096, 1024): "qkv (4,096 &times; 1,024)", (6144, 1024): "gate-up (6,144 &times; 1,024)",
              (1024, 2048): "o (1,024 &times; 2,048)", (1024, 3072): "down (1,024 &times; 3,072)"}


def tab_gemm(n_tab):
    f = os.path.join(RES, "v8_engine", "gemm_chunk_check.json")
    if not os.path.exists(f):
        return ""
    from ilogs.engine.qwen3 import gemm_plan
    R = {(r["N"], r["K"], r["M"]): r for r in json.load(open(f))}
    Ms = (64, 256, 1024, 2048)
    body = []
    for (N, K), name in GEMM_NAMES.items():
        cells = []
        for M in Ms:
            r = R.get((N, K, M))
            if r is None:
                cells += ["<td class=sub>-</td>"] * 2; continue
            pl = gemm_plan(N, K, M)
            t = r["split_ms"] if pl == "split" else r["chunk%d_%d_%d_%d_%d" % pl][1]
            kind = "split" if pl == "split" else ("chunked" if pl[0] == 0 else "chunked, one loop") + f" {pl[1]}&times;{pl[2]}"
            cells += [f"<td>{1000 * r['plain_ms']:.0f}</td>", f"<td>{1000 * t:.0f}{_x(r['plain_ms'], t)} <span class=sub>{kind}</span></td>"]
        body.append(f"<tr><td>{name}</td>{''.join(cells)}</tr>")
    same = all(v[0] for r in R.values() for k, v in r.items() if k.startswith("chunk") and v[0] is not None)
    head = ("<thead><tr class=grp><th rowspan=2>weight (N &times; K)</th>" + "".join(f"<th colspan=2>M = {m:,} rows</th>" for m in Ms)
            + "</tr><tr>" + "<th>one sum &micro;s</th><th>K chunks &micro;s</th>" * len(Ms) + "</tr></thead>")
    return (f'<table id=tab-{n_tab} class=cmp><caption><b>Table {n_tab}.</b> GEMM time per call (&micro;s, in a CUDA graph of '
            '20 calls, H100) of the engine&rsquo;s weights: one fp32 sum over K (the first engine bytes) against summing fixed K '
            'chunks (2 for K = 1,024, 4 otherwise) from zero and adding them in order, the kernel picked per M by '
            '<code>gemm_plan</code> (split-K with a reduction, a chunked kernel, or its one-loop form; speed-up in parentheses, '
            'blue when faster). All chunked kernels and tile sizes give the same bits as split-K for every M '
            f'({"checked" if same else "<b>not</b> the same"} at M = 8 to 4,096), so the kernel may depend on M; one sum may not, '
            'because its rows would differ from a split-K row. <code>data/benchmarks/gemm_chunk_check.py</code>.</caption>'
            f'{head}<tbody>{"".join(body)}</tbody></table>')


SUBE = [("vllm", "v7d48plain", 0, "vLLM, no speculation"), ("vllm", "v7d48n3x05", 8, "vLLM, spec8, eq-rounds 0.5"),
        ("vllm", "v7d48n3x10", 8, "vLLM, spec8, eq-rounds 1.0"),
        ("eng", "v8graph", 0, "engine, bf16 KV"), ("eng", "v8ffb", 0, "engine, FP8 KV, fused"),
        ("eng", "v8sg", 0, "engine, FP8 KV, fused, split-K"), ("eng", "v8ffn3x0", 3, "engine, spec3"),
        ("eng", "v8ffn3x025", 3, "engine, spec3, eq-rounds 0.25"), ("eng", "v8ffn3x05b", 3, "engine, spec3, eq-rounds 0.5"),
        ("eng", "v8sgn3x05", 3, "engine, spec3, eq-rounds 0.5, split-K"), ("eng", "v8ffn3x05", 7, "engine, spec7, eq-rounds 0.5"),
        ("eng", "v8sgn3x05", 2, "engine, spec2, eq-rounds 0.5, split-K &dagger;"), ("eng", "v8sgn3x05c", 3, "engine, spec3, eq-rounds 0.5, split-K &dagger;"),
        ("eng", "v8sgn3x05", 4, "engine, spec4, eq-rounds 0.5, split-K &dagger;"), ("eng", "v8sgn3x075", 3, "engine, spec3, eq-rounds 0.75, split-K &dagger;")]


def _runs_spec(exp):
    """runs() keyed also by speculation depth (the n3 sweep used one tag for spec3 and spec7)."""
    import glob
    out = {}
    for f in glob.glob(os.path.join(RES, exp, "*.json")):
        r = json.load(open(f))
        if "batch" in r:
            out[(r["part"], r["segment"], r["tag"], r.get("spec", 0))] = r
    return out


def tab_sub(n_tab):
    V7, V8 = runs("v7_lm002"), _runs_spec("v8_engine")
    if not V8:
        return ""
    body, used = [], []
    for s in (2048, 8192):
        for i, (src, t, sp, name) in enumerate(SUBE):
            cells, any_ = [], False
            for p in PART:
                ref = V7.get((p, s, "v7d48plain"))
                r = V7.get((p, s, t)) if src == "vllm" else V8.get((p, s, t, sp))
                if not ok(r):
                    cells += ["<td class=sub>-</td>"] * 3; continue
                any_ = True; used.append(r)
                cells += [f"<td>{ratio(r):.2f}" + (dd(ratio(r), ratio(ref)) if ok(ref) and r is not ref else "") + "</td>",
                          f"<td>{_z(r):.1f}</td>",
                          f"<td>{_u(r):.1f}" + (_x(_u(ref), _u(r)) if ok(ref) and r is not ref else "") + "</td>"]
            if any_:
                body.append(f"<tr{' class=sep2' if i == 0 else ''}><td>{s:,}</td><td>{name}</td>{''.join(cells)}</tr>")
    head = ("<thead><tr class=grp><th rowspan=2>segment</th><th rowspan=2>coder</th>" + "".join(f"<th colspan=3>{PART[p]}</th>" for p in PART)
            + "</tr><tr>" + "<th>ratio</th><th>zip s</th><th>unzip s</th>" * 2 + "</tr></thead>")
    return (f'<table id=tab-{n_tab} class=cmp><caption><b>Table {n_tab}.</b> The engine against vLLM with the same model '
            '(ilogs-lm-0.02) and the same coder settings (dedup 48 / 192, hoist, columnar copies, frame2) on the first 2 inputs '
            'of each 1 MB part, one H100. Wall seconds per part, model load excluded (vLLM about 40 s, the engine about 2 s). '
            'Diffs and speed-ups against vLLM without speculation at the same length (blue: higher ratio or faster). These runs '
            'come from several jobs, so times compare only roughly; the split-K rows and the rows just above them ran in the '
            f'same job, and so did the rows marked &dagger; (speculation depth: the same bytes, only the speed changes). Every round trip is exact. Jobs {_jobs(used)}.</caption>{head}<tbody>{"".join(body)}</tbody></table>')


FULL = [("v7plain", "vLLM v7, no speculation"), ("v7n3x05", "vLLM v7, spec8, eq-rounds 0.5"),
        ("v8plain", "v8, no speculation"), ("v8s3n3x0", "v8, spec3"), ("v8s3n3x05", "v8, spec3, eq-rounds 0.5")]


def tab_full(n_tab):
    V = runs("v8_full")
    if not V:
        return (f'<p id=tab-{n_tab}><b>Table {n_tab}.</b> The engine against vLLM v7 on the full 1 MB benchmark, in the same '
                'job per segment length, is running.</p>')
    body, used = [], []
    for s in sorted({k[1] for k in V}, reverse=True):
        for i, (t, name) in enumerate(FULL):
            cells = []
            for p in PART:
                r, ref = V.get((p, s, t)), V.get((p, s, "v7plain"))
                if not ok(r):
                    cells += ["<td class=sub>running</td>"] * 3; continue
                used.append(r)
                cells += [f"<td>{ratio(r):.2f}" + (dd(ratio(r), ratio(ref)) if ok(ref) and t != "v7plain" else "") + "</td>",
                          f"<td>{_z(r):.1f}" + (_x(_z(ref), _z(r)) if ok(ref) and t != "v7plain" else "") + "</td>",
                          f"<td>{_u(r):.1f}" + (_x(_u(ref), _u(r)) if ok(ref) and t != "v7plain" else "") + "</td>"]
            body.append(f"<tr{' class=sep2' if i == 0 else ''}><td>{s:,}</td><td>{name}</td>{''.join(cells)}</tr>")
    rt = all(r["batch"]["roundtrip"] for r in used)
    head = ("<thead><tr class=grp><th rowspan=2>segment</th><th rowspan=2>coder</th>" + "".join(f"<th colspan=3>{PART[p]}</th>" for p in PART)
            + "</tr><tr>" + "<th>ratio</th><th>zip s</th><th>unzip s</th>" * 2 + "</tr></thead>")
    return (f'<table id=tab-{n_tab} class=cmp><caption><b>Table {n_tab}.</b> ilogs-gpu-v8, the engine (FP8 KV cache, fused kernels, '
            'split-K GEMMs, bf16 weights) against vLLM (FP8 weights) with ilogs-lm-0.02 and v7&rsquo;s coder settings on the full '
            '1 MB benchmark, one H100, all five runs in the same slurm job per segment length. Wall seconds per part, model load '
            'excluded; diffs and speed-ups against vLLM without speculation in the same job (blue: higher ratio or faster). '
            'Round trip ' + ("exact on every input and run" if rt else "<b>failed on some run</b>")
            + f'. Jobs {_jobs(used)}.</caption>{head}<tbody>{"".join(body)}</tbody></table>')


def fig_full(n_fig, n_tab_v67, n_tab_full):
    V6, V8 = runs("v6_full"), runs("v8_full")
    series = [("v5", V6, ("v5plain", "v5n3"), "ilogs-gpu-v5 (vLLM)"), ("v6", V6, ("v6plain", "v6n3x05"), "ilogs-gpu-v6 (vLLM)"),
              ("v7", V6, ("v7plain", "v7n3x05"), "ilogs-gpu-v7 (vLLM)"), ("eng", V8, ("v8plain",), "ilogs-gpu-v8 (engine)"),
              ("engs", V8, ("v8s3n3x0", "v8s3n3x05"), "ilogs-gpu-v8, spec3 (eq-rounds 0 or 0.5)")]
    pts = []
    for key, V, tags, name in series:
        for s in SEGS:
            cand = []
            for t in tags:
                rs = [V.get((p, s, t)) for p in PART]
                if all(ok(r) for r in rs):
                    cand.append((sum(_u(r) / _nb(r) for r in rs) / len(rs) * 1e9, _gm([ratio(r) for r in rs]), t))
            for u, r, t in cand:
                pts.append(dict(label=None, x=u, y=r, color=COL[key], group=(key, t), gord=s, glabel=None, gcolor=COL[key],
                                gdash=key in ("eng", "engs") and False, hollow=("n3" in t), star=False,
                                tip=f"{name}, {t}, {s:,}-token segments: ratio {r:.2f}, unzip about {_fmt(u)} per GB"))
    if not pts:
        return ""
    panel = _scatter(pts, "Unzip", "Unzip time per GB (1 GPU, estimated, model load excluded)", "compression ratio (higher is better)",
                     None, 0.5, W=760, H=380, xfmt=_fmt)
    leg = "".join(f'<span style="display:inline-flex;align-items:center;gap:5px;margin-right:14px;font-size:13px;color:var(--text-2)">'
                  f'<i style="width:10px;height:10px;border-radius:50%;background:{COL[k]};display:inline-block"></i>{n}</span>'
                  for k, _, _, n in series if any(p["color"] == COL[k] for p in pts))
    return (f'<figure id=fig-{n_fig}><figcaption>Fig. {n_fig}. Compression ratio against estimated unzip time per GB on the '
            f'full 1 MB benchmark: v5, v6 and v7 with vLLM (<a href="#tab-{n_tab_v67}">Table {n_tab_v67}</a>) and the engine with '
            f'ilogs-lm-0.02 as ilogs-gpu-v8 (<a href="#tab-{n_tab_full}">Table {n_tab_full}</a>).</figcaption><div class=sub>y: geometric mean '
            'ratio of enwik8 and PairLogsLong; x: mean unzip time per byte of the two parts scaled to 10<sup>9</sup> bytes, log '
            'scale. One line per coder and setting joins its segment lengths (512 to 8,192 tokens; longer: higher ratio); filled '
            'dots without speculation, rings with <code>eq-rounds</code>. vLLM curves and engine curves come from different jobs '
            '(same GPU type). Hover for values.</div>'
            f'<div style="margin:.2rem 0">{leg}</div>{panel}</figure>')


def eng_summary():
    """Engine vs vLLM numbers for the summary: the full benchmark when it is in, else the 2-input subsets."""
    V = runs("v8_full")
    full = []
    for s in SEGS:
        for p in PART:
            a, b = V.get((p, s, "v7plain")), V.get((p, s, "v8plain"))
            if ok(a) and ok(b):
                full.append((s, p, _u(a) / _u(b), ratio(b) / ratio(a), _z(a) / _z(b)))
    return full


def section(n0, n_fig, R01):
    """(summary sentence, HTML) of Secs. 8-9; tables n0 .. n0 + 6, figure n_fig."""
    S = v67_summary()
    V6 = runs("v6_full")
    t = dict(v67=n0, zip=n0 + 1, sub7=n0 + 2, check=n0 + 3, gemm=n0 + 4, sub=n0 + 5, full=n0 + 6)

    def rng(p, v, k, f="{:+.1f}%", pct=True):
        if (p, v) not in S:
            return "?"
        a, b = S[(p, v)][k]
        a, b = (100 * (a - 1), 100 * (b - 1)) if pct else (a, b)
        A, B = f.format(a), f.format(b)
        return A if A == B else f"{A} to {B}"
    u6 = rng("pairlogs", "v6", "u", "{:.2f}x", False)
    full = eng_summary()
    if full:
        sp = [x[2] for x in full]; dr = [100 * (x[3] - 1) for x in full]
        eng = (f"ilogs-gpu-v8 (<a href=\"#sec-9\">Sec. 9</a>), v7 without vLLM, unzips the full benchmark {min(sp):.2f}x to "
               f"{max(sp):.2f}x faster than vLLM with the same model in the same jobs, at {min(dr):+.1f}% to {max(dr):+.1f}% "
               f"ratio; zip is {min(x[4] for x in full):.2f}x to {max(x[4] for x in full):.2f}x as fast, slowest at long segments "
               f"(<a href=\"#tab-{t['full']}\">Table {t['full']}</a>)")
    else:
        eng = (f"Without vLLM, the engine of <a href=\"#sec-9\">Sec. 9</a> writes the same ratio as vLLM within 0.4% and, on the "
               f"first 2 inputs, unzips 1.36x to 1.70x faster at equal ratio (<a href=\"#tab-{t['sub']}\">Table {t['sub']}</a>); "
               "the full benchmark is running")
    summ = (f"ilogs-gpu-v6 (<a href=\"#sec-8\">Sec. 8</a>) swaps in ilogs-lm-0.01, a 12-layer fine-tuned prune of Qwen3-0.6B-Base: "
            f"without speculation it unzips PairLogsLong {u6} as fast as v5 in the same jobs (faster from 1,024 tokens on) for "
            f"{rng('pairlogs', 'v6', 'g')} ratio ({rng('enwik8', 'v6', 'g')} on enwik8); ilogs-gpu-v7 (14 layers) recovers "
            f"part of the ratio ({rng('pairlogs', 'v7', 'g')} and {rng('enwik8', 'v7', 'g')}; <a href=\"#tab-{t['v67']}\">Table "
            f"{t['v67']}</a>). {eng}. ")
    # numbers for the text
    def g(p, s, tag):
        r = V6.get((p, s, tag))
        return r if ok(r) else None
    sp8 = []
    for s in (2048, 8192):
        a, b = g("pairlogs", s, "v6plain"), g("pairlogs", s, "v6n3x05")
        if a and b:
            sp8.append(f"{_u(a):.0f} s without and {_u(b):.0f} s with speculation at {s:,} tokens")
    html = f"""
<h2 id=sec-8>8. ilogs-gpu-v6 and ilogs-gpu-v7: fine-tuned, pruned models</h2>
<ul>
<li><b>Models</b> (finetune session, <a href="{LM}">report 02</a>): ilogs-lm-0.01 keeps 12 of Qwen3-0.6B-Base&rsquo;s 28
layers, ilogs-lm-0.02 keeps 14 (376M parameters); both are fine-tuned on agent logs and FineWeb-Edu and healed by
distillation from the full model, with Qwen3&rsquo;s tokenizer and 8,192-token training length. vLLM loads them in FP8 as
before.</li>
<li><b>ilogs-gpu-v6</b> = v5 with ilogs-lm-0.01, <code>dedup</code> thresholds M = 48 and 192 near (with this model they beat
v5&rsquo;s &ldquo;auto&rdquo;: PairLogsLong +3-4% on the 2-input subsets), and <code>eq-rounds</code> 0.5 when speculation is
on; hoist, columnar copies, frame2 and spec8 stay. <b>ilogs-gpu-v7</b> is the same with ilogs-lm-0.02.</li>
<li><b>Full benchmark</b> (<a href="#tab-{t['v67']}">Table {t['v67']}</a>): the pruned models lose ratio everywhere, more on
enwik8 (outside the fine-tuning data) and at short segments, and unzip faster without speculation, most at long segments where
v5 is slowest. Speculation pays less than with v5 at short segments: v6 on PairLogsLong takes {"; ".join(sp8) or "(running)"}.
Zip is 1.1x to 1.4x faster (<a href="#tab-{t['zip']}">Table {t['zip']}</a>).</li>
<li><b>v7 against v6:</b> two more layers give back {rng('pairlogs', 'v7', 'g')} ratio on PairLogsLong against v5 (v6:
{rng('pairlogs', 'v6', 'g')}) for 0.9x to 1.0x of v6&rsquo;s unzip speed. On the subsets the eq-rounds fraction moves
lm-0.02 along a ratio and unzip-time curve (<a href="#tab-{t['sub7']}">Table {t['sub7']}</a>).</li>
<li><b>Not in v6:</b> the draft head trained with ilogs-lm-0.01 (<code>research/compress/ilogs_research/gpu_head.py</code>, coder option
<code>draft_head</code>) cuts speculative rounds 1.25x but costs about 3 ms per round in vLLM, so it does not pay yet. The
vLLM scheduler is about 42% of unzip host time with the small model, which is what <a href="#sec-9">Sec. 9</a> removes.</li>
</ul>
{tab_v67(t['v67'])}
{tab_v67zip(t['zip'])}
<details class=more><summary>The eq-rounds fraction with ilogs-lm-0.02 on the first 2 inputs (<a href="#tab-{t['sub7']}">Table {t['sub7']}</a>)</summary>
{tab_v7sub(t['sub7'])}</details>

<h2 id=sec-9>9. ilogs-gpu-v8: a coder without vLLM</h2>
<p>With the smaller models, vLLM&rsquo;s host work, not the GPU, sets the unzip time. <code>ilogs/engine/qwen3.py</code> runs
ilogs-lm-0.02 (Qwen3 layout) with its own Triton kernels and <code>ilogs/engine/coder.py</code> drives zip and unzip with
v5&rsquo;s coder kernels (fused CDF, GPU range decoder, GPU n-gram drafter). <b>ilogs-gpu-v8</b> (<code>research/compress/ilogs_research/versions.py</code>) is this engine with v7&rsquo;s model and coder settings, FP8 KV cache, fused kernels and split-K GEMMs; hyperparameters: segment length, drafts per step (0, 2 or 3; speed only) and <code>eq-rounds</code> (0.5 by default, as in v6 and v7).</p>
<ul>
<li><b>Exact by construction:</b> every GEMM has a fixed tile configuration per weight shape, and attention works on tiles of
8 consecutive positions of one segment with keys read in blocks of 64 in a fixed order, so a row&rsquo;s logits do not depend on
how many rows run with it. Zip (all rows at once), plain unzip (one row per segment) and speculative verify (1 to 8 rows) give
the same bits (<a href="#tab-{t['check']}">Table {t['check']}</a>); the KV cache can then be FP8 (quantized when written, read
the same way by zip and unzip), which vLLM&rsquo;s FlashAttention could not do exactly.</li>
<li><b>No host in the loop:</b> one unzip step (gather, forward, LM head, CDF, range decode, draft check) is one CUDA graph per
row bucket; without speculation the host knows when each segment ends and never waits; with speculation it replays 16 steps,
then reads which segments are done. Model load takes about 2 s (vLLM: about 40 s).</li>
<li><b>Where the time goes:</b> plain unzip at 2,048 tokens is mostly attention reading the KV cache (14 layers &times; 8 KV
heads &times; 128 &times; 2 bytes in FP8 = 28.7 KB per token: about 14 TB, 4.8 s at 3 TB/s, of 8.7 s on PairLogsLong). FP8 KV
gives 1.25x to 1.33x per step for 0.3% to 0.4% ratio; fused norms and SiLU 1.05x.</li>
<li><b>Split-K GEMMs:</b> with few rows the weight GEMMs leave most SMs idle; summing K in fixed chunks lets a GEMM split over
K at small M and use one-launch chunked kernels at large M with the same bits (<a href="#tab-{t['gemm']}">Table {t['gemm']}</a>):
plain unzip 1.04x to 1.11x faster; speculative unzip 1.05x faster at 8,192 tokens and unchanged at 2,048, where its verify steps have about 1,200 rows.</li>
<li><b>Against vLLM</b> on the subsets (<a href="#tab-{t['sub']}">Table {t['sub']}</a>): the same ratio within 0.4% and 1.4x to
1.7x faster unzip at each setting; the number of drafts changes only the speed (2 are best at 2,048 tokens, 2 or 3 at 8,192; 7 are slowest), and speculation
pays mainly through eq-rounds, which costs ratio: at 2,048 tokens without eq-rounds it is slower than plain unzip. The full benchmark in the
same jobs: <a href="#tab-{t['full']}">Table {t['full']}</a> and <a href="#fig-{n_fig}">Fig. {n_fig}</a>.</li>
<li><b>Zip is slower at long segments:</b> the engine&rsquo;s zip attention reads every key once per tile of 8 query
positions, about L / 8 times per segment of L tokens, and its large-M GEMMs use the slower chunked kernels; next step: prefill
tiles of more positions, which should keep the bits (as larger GEMM tiles did) and must be checked like
<a href="#tab-{t['check']}">Table {t['check']}</a>.</li>
</ul>
{tab_check(t['check'])}
<details class=more><summary>GEMM kernels with the same bits for every row count (<a href="#tab-{t['gemm']}">Table {t['gemm']}</a>)</summary>
{tab_gemm(t['gemm'])}</details>
{tab_sub(t['sub'])}
{tab_full(t['full'])}
{fig_full(n_fig, t['v67'], t['full'])}
"""
    return summ, html
