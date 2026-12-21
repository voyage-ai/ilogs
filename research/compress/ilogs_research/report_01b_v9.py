"""Report 01b Sec. 10: toward ilogs-gpu-v9 (speedups that carry over to other GPUs, e.g. a MacBook).

Reads: results/v8_prof (per-kernel unzip step profile of v8), results/v8_full (steps per run), results/v8_engine
(engine_check step times), results/v9_probe (KV cache precision and per-input vocabulary, data/benchmarks/v9_probe.py),
results/v6_head (GPU draft head timing) and the lm-0.02 draft head's results.json (finetune session).
"""
import glob, json, math, os

from ilogs_research.report_01b_v4 import PART, RES, dd, ratio, runs

HEAD = "/data20/chandan.singh/models/ilogs-lm-0.02/draft/results.json"
CATS = [("attention (KV reads)", lambda k: k == "_attn"),
        ("GEMMs (layers and LM head)", lambda k: k.startswith("_gemm") or k == "_split_reduce"),
        ("RoPE, KV cache write", lambda k: k == "_qk_rope_cache"),
        ("norms, activation", lambda k: k in ("_rmsnorm", "_silu_mul")),
        ("coder (CDF, range coder) and PyTorch ops", lambda k: True)]
MODES = [("bf16", "bf16 (2 bytes)", 2.0), ("fp8", "FP8 e4m3, as v8 (1 byte)", 1.0),
         ("int8_g128", "int8, 1 scale per 128 (1.02)", 1 + 2 / 128), ("int6_g32", "int6, 1 scale per 32 (0.81)", 0.75 + 2 / 32),
         ("k8v4_g32", "K int8 + V int4, 1 scale per 32 (0.78)", (1 + 2 / 32 + 0.5 + 2 / 32) / 2),
         ("k4v8_g32", "K int4 + V int8, 1 scale per 32 (0.78)", (1 + 2 / 32 + 0.5 + 2 / 32) / 2),
         ("int4_g32", "int4, 1 scale per 32 (0.56)", 0.5 + 2 / 32), ("int4_g128", "int4, 1 scale per 128 (0.52)", 0.5 + 2 / 128)]


def _prof():
    out = {}
    for s in (2048, 8192):
        f = os.path.join(RES, "v8_prof", f"pairlogs_1m_first2__seg{s}_min_plainprof__ilogs-lm-0.02@eng.json")
        if os.path.exists(f):
            out[s] = json.load(open(f))["engine_stats"]
    return out


def _cat(prof):
    c = {n: 0.0 for n, _ in CATS}
    for k, v in prof.items():
        c[next(n for n, f in CATS if f(k))] += v
    return c


def tab_prof(n_tab):
    P = _prof()
    rows = ""
    tot = {s: sum(P[s]["prof"].values()) for s in P}
    cs = {s: _cat(P[s]["prof"]) for s in P}
    for n, _ in CATS:
        rows += f"<tr><td>{n}</td>" + "".join(f"<td>{cs[s][n]:.2f}</td><td>{100 * cs[s][n] / tot[s]:.0f}%</td>" for s in P) + "</tr>"
    rows += "<tr class=mean><td>total</td>" + "".join(f"<td>{tot[s]:.2f}</td><td>100%</td>" for s in P) + "</tr>"
    rows += "<tr><td>measured unzip GPU time / steps</td>" + "".join(
        f"<td>{1000 * P[s]['unzip_gpu_s'] / P[s]['unzip_steps']:.2f}</td><td>{P[s]['slots']} slots</td>" for s in P) + "</tr>"
    head = "<tr class=grp><th rowspan=2>kernels</th>" + "".join(f"<th colspan=2 style=\"text-align:center\">{s:,}-token segments</th>" for s in P) + "</tr><tr>" + \
        "<th>ms / step</th><th>share</th>" * len(P) + "</tr>"
    return (f'<table id=tab-{n_tab}><caption><b>Table {n_tab}.</b> Where a v8 unzip step goes: GPU time per kernel group in ms '
            'per step (torch profiler, mean of 16 CUDA-graph steps at the middle of the segment, plain unzip without drafts) on the '
            'first 2 PairLogsLong inputs (1 MB each), one H100, job 2662584. Attention is the share that reads the KV cache: every '
            'step reads each segment&rsquo;s whole cache once, 28.7 KB per context token (14 layers &times; 8 KV heads &times; 128 '
            '&times; K and V in FP8).</caption><thead>' + head + f'</thead><tbody>{rows}</tbody></table>')


def _probe():
    out = {}
    for p in PART:
        f = os.path.join(RES, "v9_probe", f"{p}.json")
        if os.path.exists(f):
            out[p] = json.load(open(f))
    return out


def tab_kv(n_tab):
    Q = _probe()
    segs = ["2048", "8192"]
    head = "<tr class=grp><th rowspan=2>KV cache (bytes per value)</th>" + "".join(f"<th colspan=2 style=\"text-align:center\">{PART[p]}</th>" for p in Q) + \
        "</tr><tr>" + "".join(f"<th>{int(s):,}</th>" for p in Q for s in segs) + "</tr>"
    rows = ""
    for m, lab, _ in MODES:
        cls = " class=ref" if m == "fp8" else ""
        cells = ""
        for p in Q:
            for s in segs:
                r = Q[p]["seg"][s]["results"]
                b, b0 = r[m]["bits_per_token"], r["fp8"]["bits_per_token"]
                cells += f"<td>{b:.3f}{'' if m == 'fp8' else dd(1 / b, 1 / b0, 1)}</td>"
        rows += f"<tr{cls}><td>{lab}</td>{cells}</tr>"
    rows += "<tr class=sep><td colspan=5></td></tr><tr><td>per-input vocabulary (FP8 cache): bits saved</td>" + "".join(
        f"<td>{Q[p]['vocab']['bits_saved_per_token'][s]:.3f}{dd(1 / (Q[p]['seg'][s]['results']['fp8']['bits_per_token'] - Q[p]['vocab']['bits_saved_per_token'][s]), 1 / Q[p]['seg'][s]['results']['fp8']['bits_per_token'], 1)}</td>"
        for p in Q for s in segs) + "</tr>"
    rows += "<tr><td>distinct tokens per 1 MB input (all inputs)</td>" + "".join(
        f"<td colspan=2>{min(Q[p]['vocab']['distinct_per_input'].values()):,} to {max(Q[p]['vocab']['distinct_per_input'].values()):,} "
        f"({Q[p]['vocab']['distinct_union']:,})</td>" for p in Q) + "</tr>"
    toks = {p: sum(Q[p]["seg"]["2048"]["results"]["fp8"]["tokens"] for _ in [0]) for p in Q}
    return (f'<table id=tab-{n_tab}><caption><b>Table {n_tab}.</b> Ratio cost of a smaller KV cache and gain of a per-input '
            'vocabulary for ilogs-lm-0.02: teacher-forced bits per token (lower is better) on about '
            f'{min(toks.values()):,} tokens per part and segment length (segments of the 1 MB inputs, minified, without dedup and hoist, '
            'so only differences count), Hugging Face transformers in bf16. K is rounded after RoPE and V after its projection, as '
            'the engine caches them; integers are symmetric with one fp16 scale per group of a head&rsquo;s values. Parentheses: '
            'ratio change against the FP8 cache of v8 (shaded; blue = higher ratio). Vocabulary rows: coding each input over the '
            'tokens it uses, renormalized (before the 4 to 6 KB the token list costs in the header); in parentheses the ratio gain. '
            'Job 2662607, one H100, 1.2 min (<code>data/benchmarks/v9_probe.py</code>).</caption><thead>' + head +
            f'</thead><tbody>{rows}</tbody></table>')


def _head():
    if not os.path.exists(HEAD):
        return None
    h = json.load(open(HEAD))["history"][-1]
    return {p: h[k]["accept_len"] for p, k in (("pairlogs", "pairlogs_long2"), ("enwik8", "enwik8_long2"))}


def _ngram():
    """Tokens per round of v8's n-gram drafts at 8,192 (eq-rounds 0): plain steps / spec3 steps."""
    V = runs("v8_full")
    out = {}
    for p in PART:
        a, b = V.get((p, 8192, "v8plain")), V.get((p, 8192, "v8s3n3x0"))
        if a and b:
            out[p] = (a["engine_stats"]["unzip_steps"] / b["engine_stats"]["unzip_steps"], a["batch"]["unzip_s"], b["batch"]["unzip_s"])
    return out


def head_est():
    """Projected unzip time per token at 8,192 tokens with the learned head: (verify step + head) / tokens per round."""
    P, A = _prof(), _head()
    if 8192 not in P or not A:
        return None
    step = 1000 * P[8192]["unzip_gpu_s"] / P[8192]["unzip_steps"]
    ver = 1.3 * step  # 8 rows per segment: 1.2x (64 slots, 4,096 context) to 1.8x (170 slots, 1,024) a plain step (engine_check)
    hd = 4.7  # ms per 8-draft round at 170 rows, W 1,024 (results/v6_head: 4.1 and 5.3 ms for the two heads)
    return {p: dict(tokens=1 + a, ms_token=(ver + hd) / (1 + a), x=step / ((ver + hd) / (1 + a))) for p, a in A.items()}, step, ver, hd


CTXP = [("pairlogs", "PairLogsLong"), ("enwik8", "enwik8"), ("code", "code (held out)"), ("mongo", "MongoDB (held out)")]
BUCKETS = ["0-512", "512-1k", "1k-2k", "2k-4k", "4k-8k", "8k-16k", "16k-32k"]


def tab_ctx(n_tab):
    C = {}
    for m in ("Qwen3-0.6B-Base", "ilogs-lm-0.02", "ctx_pilot14"):
        f = os.path.join(RES, "v9_ctx", f"{m}.json")
        if os.path.exists(f):
            C[m] = json.load(open(f))
    if len(C) < 2:
        return ""
    rows = ""
    for p, lab in CTXP:
        for m in C:
            b = C[m]["parts"][p]["bits"]
            ref = C["Qwen3-0.6B-Base"]["parts"][p]["bits"]
            cells = "".join(f"<td>{x:.2f}{'' if m == 'Qwen3-0.6B-Base' else dd(1 / x, 1 / r, 0)}</td>" for x, r in zip(b, ref))
            n = len(C[m]["parts"][p]["inputs"])
            rows += (f"<tr{' class=ref' if m == 'Qwen3-0.6B-Base' else ''}><td>{lab} ({n})</td><td>{m}</td>{cells}</tr>")
    head = "<tr><th>part (inputs)</th><th>model</th>" + "".join(f"<th>{b}</th>" for b in BUCKETS) + "</tr>"
    return (f'<table id=tab-{n_tab}><caption><b>Table {n_tab}.</b> Does the model use long context? Teacher-forced bits per token '
            '(lower is better) by position in one 32,768-token segment per input (the first 32,768 tokens, minified; no dedup or '
            'hoist), for the unpruned Qwen3-0.6B-Base (shaded), ilogs-lm-0.02 and ctx_pilot14 (lm-0.02&rsquo;s 14 layers healed '
            'again for 2,000 steps on units of 512 to 32,768 tokens; finetune job 2662924, 0.9 node-hours; a long-context test, '
            'not a candidate). Parentheses: ratio change against the base at that position (blue = better than the base). Code (numpy, sympy, pandas and networkx sources) and MongoDB sample '
            'documents are held out: neither is in the fine-tuning mix. Few inputs per part and one segment each, so single '
            'buckets are noisy; the pattern is what counts. Jobs 2662623 and 2663003, one H100, 1.1 min each (<code>data/benchmarks/ctx_probe.py</code>).'
            f'</caption><thead>{head}</thead><tbody>{rows}</tbody></table>')


def tab_zip(n_tab):
    A = os.path.join(RES, "v9_zip", "zip_attn_check.json")
    B = os.path.join(RES, "v9_zip", "attn_multi_check.json")
    if not os.path.exists(A):
        return ""
    a = json.load(open(A))
    V = {}
    for f in glob.glob(os.path.join(RES, "v9_zip", "*@eng.json")):
        r = json.load(open(f)); V[(r["part"], r["segment"], r["tag"])] = r
    rows = ""
    for r in a["attn"]:
        rows += (f"<tr{' class=ref' if r['qt'] == 8 else ''}><td>attention, tiles of {r['qt']} positions (one layer)</td>"
                 f"<td>{r['ms_one_layer']:.1f} ms</td><td>{r['rows_differing']:,} of {r['rows']:,}</td></tr>")
    if os.path.exists(B):
        b = json.load(open(B))
        for k, v in b.items():
            if k.startswith("multi_") and "ms" in v:
                ns, w = k.split("_")[1][4:], k.split("_")[2][1:]
                rows += (f"<tr><td>attention, {int(ns) * 16} positions as {ns} batched dots of 16 ({w} warps)</td>"
                         f"<td>{v['ms']:.1f} ms</td><td>{v['rows_differing']:,} of {b['engine_qt16_rows_differing'] + 65536:,}</td></tr>")
    rows += "<tr class=sep><td colspan=3></td></tr>"
    for p, lab in [("pairlogs", "PairLogsLong"), ("enwik8", "enwik8"), ("code", "code (held out)"), ("mongo", "MongoDB (held out)")]:
        r8, r16 = V.get((p, 8192, "v9qz8")), V.get((p, 8192, "v9qz16"))
        if r8 and r16:
            ok_ = r8["batch"]["roundtrip"] and r16["batch"]["roundtrip"] and ratio(r8) == ratio(r16)
            rows += (f"<tr><td>zip of {lab}, 8,192-token segments (16 vs 8 positions)</td><td>{r16['batch']['zip_s']:.1f} s "
                     f"<span class=sub>vs {r8['batch']['zip_s']:.1f} s, {r8['batch']['zip_s'] / r16['batch']['zip_s']:.2f}x</span></td>"
                     f"<td>{'same bytes, round trip ok' if ok_ else '<b>differs</b>'}</td></tr>")
    return (f'<table id=tab-{n_tab}><caption><b>Table {n_tab}.</b> Zip attention with larger tiles. Upper rows: the engine&rsquo;s '
            'attention kernel alone on 8 segments of 8,192 positions (random FP8 cache, one layer, median of 10 CUDA-event timings) '
            'with tiles of 8 (v8, shaded) to 64 positions, and rows whose output differs bit for bit from 8-position tiles '
            '(those of unzip). A diagnostic (<code>data/benchmarks/attn_diff_diag.py</code>) shows that from 32 positions on the q&middot;k '
            'scores already differ: the dot then has 64 or more rows and the compiler picks another matrix instruction. Batched dots '
            'of 16 positions (<code>data/benchmarks/attn_multi_check.py</code>) neither keep the bits nor run faster. Lower rows: '
            'the whole coder with 16-position zip tiles (<code>QZIP</code> in <code>ilogs/engine/qwen3.py</code>) against 8 in the same job, '
            'ilogs-lm-0.02 with v8&rsquo;s settings, all inputs, plain unzip (unchanged at 82 to 121 s). Jobs 2662622, 2662630, '
            '2662631 and 2662626 (15 min).</caption><thead><tr><th>run</th><th>time</th><th>rows differing / check</th></tr></thead>'
            f'<tbody>{rows}</tbody></table>')


def _chk(name):
    f = os.path.join(RES, "v8_engine", f"engine_check_ilogs-lm-0.02_{name}.json")
    return json.load(open(f)) if os.path.exists(f) else None


WIN_CFGS = [("fp8_fuse_split_zq16", "FP8 K and V, all layers global (v8&rsquo;s cache)"),
            ("fp8_fuse_split_zq16_w1024", "FP8, window 1,024 + 4 sinks on 12 of 14 layers"),
            ("fp8_fuse_split_zq16_w256", "FP8, window 256 + 4 sinks on 12 of 14 layers"),
            ("fp8_fuse_split_zq16_w1024_ring256", "FP8, window 1,024, ring cache (T = 3,000, B = 2)"),
            ("fp8_fuse_split_zq16_w256_ring256", "FP8, window 256, ring cache"),
            ("fp8v4_fuse_split_zq16", "K FP8 + V 4-bit (scale per 32), all global"),
            ("fp8v4_fuse_split_zq16_w1024", "K FP8 + V 4-bit, window 1,024")]


def tab_win(n_tab):
    """Engine kernels: windowed layers, ring cache and 4-bit V (engine_check, v4_attn_check)."""
    ref = _chk(WIN_CFGS[0][0])
    if ref is None:
        return ""
    keys = [(170, 1024), (64, 4096), (32, 16384)]
    sp = lambda r: {(x["S"], x["P"]): x for x in r["speed"] if x["rows_per_slot"] == 1}  # noqa: E731
    R = sp(ref)
    rows = ""
    for name, lab in WIN_CFGS:
        r = _chk(name)
        if r is None:
            continue
        S = sp(r)
        cells = "".join(f"<td>{S[k]['graph_ms']:.2f}{'' if r is ref else dd(S[k]['graph_ms'], R[k]['graph_ms'], 0, higher=False)}</td>"
                        for k in keys if k in S)
        ring = r.get("ring") or [0] * 14
        ln = sum(64 + x if x else 16448 for x in ring)  # cache positions per slot over all layers, 16,384 context
        mb = round(ln * 8 * 128 * ((1 + 0.5 + 2 / 32) if r["kv"] == "fp8v4" else 2) / 1e6, 1)
        ok_ = r["plain_rows_differing"] == 0 and r["verify_rows_differing"] == 0
        nll = f"{r['nll_engine']:.3f}" + ("" if r is ref or r["T"] != ref["T"] else dd(r["nll_engine"], ref["nll_engine"], 1, higher=False))
        rows += (f"<tr{' class=ref' if r is ref else ''}><td>{lab}</td><td>{'0 of ' + format(r['rows_checked'], ',') if ok_ else '<b>differ</b>'}</td>"
                 f"<td>{nll if r['T'] == ref['T'] else '&ndash;'}</td>{cells}<td>{mb if mb else '&ndash;'}</td></tr>")
    A = os.path.join(RES, "v9_kv", "v4_attn_check.json")
    note = ""
    if os.path.exists(A):
        a = json.load(open(A))
        k = "S32_P16384_rows1"
        note = (f" The 4-bit V kernel alone (<code>data/benchmarks/v4_attn_check.py</code>, one layer, 32 slots at 16,384) takes "
                f"{a[k]['v4_old_ms']:.2f} ms against {a[k]['fp8_attn_ms']:.2f} ms for FP8 V; four 32-wide dots with the scale "
                f"folded into p take {a[k]['v4_quarter_ms']:.2f} ms but change bits between zip and unzip tiles "
                f"({a['w0']['zip_vs_unzip_rows_differing']} rows), so they were dropped.")
    head = ("<tr><th>KV cache and attention</th><th>rows differing</th><th>NLL (nats)</th>" +
            "".join(f"<th>{S} slots &times; {P:,}</th>" for S, P in keys) + "<th>KV MB / slot at 16k</th></tr>")
    return (f'<table id=tab-{n_tab}><caption><b>Table {n_tab}.</b> Engine kernels for the hybrid model, on ilogs-lm-0.02 (not trained '
            'for windows, so its NLL only shows that the mask acts). Rows differing: zip-layout rows (16-position tiles) against plain '
            'decode and speculative verify rows, which must be 0 (<code>data/benchmarks/engine_check.py</code>, 4 PairLogs segments of '
            '600 tokens). NLL: mean teacher-forced loss on those segments; diff to the shaded FP8 row (red = higher); a window of 1,024 does not act on 600-token segments, so its NLL is the full one. Step columns: one '
            'decode step (forward + logits, CUDA graph, median of 20) in ms for that many slots at that context, diff in parentheses '
            '(blue = faster). Windowed rows keep layers 0 and 7 global; the trained hybrid will pick its own global layers. '
            'The ring cache stores block 0 and the last W + 255 positions of a windowed layer, so a slot needs less memory and more '
            'slots fit; the same key values are read, so the bits do not change.' + note +
            ' Jobs 2662942, 2662948 and 2662985 (one H100, about 0.3 GPU-hours).</caption>'
            f'<thead>{head}</thead><tbody>{rows}</tbody></table>')


def tab_win_e2e(n_tab):
    """End to end: v8 settings with and without windowed layers (results/v9_win)."""
    V = runs("v9_win")
    if not V:
        return ""
    rows = ""
    for seg in (8192, 16384, 32768):
        for p, lab in [("pairlogs", "PairLogsLong"), ("enwik8", "enwik8")]:
            f, w, g = V.get((p, seg, "v9full")), V.get((p, seg, "v9win1024")), V.get((p, seg, "v9win1024ring"))
            if not (f and w):
                continue
            def cell(r):
                b = r["batch"]
                return (f"<td>{b['zip_s']:.1f}{dd(b['zip_s'], f['batch']['zip_s'], 0, higher=False) if r is not f else ''}</td>"
                        f"<td>{b['unzip_s']:.1f}{dd(b['unzip_s'], f['batch']['unzip_s'], 0, higher=False) if r is not f else ''}</td>")
            same = "" if not g else ("" if ratio(g) == ratio(w) and g["batch"]["roundtrip"] else ", ring <b>differs</b>")
            rows += (f"<tr><td>{lab}</td><td>{seg:,}</td><td>{ratio(f):.2f}</td>{cell(f)}<td>{ratio(w):.2f}</td>{cell(w)}"
                     f"<td>{f['engine_stats']['slots']}{' / ' + str(g['engine_stats']['slots']) if g else ''}</td>"
                     f"<td>{'ok' if f['batch']['roundtrip'] and w['batch']['roundtrip'] else '<b>fail</b>'}{same}</td></tr>")
    rows2 = ""
    for p, lab in [("code", "code (held out, 4 MB inputs)"), ("mongo", "MongoDB (held out, 4 MB inputs)")]:
        f, a, b = V.get((p, 8192, "v9full")), V.get((p, 8192, "v9win1024r0")), V.get((p, 8192, "v9win1024r256"))
        if not (f and a and b):
            continue
        rows2 += "<tr>" + f"<td>{lab}</td>" + "".join(
            f"<td>{r['engine_stats']['slots']}</td><td>{r['batch']['unzip_s']:.1f}{dd(r['batch']['unzip_s'], f['batch']['unzip_s'], 0, higher=False) if r is not f else ''}</td>"
            for r in (f, a, b)) + f"<td colspan=3>{'same bytes' if ratio(a) == ratio(b) else '<b>differs</b>'}, {'ok' if all(r['batch']['roundtrip'] for r in (f, a, b)) else '<b>fail</b>'}</td></tr>"
    t2 = ""
    if rows2:
        t2 = ('<tr class=sep><td colspan=10></td></tr><tr><th>part, 8,192</th><th colspan=2>all global: slots, unzip s</th>'
              '<th colspan=2>window, full cache</th><th colspan=2>window, ring cache</th><th colspan=3>ring vs full cache</th></tr>' +
              rows2)
    return (f'<table id=tab-{n_tab}><caption><b>Table {n_tab}.</b> The coder end to end with windowed layers: v8&rsquo;s settings '
            '(ilogs-lm-0.02, FP8 cache, 3 n-gram drafts, dedup 48/192, hoist 64, <code>--kv-gb 55</code>, one H100) with all 14 '
            'layers global against windows of 1,024 keys + 4 sinks on 12 layers (0 and 7 global), on the 1 MB parts of report 01 '
            '(minified). Zip and unzip in s, wall time of the whole part, model load excluded, one run each in the same job; diff '
            'to all-global (blue = faster). The windowed ratio is lower because lm-0.02 was not trained for windows (the hybrid '
            'heal is to fix that), so read only the times here. Slots: segments decoded at once (KV memory / per-slot cache), without and with the ring cache, whose runs (same job as the lower rows) gave the same bytes as the windowed runs in every row. At '
            '32,768 a 1 MB part has only 51 to 72 segments, so there are more slots than segments and the ring cache cannot help; '
            'the lower rows use 4 MB held-out inputs, where segments outnumber slots. Jobs 2662951 and 2662985.</caption>'
            '<thead><tr><th>part</th><th>segment</th><th>ratio</th><th>zip s</th><th>unzip s</th><th>ratio, window</th>'
            '<th>zip s, window</th><th>unzip s, window</th><th>slots (ring)</th><th>round trip</th></tr></thead>'
            f'<tbody>{rows}{t2}</tbody></table>')


def _win_x():
    """{segment: (min, max) unzip speed-up of windows over all-global} on the 1 MB parts, and the same for zip."""
    V = runs("v9_win")
    out = {}
    for seg in (8192, 16384, 32768):
        xs = [(V[(p, seg, "v9full")]["batch"]["unzip_s"] / V[(p, seg, "v9win1024")]["batch"]["unzip_s"],
               V[(p, seg, "v9full")]["batch"]["zip_s"] / V[(p, seg, "v9win1024")]["batch"]["zip_s"])
              for p in ("pairlogs", "enwik8") if (p, seg, "v9full") in V and (p, seg, "v9win1024") in V]
        if xs:
            out[seg] = ((min(u for u, _ in xs), max(u for u, _ in xs)), (min(z for _, z in xs), max(z for _, z in xs)))
    return out


def win_text(t_win, t_e2e):
    X = _win_x()
    if not X:
        return ""
    span = lambda a: f"{a[0]:.1f}x" if round(a[0], 1) == round(a[1], 1) else f"{a[0]:.1f}x to {a[1]:.1f}x"  # noqa: E731
    parts = ", ".join(f"{span(u)} at {seg:,}" for seg, (u, _) in X.items())
    zp = ", ".join(f"{span(z)} at {seg:,}" for seg, (_, z) in X.items())
    return f"""<p id=sec-10-1><b>Engine side of the hybrid model</b> (<a href="#tab-{t_win}">Table {t_win}</a>,
<a href="#tab-{t_e2e}">Table {t_e2e}</a>). The finetune session trains a local/global hybrid (most layers see the last 1,024
keys and 4 sinks: the segment&rsquo;s [EOS] and first 3 tokens; a few layers stay global). The engine now runs such a model with
the same bits in zip, decode and verify: a new attention kernel (<code>_attn2</code> in <code>ilogs/engine/qwen3.py</code>) visits key
block 0 and then only the blocks in the tile&rsquo;s window, and a ring cache keeps only those keys for windowed layers. On
lm-0.02 as a stand-in (not trained for windows, so its ratio drops and only the times count), windows on 12 of 14 layers make
unzip {parts} and zip {zp}, and the gap grows with the segment, which is what lets segments grow. A 4-bit V cache is exact
but slower on the H100: the FP8 attention already runs near memory bandwidth, and unpacking the 4-bit values costs more than
the bytes it saves, so it stays an option for devices with less bandwidth per FLOP. A bug found on the way and fixed: slot
offsets in the kernels were 32-bit and overflowed past 256 slots of 8,192 tokens (v8 at 55 GB held 234 slots, so it never hit
this), which broke the 4-bit runs.</p>
<p><b>Drafts and KV heads</b> (<a href="#tab-{t_e2e + 1}">Table {t_e2e + 1}</a>, <a href="#tab-{t_e2e + 2}">Table {t_e2e + 2}</a>).
With many slots, each draft row costs about as much as the tokens it saves: with the ring cache at 8,192 plain decode is
fastest on enwik8 and one draft on PairLogsLong, while at 32,768 (fewer segments than slots) 3 drafts are best. The learned
draft head accepts more than n-gram drafts but its own cost cancels that, so drafts per step are now chosen at run time from
measured tokens per second (<code>spec_adapt</code>), which carries over to other devices. Fewer KV heads cut unzip time as
expected; on mean-pooled stand-ins of lm-0.02, windows plus 4 KV heads (the planned lm-0.03 shape) unzip 2.0x to 2.4x faster
than v8&rsquo;s engine at 8,192 and 3.1x to 5.3x at 32,768. With 4 KV heads the 16-position zip tiles would no longer give the
same bits as unzip, so the engine now picks the zip tile from the heads per KV head.</p>"""


SPEC_BLOCKS = [("v9_ringspec", "full_s3", [("full_s3", "all global, 3 n-gram"), ("win_s3", "window, 3 n-gram"),
                                           ("ring_s0", "ring, plain"), ("ring_s1", "ring, 1 n-gram"), ("ring_s2", "ring, 2 n-gram"),
                                           ("ring_s3", "ring, 3 n-gram")], "2662988"),
               ("v9_head", "full_ng3", [("full_ng3", "all global, 3 n-gram"), ("full_hd3", "all global, 3 head"),
                                        ("full_hd7", "all global, 7 head"), ("ring_plain", "ring, plain"), ("ring_ng3", "ring, 3 n-gram"),
                                        ("ring_hd3", "ring, 3 head"), ("ring_hd7", "ring, 7 head")], "2663000"),
               ("v9_adapt", "full_s3", [("full_s3", "all global, 3 n-gram"), ("full_s0", "all global, plain"),
                                        ("full_ad3", "all global, adaptive"), ("ring_s0", "ring, plain"), ("ring_s1", "ring, 1 n-gram"),
                                        ("ring_s3", "ring, 3 n-gram"), ("ring_ad3", "ring, adaptive")], "2663181"),
               ("v9_adapt32", "full_s3", [("full_s3", "all global, 3 n-gram"), ("full_s0", "all global, plain"),
                                          ("full_ad3", "all global, adaptive")], "2663303")]


def _spec_runs(exp):
    out = {}
    for f in glob.glob(os.path.join(RES, exp, "*@eng.json")):
        r = json.load(open(f)); out[(r["part"], r["segment"], r["tag"])] = r
    return out


def tab_spec(n_tab):
    """Unzip time by drafts per step: n-gram 0 to 3 with the ring cache, and the learned draft head (two jobs)."""
    body, any_ = "", False
    for exp, ref, cols, job in SPEC_BLOCKS:
        V = _spec_runs(exp)
        if not V:
            continue
        any_ = True
        body += (f"<tr class=sep><td colspan={2 + len(cols)}>job {job}: unzip s (diff to the first column)</td></tr><tr><th>part</th><th>segment</th>"
                 + "".join(f"<th>{lab}</th>" for _, lab in cols) + "</tr>")
        for seg in (8192, 16384, 32768):
            for p, lab in [("pairlogs", "PairLogsLong"), ("enwik8", "enwik8")]:
                r0 = V.get((p, seg, ref))
                if not r0:
                    continue
                cells = ""
                for t, _ in cols:
                    r = V.get((p, seg, t))
                    if not r:
                        cells += "<td>&ndash;</td>"; continue
                    u = r["batch"]["unzip_s"]
                    bad = "" if r["batch"]["roundtrip"] else " <b>fail</b>"
                    cells += f"<td>{u:.1f}{dd(u, r0['batch']['unzip_s'], 0, higher=False) if t != ref else ''}{bad}</td>"
                body += f"<tr><td>{lab}</td><td>{seg:,}</td>{cells}</tr>"
    if not any_:
        return ""
    return (f'<table id=tab-{n_tab}><caption><b>Table {n_tab}.</b> How many drafts a step should verify. Unzip wall time in s of '
            'the 1 MB parts (v8&rsquo;s settings and windows as in the table above, one H100), per configuration; each block is one '
            'job, diffs to its first column (blue = faster). Ring: windows with the ring cache (more slots). n-gram: v8&rsquo;s '
            'drafter; head: the learned draft head of lm-0.02 (34M parameters, trained by the finetune session) inside the step '
            'graph. Its 2.9 accepted drafts per round on PairLogsLong (report 02) average chains started at every position; a decoder '
            'steps past each accepted run, and then accepts 1.8 at 7 drafts there and 1.2 on held-out agent traces (finetune job '
            '2663109, <code>data/agent_logs/results/draft_accept_lm002.json</code>); the engine measured 1.5 on 2 PairLogsLong inputs '
            '(<code>data/benchmarks/results/v9_acc</code>), against 1.4 for 7 n-gram drafts (<code>research/compress/ilogs_research/engine_head.py</code>; '
            'its drafts agree with the v6 head on 96.9% of positions, <code>data/benchmarks/engine_head_check.py</code>). '
            'Adaptive (<code>spec_adapt</code>, last block): 0 to 3 n-gram drafts per step, chosen at run time from the tokens per '
            'second measured for each count; job 2663181 was preempted before its last all-global runs at 32,768, which job 2663303 '
            'reran with its own reference. All runs round-trip with the same bytes per model and window setting.</caption>'
            f'<tbody>{body}</tbody></table>')


def tab_kvheads(n_tab):
    """Unzip and zip time with 8, 4 and 2 KV heads (pooled stand-ins of lm-0.02), all global vs windows + ring."""
    V = _spec_runs("v9_kvheads")
    if not V:
        return ""
    C = {}
    for f in glob.glob(os.path.join(RES, "v8_engine", "engine_check_ilogs-lm-0.02-kv*.json")):
        r = json.load(open(f)); C[(r["model"], r["zip_qt"], r["window"])] = r
    rows = ""
    for seg in (8192, 32768):
        for p, lab in [("pairlogs", "PairLogsLong"), ("enwik8", "enwik8")]:
            ref = V.get((p, seg, "kv8_full_s3"))
            if not ref:
                continue
            cells = ""
            for kv in ("kv8", "kv4", "kv2"):
                for t in ("full_s3", "ring_s0"):
                    r = V.get((p, seg, f"{kv}_{t}"))
                    if not r:
                        cells += "<td>&ndash;</td>"; continue
                    u = r["batch"]["unzip_s"]
                    cells += f"<td>{u:.1f}{'' if r is ref else dd(u, ref['batch']['unzip_s'], 0, higher=False)}{'' if r['batch']['roundtrip'] else ' <b>fail</b>'}</td>"
            rows += f"<tr><td>{lab}</td><td>{seg:,}</td>{cells}</tr>"
    chk = []
    for (m, qt, w), r in sorted(C.items()):
        chk.append(f"{m.split('-')[-1]} with {qt}-position zip tiles{' and window ' + str(w) + ' + ring' if w else ''}: "
                   f"{r['plain_rows_differing']} rows differ")
    head = ("<tr class=grp><th rowspan=2>part</th><th rowspan=2>segment</th>" +
            "".join(f"<th colspan=2 style=\"text-align:center\">{k} KV heads</th>" for k in (8, 4, 2)) + "</tr><tr>" +
            "<th>all global, 3 n-gram</th><th>window + ring, plain</th>" * 3 + "</tr>")
    return (f'<table id=tab-{n_tab}><caption><b>Table {n_tab}.</b> Fewer KV heads, as planned for lm-0.03. Unzip wall time in s of '
            'the 1 MB parts with v8&rsquo;s settings, for lm-0.02 (8 KV heads) and stand-ins with its K and V projections mean-pooled '
            'to 4 and 2 KV heads (<code>data/benchmarks/make_kv_pooled.py</code>; untrained, so only the times count), all layers '
            'global with 3 n-gram drafts, or windows of 1,024 on 12 layers with the ring cache and plain decode; diff to 8 KV heads '
            'all global (blue = faster); one job (2663095), one H100. Exactness (<code>data/benchmarks/engine_check.py</code>): '
            + "; ".join(chk) + '. With 4 KV heads, 16-position zip tiles give a tile of 64 rows and other score bits, so the '
            'engine now picks the zip tile from the heads per KV head (<code>Qwen3Engine.qzip</code>).</caption>'
            f'<thead>{head}</thead><tbody>{rows}</tbody></table>')


def tab_vocab(n_tab):
    """A smaller vocabulary: ratio of the truncated BPE before fine-tuning (bits_*.json) and unzip time (one job)."""
    fb = os.path.join(RES, "v9_vocab", "bits_ilogs-lm-0.02.json")
    V = _spec_runs("v9_vocab")
    if not os.path.exists(fb) or not V:
        return ""
    B = json.load(open(fb))
    sizes = [98304, 65536, 49152, 32768]
    full = str(max(B["sizes"]))
    lab = {"enwik8": "enwik8", "pairlogs": "PairLogsLong", "code": "code (held out)", "mongo": "MongoDB (held out)"}
    rows = ""
    for p, r in B["parts"].items():
        t0, r0 = r["tokens"][full], r["ratio"][full]
        cells = "".join(f"<td>{r['ratio'][str(n)]:.2f}{dd(r['ratio'][str(n)], r0)} <span class=sub>tok {100 * (r['tokens'][str(n)] / t0 - 1):+.0f}%</span></td>"
                        for n in sizes)
        rows += f"<tr><td>{lab[p]}</td><td>{r0:.2f}</td>{cells}</tr>"
    srows = ""
    for kv, mlab in (("kv8", "8 (lm-0.02)"), ("kv4", "4 (stand-in)")):
        for p, plab in (("pairlogs", "PairLogsLong"), ("enwik8", "enwik8")):
            cells = ""
            for sp in ("s0", "s3"):
                a, b = V.get((p, 8192, f"ring_{kv}_v152k_{sp}")), V.get((p, 8192, f"ring_{kv}_v32k_{sp}"))
                if not (a and b):
                    cells += "<td>&ndash;</td><td>&ndash;</td>"; continue
                ua, ub = a["batch"]["unzip_s"], b["batch"]["unzip_s"]
                ok = a["batch"]["roundtrip"] and b["batch"]["roundtrip"]
                cells += f"<td>{ua:.1f}</td><td>{ub:.1f}{dd(ub, ua, 0, higher=False)}{'' if ok else ' <b>fail</b>'}</td>"
            srows += f"<tr><td>{plab}</td><td>{mlab}</td>{cells}</tr>"
    head1 = ("<tr class=grp><th>part</th><th>full (151,643)</th>" + "".join(f"<th>{n:,}</th>" for n in sizes) + "</tr>")
    head2 = ("<tr class=grp><th>part</th><th>KV heads</th><th>plain, full</th><th>plain, 32,768</th>"
             "<th>3 n-gram, full</th><th>3 n-gram, 32,768</th></tr>")
    return (f'<table id=tab-{n_tab}><caption><b>Table {n_tab}.</b> A smaller vocabulary does not pay. Top: compression ratio '
            '(input bytes / coded bytes, teacher-forced, segments of 8,192) of lm-0.02 when Qwen&rsquo;s byte-level BPE keeps only '
            'its first N tokens (ids 0 to 255 are the bytes and id 256 + i is merge i, so the first N &minus; 256 merges make an '
            'exact N-token tokenizer; <code>research/compress/ilogs_research/vocab.py</code>) and the LM head keeps its first N rows, before any fine-tuning '
            '(<code>data/benchmarks/vocab_trunc_bits.py</code>, job 2663433); diff to the full vocabulary (blue = higher), '
            '&ldquo;tok&rdquo; = change in tokens to code. Bottom: unzip wall time in s of the 1 MB parts at 8,192-token segments '
            'with windows of 1,024 on 12 of 14 layers and the ring cache (v8 settings otherwise), full head vs the first 32,768 '
            'rows (EngineCoder <code>vocab</code>), plain decode and 3 n-gram drafts; diff to the full head (blue = faster); one '
            'job (2663443), one H100, every run round-trips. A 32,768-row head does not speed plain unzip (0% to +6%) and saves 10% to 11% of a step '
            'with drafts, which never pays for the ratio lost.</caption>'
            f'<thead>{head1}</thead><tbody>{rows}</tbody><tbody>{head2}{srows}</tbody></table>')


def tab_qdec(n_tab):
    """Unzip tiles of 16 attention rows (Qwen3Engine.qdec) and split-K global attention (attn_split), one job."""
    V = _spec_runs("v9_split")
    fm = os.path.join(RES, "v9_split", "attn_split_check.json")
    if not V or not os.path.exists(fm):
        return ""
    M = json.load(open(fm))
    tags = [("q8_s0", "8 positions"), ("qd_s0", "16 rows"), ("qd_as_s0", "16 rows + split"), ("qd_s3", "16 rows, 3 n-gram")]
    rows = ""
    for seg in (8192, 32768):
        for p, lab in [("pairlogs", "PairLogsLong"), ("enwik8", "enwik8")]:
            cells = ""
            for kv in ("kv8", "kv4"):
                ref = V.get((p, seg, f"{kv}_q8_s0"))
                for t, _ in tags:
                    r = V.get((p, seg, f"{kv}_{t}"))
                    if not (r and ref):
                        cells += "<td>&ndash;</td>"; continue
                    u = r["batch"]["unzip_s"]
                    cells += (f"<td>{u:.1f}{'' if r is ref else dd(u, ref['batch']['unzip_s'], 0, higher=False)}"
                              f"{'' if r['batch']['roundtrip'] else ' <b>fail</b>'}</td>")
            rows += f"<tr><td>{lab}</td><td>{seg:,}</td>{cells}</tr>"
    head = ("<tr class=grp><th rowspan=2>part</th><th rowspan=2>segment</th>" +
            "".join(f"<th colspan=4 style=\"text-align:center\">{k}</th>" for k in ("8 KV heads (lm-0.02)", "4 KV heads (stand-in)")) +
            "</tr><tr>" + "".join(f"<th>{l}</th>" for _, l in tags) * 2 + "</tr>")
    tm = {(t["kv_heads"], t["slots"], t["P"], t["split"], t["unzip_tile"]): t for t in M["timing"]}
    def kx(kv, S, P, sp):  # kernel speed-up of 16-row tiles over 8 positions
        a, b = tm.get((kv, S, P, 0, 8)), tm.get((kv, S, P, sp, max(1, 16 // (16 // kv))))
        return a["ms"] / b["ms"] if a and b else float("nan")
    # same MMA class only (the kernel check ran 2 KV heads with the old 8-position zip tile, 64 rows; the engine now uses 4)
    ex = all(e["rows_differing"] == 0 for e in M["exact"] if max(e["unzip_tile"], e["zip_tile"]) * 16 // e["kv_heads"] <= 32)
    return (f'<table id=tab-{n_tab}><caption><b>Table {n_tab}.</b> Unzip attention tiles of 16 rows. Unzip wall time in s of the 1 MB '
            'parts with windows of 1,024 on 12 of 14 layers, the ring cache and v8&rsquo;s settings otherwise; diff to tiles of 8 '
            'positions (blue = faster); one job (2663476), one H100. An unzip tile held 8 positions &times; G query heads per KV '
            'head, but plain decode fills one position, so at G = 4 (4 KV heads) half the tensor-core rows of each tile were '
            'wasted work per key read. Tiles of 16 / G positions (16 rows, <code>Qwen3Engine.qdec</code>) stay in the MMA class '
            'of zip&rsquo;s tiles (at most 32 rows), so every row has the same bits and the archives are byte-identical; '
            '&ldquo;split&rdquo; = split-K attention of the 2 global layers over fixed chunks of 2,048 keys merged in order '
            '(<code>attn_split</code>; exact between zip and unzip, other bytes). Kernel alone (<code>data/benchmarks/'
            f'attn_split_check.py</code>, global layer, 825 slots at 4k to 8k positions): 16-row tiles {kx(4, 825, 8192, 0):.2f}x '
            f'at 4 KV heads and {kx(2, 825, 8192, 0):.2f}x at 2 (zip tiles then 4 positions), with split-K as well up to '
            f'{kx(4, 64, 32768, 2048):.2f}x at 64 slots of 32k; zip and unzip rows agree '
            f'{"in every check" if ex else "<b>not</b> in every check"}, also end to end '
            '(<code>data/benchmarks/engine_check.py</code>, 0 rows differ at 8, 4 and 2 KV heads).</caption>'
            f'<thead>{head}</thead><tbody>{rows}</tbody></table>')


def _v9full():
    out = {}
    for f in glob.glob(os.path.join(RES, "v9_full", "*.json")):
        r = json.load(open(f))
        out[(r["part"], r["segment"], r["tag"])] = r
    return out


def _gr(r):
    fs = r["files"].values()
    return sum(v["bytes"] for v in fs) / sum(v["zipped"] for v in fs)


def tab_v9(n_tab):
    """ilogs-gpu-v9 against v8 in the same jobs (results/v9_full; jobs 2663889 main parts, 2663890 held-out)."""
    V = _v9full()
    if not V:
        return ""
    rows, rr, uu = "", [], []
    for p, lab in [("enwik8", "enwik8"), ("pairlogs", "PairLogsLong"), ("code", "code (held out)"), ("mongo", "MongoDB (held out)")]:
        a, b = V.get((p, 8192, "v8")), V.get((p, 8192, "v9"))
        if not (a and b):
            continue
        ra, rb = _gr(a), _gr(b); rr.append(rb / ra); uu.append(b["batch"]["unzip_s"] / a["batch"]["unzip_s"])
        c = V.get((p, 32768, "v9"))
        rows += (f"<tr><td>{lab}</td><td>{ra:.3f}</td><td>{rb:.3f}{dd(rb, ra, 1)}</td>"
                 f"<td>{a['batch']['zip_s']:.1f}</td><td>{b['batch']['zip_s']:.1f}</td>"
                 f"<td>{a['batch']['unzip_s']:.0f}</td><td>{b['batch']['unzip_s']:.0f}</td>"
                 + (f"<td>{_gr(c):.3f}{dd(_gr(c), ra, 1)}</td><td>{c['batch']['unzip_s']:.0f}</td>" if c else "<td>&ndash;</td><td>&ndash;</td>")
                 + f"<td>{'yes' if a['batch']['roundtrip'] and b['batch']['roundtrip'] and (not c or c['batch']['roundtrip']) else '<b>no</b>'}</td></tr>")
    g = lambda x: __import__("math").prod(x) ** (1 / len(x))
    rows += f"<tr class=mean><td>geometric mean of ratio gain / unzip time</td><td></td><td>{g(rr):.3f}x</td><td></td><td></td><td></td><td>{g(uu):.2f}x</td><td></td><td></td><td></td></tr>"
    return (f'<table id=tab-{n_tab}><caption><b>Table {n_tab}.</b> ilogs-gpu-v9 = ilogs-lm-0.03 (18 layers cut from Qwen3-0.6B-Base, '
            '8 KV heads, healed 15,000 steps on units of 512 to 32,768 tokens with quantization-aware training of FP8 K and V and int8 '
            'weights) on v8&rsquo;s engine with drafts per step chosen at run time (<code>spec_adapt</code>, up to 3), against v8 '
            '(ilogs-lm-0.02, 3 drafts, eq-rounds 0.5) in the same job, minified 1 MB parts (held-out parts: 4 MB, not in either '
            'model&rsquo;s training data). Compression ratio (diff to v8 at 8,192 in parentheses, blue = higher), zip and unzip '
            'wall time in s on one H100 (model load excluded); jobs 2663889 (benchmark parts, with the exactness check: 0 of 4,804 '
            'rows differ between zip, decode and verify) and 2663890 (held out), 0.8 GPU-hours. The mean row gives v9 over v8.</caption>'
            '<thead><tr><th rowspan=2>part</th><th colspan=2>ratio at 8,192</th><th colspan=2>zip s</th><th colspan=2>unzip s</th>'
            '<th colspan=2>v9 at 32,768</th><th rowspan=2>round trip</th></tr><tr><th>v8</th><th>v9</th><th>v8</th><th>v9</th>'
            '<th>v8</th><th>v9</th><th>ratio</th><th>unzip s</th></tr></thead>'
            f'<tbody>{rows}</tbody></table>')


def tab_v10(n_tab):
    """ilogs-gpu-v10 against v9 and v8 (plain) in the same jobs (results/v10_full; jobs 2664026-2664028)."""
    V = {}
    for f in glob.glob(os.path.join(RES, "v10_full", "*.json")):
        r = json.load(open(f)); V[(r["part"], r["segment"], r["tag"])] = r
    if not V:
        return ""
    rows, rr, uu = "", [], []
    for seg in (8192, 32768):
        for p, lab in [("enwik8", "enwik8"), ("pairlogs", "PairLogsLong"), ("code", "code (held out)"), ("mongo", "MongoDB (held out)")]:
            a, b, c = V.get((p, seg, "v9ad3")), V.get((p, seg, "v10ad3")), V.get((p, seg, "v8plain"))
            if not (a and b):
                continue
            ra, rb = _gr(a), _gr(b); rr.append(rb / ra); uu.append(a["batch"]["unzip_s"] / b["batch"]["unzip_s"])
            rows += (f"<tr><td>{lab}</td><td>{seg:,}</td><td>{ra:.3f}</td><td>{rb:.3f}{dd(rb, ra, 1)}</td>"
                     f"<td>{a['batch']['zip_s']:.1f}</td><td>{b['batch']['zip_s']:.1f}</td>"
                     f"<td>{a['batch']['unzip_s']:.0f}</td><td>{b['batch']['unzip_s']:.0f}</td><td>{a['batch']['unzip_s'] / b['batch']['unzip_s']:.2f}x</td>"
                     + (f"<td>{_gr(c):.3f}</td><td>{c['batch']['unzip_s']:.0f}</td>" if c else "<td>&ndash;</td><td>&ndash;</td>")
                     + f"<td>{'yes' if a['batch']['roundtrip'] and b['batch']['roundtrip'] else '<b>no</b>'}</td></tr>")
    g = lambda x: math.prod(x) ** (1 / len(x))
    rows += (f"<tr class=mean><td colspan=3>geometric mean</td><td>{g(rr):.3f}x</td><td></td><td></td><td></td><td></td>"
             f"<td>{g(uu):.2f}x</td><td></td><td></td><td></td></tr>")
    return (f'<table id=tab-{n_tab}><caption><b>Table {n_tab}.</b> ilogs-gpu-v10 = ilogs-lm-0.03h (v9&rsquo;s model healed 3,000 '
            'steps with stored layers 1, 6, 8 and 13 global and the other 14 a sliding window of 1,024 keys plus 4 sinks) on the '
            'engine with a ring cache for the windowed layers, against v9 in the same job (both with drafts chosen at run time), '
            'and v8 without drafts as the chain anchor of report 01 Table 1. Compression ratio (diff to v9 in parentheses, blue = '
            'higher), zip and unzip wall time in s on one H100 (model load excluded), minified 1 MB benchmark parts and 4 MB held-out '
            'parts. Exactness: 0 of 4,804 rows differ between zip, decode and verify. Jobs 2664026-2664028 (with the Table 1 '
            'segment sweep), about 1.6 GPU-hours.</caption>'
            '<thead><tr><th rowspan=2>part</th><th rowspan=2>segment</th><th colspan=2>ratio</th><th colspan=2>zip s</th>'
            '<th colspan=3>unzip s</th><th colspan=2>v8 plain</th><th rowspan=2>round trip</th></tr><tr><th>v9</th><th>v10</th>'
            '<th>v9</th><th>v10</th><th>v9</th><th>v10</th><th>speed-up</th><th>ratio</th><th>unzip s</th></tr></thead>'
            f'<tbody>{rows}</tbody></table>')


HO = os.path.join(os.path.dirname(RES), "..", "agent_logs", "results", "heldout")


def tab_stride(n_tab):
    """Strided global layers on v10, untrained (finetune session's heldout_eval --stride; data/agent_logs/results/heldout)."""
    base = os.path.join(HO, "s2_main_h.json")
    if not os.path.exists(base):
        return ""
    B = json.load(open(base))["sets"]
    sets = [("heldout_agent", "agent"), ("heldout_syslog", "syslog"), ("heldout_code", "code"), ("heldout_json", "JSON"), ("fineweb_val", "FineWeb")]
    rows = ""
    for tag, lab, x8 in (("s2", "every 2nd key", None), ("s4", "every 4th key", None), ("s8", "every 8th key", None),
                         ("s4d4096", "dense 4,096 + every 4th", None), ("s4d8192", "dense 8,192 + every 4th", None)):
        f = os.path.join(HO, f"s2_main_h_{tag}.json")
        if not os.path.exists(f):
            continue
        R = json.load(open(f))["sets"]
        cells = ""
        for k, _ in sets:
            a, b = R[k], B[k]
            g8 = 100 * (a["bpb_copies"] / b["bpb_copies"] - 1)
            g32 = 100 * (a["by_position"]["bpb_copies"] / b["by_position"]["bpb_copies"] - 1)
            cells += f"<td>{g8:+.1f}%</td><td>{g32:+.1f}%</td>"
        rows += f"<tr><td>{lab}</td>{cells}</tr>"
    head = ("<tr class=grp><th rowspan=2>global layers see</th>" + "".join(f"<th colspan=2 style=\"text-align:center\">{l}</th>" for _, l in sets)
            + "</tr><tr>" + "<th>8,192</th><th>32,768</th>" * len(sets) + "</tr>")
    return (f'<table id=tab-{n_tab}><caption><b>Table {n_tab}.</b> Strided global layers, untrained. Held-out bits per byte (with '
            'copies) of ilogs-lm-0.03h when its 4 global layers see only the 4 sinks, a dense span of the most recent keys (the last s '
            'keys, or 4,096 or 8,192) and every s-th key before it; change against the unmodified model at 8,192- and 32,768-token '
            'segments (higher = worse). The engine kernel is exact and makes global-layer attention 3.2x to 3.6x faster at s = 4 '
            '(2.4x with a dense span of 4,096 at 32k; <code>research/compress/ilogs_research/engine_stride.py</code>, <code>data/benchmarks/stride_check.py</code>), '
            'but agent logs reuse keys from far back token by token: the cost starts where the dense span ends and grows with distance. '
            'Evaluated by the finetune session (<code>research/compress/ilogs_research/finetune/heldout_eval.py --stride</code>), about 0.3 GPU-hours.</caption>'
            f'<thead>{head}</thead><tbody>{rows}</tbody></table>')


def _v9text():
    V = _v9full()
    m = [(p, _gr(V[(p, 8192, "v9")]) / _gr(V[(p, 8192, "v8")]), V[(p, 8192, "v9")]["batch"]["unzip_s"] / V[(p, 8192, "v8")]["batch"]["unzip_s"])
         for p in ("enwik8", "pairlogs", "code", "mongo") if (p, 8192, "v9") in V and (p, 8192, "v8") in V]
    if not m:
        return ""
    lo, hi = min(x[1] for x in m), max(x[1] for x in m)
    ulo, uhi = min(x[2] for x in m), max(x[2] for x in m)
    return (f"At 8,192-token segments it compresses {100 * (lo - 1):.0f}% to {100 * (hi - 1):.0f}% better than v8 on the two benchmark "
            f"parts and the two held-out parts, and unzips {ulo:.1f}x to {uhi:.1f}x slower than v8 with 3 drafts and eq-rounds 0.5 "
            "(1.2x to 1.3x against v8 without drafts; 18 global layers instead of 14, more KV per token). It also keeps gaining at 32,768-token segments, where lm-0.02 collapsed.")


def _v10text():
    V = {}
    for f in glob.glob(os.path.join(RES, "v10_full", "*.json")):
        r = json.load(open(f)); V[(r["part"], r["segment"], r["tag"])] = r
    m = [(_gr(V[(p, s, "v10ad3")]) / _gr(V[(p, s, "v9ad3")]), V[(p, s, "v9ad3")]["batch"]["unzip_s"] / V[(p, s, "v10ad3")]["batch"]["unzip_s"])
         for p in ("enwik8", "pairlogs", "code", "mongo") for s in (8192,) if (p, s, "v10ad3") in V and (p, s, "v9ad3") in V]
    l = [(_gr(V[(p, 32768, "v10ad3")]) / _gr(V[(p, 32768, "v9ad3")]), V[(p, 32768, "v9ad3")]["batch"]["unzip_s"] / V[(p, 32768, "v10ad3")]["batch"]["unzip_s"])
         for p in ("enwik8", "pairlogs", "code", "mongo") if (p, 32768, "v10ad3") in V and (p, 32768, "v9ad3") in V]
    if not m:
        return ""
    rng = lambda a, b, f: f.format(a) if f.format(a) == f.format(b) else f.format(a) + " to " + f.format(b)  # noqa: E731
    t = (f"at 8,192-token segments it gives up {100 * (1 - max(x[0] for x in m)):.1f}% to {100 * (1 - min(x[0] for x in m)):.1f}% of "
         f"v9&rsquo;s ratio and unzips {min(x[1] for x in m):.1f}x to {max(x[1] for x in m):.1f}x faster")
    if l:
        t += (f"; at 32,768 it gives up {rng(100 * (1 - max(x[0] for x in l)), 100 * (1 - min(x[0] for x in l)), '{:.1f}%')} and unzips "
              f"{rng(min(x[1] for x in l), max(x[1] for x in l), '{:.1f}x')} faster")
    return t + ". Against v8 without drafts it compresses 4% to 7% better at every segment length and unzips faster from 4,096 tokens up (report 01 Table 1)."


def tab_kern(n_tab):
    """v11 kernel headroom: GEMMs at unzip batch sizes and the fixed cost of a step (results/v9_gemm)."""
    fg, ff = os.path.join(RES, "v9_gemm", "gemm_small_m.json"), os.path.join(RES, "v9_gemm", "step_floor.json")
    if not (os.path.exists(fg) and os.path.exists(ff)):
        return ""
    G = [r for r in json.load(open(fg)) if r["M"] == 265]
    F = [dict(x, model={"merged_step10000": "lm-0.03 at step 10k, 18 layers"}.get(x["model"], x["model"] + ", 14 layers")) for x in json.load(open(ff))]
    lay = [r for r in G if r["shape"] != "lm_head"]
    pe, pc = 1000 * sum(r["engine_ms"] for r in lay), 1000 * sum(r["cublas_ms"] for r in lay)
    rows = ""
    for r in G:
        best = min([v["ms"] for v in r["plans"].values() if "ms" in v] or [r["engine_ms"]])
        same = all(v.get("same_bits", True) for v in r["plans"].values())
        rows += (f"<tr><td>{r['shape']} ({r['N']:,} &times; {r['K']:,})</td><td>{r['engine_ms']*1000:.1f}</td>"
                 f"<td>{best*1000:.1f}</td><td>{r['cublas_ms']*1000:.1f}</td><td>{'yes' if same else '<b>no</b>'}</td></tr>")
    fl = "; ".join(f"{m}: " + ", ".join(f"{x['graph_ms']:.2f} ms at {x['R']}" for x in F if x["model"] == m and x["R"] in (8, 265, 1024))
                   for m in dict.fromkeys(x["model"] for x in F))
    k = {x["model"]: x["kernels"] for x in F if x["kernels"]}
    return (f'<table id=tab-{n_tab}><caption><b>Table {n_tab}.</b> Headroom of kernel work for v11. GEMM time in &micro;s per call at '
            '265 rows (one 1 MB part at 8,192-token segments), inside a CUDA graph as in the unzip step, random bf16 weights of '
            'lm-0.02&rsquo;s shapes: the engine&rsquo;s choice, the fastest of its other plans (all give the same bits: '
            '&ldquo;same bits&rdquo;), and cuBLAS (not row-invariant; reference only). Per layer the engine spends '
            f'{pe:.0f} &micro;s on GEMMs against {pc:.0f} with cuBLAS. The fixed cost of a step (engine forward and LM head in one CUDA graph at 64 '
            f'positions, so almost no KV reads): {fl}, with {", ".join(f"{v} kernels ({m})" for m, v in k.items())}; reading the '
            'weights takes about 0.25 to 0.3 ms of it. So a fused (megakernel) step and cuBLAS-speed GEMMs together could save at '
            'most about 1 ms of a 7 to 8 ms step on the H100; attention (64%) already streams the KV cache at 2.2 to 2.6 TB/s. '
            'Data: <code>data/benchmarks/gemm_small_m.py</code> and <code>step_floor.py</code> into <code>results/v9_gemm</code> '
            '(jobs 2663913 and 2663917, about 10 GPU-minutes).</caption>'
            '<thead><tr><th>weight</th><th>engine</th><th>best plan</th><th>cuBLAS</th><th>same bits</th></tr></thead>'
            f'<tbody>{rows}</tbody></table>')


def tab_plan(n_tab, n_prof, n_kv, n_ctx, n_voc, n_kvh):
    R = [("<b>Model for long segments</b> (lm-0.03): one joint heal with segment lengths 512 to 32k, multi-domain data, "
          "distillation from long-context teachers, pruned from the base",
          f"ratio grows 6.5% to 12% per doubling on PairLogsLong; lm-0.02 collapses past 16k and loses to the base on held-out "
          f"code and JSON (<a href=\"#tab-{n_ctx}\">Table {n_ctx}</a>); its training units were at most 8,192 tokens",
          "enables segments of 16k to 32k: about +5% to +10% ratio [estimate]", f"step 1 (512 to 32k units) removed the collapse past 16k (<a href=\"#tab-{n_ctx}\">Table {n_ctx}</a>); step 2 (18 layers cut from the base weights, base as the only teacher, 2,000 steps per arm): 8 KV heads 8.6% above the base on held-out agent logs (21% on code), 4 KV heads 17%, 2 KV heads 27%, the hybrid 1% to 4% above 4 KV heads, distillation weight 0.9 no better than 0.5; the main heal (8 KV heads, 15,000 steps, QAT from 75%, job 2663452, 3.3 node-hours) runs, the hybrid heal follows from it"),
         ("<b>Fewer KV visits per token</b>: a trained local/global hybrid (3 to 4 global layers); fewer KV heads only if cheap in ratio",
          f"unzip attention time is set by layers &times; KV heads &times; key blocks per token, {_share():.0f}% of a step "
          f"(<a href=\"#tab-{n_prof}\">Table {n_prof}</a>)",
          "4 KV heads about 1.5x unzip at 8k; hybrid plus 4 KV heads about 2x at 8k and about equal time at 16k [Fable estimates]",
          f"8 KV heads kept: with windows and the ring, 4 KV heads make unzip only 1.1x to 1.2x faster (<a href=\"#tab-{n_kvh}\">Table {n_kvh}</a>) for about 8 points of ratio. Hybrid approved by the user (2026-12-07): untrained windowing of all but 4 layers costs 0.1 to 0.35 nats/token at 32k (job 2662636), so it is healed; the engine side runs exactly, with unzip 1.7x to 3.4x faster on the untrained stand-in (<a href=\"#sec-10-1\">Sec. 10.1</a>); the layer cut is being rescanned from the base weights on a multi-domain mix"),
         ("<b>Quantization-aware training</b> (the user&rsquo;s suggestion): K int8 and V int4 cache, int8 weights",
          f"without QAT, K int8 + V int4 costs 0.2% to 0.6% (<a href=\"#tab-{n_kv}\">Table {n_kv}</a>)",
          "22% fewer KV bytes, half the weight bytes (a MacBook reads weights every step); ratio cost expected near 0.1% to 0.3%",
          "in the main heal: K and V FP8 (e4m3, no scale) and int8 weights from 75% of the steps; the 4-bit V cache runs exactly but slower on the H100 (<a href=\"#sec-10-1\">Sec. 10.1</a>), so V int4 is left out"),
         ("<b>Per-input vocabulary head</b>", "rows of the same GEMM, so exact; 7k to 23k of 151,936 tokens per input",
          "cuts each verified row&rsquo;s cost (LM head and CDF): zip GEMMs about -30%, and the prerequisite for drafts to pay",
          f"not for speed: a 32,768-row head does not speed plain unzip and saves 10% to 11% with drafts (<a href=\"#tab-{n_voc}\">Table {n_voc}</a>); kept only as a ratio idea (<code>vocab-prune</code>)"),
         ("<b>Learned draft head</b> with a gate from costs measured on the device (drafts per round chosen at run time)",
          "spec3 is no faster than plain in v8 (34.2 vs 33.9 s): each draft row pays the full GEMMs, LM head and CDF",
          "after the vocabulary head: about 2x on PairLogsLong, about 1.1x on enwik8 [Fable estimate]", "done in the engine (<a href=\"#sec-10-1\">Sec. 10.1</a>): the head accepts 1.2 to 1.5 drafts per step when decoding (its 2.9 was an average over all chain starts), which does not pay on the H100; drafts per step are now chosen at run time (<code>spec_adapt</code>)"),
         ("<b>16-position zip tiles</b> (done)", "same bits as unzip&rsquo;s 8-position tiles", "zip 1.08x to 1.15x at 8,192, same bytes",
          "in <code>ilogs/engine/qwen3.py</code> (QZIP, now chosen per heads per KV head: 8 positions at 4 KV heads); larger exact tiles would need a hand-written kernel per device")]
    rows = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in R)
    return (f'<table id=tab-{n_tab} class=ideas><caption><b>Table {n_tab}.</b> The plan after the brainstorm with the Fable agent '
            '(read-only; it read the engine, the profiles and these probes), in order. Model changes come first because they cut '
            'work on every device; [estimate] marks numbers not yet measured. Not pursued: linear-attention or state-space '
            'layers (zip&rsquo;s parallel scan and unzip&rsquo;s recurrence sum in different orders, so the bits differ), 4-bit keys, '
            'a fixed 32,768-token vocabulary (5% to 9% of tokens fall outside), more n-gram or <code>eq-rounds</code> tuning.'
            '</caption><thead><tr><th>change</th><th>basis</th><th>expected</th><th>status</th></tr></thead>'
            f'<tbody>{rows}</tbody></table>')


def _share():
    P = _prof()
    if 8192 not in P:
        return 60.0
    c = _cat(P[8192]["prof"])
    return 100 * c["attention (KV reads)"] / sum(c.values())


def summary():
    v9 = _v9text()
    v10 = _v10text()
    return ((f"<b>ilogs-gpu-v10</b> (<a href=\"#sec-10-2\">Sec. 10.2</a>), v9 with 14 of 18 layers windowed: {v10} " if v10 else "") +
            (f"<b>ilogs-gpu-v9</b>, the 18-layer ilogs-lm-0.03 trained for long segments: {v9[0].lower() + v9[1:]} " if v9 else "") +
            "Toward v9 (<a href=\"#sec-10\">Sec. 10</a>): a v8 unzip step is "
            f"{_share():.0f}% attention; lm-0.02 cannot use context past 16k and loses to the base model on held-out code and JSON, "
            "so the next gains come from a model trained for long segments with fewer KV heads and quantization-aware training "
            "(being trained); zip with 16-position attention tiles is 1.08x to 1.15x faster with the same bytes"
            + (f"; the engine runs the planned local/global hybrid exactly, and windows on 12 of 14 layers make unzip "
               f"{X[8192][0][0]:.1f}x faster at 8,192-token segments and {X[max(X)][0][0]:.1f}x at {max(X):,} (untrained stand-in, "
               "times only)" if (X := _win_x()) else "") + ". ")


def section(n0, R01):
    """(summary sentence, HTML) of Sec. 10; tables n0 .. n0 + 14."""
    t_prof, t_kv, t_ctx, t_zip, t_win, t_e2e, t_spec, t_kvh, t_voc, t_qd, t_plan = (n0, n0 + 1, n0 + 2, n0 + 3, n0 + 4, n0 + 5,
                                                                                    n0 + 6, n0 + 7, n0 + 8, n0 + 9, n0 + 10)
    t_v9, t_kern, t_v10, t_str = n0 + 11, n0 + 12, n0 + 13, n0 + 14
    sh = _share()
    html = f"""<h2 id=sec-10>10. Toward ilogs-gpu-v9: speedups that carry over to other data and GPUs</h2>
<p>Goal (the user&rsquo;s): improvements that generalize, to data other than our two benchmark parts and to devices other than
the H100, such as a MacBook GPU (Triton does not run there; a port reimplements the kernels). On any device an unzip step
reads the weights and the KV cache of every segment, and plain unzip needs one step per token. So the levers that carry over
are fewer KV reads per token, fewer rounds per token and fewer FLOPs per token, and a model that predicts other data as well.
Two held-out parts guard against overfitting: Python source and MongoDB sample documents
(<code>data/benchmarks/make_heldout.py</code>; sets <code>code_long</code> and <code>mongo_long</code>), not in the fine-tuning
mix. The plan was brainstormed with the Fable agent before any long job (<a href="#tab-{t_plan}">Table {t_plan}</a>).</p>
<ul>
<li><b>KV reads dominate unzip</b> (<a href="#tab-{t_prof}">Table {t_prof}</a>): {sh:.0f}% of a v8 step at 8,192 tokens is
attention. Its time is set by key blocks visited (layers &times; KV heads &times; context / 64 per token), not by how full
the tiles are, so draft rows are nearly free in attention but each pays the full GEMMs, LM head and CDF. That is why v8&rsquo;s
3 n-gram drafts give no speed-up at 8,192.</li>
<li><b>Keys need 8 bits; values do not</b> (<a href="#tab-{t_kv}">Table {t_kv}</a>): 4-bit keys more than double the bits per
token, while 4-bit values with 8-bit keys cost 0.2% to 0.6%.</li>
<li><b>lm-0.02 cannot use long context</b> (<a href="#tab-{t_ctx}">Table {t_ctx}</a>): past 16k positions its bits per token
double, while the base model keeps gaining to 32k; it trained on units of at most 8,192 tokens. On held-out code and JSON
it is worse than the base at every position. Since the ratio grows 6.5% to 12% per doubling of the segment on PairLogsLong,
a model trained for 16k to 32k segments, with few KV reads per token, is the largest lever. A 2,000-step heal on units of
512 to 32,768 tokens (ctx_pilot14) removes the collapse: past 16k it is within 4% to 26% of the base on all four parts, so
long units fix it; its short-position gap to the base on held-out code and JSON (the cost of pruning to 14 layers) remains.</li>
<li><b>Zip at long segments</b> (<a href="#tab-{t_zip}">Table {t_zip}</a>): v8 zips 8,192-token segments slower than vLLM
because its attention tiles hold 8 positions and re-read all earlier keys per tile (70% of the zip forward). Tiles of 16
positions keep the bits and give zip 1.08x to 1.15x with the same bytes; larger tiles change the scores themselves.</li>
</ul>
{tab_prof(t_prof)}
{tab_kv(t_kv)}
{tab_ctx(t_ctx)}
{tab_zip(t_zip)}
{win_text(t_win, t_e2e)}
{tab_win(t_win)}
{tab_win_e2e(t_e2e)}
{tab_spec(t_spec)}
{tab_kvheads(t_kvh)}
<details class="more fail"><summary>Unsuccessful: a smaller vocabulary or LM head (unzip is bound by KV reads, not the head; <a href="#tab-{t_voc}">Table {t_voc}</a>)</summary>
<p>With windows the step has many more slots, so the LM head and CDF over 151,643 tokens looked like the next bound. A
32,768-token head leaves plain unzip unchanged and makes a step with 3 drafts 10% to 11% faster, while the truncated
tokenizer costs 10% to 15% of the ratio before fine-tuning (3% to 6% at 65,536) and codes 4% to 11% more tokens
(<a href="#tab-{t_voc}">Table {t_voc}</a>). A factored head (exact logits for the first 16k ids, learned logits for groups of
the rare ids) keeps the tokenizer but saves the same at most 11% of a step; its training was stopped once these times were in. At 825
to 1,651 slots a plain step reads 30 to 45 GB of FP8 KV cache, so the model levers that cut unzip time are fewer global
layers, smaller windows, fewer layers and fewer KV heads, in that order; vocabulary size is not one of them.</p>
{tab_vocab(t_voc)}
</details>
<p>What does bound the step is the attention kernel&rsquo;s use of memory bandwidth. A profile of ring unzip at 8,192
(<code>results/v9_ringprof</code>) puts attention at 64% of a step with 8 KV heads (about 1.9 TB/s of FP8 cache) and 57%
with 4 (about 1.3 TB/s). With 4 KV heads each unzip tile spent twice the tensor-core work per key byte on rows that plain
decode leaves empty; tiles of 16 rows remove that with byte-identical archives and make unzip 1.16x to 1.24x faster at 4
KV heads (<a href="#tab-{t_qd}">Table {t_qd}</a>). Split-K attention over fixed key chunks is exact too but gains little at
these slot counts, so it stays an option.</p>
{tab_qdec(t_qd)}
{tab_plan(t_plan, t_prof, t_kv, t_ctx, t_voc, t_kvh)}
<p>The finetune session now trains for this plan (the user put it under this session&rsquo;s direction on 2026-12-07): first a
2,000-step pilot heal of the 14-layer model with segments of 512 to 32k tokens, checked with the context probe of
<a href="#tab-{t_ctx}">Table {t_ctx}</a>; then lm-0.03, 18 layers and 4 KV heads, as one heal with multi-domain data,
distillation from long-context teachers and quantization-aware training, selected on held-out data. Every run is at most 1
node and about 4 node-hours.</p>
<h3 id=sec-10-2>10.2 ilogs-gpu-v9 and the kernel headroom for v11</h3>
<p><b>ilogs-gpu-v9</b> (<code>research/compress/ilogs_research/versions.py</code>) is the first model of this plan, ilogs-lm-0.03, on v8&rsquo;s engine
(<a href="#tab-{t_v9}">Table {t_v9}</a>). {_v9text()} The hybrid (4 global layers, windows of 1,024 with 4 sinks) is being
healed from it and becomes v10. Kernel work alone has little left on the H100 (<a href="#tab-{t_kern}">Table {t_kern}</a>):
attention streams the KV cache near the memory bandwidth, and GEMMs plus the fixed launch cost of a step are about 1.5 of
its 7 to 8 ms. A second Fable brainstorm (read-only, 2026-12-07) therefore ranks model changes that read fewer KV bytes first
for v11: global layers that keep every s-th key plus the last s (exact, since which keys exist depends only on position;
at 32k it cuts attention reads 1.7x at s = 2, 2.6x at 4 and 3.6x at 8), and a cheap trained draft head without memory
attention. Using half of each key&rsquo;s dimensions for the scores was tested untrained and fails (bits per byte 4x to 8x,
whichever RoPE frequencies are kept). For a MacBook, integer-exact layers from quantization-aware training (int8 sums are
exact in any order) and a table lookup in place of <code>exp</code> in the CDF would make the bytes the same on every
device.</p>
{tab_v9(t_v9)}
<p><b>ilogs-gpu-v10</b> (<a href="#tab-{t_v10}">Table {t_v10}</a>) is v9&rsquo;s model with 14 of its 18 layers windowed (1,024
keys plus 4 sinks), healed 3,000 steps: {_v10text()}</p>
{tab_v10(t_v10)}
{tab_kern(t_kern)}
<details class="more fail"><summary>Unsuccessful: strided global layers for v11 (exact and up to 3.6x faster attention, but 8% to 26% more bits on agent logs untrained; <a href="#tab-{t_str}">Table {t_str}</a>)</summary>
<p>The second Fable brainstorm ranked strided global memory first for v11: global layers keep every s-th key plus the most
recent ones, which is exact (which keys exist depends only on position) and cuts the bytes they read s-fold. The kernel works
(exact in any tiling, 3.2x to 3.6x faster at s = 4), but held-out agent logs and syslog lose 8% to 26% at s = 2 to 8, and
still 4.6% at 32k with a dense span of 8,192 keys (<a href="#tab-{t_str}">Table {t_str}</a>), above the 2% gate for a heal. Using
half of each key&rsquo;s dimensions for the scores failed too (4x to 8x the bits untrained, whichever RoPE frequencies were
kept). v11 instead targets the integer program for bytes that are the same on every device; its int8 GEMM runs exactly on
the H100&rsquo;s int8 tensor cores (<code>ilogs/engine/int_kernels.py</code>, <code>data/benchmarks/igemm_check.py</code>: 0 mismatches
in any tiling, a layer&rsquo;s GEMMs 1.26x faster than the engine&rsquo;s bf16 ones at 265 rows) and its lookup-table CDF weights
cost under 0.0003% (<code>data/benchmarks/lut_cdf_probe.py</code>).</p>
{tab_stride(t_str)}
</details>"""
    return summary(), html
