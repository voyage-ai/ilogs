"""Report 01b Sec. 10.3: ilogs-gpu-v11 (ilogs-lm-0.04h against v10) and engine work toward v12 (integer attention, the
ilogs-int-v2 coder, fewer KV heads in the global layers, drafters).

Reads: results/v11_int (iattn_check.json, iattn_poly.json), results/v11_gkv (engine_bench_gkv.py runs on v10 with pooled
global KV heads), results/v11_full (v11 vs v10 in the same jobs), results/v11_intv2 (int-v2 coder vs v10 and its float model),
data/agent_logs/results/heldout (finetune held-out evals; v11/e9/gate.json for E9), results/v11_draft (draft_sim_*.json, and the engine A/B of the majority drafter).
"""
import glob, json, os

from ilogs_research.report_01b_v4 import RES


def _load(d):
    out = {}
    for f in glob.glob(os.path.join(RES, d, "*@eng.json")):
        r = json.load(open(f))
        out[(r["segment"], r["tag"])] = r
    return out


def tab_iattn(n_tab):
    fc, fp = os.path.join(RES, "v11_int", "iattn_check.json"), os.path.join(RES, "v11_int", "iattn_poly.json")
    if not (os.path.exists(fc) and os.path.exists(fp)):
        return ""
    C, P = json.load(open(fc)), json.load(open(fp))
    rows = ""
    for t in C["timing"]:
        p = P.get(f"time_{t['slots']}_{t['P']}", {})
        rows += (f"<tr><td>{t['slots']} &times; {t['P']:,}</td><td>{1000 * t['fp8_ms']:.0f}</td><td>{1000 * p.get('table', t['int_ms']):.0f}</td>"
                 f"<td>{1000 * p['poly']:.0f}</td><td>{t['fp8_ms'] / p['poly']:.2f}x</td></tr>")
    ex = C["exact"] + [P["exact_W0"], P["exact_W1024"]]
    mism = sum(e.get("ref_mismatches", 0) for e in ex)
    zu = sum(e.get("zip_vs_unzip_rows_differing", e.get("zip_vs_unzip", 0)) for e in ex)
    return (f'<table id=tab-{n_tab}><caption><b>Table {n_tab}.</b> Integer attention of ilogs-int-v2 (<code>ilogs/engine/int_attn.py</code>) '
            'against the engine&rsquo;s FP8 attention (<code>_attn2</code>), one layer, 16 query heads, 8 KV heads, one unzip row per '
            'slot at a random position in the second half of the context; median of 20, &micro;s. Integer kernel: int8 K and V, q as '
            'two int8 halves, scores in int32 on int8 tensor cores, a first pass for the row maximum, then P = exp of the score '
            'difference as a 12-bit integer, sent to P&middot;V as two int8 halves. P from a 768-entry table (gather per score) or '
            f'from a cubic in integer multiplies and shifts (base 2, max error 9e-5; constants {tuple(P["poly"])}). Exact: '
            f'{mism} mismatches against an int64 reference and {zu} rows differing between zip tiles and one-row unzip tiles, '
            'for global and windowed (1,024 + 4 sinks) layers, both P definitions. The last column is the speed-up of the '
            'polynomial kernel over FP8 (above 1 = faster). Synthetic data; jobs 2664543-2664562, about 0.3 GPU-hours.</caption>'
            '<thead><tr><th>slots &times; context</th><th>FP8</th><th>integer, table P</th><th>integer, polynomial P</th>'
            f'<th>FP8 / polynomial</th></tr></thead><tbody>{rows}</tbody></table>')


def tab_gkv(n_tab):
    G = _load("v11_gkv")
    if (8192, "gkv8_s0") not in G:
        return ""
    sets = [("8 (v10)", "gkv8_s0", "gkv8_ad3"), ("4", "gkv4_s0", None), ("2", "gkv2f_s0", "gkv2f_ad3"), ("2, split-K 2,048", "gkv2fc2048_s0", None),
            ("1", "gkv1f_s0", None), ("1, split-K 2,048", "gkv1fc2048_s0", None)]
    rows = ""
    for lab, tp, ta in sets:
        cells = ""
        for s in (8192, 32768):
            base = G.get((s, "gkv8_s0"))
            r = G.get((s, tp))
            if r and base:
                u, ub = r["batch"]["unzip_s"], base["batch"]["unzip_s"]
                cells += f"<td>{u:.1f}</td><td>{ub / u:.2f}x</td><td>{r['engine_stats']['slots']}</td>"
            else:
                cells += "<td></td><td></td><td></td>"
        for s in (8192, 32768):
            b, r = G.get((s, "gkv8_ad3")), G.get((s, ta)) if ta else None
            cells += f"<td>{r['batch']['unzip_s']:.1f} ({b['batch']['unzip_s'] / r['batch']['unzip_s']:.2f}x)</td>" if (r and b) else "<td></td>"
        cls = " class=ref" if tp == "gkv8_s0" else ""
        rows += f"<tr{cls}><td>{lab}</td>{cells}</tr>"
    rt = all(r["batch"]["roundtrip"] for r in G.values())
    z = [r["batch"]["zip_s"] for (s, t), r in G.items() if s == 8192]
    return (f'<table id=tab-{n_tab}><caption><b>Table {n_tab}.</b> Fewer KV heads in the 4 global layers only. Unzip time (s) of '
            'enwik8 (1 MB part, 8 inputs) with v10&rsquo;s weights, the global layers&rsquo; k/v projections mean-pooled to the '
            'given number of KV heads (a stand-in for timing: the ratio needs a trained model), the 14 windowed layers unchanged; '
            'speed-up against v10 in the same setting (shaded row), and the slots that fit in the same 55 GB of cache. Plain unzip, '
            'and with up to 3 drafts (spec_adapt) in the last two columns. Layers with G query heads per KV head run attention on '
            'tiles of at most 32 / G positions, so zip and unzip rows share one MMA shape; split-K runs those layers over fixed '
            'chunks of 2,048 keys, which 32k segments need (only 72 segments run, so 1 or 2 KV heads leave too few programs per '
            f'layer). Round trips {"all exact" if rt else "<b>not all exact</b>"}; zip time is unchanged ({min(z):.1f} to {max(z):.1f} s at 8,192). '
            'A profile at 16k context puts attention at 88% of a v10 step and the global layers at 82% of its KV bytes. '
            '<code>research/compress/ilogs_research/engine_gkv.py</code>, <code>data/benchmarks/engine_bench_gkv.py</code>; jobs 2664925-2665035, about 6 GPU-hours.</caption>'
            '<thead><tr class=grp><th rowspan=2>global KV heads</th><th colspan=3 style="text-align:center">8,192 plain</th>'
            '<th colspan=3 style="text-align:center">32,768 plain</th><th colspan=2 style="text-align:center">3 drafts</th></tr>'
            '<tr><th>unzip s</th><th>speed-up</th><th>slots</th><th>unzip s</th><th>speed-up</th><th>slots</th><th>8,192</th><th>32,768</th></tr></thead>'
            f'<tbody>{rows}</tbody></table>')


def tab_draft(n_tab):
    S = {}
    for f in glob.glob(os.path.join(RES, "v11_draft", "draft_sim_*.json")):
        S.update(json.load(open(f)))
    E = {}
    for f in glob.glob(os.path.join(RES, "v11_draft", "*@eng.json")):
        r = json.load(open(f)); E[(r["part"], r["tag"])] = r
    if not S:
        return ""
    rows = ""
    for part, lab in (("pairlogs", "PairLogs"), ("enwik8", "enwik8"), ("code", "held-out code")):
        rec = S.get(f"{part}_8192_recent")
        if not rec:
            continue
        cells = ""
        for m in ("recent", "vote", "mg"):
            r = S.get(f"{part}_8192_{m}")
            cells += "".join(f"<td>{r[k]['a_1k']:.2f}</td>" if r else "<td></td>" for k in ("1", "3", "7"))
        ea, em = E.get((part, "ad3")), E.get((part, "mgad3"))
        cells += (f"<td>{ea['engine_stats']['accepted_per_step']:.3f} / {em['engine_stats']['accepted_per_step']:.3f}</td>"
                  f"<td>{ea['batch']['unzip_s']:.1f} / {em['batch']['unzip_s']:.1f}</td>") if (ea and em) else "<td></td><td></td>"
        rows += f"<tr><td>{lab}</td>{cells}</tr>"
    return (f'<table id=tab-{n_tab}><caption><b>Table {n_tab}.</b> Drafters without a model. Left: accepted drafts per step '
            'at draft lengths D = 1, 3 and 7, simulated from the token streams alone (a draft counts when it equals the next tokens; '
            'all segments of a part advance one token per step and draft from every segment&rsquo;s decoded tokens; positions from '
            '1,024 on; 8,192-token segments of the minified input, before dedup and hoist). recent: the engine&rsquo;s rule (the '
            'most recent occurrence of the longest matching window of 32 to 1 tokens, then its continuation); vote: each drafted '
            'token is the most frequent continuation of its longest window; mg: vote with one (candidate, count) slot per window, '
            'as a GPU hash table holds it. Right: the engine with v10, up to 3 drafts (spec_adapt), recent / mg '
            '(<code>research/compress/ilogs_research/gpu_draft_mg.py</code>): accepted drafts per step and unzip seconds. <code>data/benchmarks/draft_sim.py</code> '
            '(CPU), jobs 2664782-2664846 and 2664867.</caption>'
            '<thead><tr class=grp><th rowspan=2>part</th><th colspan=3 style="text-align:center">recent</th>'
            '<th colspan=3 style="text-align:center">vote</th><th colspan=3 style="text-align:center">mg</th><th colspan=2 style="text-align:center">engine, recent / mg</th></tr>'
            '<tr><th>1</th><th>3</th><th>7</th><th>1</th><th>3</th><th>7</th><th>1</th><th>3</th><th>7</th><th>accepted</th><th>unzip s</th></tr></thead>'
            f'<tbody>{rows}</tbody></table>')


HO = os.path.join(os.path.dirname(RES), "..", "agent_logs", "results")
SETS = [("heldout_agent", "agent logs"), ("heldout_code", "Python"), ("heldout_code2", "other code"), ("heldout_syslog", "syslog"),
        ("heldout_json", "JSON"), ("fineweb_val", "FineWeb")]
PARTS = [("enwik8", "enwik8"), ("pairlogs", "PairLogsLong"), ("code", "code (held out)"), ("mongo", "MongoDB logs (held out)")]


def _ratio(r):
    return sum(f["bytes"] for f in r["files"].values()) / sum(f["zipped"] for f in r["files"].values())


def _dd(x, ref, fmt="{:+.1f}%", higher=True):
    d = 100 * (x / ref - 1)
    return f'<span class="dd {"pos" if (d > 0) == higher else "neg"}">({fmt.format(d)})</span>'


def _loadp(d):
    out = {}
    for f in glob.glob(os.path.join(RES, d, "*@eng.json")):
        r = json.load(open(f))
        out[(r["part"], r["segment"], r["tag"])] = r
    return out


def tab_v11(n_tab):
    """v11 against v10: held-out bits (finetune evals) and the engine (same jobs, spec 3 spec_adapt)."""
    V = _loadp("v11_full")
    rows, gm = "", {"r": [], "z": [], "u": []}
    for part, name in PARTS:
        for S in (8192, 32768):
            a, b = V.get((part, S, "v11ad3")), V.get((part, S, "v10ad3"))
            if not (a and b):
                continue
            ra, rb = _ratio(a), _ratio(b)
            za, zb, ua, ub = a["batch"]["zip_s"], b["batch"]["zip_s"], a["batch"]["unzip_s"], b["batch"]["unzip_s"]
            gm["r"].append(ra / rb); gm["z"].append(zb / za); gm["u"].append(ub / ua)
            ok = "yes" if a["batch"]["roundtrip"] and b["batch"]["roundtrip"] else "<b>no</b>"
            rows += (f"<tr><td>{name}</td><td>{S:,}</td><td>{rb:.3f}</td><td>{ra:.3f} {_dd(ra, rb, '{:+.2f}%')}</td>"
                     f"<td>{zb:.1f}</td><td>{za:.1f} {_dd(zb, za, '{:+.0f}%')}</td><td>{ub:.1f}</td><td>{ua:.1f} {_dd(ub, ua, '{:+.0f}%')}</td><td>{ok}</td></tr>")
    if not rows:
        return ""
    g = lambda xs: (100 * (float(__import__("numpy").exp(__import__("numpy").log(xs).mean())) - 1))  # noqa: E731
    rows += (f'<tr class=mean><td colspan=3>geometric mean</td><td><span class="dd {"pos" if g(gm["r"]) > 0 else "neg"}">({g(gm["r"]):+.2f}%)</span></td>'
             f'<td></td><td>({g(gm["z"]):+.0f}%)</td><td></td><td>({g(gm["u"]):+.0f}%)</td><td></td></tr>')
    ho = ""
    fa, fb = os.path.join(HO, "heldout", "s2_l20h.json"), os.path.join(HO, "heldout", "s2_main_h.json")
    if os.path.exists(fa) and os.path.exists(fb):
        A, B = json.load(open(fa))["sets"], json.load(open(fb))["sets"]
        fb2 = os.path.join(HO, "heldout", "s2_main_h_code2.json")
        if "heldout_code2" not in B and os.path.exists(fb2):
            B.update(json.load(open(fb2))["sets"])
        cells = []
        for k, name in SETS:
            if k in A and k in B:
                c8 = 100 * (A[k]["bpb_copies"] / B[k]["bpb_copies"] - 1)
                c32 = 100 * (A[k]["by_position"]["bpb_copies"] / B[k]["by_position"]["bpb_copies"] - 1)
                cells.append(f"{name} {c8:+.1f}% / {c32:+.1f}%")
        ho = ("Held-out bits per byte of v11&rsquo;s model against v10&rsquo;s (finetune <code>heldout_eval</code>, copies "
              "included, 8K / 32K-token contexts; negative is better): " + ", ".join(cells) + ". ")
    return (f'<table id=tab-{n_tab}><caption><b>Table {n_tab}.</b> ilogs-gpu-v11 (ilogs-lm-0.04h) against ilogs-gpu-v10 '
            '(ilogs-lm-0.03h) on the engine, both with spec 3 and drafts chosen at run time, run in the same job. enwik8 and '
            'PairLogsLong: 1 MB parts, all inputs; code and MongoDB logs: the held-out 4 MB parts. Ratio is input / compressed '
            'bytes (higher is better); zip and unzip are wall seconds for the whole part on one H100, model load excluded; in '
            'parentheses the change from v10 (blue: better). Round trip: the unzipped bytes equal the input for both. ' + ho +
            'Jobs 2664884-2664886.</caption>'
            '<thead><tr><th>part</th><th>segment</th><th>v10 ratio</th><th>v11 ratio</th><th>v10 zip</th><th>v11 zip</th>'
            f'<th>v10 unzip</th><th>v11 unzip</th><th>round trip</th></tr></thead><tbody>{rows}</tbody></table>')


def tab_intv2(n_tab):
    """The ilogs-int-v2 coder (E4's integer QAT arm, 18 layers) against v10 and its own float model, same job."""
    V = _loadp("v11_intv2")
    rows = ""
    for part, name in PARTS[:2]:
        ref = V.get((part, 8192, "v10_s0"))
        if not ref:
            continue
        rr, zr, ur = _ratio(ref), ref["batch"]["zip_s"], ref["batch"]["unzip_s"]
        for tag, what in (("v10_s0", "v10 (ilogs-lm-0.03h, FP8 KV)"), ("e4float_s0", "E4 int arm, float weights on v10&rsquo;s engine"),
                          ("intv2_s0", "ilogs-int-v2, torch CDF"), ("intv2f_s0", "ilogs-int-v2, fused integer CDF")):
            r = V.get((part, 8192, tag))
            if not r:
                continue
            x, z, u = _ratio(r), r["batch"]["zip_s"], r["batch"]["unzip_s"]
            cls = " class=ref" if tag == "v10_s0" else ""
            dr = "" if tag == "v10_s0" else " " + _dd(x, rr, "{:+.2f}%")
            dz = "" if tag == "v10_s0" else f" ({z / zr:.2f}x)"
            du = "" if tag == "v10_s0" else f" ({u / ur:.2f}x)"
            rows += (f"<tr{cls}><td>{name}</td><td>{what}</td><td>{x:.3f}{dr}</td><td>{z:.1f}{dz}</td><td>{u:.1f}{du}</td>"
                     f"<td>{'yes' if r['batch']['roundtrip'] else '<b>no</b>'}</td></tr>")
    if not rows:
        return ""
    return (f'<table id=tab-{n_tab}><caption><b>Table {n_tab}.</b> The ilogs-int-v2 coder (<code>ilogs/engine/intv2_coder.py</code>: '
            'int8 GEMMs with integer requantization, int8 K/V caches with rings for windowed layers, integer attention, an int16 '
            'head and an integer CDF of total 2<sup>30</sup>) in EngineCoder, against v10 in the same job (shaded). Model: the integer '
            'arm of E4 (v10 healed 2,000 steps with integer QAT, static scales from <code>ilogs/engine/intv2_ref.py</code>); '
            '&ldquo;float weights&rdquo; runs the same checkpoint before integer conversion on v10&rsquo;s FP8 engine. 1 MB parts, '
            'all inputs, 8,192-token segments, no speculation. Ratio as input / compressed bytes with the change from v10; zip and '
            'unzip in wall seconds with the multiple of v10&rsquo;s time (above 1 = slower). All integer runs are exact by '
            'construction (no floating point in the model or the coder). Jobs 2665052 and 2665111, about 1.3 GPU-hours.</caption>'
            '<thead><tr><th>part</th><th>coder</th><th>ratio</th><th>zip s</th><th>unzip s</th><th>round trip</th></tr></thead>'
            f'<tbody>{rows}</tbody></table>')


def tab_v12(n_tab):
    """ilogs-gpu-v12 (int-v2 of the 20-layer model) against v11 on the H100, same job, plus the H100 -> Mac round trip."""
    V = _loadp("v12_int")
    rows, gr, gz, gu = "", [], [], []
    for part, name in PARTS[:3]:
        a, b = V.get((part, 8192, "v12int")), V.get((part, 8192, "v11plain"))
        if not (a and b):
            continue
        ra, rb = _ratio(a), _ratio(b)
        za, zb, ua, ub = a["batch"]["zip_s"], b["batch"]["zip_s"], a["batch"]["unzip_s"], b["batch"]["unzip_s"]
        gr.append(ra / rb); gz.append(za / zb); gu.append(ua / ub)
        ok = "yes" if a["batch"]["roundtrip"] and b["batch"]["roundtrip"] else "<b>no</b>"
        rows += (f"<tr><td>{name}</td><td>{rb:.3f}</td><td>{ra:.3f} {_dd(ra, rb, '{:+.2f}%')}</td><td>{zb:.1f}</td><td>{za:.1f} ({za / zb:.2f}x)</td>"
                 f"<td>{ub:.1f}</td><td>{ua:.1f} ({ua / ub:.2f}x)</td><td>{ok}</td></tr>")
    if not rows:
        return ""
    import numpy as np
    g = lambda xs: float(np.exp(np.log(xs).mean()))  # noqa: E731
    rows += (f'<tr class=mean><td colspan=2>geometric mean</td><td><span class="dd {"pos" if g(gr) > 1 else "neg"}">({100 * (g(gr) - 1):+.2f}%)</span></td>'
             f'<td></td><td>({g(gz):.2f}x)</td><td></td><td>({g(gu):.2f}x)</td><td></td></tr>')
    X = ""
    fz, fu = os.path.join(RES, "v12_int", "xdevice_zip_h100.json"), os.path.join(RES, "v12_int", "xdevice_unzip_mac.json")
    if os.path.exists(fz) and os.path.exists(fu):
        Z, U = json.load(open(fz)), json.load(open(fu))
        X = (f" Across devices: {len(Z['tokens'])} tokens of an OpenSSH log zipped on the H100 (ratio {Z['ratio']:.2f}, engine equal to "
             f"the int64 reference: {'yes' if Z['engine_equals_reference'] else 'no'}) unzip on an Apple M5 Max CPU to the same tokens "
             f"({'exact' if U['roundtrip'] else 'NOT exact'}, {U['s']:.1f} s).")
    return (f'<table id=tab-{n_tab}><caption><b>Table {n_tab}.</b> ilogs-gpu-v12, the integer version: ilogs-int-v2-l20h (v11&rsquo;s '
            'model healed 5,000 more steps with integer QAT on a fresh sample of the mix, then converted to int-v2) on the int-v2 '
            'coder, against ilogs-gpu-v11 (FP8 engine) in the same job. 1 MB parts (code: held-out 4 MB), all inputs, 8,192-token '
            'segments, no speculation. Ratio with the change from v11 (blue: better); zip and unzip in wall seconds on one H100 '
            'with the multiple of v11&rsquo;s time (above 1 = slower).' + X + ' Job 2665281.</caption>'
            '<thead><tr><th>part</th><th>v11 ratio</th><th>v12 ratio</th><th>v11 zip</th><th>v12 zip</th><th>v11 unzip</th>'
            f'<th>v12 unzip</th><th>round trip</th></tr></thead><tbody>{rows}</tbody></table>')


def xdevice():
    """Sentence on the H100 -> Mac round trip (results/v11_intv2/xdevice_*.json, mac_check.json)."""
    fz, fu, fm = (os.path.join(RES, "v11_intv2", n) for n in ("xdevice_zip_h100.json", "xdevice_unzip_mac_kv.json", "mac_check.json"))
    if not (os.path.exists(fz) and os.path.exists(fu)):
        return ""
    Z, U = json.load(open(fz)), json.load(open(fu))
    mc = json.load(open(fm)) if os.path.exists(fm) else {}
    return (f"<p><b>Across devices.</b> On an Apple M5 Max CPU the int64 reference gives the same hashes as the H100 engine for every "
            f"layer&rsquo;s residual, the logits and the coding bounds of the test vector ({'all equal' if mc.get('all_agree') else 'see mac_check.json'}). "
            f"A full round trip also holds: {len(Z['tokens'])} tokens of an OpenSSH log zipped on the H100 by the CUDA int-v2 engine "
            f"(ratio {Z['ratio']:.2f}) unzip on the MacBook to the same tokens "
            f"({'exact' if U['roundtrip'] else 'NOT exact'}; <code>data/benchmarks/intv2_xdevice.py</code>: the reference with an "
            f"integer KV-cache step and the same C range coder compiled with clang, {U['s']:.1f} s on the CPU, about "
            f"{U['tokens'] / U['s']:.0f} tokens/s). The FP8 engine cannot do this: its bits depend on the GPU&rsquo;s float "
            "kernels. A fast Mac path (Metal int8 kernels) is the remaining work for an integer version.</p>")


def _e9():
    f = os.path.join(HO, "v11", "e9", "gate.json")
    if not os.path.exists(f):
        return ""
    G = json.load(open(f))
    names = dict(SETS + [("pairlogs_long", "PairLogsLong"), ("enwik8", "enwik8")])
    return ", ".join(f"{names.get(r['set'], r['set'])} {r['pct8k']:+.1f}% / {r['pct32k']:+.1f}%" for r in G["rows"])


def summary_v12():
    V = _loadp("v12_int")
    r = [_ratio(V[(p, 8192, "v12int")]) / _ratio(V[(p, 8192, "v11plain")]) for p, _ in PARTS[:3] if (p, 8192, "v12int") in V and (p, 8192, "v11plain") in V]
    if not r:
        return ""
    return (f"<b>ilogs-gpu-v12</b> is the first integer version: its files decode bit for bit on a MacBook as on the H100, at "
            f"v11&rsquo;s ratio (within {100 * max(abs(x - 1) for x in r):.2f}%, <a href=\"#sec-10-3\">Sec. 10.3</a>) and 1.11x to 1.19x its unzip time. ")


def summary():
    """One sentence for the report's summary box (empty until v11's benchmark exists)."""
    V = _loadp("v11_full")
    r, u = [], []
    for part, _ in PARTS:
        for S in (8192, 32768):
            a, b = V.get((part, S, "v11ad3")), V.get((part, S, "v10ad3"))
            if a and b:
                r.append(_ratio(a) / _ratio(b)); u.append(b["batch"]["unzip_s"] / a["batch"]["unzip_s"])
    if not r:
        return ""
    import numpy as np
    gr, gu = 100 * (np.exp(np.log(r).mean()) - 1), 100 * (np.exp(np.log(u).mean()) - 1)
    return (f"<b>ilogs-gpu-v11</b> (a 20-layer hybrid, ilogs-lm-0.04h) compresses {gr:+.1f}% better than v10 (geometric mean over "
            f"{len(r)} part and segment pairs, <a href=\"#sec-10-3\">Sec. 10.3</a>) with unzip speed {gu:+.0f}%, and the integer "
            "format ilogs-int-v2 now runs end to end with exact round trips at 1.16-1.22x v10&rsquo;s unzip time. ")


def section(n0):
    """HTML of Sec. 10.3; tables n0 .. n0 + 5."""
    t_v11, t_ia, t_iv, t_v12, t_gkv, t_dr = n0, n0 + 1, n0 + 2, n0 + 3, n0 + 4, n0 + 5
    G = _load("v11_gkv")
    sp = lambda s, t: G[(s, "gkv8_s0")]["batch"]["unzip_s"] / G[(s, t)]["batch"]["unzip_s"] if (s, t) in G and (s, "gkv8_s0") in G else float("nan")  # noqa: E731
    return f"""<h3 id=sec-10-3>10.3 ilogs-gpu-v11 and engine work toward v12</h3>
<p><b>ilogs-gpu-v11</b> (<a href="#tab-{t_v11}">Table {t_v11}</a>) runs v10&rsquo;s engine and coder on ilogs-lm-0.04h: 20 of
Qwen3-0.6B-Base&rsquo;s layers instead of 18, 4 global (stored 1, 6, 8, 14) and 16 with v10&rsquo;s window of 1,024 keys plus 4
sinks, healed 12,000 steps on the multi-domain mix with Python source added to the code domain and FP8 K/V plus int8 weights
trained in from 75% of the steps (finetune run s2_l20h, 2.5 node-hours). Its held-out bits are lower than v10&rsquo;s on every
set, the gate (agent logs at least 1 point better, no set worse) passes, and the engine stays exact (0 rows differ between zip,
plain unzip and verify). Two more layers cost some time per token.</p>
{tab_v11(t_v11)}
<p><b>Integer attention</b> (<a href="#tab-{t_ia}">Table {t_ia}</a>). The attention of the integer format ilogs-int-v2
runs exactly on the H100&rsquo;s int8 tensor cores, with the same integers for zip and unzip tiles. With P from a lookup
table it took twice the FP8 kernel&rsquo;s time, half of it in the table gather; P as a cubic in integer multiplies and shifts
brings it to 1.09x the FP8 time at 8,192 and makes it faster than FP8 at 32,768. The finetune session measured this P
definition at +0.02% to +0.06% bits on v9, the same as the table, and froze it into the int-v2 spec. Its quantization-aware
training test (E4: int8 K/V, int8 GEMM inputs, q as two int8 halves) ends within 0.5% of the FP8 arm on every held-out set.
</p>
{tab_iattn(t_ia)}
<p><b>The ilogs-int-v2 coder</b> (<a href="#tab-{t_iv}">Table {t_iv}</a>). The whole forward of E4&rsquo;s integer arm now runs in
CUDA (<code>ilogs/engine/intv2.py</code>, <code>ilogs/engine/intv2_fused.py</code>) and matches the int64 reference
(<code>ilogs/engine/intv2_ref.py</code>) on all 18 layers, the logits and the coding bounds of its test vector. Plugged into
EngineCoder it zips and unzips with exact round trips, at a ratio 0.2% to 0.3% below the same model in float and 0.4% to 0.7%
below v10. A fused integer CDF brought unzip from 1.30-1.36x to 1.16-1.22x v10&rsquo;s time; the remaining gap is the integer
step itself (5.1 ms against 4.7 ms for 130 rows at 4,096 positions, most of it attention). The value of the format is that the
same bits come out on any hardware with int8 and int32 arithmetic, which floating-point engines cannot promise across GPUs and
Macs. Next: an int-v2 QAT heal of v11&rsquo;s model (about 1.5 node-hours, running), then the coder on Metal.</p>
{tab_intv2(t_iv)}
{xdevice()}
<p><b>ilogs-gpu-v12, the integer version</b> (<a href="#tab-{t_v12}">Table {t_v12}</a>). The finetune session healed v11&rsquo;s
model 5,000 more steps with integer QAT (1.1 node-hours) and converted it to int-v2 (ilogs-int-v2-l20h). On the engine it codes
within 0.07% of v11&rsquo;s ratio, so the integer format now costs nothing in ratio; unzip takes 1.11x to 1.19x v11&rsquo;s time and
zip about 1.5x. v12 is the first version whose files decode bit for bit on another kind of machine.</p>
{tab_v12(t_v12)}
<p><b>Fewer KV heads in the global layers</b> (<a href="#tab-{t_gkv}">Table {t_gkv}</a>). In v10 the 4 global layers read most
of the KV bytes of a long-context step. With their K/V pooled to 2 heads (a stand-in for timing), unzip is {sp(8192, "gkv2f_s0"):.2f}x faster at
8,192-token segments and {sp(32768, "gkv2fc2048_s0"):.2f}x at 32,768 (1 head: {sp(8192, "gkv1f_s0"):.2f}x and {sp(32768, "gkv1fc2048_s0"):.2f}x), with exact
round trips. Two engine fixes were needed for this: tiles cut to at most 32 rows used to send empty pieces through the whole
context, and long segments need split-K attention because 1 or 2 KV heads leave too few programs. The ratio cost is too
high so far: a 2,000-step heal of v10 with 2 global KV heads from mean-pooled K/V (E9, 0.65 node-hours; control: E4&rsquo;s FP8
arm with the same data) ends with more bits on every held-out set ({_e9()}; 8K / 32K), against a limit of +0.3% on agent logs.
v11 keeps 8 KV heads; a longer heal or a better init (SVD of the K/V projections) would be needed to use this speed-up.</p>
{tab_gkv(t_gkv)}
<details class="more fail"><summary>Unsuccessful: better drafters without a model (voting gains at most 1% to 10% in simulation, nothing in the engine; <a href="#tab-{t_dr}">Table {t_dr}</a>)</summary>
<p>A draft is accepted only if it equals the next tokens, so drafters can be compared on token streams alone. Drafting each
token as the most frequent continuation of its window gains 1% on PairLogs and 10% on enwik8 over the engine&rsquo;s most
recent occurrence at D = 3 in simulation, and the variant that fits a GPU hash table gains nothing; in the engine with v10 it
accepts the same drafts and unzips 0% to 3% slower. A learned draft head without attention to the context (E8, the finetune
session) accepted 0.24 to 0.46 drafts per step at D = 1 to 3, below the n-gram drafter&rsquo;s 0.47 to 0.88, because acceptance on
logs comes from copying. The n-gram drafter stays.</p>
{tab_draft(t_dr)}
</details>"""
