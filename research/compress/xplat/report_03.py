"""Render reports/03_xcompatibility.html (the cross-platform bit-exact compressor, format ilogs-int-v1) from the xplat
results, then rebuild reports/index.html.

Inputs (all in xplat/results/): bench/<machine>_<device>/{env,<set>,cross}.json (xplat/bench_xplat.py),
ratio_int_v1.json (test_int.py ratio), retime_t8k.json (step 1 timings), costs.json (job list for the cost section);
and report 01's data/benchmarks/results/timing/<set>.json for the reference ratios.
    python3 xplat/report_03.py
"""
import glob, html, json, math, os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(HERE, "results")
BENCH = os.path.join(RES, "bench")
OUT = os.path.join(ROOT, "reports", "03_xcompatibility.html")
E = html.escape
SETS = ["loghub-10k", "swe_chat-10k", "pairlogs-10k", "enwik8-10k"]
SET_NAME = {"loghub-10k": '<a href="https://github.com/logpai/loghub">Loghub</a>',
            "swe_chat-10k": '<a href="https://huggingface.co/datasets/SALT-NLP/SWE-chat">SWE-chat</a>',
            "pairlogs-10k": '<a href="https://huggingface.co/datasets/zanwenfu/PairLogs">PairLogs</a>',
            "enwik8-10k": '<a href="https://mattmahoney.net/dc/textdata.html">enwik8</a>'}
DEVS = [("linux_cpu", "Linux CPU"), ("linux_cuda", "Linux H100"), ("mac_cpu", "Mac CPU"), ("mac_mps", "Mac GPU (MPS)")]
SS = [256, 512, 1024]
EXPECT = dict(model="db4acf6b5ee0b39603d86a9bf871a3acf3567ebc8c6d79d9fc529693e64704e3",
              logits="87f026f511ccc79bae769d5b82a665d802fd2092548c2f5086bf3852b369586c",
              bounds="fd5e02b4d8bbe1465675106966abe6f696b768682f8a9e3fff2261cbfe0c31d9")
REFS = [("Qwen3-0.6B", "ilogs, float Qwen3-0.6B, whole file"), ("paq8px -8LT", "paq8px -8LT"),
        ("brotli -q11", "brotli -11"), ("xz -9e", "xz -9e")]
QWEN = '<a href="https://huggingface.co/Qwen/Qwen3-0.6B-Base">Qwen3-0.6B-Base</a>'


def jload(p):
    return json.load(open(p)) if os.path.exists(p) else None


def load():
    b = {}
    for d, _ in DEVS:
        for key in (d, d + "_v2", d + "_v3", d + "_v4", d + "_v5", d + "_v6", d + "_v7", d + "_v8", d + "_v9", d + "_v10"):  # tagged reruns after the speed changes of Sec. 3.4 (bench_xplat.py --tag)
            dd = os.path.join(RES, "bench", key)
            b[key] = dict(env=jload(os.path.join(dd, "env.json")), cross=jload(os.path.join(dd, "cross.json")) or {},
                          sets={s: jload(os.path.join(dd, f"{s}.json")) for s in SETS})
    refs = {}
    for s in SETS:
        t = jload(os.path.join(ROOT, "data", "benchmarks", "results", "timing", f"{s}.json"))
        if not t:
            continue
        raw = sum(r["bytes"] for r in t["rows"])
        refs[s] = {k: raw / sum(r[k]["bytes"] for r in t["rows"]) for k, _ in REFS if all(k in r for r in t["rows"])}
    return b, refs, jload(os.path.join(RES, "ratio_int_v1.json")), jload(os.path.join(RES, "retime_t8k.json")), \
        jload(os.path.join(RES, "costs.json")) or [], jload(os.path.join(RES, "speed_mps_b64.json"))


def latest(b, d):
    """The newest tagged rerun of machine d with results (v10 down to v2), or None."""
    for t in ("_v10", "_v9", "_v8", "_v7", "_v6", "_v5", "_v4", "_v3", "_v2"):
        if any(b[d + t]["sets"].values()):
            return d + t
    return None


def row(b, d, s, S):
    x = b[d]["sets"].get(s)
    return x and x["rows"].get(str(S))


def dd(x, ref, fmt="{:+.2f}", lower_better=False):
    """Diff in parentheses: blue (pos) when better, red (neg) when worse."""
    d = x - ref
    g = -d if lower_better else d
    cls = "pos" if g > 0 else "neg" if g < 0 else ""
    return f' <span class="dd {cls}">({fmt.format(d) if abs(d) > 1e-12 else "0"})</span>'


def gmean(v):
    return math.exp(sum(math.log(x) for x in v) / len(v)) if v else float("nan")


def ok(x):
    return '<span class=ok>yes</span>' if x else '<b class=neg>NO</b>'


def tm(x):
    return "" if x is None else f"{x:.0f}" if x >= 100 else f"{x:.1f}"


# ---------------------------------------------------------------------------------------------- figure
def fig_steps(rt):
    """Horizontal bars: MPS decode step time per change (B = 1 and B = 4), hover = numbers."""
    h = rt["mps_step_ms_history"]
    W, L, R, bh, gap = 720, 400, 50, 11, 10
    H = 20 + len(h) * (2 * bh + gap) + 24
    mx = max(max(x["B1"], x["B4"]) for x in h)
    X = lambda v: L + v / mx * (W - L - R)
    o = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="MPS decode step time per change" '
         f'style="max-width:{W}px;font:12px system-ui,sans-serif">']
    for t in range(0, int(mx) + 1, 100):
        o.append(f'<line x1="{X(t):.1f}" y1="12" x2="{X(t):.1f}" y2="{H - 22}" stroke="var(--track)"/>'
                 f'<text x="{X(t):.1f}" y="{H - 8}" text-anchor="middle" fill="var(--text-3)">{t} ms</text>')
    y = 16
    for i, x in enumerate(h):
        o.append(f'<text x="{L - 8}" y="{y + bh + 4}" text-anchor="end" fill="var(--text-1)">{i + 1}. {E(x["change"])}</text>')
        for k, col in (("B1", "var(--bar)"), ("B4", "var(--text-3)")):
            tip = f'{x["change"]}: {x[k]} ms per step at batch {k[1]}'
            o.append(f'<g><title>{E(tip)}</title><rect x="{L}" y="{y}" width="{X(x[k]) - L:.1f}" height="{bh}" fill="{col}" rx="2"/>'
                     f'<text x="{X(x[k]) + 4:.1f}" y="{y + bh - 1}" fill="var(--text-2)">{x[k]}</text></g>')
            y += bh
        y += gap
    o.append("</svg>")
    return "".join(o)


# ---------------------------------------------------------------------------------------------- tables
def tab_gemm(b):
    rows = []
    for d, name in DEVS:
        e = b[d]["env"]
        if not e:
            rows.append(f"<tr><td>{name}</td><td colspan=4 class=note>pending</td></tr>")
            continue
        for k, g in e["gemm"].items():
            bad = g["mismatches"]
            rows.append(f"<tr><td>{name}</td><td>{E(k)}</td><td>{g['outputs']:,}</td>"
                        f"<td>{'<b class=neg>' + str(bad) + '</b>' if bad else '0'}</td><td>{g['control_2_27_mismatches']:,}</td></tr>")
    return ("<table id=tab-1><caption><b>Table 1.</b> fp32 GEMM exactness on integer matrices whose row L2 norms multiply to at most "
            "2<sup>24</sup> (<code>xplat/gemm_exact_check.py</code>): outputs that differ from the int64 reference, over 6 shapes "
            "&times; 2 weight kinds (about 10M outputs per backend). The control column uses 8&times; the bound (2<sup>27</sup>) and "
            "must fail, which shows the check can detect errors. Red = not exact.</caption>"
            "<tr><th>machine</th><th>backend</th><th>outputs</th><th>mismatches at 2<sup>24</sup></th><th>control 2<sup>27</sup></th></tr>"
            + "".join(rows) + "</table>")


def tab_hash(b):
    rows = []
    for d, name in DEVS:
        e = b[d]["env"]
        if not e:
            rows.append(f"<tr><td>{name}</td><td colspan=7 class=note>pending</td></tr>")
            continue
        h, t = e["hash"], e["tests"]
        n_ok = sum(v["ok"] is True for v in t.values())
        fails = [k for k, v in t.items() if v["ok"] is not True]
        env = e["env"]
        rows.append(f"<tr><td>{name}</td><td>{E(env.get('gpu') or env['cpu'])}</td><td>{E(h['torch'])}</td><td>{E(h['attn'])}</td>"
                    f"<td><code>{h['logits_sha256'][:12]}</code> {ok(h['logits_sha256'] == EXPECT['logits'])}</td>"
                    f"<td><code>{h['bounds_sha256'][:12]}</code> {ok(h['bounds_sha256'] == EXPECT['bounds'])}</td>"
                    f"<td>{ok(h['decode_equals_prefill'])}</td>"
                    f"<td>{n_ok} / {len(t)}{(' <b class=neg>' + E(', '.join(fails)) + '</b>') if fails else ''}</td></tr>")
    return ("<table id=tab-2><caption><b>Table 2.</b> The integer model on each machine (<code>bench_xplat.py env</code>): sha256 of the "
            "int32 logits and of the CDF bounds of a fixed 3 &times; 96 token input (yes = equal to the expected value), whether "
            "token-by-token decoding gives the same logits as one prefill, and the unit tests of <code>test_int.py</code> passed "
            "(bounds, prefill = decode, batch invariance, attention paths, CDF, deferred-check redo, self test). Attention: f64 = "
            "fp64 matmuls, split = 8-bit halves in fp32 (no fp64 on MPS).</caption>"
            "<tr><th>machine</th><th>hardware</th><th>torch</th><th>attention</th><th>logits sha256</th><th>bounds sha256</th>"
            "<th>decode = prefill</th><th>tests</th></tr>" + "".join(rows) + "</table>")


def tab_cost(ri):
    names = {"enwik8": "enwik8 (Wikipedia XML)", "agent_json": "agent logs (PairLogs, SWE-chat JSONL)"}
    rows = []
    for k, r in ri.items():
        rows.append(f"<tr><td>{names.get(k, k)}</td><td>{r['tokens']:,}</td><td>{r['float_bits_per_token']:.5f}</td>"
                    f"<td>{r['int_bits_per_token']:.5f}{dd(r['int_bits_per_token'], r['float_bits_per_token'], '{:+.5f}', lower_better=True)}</td>"
                    f"<td>{-r['cost_percent']:+.3f}%</td><td>{r['kl_bits_per_token']:.5f}</td><td>{r['argmax_flips']:.1%}</td></tr>")
    return ("<table id=tab-3><caption><b>Table 3.</b> What the integer model costs in compression, measured through the coder's CDF on "
            "10 segments of 1,024 tokens per row (<code>test_int.py ratio</code>): bits per token of the fp32 Hugging Face model (reference) and "
            "of the integer model (diff in parentheses; higher bits = worse), the implied ratio change, the KL divergence between the "
            "two next-token distributions, and how often their argmax differs.</caption>"
            "<tr><th>text</th><th>tokens</th><th>fp32 bits/token</th><th>integer bits/token</th><th>ratio change</th>"
            "<th>KL bits/token</th><th>argmax differs</th></tr>" + "".join(rows) + "</table>")


def agree(b, s, S):
    """(ratio, n devices with this set and S, n whose combined sha256 equals the first one's, all round trips ok)"""
    rs = [row(b, d, s, S) for d, _ in DEVS]
    rs = [r for r in rs if r]
    if not rs:
        return None
    return rs[0]["ratio"], len(rs), sum(r["sha256"] == rs[0]["sha256"] for r in rs), all(r["roundtrip"] for r in rs)


def tab_ratio(b, refs):
    rows, gm = [], {S: [] for S in SS}
    gq, gref = [], {k: [] for k, _ in REFS}
    for s in SETS:
        q = refs.get(s, {}).get("Qwen3-0.6B")
        cells = []
        for S in SS:
            a = agree(b, s, S)
            if not a:
                cells.append("<td class=note>pending</td>")
                continue
            r, n, same, rt = a
            gm[S].append(r)
            cells.append(f"<td title='{n} machines, {same} with identical bytes, round trips {'ok' if rt else 'FAILED'}'>{r:.2f}"
                         + (dd(r, q) if q else "") + f"<br><span class=note>{same}/{n} same{'' if rt else ', RT FAIL'}</span></td>")
        refc = []
        for k, _ in REFS:
            v = refs.get(s, {}).get(k)
            refc.append(f"<td>{v:.2f}</td>" if v else "<td class=note>-</td>")
            if v and q:
                gref[k].append(v)
        if q:
            gq.append(s)
        rows.append(f"<tr><td>{SET_NAME[s]}</td>{''.join(cells)}{''.join(refc)}</tr>")
    sets_q = [s for s in SETS if s in gq]
    mean = []
    for S in SS:
        v = [agree(b, s, S)[0] for s in sets_q if agree(b, s, S)]
        mean.append(f"<td>{gmean(v):.2f}*</td>" if v and len(v) == len(sets_q) else "<td class=note>-</td>")
    mean += [f"<td>{gmean(gref[k]):.2f}*</td>" if gref[k] else "<td class=note>-</td>" for k, _ in REFS]
    rows.append(f"<tr class=mean><td>geometric mean*</td>{''.join(mean)}</tr>")
    return ("<div class=wide><table id=tab-4><caption><b>Table 4.</b> Compression ratio (input bytes / compressed bytes, higher is better) "
            "of xzip at segment lengths S = 256, 512, 1,024 tokens on the 10 KB cuts of each dataset (each file coded alone; files: "
            "Loghub 4, SWE-chat 2, PairLogs 2, enwik8 8). The ratio is the same on every machine because the bytes are: under each "
            "value, how many machines produced byte-identical files out of how many ran it (hover for details). In parentheses: the "
            "change against ilogs with the fp32 Qwen3-0.6B and the whole 10 KB file as one segment (report 01 Table 5, the reference; "
            "blue higher, red lower). The other columns are report 01's classical compressors on the same files. *Geometric mean over "
            "the three sets with a Qwen3-0.6B reference (enwik8 has none).</caption>"
            "<tr><th>dataset</th>" + "".join(f"<th>xzip S = {S}</th>" for S in SS)
            + "".join(f"<th>{E(n)}</th>" for _, n in REFS) + "</tr>" + "".join(rows) + "</table></div>")


def tab_time(b):
    rows = []
    for S in SS:
        rows.append(f"<tr class=sep><td colspan={1 + 2 * len(SETS)}>S = {S} tokens</td></tr>")
        for d, name in DEVS:
            c = []
            for s in SETS:
                r = row(b, d, s, S)
                c.append(f"<td title='{r['tokens']:,} tokens; unzip {r['tokens'] / r['unzip_s']:.0f} tokens/s'>{tm(r['zip_s'])}</td><td>{tm(r['unzip_s'])}</td>"
                         if r else "<td class=note>-</td><td class=note>-</td>")
            rows.append(f"<tr><td>{name}</td>{''.join(c)}</tr>")
    return ("<div class=wide><table id=tab-6><caption><b>Table 6.</b> Zip and unzip wall time in seconds per dataset (all files of "
            "the 10 KB cut together: their segments share the batches, at most 64 segments per batch), one run, model load "
            "excluded, tokenization included. Machines: Linux CPU = 16 cores (Loghub S = 256, 512) or 64 cores (the rest)of an Intel Xeon Platinum 8468V (slurm, no GPU), "
            "Linux H100 = 1 H100 80GB, Mac = Apple M5 Max (18 cores, 48 GB), CPU or MPS. Unzip decodes the segments of a batch in "
            "lockstep, so its time is about S model steps per batch. Hover a zip cell for tokens and unzip tokens/s.</caption>"
            "<tr><th rowspan=2>machine</th>" + "".join(f"<th colspan=2>{SET_NAME[s]}</th>" for s in SETS) + "</tr><tr>"
            + "<th>zip</th><th>unzip</th>" * len(SETS) + "</tr>" + "".join(rows) + "</table></div>")


def tab_cross(b):
    head = "".join(f"<th>{n}</th>" for _, n in DEVS)
    rows = []
    for d, name in DEVS:
        cells = []
        for src, _ in DEVS:
            if src == d:
                own = [row(b, d, s, S) for s in SETS for S in SS]
                own = [r for r in own if r]
                cells.append(f"<td>{'own: ' + ('ok' if all(r['roundtrip'] for r in own) else 'FAIL') + f' ({len(own)})' if own else '-'}</td>")
                continue
            ent = {k: v for k, v in b[d]["cross"].items() if k.startswith(src + "/")}
            if not ent:
                cells.append("<td class=note>-</td>")
                continue
            same = sum(v["identical_to_ours"] for v in ent.values())
            dec = [v for v in ent.values() if v["decoded_here"]]
            bad = sum(v["roundtrip"] is False for v in dec)
            txt = f"{same}/{len(ent)} same bytes" + (f", {len(dec) - bad}/{len(dec)} decoded ok" if dec else "")
            cells.append(f"<td>{txt}{' <b class=neg>FAIL</b>' if bad else ''}</td>")
        rows.append(f"<tr><td>{name}</td>{''.join(cells)}</tr>")
    return ("<table id=tab-5><caption><b>Table 5.</b> Cross-machine decoding (<code>bench_xplat.py cross</code>). Rows decode, columns "
            "encoded; each cell counts (dataset, S) pairs. \"same bytes\" = the encoder's files equal the decoder's own, so the decoder's "
            "own round trip (diagonal: number of pairs and their round-trip result) already decodes them; pairs whose bytes differ "
            "are decoded and compared with the input.</caption><tr><th>decoder \\ encoder</th>" + head + "</tr>"
            + "".join(rows) + "</table>")


def tab_t8k(rt):
    rows = []
    for r in rt["rows"]:
        bef = r.get("unzip_before_s", {})
        cells = []
        for S in ("512", "1024"):
            u = r["unzip_s"][S]
            cells.append(f"<td>{r['zip_s'][S]:.1f}</td><td>{u:.1f}" + (dd(u, bef[S], "{:+.0f}", lower_better=True) if S in bef else "") + "</td>")
        rows.append(f"<tr><td>{E(r['device'])}</td><td class=note>{E(r['where'])}</td>{''.join(cells)}</tr>")
    return ("<table id=tab-7><caption><b>Table 7.</b> One 8,000-byte PairLogs file (<code>xplat/results/t8k.txt</code>, 2,421 tokens) "
            f"zipped and unzipped on each machine, seconds, one run, model load excluded. Ratio {rt['ratio']['512']:.3f} at S = 512 and "
            f"{rt['ratio']['1024']:.3f} at S = 1,024, with the same sha256 on all four ({rt['sha256']['512'][:8]}..., "
            f"{rt['sha256']['1024'][:8]}...). In parentheses: the change in unzip time against the run before the speedup of "
            "<a href=#fig-1>Fig. 1</a> (blue = faster).</caption>"
            "<tr><th rowspan=2>machine</th><th rowspan=2>where</th><th colspan=2>S = 512</th><th colspan=2>S = 1,024</th></tr>"
            "<tr><th>zip</th><th>unzip</th><th>zip</th><th>unzip</th></tr>" + "".join(rows) + "</table>")


def fig_b64(sp):
    """Horizontal bars: MPS unzip step at batch 64 after each change (hover = numbers)."""
    h = sp["steps"]
    W, L, R, bh, gap = 860, 480, 90, 14, 8
    H = 16 + len(h) * (bh + gap) + sum(bh - 4 for x in h if "cpu_ms" in x) + 26
    mx = max(max(x["mps_ms"], x.get("cpu_ms", 0)) for x in h)
    X = lambda v: L + v / mx * (W - L - R)
    o = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="MPS unzip step at batch 64 per change" '
         f'style="max-width:{W}px;font:12px system-ui,sans-serif">']
    for t in range(0, int(mx) + 1, 200):
        o.append(f'<line x1="{X(t):.1f}" y1="10" x2="{X(t):.1f}" y2="{H - 22}" stroke="var(--track)"/>'
                 f'<text x="{X(t):.1f}" y="{H - 8}" text-anchor="middle" fill="var(--text-3)">{t} ms</text>')
    y = 14
    for i, x in enumerate(h):
        tip = (f'{x["change"]} ({x["commit"]}): {x["mps_ms"]} ms per step at batch 64, {64000 / x["mps_ms"]:.0f} tokens/s'
               + (f'; batch 128: {x["mps_b128_ms"]} ms, {128000 / x["mps_b128_ms"]:.0f} tokens/s' if "mps_b128_ms" in x else ""))
        o.append(f'<g><title>{E(tip)}</title><text x="{L - 8}" y="{y + bh - 3}" text-anchor="end" fill="var(--text-1)">'
                 f'{i + 1}. {E(x["change"])}</text><rect x="{L}" y="{y}" width="{X(x["mps_ms"]) - L:.1f}" height="{bh}" '
                 f'fill="var(--bar)" rx="2"/><text x="{X(x["mps_ms"]) + 4:.1f}" y="{y + bh - 3}" fill="var(--text-2)">'
                 f'{x["mps_ms"]:.0f}</text></g>')
        y += bh
        if "cpu_ms" in x:
            tip = f'{x["change"]} ({x["commit"]}): Mac CPU {x["cpu_ms"]} ms per step at batch 64, {64000 / x["cpu_ms"]:.0f} tokens/s'
            o.append(f'<g><title>{E(tip)}</title><rect x="{L}" y="{y}" width="{X(x["cpu_ms"]) - L:.1f}" height="{bh - 4}" '
                     f'fill="var(--text-3)" rx="2"/><text x="{X(x["cpu_ms"]) + 4:.1f}" y="{y + bh - 5}" fill="var(--text-2)">'
                     f'{x["cpu_ms"]:.0f} (CPU)</text></g>')
            y += bh - 4
        y += gap
    o.append("</svg>")
    return "".join(o)


def _payload(path):
    """The coded streams of a container (everything after the header) in format v1 or v2, or None."""
    try:
        blob = open(path, "rb").read()
    except OSError:
        return None
    i = 12 + (4 if blob[:4] == b"ILX2" else 0)
    for _ in range(3 if blob[:4] == b"ILX2" else 2):
        while blob[i] & 0x80:
            i += 1
        i += 1
    return blob[i + (8 if blob[:4] == b"ILX2" else 0):]


def same_payload(b, d1, d2, s, S):
    """True if the two runs' containers code the same streams (byte-identical apart from the format v2 header)."""
    r = row(b, d2, s, S)
    fs = [f["file"] for f in (r or {}).get("files", [])]
    ps = [(_payload(os.path.join(BENCH, d1, "ilx", s, f"S{S}", f + ".ilx")),
           _payload(os.path.join(BENCH, d2, "ilx", s, f"S{S}", f + ".ilx"))) for f in fs]
    return bool(ps) and all(x is not None and x == y for x, y in ps)


def tab_latest(b):
    """Times of each machine's newest rerun (Sec. 3.4) against its first run."""
    rows, n_same, n, n_v2 = [], 0, 0, 0
    devs = [(d, name) for d, name in DEVS if latest(b, d)]
    if not devs:
        return ""
    for S in SS:
        rows.append(f"<tr class=sep><td colspan={1 + 2 * len(SETS)}>S = {S} tokens</td></tr>")
        for d, name in devs:
            c = []
            for s in SETS:
                r, r1 = row(b, latest(b, d), s, S), row(b, d, s, S)
                if not r:
                    c.append("<td class=note>-</td><td class=note>-</td>")
                    continue
                n += r1 is not None
                same = r1 is not None and r1["sha256"] == r["sha256"]
                v2 = not same and r1 is not None and same_payload(b, d, latest(b, d), s, S)
                n_v2 += v2
                n_same += same or v2
                c.append(f"<td>{tm(r['zip_s'])}{dd(r['zip_s'], r1['zip_s'], '{:+.0f}', True) if r1 else ''}</td>"
                         f"<td title='{r['tokens'] / r['unzip_s']:.0f} tokens/s; bytes {'identical to' if same else 'DIFFERENT from'} the first run'>"
                         f"{tm(r['unzip_s'])}{dd(r['unzip_s'], r1['unzip_s'], '{:+.0f}', True) if r1 else ''}"
                         f"{'' if same or v2 or r1 is None else ' <b class=neg>bytes differ</b>'}</td>")
            env = next((r.get("env", {}) for s in SETS for S in SS if (r := row(b, latest(b, d), s, S))), {})
            rows.append(f"<tr><td>{name} <span class=note>{latest(b, d).rsplit('_', 1)[-1]}{', ' + E(str(env['commit'])) if env.get('commit') else ''}</span></td>{''.join(c)}</tr>")
    return ("<div class=wide><table id=tab-8><caption><b>Table 8.</b> Zip and unzip wall time in seconds after the speed changes of "
            "<a href=#fig-2>Fig. 2</a> (fused integer kernels on MPS and CPU, half-precision matmuls on MPS, vectorized decoder, unzip batch up to 512 segments from v9 on, 128 before), "
            "newest rerun per machine (tag and commit next to the name), same protocol as <a href=#tab-6>Table 6</a>. In parentheses: the "
            "change against the first run on the same machine "
            f"(blue = faster). The coded streams are identical to the first run's in {n_same} of {n} runs"
            + (f" ({n_v2} of them in format v2, whose header is 14 bytes longer: the bytes after the header are the same)" if n_v2 else "")
            + ". Hover an unzip cell for "
            "tokens/s.</caption><tr><th rowspan=2>machine</th>" + "".join(f"<th colspan=2>{SET_NAME[s]}</th>" for s in SETS)
            + "</tr><tr>" + "<th>zip</th><th>unzip</th>" * len(SETS) + "</tr>" + "".join(rows) + "</table></div>")


def cost_html(costs, b):
    h100 = sum(c["elapsed_s"] * c.get("gpus", 0) / 8 / 3600 for c in costs)
    cpu = sum(c["elapsed_s"] * c.get("cpus", 0) / 3600 for c in costs if not c.get("gpus"))
    li = "".join(f"<li>{E(c['what'])}: slurm {c['job']} on {E(c['node'])}, {c['elapsed_s'] / 60:.1f} min, "
                 f"{c.get('gpus', 0)} GPU{'s' if c.get('gpus', 0) != 1 else ''}, {c.get('cpus', 0)} CPU cores</li>" for c in costs)
    mac = sum(r["zip_s"] + r["unzip_s"] for d in ("mac_cpu", "mac_mps") for s in SETS for S in SS if (r := row(b, d, s, S)))
    return (f"<details class=more><summary>Computational cost</summary><ul>{li}"
            f"<li>Total: {h100:.3f} H100 node-hours (GPU jobs, 1 of 8 GPUs counted as 1/8 node) and {cpu:.1f} CPU core-hours for "
            f"CPU-only jobs. Mac runs (local, not counted above): {mac / 60:.0f} min of zip and unzip in the benchmark.</li>"
            "<li>Throughput after the changes of <a href=#sec-3-4>Sec. 3.4</a>: about 4,800 tokens/s on the Mac GPU at batch 64 and 7,000 "
            "at batch 128 (a 0.6B model needs about 1.2 GFLOP per token, so about 6 to 8 TFLOP/s of model math); about 430 tokens/s on the "
            "Mac CPU at batch 64.</li>"
            "<li>vLLM is not used: the integer model is plain torch (int64 elementwise ops plus exact fp32 GEMMs), which no serving "
            "engine runs.</li></ul></details>")


# ---------------------------------------------------------------------------------------------- page
IV2 = os.path.join(HERE, "results", "iv2")


def iv2_load():
    """The int-v2 (ilogs-gpu-v12) Mac decoder runs: xplat/results/iv2/*.json (missing files drop their rows)."""
    def j(*p):
        f = os.path.join(IV2, *p)
        return json.load(open(f)) if os.path.exists(f) else None
    small, large = j("v12_blobs", "index.json"), j("large", "v12_large_index.json")
    runs = [  # (set, label, file)
        ("small", "CPU (torch integer path), HDFS 10 KB only", "unzip_mac_cpu_hdfs.json"),
        ("small", "GPU lockstep, fp32 GEMMs, torch head", "unzip_mac_v1.json"),
        ("small", "GPU lockstep, fp16 GEMMs, fused head + CDF + search", "unzip_mac_v2.json"),
        ("small", "GPU slots, no drafts", "unzip_mac_rows_spec0.json"),
        ("small", "GPU slots, 3 drafts", "unzip_mac_rows_spec3.json"),
        ("small", "GPU slots, 3 drafts, real drafts only", "unzip_mac_rows_spec3_real.json"),
        ("small", "GPU slots, up to 3 drafts, adaptive (128 slots)", "unzip_mac_rows_spec3_adapt.json"),
        ("large", "GPU slots, no drafts (128 slots)", "large/unzip_mac_s0_b128.json"),
        ("large", "GPU slots, no drafts (256 slots)", "large/unzip_mac_s0_b256.json"),
        ("large", "GPU slots, up to 3 drafts, adaptive (128 slots)", "large/unzip_mac_s3adapt_b128.json"),
    ]
    rows = [(st, lab, j(f)) for st, lab, f in runs]
    return dict(small=small, large=large, rows=[r for r in rows if r[2]], speed=j("metal_speed_v1.json"))


def tab_iv2(v):
    """Table 9: v12 files from the H100 decoded on the Mac, tokens / s per decoder mode."""
    sets = {"small": v["small"], "large": v["large"]}
    desc = {"small": "Small set: 10 files of 10 and 100 KB",
            "large": "Large set: 10 whole files, 1.43 MB"}
    tr = []
    for st, idx in sets.items():
        if not idx:
            continue
        toks = next((r[2]["summary"]["coded_tokens"] for r in v["rows"] if r[0] == st and r[2]["summary"].get("files", 0) > 1), None)
        h100 = toks / idx["unzip_s"] if toks else None
        rb = sum(f["raw_bytes"] for f in idx["files"]); bb = sum(f["blob_bytes"] for f in idx["files"])
        tr.append(f"<tr class=sep><td colspan=6 style='white-space:normal'><b>{desc[st]}</b>: ratio {rb / bb:.2f}, "
                  f"{toks or 0:,} coded tokens</td></tr>")
        tr.append(f"<tr class=ref><td>H100 (CUDA, ilogs-gpu-v12, one job: zip {idx['zip_s']:.1f} s)</td><td>{idx['unzip_s']:.1f}</td>"
                  f"<td>{h100:,.0f}</td><td></td><td></td><td></td></tr>" if h100 else "")
        for s2, lab, r in v["rows"]:
            if s2 != st:
                continue
            sm = r["summary"]; bt = sm["batches"][0]
            ok = all(f["ok"] for f in r["files"]) if isinstance(r["files"], list) else True
            rows = bt.get("rows"); steps = bt.get("steps")
            per_row = f"{bt['tokens'] / rows:.2f}" if rows and "spec" in bt else ""
            tr.append(f"<tr><td>{lab}</td><td>{sm['s']:.1f}</td><td>{sm['tokens_per_s']:,.0f}</td><td>{steps:,}</td>"
                      f"<td>{per_row}</td><td>{ok_mark(ok, sm.get('files'))}</td></tr>")
    return ("<div class=wide><table id=tab-9><caption><b>Table 9.</b> Unzip of ilogs-gpu-v12 files made on the H100, on the Mac "
            "(M-series GPU, Metal, torch 2.15) by <code>xplat/iv2_unzip.py</code>: wall time of the decode loop in seconds (model "
            "load and the self-check excluded, one run each), coded tokens per second, decode steps, and tokens per verified row "
            "(drafting only). Shaded: the H100 unzip of the same files in the job that made them (one process, startup included). "
            "<i>Lockstep</i>: all segments advance together; <i>slots</i>: each segment has a cache slot, refilled as segments end "
            "(64 slots unless stated); <i>drafts</i>: n-gram drafts verified per step as ilogs v13 does. Exact: every file's "
            "bytes equal the original (sha256); all files also round-trip on the H100. Small set: HDFS, Apache, PairLogs (Cursor), "
            "SWE-chat (Codex) and enwik8_0 cut to 10 and 100 KB; large set: enwik8_1 to 7, Linux, OpenSSH and HDFS (Loghub 2k), whole "
            "(<code>xplat/iv2_make_v12.py</code>, minified as the v12 bench does).</caption>"
            "<thead><tr><th>Decoder</th><th>s</th><th>tokens/s</th><th>steps</th><th>tok/row</th><th>exact</th></tr></thead><tbody>"
            + "".join(tr) + "</tbody></table></div>")


def ok_mark(ok, n):
    return f"{n} of {n}" if ok else "<b class=neg>no</b>"


def tab_iv2_speed(v):
    """Table 10: one Metal decode step against batch size."""
    sp = v["speed"]
    if not sp:
        return ""
    res = sp["res"]
    Bs = sorted({int(k.split("_B")[1]) for k in res})
    tr = []
    for B in Bs:
        a, h = res.get(f"fp32_B{B}"), res.get(f"fp16_B{B}")
        d = (h["tok_s"] / a["tok_s"] - 1) * 100 if a and h else None
        tr.append(f"<tr><td>{B}</td><td>{a['ms']:.1f}</td><td>{a['tok_s']:,.0f}</td><td>{h['ms']:.1f}</td>"
                  f"<td>{h['tok_s']:,.0f} " + (f"<span class='dd {'pos' if d > 0 else 'neg'}'>({d:+.0f}%)</span>" if d is not None else "")
                  + "</td></tr>")
    return (f"<table id=tab-10><caption><b>Table 10.</b> One Metal decode step of the int-v2 model on the Mac GPU "
            f"(<code>xplat/probes/iv2_metal_speed.py</code>): B rows at position {sp['P']:,} (all 20 layers, the head and the fused "
            f"CDF + search kernel), median of {sp['N']} steps, with the int8 GEMMs run in fp32 or in fp16 (both exact: products of int8 "
            f"summed over at most 1,024 terms). In parentheses: tokens / s of fp16 against fp32.</caption>"
            "<thead><tr><th>B</th><th>fp32 ms</th><th>fp32 tok/s</th><th>fp16 ms</th><th>fp16 tok/s</th></tr></thead><tbody>"
            + "".join(tr) + "</tbody></table>")


def _maczip_rows():
    f = os.path.join(HERE, "results", "mac_zip_h100eval.json")
    return json.load(open(f))["rows"] if os.path.exists(f) else []


def maczip_summary():
    rows = _maczip_rows()
    if not rows:
        return ""
    same = [r for r in rows if r["gains"] in ("none", "h100")]
    ok = sum(r["zip_identical"] for r in same)
    nat = [r for r in same if r["gains"] == "none"]
    slow = sorted(r["zip_s_mac"] / r["zip_s_h100"] for r in nat) if nat else []
    return (f"Zipping on the Mac too (<a href=#sec-7-7>Sec. 7.7</a>): {ok} of {len(same)} Mac zips are byte-identical to the H100's "
            f"archives" + (f", including all {len(nat)} of ilogs-gpu-v19 (no float stage left) at {slow[0]:.0f} to {slow[-1]:.0f} times the "
                           f"H100's zip time" if nat else "") + ". ")


def maczip_html():
    rows = _maczip_rows()
    if not rows:
        return ""
    def dd(x, ref):
        d = x / ref
        return f"{x:,.0f} <span class=\"dd {'neg' if d > 1 else 'pos'}\">({d:.1f}&times;)</span>"
    tr = "".join(
        f"<tr><td>{r['version'].replace('ilogs-gpu-', '').replace('-short-window-model', '')}</td><td>{r['set'].replace('rate_', '').replace('_64', '')}</td>"
        f"<td>{r['segment'] // 1024}K</td><td>{r['gains']}</td><td>{'yes' if r['zip_identical'] else 'no' + (' @' + str(r['first_diff_offset']) if r.get('first_diff_offset') is not None else '')}</td>"
        f"<td>{r['ratio_mac']:.3f}</td><td>{r['zip_s_h100']:.0f}</td><td>{dd(r['zip_s_mac'], r['zip_s_h100'])}</td>"
        f"<td>{r['gains_s_h100'] if r['gains_s_h100'] is not None else '&ndash;'}</td><td>{r['gains_s_mac'] if r['gains_s_mac'] is not None else '&ndash;'}</td>"
        f"<td>{r['zip_gpu_s_mac']:.0f}</td><td>{r['tokens_per_s_mac']:,.0f}</td><td>{r['prep_s_mac']:.1f}</td><td>{r['model_load_s']:.1f}</td>"
        f"<td>{r['zip_h_per_gb_mac']:.2f}</td><td>{'yes' if r['mac_decode_exact'] else '&ndash;' if r['mac_decode_exact'] is None else 'NO'}</td></tr>"
        for r in rows)
    same = [r for r in rows if r["gains"] in ("none", "h100")]
    tf = [r for r in rows if r["gains"] == "mac"]
    tune_txt = "is in progress."
    if tf:
        t = tf[0]
        tune_txt = (f"tunes the gains on the Mac: on the version's 16 MB sample (8K PairLogs) training takes {t['tune_s_mac']:.0f} s "
                    f"and the held-out guard {t['guard_s_mac']:.0f} s ({t['gains_s_mac']:.0f} s in all, against {t['gains_s_h100']:.0f} s on "
                    f"the H100, {t['gains_s_mac'] / t['gains_s_h100']:.1f} times), the held-out segments cost {-t['heldout_gain_pct_mac']:.2f}% "
                    f"fewer bits with the tuned gains, and the archive (ratio {t['ratio_mac']:.4f} against the H100's {t['ratio_h100']:.4f}) "
                    f"decodes exactly on the Mac. Its bytes differ from the H100's, as expected of float training on other hardware: "
                    f"the gains are data in the archive header, so any decoder reads them as written.")
    return f"""<h3 id=sec-7-7>7.7 Zipping on the Mac</h3>
<p><code>xplat/mac_zip.py</code> runs main's own zip (<code>ilogs/gb_archive.py compress_archive</code>, from the same code snapshot
as the H100 run) on the M5 Max. Every CPU stage is main's code unchanged: hoist, typed fields, the Rust tokenizer, the global copy
parse, token pairs, the vocabulary record, LZMA, the zip-time copy-hint DP (numba 0.68.1, as on Linux) and the native range coder,
built on the Mac from the snapshot's C sources. Only the model pass changes: main's <code>EngineCoder._zip_bounds</code> (CUDA)
becomes a teacher-forced pass on the Metal rows engine, which feeds up to 4 known positions of each of 384 segments per step and
reads each known token's interval from <code>head_cdf</code> (<code>mac_gains.teacher_bounds</code>); main's
<code>compress_tokens_many</code>, <code>_mk_cuts</code> and <code>_zip_bounds_mk</code> are used as they are. The one float stage
of a zip is the per-archive gain tuning (v16 to v18.13). Two H100 zips of v18.11 8K PairLogs that read their gain deltas from the
archive (<code>iv2_make_gb.py --gains-from</code>) are byte-identical to each other and to the tuned run, so the H100 reference is
stable; the Mac's v18.11 zips take the same deltas, and v19 has no gains at all. {sum(r['zip_identical'] for r in same)} of
{len(same)} Mac zips are byte-identical to the H100 archive (<a href=#tab-27>Table 27</a>). A port of the gain tuner to MPS
(<code>xplat/mac_gains.py</code>: SDPA in place of FlashAttention 4, with the same window rule and per-KV-head windows, plain-torch
cross entropy, the held-out guard on the Metal integer model) {tune_txt}</p>
<div class=wide><table id=tab-27><caption><b>Table 27.</b> Zip on the Mac (Apple M5 Max, 48 GB; Metal rows engine, 384 slots
&times; 4 rows) against the H100 zip of the same version, set and segment (one H100, <code>xplat/scripts/iv3_h100eval.sbatch</code>).
gains: <i>none</i> = the version has no per-archive gains; <i>h100</i> = the H100 archive's gain deltas (the tuner skipped on the Mac;
its H100 time is the gains column). Identical: the whole archive equals the H100's byte for byte. Times in seconds, one run each,
excluding the model load (own column) and reading the inputs, as the H100's zip time; parentheses: Mac time / H100 time (red: slower).
Coding = the model passes (with copy hints: pass 1 over every token, then passes 2 and 3 over the changed segments); tokens/s = coded
rows / coding time; prep = hoist, fields, tokenize and parse. Zip h/GB = Mac zip time per GB of input. Mac decode: this archive unzipped
exactly on the Mac (the H100's own archives of these rows all are, <a href=#sec-7-6>Sec. 7.6</a>).</caption>
<tr><th>version</th><th>set</th><th>seg.</th><th>gains</th><th>identical</th><th>ratio</th><th>H100 zip s</th><th>Mac zip s</th>
<th>H100 gains s</th><th>Mac gains s</th><th>Mac coding s</th><th>Mac tokens/s</th><th>Mac prep s</th><th>load s</th><th>zip h/GB</th>
<th>Mac decode</th></tr>{tr}</table></div>
<details class=more><summary>Table 27 notes</summary><p>The Mac's prep stages (2.8 s for 67 MB of PairLogs) are faster than the H100
node's (9.7 s): one M5 Max core against one shared node core. The coding pass runs at 20K to 23K rows per second, against the
Mac decoder's 15K tokens per second (no rejected drafts when every token is known). With copy hints (v19) passes 2 and 3 code only
0.3M to 0.4M rows each, which leaves the Mac GPU half empty (20 to 27 s per round); no speed tuning was done (measurement only).
H100 references: v18.11 jobs 2677861-64, the fixed-gains pair 2677894-95, v19 jobs 2678014-17; Mac runs t141, t143, t144
(<code>~/ilogs-xplat/intv3</code>). Mac-tuned rows: <i>mac (1 MB sample)</i> is a smoke run whose held-out guard was
scored before a fix (a marker's empty interval made the sum NaN; commit 8ff36ff), so its guard kept the gains unchecked; the
<i>mac</i> row is the version's full 16 MB sample with the fixed guard (t147, t148).</p></details>"""


def h100eval_summary():
    """Summary sentence from results/mac_per_gb_h100eval.json: the Pareto versions' Mac decodes of the H100's 64 MB evaluation sets
    (report 01 Fig. 2b reads the same file; Mac time weighted 3/4 PairLogs + 1/4 enwik8 as there)."""
    f = os.path.join(HERE, "results", "mac_per_gb_h100eval.json")
    if not os.path.exists(f):
        return ""
    runs = json.load(open(f))["runs"]
    by = {}
    for r in runs:
        by.setdefault(r["version"], {})[r["set_id"]] = r
    full = {v: d for v, d in by.items() if {"rate_pairlogs_64", "rate_enwik8_64"} <= set(d)}
    ok = [v for v, d in full.items() if all(x["exact"] for x in d.values())]
    old = [v for v, d in full.items() if v not in ok and all(x["exact"] or x.get("exact_but_old_tokenizer") for x in d.values())]
    last = list(full)[-1]
    d = full[last]
    h = 0.75 * d["rate_pairlogs_64"]["hours_per_gb"] + 0.25 * d["rate_enwik8_64"]["hours_per_gb"]
    return (f"On the H100's own 64 MB evaluation sets (PairLogs and enwik8, whole files), the H100 archives of {len(ok)} versions decode "
            f"exactly on the Mac GPU, up to {last.split(' (')[0]} (token pairs, typed-field side streams, per-KV-head windows and zip-time copy hints), which "
            f"the Mac unzips at {h:.1f} h per GB (3/4 PairLogs + 1/4 enwik8; <a href=#sec-7-6>Sec. 7.6</a>). "
            f"One PairLogs file first decoded to a wrong text without an error, because the Mac's tokenizer file lacked Qwen3's "
            f"&lt;think&gt; tokens; the decoder now refuses such a tokenizer"
            + (f" ({len(old)} older versions were run only before this fix and are exact on every other file)" if old else "") + ". ")


def iv2_summary(v):
    l = [r[2]["summary"]["tokens_per_s"] for r in v["rows"] if r[0] == "large"]
    if not l or not v["large"]:
        return ""
    toks = v["rows"][[r[0] for r in v["rows"]].index("large")][2]["summary"]["coded_tokens"]
    return (f"Files zipped on the H100 by ilogs-gpu-v12 (integer model int-v2) unzip exactly on the Mac GPU at up to {max(l):,.0f} "
            f"tokens/s on 1.43 MB of text, against {toks / v['large']['unzip_s']:,.0f} on the H100, with a load-time self-check "
            f"costing about 0.25% (<a href=#sec-6>Sec. 6</a>). "
            f"The v14 integer model int-v3 is exact on every Mac path, and its probe files from the H100 decode exactly at up to "
            f"1,662 tokens/s; split-K attention makes a 128K-position step 8.6 times faster at batch 1 (<a href=#sec-7>Sec. 7</a>). ")


def iv2_html(v):
    if not v["rows"]:
        return ""
    get = lambda f: next((r[2]["summary"] for r in v["rows"] if r[1] == f), None)  # noqa: E731
    best_s = max((r[2]["summary"]["tokens_per_s"] for r in v["rows"] if r[0] == "small"), default=0)
    best_l = max((r[2]["summary"]["tokens_per_s"] for r in v["rows"] if r[0] == "large"), default=0)
    sc = [r[2]["summary"]["selfcheck_pct"] for r in v["rows"] if r[2]["summary"].get("selfcheck_pct") and r[2]["summary"].get("path") == "metal"]
    scs = [r[2]["summary"]["selfcheck_s"] for r in v["rows"] if r[2]["summary"].get("selfcheck_pct") and r[2]["summary"].get("path") == "metal"]
    cpu = next((r[2]["summary"] for r in v["rows"] if r[2]["summary"].get("path") == "torch" and r[2].get("device") == "cpu"), None)
    cpu_txt = (f" On the CPU path the self-check takes {cpu['selfcheck_s']:.0f} s, {cpu['selfcheck_pct']:.1f}% of the one-file "
               f"decode in <a href=#tab-9>Table 9</a>." if cpu else "")
    return f"""
<h2 id=sec-6>6. Addendum: ilogs-gpu-v12 files on the Mac (int-v2)</h2>
<p>ilogs-gpu-v12 (report 01b) codes with an integer model of its own, int-v2 (<code>ilogs/finetune/intv2_ref.py</code>: int8
weights and activations, integer attention and CDF, windowed layers), so a file zipped on the H100 can be unzipped anywhere that
reproduces the integers. <code>xplat/iv2.py</code> runs int-v2 in torch on any device (exact fp32 GEMMs in K chunks of 1,024,
integer ops elsewhere), and <code>xplat/iv2_metal.py</code> runs a decode step in Metal kernels: int8 GEMMs in fp16 or fp32, fused
norm, q/k gain and RoPE, int8 KV cache with rings for the windowed layers, integer attention, and one kernel per row for the head
requant, CDF and the symbol search. The range coder stays on the CPU (<code>ilogs/native</code> range.c); the GPU searches the
symbol from b<sup>*</sup>, the largest coder value whose scaled position is below the code value, computed on the CPU in float64,
so the GPU needs no float64. All 20 layer hashes, logits and CDF bounds equal the int64 reference on the Mac CPU, MPS and Metal paths
(test vector of 4 rows plus a 1,536-step row through the rings).</p>
<p>Every file in <a href=#tab-9>Table 9</a> decodes to the original bytes on the Mac. The best Mac speed is {best_s:,.0f} tokens/s on
the small set and {best_l:,.0f} on the large one; <a href=#tab-10>Table 10</a> shows why the large set is faster: a step costs
18 ms at B = 1 and 94 ms at B = 256, so throughput follows the number of segments decoding at once (24 and about 68 here, with 8,192-token
segments). Drafting (verify rows, as ilogs v13) does not pay on the Mac with these files: every segment is full length, so the step
count is set by the stream that accepts the fewest drafts (7,947 of 8,192 steps on the large set), while each verify row costs GPU
time.</p>
<p><b>Guards.</b> The decoder cannot detect a device that computes different integers: the search always lands in some interval, and
the range coder's check only catches a disagreement between the GPU search and the CPU arithmetic. So before decoding,
<code>xplat/iv2_selfcheck.py</code> runs 4 rows &times; 40 decode steps of the test vector through the exact path that will decode
(Metal, torch MPS or CPU) and compares the (symbol, lo, hi) hash with the int64 reference; it falls back to the next path on a mismatch
and caches the result per (machine, OS, torch, device, code). On the Metal path it takes {min(scs):.1f} s, {min(sc):.2f}&ndash;{max(sc):.2f}% of the
unzip time in <a href=#tab-9>Table 9</a>.{cpu_txt} A per-file sha256 of the decoded bytes, adopted for the v14 container trailer, costs about
0.001% (3.3 GB/s on the Mac CPU; zlib CRC32 runs at 43 GB/s).</p>
{tab_iv2(v)}
{tab_iv2_speed(v)}
<p>The int-v3 model of v14 is in <a href=#sec-7>Sec. 7</a>. With uncapped global layers and 64K to 128K-token segments a slot
needs about 1 GB of int8 KV at 128K, which bounds the slot count on the Mac.</p>
"""

IV3 = os.path.join(HERE, "results", "iv3")


def iv3_load():
    """int-v3 (v14 probe) results: xplat/results/iv3 (missing files drop their rows)."""
    def j(*p):
        f = os.path.join(IV3, *p)
        return json.load(open(f)) if os.path.exists(f) else None
    sets = {}
    for st in ("small_S8192", "large_S8192", "small_S32768", "large_S32768"):
        runs = []
        for tag, lab in (("b64_s0", "64 slots, no drafts"), ("b128_s0", "128 slots, no drafts"),
                         ("b64_s3", "64 slots, up to 3 drafts, adaptive"), ("b64_s6", "64 slots, up to 6 drafts, adaptive"),
                         ("b64_s0_r2", "64 slots, no drafts, round 2 kernels"), ("b128_s0_r2", "128 slots, no drafts, round 2 kernels"),
                         ("b64_s3_r2", "64 slots, up to 3 drafts, round 2 kernels")):
            r = j("v14p", f"unzip_mac_{st}_{tag}.json")
            if r:
                runs.append((lab, r))
        sets[st] = dict(index=j("v14p", f"index_{st}.json"), runs=runs)
    long = {P: (j(f"rows_speed_v3_P{P}_nosplit.json"), j(f"rows_speed_v3_P{P}_split.json"), j(f"rows_speed_v3_P{P}_r2.json"),
                j(f"rows_speed_v3_P{P}_r2k4.json")) for P in (8192, 32768, 131064)}
    return dict(sets=sets, long=long, v3=j("rows_speed_v3_probe.json"), v2=j("rows_speed_v2_l20h.json"), v3r2=j("rows_speed_v3_probe_r2.json"))


def _pct(a, ref, lower_better=False):
    d = (a / ref - 1) * 100
    good = d < 0 if lower_better else d > 0
    return f"<span class='dd {'pos' if good else 'neg'}'>({d:+.0f}%)</span>"


def tab_v14p(v):
    tr = []
    desc = {"small": "Small set (10 files, 10 and 100 KB)", "large": "Large set (10 whole files, 1.43 MB)"}
    for st, d in v["sets"].items():
        idx = d["index"]
        if not idx or not d["runs"]:
            continue
        kind, S = st.split("_S")
        toks = d["runs"][0][1]["summary"]["coded_tokens"]
        rb = sum(f["raw_bytes"] for f in idx["files"]); bb = sum(f["blob_bytes"] for f in idx["files"])
        h100 = toks / idx["unzip_s"]
        tr.append(f"<tr class=sep><td colspan=6 style='white-space:normal'><b>{desc[kind]}, segments of {int(S):,} tokens</b>: "
                  f"ratio {rb / bb:.2f}, {toks:,} coded tokens</td></tr>")
        tr.append(f"<tr class=ref><td>H100 (ilogs-gpu-v13 coder, int-v3 probe; zip {idx['zip_s']:.1f} s)</td><td>{idx['unzip_s']:.1f}</td>"
                  f"<td>{h100:,.0f}</td><td></td><td></td><td></td></tr>")
        base = d["runs"][0][1]["summary"]["tokens_per_s"]
        for i, (lab, r) in enumerate(d["runs"]):
            sm = r["summary"]; bt = sm["batches"][0]
            ok = all(f["ok"] for f in r["files"])
            dd = "" if i == 0 else " " + _pct(sm["tokens_per_s"], base)
            tr.append(f"<tr><td>Mac GPU, {lab}</td><td>{sm['s']:.1f}</td><td>{sm['tokens_per_s']:,.0f}{dd}</td><td>{bt['steps']:,}</td>"
                      f"<td>{bt['tokens_per_step']:.1f}</td><td>{ok_mark(ok, sm['files'])}</td></tr>")
    return ("<div class=wide><table id=tab-11><caption><b>Table 11.</b> Unzip of v14-probe files (ilogs-gpu-v13's coder with the "
            "provisional int-v3 model <code>ilogs-int-v3-probe</code>, pruned vocabulary p1) made on one H100 "
            "(<code>xplat/scripts/iv3_v14probe.sbatch</code>), on the Mac GPU by <code>xplat/iv2_unzip.py</code> (rows mode, Metal, "
            "one run each, model load and self-check excluded). Columns: seconds, coded tokens / s, decode steps, tokens per step "
            "(segments advancing per step), files whose bytes equal the original. Shaded: the H100 unzip of the same files in the "
            "job that made them (startup included, drafts on). In parentheses: tokens / s against the first Mac row of the "
            "set. Same inputs as <a href=#tab-9>Table 9</a>.</caption>"
            "<thead><tr><th>Decoder</th><th>s</th><th>tokens/s</th><th>steps</th><th>tok/step</th><th>exact</th></tr></thead><tbody>"
            + "".join(tr) + "</tbody></table></div>")


def tab_long(v):
    tr = []
    for P, (a, b, c, k) in v["long"].items():
        if not a or not b:
            continue
        for B in sorted(a["res"], key=int):
            x, y = a["res"][B], b["res"][B]
            z = c and c["res"].get(B); w = k and k["res"].get(B)
            zt = f"{z['ms']:.1f} {_pct(z['ms'], y['ms'], True)}" if z else ""
            wt = f"{w['ms']:.1f} {_pct(w['ms'], z['ms'], True)}" if w and z else ""
            tr.append(f"<tr><td>{P:,}</td><td>{B}</td><td>{x['ms']:.1f}</td><td>{y['ms']:.1f} {_pct(y['ms'], x['ms'], True)}</td>"
                      f"<td>{zt}</td><td>{wt}</td><td>{(w or z or y)['tok_s']:,.0f}</td></tr>")
    if not tr:
        return ""
    return ("<table id=tab-12><caption><b>Table 12.</b> One rows-mode Metal decode step of int-v3 at position P "
            "(<code>xplat/probes/iv_rows_speed.py</code>: B rows in B cache slots, every key position up to P filled, median of 6 "
            "steps, the head and symbol search included), with one threadgroup per (row, KV head) scanning all keys, and with "
            "split-K attention on the global layers (key range cut into blocks of 2,048 above 4,096 keys, at most 64 blocks; "
            "bit-identical); round 2 kernels (split-K also on short key ranges, vectorized P&middot;V, fp16 GEMM inputs written by "
            "the producing kernels); and round 2 with the int-v4 draft K4 keys on the 4 global layers. In parentheses: the change "
            "in step time against the column to the left. Last column: tokens / s of the fastest column measured.</caption>"
            "<thead><tr><th>P</th><th>B</th><th>one group ms</th><th>split-K ms</th><th>round 2 ms</th><th>K4 ms</th>"
            "<th>tok/s</th></tr></thead><tbody>"
            + "".join(tr) + "</tbody></table>")


def tab_v3v2(v):
    a, b = v["v2"], v["v3"]
    if not a or not b:
        return ""
    tr = []
    for B in sorted(a["res"], key=int):
        x, y = a["res"][B], b["res"][B]
        tr.append(f"<tr><td>{B}</td><td>{x['ms']:.1f}</td><td>{y['ms']:.1f} {_pct(y['ms'], x['ms'], True)}</td>"
                  f"<td>{x['tok_s']:,.0f}</td><td>{y['tok_s']:,.0f}</td></tr>")
    return (f"<table id=tab-13><caption><b>Table 13.</b> One rows-mode Metal step of int-v2 (ilogs-int-v2-l20h, vocabulary 151,936, "
            f"int16 head) and int-v3 (probe, vocabulary 110,760, int8 head, static steps, int8 q) at position {a['P']:,}, same "
            f"protocol as <a href=#tab-12>Table 12</a>. In parentheses: int-v3 step time against int-v2.</caption>"
            "<thead><tr><th>B</th><th>v2 ms</th><th>v3 ms</th><th>v2 tok/s</th><th>v3 tok/s</th></tr></thead><tbody>"
            + "".join(tr) + "</tbody></table>")


def v14_load(ver="v14"):
    """ilogs-gpu-v14 (or v14.1: ver v141) containers (H100) and their Mac decodes: xplat/results/iv3/<ver> (missing files drop
    rows). Runs with the suffix _wide used the wide P.V kernels (Sec. 7.2)."""
    d = os.path.join(IV3, ver)
    j = lambda f: json.load(open(os.path.join(d, f))) if os.path.exists(os.path.join(d, f)) else None  # noqa: E731
    out = []
    for st in ("small_S8192", "small_S32768", "large_S8192", "large_S32768"):
        idx = j(f"index_{ver}_{st}.json")
        runs = [(f"{b} slots, {'no drafts' if sp == 0 else f'up to {sp} drafts, adaptive'}{', wide P&middot;V' if w else ''}", r)
                for b, sp in ((64, 0), (128, 0), (64, 3)) for w in ("", "_wide")
                if (r := j(f"mac_{ver}_{st}_b{b}_s{sp}{w}.json"))]
        if idx and runs:
            out.append((st, idx, runs))
    return out


def tab_v14(rows, ver="ilogs-gpu-v14", tid=14, model="the final int-v3 model <code>ilogs-int-v3-l20h-p1</code>",
            script="iv3_v14.sbatch"):
    if not rows:
        return ""
    tr = []
    desc = {"small": "Small set (10 files, 10 and 100 KB)", "large": "Large set (10 whole files, 1.43 MB)"}
    for st, idx, runs in rows:
        kind, S = st.split("_S")
        toks = runs[0][1]["summary"]["coded_tokens"]
        rb = sum(f["coded_bytes"] for f in idx["files"]); bb = sum(f["blob_bytes"] for f in idx["files"])
        h = toks / idx["unzip_s"]
        tr.append(f"<tr class=sep><td colspan=5 style='white-space:normal'><b>{desc[kind]}, segments of {int(S):,} tokens</b>: "
                  f"ratio {rb / bb:.2f}, {toks:,} coded tokens</td></tr>")
        tr.append(f"<tr class=ref><td>H100, {ver} (zip {idx['zip_s']:.1f} s)</td><td>{idx['unzip_s']:.1f}</td><td>{h:,.0f}</td>"
                  f"<td></td><td></td></tr>")
        for lab, r in runs:
            sm = r["summary"]; ok = all(f["ok"] for f in r["files"])
            tr.append(f"<tr><td>Mac GPU, {lab}</td><td>{sm['s']:.1f}</td><td>{sm['tokens_per_s']:,.0f} "
                      f"<span class=dd>({sm['tokens_per_s'] / h:.2f}&times; H100)</span></td>"
                      f"<td>{sm['batches'][0]['tokens_per_step']:.1f}</td><td>{ok_mark(ok, sm['files'])}</td></tr>")
    return (f"<div class=wide><table id=tab-{tid}><caption><b>Table {tid}.</b> Unzip of {ver} files ({model}) "
            f"made on one H100 (<code>xplat/scripts/{script}</code>, 32K = the version's "
            "default build) and decoded on the Mac GPU by <code>xplat/iv2_unzip.py</code> (rows mode, Metal; model load and "
            "self-check excluded). Columns: seconds, coded tokens / s (in parentheses: as a fraction of the H100's), tokens per "
            "step, files whose bytes equal the original. Shaded: the H100 unzip in the job that made the files.</caption>"
            "<thead><tr><th>Decoder</th><th>s</th><th>tokens/s</th><th>tok/step</th><th>exact</th></tr></thead><tbody>"
            + "".join(tr) + "</tbody></table></div>")


def cuts_load():
    d = os.path.join(IV3, "cuts")
    if not os.path.isdir(d):
        return []
    j = lambda f: json.load(open(os.path.join(d, f))) if os.path.exists(os.path.join(d, f)) else None  # noqa: E731
    out = []
    for st in ("small", "m1"):
        for c, lab in (("S32768_uniform", "uniform, S = 32,768"), ("S32768_balanced", "balanced, S = 32,768"),
                       ("S32768_budget32", "32-stream budget, floor 4,096"), ("S8192_uniform", "uniform, S = 8,192")):
            idx = j(f"index_{st}_{c}.json")
            if idx:
                out.append((st, lab, idx, j(f"mac_{st}_{c}_s0.json"), j(f"mac_{st}_{c}_s3.json")))
    return out


def tab_cuts(rows):
    if not rows:
        return ""
    tr = []
    ref = {}
    for st, lab, idx, m0, m3 in rows:
        rb = sum(f["coded_bytes"] for f in idx["files"]); bb = sum(f["blob_bytes"] for f in idx["files"])
        ratio = rb / bb
        if st not in ref:
            ref[st] = (ratio, m0["summary"]["tokens_per_s"] if m0 else None)
            tr.append(f"<tr class=sep><td colspan=7><b>{'Small set (10 files, 10 and 100 KB)' if st == 'small' else '1 MB set (PairLogs OpenCode session and enwik8_0, 1 MB each)'}</b></td></tr>")
        r0, t0 = ref[st]
        isref = lab.startswith("uniform, S = 32")
        dr = (ratio / r0 - 1) * 100
        rt = f"{ratio:.3f}" + ("" if isref else f" <span class='dd {'pos' if dr > 0 else 'neg'}'>({dr:+.1f}%)</span>")
        m0t = "" if not m0 else f"{m0['summary']['tokens_per_s']:,.0f}" + ("" if isref else f" {_pct(m0['summary']['tokens_per_s'], t0)}")
        m3t = "" if not m3 else f"{m3['summary']['tokens_per_s']:,.0f}"
        ok = all(f["ok"] for r in (m0, m3) if r for f in r["files"]) and all(f["gpu_roundtrip"] for f in idx["files"])
        tr.append(f"<tr{' class=ref' if isref else ''}><td>{lab}</td><td>{sum(idx['seg_counts'])}</td><td>{rt}</td>"
                  f"<td>{idx['unzip_s']:.1f}</td><td>{m0t}</td><td>{m3t}</td><td>{'yes' if ok else '<b class=neg>no</b>'}</td></tr>")
    return ("<table id=tab-15><caption><b>Table 15.</b> Segment cut policies with the final int-v3 model (v13's coder; "
            "<code>xplat/iv2_make_v12.py --cuts</code>, job <code>xplat/scripts/iv3_cuts.sbatch</code>, 1 H100): uniform cuts "
            "of S tokens (the coder's own), balanced (each file in ceil(n / S) equal parts) and a stream budget (balanced, then "
            "more parts for the files with the longest parts until 32 segments in the archive or parts below 4,096 tokens). "
            "Columns: segments, compression ratio, H100 unzip seconds, Mac GPU tokens / s with 64 slots without and with up to 3 "
            "adaptive drafts, all round trips exact. Shaded: uniform S = 32,768; in parentheses the change against it.</caption>"
            "<thead><tr><th>Cuts</th><th>segs</th><th>ratio</th><th>H100 s</th><th>Mac tok/s</th><th>+drafts</th><th>exact</th>"
            "</tr></thead><tbody>" + "".join(tr) + "</tbody></table>")


def ab_load(name, flag):
    """Same-run A/B log (results/iv3/ab): {B: (median ms off, median ms on)} over the repeats."""
    f = os.path.join(IV3, "ab", name)
    if not os.path.exists(f):
        return {}
    cur, d = None, {}
    for line in open(f):
        mm = re.match(rf"== {flag}=(\d+)", line)
        if mm:
            cur = int(mm.group(1)) > 0
            continue
        mm = re.match(r"(\d+) \{'ms': ([\d.]+)", line)
        if mm and cur is not None:
            d.setdefault(int(mm.group(1)), ([], []))[int(cur)].append(float(mm.group(2)))
    return {B: (sorted(a)[len(a) // 2], sorted(b)[len(b) // 2]) for B, (a, b) in d.items() if a and b}


def iv3_html(v):
    if not any(d["runs"] for d in v["sets"].values()):
        return ""
    allok = all(all(f["ok"] for f in r["files"]) for d in v["sets"].values() for _, r in d["runs"])
    nfiles = sum(len(d["index"]["files"]) for d in v["sets"].values() if d["index"])
    sc = next((r["summary"]["selfcheck_s"] for d in v["sets"].values() for _, r in d["runs"] if r["summary"].get("selfcheck_pct")), None)
    s32 = v["sets"]["small_S32768"]["runs"]
    rr = lambda st, lab: next((r["summary"]["tokens_per_s"] for l, r in v["sets"][st]["runs"] if l == lab), None)  # noqa: E731
    r2 = [(name, rr(st, a), rr(st, b)) for name, st, a, b in (
        ("small 32K, no drafts", "small_S32768", "64 slots, no drafts", "64 slots, no drafts, round 2 kernels"),
        ("small 32K, up to 3 drafts", "small_S32768", "64 slots, up to 3 drafts, adaptive", "64 slots, up to 3 drafts, round 2 kernels"),
        ("large 8K, 128 slots", "large_S8192", "128 slots, no drafts", "128 slots, no drafts, round 2 kernels"))]
    r2_runs = [r for d in v["sets"].values() for l, r in d["runs"] if "round 2" in l]
    r2_ok = (f"{'All' if all(f['ok'] for r in r2_runs for f in r['files']) else 'Not all'} {sum(len(r['files']) for r in r2_runs)} "
             f"file decodes of the {len(r2_runs)} round 2 runs equal the original bytes")
    r2_txt = "; ".join(f"{n} from {a:,.0f} to {b:,.0f} tokens/s ({(b / a - 1) * 100:+.0f}%)" for n, a, b in r2 if a and b)
    L = v["long"].get(131064)
    k4_txt = ""
    if L and L[2] and L[3]:
        z, w = L[2]["res"], L[3]["res"]
        k4_txt = (f" With the int-v4 draft K4 keys (4-bit keys, one uint8 multiplier per 32 channels and one exponent per key and KV "
                  f"head, on the 4 global layers; <code>ilogs/finetune/intv4_k4_draft.py</code>) the Mac matches the K4 test vector "
                  f"on CPU, MPS and Metal rows mode, and a 128K step at B = 16 drops from {z['16']['ms']:.1f} to {w['16']['ms']:.1f} ms; "
                  f"the V8 reads of P&middot;V are unchanged, so the gain is smaller than the 46% cut in key bytes.")
    old_txt = ""
    cp = os.path.join(IV3, "compat")
    if os.path.exists(os.path.join(cp, "vectors_torch251.json")):
        vv = json.load(open(os.path.join(cp, "vectors_torch251.json")))
        ok = all(all(d.values()) for d in vv["vectors"].values())
        u1 = json.load(open(os.path.join(cp, "unzip_torch251_mps_torchops_apache.json")))
        u2 = json.load(open(os.path.join(cp, "unzip_cpu_apache.json")))
        ex = all(f["ok"] for f in u1["files"] + u2["files"])
        old_txt = (f"<p><b>Old torch and the CPU path.</b> On the Mac with torch 2.5.1, which cannot compile Metal kernels, the int-v2, "
                   f"int-v3 and K4 test vectors {'all match' if ok else '<b>do not all match</b>'} on the CPU and on MPS torch ops, and "
                   f"the load-time self-check falls back from Metal as designed. One v14-probe file ({u1['summary']['coded_tokens']:,} "
                   f"tokens) decodes {'exactly' if ex else '<b>wrongly</b>'} on MPS torch ops with torch 2.5.1 "
                   f"({u1['summary']['tokens_per_s']:.1f} tokens/s) and on the CPU path with torch {u2['torch']} "
                   f"({u2['summary']['tokens_per_s']:.1f} tokens/s), so the fallback order is now Metal, CPU, "
                   f"then MPS torch ops.</p>")
    v3r2 = v.get("v3r2")
    r2s_txt = ""
    if v3r2:
        q = v3r2["res"]
        b256 = f", {q['256']['tok_s']:,.0f} tokens/s at B = 256" if "256" in q else ""
        r2s_txt = (f" At position {v3r2['P']:,} a round 2 step takes {q['1']['ms']:.1f} ms at B = 1 and {q['64']['ms']:.1f} ms at "
                   f"B = 64 ({q['64']['tok_s']:,.0f} tokens/s{b256}).")
    spec_txt = ""
    if len(s32) > 1:
        b0, b3 = s32[0][1]["summary"], s32[1][1]["summary"]
        spec_txt = (f" Drafting pays here: adaptive drafts raise the small 32K set from {b0['tokens_per_s']:,.0f} to "
                    f"{b3['tokens_per_s']:,.0f} tokens/s ({b0['batches'][0]['steps']:,} to {b3['batches'][0]['steps']:,} steps), "
                    f"unlike the 8K sets of <a href=#tab-9>Table 9</a> where many segments share each step.")
    return f"""
<h2 id=sec-7>7. Addendum: int-v3 (v14) on the Mac</h2>
<p>ilogs v14 codes with int-v3 (<code>ilogs/finetune/intv3_ref.py</code>): int-v2 with the vocabulary read from the file (110,760
tokens for the pruned vocabulary p1), a tied int8 embedding and LM head with an integer multiplier of at most 63 per row, static
power-of-two steps for the int8 GEMM inputs, int8 q with one shift per query row, and RoPE tables for 131,072 positions.
<code>xplat/iv3.py</code> adds it to the torch path and <code>xplat/iv2_metal.py</code> to the Metal kernels (static norm and
requant sites, int8 q with the row shift SH &minus; e in the attention, the int8 head inside the fused head, CDF and search kernel).
The provisional model <code>ilogs-int-v3-probe</code> equals its test vector (embedding, all 20 layer hashes, logits, CDF bounds)
on the Linux CPU, the Mac CPU, MPS and Metal, including decode steps through the rings and rows mode with drafts and slot refill;
the load-time self-check takes {sc or 0:.2f} s on Metal.</p>
<p>{'All' if allok else '<b>Not all</b>'} {nfiles} probe files made on the H100 decode to the original bytes on the Mac
(<a href=#tab-11>Table 11</a>). With 8K segments the Mac reaches 1,000 to 1,660 tokens/s; with 32K segments the same text has a
quarter as many segments, so fewer rows share each step and the Mac drops to 310 to 630 tokens/s with the round 1 kernels. 32K segments therefore want drafts
or more files per unzip call on the Mac.{spec_txt}</p>
<p><b>Long segments.</b> Global layers see every earlier key, so at 64K to 128K tokens the attention of one (row, KV head) scans
over 100,000 keys. One threadgroup per (row, KV head) left most of the GPU idle at small batch; split-K attention cuts the key range
into blocks, computes block maxima, then P and the partial P&middot;V of each block against the global maximum, and sums the
integer partials, so the result is bit-identical. At 128K a step at B = 1 drops from 164 to 19 ms (<a href=#tab-12>Table 12</a>);
at B = 16 the step reads about 17 GB of int8 K and V and is bound by memory bandwidth (K4 keys, below, cut the key part). int-v3 itself makes a step 11 to 15% cheaper than int-v2
(<a href=#tab-13>Table 13</a>): the smaller vocabulary and the int8 head.</p>
<p><b>Round 2 kernels.</b> Profiling a B = 1 step showed attention on short key ranges leaving most of the GPU idle and the
P&middot;V loop reading one byte at a time. Round 2 splits the key range whenever few threadgroups would run, reads V as 4-byte
vectors with 4 key phases per column quad, and has the norm and requant kernels write the fp16 GEMM inputs directly (80 copy
dispatches less per step). {r2_ok}; {r2_txt} (<a href=#tab-11>Table 11</a>, <a href=#tab-12>Table 12</a>).{r2s_txt}{k4_txt}</p>
{old_txt}
{tab_v14p(v)}
{tab_long(v)}
{tab_v3v2(v)}
{v14_html()}
"""


def v14_html():
    rows, cuts = v14_load(), cuts_load()
    if not rows and not cuts:
        return ""
    h, g = ab_load("head16_ab.log", "HEAD16"), ab_load("gemv8_ab.log", "GEMV_MAX")
    pc = lambda a, b: f"{(b / a - 1) * 100:+.0f}%"  # noqa: E731
    ktxt = ""
    if h and g:
        ktxt = (f"The int-v3 head now multiplies on fp16 tiles over the padded int8 head (one chunk of 1,024 terms, so each sum is "
                f"below 2<sup>24</sup> and exact in fp32) instead of reading a 453 MB fp32 copy each step: step time "
                f"{pc(*h[1])} at B = 1, {pc(*h[16])} at B = 16, {pc(*h[256])} at B = 256 (same-run A/B). An int8 GEMV kernel "
                f"(int32 dot products) for the layer GEMMs and the head gives {pc(*g[1])} at B = 1 but is slower from B = 4 "
                f"({pc(*g[4])}), so it runs only for single rows. Host time in the decode loop is under 2% of a step "
                f"(0.18 ms), so moving the range decoder to the GPU would not pay.")
    alls = all(all(f["ok"] for f in r["files"]) for _, _, runs in rows for _, r in runs)
    return f"""<h3 id=sec-7-1>7.1 ilogs-gpu-v14 and segment cuts</h3>
<p>The final int-v3 model (<code>ilogs-int-v3-l20h-p1</code>) equals its test vector on the Linux CPU, on the Mac CPU and MPS
with torch 2.15 and 2.5.1, through the rings step by step, and in Metal rows mode. {'All' if alls else '<b>Not all</b>'} ilogs-gpu-v14
files made on the H100 decode to the original bytes on the Mac (<a href=#tab-14>Table 14</a>). {ktxt}</p>
<p>Small archives decode slowly on the Mac because few segments are alive late in the decode, not because of throughput: with
32K segments the small set ends with 2 to 4 rows per step. Cutting each file into equal parts instead of S-token pieces plus a
remainder costs almost no bytes and speeds the small set up; a stream budget (more, shorter segments) trades ratio for speed at
about the same rate as a smaller S (<a href=#tab-15>Table 15</a>). ilogs-main adopts balanced cuts for files under about 2S
tokens.</p>
{tab_v14(rows)}
{tab_cuts(cuts)}
{v141_html()}
{pv_html()}
{at64_html()}
{gb_html()}
{v153_html()}
{pergb_html()}
{maczip_html()}
{macunzip_html()}
"""


def macunzip_html():
    f = os.path.join(HERE, "results", "mac_unzip_levers.json")
    if not os.path.exists(f):
        return ""
    d = json.load(open(f))
    lv = d["levers"]
    tr = "".join(f"<tr><td><code>{x['flag']}</code></td><td>{x['what']}</td><td>{x['commit']}</td><td>{x['exact']}</td>"
                 f"<td>{x['pairlogs_s']:.1f}</td><td>{x['pairlogs_tok_s']:,}</td>"
                 f"<td>{ch}</td></tr>"
                 for x, ch in zip(lv, [""] + [f"{100 * (b['pairlogs_s'] / a['pairlogs_s'] - 1):+.1f}%" for a, b in zip(lv, lv[1:])]))
    st, rp = d["sets"], d["replay_ms"]
    keys = [("full", "whole step"), ("layer_gemm", "layer GEMMs"), ("head_matmul", "head GEMM"), ("attn", "attention"),
            ("res_norm", "residual + norm"), ("qkv_post", "qkv post"), ("gu_silu", "gate/up SiLU"), ("head_cdf", "head CDF + search"),
            ("other", "other (host, torch ops, launches)")]
    br = "".join(f"<tr><td>{n}</td><td>{rp['before'][k]:.1f}</td><td>{rp['after'][k]:.1f}</td></tr>" for k, n in keys)
    sr = "".join(f"<tr><td>{k}</td><td>{v['files']}</td><td>{v['before_s']:.0f}</td><td>{v['after_s']:.0f}</td>"
                 f"<td>{v['before_h_gb']:.2f}</td><td>{v['after_h_gb']:.2f}</td></tr>" for k, v in st.items())
    w = d["weighted_h_gb"]
    return f"""<h3 id=sec-7-8>7.8 Faster unzip on the Mac</h3>
<p>Unzip on the Mac is a chain of speculative decode steps (384 slots, up to 3 drafts each, about 21 ms and 450 tokens per step),
where zip scores whole segments in one teacher-forced pass, so unzip pays the per-step costs that zip amortizes. A step replay
(<code>xplat/probes/step_replay.py</code>: one recorded step re-run 20 times with one kernel group skipped at a time) showed that
the elementwise kernels spend much of their time in 64-bit integer math, which Metal emulates. A range audit of the model's
bounds identified the quantities that fit 32 bits. Five levers, each behind an <code>IV_</code> flag (default on) and each checked before
the next (int-v3 test vector on MPS, rows mode under three kernel settings, a full PairLogs decode with every stream exact), cut
the v19.5 8K unzip from {w['before']:.2f} to {w['after']:.2f} h/GB (enwik8 1/4, PairLogs 3/4). The integers each kernel
computes are unchanged, so archives stay bit-exact with the H100 (<a href=#tab-28>Table 28</a>).</p>
<div class=wide><table id=tab-28><caption><b>Table 28.</b> Mac unzip levers, applied in order (v19.5 at 8K, Apple M5 Max, B=384,
spec 3; the H100's v19.5 archives of the 64 MB rate sets). PairLogs s: full decode of the 266 sessions (one run); change: against the
previous row.</caption>
<tr><th>lever</th><th>what</th><th>commit</th><th>exact</th><th>PairLogs s</th><th>tokens/s</th><th>change</th></tr>{tr}</table></div>
<div class=wide><table><caption>Both sets before and after all five levers (h/GB = Mac unzip per GB of input).</caption>
<tr><th>set</th><th>files</th><th>before s</th><th>after s</th><th>before h/GB</th><th>after h/GB</th></tr>{sr}</table></div>
<details class=more><summary>Step breakdown (ms)</summary><p>Step {rp['step']} of the PairLogs decode ({rp['rows']} rows,
{rp['tokens']} tokens), each group's time = full step minus the step with that group skipped; noise about &plusmn;1 to 2 ms.</p>
<table><tr><th>part</th><th>before</th><th>after</th></tr>{br}</table>
<p>The batch does not help: 384 / 512 / 768 / 1,024 slots give 17.1 / 16.5 / 16.8 / 17.0 K tokens/s (5.1 MB of cache per slot).
The MPP lever uses Metal 4's MetalPerformancePrimitives <code>matmul2d</code> (int8 &times; int8 &rarr; int32, exact) and falls
back to the fp16 tile GEMMs where it does not compile. Gates t153 to t160 and t164 (<code>~/ilogs-xplat/intv3</code>).</p></details>"""


def at64_html():
    d = os.path.join(IV3, "at64")
    j = lambda f: json.load(open(os.path.join(d, f))) if os.path.exists(os.path.join(d, f)) else None  # noqa: E731
    idx = j("index_v141_at64_S32768.json")
    runs = [(lab, r) for lab, f in (("no drafts", "mac_at64_b96_s0.json"), ("up to 3 drafts, adaptive", "mac_at64_b96_s3.json"),
                                     ("up to 3 drafts, grouped attention", "mac_at64_b96_s3_group2.json"),
                                     ("grouped, clean rerun", "mac_at64_b96_s3_clean_sp0.json"),
                                     ("grouped + P&middot;V over nonzero-P keys, clean rerun (default)", "mac_at64_b96_s3_clean_sp1.json")) if (r := j(f))]
    if not idx or not runs:
        return ""
    raw = sum(f["coded_bytes"] for f in idx["files"]); bb = sum(f["blob_bytes"] for f in idx["files"])
    r0 = runs[0][1]["summary"]["tokens_per_s"]
    tr = []
    for lab, r in runs:
        sm = r["summary"]; b = sm["batches"][0]; t = b["trace"]
        w = {}
        prev = [0, 0, 0, 0, 0]
        for x in t:
            if x[0] % 8192 == 0:
                w[x[0]] = 1000 * (x[1] - prev[1]) / (x[0] - prev[0]); prev = x
        ok = all(f["ok"] for f in r["files"])
        dd = "" if r is runs[0][1] else f" <span class='dd {'pos' if sm['tokens_per_s'] > r0 else 'neg'}'>({(sm['tokens_per_s'] / r0 - 1) * 100:+.1f}%)</span>"
        tr.append(f"<tr{' class=ref' if r is runs[0][1] else ''}><td>{lab}</td><td>{sm['tokens_per_s']:,.0f}{dd}</td><td>{b['steps']:,}</td>"
                  f"<td>{b['tokens_per_step']:.1f}</td>" + "".join(f"<td>{w[k]:.1f}</td>" if k in w else "<td></td>" for k in (8192, 16384, 24576, 32768))
                  + f"<td>{ok_mark(ok, sm['files'])}</td></tr>")
    t1 = ("<div class=wide><table id=tab-19><caption><b>Table 19.</b> Full-slot Mac decode of a 64 MB AgentTrove archive "
          f"(ilogs-gpu-v14.1, S = 32,768, 64 files of 1 MB, 441 segments, ratio {raw / bb:.2f}; made on one H100 by "
          f"<code>xplat/scripts/iv3_at64.sbatch</code>: zip {idx['zip_s']:.0f} s, unzip {idx['unzip_s']:.0f} s). The Mac decodes 14 "
          f"files = 96 segments = one wave of 96 slots (B = 96 is the most that fits in 48 GB at 32K), "
          f"{runs[0][1]['summary']['coded_tokens']:,} tokens; model load excluded. Columns: tokens / s (change against no drafts), "
          "steps, tokens per step, ms per step averaged over steps 0-8K, 8K-16K, 16K-24K, 24K-32K (step time grows with the "
          "context), files equal to the original. Shaded: reference. The first three rows ran while a leftover decode from an earlier "
          "script shared the Mac (found and stopped on Dec 9, 05:25 ET); the two clean reruns ran back to back in one script on an "
          "idle Mac, and the clean grouped rerun is within 3% of the earlier one.</caption><thead><tr><th>Mac decode</th><th>tok/s</th>"
          "<th>steps</th><th>tok/step</th><th>ms 0-8K</th><th>8-16K</th><th>16-24K</th><th>24-32K</th><th>exact</th></tr></thead><tbody>"
          + "".join(tr) + "</tbody></table></div>")
    ab = [("64 slots &times; 4 rows", 108.1, 88.59), ("96 slots &times; 2 rows", 87.22, 80.72), ("96 slots &times; 1 row", 64.33, 64.64)]
    t2 = ("<div class=wide><table id=tab-20><caption><b>Table 20.</b> Step time at position 32,768 with grouped attention against "
          "per-row attention, same run (<code>IV_GROUP</code>; <code>results/iv3/ab/group_t54.log</code>, <code>group_t55.log</code>), "
          "final int-v3 model, ms.</caption><thead><tr><th>Rows</th><th>per row</th><th>grouped</th></tr></thead><tbody>"
          + "".join(f"<tr><td>{a}</td><td>{x:.1f}</td><td>{y:.1f} <span class='dd {'pos' if y < x else 'neg'}'>({(y / x - 1) * 100:+.0f}%)</span></td></tr>" for a, x, y in ab)
          + "</tbody></table></div>")
    return f"""<h3 id=sec-7-3>7.3 A full archive on the Mac: memory bandwidth and grouped draft rows</h3>
<p>Small test archives leave most slots empty, so the Mac's speed at the target size (archives of 1 GB and more, thousands of
32K segments) was measured on a 64 MB AgentTrove archive with all 96 slots busy (<a href=#tab-19>Table 19</a>): 1,896 tokens / s
without drafts, every file exact, about 0.11&times; the H100's estimated rate. A step takes 19.5 ms at the start of the
segments and 70.6 ms near 32K: at full B the four global layers' attention reads about 26 GB of K and V per step at about
520 GB/s, the memory bandwidth of the machine. With drafts each verify row read its slot's K and V again, so drafts lost
time; grouped attention (one threadgroup per slot and its verify rows, K and V read once, one kernel per group size) makes
drafts pay: 1,948 tokens / s, exact (<a href=#tab-20>Table 20</a>).</p>
<details class="more fail"><summary>Unsuccessful: faster score arithmetic and more slots (all exact, none faster)</summary>
<p>Scores with 8 lanes per key and 16-byte loads, K4 scores with both heads packed in one int32 lane, K8 scores and P&middot;V
on fp32 FMAs (sums below 2<sup>24</sup>), and key blocks of 1,024 to 8,192 keys all changed a 32K step by 2% or less
(<code>results/iv3/ab/wides_ab.log</code>, <code>k4p_f32_ab.log</code>): the step is limited by memory traffic, not
arithmetic. B = 112 slots thrashes (164.7 ms per step against 65.0 at B = 96) and B = 128 does not fit
(<code>mem_b_sweep.log</code>). The head and CDF take 3 to 8% of a step at B = 96 (<code>head_ablation.log</code>).</p></details>
{t1}
{t2}
"""


def gb_html():
    ab = os.path.join(IV3, "ab")
    j = lambda f: json.load(open(os.path.join(ab, f))) if os.path.exists(os.path.join(ab, f)) else None  # noqa: E731
    ic, im, mc = j("gb_clp24_index.json"), j("gbmk_at2_index.json"), j("gb_clp24_mac_b96_s3.json")
    if not (ic and im and mc):
        return ""
    lm = open(os.path.join(ab, "gbmk_at2_mac.log")).read()
    mm = re.search(r"(\d+) files, (\d+) coded tokens, ([\d.]+) s, ([\d.]+) tok/s.*?(IV2_UNZIP_ALL_OK)?", lm)
    rows = [("CLP logs (<code>clp_logs</code>), 1 input", ic, f"vocabulary mask ({ic['stats']['present_ids']:,} ids, {ic['stats']['mask_bytes']:,} bytes)",
             mc["summary"]["coded_tokens"], mc["summary"]["tokens_per_s"], all(f["ok"] for f in mc["files"])),
            ("AgentTrove, 88 inputs", im, f"{im['stats']['markers']:,} splice markers (id 151669)", int(mm.group(2)), float(mm.group(4)), "ALL_OK" in lm)]
    t1 = ("<div class=wide><table id=tab-21><caption><b>Table 21.</b> v15 GB archives (<code>ilogs/gb_archive.py</code> version 2: "
          "copies over the whole archive, per-input residual bodies) made on one H100 with ilogs-gpu-v14.1 "
          "(<code>xplat/iv2_make_gb.py</code>, <code>xplat/scripts/iv3_gb.sbatch</code>, <code>iv3_gbmk.sbatch</code>) and decoded on "
          "the Mac (B = 96, up to 3 drafts, grouped attention, before the sparse P&middot;V of <a href=#tab-23>Table 23</a>; these "
          "two decodes shared the Mac with a leftover decode). The "
          "marker archive uses v14.1, which was not trained with markers: it tests exactness only. Columns: ratio (input bytes / "
          "archive bytes), H100 zip seconds, residual tokens decoded on the Mac, Mac tokens / s (model load excluded), every input "
          "equal to the original.</caption><thead><tr><th>Archive</th><th>header feature</th><th>ratio</th><th>zip s (H100)</th>"
          "<th>tokens</th><th>Mac tok/s</th><th>exact</th></tr></thead><tbody>"
          + "".join(f"<tr><td>{a} ({i['bytes'] / 2**20:.1f} MB)</td><td>{ft}</td><td>{i['ratio']:.2f}</td><td>{i['zip_s']:.0f}</td>"
                    f"<td>{n:,}</td><td>{t:,.0f}</td><td>{ok_mark(ok, 1)}</td></tr>" for a, i, ft, n, t, ok in rows)
          + "</tbody></table></div>")
    dp = [json.loads(x) for x in open(os.path.join(ab, "deadp_v141_at32k.jsonl"))] if os.path.exists(os.path.join(ab, "deadp_v141_at32k.jsonl")) else []
    ns = sorted({r["n"] for r in dp})
    t2 = ""
    if dp:
        cell = lambda k, n: " / ".join(f"{100 * r[k]:.0f}" for r in dp if r["n"] == n)  # noqa: E731
        t2 = ("<div class=wide><table id=tab-22><caption><b>Table 22.</b> Exact zeros of the integer softmax weight P in the four "
              "global layers (1 / 6 / 8 / 14) of ilogs-gpu-v14.1's model, at the last 64 query positions before n of one 32K "
              "AgentTrove sequence, in % (<code>xplat/probes/iv_deadp.py</code> on the int64 reference). P = min(y &gt;&gt; 3, 4095) "
              "&gt;&gt; e is exactly 0 when (M - s) &gt;&gt; sh &ge; 768. Columns: keys with P = 0 per (row, head); keys with a "
              "nonzero P for any of 4 consecutive rows and both heads of a KV head (what grouped P&middot;V must read); 64-key "
              "blocks with P = 0 for all 4 rows and both heads.</caption><thead><tr><th>n</th><th>P = 0, per row and head</th>"
              "<th>keys alive, 4 rows &times; 2 heads</th><th>64-key blocks dead</th></tr></thead><tbody>"
              + "".join(f"<tr><td>{n:,}</td><td>{cell('key_zero', n)}</td><td>{cell('key_alive_rows4', n)}</td><td>{cell('blk64_rows4_dead', n)}</td></tr>" for n in ns)
              + "</tbody></table></div>")
    t3 = ""
    sp = os.path.join(ab, "sparse_t60.log")
    if os.path.exists(sp):
        runs = re.findall(r"SPARSE=(\d) .*?\n\{'files': \d+, 'coded_tokens': (\d+), 's': ([\d.]+), 'tokens_per_s': ([\d.]+)", open(sp).read())
        ok = open(sp).read().count("IV2_UNZIP_ALL_OK") == len(runs) and open(sp).read().count("IV2_ROWS_OK") == 3
        pr = []
        for k in range(0, len(runs) - 1, 2):
            a, b = float(runs[k][3]), float(runs[k + 1][3])
            pr.append(f"<tr><td>{k // 2 + 1}</td><td>{a:,.0f}</td><td>{b:,.0f} <span class='dd {'pos' if b > a else 'neg'}'>({(b / a - 1) * 100:+.1f}%)</span></td></tr>")
        t3 = ("<div class=wide><table id=tab-23><caption><b>Table 23.</b> Grouped P&middot;V over every key against over the keys with "
              f"a nonzero P only (<code>IV_SPARSE</code>), same run, alternating: Mac tokens / s decoding 4 files of the 64 MB "
              f"AgentTrove archive ({int(runs[0][1]):,} tokens, B = 96, up to 3 drafts; <code>results/iv3/ab/sparse_t60.log</code>). "
              f"{'Every decode and the three test vectors (v3, v2, K4 rows with split-K) are exact.' if ok else '<b>Not all exact.</b>'}"
              "</caption><thead><tr><th>pair</th><th>all keys</th><th>nonzero-P keys</th></tr></thead><tbody>" + "".join(pr)
              + "</tbody></table></div>")
    return f"""<h3 id=sec-7-4>7.4 v15 GB archives and exact sparse attention on the Mac</h3>
<p>The Mac decoder reads ilogs-main's GB archive (version 2): the header, the active-vocabulary mask (absent ids get logit
-2<sup>30</sup> before the row max in the Metal head, as <code>engine_intv3._ihead8</code>; equal to the CPU reference on 48
positions, <code>xplat/probes/iv_vmask.py</code>) and the splice markers of the v15 heal (a step whose next token follows a hole
feeds [token, marker, drafts] and decodes from the marker row, as <code>engine_coder._decode_spec</code>). Both archive kinds
decode exactly (<a href=#tab-21>Table 21</a>). K4 global keys are switched on by the archive's config, with their own self-check
reference.</p>
<p>For speed, the integer softmax is very sparse: at 8K and later about 90% of the keys have P = 0 exactly even for a group of
4 rows and two heads (<a href=#tab-22>Table 22</a>). The grouped P&middot;V kernel now compacts each 256-key pass to the keys with
a nonzero P (a SIMD prefix sum) and reads V only for those. The sums are the same integers. Decoding 4 files is 19 to 22% faster
(<a href=#tab-23>Table 23</a>), and the full-slot 14-file decode goes from 1,887 to 2,423 tokens / s, +28%, every file exact
(<a href=#tab-19>Table 19</a>, clean reruns). On the H100 ilogs-main found per-block and per-list skips slower inside tensor-core P&middot;V, so the
change stays Mac-side.</p>
{t1}
{t2}
{t3}
<p>What is left of a step after these changes was measured by skipping one part at a time in the step probe (timing only,
B = 96, v15b, <code>results/iv3/ab/floor_abl_t68.log</code>). Near position 1K, attention in the 16 windowed layers is about half of
a step (8.9 of 16.8 ms with one row per slot, 20.1 of 39.0 ms with four); the GEMMs on the matrix units are 2 to 5 ms and the head
and CDF 2 to 7 ms. The windowed layers' P is sparse too (75 to 80% of the visible keys have P = 0 per row and head), so their
single-block kernel also compacts P&middot;V (<code>IV_RSPARSE</code>, default on): exact, 5% faster per step in the probe, and
within noise on the 4-file decode, whose long segments spend most of a step in the global layers
(<code>results/iv3/ab/rsparse_t69.log</code>).</p>
<details class="more fail"><summary>Unsuccessful: windowed layers through the grouped kernels (exact; 7 to 13% slower per step, within noise on real text)</summary>
<p>Running the windowed layers' draft rows through the grouped two-pass kernels (<code>IV_GRING</code>, one read of the window per
slot) was exact on all test vectors but 7 to 13% slower per step in the probe and +7% / -2% on two 4-file decodes
(<code>results/iv3/ab/gring_t67.log</code>): a slot's rows run back to back, so its 2 MB window is still in the GPU cache when the
next row reads it, and the two passes cost more than the re-reads.</p></details>
"""


def v153_html():
    d = os.path.join(IV3, "v15b")
    j = lambda f: json.load(open(os.path.join(d, f))) if os.path.exists(os.path.join(d, f)) else None  # noqa: E731
    rows = [(mb, j(f"index_gbmk_at{mb}.json"), j(f"mac_gbmk_at{mb}_b96_s3.json")) for mb in (2, 16)]
    rows = [r for r in rows if r[1] and r[2]]
    if not rows:
        return ""
    tr = "".join(f"<tr><td>AgentTrove {mb} MB</td><td>{i['inputs']:,}</td><td>{i['stats']['markers']:,}</td><td>{i['ratio']:.2f}</td>"
                 f"<td>{i['zip_s']:.0f}</td><td>{m['summary']['coded_tokens']:,}</td><td>{m['summary']['tokens_per_s']:,.0f}</td>"
                 f"<td>{ok_mark(all(f['ok'] for f in m['files']), len(m['files']))}</td></tr>" for mb, i, m in rows)
    return f"""<h3 id=sec-7-5>7.5 ilogs-gpu-v15.3 on the Mac</h3>
<p>ilogs-gpu-v15.3 (ilogs-main commit 29d7f4f) is the v15b model <code>ilogs-int-v3-v15b-l20h-full</code> (sha256 6beb9bde...,
int-v3, 151,669 ids, the splice-marker row 151669 trained, K4 off) in GB archives with splice markers. The Mac equals
<code>int_v3_v15b_test_vector.json</code> on the CPU, MPS and Metal rows mode (also with forced split-K), and archives made on
the H100 decode exactly on the Mac (<a href=#tab-24>Table 24</a>), so v15.3 archives are portable between the two machines.</p>
<div class=wide><table id=tab-24><caption><b>Table 24.</b> ilogs-gpu-v15.3 GB archives with splice markers made on one H100
(<code>xplat/iv2_make_gb.py --int-model ... --marker 151669</code>, <code>xplat/scripts/iv3_v15b.sbatch</code>) and decoded on the Mac
(B = 96, up to 3 drafts, grouped attention with sparse P&middot;V). Ratio = input bytes / archive bytes; zip seconds on the H100;
Mac tokens / s with model load excluded; inputs equal to the original.</caption><thead><tr><th>Archive</th><th>inputs</th>
<th>markers</th><th>ratio</th><th>zip s</th><th>tokens</th><th>Mac tok/s</th><th>exact</th></tr></thead><tbody>{tr}</tbody></table></div>
"""



def pergb_html():
    f = os.path.join(RES, "mac_per_gb_2026-12-09.json")
    if not os.path.exists(f):
        return ""
    runs = json.load(open(f))["runs"]
    tr = "".join(f"<tr><td>{r['version']}</td><td>{r['container']}</td><td>{r['ratio']:.2f}</td><td>{r['residual_tokens']:,}</td>"
                 f"<td>{r['steady_tok_s']:,.0f}</td><td>{r['drain_s']:.0f}</td><td>{r['model_load_s']:.1f}</td>"
                 f"<td><b>{r['hours_per_gb']:.1f}</b></td><td>{ok_mark(r['exact'], r['inputs'])}</td></tr>" for r in runs)
    rows = {}
    lf = os.path.join(IV3, "ab", "bw_rows_t77.log")
    bw = []
    if os.path.exists(lf):
        cur = None
        for line in open(lf):
            mm = re.match(r"== E=(\d+) B=96 P=(\d+)", line)
            if mm:
                cur = (int(mm.group(1)), int(mm.group(2))); continue
            mm = re.search(r"'ms': ([\d.]+)", line)
            if mm and cur and cur not in rows:
                rows[cur] = float(mm.group(1))
            if "GB/s" in line:
                bw.append(line.strip())
    Ps = sorted({p for _, p in rows}); Es = sorted({e for e, _ in rows})
    rt = "".join(f"<tr><td>{p:,}</td>" + "".join(f"<td>{rows.get((e, p), float('nan')):.1f}</td>" for e in Es) + "</tr>" for p in Ps)
    return f"""<h3 id=sec-7-6>7.6 Hours per GB on the Mac, and where a step goes</h3>
<p>One common set for every arm: the first 1,000,000 bytes of each of 64 AgentTrove files, coded on one H100 by
<code>xplat/iv2_make_gb.py</code> (GB archives) or <code>iv2_make_v12.py</code> (per-input containers), every H100 round trip
exact, and decoded on the Mac (B = 96, up to 3 drafts, default kernels) with the phase timing of <code>xplat/iv2_unzip.py</code>.
Hours per GB = residual tokens per input byte &times; 10<sup>9</sup> / the steady rate (every slot busy, until the decode queue
first empties) plus once per archive the drain, model load, self-check and first step, and copy expansion plus detokenization
scaled per byte (<code>xplat/mac_per_gb.py</code>, <code>xplat/results/mac_per_gb_2026-12-09.json</code>). The 14-layer v15-l14 is
the fastest GB arm (<a href=#tab-25>Table 25</a>). The GB archives are slower per token than per-input containers of the same
model; the two run at the same ms per step over their first 6,000 steps in either order (25.0 to 25.4 ms, mean position 7.9K),
so the gap is not thermal and builds up later in the decode.</p>
<div class=wide><table id=tab-25><caption><b>Table 25.</b> Mac unzip of the 64 MB AgentTrove set: ratio = input bytes / archive
bytes; residual tokens decoded by the model; steady tokens / s; drain seconds after the queue empties; hours per GB as above;
every input equal to the original.</caption><thead><tr><th>version</th><th>container</th><th>ratio</th><th>tokens</th>
<th>steady tok/s</th><th>drain s</th><th>load s</th><th>h/GB</th><th>exact</th></tr></thead><tbody>{tr}</tbody></table></div>
<p>Measured M5 Max bandwidth (<code>xplat/probes/mps_bw.py</code>): {'; '.join(html.escape(b) for b in bw[1:])}. A per-phase profile
(<code>IV_PROF</code>: a sync after each phase every 4th step; about 0.16 ms of sync per mark subtracted) of v14.1 at mean position
8K and 1.4 rows per slot splits a 25.2 ms step into attention 12.4 ms (windowed 6.2, which equals streaming the 1K windows
at 544 GB/s; global 6.3, half the dense byte time thanks to the exact zero-P skip of V), head + CDF 3.9 ms, small per-layer kernels
3.3 ms, GEMMs 2.0 ms and about 3.5 ms of gaps. Extra verify rows are not cheap on the Mac (<a href=#tab-26>Table 26</a>): eight rows
per slot cost 4 to 4.5 times one, because the grouped kernels compute every (row, head, key) dot product with integer ALU
operations and a group holds at most 4 rows. An exact bound-pruning idea (score only the high bits of K, skip keys whose
upper bound is provably below the P = 0 cutoff) fails on real text: with a 4-bit low plane no key is pruned, with 2 bits
52 to 89% survive per row against 2 to 21% truly alive (<code>xplat/probes/iv_nibble.py</code>).</p>
<div class=wide><table id=tab-26><caption><b>Table 26.</b> Mac ms per decode step against verify rows E per slot (B = 96 slots,
all at one position, random keys so no zero-P skipping; <code>xplat/probes/iv_rows_speed.py</code>, v15b).</caption><thead><tr>
<th>position</th>{''.join(f'<th>E = {e}</th>' for e in Es)}</tr></thead><tbody>{rt}</tbody></table></div>
<p>The engine now takes per-layer key / value heads (int-v3 metadata <code>num_key_value_heads</code> as a list: each layer's
attention kernels are compiled for its head count) and per-layer windows (metadata <code>windows</code>). The real files
v15g4 (global layers at 4 heads, sha256 a235e954...), v15w512 (the 8 lower windowed layers at 512, 6c0f7231...) and v15c
(13e90f82...) and l14a (1f785d68...) equal their test vectors on the Linux CPU and on the Mac (MPS prefill, Metal rows mode in
four kernel settings). Windows now also apply to global layers (ring caches of 2,048 to 8,192 keys plus 4 sinks): v17w,
v18w1, v18w2 (ilogs-gpu-v16.5), v18w2q (v16.6), v18w3, v18wa and v18wc (v16.7) equal their vectors on the Linux CPU (including the
8,704-token prefill that wraps every window) and on the Mac in Metal rows mode, through rows of up to 3,464 steps that cross the
window boundaries. v18wf (4 key / value heads on one windowed global layer) equals its vector on the Linux CPU.</p>
<p>Batch size is the cheapest lever left: the same l14 16K archive decodes in 12.7 h/GB at B = 192 against 14.8 at B = 96
(steady 4,527 against 3,898 tokens / s, exact). The gain in a full decode (+15%) exceeds a 12,000-step probe (+5.5%) because the
drain is a smaller share of the run and late positions favour wide batches. A head CDF rewritten over coalesced 1,024-key tiles
(<code>IV_HCDF2</code>; exact on the head probe and three rows vectors) is 2% slower in the probe (27.0 against 26.5 ms per step)
and stays off (<code>xplat/results/iv3/ab/hcdf2_t93.log</code>). The remaining small kernels each need a reduction wider than
a GEMM output tile (a per-head norm with RoPE, a full-row norm, gate / up column pairs), so fusing them into GEMM epilogues is
capped at about 3 ms of a 25 ms step and is parked.</p>
<p>Shorter segments and smaller models then did most of the work (<a href=#tab-25>Table 25</a>, all exact). The 18-layer
ilogs-gpu-v16.8-l18 (v18wd_long: lower windows 256 / 1,024, layers 1 and 7 at 2,048, two full layers) in 8K segments decodes in
7.87 h/GB at B = 192, 7.42 at B = 288 and 7.35 at B = 384 (the gain flattens above about 288), and in 4K segments in 6.01 h/GB at
B = 384 and 5.88 at B = 512 (B = 768 runs out of memory) for 8.5% less ratio (21.60 against 23.60): 2.7 times faster than v16.5
at 16K. The 14-layer models are faster still once their archives were re-zipped on the fixed H100 engine (below):
ilogs-gpu-v17.0-l14-s4k in 4.90 h/GB (11,229 tokens/s, ratio 19.86) and ilogs-gpu-v17.1-s4k in 5.25 (ratio 20.54), at B = 384. The engine now reads hidden size, query
heads, key / value heads and the MLP width of each layer from the weights (Metal libraries compiled per shape; the source for
today's shape is token for token unchanged); a synthetic hidden-768 file equals its spec vector on the Mac in seven kernel
settings. Block-scaled MLP activations (int-v3 meta <code>d_block</code> = 128: one power-of-two exponent per row and 128-column
block, the down GEMM in 128-wide chunks shifted by their exponents, exact since 128 &times; 127<sup>2</sup> &lt; 2<sup>24</sup>)
equal the spec on the Mac for the smoke file and the healed v19b8.</p>
<p>Two H100 archives do not decode on the Mac: v18wd8k (8K) and v19l14_8k (4K) stop with the arithmetic decoder past the end of a
stream, though each passes its own H100 round trip. Both put 1,024-key windows on low layers (1 and 7, or 1 and 5), which the
working v18wd_long keeps at 2,048. The Mac follows the spec there: on a real 8,192-token row with bounds from the CPU reference
(<code>xplat/probes/make_long_vector.py</code>), Metal rows mode equals the reference through 3,263 steps and eight wraps of those
windows in three kernel settings, and slot reuse after wrapped rings is exact too. The failure dump (<code>IV_FAILDUMP</code>) diffed
against the H100's segment tokens isolated one stream of 384 (segment 837, residual position 22, no window wrap): there the Mac's
logits in the batch are bit-identical to a single-row decode and its interval equals the CPU reference, while a replay of the
native range decoder over the archive bytes with the reference's intervals (identical on x86 and arm64,
<code>xplat/probes/rc_replay.py</code>) shows the bytes were written with a different interval. The cause was on the H100: its
int32 residual wrapped around where the spec saturates to &plusmn;(2<sup>31</sup> &minus; 1) after the o / down additions (242 rows of
that segment); the Mac saturates as the spec does. The engine is fixed and the archives are re-zipped; the test vectors gain a
saturating row.</p>
<p>On the H100's own evaluation sets (rate_pairlogs_64: 266 PairLogs sessions, 67.4 MB; rate_enwik8_64: 65 files, 68.1 MB;
whole files, each version's archive configuration with per-archive gains and, from v17.1p on, the packed vocabulary; the Mac
decoder gained both formats here), the current Pareto versions decode exactly on the Mac: ilogs-gpu-v17.5-s4k (64-token windows and a 1,024-token
global ring), v17.4-s4k (128-token windows, new to the Metal path), v17.3m-s4k and v17.3-s4k, each on both sets with every input's sha256 equal, after their
test vectors pass on the Linux CPU and on Metal (MPS prefill, rows mode in three kernel settings). Mac unzip at B = 384, a side
number only: v17.5 4.6 h/GB on PairLogs and 5.2 on enwik8, v17.4 4.9 / 6.2, v17.3m 6.0 / 6.2, v17.3 5.6 / 6.2
(<code>xplat/results/mac_per_gb_h100eval.json</code>, ratios equal to the H100 bench's). One PairLogs file
(<code>0232.txt</code>) first decoded to a wrong text on every model with no decoder error: its residual tokens, splice markers
and copies equal the H100's, but the Mac's <code>tokenizer.json</code> lacks Qwen3's added tokens <code>&lt;think&gt;</code> /
<code>&lt;/think&gt;</code> (ids 151667 / 151668, listed only in <code>tokenizer_config.json</code>), so a raw
<code>tokenizers</code> decode drops them where the H100's HF tokenizer keeps them. The Mac now loads the HF backend tokenizer
(all 151,669 ids decode as on the H100) and <code>iv2_unzip.py</code> refuses a tokenizer under which any id decodes to empty
text.</p>
<p>Two archive features of main are ported to the Mac decoder and pass the same check. Typed-field side streams
(ilogs-gpu-v17.5f-s4k, GB header flag 128): the Mac imports main's <code>gb_fields.restore</code> and puts the fields back after
detokenization and before unhoist; exact on both sets (ratios 14.445 / 8.471; Mac 3.7 / 5.2 h/GB). Token pairs
(ilogs-gpu-v17.4p-s4k, flag 64; 4,096 pairs with trained input and head rows): ids up to 151,936 + 4,096 with the pair rows in the
embedding and the packed head, splice markers counted in events, events expanded to tokens before the copies are spliced in; the
int file's test vector is exact on the Linux CPU (including its 8,192-token row) and on Metal (MPS prefill, rows mode in three kernel
settings), and both sets decode exactly (ratios 14.396 / 8.365 with per-archive gains, after main fixed its gain tuner for pair models; Mac 3.6 / 4.7 h/GB; a first
zip without gains, 14.451 / 8.197, decoded exactly too). After the tokenizer fix every PairLogs decode was rerun, and all 12 versions
are exact on both sets. ilogs-gpu-v18.1-short-window-model adds a numeric-field transform of the side streams (main's
<code>gb_xforms.py</code>, kind lnum2, restored inside <code>gb_fields.restore</code>; the Mac imports both unchanged) on the v17.6
model: exact on both sets (ratios 14.482 / 8.313; Mac 2.9 / 4.6 h/GB). ilogs-gpu-v18.3-short-window-model, on the v27g model with global rings of 512 and 1,024
tokens, has an exact vector on the Linux CPU and on Metal and decodes exactly on both sets (ratios 14.220 / 8.291; Mac 2.7 / 4.1 h/GB);
an archive of v18.4 (the same archive format, with faster H100 kernels) decodes exactly on PairLogs too. ilogs-gpu-v18.5 changes only the CPU side of unzip: the Mac decoder now runs main's
numpy detokenizer (<code>fast_detok.py</code>) and forks main's streaming worker (<code>unzip_stream._worker</code>: pair and copy
expansion, detokenization, field restore and unhoist per input, while the Metal decode goes on). Fork after the Metal engine has
started works on macOS, and both sets decode exactly (ratios 14.218 / 8.296). The CPU time after the decode fell from 3.7 to
0.8 s on PairLogs and from 3.6 to 0.08 s on enwik8 (against v18.3, same model and format), but it was under 0.6% of the Mac's
time, so h/GB does not change measurably (2.6 / 4.3 h/GB; the GPU decode varies by about 3% between runs). Archives of v18.5 zipped at 8K segments (the
best-ratio point of report 01 Fig. 2a: 14.381 / 8.341) decode exactly as well (2.8 / 4.4 h/GB). ilogs-gpu-v18.8-short-window-model (the v28q model, same windows and archive format) has an
exact vector on the Linux CPU and on Metal and decodes exactly on both sets at 4K (ratios 14.512 / 8.332; Mac 2.5 / 4.3 h/GB) and
at 8K (14.683 / 8.378; 2.9 / 4.5 h/GB); its archives were zipped from a snapshot of main's committed code. ilogs-gpu-v18.9-short-window-model (kvw_A) adds per-KV-head windows: in layers 3 and 10 four of the eight key / value heads
see only the last 117 or 181 keys plus the sinks. The CPU / MPS model and the nine Metal attention kernels take a window per
key / value head (an attention parameter); its vector is exact on the Linux CPU, MPS and Metal rows, and it decodes exactly on
both sets at 4K (14.450 / 8.303; 2.6 / 4.4 h/GB) and at 8K (14.617 / 8.350; 2.8 / 4.4 h/GB). ilogs-gpu-v18.11-short-window-model (kvw2_B: the same format, the head windows at 245, new weights) is exact on the Linux
CPU, MPS and Metal rows and decodes exactly on both sets at 4K and 8K. ilogs-gpu-v17.6-s4k combines both (pairs, fields, gains, packed vocabulary, splice marker: header flags 207) on the
v26s10 pair model with 64- and 1,024-token rings: its vector is exact on the Linux CPU and on Metal, and both sets decode exactly
(ratios 14.178 / 8.313; Mac 3.1 / 4.7 h/GB).</p>
"""

def v141_html():
    rows = v14_load("v141")
    if not rows:
        return ""
    alls = all(all(f["ok"] for f in r["files"]) for _, _, runs in rows for _, r in runs)
    nf = sum(len(r["files"]) for _, _, runs in rows for _, r in runs)
    return f"""<p>ilogs-gpu-v14.1 keeps v14's coder and swaps in the full-vocabulary int-v3 model (<code>ilogs-int-v3-l20h-full</code>,
151,669 token ids, a 37% larger head). It equals <code>int_v3_full_test_vector.json</code> on the Linux CPU and on the Mac CPU,
MPS and Metal rows mode; the larger head costs 2 to 4% of a Mac step. {'All' if alls else '<b>Not all</b>'} {nf} Mac decodes
of its H100 files are exact (<a href=#tab-16>Table 16</a>).</p>
{tab_v14(rows, "ilogs-gpu-v14.1", 16, "full vocabulary: <code>ilogs-int-v3-l20h-full</code>", "iv3_v141.sbatch")}"""


def ab_load2(name, key):
    """Log with '== <tag> P=<P> <key>=<val>' headers then 'B {'ms': ..}' lines -> {(tag, P, val): {B: ms}}."""
    f = os.path.join(IV3, "ab", name)
    if not os.path.exists(f):
        return {}
    cur, d = None, {}
    for line in open(f):
        mm = re.match(rf"== (k4|k8) P=(\d+) {key}=(\w+)", line)
        if mm:
            cur = (mm.group(1), int(mm.group(2)), mm.group(3)); d[cur] = {}
            continue
        mm = re.match(r"(\d+) \{'ms': ([\d.]+)", line)
        if mm and cur:
            d[cur][int(mm.group(1))] = float(mm.group(2))
    return d


def pv_html():
    ab = ab_load2("attn_ablation.log", "abl")
    w4, w8 = ab_load2("widepv_k4_ab.log", "MMA"), ab_load2("widepv_k8_ab.log", "MMA")
    if not ab or not (w4 or w8):
        return ""
    tr = []
    for (k, P, a), d in sorted(ab.items()):
        if a != "none":
            continue
        for B, t in sorted(d.items()):
            g = lambda x: ab.get((k, P, x), {}).get(B)  # noqa: E731
            s1, s2, pv = g("s1"), g("s2"), g("pv")
            if None in (s1, s2, pv):
                continue
            f = lambda x: f"{x:.1f} <span class=dd>({100 * x / t:.0f}%)</span>"  # noqa: E731
            tr.append(f"<tr><td>{k.upper()}, {P // 1024}K</td><td>{B}</td><td>{t:.1f}</td><td>{f(t - s1)}</td>"
                      f"<td>{f(pv - s2)}</td><td>{f(t - pv)}</td></tr>")
    t1 = ("<div class=wide><table id=tab-17><caption><b>Table 17.</b> Where a long-context step goes (Mac GPU, rows mode, final int-v3 "
          "model, B rows at position P, scalar P&middot;V). Each kernel's time is the step-time drop when it is skipped "
          "(<code>IV_ABL</code>, timing only), in ms (share of the step): s1 = scores and block maxima, softmax = integer "
          "exp of the scores (s2 without its P&middot;V loop), P&middot;V = the weighted sum of V. Log "
          "<code>results/iv3/ab/attn_ablation.log</code>.</caption><thead><tr><th>Keys</th><th>B</th><th>step ms</th>"
          "<th>scores (s1)</th><th>softmax</th><th>P&middot;V</th></tr></thead><tbody>" + "".join(tr) + "</tbody></table></div>")
    tr = []
    for lab, w in (("K8", w8), ("K4", w4)):
        for (k, P, a), d in sorted(w.items()):
            if a != "0" or (k, P, "2") not in w:
                continue
            for B, t in sorted(d.items()):
                n = w[(k, P, "2")].get(B)
                if n:
                    tr.append(f"<tr><td>{lab}, {P:,}</td><td>{B}</td><td>{t:.2f}</td><td>{n:.2f} <span class='dd pos'>"
                              f"({(n / t - 1) * 100:+.0f}%)</span></td></tr>")
    t2 = ("<div class=wide><table id=tab-18><caption><b>Table 18.</b> Step time with the wide P&middot;V (default) against the "
          "scalar one (<code>IV_MMA=0</code>), same run, Mac GPU, final int-v3 model, B rows at position P. Logs "
          "<code>results/iv3/ab/widepv_k8_ab.log</code>, <code>widepv_k4_ab.log</code>.</caption><thead><tr><th>Keys, P</th>"
          "<th>B</th><th>scalar ms</th><th>wide ms</th></tr></thead><tbody>" + "".join(tr) + "</tbody></table></div>")
    return f"""<h3 id=sec-7-2>7.2 Where long-context steps go: P&middot;V</h3>
<p>Skipping one attention kernel at a time inside a real step (<a href=#tab-17>Table 17</a>) shows that the weighted sum of V
(P&middot;V) takes about half of a long-context step, the scores about a fifth to a quarter and the integer softmax well under a
tenth. The old P&middot;V loop read V four bytes at a time with each head's threads reading it separately, about 290 GB/s.
The wide P&middot;V reads 16 bytes per thread, serves both query heads of a KV head from one load, keeps int32 partial
sums per 1,024-key chunk (below 2<sup>31</sup>) and adds them across lanes with simd shuffles, so the result is the same
integer. Steps get 11 to 34% faster from B = 16 up (<a href=#tab-18>Table 18</a>); every test vector still matches and the
v14.1 files still decode exactly, 2 to 6% faster end to end, because most of a decode runs with few rows or short context.
An exact matrix-unit P&middot;V (6-bit halves of P on fp32 tiles) gained only 2 to 3% and stays off.</p>
{t1}
{t2}
"""


def render(b, refs, ri, rt, costs, sp):
    tz = subprocess.run(["date", "+%Y-%m-%d %H:%M"], capture_output=True, text=True, env={**os.environ, "TZ": "America/New_York"}).stdout.strip()
    have = [d for d, _ in DEVS if b[d]["env"]]
    hash_ok = [d for d in have if b[d]["env"]["hash"]["logits_sha256"] == EXPECT["logits"]]
    pairs = [(s, S) for s in SETS for S in SS if agree(b, s, S)]
    same_all = [p for p in pairs if agree(b, *p)[2] == agree(b, *p)[1]]   # identical on every machine that ran it
    n_min = min((agree(b, *p)[1] for p in pairs), default=0)
    n_max = max((agree(b, *p)[1] for p in pairs), default=0)
    ran = f"{n_min}" if n_min == n_max else f"{n_min} to {n_max}"
    rt_all = all(agree(b, *p)[3] for p in pairs)
    gm1024 = [agree(b, s, 1024)[0] for s in SETS if agree(b, s, 1024) and "Qwen3-0.6B" in refs.get(s, {})]
    gq = [refs[s]["Qwen3-0.6B"] for s in SETS if agree(b, s, 1024) and "Qwen3-0.6B" in refs.get(s, {})]
    cost_max = max(abs(r["cost_percent"]) for r in ri.values())
    unz = [(row(b, d, "pairlogs-10k", 1024) or {}).get("unzip_s") for d, _ in DEVS]
    unz = [u for u in unz if u]
    lt = latest(b, "mac_mps")
    r1, r2 = row(b, "mac_mps", "pairlogs-10k", 1024), lt and row(b, lt, "pairlogs-10k", 1024)
    v2txt = (f"; PairLogs at S = 1,024 now unzips in {r2['unzip_s']:.0f} s instead of {r1['unzip_s']:.0f} s on the Mac GPU "
             f"(<a href=#tab-8>Table 8</a>)") if r1 and r2 else ""
    cpu_steps = [x for x in sp["steps"] if "cpu_ms" in x]
    summary = (f"A compressor whose output is identical on Linux and Mac, CPU and GPU. {QWEN} runs as an integer model "
               f"(exact fp32 GEMMs under a 2<sup>24</sup> bound, integer arithmetic everywhere else), so every device computes the same "
               f"logits, CDF and bits. The logits hash matches on {len(hash_ok)} of {len(have)} machine and device pairs tested "
               f"(<a href=#tab-2>Table 2</a>), and {len(same_all)} of {len(pairs)} (dataset, segment length) runs gave byte-identical "
               f"files on every machine that ran them ({ran} of {len(DEVS)} machine and device pairs so far; <a href=#tab-4>Table 4</a>), with every round trip exact{'' if rt_all else ' <b>except some (see Table 4)</b>'}. "
               f"The integer model costs at most {cost_max:.3f}% in ratio against the fp32 model (<a href=#tab-3>Table 3</a>). "
               + (f"At S = 1,024 tokens the ratio is {gmean(gm1024):.2f} (geometric mean of three sets) against {gmean(gq):.2f} for ilogs with "
                  f"the fp32 model and the whole 10 KB file as context, because segments are short and nothing is preprocessed. " if gm1024 else "")
               + (f"Unzip was slow in the first runs: {min(unz):.0f} to {max(unz):.0f} s for 20 KB of PairLogs at S = 1,024 "
                  f"(<a href=#tab-6>Table 6</a>). " if unz else "")
               + (f"Fused integer kernels (Metal on the Mac GPU, C++ on the CPU), exact half-precision matmuls on the GPU matrix units, an int16 KV cache and a vectorized decoder cut an MPS "
                  f"unzip step at batch 64 from {sp['steps'][0]['mps_ms']:.0f} to {sp['steps'][-1]['mps_ms']:.0f} ms "
                  f"({64000 / sp['steps'][-1]['mps_ms']:,.0f} tokens/s) and a Mac CPU step from {cpu_steps[0]['cpu_ms']:.0f} to "
                  f"{cpu_steps[-1]['cpu_ms']:.0f} ms, with the same bits (<a href=#fig-2>Fig. 2</a>){v2txt}. ")
               + iv2_summary(iv2_load())
               + h100eval_summary() + maczip_summary()
               + f"Generated {tz} ET.")
    gem = tab_gemm(b)
    return f"""<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>03. Cross-platform bit-exact compression</title><link rel=stylesheet href="theme.css">
<style>.wide{{overflow-x:auto}} .dd{{font-size:.68rem;color:var(--text-2);font-weight:400}} .dd.pos{{color:var(--accent)}} .dd.neg{{color:var(--bad)}}
td.note,span.note{{color:var(--text-3);font-size:.7rem}} b.neg{{color:var(--bad)}}</style></head><body>
<nav class=topnav><a href="index.html">&larr; All reports</a></nav>
<h1>03. Cross-platform bit-exact compression with an integer Qwen3-0.6B</h1>
<p class=box><b>Summary.</b> {summary}</p>
<ul class=lead>
<li><b>Goal</b>: zip on any machine and unzip on any other (Linux or Mac, CPU, CUDA or MPS) with exactly the same result, for {QWEN} only; some loss of ratio is acceptable.</li>
<li><b>Recipe</b>: format <code>ilogs-int-v1</code>: an integer version of the model built once on Linux (<code>xplat/build_int_model.py</code>), an integer CDF and a 32-bit integer range coder; text is cut into segments of S tokens, each coded from a start token alone (<a href=#sec-2>Sec. 2</a>).</li>
<li><b>Data</b>: the 10 KB cuts of Loghub, SWE-chat, PairLogs and enwik8 from report 01 (<code>data/benchmarks/datasets.py</code>).</li>
<li><b>Evaluation</b>: GEMM exactness per backend, logits and CDF hashes per device, unit tests, ratio, byte identity of the compressed files across machines, cross-machine decoding, zip and unzip time.</li>
<li><b>Layout</b>: code and results in <code>xplat/</code> on branch <code>xplat</code>; handoff notes in <code>xplat/NOTES.md</code>.</li>
</ul>

<h2 id=sec-1>1. Background</h2>
<p>ilogs codes text with a language model and a range coder: the decoder must rebuild exactly the probabilities the encoder used, or
every later byte is wrong. With float kernels this only holds on the same hardware and software, because GPUs and CPU libraries sum in
different orders, fuse operations differently and use different <code>exp</code> and <code>log</code> implementations. A file zipped
on an H100 cannot be unzipped on a Mac. This report describes a format in which every step of the model and the coder is an exact
integer computation, so the result does not depend on the device.</p>

<h2 id=sec-2>2. Experiment design</h2>
<ul>
<li><b>GEMMs</b>: weights and activations are integers stored in fp32. Activations are L2-normalized and weight rows scaled so that
||x||<sub>2</sub> &middot; ||w||<sub>2</sub> &le; 2<sup>24</sup>. By Cauchy-Schwarz every partial sum of a dot product is then an
integer below 2<sup>24</sup>, which fp32 represents exactly, so any summation order gives the same result (TF32 off on CUDA).
<a href=#tab-1>Table 1</a> checks this per backend.</li>
<li><b>Everything else</b> uses int64 torch ops only: add, multiply, rounding shifts, floor division of non-negative numbers and table
lookups. RoPE, SiLU, the attention exponential and the CDF exponential are tables built once and stored in the model file. Attention
matmuls are exact too: in the first runs they used fp64 on CPU and CUDA and fp32 on 8-bit halves on MPS (which has no fp64). Since
<a href=#sec-3-4>Sec. 3.4</a>, CPU and MPS run each layer as a few fused integer kernels (Metal on MPS, C++ on CPU,
<code>xplat/mps_kernels.py</code>, <code>xplat/cpu_kernels.cpp</code>): decode attention reads the int16 cache and multiplies in int32
(every partial sum of q&middot;k is bounded by ||q|| ||k|| &lt; 2<sup>30</sup>), prefill attention cuts queries into 5-bit pieces for exact
fp32 matmuls, and division and square roots use 64-bit integer arithmetic. Each kernel is tested against the int64 torch code
(<code>xplat/test_kernels.py</code>). In the first runs, division on MPS used an fp32 guess verified with integers, so a float could cost
time but never change a result.</li>
<li><b>Coder</b>: KV cache int16, logits int32 in Q.10, an integer CDF with total 2<sup>30</sup> and a floor of 2 counts per token,
and a pure-Python 32-bit range coder whose interval scaling is integer only.</li>
<li><b>Container</b> <code>ILX1</code>: magic, the first 8 bytes of the model's sha256, S, the token count, then one stream per segment.
Zip scores a batch of up to 64 segments with one prefill; unzip decodes the segments of a batch in lockstep, one model step per token.
No minify, hoist or dedup (the preprocessing of ilogs v5) is applied yet.</li>
<li><b>Runs</b>: <code>xplat/bench_xplat.py</code> on four machine and device pairs. Linux: a CPU-only slurm job (16 cores, then 64 for
the rest) and a 1-H100 job (torch 2.13 in the vLLM 0.31 container). Mac: an Apple M5 Max laptop, CPU and MPS (torch 2.15). The Mac runs
were repeated after the speed changes (<a href=#tab-8>Table 8</a>; MPS on a quiet machine, while the earlier v2 runs overlapped
development work).</li>
</ul>

<h2 id=sec-3>3. Results</h2>
<h3 id=sec-3-1>3.1 The integer model is the same everywhere</h3>
{gem}
<p>MLX on the Mac GPU is the one backend that is not exact under the bound, so the format uses torch MPS there.</p>
{tab_hash(b)}
{tab_cost(ri)}

<h3 id=sec-3-2>3.2 Compression ratio and byte identity</h3>
{tab_ratio(b, refs)}
{tab_cross(b)}

<h3 id=sec-3-3>3.3 Speed</h3>
{tab_time(b)}
{tab_t8k(rt)}
<figure id=fig-1><figcaption>Fig. 1. Time of one decoding step on the Mac GPU (MPS) after each change to the integer ops, at batch 1 (blue) and batch 4 (gray). The logits hash stayed the same after every change.</figcaption>
<div class=sub>Measured with <code>xplat/prof_step.py mps</code>; one model step including logits, CDF and the token search; hover a bar for its value.</div>
{fig_steps(rt)}</figure>

<h3 id=sec-3-4>3.4 Faster decoding with the same bits</h3>
<p>A profile of the unzip step on the Mac GPU at batch 64 showed attention at 76% of the model step: every step converted the whole int16
KV cache to int64 and to fp32 halves. The changes, in order (<a href=#fig-2>Fig. 2</a>): a cache in the form the fp32 matmuls read; Metal
kernels for normalization and division; a vectorized range decoder and token search on the device (<code>xplat/xfast.py</code>); Metal
kernels for q/k normalization with RoPE, SiLU and the requantization after each matmul; decode attention as one Metal kernel on an
int16 cache (a third of the fp32 cache's memory); the CDF search as one kernel per row (the symbol is the count of CDF entries at or
below the target, so no binary search); a fused forward with about 15 kernels per layer; and the same kernels in C++ for the CPU.
On the Mac GPU the large matmuls then moved to the matrix units in half precision (Metal 4 tensor ops). Half holds integers up to
2,048 exactly, so each linear layer keeps a fixed set of input dimensions whose weights are larger (plus three dimensions where the
normalized activations are large); each such column is split into 6-bit pieces over four half columns, and the at most three
activations per row above 2,048 that remain are corrected from an int16 copy of the weights. Every partial sum stays below
2<sup>24</sup> as before, so the result is exact in any order. The split and the correction run inside the normalization kernels and
matmul epilogues. Prefill attention uses the same idea: q and k in 8-bit pieces (one matmul with K = 256), the probabilities in two
half pieces. Decode attention reads the int16 cache with one simdgroup per key, and the range decoder update became one Metal kernel.
The two linear layers with 1,024 outputs (o and down) split their inner dimension in eight parts, because 64 column tiles cannot
read 4 to 6 MB of weights at full speed; each part is a subset of the same sum, so it is exact, and the epilogue adds the parts in
int64. 64-bit divisions in the kernels (Metal emulates them) became a float estimate corrected with exact integer remainders.
The token search became two-level (block sums, then one block), as in ilogs-gpu-v8. For zip, prefill attention computes
q&middot;k as four products of 8-bit pieces inside one tile, combines them to an int32 score there and skips tiles that the
causal mask hides; the softmax runs one simdgroup per row; P&middot;V combines its pieces in the tile as well. Zip prefill
for Loghub at S = 1,024 went from 1.8 to 1.15 s.
After each change the logits hash was unchanged and the tests passed on the Mac CPU and GPU.</p>
<figure id=fig-2><figcaption>Fig. 2. Time of one unzip step at batch 64 (256 tokens of context) after each change, on the Mac GPU (MPS, blue) and, where measured, the Mac CPU (gray).</figcaption>
<div class=sub>Measured with <code>xplat/prof_fast.py mps 64</code> (mean of 8 steps: model step, logits, CDF search and range decoder); steps 5 to 10 were timed while other work ran on the Mac, so they are upper bounds; steps 13 to 22 are the half-precision matmuls and the kernels after them; hover a bar for tokens/s, batch 128 and the commit.</div>
{fig_b64(sp)}</figure>
{tab_latest(b)}

<h2 id=sec-4>4. Analysis</h2>
<ol>
<li><b>Bit-exactness holds.</b> The GEMM bound is the core of the design: every backend except MLX GPU is exact under it and fails 8&times;
above it (<a href=#tab-1>Table 1</a>). With the rest of the model in integers, the logits and CDF are identical across machines
(<a href=#tab-2>Table 2</a>), and so are the compressed files (<a href=#tab-4>Table 4</a>, <a href=#tab-5>Table 5</a>).</li>
<li><b>The integer model costs almost nothing; short segments cost more.</b> Rounding the model to integers changes bits per token by
at most {cost_max:.3f}% (<a href=#tab-3>Table 3</a>). The gap to ilogs with the float model in <a href=#tab-4>Table 4</a> comes from coding
each segment with no context before it, so longer S helps on every set.</li>
<li><b>Speed was bound by overhead, not by the model.</b> In the first runs an unzip step cost about 110 ms on an H100, the Mac GPU
and the Mac CPU alike, although the H100 has far more compute (<a href=#tab-7>Table 7</a>). On the Mac GPU the cost came from converting
the KV cache every step and from about 10,000 small int64 ops per model step; removing both made a batch-64 step
{sp['steps'][0]['mps_ms'] / sp['steps'][-1]['mps_ms']:.1f}&times; faster (<a href=#fig-2>Fig. 2</a>). The 10 KB sets have few segments
(21 for Loghub at S = 1,024), so unzip is S steps at a small batch, and a step at batch 1 still costs about 10 ms on the Mac GPU, mostly
the 113 fp32 matmuls and about 300 other kernels per step. ilogs-gpu-v8 (report 01b) runs a step in about 5 ms for hundreds of segments
with one CUDA graph per step and no host sync.</li>
<li><b>Limitations.</b> Only {QWEN}; one run per timing; the Linux CPU runs share a node with other jobs; no preprocessing; the model
file (1.83 GB) must be shipped with the decoder.</li>
</ol>

<h2 id=sec-5>5. Next steps</h2>
<ul>
<li><b>Linux</b>: rerun the bench with the fused kernels on the Linux CPU (the C++ kernels build there with gcc) and time a CUDA port
of the same kernels (or CUDA graphs) on the H100.</li>
<li><b>Fewer kernels per step at small batch</b>: a step at batch 21 (Loghub at S = 1,024) costs about 10 ms on the Mac GPU against
about 4.5 ms to read the weights and the KV cache once; the rest is the latency of about 280 dependent kernels per step.</li>
<li><b>Ratio</b>: longer segments once steps are cheap, and the deterministic CPU preprocessing of ilogs (minify, hoist, dedup).</li>
</ul>

{iv2_html(iv2_load())}
{iv3_html(iv3_load())}

{cost_html(costs, b)}

<details class=more><summary>Reproducibility</summary>
<pre>
# Linux (voyage-gpu-1), worktree /data20/chandan.singh/worktrees/ilogs-xplat, branch xplat
export ILOGS_INT_MODEL=/data20/chandan.singh/models/ilogs-int-v1     # built by xplat/build_int_model.py
sbatch --export=ALL,DEV=cuda xplat/scripts/bench.sbatch               # env + run (+ cross) on 1 H100
sbatch --export=ALL,DEV=cpu,STEPS=run,ARGS="--S 256 512" --gres=gpu:0 --cpus-per-task=64 --mem=96G --job-name=il03-bench-cpu --time=08:00:00 xplat/scripts/bench.sbatch
# Mac (~/ilogs-xplat/ilogs, venv ../venv, model in ~/ilogs-xplat/models/ilogs-int-v1)
for d in mps cpu; do ../venv/bin/python xplat/bench_xplat.py env --machine mac --device $d; ../venv/bin/python xplat/bench_xplat.py run --machine mac --device $d; done   # first runs (commit 31dfc1e)
for d in mps cpu; do ../venv/bin/python xplat/bench_xplat.py run --machine mac --device $d --tag v2; done   # after the first speed changes (864e666)
for d in mps cpu; do ../venv/bin/python xplat/bench_xplat.py run --machine mac --device $d --tag v3; done   # fused kernels (MPS run at 800f762, CPU at 3a06dab)
../venv/bin/python xplat/bench_xplat.py run --machine mac --device mps --tag v5   # half-precision matmuls, attention and decoder kernels (779533c)
../venv/bin/python xplat/bench_xplat.py run --machine mac --device mps --tag v6   # split-K matmuls, integer division without 64-bit divides (6266d43)
../venv/bin/python xplat/bench_xplat.py run --machine mac --device mps --tag v7   # two-level search, prefill attention in tiles (082bdc3)
../venv/bin/python xplat/test_kernels.py --device mps; ../venv/bin/python xplat/test_kernels.py --device cpu   # kernels vs the int64 torch code
../venv/bin/python xplat/prof_fast.py mps 64 128; ../venv/bin/python xplat/prof_fast.py cpu 64   # Fig. 2 (xplat/results/speed_mps_b64.json)
# after committing every machine's xplat/results/bench/: bench_xplat.py cross on each, then
python3 xplat/report_03.py      # this page + reports/index.html
# Sec. 6 (int-v2, ilogs-gpu-v12 files): on Linux, sbatch xplat/scripts/iv2_v12.sbatch and xplat/scripts/iv2_v12_large.sbatch (1 H100);
# copy the .lpv1 files to the Mac, then there (nat = ilogs/native built from main):
python xplat/iv2_unzip.py --native nat --model l20h/model.safetensors --tokenizer tokenizer.json --blobs v12_blobs --batch 64 [--spec 0|3] --out x.json
python xplat/probes/iv2_metal_speed.py l20h/model.safetensors 1,16,64,128,256 1100 8 metal_speed.json
# Sec. 7 (int-v3): python xplat/iv3.py --model probe/model.safetensors --vector int_v3_test_vector.json --device mps --step-long
# sbatch xplat/scripts/iv3_v14probe.sbatch (1 H100); on the Mac: iv2_unzip.py as above with --model probe/model.safetensors
#   --tokenizer <v14_p1_v12>/tokenizer.json --batch 64|128 --spec 0|3|6; probes/iv_rows_speed.py <model> 1,8,16 <P> 6 (IV_SPLIT_MIN=1e9: no split)
</pre>
<p>Prompt for a coding agent: "In the ilogs repo, branch xplat, build a compressor whose output is bit-identical on Linux and Mac, CPU, CUDA
and MPS, for Qwen3-0.6B-Base: convert the model to integers (fp32 GEMMs with ||x||&middot;||w|| &le; 2^24, int64 for everything else,
tables for exp/sigmoid/RoPE), an integer CDF and a 32-bit integer range coder (xplat/intmodel.py, intops.py, intcdf.py, xcoder.py, xzip.py).
Check GEMM exactness per backend (xplat/gemm_exact_check.py), logits/bounds hashes and tests per device (xplat/test_int.py), the ratio
cost against the fp32 model (test_int.py ratio), and run xplat/bench_xplat.py env/run/cross on every machine for loghub-10k,
swe_chat-10k, pairlogs-10k and enwik8-10k at S = 256, 512, 1024; compare ratios with report 01 (data/benchmarks/results/timing/).
Render reports/03_xcompatibility.html with xplat/report_03.py."</p>
</details>
<script>function openTo(h){{const el=h&&document.getElementById(h.slice(1));if(!el)return;for(let d=el.closest("details");d;d=d.parentElement.closest("details"))d.open=true;el.scrollIntoView();}}
addEventListener("hashchange",()=>openTo(location.hash));openTo(location.hash);
document.addEventListener("click",e=>{{const a=e.target.closest('a[href^="#"]');if(a)setTimeout(()=>openTo(a.getAttribute("href")),0);}});</script>
</body></html>
"""


def main():
    b, refs, ri, rt, costs, sp = load()
    out = os.environ.get("ILOGS_REPORT_OUT", OUT)  # preview elsewhere (then the index is not rebuilt)
    open(out, "w").write(render(b, refs, ri, rt, costs, sp))
    print("wrote", out)
    if out != OUT:
        return
    subprocess.run([sys.executable, os.path.join(ROOT, "reports", "make_index.py")], check=True)


if __name__ == "__main__":
    main()
