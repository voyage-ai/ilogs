"""Render research/search/index.html, the (draft) blog post on search, from post.md and results/agent/ (numbers through report_01.load). Layout, scripts and
colors are those of the other posts: CSS, citation and hover cards from research/compress/index.html, markdown from research/classify/post_md.py, Fig. 1's
scroll animation from compress/ilogs_research/fig1_anim.py, palette.py last. Not listed in research/index.html while it is a draft.
  src/.venv/bin/python src/reports/post.py
"""

import datetime, html, importlib.util, json, math, re
from pathlib import Path

import report_01 as r01

HERE = Path(__file__).resolve().parents[2]  # research/search
COMPRESS = HERE.parent / "compress"
E, POST_DATE, URL = html.escape, "2026-12-22", "https://voyage-ai.github.io/ilogs/research/search/"
AUTHOR = '<a href="https://x.com/csinva">Chandan Singh</a>'


def mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# id in report_01 -> name here, note in the table, key, link, hover text; label place in Fig. 1 (dx, dy, anchor)
M = {
    r01.NEW: (
        "ilogs-search",
        "1 thread",
        "ilogs",
        "https://github.com/voyage-ai/ilogs",
        ["Text index, table of common strings, anchors & stored positions", "1 thread"],
        (0, -14, "middle"),
    ),
    "igm": (
        "infini-gram mini",
        "FM-index, 1 thread",
        "igm",
        "https://infini-gram-mini.io/",
        [
            "FM-index; the logs can be rebuilt from it",
            "Stopped after 20 s per search, which more than half of them reached",
        ],
        (-12, 4.5, "end"),
    ),
    "infinigram": (
        "infini-gram",
        "whole tokens only, 1 thread",
        "infinigram",
        "https://infini-gram.io/",
        ["Suffix array of the tokens (GPT-2); finds a string only where it is cut into the same tokens", "1 thread"],
        (0, -12, "middle"),
    ),
    "grep": (
        "grep",
        "no index, 1 process",
        "grep",
        "https://www.gnu.org/software/grep/",
        ["Reads all logs for every search"],
        (12, 4.5, "start"),
    ),
    "rg": (
        "ripgrep",
        "no index, 128 threads",
        "rg",
        "https://github.com/BurntSushi/ripgrep",
        ["Reads all logs for every search", "128 threads"],
        (-12, 4.5, "end"),
    ),
    "duckdb": (
        "DuckDB",
        "table, 128 threads",
        "duckdb",
        "https://duckdb.org",
        ["Table with one row per event", "128 threads"],
        (12, 4.5, "start"),
    ),
    "trigram": (
        "Trigram index",
        "our version, 1 thread",
        "trigram",
        "https://swtch.com/~rsc/regexp/regexp4.html",
        ["For every 3 characters, the list of events that contain them", "Our own simple version, 1 thread"],
        (-12, -4, "end"),
    ),
    "sa": (
        "Suffix array",
        "our version, 1 thread",
        "sa",
        "https://en.wikipedia.org/wiki/Suffix_array",
        ["All positions of the text in alphabetical order", "Our own simple version, 1 thread"],
        (12, 4.5, "start"),
    ),
    "tantivy": (
        "tantivy",
        "whole words only, 1 thread",
        "tantivy",
        "https://github.com/quickwit-oss/tantivy",
        ["Index of words; finds whole words in any case", "1 thread"],
        (0, 22, "middle"),
    ),
}
ORDER = ["grep", "rg", "duckdb", "igm", "infinigram", "trigram", "sa", "tantivy", r01.NEW]
DARK = ("infini-gram mini", "ripgrep", "grep", "tantivy")


def T(x):  # seconds -> text (as in the other post: no HTML entities, so that it also fits in attributes)
    return "over 20 s" if x == math.inf else html.unescape(r01.t(x))


def size(R, k):  # with the logs: tantivy does not store them
    return R[k]["size"] + (1 if k == "tantivy" else 0)


def points(R):
    return [(M[k][0], size(R, k), 20.0 if R[k]["events"][0] == math.inf else R[k]["events"][0], k) for k in ORDER]


def fig(P, R, small=False):
    """Fig. 1 in the style of the other posts: size of the index (y) against time per search (x, log scale), ours a circle in the main color."""
    W, H, L, Rt, Tp, B = (335, 290, 40, 16, 16, 46) if small else (760, 330, 52, 24, 16, 50)
    fs, afs = (11, 11) if small else (12.5, 15)
    lo, hi, yhi = -6.3, 2.0, 7
    X = lambda t: L + (math.log10(t) - lo) / (hi - lo) * (W - L - Rt)
    Y = lambda v: Tp + (1 - v / yhi) * (H - Tp - B)
    o = [
        f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="Size of the index against time per search" style="max-width:{W}px;font-size:{fs}px">'
    ]
    if not small:
        o.append(
            f'<defs><radialGradient id="better0" cx="{L}" cy="{H - B}" r="150" gradientUnits="userSpaceOnUse"><stop offset="0" stop-color="#1864ab" stop-opacity="0.10"/><stop offset="1" stop-color="#1864ab" stop-opacity="0"/></radialGradient></defs>'
            f'<rect x="{L}" y="{H - B - 160}" width="210" height="160" fill="url(#better0)"/>'
        )
    ticks = [
        (1e-6, "1 \u00b5s"),
        (1e-5, "10 \u00b5s"),
        (1e-4, "0.1 ms"),
        (1e-3, "1 ms"),
        (1e-2, "10 ms"),
        (0.1, "0.1 s"),
        (1, "1 s"),
        (10, "10 s"),
        (100, "100 s"),
    ]
    for t, lab in ticks[::2] if small else ticks:
        o.append(
            f'<line x1="{X(t):.1f}" y1="{Tp}" x2="{X(t):.1f}" y2="{H - B}" stroke="var(--track)"/><text x="{X(t):.1f}" y="{H - B + (14 if small else 17)}" text-anchor="middle" fill="var(--text-3)">{lab}</text>'
        )
    for v in range(0, yhi + 1):
        o.append(
            f'<line x1="{L}" y1="{Y(v):.1f}" x2="{W - Rt}" y2="{Y(v):.1f}" stroke="var(--track)"/><text x="{L - 6}" y="{Y(v) + 4:.1f}" text-anchor="end" fill="var(--text-3)">{v}x</text>'
        )
    o.append(
        f'<text x="{(L + W - Rt) / 2:.0f}" y="{H - 8}" text-anchor="middle" font-size="{afs}" fill="var(--text-2)"><tspan font-weight="700" fill="var(--text-1)">Search time</tspan> (median)</text>'
        f'<text transform="translate({10 if small else 14} {(Tp + H - B) / 2:.0f}) rotate(-90)" text-anchor="middle" font-size="{afs}" fill="var(--text-2)">Size relative to the logs</text>'
    )
    for n, y, t, k in P:
        mine, cx, cy, r = k == r01.NEW, X(t), Y(y), 5 if small else 6
        num = f"{n} \u00b7 {T(R[k]['events'][0])} per search \u00b7 {y:.2f}x the size of the logs"
        c = "#495057" if n in DARK else "#b4b9be"
        mk = (
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r + 1}" fill="#1864ab" fill-opacity="0.55" stroke="#1864ab" stroke-width="1.5"/>'
            if mine
            else f'<rect x="{cx - r:.1f}" y="{cy - r:.1f}" width="{2 * r}" height="{2 * r}" fill="{c}" fill-opacity="0.55" stroke="{c}" stroke-width="1.5" stroke-linejoin="round"/>'
        )
        dx, dy, anc = {"grep": (0, -11, "middle"), "duckdb": (0, -11, "middle")}.get(k, M[k][5]) if small else M[k][5]
        lx = max(cx + dx, L + 62) if mine and not small else max(cx + dx, L + 36) if mine else cx + dx
        o.append(
            f'<g data-k="{M[k][2]}" data-card="{M[k][2]}" data-num="{E(num)}" style="cursor:pointer"><circle cx="{cx:.1f}" cy="{cy:.1f}" r="11" fill="transparent"/>{mk}</g>'
            f'<text data-lk="{M[k][2]}" x="{lx:.1f}" y="{cy + dy:.1f}" text-anchor="{anc}" fill="{"#1864ab" if mine else "#34393e" if n in DARK else "#818588"}" stroke="#fff" stroke-width="3" stroke-linejoin="round" paint-order="stroke" '
            f'font-weight="{700 if mine else 400}">{E(n)}{" (ours)" if mine and not small else ""}{" (over 20 s)" if k == "igm" and not small else ""}</text>'
        )
    if not small:
        px, py = L + 8, H - B - 26
        o.append(
            f'<g pointer-events="none"><rect x="{px}" y="{py}" width="66" height="19" rx="9.5" fill="#e7f1fb" stroke="#a5c8ec"/><path d="M{px + 15} {py + 5.5} L{px + 8} {py + 12.5} M{px + 8} {py + 8} L{px + 8} {py + 12.5} L{px + 12.5} {py + 12.5}" '
            f'fill="none" stroke="#1864ab" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/><text x="{px + 20}" y="{py + 13.3}" fill="#1864ab" font-size="10" font-weight="700" letter-spacing="1.2">BETTER</text></g>'
        )
    return "".join(o) + "</svg>"


def anim(P):
    fa = mod("fig1_anim", COMPRESS / "ilogs_research" / "fig1_anim.py")
    sp = {n: t for n, _, t, _ in P}
    say = lambda n: (
        (lambda x: f"{x / 1e6:.0f}Mx" if x >= 1e6 else fa.fmt(x))(float(f"{sp[n] / sp['ilogs-search']:.2g}"))
        + " faster"
    )
    A = [
        ("tantivy", (0, 40, "middle", "pt")),
        ("ripgrep", (-6, -10, "end", "line")),
        ("grep \u00b7", (8, -10, "end", "line")),
    ]
    cfg = dict(
        top="ilogs-search",
        targets=[[n, say(n.split(" ")[0])] for n, _ in A],
        offsets=[o for _, o in A],
        pink=fa.PINK,
        ring=fa.RING,
        sweep=fa.SWEEP,
        step=fa.STEP,
    )
    return fa.JS % json.dumps(cfg, ensure_ascii=False)


def table(R):
    ref = R["grep"]

    def sp(k, c, i):
        a, b = ref[c][i], R[k][c][i]
        if k == "grep" or not b or math.inf in (a, b):
            return ""
        x = float(f"{a / b:.2g}")
        return f' <span class="dd pos">({f"{x / 1e6:.0f}M" if x >= 1e7 else f"{x / 1e6:.1f}M" if x >= 1e6 else f"{x:,.0f}" if x >= 10 else f"{x:.1f}"}x)</span>'

    rows = []
    for k in ORDER:
        r, mine = R[k], k == r01.NEW
        lim = lambda c, i: (
            ("over 20 s" if k in ("igm", "infinigram") else "not finished") if r[c][i] == math.inf else r01.t(r[c][i])
        )
        fit = "none" if not r["fit"] else f"{r['fit'] / 60:.1f} min"
        rows.append(
            f"<tr{' class=ref' if k == 'grep' else ''}><td>{'<strong>ilogs</strong>' if mine else E(M[k][0])}<span class=pick>{M[k][1]}</span></td><td class=num>{size(R, k):.2f}x</td><td class=num>{fit}</td>"
            f"<td class=num>{lim('events', 0)}{sp(k, 'events', 0)}</td><td class=num>{lim('events', 1)}{sp(k, 'events', 1)}</td><td class=num>{lim('count', 0)}{sp(k, 'count', 0)}</td></tr>"
        )
    return lambda cap: (
        f'<div class=wide><table id=tab-1 class="abl main"><caption>{cap}</caption><tr><th>method</th><th class=num>size</th><th class=num>build time</th><th class=num>find events,<br>median</th><th class=num>find events,<br>slowest 1%</th>'
        f"<th class=num>count,<br>median</th></tr>{''.join(rows)}</table></div>"
    )


def cards(tmpl):  # compress's hover cards with this post's text
    m = re.search(r'<div id="bcard".*?</script>', tmpl, re.S).group(0)
    i = m.index("const C=") + len("const C=")
    _, end = json.JSONDecoder().raw_decode(m[i:])
    return (
        m[:i]
        + json.dumps(
            {v[2]: [v[0] + (" (ours)" if k == r01.NEW else ""), v[3], v[4]] for k, v in M.items()},
            ensure_ascii=False,
        )
        + m[i + end :]
    )


def main():
    R, jl, AG = r01.load(), r01.jl, r01.AG
    c, g, w = jl(f"{AG}/corpus.json"), jl(f"{AG}/greps.json"), jl(f"{AG}/words.json")
    me, P = R[r01.NEW], points(R)
    version = r01.NEW.split("/")[0]
    data = Path(AG) / version
    fr = jl(data / "agents.json")["rows"]
    pair, singles = jl(data / "pair.json"), jl(data / "singles.json")
    previous = next(v for v in pair if v.startswith("v") and v != version)
    avg = lambda v, key: sum(b[key] for b in pair[v]) / len(pair[v])

    def measure(v, key):
        if key == "index":
            return singles["size"][v] / 1e9
        if key == "peak":
            return max(b["peak_gb"] for b in pair[v])
        if key == "cold":
            prefix = "" if v == version else previous + "_again_"
            return r01.q([x["s"] for x in jl(data / (prefix + "report_cold.json"))["rows"]], 0.99) * 1000
        return avg(v, key)

    def comparison(cap):
        rows = []
        for name, key, unit, digits in (
            ("Build time", "all", "s", 0),
            ("Index including text", "index", "GB", 1),
            ("Peak build memory", "peak", "GB", 0),
            ("Literal count from disk, p99", "cold", "ms", 1),
        ):
            a, b = (measure(v, key) for v in (previous, version))
            rows.append(
                f"<tr><td>{name}</td><td class=num>{a:.{digits}f} {unit}</td><td class=num>{b:.{digits}f} {unit}</td><td class=num>{(b / a - 1):+.1%}</td></tr>"
            )
        return (
            f'<div class=wide><table id=tab-2 class="abl paired"><caption>{cap}</caption>'
            f"<tr><th>Measurement</th><th class=num>{previous}</th><th class=num>{version} candidate</th><th class=num>Change</th></tr>"
            + "".join(rows)
            + "</table></div>"
        )

    IG2 = [
        (a, b)
        for a, b, s in zip(
            jl(f"{AG}/base/infinigram.json")["rows"], jl(f"{AG}/base/fsx.json")["rows"], jl(f"{AG}/base/sets.json")
        )
        if b["occ"] and s == "test strings"
    ]
    ig = [(a, b) for a, b in zip(jl(f"{AG}/base/igm.json")["rows"], fr) if a["events"] is not None and a["events"] >= 0]
    al = r01.large("agent_logs")
    nums = dict(
        tb=al["text"] / 1e12,
        tb_ev=T(al["ask"]["8 events"][0]),
        gb=c["bytes"] / 1e9,
        size=me["size"],
        fit_min=me["fit"] / 60,
        old=previous,
        version=version,
        fit_s=me["fit"],
        total_gb=measure(version, "index"),
        faster=100 * (1 - me["fit"] / avg(previous, "all")),
        smaller=100 * (1 - measure(version, "index") / measure(previous, "index")),
        saved_gb=measure(previous, "index") - measure(version, "index"),
        peak=measure(version, "peak"),
        projected_size=100 * me["size"],
        projected_hours=100000 / (c["bytes"] / 1e9) * me["fit"] / 3600,
        projected_old_size=100 * singles["size"][previous] / c["bytes"],
        projected_old_hours=100000 / (c["bytes"] / 1e9) * avg(previous, "all") / 3600,
        n_cold=len(jl(data / "report_cold.json")["rows"]),
        ev=T(me["events"][0]),
        ev99=T(me["events"][1]),
        cnt=T(me["count"][0]),
        g_ev=T(R["grep"]["events"][0]),
        rg_ev=T(R["rg"]["events"][0]),
        cold=T(me["cold"]),
        events_m=c["docs"] / 1e6,
        sources=len(c["per_source"]),
        n_searches=g["patterns"],
        med_len=g["median_length"],
        alt_pct=100 * g["share"]["alternation"],
        word_pct=100 * w["pieces"]["one whole word"],
        n_test=jl(f"{AG}/base/sets.json").count("agent searches"),
        p100=T(r01.q([x["k100_t1"] for x in jl(f"{AG}/pages3/pages.json")], 0.5)),
        nodes_m=jl(f"{AG}/htree_256.json")["ht_nodes"] / 1e6,
        ig2=100 * sum(a["occ"] == b["occ"] for a, b in IG2) / len(IG2),
        igd0=sum(a["events"] != b["events"] for a, b in ig),
        igd1=len(ig),
    )
    ty = jl(data / "types.json")
    m1 = lambda k, x="new1", p=0.5: T(r01.q([y[x] for y in ty[k] if x in y], p))
    rg = jl(f"{AG}/v8/regex_rg.json")
    con = jl(f"{AG}/types/concept.json")
    av = lambda v: sum(v) / len(v)
    nums.update(
        q_tool=m1("text, tool = Bash"),
        q_tool99=m1("text, tool = Bash", p=0.99),
        q_rx=m1("regular expression as typed"),
        q_rx99=m1("regular expression as typed", p=0.99),
        q_typo=m1("one typo"),
        q_bm=m1("ranking by 3 words"),
        q_kind=m1("highest classifier score"),
        rx_n=len(rg),
        rx_c=T(r01.q([x["s"] for x in rg], 0.5)),
        rx_rg=T(r01.q([x["rg_s"] for x in rg], 0.5)),
        con=100 * av([x["words of a description"][0]["p10"] for x in con.values()]),
        con_n=len(con),
    )
    tmpl = (COMPRESS / "index.html").read_text()
    css = re.search(r"<style>(.*?)</style>", tmpl, re.S).group(1)
    js = "".join(
        f"<script>{x}</script>"
        for x in re.findall(r"<script>(.*?)</script>", tmpl, re.S)
        if "side-toc" in x or "revealFigure" in x
    )
    badge = re.search(r'<a class="gh".*?</a>', tmpl, re.S).group(0)
    post_md = mod("post_md", HERE.parent / "classify" / "post_md.py")
    title, abstract, body = post_md.render(
        (HERE / "post.md").read_text(),
        nums,
        {
            "speed": f"<div class=chart-desktop>{fig(P, R)}</div><div class=chart-mobile>{fig(P, R, True)}</div>{anim(P)}"
        },
        {"main": table(R), "paired": comparison},
        {"cite": re.search(r'<h2 id="cite">.*?</pre>', tmpl, re.S).group(0)},
    )
    m = re.search(r'<div class="subtitle">.*?</div>\s*', abstract, re.S)  # goes right under the title, above the byline
    subtitle, abstract = (m.group(0).strip(), abstract.replace(m.group(0), "", 1)) if m else ("", abstract)
    plain, secs = re.sub(r"<[^>]+>", "", title), post_md.toc(body)
    desc = E(
        re.sub(
            r"\s+",
            " ",
            html.unescape(re.sub(r"<[^>]+>", "", re.search(r'<p class="box">(.*?)</p>', abstract, re.S).group(1))),
        ).strip(),
        quote=True,
    )
    day = datetime.date.fromisoformat(POST_DATE).strftime("%b %-d, %Y")
    by = f'<span class="authors">{AUTHOR}</span><time datetime="{POST_DATE}">{day}</time>'
    li = lambda sub: "".join(
        f'<li{" class=sub" if lv else ""}><a href="#{i}">{t}</a></li>' for i, t, lv in secs if sub or not lv
    )
    page = f"""<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>{plain}</title>
<meta name="description" content="{desc}">
<meta property="og:type" content="article"><meta property="og:url" content="{URL}"><meta property="og:title" content="{E(plain, quote=True)}"><meta property="og:description" content="{desc}">
<link rel=stylesheet href="../compress/reports/theme.css">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin><link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Lato:ital,wght@0,400;0,700;0,900;1,400&amp;display=swap">
<style>{css}
.wide{{overflow-x:auto}} table.abl{{font-size:.82rem}} table.abl caption{{white-space:normal}} table.abl .pick{{display:block;font-size:.72em;color:var(--text-3);white-space:nowrap;font-weight:400;font-style:normal}}
table.paired td:first-child, table.main td:first-child{{white-space:normal}} table.paired caption,table.main caption{{caption-side:top}} table.main tr:last-child td{{background:rgba(28,126,214,.07);font-weight:700}} table.main tr:last-child .dd{{font-weight:400}} td.num,th.num{{text-align:right}} figure.speed svg{{display:block;margin:0 auto}} article code{{overflow-wrap:anywhere}} details.more ul{{padding-left:1.3rem}} .subtitle{{color:#c2410c;font-weight:700;font-size:1rem;margin:.1rem 0 .7rem}}
</style></head><body>
{mod("site_nav", COMPRESS / "ilogs_research" / "nav.py").bar("search", "../..")}
<div class="layout">
<aside class="side-col"><div class="side-byline">{by}</div>
<div class="side-sticky">{badge}
<nav class="side-toc" aria-label="Table of contents"><div class="side-toc-title">Contents</div><ol>{li(True)}</ol></nav></div></aside>
<article>
<!-- Generated by research/search/src/reports/post.py from post.md and results/: edit post.md, not this file. -->
<header class="abstract" aria-label="Abstract">
<h1>{title}</h1>
{subtitle}
<p class="byline">{by}{badge}</p>
{abstract}
<div class="cta-row"><nav class="contents" aria-label="Table of contents"><strong>Contents</strong><ol>{li(False)}</ol></nav></div>
</header>

{body}
</article>
<div></div></div>
{js}
{cards(tmpl)}
</body></html>
"""
    page = mod("palette", COMPRESS / "ilogs_research" / "palette.py").finish(page)
    out = HERE / "index.html"
    out.write_text(r01.number_links(page))
    print("wrote", out)


if __name__ == "__main__":
    main()
