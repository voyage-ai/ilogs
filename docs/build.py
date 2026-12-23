"""Build the ilogs docs: docs/*.html from the hand-written pages (docs/content/*.md), the notes (docs/content/args.toml)
and the code itself (the CLI's argparse parser, the public API's signatures and docstrings via pdoc3, ilogs.api's model and
environment tables).

    python docs/build.py           # rebuild docs/{index,compress,classify,cli,python}.html
    python docs/build.py --check   # also exit 1 if the notes and the code disagree (run it in CI / before committing)

Placeholders in content/*.md: {{cli_usage}}, {{cli_options}} and {{classify_usage}}, {{classify_options}} (ilogs classify), {{api:NAME}} (NAME in
ilogs.__all__), {{models}}, {{env}}, {{categories}} (ilogs.CATEGORIES with research/classify/results/ilogs_export.json), {{hub}}.
Needs pdoc3 and markdown (pip install pdoc3); pygments for code colours if installed.
"""
import argparse
import html
import inspect
import json
import re
import shutil
import sys
import tomllib
from pathlib import Path

import markdown
import pdoc

DOCS = Path(__file__).resolve().parent
REPO = DOCS.parent
sys.path.insert(0, str(REPO))
import ilogs  # noqa: E402
from ilogs import api, classifier, cli  # noqa: E402

PAGES = [("index", "Home"), ("compress", "Compress"), ("classify", "Classify"), ("cli", "Command line"), ("python", "Python")]
NOTES = tomllib.loads((DOCS / "content" / "args.toml").read_text())
PROBLEMS = []  # (where, what): notes that no longer match the code; --check fails on any


def problem(where, what):
    PROBLEMS.append(f"{where}: {what}")


def friendly(s):
    """internal coder ids -> the names users type ("default", "long"), so no internal id reaches the page"""
    for cid, name in sorted(api.NAMES.items(), key=lambda kv: -len(kv[0])):
        s = s.replace(f"'{cid}'", f"'{name}'").replace(cid, name)
    return s


def md(text, inline=False):
    out = markdown.markdown(text, extensions=["fenced_code", "tables", "codehilite"],
                            extension_configs={"codehilite": {"guess_lang": False, "css_class": "hl"}})
    return re.sub(r"^<p>(.*)</p>$", r"\1", out, flags=re.S) if inline else out


def code_block(src, lang="python"):
    return md(f"```{lang}\n{src.strip()}\n```")


# ------------------------------------------------------------------------------------------------- command line
def cli_parser():
    """the parser cli.main() builds, captured at parse_args (cli.py needs no docs hook)"""
    class Got(Exception):
        pass

    def grab(self, *a, **k):
        raise Got(self)

    orig = argparse.ArgumentParser.parse_args
    argparse.ArgumentParser.parse_args = grab
    try:
        cli.main([])
    except Got as e:
        return e.args[0]
    finally:
        argparse.ArgumentParser.parse_args = orig
    raise RuntimeError("cli.main() did not call parse_args")


def _key(act):
    return max(act.option_strings, key=len) if act.option_strings else act.dest


def _flags(act):
    if not act.option_strings:
        return f"{act.metavar or act.dest.upper()} ..." if act.nargs in ("*", "+") else (act.metavar or act.dest.upper())
    takes = act.nargs != 0 and not isinstance(act, (argparse._StoreTrueAction, argparse._StoreFalseAction,
                                                    argparse._HelpAction, argparse._VersionAction))
    mv = f" {act.metavar or act.dest.upper()}" if takes else ""
    return ", ".join(o + mv for o in sorted(act.option_strings, key=len))


def _help(act, parser):
    h = act.help or ""
    try:
        h = h % {"default": act.default, "prog": parser.prog}
    except (KeyError, TypeError, ValueError):
        pass
    h = friendly(h)
    return h[:1].upper() + h[1:] + ("" if h.endswith(".") or not h else ".")


def cli_usage(parser):
    return code_block(friendly(parser.format_usage()).strip(), "text")


def cli_options(parser, table="cli"):
    notes, order = NOTES.get(table, {}), NOTES[f"{table}_groups"]["order"]
    groups = {g: [] for g in order}
    seen = set()
    for act in parser._actions:
        k = _key(act)
        seen.add(k)
        n = notes.get(k)
        if n is None:
            problem(f"args.toml [{table}]", f"option {k} has no entry")
            n = {"group": order[-1]}
        if n.get("group") not in groups:
            problem(f"args.toml [{table}]", f"{k}: unknown group {n.get('group')!r}")
            continue
        aid = ("opt-" if table == "cli" else f"{table}-") + k.lstrip("-")
        body = f"<p>{html.escape(_help(act, parser))}</p>"
        if n.get("note"):
            body += f'<p class="note">{md(n["note"], inline=True)}</p>'
        if n.get("example"):
            body += f'<div class="ex">{code_block(n["example"], "bash")}</div>'
        default = ""
        if (act.option_strings and act.default not in (None, False, argparse.SUPPRESS) and act.nargs != 0
                and "default" not in (act.help or "")):
            default = f'<span class="dflt">default: <code>{html.escape(friendly(str(act.default)))}</code></span>'
        groups[n["group"]].append(f'<tr id="{aid}"><td class="flag"><a href="#{aid}"><code>{html.escape(_flags(act))}</code></a>{default}</td>'
                                  f"<td>{body}</td></tr>")
    for k in notes:
        if k not in seen:
            problem(f"args.toml [{table}]", f"entry {k} matches no option of the parser")
    out = []
    for g in order:
        if groups[g]:
            gid = ("g-" if table == "cli" else f"g-{table}-") + re.sub(r"\W+", "-", g.lower()).strip("-")
            out.append(f'<h3 id="{gid}">{html.escape(g)}</h3><table class="opts"><tbody>{"".join(groups[g])}</tbody></table>')
    return "\n".join(out)


# ------------------------------------------------------------------------------------------------- Python
MOD = pdoc.Module(ilogs)


def _sig(name, obj):
    d = MOD.doc.get(name)
    params = d.params() if isinstance(d, pdoc.Function) else [str(p) for p in inspect.signature(obj).parameters.values()]
    return friendly(f"ilogs.{name}({', '.join(params)})")


def _lead(doc):
    first = re.split(r"(?<=[.!?])\s", " ".join(doc.split()), maxsplit=1)[0]
    return first


def api_block(name):
    if name not in ilogs.__all__:
        problem("content/python.md", f"{{{{api:{name}}}}} is not in ilogs.__all__")
        return ""
    obj = getattr(ilogs, name)
    n = NOTES.get("python", {}).get(name)
    if n is None:
        problem("args.toml [python]", f"{name} has no entry")
        n = {}
    doc = inspect.getdoc(obj) or ""
    aid = f"api-{name}"
    kind = "exception" if inspect.isclass(obj) and issubclass(obj, BaseException) else (
        "class" if inspect.isclass(obj) else "function" if callable(obj) else "constant")
    out = [f'<section class="api {kind}" id="{aid}"><h3><a href="#{aid}"><code>ilogs.{name}</code></a>'
           f'<span class="kind">{kind}</span></h3>']
    if kind == "function":
        out.append(f'<pre class="sig"><code>{html.escape(_sig(name, obj))}</code></pre>')
    elif kind == "exception":
        base = obj.__mro__[1].__name__
        out.append(f'<pre class="sig"><code>class ilogs.{name}({base})</code></pre>')
    if kind == "constant":
        doc = ""  # a constant's getdoc() is its type's docstring
    lead = n.get("summary") or _lead(friendly(doc))
    if lead:
        out.append(f'<p class="lead">{md(lead, inline=True)}</p>')
    if kind == "class":  # its public methods and attributes; users never call the constructor
        notes = n.get("members", {})
        methods = {m: f for m, f in vars(obj).items() if inspect.isfunction(f) and (m == "__call__" or not m.startswith("_"))}
        rows = []
        for m, f in methods.items():
            if m not in notes:
                problem("args.toml [python]", f"{name}.{m} has no note")
            params = [str(p) for p in list(inspect.signature(f).parameters.values())[1:]]
            sig = f"clf({', '.join(params)})" if m == "__call__" else f"clf.{m}({', '.join(params)})"
            rows.append(f"<tr><td><code>{html.escape(sig)}</code></td><td>{md(notes.get(m, ''), inline=True)}</td></tr>")
        for m in notes:
            if m not in methods:
                if m in inspect.getsource(obj):  # an attribute
                    rows.append(f"<tr><td><code>clf.{m}</code></td><td>{md(notes[m], inline=True)}</td></tr>")
                else:
                    problem("args.toml [python]", f"{name}: note for {m}, which the class no longer has")
        out.append(f'<table class="members"><tbody>{"".join(rows)}</tbody></table>')
    if kind == "function":
        notes = n.get("params", {})
        rows = []
        sig = inspect.signature(obj)
        for p in sig.parameters.values():
            text = notes.get(p.name)
            if text is None:
                problem("args.toml [python]", f"{name}({p.name}) has no note")
                text = ""
            dflt = "" if p.default is inspect.Parameter.empty else friendly(repr(p.default))
            kw = ' <span class="kwo">keyword</span>' if p.kind is inspect.Parameter.KEYWORD_ONLY else ""
            rows.append(f'<tr><td><code>{p.name}</code>{kw}</td><td>{"<code>" + html.escape(dflt) + "</code>" if dflt else '<span class="req">required</span>'}</td>'
                        f"<td>{md(text, inline=True)}</td></tr>")
        for k in notes:
            if k not in sig.parameters:
                problem("args.toml [python]", f"{name}: note for {k}, which the signature no longer has")
        out.append('<table class="params"><thead><tr><th>parameter</th><th>default</th><th>meaning</th></tr></thead>'
                   f"<tbody>{''.join(rows)}</tbody></table>")
    facts = [(lab, n[k]) for lab, k in (("Returns", "returns"), ("Raises", "raises")) if n.get(k)]
    if facts:
        out.append('<dl class="facts">' + "".join(f"<dt>{lab}</dt><dd>{md(v, inline=True)}</dd>" for lab, v in facts) + "</dl>")
    if n.get("note"):
        out.append(f'<p class="note">{md(n["note"], inline=True)}</p>')
    if n.get("example"):
        out.append(f'<div class="ex">{code_block(n["example"])}</div>')
    if doc and kind != "constant":
        out.append(f'<details class="doc"><summary>Docstring</summary><pre>{html.escape(friendly(doc))}</pre></details>')
    out.append("</section>")
    return "\n".join(out)


# ------------------------------------------------------------------------------------------------- tables from ilogs.api
def models():
    rows, notes = [], NOTES.get("models", {})
    for cid, name in api.NAMES.items():
        n = notes.get(name)
        if n is None:
            problem("args.toml [models]", f"model {name} has no entry")
            n = {}
        repo = api.HUB[cid][0]
        rows.append(f"<tr><td><code>{name}</code></td><td><a href=\"https://huggingface.co/{repo}\">{repo}</a></td>"
                    f"<td class='nw'>{n.get('size', '')}</td><td>{md(n.get('use', ''), inline=True)}</td></tr>")
    for k in notes:
        if k not in api.NAMES.values():
            problem("args.toml [models]", f"entry {k} is not a model name in ilogs.api.NAMES")
    return ('<table><thead><tr><th>name to pass</th><th>weights</th><th>size</th><th>use it for</th></tr></thead>'
            f"<tbody>{''.join(rows)}</tbody></table>")


def env():
    notes, rows = NOTES.get("env", {}), []
    for v in sorted(api.ALLOWED_ENV):
        if v not in notes:
            problem("args.toml [env]", f"{v} (ilogs.api.ALLOWED_ENV) has no entry")
        rows.append(f'<tr id="env-{v}"><td><code>{v}</code></td><td>{md(notes.get(v, {}).get("note", ""), inline=True)}</td></tr>')
    for k in notes:
        if k not in api.ALLOWED_ENV:
            problem("args.toml [env]", f"entry {k} is not in ilogs.api.ALLOWED_ENV")
    return f"<table><thead><tr><th>variable</th><th>effect</th></tr></thead><tbody>{''.join(rows)}</tbody></table>"


def categories():
    """the released classifiers, with the report's scores and what they flag at 0.5 (research/classify/sc/export_ilogs.py)"""
    f = REPO / "research" / "classify" / "results" / "ilogs_export.json"
    R = {r["name"]: r for r in json.loads(f.read_text()).values()}
    pct = lambda v: "&ndash;" if v is None else f"{100 * v:.0f}%" if v >= 0.0995 or v == 0 else f"{100 * v:.1f}%" if v >= 0.0005 else "&lt;0.1%"
    auc = lambda v: "&ndash;" if v is None else f"{100 * v:.0f}"
    rows = ""
    for name, what in classifier.CATEGORIES.items():
        r = R.get(name)
        if r is None:
            problem(f.name, f"no results for category {name}")
            continue
        cells = [auc(r.get("auc_agent")), auc(r["auc_other"]), pct(r.get("caught_agent")), pct(r["caught_other"]), pct(r["flagged_logs"]), pct(r["flagged_web"]),
                 f"{r['mb']:.0f} MB"]
        rows += (f"<tr><td><code>{name}</code></td><td>{html.escape(what[:1].upper() + what[1:])}</td>" + "".join(f"<td class='nw'>{c}</td>" for c in cells) + "</tr>")
    return ('<div class="scroll"><table class="cats"><thead><tr><th rowspan="2">category</th><th rowspan="2">what it flags</th>'
            '<th colspan="2">AUC (x100)</th><th colspan="2">harmful texts caught</th><th colspan="2">benign texts flagged</th><th rowspan="2">download</th></tr>'
            "<tr><th>agent logs</th><th>other text</th><th>agent logs</th><th>other text</th><th>real agent logs</th><th>web pages</th></tr></thead>"
            f"<tbody>{rows}</tbody></table></div>")


# ------------------------------------------------------------------------------------------------- pages
def render(page, parser):
    src = (DOCS / "content" / f"{page}.md").read_text()
    fm = re.match(r"^---\n(.*?)\n---\n", src, re.S)
    title = re.search(r"title:\s*(.+)", fm.group(1)).group(1).strip() if fm else page
    src = src[fm.end():] if fm else src
    blocks = []

    def sub(m):
        key = m.group(1)
        if key == "cli_usage":
            h = cli_usage(parser)
        elif key == "cli_options":
            h = cli_options(parser)
        elif key == "classify_usage":
            h = cli_usage(cli.classify_parser())
        elif key == "classify_options":
            h = cli_options(cli.classify_parser(), "classify")
        elif key == "categories":
            h = categories()
        elif key == "models":
            h = models()
        elif key == "env":
            h = env()
        elif key.startswith("api:"):
            h = api_block(key[4:])
        else:
            problem(f"content/{page}.md", f"unknown placeholder {{{{{key}}}}}")
            h = ""
        blocks.append(h)
        return f"\n\nDOCSBLOCK{len(blocks) - 1}\n\n"

    src = src.replace("{{hub}}", f"https://huggingface.co/{classifier.HUB_REPO}")
    src = re.sub(r"\{\{\s*([\w:]+)\s*\}\}", sub, src)
    m = markdown.Markdown(extensions=["fenced_code", "tables", "md_in_html", "toc", "codehilite", "attr_list"],
                          extension_configs={"codehilite": {"guess_lang": False, "css_class": "hl"},
                                             "toc": {"permalink": False}})
    body = m.convert(src)
    for i, h in enumerate(blocks):
        body = body.replace(f"<p>DOCSBLOCK{i}</p>", h)
    toc = "".join(
        f'<li class="{lvl}"><a href="#{hid}">{re.sub("<[^>]+>", "", txt)}</a></li>'
        for lvl, hid, txt in ((("h2" if t == "2" else "h3"), i, x) for t, i, x in re.findall(r'<h([23]) id="([^"]+)"[^>]*>(.*?)</h\1>', body)))
    nav = "".join(f'<a href="{p}.html"{" class=on" if p == page else ""}>{t}</a>' for p, t in PAGES)
    body = re.sub(r"(<h1.*?</h1>\s*(?:<p>.*?</p>\s*)?)", r'<header class="hero">\1</header>', body, count=1, flags=re.S)  # the title box
    return TEMPLATE.format(title=html.escape(title), nav=nav, toc=toc, body=body, version=ilogs.__version__, github=GITHUB,
                           cls=' class="home"' if page == "index" else "")


GITHUB = ('<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55'
          '-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2'
          '.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .2'
          '7 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"/></svg>')
TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} · ilogs docs</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Lato:ital,wght@0,400;0,700;0,900;1,400&amp;display=swap">
<link rel="stylesheet" href="assets/docs.css"><link rel="stylesheet" href="assets/pygments.css">
</head><body{cls}>
<header class="top"><div class="bar"><a class="brand" href="index.html"><img src="assets/logo.svg" alt="ilogs"><span>docs</span></a><nav>{nav}</nav>
<a class="gh" href="https://github.com/voyage-ai/ilogs" aria-label="ilogs on GitHub">{github}<span>GitHub</span><span class="repo">voyage-ai/ilogs</span></a></div></header>
<div class="layout"><aside class="side"><div><b>On this page</b><ul>{toc}</ul></div></aside><main>{body}</main></div>
<footer>ilogs {version} · Apache 2.0 · <a href="https://github.com/voyage-ai/ilogs">GitHub</a> · <a href="https://pypi.org/project/ilogs/">PyPI</a> ·
<a href="https://voyage-ai.github.io/ilogs/research/">blog posts</a></footer>
<script>
document.querySelectorAll("pre").forEach(function (pre) {{
  if (pre.closest(".sig") || pre.closest("details.doc")) return;
  var b = document.createElement("button"); b.className = "copy"; b.textContent = "copy";
  b.onclick = function () {{ navigator.clipboard.writeText((pre.querySelector("code") || pre).innerText.replace(/\\s+$/, "")); b.textContent = "copied";
    setTimeout(function () {{ b.textContent = "copy"; }}, 1200); }};
  pre.style.position = "relative"; pre.appendChild(b);
}});
function openTarget() {{ var t = location.hash && document.getElementById(location.hash.slice(1));
  for (var e = t; e; e = e.parentElement) if (e.tagName === "DETAILS") e.open = true; }}
window.addEventListener("hashchange", openTarget); openTarget();
var links = [].slice.call(document.querySelectorAll(".side a")), heads = links.map(function (a) {{ return document.getElementById(a.getAttribute("href").slice(1)); }});
function mark() {{ var k = -1; heads.forEach(function (h, i) {{ if (h && h.getBoundingClientRect().top < innerHeight * 0.3) k = i; }});
  if (innerHeight + scrollY >= document.documentElement.scrollHeight - 2) k = heads.length - 1;
  links.forEach(function (a, i) {{ a.classList.toggle("active", i === k); }}); }}
addEventListener("scroll", mark, {{passive: true}}); mark();
</script>
</body></html>
"""


def assets():
    a = DOCS / "assets"
    a.mkdir(exist_ok=True)
    for f in ("logo.svg", "fig_overview.svg"):
        if (REPO / ".github" / f).exists():
            shutil.copy2(REPO / ".github" / f, a / f)
    # code colors: the posts' green, blue and orange
    (a / "pygments.css").write_text(""".hl .k, .hl .kn, .hl .kc, .hl .kd, .hl .ow { color: #00684a; font-weight: 600; }
.hl .s, .hl .s1, .hl .s2, .hl .sb, .hl .sd, .hl .se, .hl .sa { color: #1864ab; }
.hl .m, .hl .mi, .hl .mf, .hl .mb { color: #c2410c; }
.hl .c, .hl .c1, .hl .cm, .hl .ch, .hl .cp { color: #6b6b64; font-style: italic; }
.hl .nf, .hl .nc, .hl .nb { color: #023430; }
""")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="exit 1 if the notes and the code disagree")
    a = ap.parse_args()
    parser = cli_parser()
    assets()
    for page, _ in PAGES:
        out = render(page, parser)
        for cid in api.NAMES:
            if cid in out:
                problem(f"{page}.html", f"internal coder id {cid} appears in the page")
        (DOCS / f"{page}.html").write_text(out)
    used = " ".join((DOCS / "content" / f"{p}.md").read_text() for p, _ in PAGES)
    for name in ilogs.__all__:
        if f"api:{name}" not in used:
            problem("content/python.md", f"public name {name} is not documented ({{{{api:{name}}}}} missing)")
    for p in PROBLEMS:
        print("docs:", p, file=sys.stderr)
    print(f"wrote {', '.join(p + '.html' for p, _ in PAGES)} in {DOCS} ({len(PROBLEMS)} problems)")
    return 1 if a.check and PROBLEMS else 0


if __name__ == "__main__":
    sys.exit(main())
