"""Generated blocks of report 01 (figures) and report 01b (tables, plan): one place to write a block and fix links.

Report 01 (reports/01_runs.html) keeps the figures; report 01b (reports/01b_plan.html, built by research/compress/ilogs_research/report_01b.py) holds the
tables, the plan and the handoff. A generator writes its block with put(path, start, end, block); afterwards fix_links() points
every in-page link whose target lives in the other report at that report (#tab-1 in report 01 -> 01b_plan.html#tab-1, #fig-1 in
report 01b -> 01_runs.html#fig-1), so captions can keep plain #ids.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
R01 = ROOT / "reports" / "01_runs.html"
PLAN = ROOT / "reports" / "01b_plan.html"


def put(path, start, end, block, missing=None):
    """Replace START..END in path by block (which includes the markers). missing(html) -> insert position when absent."""
    h = path.read_text()
    if start in h:
        a, b = h.index(start), h.index(end) + len(end)
    elif missing is not None:
        a = b = missing(h)
    else:
        raise SystemExit(f"{path.name}: no marker {start}; rebuild it (python -m ilogs_research.report_01b for the plan)")
    path.write_text(h[:a] + block + h[b:])
    fix_links()


def ids(h):
    return set(re.findall(r'\bid="?([\w.-]+)', h))


OLD01B = "01b_improvements.html"  # report 01b before 2026-12-09; its sections are Sec. H of 01b_plan.html, ids prefixed h-


def fix_links():
    """Point links in every report at where their target now lives: report 01 (figures) or 01b_plan (tables, history)."""
    pages = {p.name: p for p in (ROOT / "reports").glob("*.html")}
    if R01.name not in pages or PLAN.name not in pages:
        return
    text = {n: p.read_text() for n, p in pages.items()}
    I = {n: ids(h) for n, h in text.items()}
    pair = {R01.name: PLAN.name, PLAN.name: R01.name}

    def where(page, tgt, x):
        if tgt == OLD01B:
            x2 = f"h-{x}" if f"h-{x}" in I[PLAN.name] else x
            return PLAN.name, x2
        if tgt in pair:
            if x not in I[tgt] and x in I[pair[tgt]]:
                return pair[tgt], x
            if x == "fig-2" and "fig-2a" in I[R01.name]:
                return R01.name, "fig-2a"
        return tgt, x

    for n, h in text.items():
        def sub(m):
            tgt, x = where(n, m[1] or n, m[2])
            return f'href="#{x}"' if tgt == n else f'href="{tgt}#{x}"'
        h2 = re.sub(r'href="([\w.-]*\.html)?#([\w.-]+)"', sub, h)
        h2 = h2.replace(f'href="{OLD01B}"', f'href="{PLAN.name}#sec-h"' if n != PLAN.name else 'href="#sec-h"')
        if h2 != h:
            pages[n].write_text(h2)
