"""The post's markdown source (post.md) to HTML, as compress's ilogs_research/report_00.render_markdown (same syntax),
plus `::: insert name` for HTML that report_01.py generates whole (the safety section, table notes, the citation).

Syntax on top of ordinary markdown (raw HTML allowed):
  # Title                          first line
  text before the first "##"       the abstract: first paragraph = summary box, then bullets, Fig. 1
  ## Heading {#id}                 section with a link target (### for subsections)
  {{expr}} {{expr:.1f}}            a number from report_01.py (any Python expression over its names; format spec after ":")
  ::: figure fig-N name            a figure: the graphic `name`, then its caption up to the closing ":::"; the first
                                   paragraph is the bold main line, later paragraphs the grey sub line
  ::: table tab-N name             a table: same; the caption paragraph goes into the table's <caption>
  ::: details Summary              a collapsed section, closed by ":::"
  text[^name] ... [^name]: note    a footnote (the note on one line)
  ::: insert name                  generated HTML, one line, no closing ":::"
  [Table 1](#tab-0), Table [1](#tab-0), Fig. [2](#fig-2), Sec. [2.1](#sec-2-1): the number written is ignored and filled in on
  every build (only the number is linked).
"""
import re


def render(text, nums, figures, tables, inserts):
    """-> (title, abstract HTML, body HTML)."""
    from markdown_it import MarkdownIt
    md = MarkdownIt("commonmark", {"html": True}).enable("table")
    text = re.sub(r"<!--.*?-->\s*", "", text, count=1, flags=re.S)  # the editing notes at the top

    def number(m):
        v = eval(m[1].strip(), {"__builtins__": {"round": round, "max": max, "min": min}}, nums)  # post.md is our own file
        return format(v, m[2] or "") if isinstance(v, (int, float)) or m[2] else str(v)
    text = re.sub(r"\{\{(.+?)(?::([^{}:]*))?\}\}", number, text)
    # figures are numbered in order of appearance, whatever their id
    fig_no = {i: str(k + 1) for k, i in enumerate(re.findall(r"^:::\s*figure\s+fig-(\d+)\s", text, re.M))}
    # cross-references: whatever number is written, use the block's id (report_01.renumber maps tables to their final numbers)
    text = re.sub(r"\[(Table|Fig\.) *[A-Z]?\d*\]\(#(tab|fig)-(\d+)\)", lambda m: f"[{m[1]} {fig_no[m[3]] if m[2] == 'fig' else m[3]}](#{m[2]}-{m[3]})", text)
    text = re.sub(r"\b(Table|Fig\.) +\[[A-Z]?\d*\]\(#(tab|fig)-(\d+)\)", lambda m: f"[{m[1]} {fig_no[m[3]] if m[2] == 'fig' else m[3]}](#{m[2]}-{m[3]})", text)
    text = re.sub(r"\[Table *\d*( notes)\]\(#tab-(\d+)-notes\)", lambda m: f"[\u00a7Table {m[2]}{m[1]}](#tab-{m[2]}-notes)", text)
    text = re.sub(r"\bSec\. +\[[\d.]*\]\(#sec-([\d-]+)\)", lambda m: f"[Sec. {m[1].replace('-', '.')}](#sec-{m[1]})", text)
    text = re.sub(r"\[Sec\. *[\d.]*\]\(#sec-([\d-]+)\)", lambda m: f"[Sec. {m[1].replace('-', '.')}](#sec-{m[1]})", text)
    # footnotes, as compress: "[^name]" in the text, "[^name]: text" on its own line; numbered by first use, listed at the end
    fdefs = {k[1]: k[2] for k in re.finditer(r"^\[\^([\w-]+)\]:[ \t]*(.*)$", text, re.M)}
    text = re.sub(r"^\[\^[\w-]+\]:.*\n?", "", text, flags=re.M)
    forder = []

    def fmark(m):
        if m[1] not in forder:
            forder.append(m[1])
        k = forder.index(m[1]) + 1
        return f'<sup class="fn" id="fnref-{m[1]}"><a href="#fn-{m[1]}" aria-label="Note {k}">{k}</a></sup>'
    text = re.sub(r"\[\^([\w-]+)\]", fmark, text)
    env = {}
    md.parse("\n".join(l for l in text.splitlines() if re.match(r"^\[[^\]]+\]:\s", l)), env)  # [name]: url definitions
    inline = lambda s: md.renderInline(s, env)

    out, stack, lines, i = [], [], text.splitlines(), 0
    blocks = []  # generated HTML goes in after markdown-it, so its blank lines are not parsed as markdown

    def keep(h):
        blocks.append(h)
        return f"<!--block{len(blocks) - 1}-->"
    while i < len(lines):
        line = lines[i]
        if m := re.match(r"^:::\s*(figure|table)\s+((?:fig|tab)-(\d+))\s+(\S+)\s*$", line):
            kind, ident, num, name = m.groups()
            j = i + 1
            while lines[j].strip() != ":::":
                j += 1
            paras = [" ".join(x.strip() for x in q.splitlines()) for q in re.split(r"\n\s*\n", "\n".join(lines[i + 1:j])) if q.strip()]
            cap = inline(" ".join(paras))
            if kind == "figure":  # as compress: the first paragraph is the bold main line, later ones the grey sub line
                sub = "".join(f'<div class="sub">{inline(q)}</div>' for q in paras[1:])
                html_ = (f'<figure id={ident} class={name}>{figures[name]}<figcaption><strong>Fig. {fig_no[num]}.</strong> {inline(paras[0])}'
                         f'{sub}</figcaption></figure>')
            else:
                html_ = tables[name](f"<strong>Table {num}.</strong> {cap}")
                assert f"id={ident}" in html_ or f'id="{ident}"' in html_, (ident, name)
            out += ["", keep(html_), ""]
            i = j + 1
            continue
        if m := re.match(r"^:::\s*insert\s+(\S+)\s*$", line):
            out += ["", keep(inserts[m[1]]), ""]
        elif m := re.match(r"^:::\s*details\s+(.+)$", line):
            out += ["", f'<details class="more"><summary>{inline(m[1])}</summary>', ""]
            stack.append("details")
        elif line.strip() == ":::":
            assert stack, f"post.md: unmatched ::: at line {i + 1}"
            stack.pop()
            out += ["", "</details>", ""]
        elif m := re.match(r"^(#{2,4})\s+(.+?)\s*\{#([\w-]+)\}\s*$", line):
            n = len(m[1])
            out += ["", f'<h{n} id="{m[3]}">{inline(m[2])}</h{n}>', ""]
        else:
            out.append(line)
        i += 1
    assert not stack, "post.md: a ::: details block is not closed"
    body = md.render("\n".join(out)).replace("<li></li>", "")  # an empty {{...}} bullet disappears
    body = re.sub(r"<!--block(\d+)-->", lambda m: blocks[int(m[1])], body)
    t = re.search(r"<h1>(.*?)</h1>\s*", body, re.S)
    title, body = t[1], body[t.end():]
    k = body.index("<h2")
    abstract, body = body[:k], body[k:]
    if forder:
        items = "".join(f'<li id="fn-{n}">{inline(fdefs[n])} <a class="fn-back" href="#fnref-{n}" aria-label="Back to the text">&#8617;</a></li>' for n in forder)
        notes = f'<section class="footnotes" aria-label="Footnotes"><h2 id="footnotes">Footnotes</h2><ol>{items}</ol></section>'
        k = body.find('<h2 id="cite">')  # before the citation, which stays last
        body = body[:k] + notes + body[k:] if k >= 0 else body + notes
    return title, abstract.replace("<p>", '<p class="box">', 1), body


def toc(body):
    """[(id, title, level)] of the h2/h3 headings with ids (numbered sections only; not the citation)."""
    return [(i, re.sub(r"<[^>]+>", "", t), int(h) - 2) for h, i, t in
            re.findall(r'<h([23]) id="?([\w-]+)"?>(.*?)</h\1>', body) if i.startswith("sec-")]
