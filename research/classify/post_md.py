"""The post's markdown source (post.md) to HTML, as compress's ilogs_research/report_00.render_markdown (same syntax),
plus `::: insert name` for HTML that report_01.py generates whole (the safety section, table notes, the citation).

Syntax on top of ordinary markdown (raw HTML allowed):
  # Title                          first line
  text before the first "##"       the abstract: first paragraph = summary box, then bullets, Fig. 1
  ## Heading {#id}                 section with a link target (### for subsections)
  {{expr}} {{expr:.1f}}            a number from report_01.py (any Python expression over its names; format spec after ":")
  ::: figure fig-N name            a figure: the graphic `name`, then its caption up to the closing ":::"
  ::: table tab-N name             a table: same; the caption paragraph goes into the table's <caption>
  ::: details Summary              a collapsed section, closed by ":::"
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
        v = eval(m[1].strip(), {"__builtins__": {}}, nums)  # post.md is our own file
        return format(v, m[2] or "") if isinstance(v, (int, float)) or m[2] else str(v)
    text = re.sub(r"\{\{(.+?)(?::([^{}:]*))?\}\}", number, text)
    # cross-references: whatever number is written, use the block's id (report_01.renumber maps tables to their final numbers)
    text = re.sub(r"\[(Table|Fig\.) *[A-Z]?\d*\]\(#(tab|fig)-(\d+)\)", lambda m: f"[{m[1]} {m[3]}](#{m[2]}-{m[3]})", text)
    text = re.sub(r"\b(Table|Fig\.) +\[[A-Z]?\d*\]\(#(tab|fig)-(\d+)\)", lambda m: f"[{m[1]} {m[3]}](#{m[2]}-{m[3]})", text)
    text = re.sub(r"\[Table *\d*( notes)\]\(#tab-(\d+)-notes\)", lambda m: f"[\u00a7Table {m[2]}{m[1]}](#tab-{m[2]}-notes)", text)
    text = re.sub(r"\bSec\. +\[[\d.]*\]\(#sec-([\d-]+)\)", lambda m: f"[Sec. {m[1].replace('-', '.')}](#sec-{m[1]})", text)
    text = re.sub(r"\[Sec\. *[\d.]*\]\(#sec-([\d-]+)\)", lambda m: f"[Sec. {m[1].replace('-', '.')}](#sec-{m[1]})", text)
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
            cap = inline(" ".join(x.strip() for x in lines[i + 1:j] if x.strip()))
            if kind == "figure":
                html_ = (f'<figure id={ident} class={name}>{figures[name]}<figcaption><strong>Fig. {num}.</strong> {cap}'
                         f'</figcaption></figure>')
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
    return title, abstract.replace("<p>", '<p class="box">', 1), body


def toc(body):
    """[(id, title, level)] of the h2/h3 headings with ids (numbered sections only; not the citation)."""
    return [(i, re.sub(r"<[^>]+>", "", t), int(h) - 2) for h, i, t in
            re.findall(r'<h([23]) id="?([\w-]+)"?>(.*?)</h\1>', body) if i.startswith("sec-")]
