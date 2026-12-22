"""Port the built blog post (index.html) to WordPress block markup for blog.voyageai.com (user, 2026-12-15).

Text (headings with their anchors, paragraphs, lists, the BibTeX) becomes native blocks, so it reads in the blog's own type
& can be edited in the WordPress editor. Figures, the collapsed sections & the footnotes become Custom HTML blocks that
keep the post's interactive charts & styling: the post's CSS (reports/theme.css + its inline style) is rescoped under one
wrapper class (.ilogs-wp), so it cannot restyle the rest of the blog. The page-level helpers (baseline hover cards, opening
a collapsed section when a link points into it) go in the last block; the floating side table of contents is left out.

    python -m ilogs_research.wp_post build      # writes OUT/blocks.html (the post content) & OUT/preview.html
    python -m ilogs_research.wp_post draft      # creates or updates ONE draft post through the REST API (never publishes)
Run from research/compress after building index.html. `draft` reads "user:application-password" from ~/.ilogs_wp_auth
and keeps the draft's id in OUT/draft.json so later runs update the same draft.
"""
import html as H
import json
import re
import sys
from pathlib import Path

POST = Path("index.html")
THEME = Path("reports/theme.css")
OUT = Path("/data20/chandan.singh/demos/wp")
SITE = "https://blog.voyageai.com"
BYLINE = "Voyage AI team (led by Chandan Singh & Sahil Verma)"  # user, 2026-12-15
AUTHOR_URLS = {"Chandan Singh": "https://x.com/csinva", "Sahil Verma": "https://x.com/Sahil1V"}  # their X profiles (user)
BYLINE_HTML = BYLINE.replace("&", "&amp;")
for _a, _u in AUTHOR_URLS.items():
    BYLINE_HTML = BYLINE_HTML.replace(_a, f'<a class="ilogs-author" href="{_u}">{_a}</a>')
DATE = "2026-12-15T00:00:00"  # the post date, site time (America/Los_Angeles) (user)
CODE_URL = "https://github.com/voyage-ai/ilogs"
TEXT_BASIS, RIGHT_BASIS = "738px", "4%"  # the GitHub post's text width (user: widths & sizes as there)  # the post's columns (theme: 35% / 55% / 30%, ~540 px of text at 1280 px): the
# middle one, title & text, a little wider (user), the empty right one narrower; same in the header & body rows
AUTHOR_ID = 241881916
# the theme's font-size presets (blog.voyageai.com, 2026-12-15) times 0.92
PRESETS = ("--wp--preset--font-size--small:clamp(0.759rem, 0.759rem + ((1vw - 0.2rem) * 0.515), 0.9775rem);"
           "--wp--preset--font-size--medium:clamp(0.92rem, 0.92rem + ((1vw - 0.2rem) * 0.541), 1.15rem);"
           "--wp--preset--font-size--large:clamp(1.61rem, 1.61rem + ((1vw - 0.2rem) * 0.541), 1.84rem);"
           "--wp--preset--font-size--x-large:clamp(2.3rem, 2.3rem + ((1vw - 0.2rem) * 1.082), 2.76rem);"
           "--wp--preset--font-size--huge:38.64px")  # the "Voyage AI" account that owns the blog's other posts, so the page matches them
SCOPE = ".ilogs-wp"
# green look (user, 2026-12-15: "all the blues to greens, fairly dark, to match the MongoDB theme"; then "keep the
# green"): each blue of the post maps to a green of about the same step; the main blue becomes MongoDB's forest green
# #00684A. `--blue` keeps the post's original blues.
GREEN = {"#1864ab": "#00684a", "#145591": "#005239", "#1c7ed6": "#00875a", "#1b5fb0": "#00704f", "#3987e5": "#1f9a64",
         "#0550ae": "#00684a", "#0a3069": "#023430", "#4dabf7": "#3dbb7f", "#74b3ef": "#6fc39a", "#a5c8ec": "#a6d8bd",
         "#e7f1fb": "#e6f4ec", "#eef4fd": "#edf7f1", "#eef3fa": "#eef6f1", "#dfe7f1": "#dde9e2",
         "rgba(28,126,214,": "rgba(0,135,90,",
         # the blue-grey surfaces: the abstract & BibTeX boxes & their borders, the code badge (navy, also the title's
         # color) & its repo text
         "#f6f9fa": "#f1f7f3", "#f6f8fa": "#f1f7f3", "#cbd8de": "#c4dccf", "#d6e0e4": "#d3e5da", "#182e3b": "#023430",
         "#c3d3db": "#b5d3c3"}


def recolor(text):
    for a, b in GREEN.items():
        text = re.sub(re.escape(a), b, text, flags=re.I)
    return text
FONTS = '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Lato:ital,wght@0,400;0,700;0,900;1,400&display=swap">'
ROOT_DROP = ("margin", "padding", "max-width", "width", "min-height", "background", "font-size", "line-height", "color")


# ---------- CSS: rescope every rule under SCOPE ----------
def _scope_selector(sel):
    sel = sel.strip()
    if not sel:
        return sel
    m = re.match(r"^(html|body|:root|article)(?![\w-])\s*(.*)$", sel, re.S)
    if m:
        return (SCOPE + (" " + m.group(2) if m.group(2) and not m.group(2)[0] in ">+~.:[#" else m.group(2))).strip()
    return f"{SCOPE} {sel}"


def scope_css(css):
    import tinycss2
    out = []

    def rules(nodes, depth=0):
        for r in nodes:
            if r.type == "qualified-rule":
                sels = [_scope_selector(s) for s in tinycss2.serialize(r.prelude).split(",")]
                body = tinycss2.serialize(r.content)
                if all(s == SCOPE for s in sels):  # the page's html/body/article rule: keep its fonts & variables, not its box
                    decls = [d for d in tinycss2.parse_declaration_list(r.content, skip_whitespace=True, skip_comments=True)
                             if d.type == "declaration" and not (d.lower_name.startswith(ROOT_DROP) and not d.lower_name.startswith("--"))]
                    body = ";".join(f"{d.name}:{tinycss2.serialize(d.value).strip()}" + (" !important" if d.important else "")
                                    for d in decls)
                out.append(",".join(sels) + "{" + body + "}")
            elif r.type == "at-rule":
                kw = r.lower_at_keyword
                if kw in ("media", "supports", "container") and r.content is not None:
                    out.append(f"@{r.at_keyword}{tinycss2.serialize(r.prelude)}{{")
                    rules(tinycss2.parse_rule_list(r.content, skip_whitespace=True, skip_comments=True), depth + 1)
                    out.append("}")
                elif kw == "import":
                    continue
                else:  # font-face, keyframes: global by nature
                    out.append(tinycss2.serialize([r]))

    rules(tinycss2.parse_stylesheet(css, skip_whitespace=True, skip_comments=True))
    return "\n".join(out)


# ---------- blocks ----------
def _attrs(d):
    return (" " + json.dumps(d, separators=(",", ":"))) if d else ""


def para(inner):
    return f"<!-- wp:paragraph -->\n<p>{inner}</p>\n<!-- /wp:paragraph -->"


def heading(level, inner, anchor):
    a = {"level": level} if level != 2 else {}
    if anchor:
        a["anchor"] = anchor
    idattr = f' id="{anchor}"' if anchor else ""
    return f'<!-- wp:heading{_attrs(a)} -->\n<h{level} class="wp-block-heading"{idattr}>{inner}</h{level}>\n<!-- /wp:heading -->'


def listblock(items, ordered=False):
    tag = "ol" if ordered else "ul"
    lis = "".join(f"<!-- wp:list-item -->\n<li>{i}</li>\n<!-- /wp:list-item -->\n" for i in items)
    return f'<!-- wp:list{_attrs({"ordered": True} if ordered else {})} -->\n<{tag} class="wp-block-list">{lis}</{tag}>\n<!-- /wp:list -->'


def code(text):
    return f'<!-- wp:code -->\n<pre class="wp-block-code"><code>{H.escape(text)}</code></pre>\n<!-- /wp:code -->'


def htmlblock(inner):
    return f'<!-- wp:html -->\n<div class="ilogs-wp">{inner}</div>\n<!-- /wp:html -->'


def inner(el):
    s = el.decode_contents().strip()
    return re.sub(r"\s*\n\s*", " ", s)


def build():
    from bs4 import BeautifulSoup
    page = POST.read_text()
    soup = BeautifulSoup(page, "html.parser")
    head_css = "\n".join(s.string or "" for s in soup.head.find_all("style"))
    css = scope_css(THEME.read_text() + "\n" + head_css)
    art = soup.find("article")
    side_toc = str(soup.select_one(".side-toc"))  # the floating contents: moved into the theme's left column (below)
    for s in soup.find_all("script"):
        if ".side-toc" in (s.string or ""):
            s.decompose()
    for n in soup.select(".side-toc"):
        n.decompose()
    blocks, globals_, title = [], [], None
    nonlocal_byline = []
    # figures are as wide as the text; the text column is a little wider than the theme's on desktop (the theme stacks
    # the columns below 782 px, left alone); these rules only load on this post's page
    style = (f"{FONTS}<style>{css}\n{SCOPE} figure{{margin:1.2rem 0}}\n"
             f"{SCOPE} > figure, {SCOPE} > details {{box-sizing:border-box; width:100%; max-width:100%}}\n"
             f"@media (min-width:782px) {{"
             f".wp-block-columns:has(.wp-block-post-content, .wp-block-post-terms) > .wp-block-column:nth-child(2) {{flex:0 1 {TEXT_BASIS} !important}}\n"
             f".wp-block-columns:has(.wp-block-post-content, .wp-block-post-terms) > .wp-block-column:nth-child(3) {{flex-basis:{RIGHT_BASIS} !important}}}}\n"
             # the byline runs as one line of text ("By Voyage AI team, led by ..."), the date under it without the dot
             f".wp-block-group:has(> .wp-block-group > .wp-block-post-author-name) {{flex-direction:column; align-items:flex-start; gap:.15rem}}\n"
             f".wp-block-group:has(> .wp-block-group > .wp-block-post-author-name) > p {{display:none}}\n"
             f".wp-block-group:has(> .wp-block-post-author-name) {{display:block}}\n"
             f".wp-block-group:has(> .wp-block-post-author-name) > * {{display:inline}}\n"
             f".ilogs-code {{margin-top:.5rem}}\n"
             # the theme's title row (tag, title, byline, the line under it) is hidden once the script below has moved the
             # byline into the body's left column; the title is in the abstract box (user)
             f"html.ilogs-moved .wp-block-group:has(> .wp-block-columns .wp-block-post-terms) {{display:none}}\n"
             f".wp-block-post-terms {{display:none}}\n"
             f".ilogs-side {{margin-top:.6rem}}\n"
             f"a.ilogs-author {{color:inherit !important; text-decoration:underline solid currentColor; text-decoration-thickness:.3px; text-underline-offset:.25em}}\n"  # as the post's other links

             # the byline block centers its content at most 620 px wide: once moved, it starts at the column's left edge at any
             # width (it drifted right on stacked screens wider than 620 px; user)
             f".wp-block-column > .wp-block-template-part:has(.wp-block-post-author-name) .wp-block-group {{max-width:none !important; margin-left:0 !important; margin-right:0 !important}}\n"
             # no "Tags:" label above the comments (the post has no tags; user)
             f".wp-block-columns:has(.comment-respond, .wp-block-post-comments-form) > .wp-block-column:first-child > .wp-block-group.is-vertical {{display:none}}\n"
             f".ilogs-side li {{text-align:left; hyphens:manual; -webkit-hyphens:manual}} .ilogs-side .gh {{white-space:nowrap}}\n"
             # wide screens (user: the text looked off-center): the text column is centered on the page, as on the GitHub
             # post, with the byline, badge & contents in a fixed-width sidebar right next to it, & the side columns kept
             # equal so the centering holds; the text narrows a little (to ~660 px at 1280) before the layout falls back
             # to the theme's columns below 1180 px. The comments row below the post uses the same grid, so its form
             # lines up with the text
             f"@media (min-width:1180px) {{"
             f".wp-block-columns:has(> .wp-block-column > .wp-block-post-content), .wp-block-columns:has(.comment-respond, .wp-block-post-comments-form) "
             f"{{display:grid !important; grid-template-columns:minmax(236px, 1fr) minmax(0, 738px) minmax(236px, 1fr); column-gap:48px !important}}\n"
             f".wp-block-columns:has(> .wp-block-column > .wp-block-post-content) > .wp-block-column, "
             f".wp-block-columns:has(.comment-respond, .wp-block-post-comments-form) > .wp-block-column {{min-width:0; max-width:none !important}}\n"
             f".wp-block-columns:has(> .wp-block-column > .wp-block-post-content) > .wp-block-column:first-child, "
             f".wp-block-columns:has(.comment-respond, .wp-block-post-comments-form) > .wp-block-column:first-child "
             f"{{justify-self:end; width:100%; max-width:260px !important}}\n"
             f".wp-block-column > .wp-block-template-part:has(.wp-block-post-author-name) {{padding-right:0}}}}\n"
             # inline code (the name ilogs): only a font change, in the text's color & weight (user, 2026-12-15)
             f".wp-block-post-content :not(pre) > code {{color:inherit !important; font-weight:400 !important; background:none !important;"
             f" border:0 !important; padding:0 !important; font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace !important; font-size:.95em !important}}\n"
             f".wp-block-column > .wp-block-template-part:has(.wp-block-post-author-name) {{padding-right:2.5rem}}\n"
             f".ilogs-side .side-toc {{position:static; display:none; width:auto; max-height:none; margin-top:1.6rem}}\n"
             f"@media (min-width:782px) {{.ilogs-side {{position:sticky; top:calc(var(--wp-admin--admin-bar--height, 0px) + 1.5rem);"
             f" max-height:calc(100vh - 3rem); overflow-y:auto; padding-right:1rem}}\n"
             f".ilogs-side .side-toc {{display:block}}\n"
             f"html.ilogs-moved {SCOPE} .abstract .cta-row {{display:none}}\n"
             # the title on one line, sized to the box
             f"{SCOPE} .abstract {{container-type:inline-size}}\n"
             f"{SCOPE} .abstract h1 {{white-space:nowrap; font-size:min(1.85rem, 5.3cqi); margin-top:0}}}}\n"
             f".wp-block-post-content > p, .wp-block-post-content li {{text-align:justify; hyphens:auto; -webkit-hyphens:auto}}\n"
             f"{SCOPE} pre.bib {{margin-top:.4rem; overflow-x:auto; border-left:1px solid rgb(216, 216, 210)}}\n"
             f"{SCOPE} pre.bib code, {SCOPE} pre.bib span {{background:none; border:0; padding:0; border-radius:0; font-size:inherit}}\n"
             # less space between the site's header & the post (the theme's spacer, this page only)
             f"header.wp-block-template-part > .wp-block-spacer {{height:8px !important}}\n"
             # & less space above the site's footer (the theme's spacer, this page only; user)
             f"footer.wp-block-template-part > .wp-block-spacer {{height:24px !important}}\n"
             # everything in the post a little smaller (user), by 0.92: the text (the theme's fluid size, measured
             # 2026-12-15: 0.875rem at 390 px up to 1.1rem from 1024 px), & the theme's size presets (headings, title,
             # byline) in the post's title row & body only, so the site's header & navigation keep their size
             # the body's sizes & spacing as on the GitHub post (user, 2026-12-15): 15 px text at 1.5 line height,
             # 18.4 / 16 px section & subsection headings, ~10 px between paragraphs
             f".wp-block-post-content {{font-size:15px !important; line-height:1.5}}\n"
             f".wp-block-post-content > * {{margin-block-start:.65rem !important; margin-block-end:0}}\n"
             f".wp-block-post-content > h2 {{font-size:1.15rem !important; line-height:1.5; font-weight:700; letter-spacing:0; margin-block-start:1.2rem !important}}\n"
             f".wp-block-post-content > h3 {{font-size:1rem !important; line-height:1.5; font-weight:700; letter-spacing:0; margin-block-start:1rem !important}}\n"
             f".wp-block-post-content > :is(h2, h3) + * {{margin-block-start:.45rem !important}}\n"
             f".wp-block-post-content > :first-child {{margin-block-start:0 !important}}\n"
             f"main, .wp-block-columns:has(.wp-block-post-terms) {{{PRESETS}}}\n"
             # wide tables & the BibTeX scroll inside their box on phones (the code rule is the one style outside SCOPE;
             # it only loads on this post's page)
             f"{SCOPE} section.footnotes {{font-size:.9rem}}\n{SCOPE} table.abl {{display:block; overflow-x:auto; max-width:100%}}\npre.wp-block-code {{overflow-x:auto}}</style>")
    first_html = [True]

    def H_(x):  # the first Custom HTML block also carries the stylesheet
        if first_html[0]:
            first_html[0] = False
            return htmlblock(style + x)
        return htmlblock(x)

    for el in art.find_all(recursive=False):
        name, cls = el.name, el.get("class") or []
        if name == "header":
            title = el.find("h1").get_text(" ", strip=True)
            by = el.find("p", class_="byline")
            # the theme's left column reads "By <owner account> · date" under the tag; on this post's page only, the owner's
            # name ("Voyage AI") becomes BYLINE & the post's code badge goes right under it (user)
            badge = str(by.find("a", class_="gh"))
            moved = f'<div class="ilogs-wp ilogs-side"><div class="ilogs-code">{badge}</div>{side_toc}</div>'
            # on this post's page only: the owner's name ("Voyage AI") becomes BYLINE; the byline & date, the code badge
            # & the post's contents (the section in view highlighted) go to the top of the body's left column, which
            # stays in view while reading (user)
            nonlocal_byline.append("""<script>(()=>{const f=()=>{
document.querySelectorAll('.wp-block-post-author-name').forEach(e=>e.innerHTML=%s);
const a=document.querySelector('.wp-block-post-author-name'), tp=a&&a.closest('.wp-block-template-part'),
  body=document.querySelector('.wp-block-post-content'), row=body&&body.closest('.wp-block-columns'),
  left=row&&row.querySelector(':scope > .wp-block-column');
if(!tp||!left||left.querySelector('.ilogs-side')) return;
left.insertAdjacentHTML('afterbegin',%s); const side=left.querySelector('.ilogs-side'); left.prepend(tp); document.documentElement.classList.add('ilogs-moved');
const links=[...side.querySelectorAll('.side-toc a')], heads=links.map(x=>document.getElementById(x.getAttribute('href').slice(1)));
const mark=()=>{let k=-1; const y=innerHeight*0.3; heads.forEach((h,i)=>{if(h&&h.getBoundingClientRect().top<y) k=i;});
  if(innerHeight+scrollY>=document.documentElement.scrollHeight-2) k=heads.length-1;
  links.forEach((x,i)=>x.classList.toggle('active',i===k));};
addEventListener('scroll',mark,{passive:true}); addEventListener('resize',mark); mark();};
document.readyState==='loading'?document.addEventListener('DOMContentLoaded',f):f()})()</script>""" % (json.dumps(BYLINE_HTML), json.dumps(moved)))
            # no "Tags:" label under the post (it has no tags; user): the theme's group holding that label is hidden, found by
            # its text, so it works whether or not a comment form shares its row (a draft's preview has none)
            nonlocal_byline.append("<script>(()=>{const f=()=>document.querySelectorAll('p').forEach(p=>{if(p.textContent.trim()==='Tags:'&&!p.closest('.wp-block-post-content')){const g=p.closest('.wp-block-group')||p;g.style.display='none';"
                                   # its row (the comment row, with a line above it) goes too when nothing in it shows (a draft's preview has no form)
                                   "const row=g.closest('.wp-block-columns');if(row&&!row.innerText.trim()&&!row.querySelector('form,iframe')){const o=row.closest('.wp-block-group')||row;(o.querySelector('.wp-block-post-content')?row:o).style.display='none'}}});"
                                   "document.readyState==='loading'?document.addEventListener('DOMContentLoaded',f):f()})()</script>")
            # the abstract box as on the GitHub post (summary, bullets, Fig. 1, the contents in a row), less the title &
            # byline, which the theme shows
            by.decompose()
            blocks.append(H_(str(el)))
        elif name in ("h2", "h3", "h4"):
            blocks.append(heading(int(name[1]), inner(el), el.get("id")))
        elif name == "p":
            blocks.append(para(inner(el)))
        elif name in ("ul", "ol"):
            blocks.append(listblock([inner(li) for li in el.find_all("li", recursive=False)], ordered=name == "ol"))
        elif name == "pre" and "bib" in cls:  # the BibTeX keeps its highlighting, right under its one-line intro
            if blocks and blocks[-1].startswith("<!-- wp:paragraph"):
                intro = re.search(r"<p>(.*)</p>", blocks.pop(), re.S).group(0)
            else:
                intro = ""
            blocks.append(H_(intro + str(el)))
        elif name == "pre":
            blocks.append(code(el.get_text().replace("\t", "  ")))  # the theme shows tabs very wide
        elif name in ("figure", "details", "section", "table", "div"):
            if name == "div" and el.get("id") == "bcard":
                globals_.append(str(el))
                continue
            blocks.append(H_(str(el)))
        elif name == "script":
            globals_.append(str(el))
        else:
            blocks.append(H_(str(el)))
    if not any('id="bcard"' in g for g in globals_):
        b = soup.find(id="bcard")
        globals_.insert(0, str(b) if b else '<div id="bcard" class="bcard" hidden></div>')
    for s in soup.find_all("script"):  # page scripts outside the article (hover cards, opening collapsed sections)
        if s.find_parent("article") is None and s.string and ".side-toc" not in s.string:
            globals_.append(str(s))
    blocks.append(H_("".join(nonlocal_byline + globals_)))
    content = "\n\n".join(blocks)
    if "--blue" not in sys.argv:
        content = recolor(content)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "blocks.html").write_text(content)
    (OUT / "title.txt").write_text(title)
    print(f"wrote {OUT / 'blocks.html'}: {len(blocks)} blocks, {len(content) / 1e3:.0f} KB; title: {title}")
    return title, content


def preview(template_url=f"{SITE}/2026/11/18/wayfinder-code-search/"):
    """A local look at the draft: a real published post's page with its body swapped for ours (the theme's CSS is live)."""
    import urllib.request
    title, content = build()
    req = urllib.request.Request(template_url, headers={"User-Agent": "Mozilla/5.0"})
    page = urllib.request.urlopen(req, timeout=30).read().decode("utf-8")
    body = re.sub(r"<!-- /?wp:[^>]*-->", "", content)
    m = re.search(r'(<div[^>]*class="[^"]*entry-content[^"]*"[^>]*>)', page)
    assert m, "entry-content not found in the template page"
    start = m.end()
    # the template's own body ends before its first sharing/related block or the closing of entry-content
    end_m = re.search(r'<div[^>]*class="[^"]*(sharedaddy|jp-relatedposts|wp-block-jetpack)', page[start:])
    end = start + (end_m.start() if end_m else page[start:].index("</div>"))
    page = page[:start] + body + page[end:]
    page = re.sub(r"<title>.*?</title>", f"<title>{H.escape(title)}</title>", page, flags=re.S)
    page = re.sub(r'(<h1[^>]*>).*?(</h1>)', lambda mm: mm.group(1) + H.escape(title) + mm.group(2), page, count=1, flags=re.S)
    page = re.sub(r'(wp-block-post-date[^>]*><time[^>]*>)[^<]*', r'\1December 15, 2026', page)
    (OUT / "preview.html").write_text(page)
    print("wrote", OUT / "preview.html")


def draft():
    """Create, or update, ONE draft. status is always 'draft': nothing is published & no other post is touched."""
    import base64
    import urllib.request
    title, content = build()
    auth = (Path.home() / ".ilogs_wp_auth").read_text().strip()
    hdr = {"Authorization": "Basic " + base64.b64encode(auth.encode()).decode(), "Content-Type": "application/json",
           "User-Agent": "ilogs-draft"}
    state = OUT / "draft.json"
    pid = json.loads(state.read_text())["id"] if state.exists() else None
    if pid:  # refuse to touch it unless it is still our draft
        req = urllib.request.Request(f"{SITE}/wp-json/wp/v2/posts/{pid}?context=edit&_fields=id,status,title", headers=hdr)
        cur = json.loads(urllib.request.urlopen(req, timeout=60).read())
        # a scheduled post ("future") is turned back into a draft only when asked (--unschedule; user, 2026-12-15)
        ok = ("draft", "future") if "--unschedule" in sys.argv else ("draft",)
        assert cur["status"] in ok, f"post {pid} is {cur['status']}, not a draft: not touching it (--unschedule for a scheduled one)"
    body = json.dumps({"title": title, "content": content, "status": "draft", "author": AUTHOR_ID, "date": DATE}).encode()
    url = f"{SITE}/wp-json/wp/v2/posts" + (f"/{pid}" if pid else "")
    req = urllib.request.Request(url, data=body, headers=hdr, method="POST")
    r = json.loads(urllib.request.urlopen(req, timeout=120).read())
    assert r["status"] == "draft", r["status"]
    state.write_text(json.dumps({"id": r["id"], "link": r["link"]}))
    raw = r["content"]["raw"] if isinstance(r["content"], dict) and "raw" in r["content"] else None
    kept = None if raw is None else (raw == content)
    print(f"draft {r['id']} ({r['status']}): {SITE}/wp-admin/post.php?post={r['id']}&action=edit ; content kept as sent: {kept}")


if __name__ == "__main__":
    {"build": build, "preview": preview, "draft": draft}[sys.argv[1] if len(sys.argv) > 1 else "build"]()
