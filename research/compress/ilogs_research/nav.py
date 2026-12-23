"""The navbar shared by the blog posts, the posts index and the docs (user, 2026-12-23): one row with the logo, Blog, Docs and GitHub, and a
quieter second row with the pages of the current section (not on the posts index: user, 2026-12-23). Plain text links in the posts' theme; the current page is underlined in green.

    bar("classify", root="../..")      the classify post; root: relative path from the page's folder to the repo root
    bar("blog", root="..")             the posts index
    bar("docs:python", root="..")      a docs page

Used by report_00.py, classify/report_01.py, search/post.py, reports/make_index.py and docs/build.py (loaded by path outside this package).
It carries its own <style>, so it looks the same whatever the page's CSS, and it sits outside <article>, so the WordPress port leaves it out.
"""
POSTS = [("compress", "Compression"), ("classify", "Classification")]  # the published posts; a draft shows its own name only on itself
DRAFTS = {"search": "Search (draft)"}
DOCS = [("index", "Overview"), ("compress", "Compress"), ("classify", "Classify"), ("cli", "CLI"), ("python", "Python")]
REPO = "https://github.com/voyage-ai/ilogs"
MARK = ('<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49'
        '-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 '
        '0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56'
        '.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"/></svg>')
CSS = """
html {overflow-x:clip}
.site {margin:0 calc(50% - 50vw) 1.9rem; background:#fff; font:400 15px/1.3 Lato, system-ui, sans-serif}
.site > div {border-bottom:1px solid #d8d8d2}
.site > div + div {border-color:#ecece7}
.site .in {display:flex; align-items:center; gap:28px; max-width:1400px; margin:0 auto; padding:0 24px; box-sizing:border-box}
.site a {display:inline-flex; align-items:center; color:#3d3d38; text-decoration:none; white-space:nowrap}
.site a:hover {color:#00684a; text-decoration:none}
.site a:focus-visible {outline:2px solid #00684a; outline-offset:3px}
.site .top a.sec {height:58px; font-size:16px; box-shadow:none}
.site .top a.sec[aria-current] {color:#023430; font-weight:700}
.site .logo {margin-right:6px}
.site .logo img {display:block; height:30px; width:auto}
.site .code {margin-left:auto; gap:9px; padding:9px 15px; border-radius:6px; background:#023430; color:#fff; font-weight:700}
.site .code:hover {background:#00684a; color:#fff}
.site .code svg {width:20px; height:20px; fill:currentColor}
.site .pages .in {gap:24px; overflow-x:auto; scrollbar-width:none}
.site .pages a {height:40px; font-size:14px; color:#6b6b64; box-shadow:inset 0 -2px transparent}
.site .pages a:hover {color:#00684a}
.site .pages a[aria-current] {color:#00684a; box-shadow:inset 0 -2px #00684a}
@media (max-width:600px) {.site .in {gap:20px; padding:0 16px} .site .code {padding:8px 11px} .site .pages .in {gap:20px}}
"""
# the posts: the bar replaces the padding above it and the Code badges in the byline and the sidebar
POST_CSS = """
body {padding-top:0 !important}
.side-col .gh, .abstract .byline .gh, header > .gh {display:none !important}
.side-sticky .side-toc {margin-top:1.2rem}
"""


def bar(page, root):
    section, _, doc = page.partition(":")
    docs = section == "docs"
    cur = ' aria-current="page"'
    here = ' aria-current="true"'
    if docs:
        pages = [(f"{k}.html", t, k == doc) for k, t in DOCS]
    else:
        posts = POSTS + [(k, t) for k, t in DRAFTS.items() if k == page]
        pages = [(f"{root}/research/{k}/index.html", t, k == page) for k, t in posts]
    links = "".join(f'<a href="{h}"{cur if on else ""}>{t}</a>' for h, t, on in pages)
    return (f'<style>{CSS}{"" if docs else POST_CSS}</style>\n<nav class="site" aria-label="Site">'
            f'<div class="top"><div class="in"><a class="logo" href="{root}/docs/index.html"><img src="{root}/docs/assets/logo.svg" alt="ilogs"></a>'
            f'<a class="sec" href="{root}/research/index.html"{"" if docs else cur if page == "blog" else here}>Blog</a>'
            f'<a class="sec" href="{root}/docs/index.html"{here if docs else ""}>Docs</a>'
            f'<a class="code" href="{REPO}">{MARK}GitHub</a></div></div>'
            + ("" if page == "blog" else f'<div class="pages"><div class="in">{links}</div></div>') + "</nav>")
