"""Proposed redesign of the blog.voyageai.com main page (user, 2026-12-16): the navbar of www.voyageai.com (its navy bar, the
green "Voyage AI" logo & its links: Docs, Blog, Company, Sign in), a navy masthead under it in the homepage's condensed
capitals, & on the light page below: no category tags, flat colors only (no gradients, glows or shadows), & more posts in
view (the newest large with the next four listed beside it, then the rest in a 3-4 column grid with dates). A fully dark
page like the homepage was tried & not wanted (user).

TEMPLATE is the new "home" template (block markup, as saved in WordPress): one Custom HTML block with the page's CSS & the
masthead, three query loops (newest; next 4;
the rest) & the site's footer part, so restoring the backed-up template undoes all of it. Posts are not affected.

    python -m ilogs_research.wp_home preview    # OUT/preview.html: the live page with its header & <main> replaced by
                                                # TEMPLATE's, rendered here from the posts' REST data as WordPress renders it
    python -m ilogs_research.wp_home preview_posts  # OUT/post_<slug>.html: live posts with the new header part
    python -m ilogs_research.wp_home apply      # backs up, then saves the shared header part (the navbar on every page,
                                                # posts too) & the "home" template
    python -m ilogs_research.wp_home restore    # puts the oldest backups of both back
"""
import base64
import glob
import json
import re
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

SITE = "https://blog.voyageai.com"
OUT = Path("/data20/chandan.singh/demos/wp/home")
TEMPLATE_ID = "fewer//home"
# the homepage's colors (www.voyageai.com, measured 2026-12-16)
NAVY, BAR, BARLINE, CREAM, GREEN = "#061621", "#001e2b", "#404f54", "#fdfeec", "#00ed64"
INK, RULE, MUTED = "#061621", "#d9dccf", "#5b6b70"
TAGLINE = "Voyage AI builds embedding models and rerankers, customized for your domain and company, for better retrieval quality."
DOCS = "https://docs.voyageai.com/"
# post categories (user, 2026-12-16): each post is Research or Product; Research = these (+ the 2023 LangChain case study,
# already Research); the rest Product (a new category; "News" is left unused)
RESEARCH_ID, NEWS_ID = 668, 103
RESEARCH_POSTS = {2831, 2753, 2162, 19}  # ilogs compression, Jev, LLMs as rerankers, Chat.LangChain case study
PRODUCT = {"name": "Product", "slug": "product"}
FONTS = ('<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
         '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@600;700&family=Geist:wght@550&display=swap">')
COND = '"Barlow Condensed", "Arial Narrow", sans-serif'  # stands in for the homepage's Söhne Schmal (a licensed font)
# the navbar's text: the free font, weight, size & spacing nearest the homepage's Söhne 500 nav, by the rendered nav words'
# widths, letter heights & ink (10 fonts x weights 500-600 x spacing x size tried, 2026-12-16): Geist 550, 16 px, -0.02em is
# within 5% on width, 1.9% on height & 1.5% on ink (Hanken Grotesk 600, the first pick, was 12% off on ink)
NAVFONT = '"Geist", "Helvetica Neue", Arial, sans-serif'

# the homepage's logo (its own SVG, drawn in currentColor; saved from www.voyageai.com) & its links
LOGO = re.sub(r'\sclass="[^"]*"', "", (OUT / "hp_logo.svg").read_text())
NAV = [("Docs", "https://docs.voyageai.com/docs/introduction"), ("Blog", "https://blog.voyageai.com/"),
       ("Company", "https://www.mongodb.com/company"), ("Careers", "https://www.voyageai.com/careers")]
CURRENT = "Blog"  # marked as the page you are on (green, with a bar on the navbar's bottom edge)
SIGN_IN = ("Sign in", "https://dash.voyageai.com/")
NAV_HTML = (f'<nav class="vb-nav" aria-label="Main"><a class="vb-logo" href="https://www.voyageai.com/">{LOGO}</a><div class="vb-links">'
            + "".join(f'<a href="{u}"' + (' aria-current="page"' if t == CURRENT else "") + f'>{t}</a>' for t, u in NAV) + f'</div><a class="vb-signin" href="{SIGN_IN[1]}">{SIGN_IN[0]}</a></nav>')

NAV_CSS = f"""
header.wp-block-template-part:has(> .vb-nav), header.wp-block-template-part:has(> .wp-block-html > .vb-nav) {{margin:0; padding:0}}
.vb-nav {{display:flex; align-items:center; gap:40px; height:65px; padding:0 24px; background:{BAR}; border-bottom:1px solid {BARLINE};
  box-sizing:border-box; font-family:{NAVFONT}; position:relative}}
.vb-nav a {{color:{CREAM}; text-decoration:none; font-size:16px; font-weight:550; letter-spacing:-.02em; line-height:24px}}
.vb-nav a:hover {{color:{GREEN}}}
.vb-nav .vb-logo {{color:{GREEN}; display:flex}}
.vb-nav .vb-logo svg {{height:36px; width:auto; display:block}}
.vb-nav .vb-links {{display:flex; gap:40px; align-self:stretch}}
.vb-nav .vb-links a {{display:flex; align-items:center; position:relative}}
.vb-nav .vb-links a[aria-current="page"] {{color:{GREEN}}}
.vb-nav .vb-links a[aria-current="page"]::after {{content:""; position:absolute; left:0; right:0; bottom:-1px; height:2px; background:{GREEN}}}
.vb-nav .vb-signin {{margin-left:auto}}
@media (max-width:640px) {{
.vb-nav {{flex-wrap:wrap; height:auto; padding:14px 20px; gap:12px 24px}}
.vb-nav .vb-links {{order:3; width:100%; gap:24px; align-self:auto}}
.vb-nav .vb-links a[aria-current="page"]::after {{bottom:-6px}}
.vb-nav .vb-logo svg {{height:30px}}}}
"""

CSS = f"""
body.home {{background:#fffff9}}
body.home footer.wp-block-template-part > .wp-block-spacer {{height:24px !important}}
body.home main.vb-home {{margin-block-start:0 !important}}
.vb-home {{--vb-pad:clamp(20px, 4vw, 56px); --vb-max:1320px; color:{INK}}}
.vb-home .vb-wrap {{max-width:var(--vb-max); margin:0 auto; padding:0 var(--vb-pad); box-sizing:content-box}}
.vb-home .vb-mast {{background:{NAVY}; color:{CREAM}; padding:clamp(22px, 2.6vw, 34px) 0}}
.vb-home .vb-mast .vb-wrap {{display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:12px 48px}}
.vb-home .vb-mast h1 {{font-family:{COND}; font-weight:700; text-transform:uppercase; letter-spacing:.5px; font-size:clamp(38px, 4.4vw, 60px);
  line-height:.92; margin:0; color:{CREAM}}}
.vb-home .vb-mast h1 em {{font-style:normal; color:{GREEN}}}
.vb-home .vb-mast p {{max-width:520px; margin:0; font-size:16px; line-height:1.5; color:rgba(253,254,236,.82)}}
.vb-home .vb-mast p a {{color:{GREEN}; text-decoration:none; white-space:nowrap}}
.vb-home .vb-mast p a:hover {{text-decoration:underline}}
.vb-home .vb-label {{font-weight:600; font-size:15px; color:{INK};
  margin:0 0 18px; padding-bottom:10px; border-bottom:1px solid {INK}}}
.vb-home .wp-block-post-template {{list-style:none; margin:0; padding:0}}
.vb-home .wp-block-post-featured-image {{margin:0; overflow:hidden; border-radius:4px; background:#e9ebe0}}
.vb-home .wp-block-post-featured-image img {{display:block; width:100% !important; height:auto !important; aspect-ratio:16/10; object-fit:cover}}
.vb-home .wp-block-post-featured-image a:hover img {{opacity:.92}}
.vb-home .wp-block-post-date {{font-size:13px; color:{MUTED}; margin:0}}
.vb-home .vb-kicker {{display:flex; align-items:center; flex-wrap:wrap; gap:0 10px}}
.vb-home .vb-kicker .wp-block-post-terms {{margin:0; font-size:13px; font-weight:600; line-height:1.4}}
.vb-home .vb-kicker .wp-block-post-terms a {{display:inline-flex; align-items:center; gap:7px; text-decoration:none; color:{INK}}}
.vb-home .vb-kicker .wp-block-post-terms a::before {{content:""; width:7px; height:7px; background:{INK}}}
.vb-home .vb-kicker .wp-block-post-terms a[href*="/category/research/"] {{color:#00684a}}
.vb-home .vb-kicker .wp-block-post-terms a[href*="/category/research/"]::before {{background:{GREEN}; outline:1px solid #00684a; outline-offset:-1px}}
.vb-home .vb-kicker .wp-block-post-terms a:hover {{text-decoration:underline; text-underline-offset:.2em}}
.vb-home .vb-kicker .wp-block-post-terms + .wp-block-post-date::before {{content:"/"; margin-right:10px; color:{RULE}}}
.vb-home .wp-block-post-title {{margin:0; font-weight:500; letter-spacing:-.01em}}
.vb-home .wp-block-post-title a {{color:{INK}; text-decoration:none}}
.vb-home .wp-block-post-title a:hover {{text-decoration:underline; text-decoration-thickness:1px; text-underline-offset:.18em}}
.vb-home .vb-top {{display:grid; grid-template-columns:minmax(0, 1.75fr) minmax(0, 1fr); gap:48px; margin:48px auto 64px}}
.vb-home .vb-feature .wp-block-post {{display:flex; flex-direction:column; gap:16px}}
.vb-home .vb-feature .wp-block-post-featured-image img {{aspect-ratio:2/1}}
.vb-home .vb-feature .wp-block-post-title {{font-size:clamp(26px, 2.6vw, 36px); line-height:1.12}}
.vb-home .vb-feature .vb-meta {{display:flex; flex-direction:column; gap:10px}}
.vb-home .vb-recent .wp-block-post {{padding:16px 0; border-bottom:1px solid {RULE}; display:flex; flex-direction:column; gap:6px}}
.vb-home .vb-recent .wp-block-post:first-child {{padding-top:0}}
.vb-home .vb-recent .wp-block-post-title {{font-size:19px; line-height:1.3}}
.vb-home .vb-all {{margin:0 auto 96px}}
.vb-home .vb-all .wp-block-post-template {{display:grid !important; grid-template-columns:repeat(auto-fill, minmax(260px, 1fr)) !important;
  gap:40px 28px !important}}
.vb-home .vb-all .wp-block-post {{display:flex; flex-direction:column; gap:12px; margin:0 !important}}
.vb-home .vb-all .wp-block-post-title {{font-size:18px; line-height:1.3}}
.vb-home .vb-all .vb-meta {{display:flex; flex-direction:column; gap:6px}}
@media (max-width:900px) {{
.vb-home .vb-top {{grid-template-columns:1fr; gap:36px; margin-top:32px}}}}
"""

HEAD = f"""<!-- wp:html -->
{FONTS}<style>{CSS}</style>
<!-- /wp:html -->"""

# the site's shared "header" part (every page & post): the homepage's navbar, with its own CSS
HEADER_PART_ID = "fewer//header"
HEADER_PART = f"""<!-- wp:html -->
{FONTS}<style>{NAV_CSS}</style>{NAV_HTML}
<!-- /wp:html -->"""

MAST_INNER = f'<h1 class="wp-block-heading">Voyage AI <em>Blog</em></h1><p>{TAGLINE} <a href="{DOCS}">Read the docs&nbsp;→</a></p>'
MAST = f"""<!-- wp:group {{"className":"vb-mast","layout":{{"type":"default"}}}} -->
<div class="wp-block-group vb-mast"><!-- wp:group {{"className":"vb-wrap","layout":{{"type":"default"}}}} -->
<div class="wp-block-group vb-wrap"><!-- wp:heading {{"level":1}} -->
<h1 class="wp-block-heading">Voyage AI <em>Blog</em></h1>
<!-- /wp:heading -->

<!-- wp:paragraph -->
<p>{TAGLINE} <a href="{DOCS}">Read the docs&nbsp;→</a></p>
<!-- /wp:paragraph --></div>
<!-- /wp:group --></div>
<!-- /wp:group -->"""


def _query(qid, per_page, offset, inner, cls, layout='{"type":"default"}'):
    q = {"queryId": qid, "query": {"perPage": per_page, "pages": 0, "offset": offset, "postType": "post", "order": "desc",
                                   "orderBy": "date", "author": "", "search": "", "exclude": [], "sticky": "", "inherit": False},
         "className": cls}
    return (f'<!-- wp:query {json.dumps(q)} -->\n<div class="wp-block-query {cls}"><!-- wp:post-template {{"layout":{layout}}} -->\n'
            f'{inner}\n<!-- /wp:post-template --></div>\n<!-- /wp:query -->')


IMG = '<!-- wp:post-featured-image {"isLink":true} /-->'
DATE = '<!-- wp:post-date {"format":"M j, Y"} /-->'
TERMS = '<!-- wp:post-terms {"term":"category"} /-->'
KICKER = (f'<!-- wp:group {{"className":"vb-kicker","layout":{{"type":"default"}}}} -->\n<div class="wp-block-group vb-kicker">{TERMS}\n\n{DATE}</div>\n'
          f'<!-- /wp:group -->')
META = lambda level: (f'<!-- wp:group {{"className":"vb-meta","layout":{{"type":"default"}}}} -->\n<div class="wp-block-group vb-meta">{KICKER}\n\n'
                      f'<!-- wp:post-title {{"level":{level},"isLink":true}} /--></div>\n<!-- /wp:group -->')
LABEL = lambda t: f'<!-- wp:paragraph {{"className":"vb-label"}} -->\n<p class="vb-label">{t}</p>\n<!-- /wp:paragraph -->'

TEMPLATE = f"""<!-- wp:template-part {{"slug":"header","theme":"fewer","tagName":"header"}} /-->

{HEAD}

<!-- wp:group {{"tagName":"main","className":"vb-home","layout":{{"type":"default"}}}} -->
<main class="wp-block-group vb-home">{MAST}

<!-- wp:group {{"className":"vb-wrap vb-top","layout":{{"type":"default"}}}} -->
<div class="wp-block-group vb-wrap vb-top"><!-- wp:group {{"className":"vb-lead","layout":{{"type":"default"}}}} -->
<div class="wp-block-group vb-lead">{LABEL("Latest")}

{_query(1, 1, 0, IMG + chr(10) + META(2), "vb-feature")}</div>
<!-- /wp:group -->

<!-- wp:group {{"className":"vb-side","layout":{{"type":"default"}}}} -->
<div class="wp-block-group vb-side">{LABEL("Recent")}

{_query(2, 4, 1, META(3), "vb-recent")}</div>
<!-- /wp:group --></div>
<!-- /wp:group -->

<!-- wp:group {{"className":"vb-wrap vb-all","layout":{{"type":"default"}}}} -->
<div class="wp-block-group vb-wrap vb-all">{LABEL("All posts")}

{_query(3, 100, 5, IMG + chr(10) + META(3), "vb-grid", '{"type":"grid","columnCount":3}')}</div>
<!-- /wp:group --></main>
<!-- /wp:group -->

<!-- wp:template-part {{"slug":"footer","theme":"fewer","tagName":"footer"}} /-->"""


def _render_main(posts, imgs):
    """TEMPLATE's <main>, rendered the way WordPress renders these blocks (for the local preview)."""
    def post(p, img=True, level=3):
        link, title = p["link"], p["title"]["rendered"]
        d = datetime.fromisoformat(p["date"])
        fig = f'<figure class="wp-block-post-featured-image"><a href="{link}">{imgs[link]}</a></figure>' if img and link in imgs else ""
        cat = ("Research", "research") if p["id"] in RESEARCH_POSTS else ("Product", "product")
        terms = f'<div class="taxonomy-category wp-block-post-terms"><a href="{SITE}/category/{cat[1]}/" rel="tag">{cat[0]}</a></div>'
        return (f'<li class="wp-block-post">{fig}<div class="wp-block-group vb-meta"><div class="wp-block-group vb-kicker">{terms}<div class="wp-block-post-date"><time datetime="{p["date"]}">'
                f'{d:%b} {d.day}, {d.year}</time></div></div><h{level} class="wp-block-post-title"><a href="{link}">{title}</a></h{level}></div></li>')
    ul = lambda items: '<ul class="wp-block-post-template">' + "".join(items) + "</ul>"
    return (f'<main class="wp-block-group vb-home"><div class="wp-block-group vb-mast"><div class="wp-block-group vb-wrap">{MAST_INNER}</div></div>'
            f'<div class="wp-block-group vb-wrap vb-top"><div class="wp-block-group vb-lead"><p class="vb-label">Latest</p><div class="wp-block-query vb-feature">{ul([post(posts[0], level=2)])}</div></div>'
            f'<div class="wp-block-group vb-side"><p class="vb-label">Recent</p><div class="wp-block-query vb-recent">{ul(post(p, img=False) for p in posts[1:5])}</div></div></div>'
            f'<div class="wp-block-group vb-wrap vb-all"><p class="vb-label">All posts</p><div class="wp-block-query vb-grid">{ul(post(p) for p in posts[5:])}</div></div></main>')


def preview():
    page = (OUT / "blog_snapshot.html").read_text()
    posts = json.loads((OUT / "posts.json").read_text())
    posts.sort(key=lambda p: p["date"], reverse=True)
    imgs = {}
    for li in re.findall(r'<li class="wp-block-post.*?</li>', page, re.S):
        m, im = re.search(r'<a href="([^"]+)"', li), re.search(r"<img[^>]*>", li)
        if m and im:
            imgs[m.group(1)] = re.sub(r'\sstyle="[^"]*"', "", im.group(0))
    page = _with_header(page)
    page = re.sub(r"<main\b.*?</main>", lambda _: _render_main(posts, imgs), page, count=1, flags=re.S)
    page = page.replace("</head>", f"<style>{CSS}</style></head>", 1)
    if not re.search(r'<body class="[^"]*\bhome\b', page):  # the main page's body has the "home" class in WordPress
        page = re.sub(r'<body class="', '<body class="home ', page, count=1)
    (OUT / "preview.html").write_text(page)
    print("wrote", OUT / "preview.html", f"({len(posts)} posts, {len(imgs)} images)")


def _with_header(page):
    """The page with its header part replaced by HEADER_PART, as WordPress renders it (the html block's content as is)."""
    body = HEADER_PART.replace("<!-- wp:html -->", "").replace("<!-- /wp:html -->", "").strip()
    return re.sub(r'<header class="wp-block-template-part">.*?</header>', lambda _: f'<header class="wp-block-template-part">{body}</header>',
                  page, count=1, flags=re.S)


POSTS = ["https://blog.voyageai.com/2026/12/15/way-faster-lossless-compression-with-llms/",
         "https://blog.voyageai.com/2026/10/27/how-to-create-your-own-jev-using-voyage-models/"]


def preview_posts():
    """OUT/post_<slug>.html: live posts (the two restyled ones & the oldest, which has the theme's plain layout) with HEADER_PART."""
    posts = json.loads((OUT / "posts.json").read_text())
    urls = POSTS + [min(posts, key=lambda p: p["date"])["link"]]
    for u in urls:
        page = urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=60).read().decode()
        slug = [x for x in u.rstrip("/").split("/") if x][-1]
        (OUT / f"post_{slug}.html").write_text(_with_header(page))
        print("wrote", OUT / f"post_{slug}.html")


def _api(path, data=None):
    auth = (Path.home() / ".ilogs_wp_auth").read_text().strip()
    hdr = {"Authorization": "Basic " + base64.b64encode(auth.encode()).decode(), "Content-Type": "application/json", "User-Agent": "ilogs-draft"}
    req = urllib.request.Request(f"{SITE}/wp-json/wp/v2/{path}", data=None if data is None else json.dumps(data).encode(), headers=hdr,
                                 method="GET" if data is None else "POST")
    return json.loads(urllib.request.urlopen(req, timeout=120).read())


def _backup():
    cur = _api(f"templates/{TEMPLATE_ID}?context=edit")
    bk = OUT / f"backup_template_home_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.json"
    bk.write_text(json.dumps(cur))
    return cur, bk


def _backup_header():
    cur = _api(f"template-parts/{HEADER_PART_ID}?context=edit")
    bk = OUT / f"backup_part_header_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.json"
    bk.write_text(json.dumps(cur))
    return cur, bk


def apply():
    """Saves the shared header (the navbar on every page) & the main page's template, each backed up first."""
    _, bkh = _backup_header()
    r = _api(f"template-parts/{HEADER_PART_ID}", {"content": HEADER_PART})
    print(f"header part saved ({len(HEADER_PART)} chars), kept as sent: {r['content']['raw'] == HEADER_PART}; backup {bkh}")
    cur, bk = _backup()
    r = _api(f"templates/{TEMPLATE_ID}", {"content": TEMPLATE})
    print(f"home template saved ({len(TEMPLATE)} chars), kept as sent: {r['content']['raw'] == TEMPLATE}; backup {bk}")


def apply_categories():
    """Creates Product (if missing) & sets each post to Research or Product, saving every post's old categories first."""
    cats = _api("categories?per_page=100&_fields=id,name,slug")
    prod = next((c for c in cats if c["slug"] == PRODUCT["slug"]), None) or _api("categories", PRODUCT)
    posts = _api("posts?per_page=100&context=edit&_fields=id,categories,status")
    bk = OUT / f"backup_post_categories_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.json"
    bk.write_text(json.dumps({p["id"]: p["categories"] for p in posts}))
    for p in posts:
        want = [RESEARCH_ID] if p["id"] in RESEARCH_POSTS else [prod["id"]]
        if p["categories"] != want:
            r = _api(f"posts/{p['id']}", {"categories": want})
            assert r["status"] == p["status"] and r["categories"] == want
    print(f"categories set: {len(RESEARCH_POSTS)} Research, {len(posts) - len(RESEARCH_POSTS)} Product (id {prod['id']}); backup {bk}")


def restore():
    first = json.loads(Path(sorted(glob.glob(str(OUT / "backup_template_home_*.json")))[0]).read_text())
    _backup()
    r = _api(f"templates/{TEMPLATE_ID}", {"content": first["content"]["raw"]})
    print("home template restored from the first backup:", r["content"]["raw"] == first["content"]["raw"])
    firsth = json.loads(Path(sorted(glob.glob(str(OUT / "backup_part_header_*.json")))[0]).read_text())
    _backup_header()
    r = _api(f"template-parts/{HEADER_PART_ID}", {"content": firsth["content"]["raw"]})
    print("header part restored from the first backup:", r["content"]["raw"] == firsth["content"]["raw"])


if __name__ == "__main__":
    {"preview": preview, "preview_posts": preview_posts, "apply": apply, "apply_categories": apply_categories, "restore": restore}[sys.argv[1]]()
