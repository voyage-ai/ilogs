"""Give another blog.voyageai.com post the full look of the ilogs post (user, 2026-12-15: "I want all of it"), without
changing its text or blocks.

One Custom HTML block (fonts, a <style> & a script), put first in the post's content between MARK comments, so it can be
replaced or removed exactly; the rest of the content stays byte-for-byte as it was. In the reader's browser the script:
puts the title & the post's first paragraph (its summary) in the green abstract box, with the sections in a row under them
(phones); lists the post's headings in the side contents (the section in view highlighted), with the byline & date above them
in the left column, which stays in view; & hides the theme's title row. The CSS: the ilogs post's own rules for the box &
the contents (reports/theme.css & the post's style, scoped as in wp_post & recolored green), & its page layout (text column
centered at 738 px, 15 px text, smaller headings, justified; less space under the header & above the footer; no "News"
tag or empty "Tags:" row; plain monospace inline code). Without the script the post shows as before, only restyled.

    python -m ilogs_research.wp_restyle preview <post-url>      # OUT/preview_<slug>.html: the live page with the block added
    python -m ilogs_research.wp_restyle apply <post-id>         # saves the content with the block (status, date, author kept)
    python -m ilogs_research.wp_restyle remove <post-id>
Each apply/remove first saves the post's current state (context=edit) to OUT/backup_<id>_<UTC time>.json.
"""
import base64
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

from ilogs_research import wp_post as W

SITE = W.SITE
OUT = Path("/data20/chandan.singh/demos/wp/restyle")
MARK = ("<!-- ilogs-style:start -->", "<!-- ilogs-style:end -->")
KEEP = ("abstract", "box", "contents", "cta-row", "side-toc", ".gh")  # the ilogs post's rules kept: the box & the contents


def post_css():
    """The ilogs post's scoped rules for the root, the abstract box & the contents (from its built page, as wp_post scopes them)."""
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(W.POST.read_text(), "html.parser")
    css = W.scope_css(W.THEME.read_text() + "\n" + "\n".join(s.string or "" for s in soup.head.find_all("style")))
    import tinycss2

    def keep(nodes):  # whole parsed rules: the root rule & those for the box & the contents, inside @media too
        out = []
        for r in nodes:
            if r.type == "qualified-rule":
                sel = tinycss2.serialize(r.prelude)
                if sel.strip() == W.SCOPE or any(k in sel for k in KEEP):
                    out.append(tinycss2.serialize([r]))
            elif r.type == "at-rule" and r.content is not None and r.lower_at_keyword in ("media", "supports"):
                inner = keep(tinycss2.parse_rule_list(r.content, skip_whitespace=True, skip_comments=True))
                if inner:
                    out.append(f"@{r.at_keyword}{tinycss2.serialize(r.prelude)}{{" + "\n".join(inner) + "}")
            elif r.type == "at-rule" and r.lower_at_keyword == "font-face":
                out.append(tinycss2.serialize([r]))
        return out
    out = keep(tinycss2.parse_stylesheet(css, skip_whitespace=True, skip_comments=True))
    return "\n".join(out)


BODY_ROW = ".wp-block-columns:has(> .wp-block-column > .wp-block-post-content)"
COMMENT_ROW = ".wp-block-columns:has(.comment-respond, .wp-block-post-comments-form)"
ROWS = f":is({BODY_ROW}, {COMMENT_ROW})"
PAGE_CSS = f"""
main, .wp-block-columns:has(.wp-block-post-title) {{{W.PRESETS}}}
header.wp-block-template-part > .wp-block-spacer {{height:8px !important}}
footer.wp-block-template-part > .wp-block-spacer {{height:24px !important}}
.wp-block-post-terms {{display:none}}
html.ilogs-moved .wp-block-group:has(> .wp-block-columns .wp-block-post-title) {{display:none}}
.wp-block-group:has(> .wp-block-group > .wp-block-post-author-name) {{flex-direction:column; align-items:flex-start; gap:.15rem}}
.wp-block-group:has(> .wp-block-group > .wp-block-post-author-name) > p {{display:none}}
.wp-block-group:has(> .wp-block-post-author-name) {{display:block}}
.wp-block-group:has(> .wp-block-post-author-name) > * {{display:inline}}
.wp-block-column > .wp-block-template-part:has(.wp-block-post-author-name) {{padding-right:2.5rem}}
.wp-block-template-part:has(.wp-block-post-author-name) .wp-block-group {{max-width:none !important; margin-left:0 !important; margin-right:0 !important}}
.ilogs-side {{margin-top:.6rem}}
.ilogs-code {{margin-top:.5rem}} .ilogs-side .gh {{white-space:nowrap}}
.wp-block-post-content .wp-block-code pre {{background:#f1f7f3 !important; border:1px solid #d3e5da !important; border-radius:8px; padding:.75rem 1rem !important;
  color:#14140f; line-height:1.5}}
.wp-block-post-content .wp-block-code pre code {{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace !important; font-size:12.5px !important; color:inherit; background:none}}
.wp-block-post-content .wp-block-code {{padding:0 !important; margin-inline:0 !important; background:none !important; border:0 !important}}
.wp-block-post-content .wp-block-code :is(.cm-editor, .cm-scroller) {{padding:0 !important; margin:0 !important; background:none !important}}
.wp-block-code .cm-line {{color:#14140f}}
.wp-block-post-content .wp-block-code, .wp-block-post-content .wp-block-code :is(.cm-editor, .cm-scroller) {{max-width:100% !important; min-width:0 !important; width:auto !important; display:block !important}}
.wp-block-post-content .wp-block-code pre {{max-width:100% !important; box-sizing:border-box; overflow-x:auto !important}}
.hl-k {{color:#00684a; font-weight:600}} .hl-s {{color:#a3501a}} .hl-c {{color:#6b6b64; font-style:italic}} .hl-n {{color:#1864ab}} .hl-f {{color:#023430; font-weight:600}}
.ilogs-side li {{text-align:left; hyphens:manual; -webkit-hyphens:manual}}
.ilogs-side .side-toc {{position:static; display:none; width:auto; max-height:none; margin-top:1.2rem}}
.ilogs-wp .abstract {{container-type:inline-size}}
.ilogs-wp, .ilogs-wp :is(h1, p, li, a, nav, strong, div) {{font-family:Lato, system-ui, sans-serif}}
.ilogs-wp .abstract h1 {{margin:0 0 4px}}
.ilogs-wp .abstract .box {{color:#3d3d38}}
.ilogs-wp .abstract .contents a {{color:#00684a !important; text-decoration:none !important}} .ilogs-wp .abstract .contents a:hover {{text-decoration:underline !important}}
html.ilogs-moved .ilogs-wp .abstract {{padding-bottom:.9rem}}
@media (max-width:781px) {{html.ilogs-moved .ilogs-wp .abstract {{padding-bottom:0}}}}
@media (min-width:782px) {{
.ilogs-side {{position:sticky; top:calc(var(--wp-admin--admin-bar--height, 0px) + 1.5rem); max-height:calc(100vh - 3rem); overflow-y:auto; padding-right:1rem}}
.ilogs-side .side-toc {{display:block}}
html.ilogs-moved .ilogs-wp .abstract .cta-row {{display:none}}
{ROWS} {{column-gap:2rem}}
{ROWS} > .wp-block-column:nth-child(2) {{flex:0 1 738px !important}}
{ROWS} > .wp-block-column:nth-child(3) {{flex-basis:4% !important}}}}
@media (min-width:1180px) {{
{ROWS} {{display:grid !important; grid-template-columns:minmax(236px, 1fr) minmax(0, 738px) minmax(236px, 1fr); column-gap:48px !important}}
{ROWS} > .wp-block-column {{min-width:0; max-width:none !important}}
{ROWS} > .wp-block-column:first-child {{justify-self:end; width:100%; max-width:260px !important}}
.wp-block-column > .wp-block-template-part:has(.wp-block-post-author-name) {{padding-right:0}}}}
.wp-block-post-content {{font-size:15px !important; line-height:1.5}}
.wp-block-post-content > * {{margin-block-start:.65rem !important; margin-block-end:0}}
.wp-block-post-content > h2 {{font-size:1.15rem !important; line-height:1.5; font-weight:700; letter-spacing:0; margin-block-start:1.2rem !important}}
.wp-block-post-content > h3 {{font-size:1rem !important; line-height:1.5; font-weight:700; letter-spacing:0; margin-block-start:1rem !important}}
.wp-block-post-content > :is(h2, h3) + * {{margin-block-start:.45rem !important}}
.wp-block-post-content > :first-child {{margin-block-start:0 !important}}
.wp-block-post-content > p, .wp-block-post-content li {{text-align:justify; hyphens:auto; -webkit-hyphens:auto}}
.wp-block-post-content :not(pre) > code {{color:inherit !important; font-weight:400 !important; background:none !important; border:0 !important;
  padding:0 !important; font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace !important; font-size:.95em !important}}
.wp-block-post-content img {{max-width:100%; height:auto}}
.wp-block-post-content .wp-block-table {{overflow-x:auto}}
.wp-block-post-content .wp-block-code pre {{overflow-x:auto; font-size:.85rem}}
"""

JS = r"""<script>(()=>{const f=()=>{
const body=document.querySelector('.wp-block-post-content'); if(!body||body.querySelector('.ilogs-wp .abstract')) return;
const esc=s=>s.replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const hs=[...body.querySelectorAll(':scope > h2, :scope > h3')], used=new Set();
hs.forEach(h=>{if(!h.id){const s=h.textContent.trim().toLowerCase().replace(/[^a-z0-9]+/g,'-').replace(/^-+|-+$/g,'')||'section';
  let k=s,i=2; while(used.has(k)||document.getElementById(k)) k=s+'-'+i++; h.id=k} used.add(h.id)});
const li=h=>`<li${h.tagName==='H3'?' class="sub"':''}><a href="#${h.id}">${esc(h.textContent.trim())}</a></li>`;
const t=document.querySelector('.wp-block-post-title'), wrap=document.createElement('div'); wrap.className='ilogs-wp';
wrap.innerHTML=`<header class="abstract" aria-label="Abstract"><h1>${esc(t?t.textContent.trim():document.title)}</h1>`+
  `<div class="cta-row"><nav class="contents" aria-label="Table of contents"><strong>Contents</strong><ol>${hs.filter(h=>h.tagName==='H2').map(li).join('')}</ol></nav></div></header>`;
const hdr=wrap.firstChild, first=[...body.children].find(e=>e.tagName==='P');
if(first){first.classList.add('box'); hdr.insertBefore(first, hdr.querySelector('.cta-row'));
  const s0=first.firstElementChild; if(s0&&first.firstChild===s0&&/^TL;?DR$/i.test(s0.textContent.trim())){const t=s0.nextSibling; s0.remove(); if(t&&t.nodeType===3) t.textContent=t.textContent.replace(/^\s*[–—:-]?\s*/,'')}}
body.prepend(wrap);
const a=document.querySelector('.wp-block-post-author-name'), tp=a&&a.closest('.wp-block-template-part'),
  row=body.closest('.wp-block-columns'), left=row&&row.querySelector(':scope > .wp-block-column');
if(tp&&left){left.insertAdjacentHTML('afterbegin',`<div class="ilogs-wp ilogs-side"><div class="ilogs-code">${BADGE}</div><nav class="side-toc" aria-label="Table of contents"><div class="side-toc-title">Contents</div><ol>${hs.map(li).join('')}</ol></nav></div>`);
  left.prepend(tp); document.documentElement.classList.add('ilogs-moved')}
const h1=hdr.querySelector('h1'), fit=()=>{h1.style.fontSize=''; h1.style.whiteSpace=''; if(innerWidth<782) return; h1.style.whiteSpace='nowrap';
  let fs=parseFloat(getComputedStyle(h1).fontSize); while(h1.scrollWidth>h1.clientWidth&&fs>20){fs-=.5; h1.style.fontSize=fs+'px'}
  if(h1.scrollWidth>h1.clientWidth){h1.style.whiteSpace=''; h1.style.fontSize=''}};  // one line on desktop, else wrapped as usual
fit(); addEventListener('resize',fit);
const side=document.querySelector('.ilogs-side');
if(side){const links=[...side.querySelectorAll('a')], heads=links.map(x=>document.getElementById(x.getAttribute('href').slice(1)));
  const mark=()=>{let k=-1; const y=innerHeight*.3; heads.forEach((h,i)=>{if(h&&h.getBoundingClientRect().top<y) k=i});
    if(innerHeight+scrollY>=document.documentElement.scrollHeight-2) k=heads.length-1; links.forEach((x,i)=>x.classList.toggle('active',i===k))};
  addEventListener('scroll',mark,{passive:true}); mark()}
const KW=/^(import|from|as|def|return|for|in|if|elif|else|not|and|or|is|None|True|False|lambda|with|class|while|try|except|finally|raise|yield|pass|break|continue|global|async|await)$/;
const esc2=s=>s.replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
const hl=line=>{let out='',m; const re=/("(?:[^"\\]|\\.)*"?|'(?:[^'\\]|\\.)*'?)|(#.*$)|\b(\d+(?:\.\d+)?)\b|([A-Za-z_]\w*)(\s*\()?/g; let i=0;
  while((m=re.exec(line))){out+=esc2(line.slice(i,m.index)); i=re.lastIndex; const w=m[0];
    if(m[1]) out+=`<span class="hl-s">${esc2(w)}</span>`; else if(m[2]) out+=`<span class="hl-c">${esc2(w)}</span>`; else if(m[3]) out+=`<span class="hl-n">${w}</span>`;
    else if(KW.test(m[4])) out+=`<span class="hl-k">${m[4]}</span>`+esc2(m[5]||''); else if(m[5]) out+=`<span class="hl-f">${m[4]}</span>`+esc2(m[5]); else out+=esc2(w)}
  return out+esc2(line.slice(i))};
body.querySelectorAll('.wp-block-code pre code').forEach(c=>{const ls=c.querySelectorAll('.cm-line'); if(ls.length) ls.forEach(l=>l.innerHTML=hl(l.textContent)); else c.innerHTML=c.textContent.split('\n').map(hl).join('\n')});
document.querySelectorAll('p').forEach(p=>{if(p.textContent.trim()==='Tags:'&&!p.closest('.wp-block-post-content')){const g=p.closest('.wp-block-group')||p; g.style.display='none';
  const r=g.closest('.wp-block-columns'); if(r&&!r.innerText.trim()&&!r.querySelector('form,iframe')){const o=r.closest('.wp-block-group')||r; (o.querySelector('.wp-block-post-content')?r:o).style.display='none'}}});
};document.readyState==='loading'?document.addEventListener('DOMContentLoaded',f):f()})()</script>"""


REPO = "https://github.com/mishelsikder/mongo-predict"


def badge():
    """The ilogs post's code badge (GitHub icon, "Code", the repo), pointing at the community library."""
    svg = re.search(r'<a class="gh"[^>]*>(<svg.*?</svg>)', W.POST.read_text(), re.S).group(1)
    return f'<a class="gh" href="{REPO}">{svg}<span>Code</span><span class="repo">mongo-predict</span></a>'


def block():
    css = W.recolor(post_css() + "\n" + PAGE_CSS)  # the ilogs post's greens
    return f"{MARK[0]}\n<!-- wp:html -->\n{W.FONTS}<style>{css}</style>{JS.replace("${BADGE}", badge().replace("`", ""))}\n<!-- /wp:html -->\n{MARK[1]}\n\n"


def strip(raw):
    """The content without our block (if present)."""
    return re.sub(re.escape(MARK[0]) + r".*?" + re.escape(MARK[1]) + r"\n*", "", raw, flags=re.S)


def preview(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    page = urllib.request.urlopen(req, timeout=60).read().decode("utf-8")
    slug = [s for s in url.rstrip("/").split("/") if s][-1]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"original_{slug}.html").write_text(page)
    m = re.search(r'(<div[^>]*class="[^"]*entry-content[^"]*"[^>]*>)', page)
    assert m, "entry-content not found"
    page = page[:m.end()] + re.sub(r"<!-- /?wp:[^>]*-->", "", block()) + page[m.end():]
    (OUT / f"preview_{slug}.html").write_text(page)
    print("wrote", OUT / f"preview_{slug}.html", "&", OUT / f"original_{slug}.html")


def _api(path, data=None):
    auth = (Path.home() / ".ilogs_wp_auth").read_text().strip()
    hdr = {"Authorization": "Basic " + base64.b64encode(auth.encode()).decode(), "Content-Type": "application/json", "User-Agent": "ilogs-draft"}
    req = urllib.request.Request(f"{SITE}/wp-json/wp/v2/{path}", data=None if data is None else json.dumps(data).encode(), headers=hdr,
                                 method="GET" if data is None else "POST")
    return json.loads(urllib.request.urlopen(req, timeout=120).read())


def _save(pid, new_raw):
    cur = _api(f"posts/{pid}?context=edit")
    OUT.mkdir(parents=True, exist_ok=True)
    bk = OUT / f"backup_{pid}_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.json"
    bk.write_text(json.dumps(cur))
    r = _api(f"posts/{pid}", {"content": new_raw})  # content only: status, date, author, title & everything else unchanged
    assert r["status"] == cur["status"] and r["date"] == cur["date"] and r["author"] == cur["author"], "status/date/author changed"
    print(f"post {pid} ({r['status']}): content saved ({len(new_raw)} chars), kept as sent: {r['content']['raw'] == new_raw}; backup {bk}")


def apply(pid):
    _save(pid, block() + strip(_api(f"posts/{pid}?context=edit")["content"]["raw"]))


def remove(pid):
    _save(pid, strip(_api(f"posts/{pid}?context=edit")["content"]["raw"]))


if __name__ == "__main__":
    {"preview": preview, "apply": lambda p: apply(int(p)), "remove": lambda p: remove(int(p))}[sys.argv[1]](sys.argv[2])
