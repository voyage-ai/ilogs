"""The blog post's link-preview image (X, LinkedIn, Slack): Fig. 1 alone (no caption), on a 1200 x 630 card, the size of X's
large card (1.91:1); the user chose the figure over the whole header box (2026-12-14). Renders the built index.html with Playwright, so the
card always shows the current figure. report_00 links it with og: and twitter: tags.

    PLAYWRIGHT_BROWSERS_PATH=/data20/chandan.singh/cache/ms-playwright python -m ilogs_research.og_card   # writes CARD
Run from research/compress after building index.html.
"""
from pathlib import Path

POST = Path("index.html")
CARD = Path("media/og_card.png")
W, H = 1200, 630

CSS = """
header.abstract > figure figcaption { display: none !important; }
header.abstract > figure { border: 0 !important; box-shadow: none !important; background: #fff !important; }
"""
CARD_HTML = """<!doctype html><html><body style="margin:0;width:{W}px;height:{H}px;background:#fff;display:flex;align-items:center;
justify-content:center;padding-bottom:60px;box-sizing:border-box"><img src="{src}" style="max-width:1160px;max-height:556px"></body></html>"""
# bottom 60 px kept clear: X overlays the post title there


def render(out=CARD):
    """Screenshot Fig. 1 (caption hidden) at 2x, then fit it on the card: the chart has a fixed size on the page, so scaling
    the picture is what makes it fill the card."""
    from playwright.sync_api import sync_playwright
    import tempfile
    with sync_playwright() as p, tempfile.TemporaryDirectory() as d:
        b = p.chromium.launch()
        pg = b.new_page(viewport={"width": 1280, "height": 1000}, device_scale_factor=2)
        pg.goto(POST.resolve().as_uri())
        pg.add_style_tag(content=CSS)
        pg.wait_for_timeout(800)  # fonts and the chart's layout
        fig = Path(d) / "fig1.png"
        pg.locator("header.abstract > figure").screenshot(path=str(fig))
        card = Path(d) / "card.html"
        card.write_text(CARD_HTML.format(W=W, H=H, src=fig.as_uri()))
        pg = b.new_page(viewport={"width": W, "height": H}, device_scale_factor=1)
        pg.goto(card.as_uri())
        pg.wait_for_timeout(300)
        out.parent.mkdir(exist_ok=True)
        pg.screenshot(path=str(out))
        b.close()
    print("wrote", out)

if __name__ == "__main__":
    render()
