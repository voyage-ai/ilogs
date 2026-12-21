"""The README's Fig. 1: renders the blog post's Fig. 1 chart (research/compress/index.html, built by ilogs_research.report_00)
to .github/fig1.png at 2x, since GitHub READMEs cannot show the post's inline, interactive SVG.

Run from research/compress after rebuilding the post:
    PLAYWRIGHT_BROWSERS_PATH=/data20/chandan.singh/cache/ms-playwright .venv/bin/python -m ilogs_research.readme_fig
"""
from pathlib import Path

POST = Path("index.html").resolve()
OUT = Path("../../.github/fig1.png").resolve()


def main():
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page(viewport={"width": 1000, "height": 900}, device_scale_factor=2)
        pg.goto(POST.as_uri())
        pg.wait_for_timeout(300)
        chart = pg.locator("#fig-1 .chart-desktop svg").first  # the chart only; the README writes its own caption
        chart.screenshot(path=str(OUT))
        b.close()
    print(f"wrote {OUT} ({OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
