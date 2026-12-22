"""The ilogs blog posts' colors (user, 2026-12-22): green first (titles, our method, gains), orange second (losses, Fig. 1's
scroll animation, highlights), the link blue third. Both posts' generators import this file (report_00.py; research/classify's
report_01.py by path), and `finish(html)` applies it to a built page."""
import importlib.util
from pathlib import Path

GREEN, GREEN_GAIN, GREEN_LIGHT = "#00684a", "#00875a", "#a6d8bd"
ORANGE, ORANGE_LIGHT = "#c2410c", "#f0905e"
BLUE, BLUE_DARK = "#1864ab", "#145591"
CSS = f"""article a:not(.gh) {{color:{BLUE}}} article a:not(.gh):hover {{color:{BLUE_DARK}}}
.dd.pos, table.abl .dd.pos {{color:{GREEN_GAIN}}} .dd.neg, table.abl .dd.neg {{color:{ORANGE}}}
pre.bib {{border-left-color:{GREEN}}} pre.bib .bt-type {{color:{ORANGE}}} pre.bib .bt-key {{color:{BLUE}}} pre.bib .bt-field {{color:{GREEN}}}
pre.bib .bt-url {{color:{BLUE}; text-decoration-color:{BLUE}66}}"""


def finish(page):
    """Old blues to greens (wp_post.recolor), then the palette's rules on top."""
    spec = importlib.util.spec_from_file_location("wp_post", Path(__file__).resolve().parent / "wp_post.py")
    wp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wp)
    return wp.recolor(page).replace("</head>", f"<style>{CSS}</style></head>", 1)
