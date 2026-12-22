"""Fig. 1's scroll animation in the blog post (user, 2026-12-15: "add the animation of video 3 over the Fig. 1 plot itself; play
once on scroll down & unplay on scroll up").

As in the demos page's Video 3 (ilogs_research/fig1_video.py, local only): the top point of the main ilogs curve turns pink, a
dashed pink line sweeps right at its ratio, & as it passes each named baseline a pink line drops (or rises) to it & a label
gives ilogs' speedup over it (baseline zip + unzip time per GB / ilogs', the numbers behind Fig. 1). It runs on the desktop
chart only (the phone chart is too small for the labels). The overlay ignores the mouse, so the hover cards still work;
readers who ask for reduced motion get the final state at once.

report_00 calls script(overview) & adds the result after the page's other scripts; the WordPress port carries it along.
"""
import json
from math import floor, log10

PINK = "#c2410c"  # the posts' orange (palette.ORANGE; was pink until 2026-12-22, so the names below still say pink)
# (text in the point's data-num label that picks it in the SVG, src of the point in report_00's overview)
TOP = ("main model, 32K-event segments", ("v197sgb", "v21.1 32K"))
TARGETS = [("paq8px -8 ·", ("classical", "paq8px -8")),
           ("Qwen2.5-7B, batch 256", ("yan", "Yan et al., Qwen2.5-7B, batch 256")),
           ("ratio 6.8x · zip 11 d", ("tufazip", "tufazip v2")),
           ("Llama-3.1-8B", ("llamazip", "llama-zip, Llama-3.1-8B"))]  # llama-zip's fastest model
# label placement in SVG units per target: (dx, dy, anchor, relative to 'line' = the dashed line or 'pt' = the point), as in Video 3
OFFSETS = [(-8, 21, "end", "line"), (6, -9, "start", "line"), (10, -10, "start", "pt"), (-12, -10, "end", "pt")]
RING, SWEEP, STEP = 0.125, 0.95, 0.14  # seconds: the top point turns pink, the sweep, & the unit of each drop & label fade
# (twice Video 3's pace; user, 2026-12-15)


def fmt(x):
    """24x, 130x, 1,600x: two significant figures, no decimals."""
    r = round(x, -int(floor(log10(x))) + 1)
    return f"{r:,.0f}x"


JS = r"""<script>(function(){
const cfg = %s, NS = 'http://www.w3.org/2000/svg';
const fig = document.getElementById('fig-1'); if (!fig) return;
let A = null;
function setup(){
  const svg = fig.querySelector('.chart-desktop svg'); if (!svg || !svg.getBoundingClientRect().width) return null;
  const center = g => { const r = g.getBoundingClientRect(), m = svg.getScreenCTM().inverse();
    const p = new DOMPoint(r.x + r.width / 2, r.y + r.height / 2).matrixTransform(m); return [p.x, p.y]; };
  const find = s => [...svg.querySelectorAll('g[data-num]')].find(e => e.getAttribute('data-num').includes(s));
  const topG = find(cfg.top); if (!topG) return null;
  const tg = cfg.targets.map(([s, lab]) => ({g: find(s), lab})).filter(t => t.g);
  const top = center(topG);
  const layer = document.createElementNS(NS, 'g'); layer.setAttribute('pointer-events', 'none'); layer.setAttribute('class', 'f1anim');
  const mk = (tag, attrs, parent) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); (parent || layer).appendChild(e); return e; };
  const marks = g => [...g.children].filter(e => e.getAttribute('stroke') && e.getAttribute('fill') !== 'transparent');
  const pinkable = g => marks(g).map(e => ({e, s: e.getAttribute('stroke'), w: e.getAttribute('stroke-width')}));
  const setPink = (m, on) => m.forEach(({e, s, w}) => { e.setAttribute('stroke', on ? cfg.pink : s); e.setAttribute('stroke-width', on ? 3 : w); });
  const dash = mk('line', {x1: top[0], y1: top[1], x2: top[0], y2: top[1], stroke: cfg.pink, 'stroke-width': 2.2, 'stroke-dasharray': '6 4', opacity: 0});
  const parts = tg.map((t, i) => {
    const [x, y] = center(t.g), [dx, dy, anchor, rel] = cfg.offsets[i];
    const v = mk('line', {x1: x, y1: top[1], x2: x, y2: top[1], stroke: cfg.pink, 'stroke-width': 1.8, opacity: 0});
    return {x, y, v, c: pinkable(t.g), lab: t.lab, pos: [x + dx, (rel === 'line' ? top[1] : y) + dy, anchor]};
  });
  svg.appendChild(layer); svg.appendChild(topG); tg.forEach(t => svg.appendChild(t.g));  // the points above the pink lines
  const labels = document.createElementNS(NS, 'g'); labels.setAttribute('pointer-events', 'none'); svg.appendChild(labels);
  parts.forEach(p => { p.txt = mk('text', {x: p.pos[0], y: p.pos[1], 'text-anchor': p.pos[2], fill: cfg.pink, 'font-size': 15, 'font-weight': 800,
    'font-family': 'Lato, sans-serif', opacity: 0, 'paint-order': 'stroke', stroke: '#ffffff', 'stroke-width': 4}, labels); p.txt.textContent = p.lab; });
  const topMark = pinkable(topG), x1 = Math.max(...parts.map(p => p.x)) + 14, clamp = z => Math.max(0, Math.min(1, z)), K = cfg.step;
  const render = t => {
    setPink(topMark, t > 0);
    const s0 = cfg.ring, u = clamp((t - s0) / cfg.sweep), tip = top[0] + (x1 - top[0]) * u;
    dash.setAttribute('opacity', t > s0 ? 1 : 0); dash.setAttribute('x2', tip);
    parts.forEach(p => {
      const hit = t > s0 && tip >= p.x, ts = s0 + cfg.sweep * (p.x - top[0]) / (x1 - top[0]), k = hit ? clamp((t - ts) / (0.35 * K)) : 0;
      p.v.setAttribute('y2', top[1] + (p.y - top[1]) * k); p.v.setAttribute('opacity', hit ? 1 : 0);
      setPink(p.c, hit && t >= ts + 0.35 * K);
      p.txt.setAttribute('opacity', hit ? clamp((t - ts - 0.3 * K) / (0.25 * K)) : 0);
    });
  };
  return {render, total: cfg.ring + cfg.sweep + 0.6 * K};
}
const still = matchMedia('(prefers-reduced-motion: reduce)');
let t = 0, goal = 0, raf = 0, last = 0;
function tick(now){
  const dt = last ? (now - last) / 1000 : 0; last = now;
  t = goal > t ? Math.min(goal, t + dt) : Math.max(goal, t - 2 * dt);  // backwards at twice the speed
  A.render(t); raf = t !== goal ? requestAnimationFrame(tick) : 0; if (!raf) last = 0;
}
function go(to){
  if (!A && !(A = setup())) return;
  goal = to * A.total;
  if (still.matches) { t = goal; A.render(t); return; }
  if (!raf && t !== goal) raf = requestAnimationFrame(tick);
}
// play once the reader scrolls down with the figure in view; play back when they scroll back up to the top or the figure
// drops below the lower part of the window
function check(){
  const r = fig.getBoundingClientRect(), h = innerHeight;
  if (scrollY > 30 && r.top < 0.7 * h) go(1); else if (scrollY <= 30 || r.top > 0.85 * h) go(0);
}
addEventListener('scroll', check, {passive: true}); addEventListener('resize', check);
if (document.readyState === 'complete') check(); else addEventListener('load', check);
})();</script>"""


def script(overview):
    """The animation's <script>, with the speedup labels computed from report_00's overview points (zip + unzip per GB)."""
    t = {p["src"]: p["zip"] + p["unzip"] for p in overview if p.get("src")}
    t0 = t[TOP[1]]
    cfg = dict(top=TOP[0], targets=[[s, f"{fmt(t[src] / t0)} faster"] for s, src in TARGETS if src in t],
               offsets=OFFSETS, pink=PINK, ring=RING, sweep=SWEEP, step=STEP)
    return JS % json.dumps(cfg, ensure_ascii=False)
