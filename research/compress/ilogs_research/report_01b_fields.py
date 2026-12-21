"""Report 01b, Table 0b row 15 and its collapsed note: GB header and preprocessing levers (typed-field side streams, copy
thresholds, a per-archive draft table, whitespace and number side streams), ranked by measured or simulated speed per ratio.
Reads data/benchmarks/results/gb_fields/{summary.json, ab_<job>.json, levers.json}; imported by research/compress/ilogs_research/report_01b_plan.py.
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "data", "benchmarks", "results", "gb_fields")
NICE = {"rate_pairlogs": "PairLogs", "rate_enwik8": "enwik8", "heldout_agent": "held-out agent", "heldout_syslog": "held-out syslog"}


def _load(name):
    p = os.path.join(RES, name)
    return json.load(open(p)) if os.path.exists(p) else None


def _pct(x, good_low=True):
    cls = "pos" if (x < 0) == good_low else "neg"
    return f'<span class="dd {cls}">{x:+.1f}%</span>'


def _rpct(x):
    return f'<span class="dd {"pos" if x >= 0 else "neg"}">{x:+.2f}%</span>'


def ab_rows(job, ref, arms):
    """[(set, arm, zip %, unzip %, ratio %, n, rt)] from ab_<job>.json against arm ref."""
    d = _load(f"ab_{job}.json")
    out = []
    for key, by in (d or {}).items():
        s = key.rsplit("_", 1)[0]
        if ref not in by:
            continue
        r = by[ref]
        for a in arms:
            if a in by:
                m = by[a]
                out.append((s, a, 100 * (m["zip"] / r["zip"] - 1), 100 * (m["unzip"] / r["unzip"] - 1),
                            100 * (m["ratio"] / r["ratio"] - 1), m["n"], m["rt"] and r["rt"], r))
    return out


def note():
    lev = _load("levers.json") or []
    rows = "".join(
        f"<tr><td>{i + 1}</td><td>{x['lever']}</td><td>{x['measured']}</td><td>{x['verdict']}</td></tr>" for i, x in enumerate(lev))
    sm = _load("summary.json") or []
    srows = "".join(
        f"<tr><td>{NICE.get(r['set'], r['set'])}</td><td>{r['variant']}</td><td>{_pct(r['residual_pct'])}</td><td>{_pct(r['steps_pct'])}</td>"
        f"<td>{r['side_pct_of_archive']:.1f}%</td><td>{_rpct(r['ratio_pct'])}</td><td>{r['base_copies']:,} to {r['copies']:,}</td></tr>"
        for r in sm)
    ab = []
    for job, ref, arms in ((2673143, "base", ("auto",)), (2673040, "base", ("ts", "tshex", "c48"))):
        for s, a, z, u, rr, n, rt, r in ab_rows(job, ref, arms):
            ab.append(f"<tr><td>{job}</td><td>{NICE.get(s, s)}</td><td>{a}</td><td>{n}</td><td>{r['zip']:.0f} / {r['unzip']:.0f}</td>"
                      f"<td>{_pct(z)}</td><td>{_pct(u)}</td><td>{_rpct(rr)}</td><td>{'exact' if rt else 'FAIL'}</td></tr>")
    return f"""<details id=tab-0b-hdr><summary>Table 0b notes: GB header and preprocessing levers, ranked (row 15; 2026-12-11 ET)</summary>
<p>Levers ranked by unzip time saved per ratio lost on PairLogs (3/4 of the eval weight), all at 64 MB with v17.4-s4k
(<code>64/192/mk/g0</code>, 4K segments, one H100). &ldquo;Simulated steps&rdquo;: slot-steps of a depth-7 speculation where a
token is accepted when the model gives it p &gt; 0.5 (from the zip pass), per 4K segment; it tracks the measured unzip change
within about 2 points (PairLogs ts+hex+id: -12.7% simulated, -13.0% measured unzip). Code: <code>ilogs/archive/fields.py</code> (archive flag 128,
<code>compress_archive(fields=("auto",))</code>), probes <code>data/benchmarks/gb_fields_probe.py</code>, <code>gb_fields_score.py</code>,
<code>gb_draft_table_probe.py</code>; results <code>data/benchmarks/results/gb_fields/</code>. Cost: about 2.2 H100-hours in one-GPU jobs (scores 2672987, 2673023, 2673059: 20 min; A/Bs 2673040, preempted after 1:03, and 2673143, 46 min), about 0.3 node-hours.</p>
<style>#tab-0b-hdr-lev td,#tab-0b-hdr-lev th{{text-align:left;vertical-align:top}}</style>
<table id=tab-0b-hdr-lev><caption><b>Ranked levers.</b> Measured A/B numbers are mean zip / unzip wall time and ratio changes against the same-job
reference; CPU and simulated numbers are marked as such.</caption>
<thead><tr><th>#</th><th>lever</th><th>measured</th><th>verdict</th></tr></thead><tbody>{rows}</tbody></table>
<table><caption><b>Field side streams, zip-pass scores</b> (jobs 2673023, 2673059): change against the base archive of the same
set in residual tokens the model codes, simulated slot-steps (blue = fewer), side-stream bytes as a share of the archive (included in
the ratio), ratio change (blue = higher) and GB copies.</caption>
<thead><tr><th>set</th><th>fields</th><th>residual</th><th>sim. steps</th><th>side</th><th>ratio</th><th>copies</th></tr></thead>
<tbody>{srows}</tbody></table>
<table><caption><b>Same-job ABAB A/Bs</b> on one H100 (v17.4-s4k, 64 MB; <code>data/benchmarks/ab.py</code>): reference zip / unzip
seconds, then each arm's change in zip and unzip wall time (blue = faster) and ratio (blue = higher); n repeats per arm.
Arms: ts, tshex = timestamp (+ hex) side streams; auto = ts (when timestamps cover at least 1% of characters) + hex + random ids;
c48 = GB copies of 48+ far / 128+ near tokens instead of 64 / 192.</caption>
<thead><tr><th>job</th><th>set</th><th>arm</th><th>n</th><th>ref zip / unzip s</th><th>zip</th><th>unzip</th><th>ratio</th><th>round trip</th></tr></thead>
<tbody>{"".join(ab)}</tbody></table>
</details>"""
