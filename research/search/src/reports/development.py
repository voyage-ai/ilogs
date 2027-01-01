"""Development records for the exact-search report. The inputs contain aggregates only."""
from html import escape


GROUPS = [
    ("rows", "Suffix rows and event identifiers"),
    ("tables", "Posting lists, ranking and auxiliary tables"),
    ("sort", "Sorting, indexing and verification"),
    ("system", "Storage, memory and scheduling"),
]

MODES = {
    "mix_ram": "Mixed, RAM",
    "mix_disk": "Mixed, disk",
    "paired_ram": "Targeted, RAM",
    "paired_disk": "Targeted, disk",
    "dev_ram": "Result limits, RAM",
    "dev_disk": "Result limits, disk",
    "cold_disk": "Cold disk",
}

STYLE = """
<style>
#sec-7 + .experiments {font-variant-numeric:tabular-nums}
.experiments .lookup {display:flex;align-items:center;gap:.6em;flex-wrap:wrap;margin:.7em 0}
.experiments input {min-width:0;flex:1 1 13em;max-width:25em;padding:.4em .6em;background:transparent;
  font:inherit;color:inherit;border:1px solid #92aaa5;border-radius:.3em}
.experiments .group {margin:.52em 0}
.experiments .group>summary {font-weight:600}
.experiments .group>summary small,.experiments output {color:var(--text-2);font-weight:400}
.experiments .grid {max-height:65vh;overflow:auto;max-width:100%;margin:.6em 0;border-bottom:1px solid #ccd9d5}
.experiments table {min-width:43rem;width:100%;margin:0;table-layout:fixed;font-size:.8rem}
.experiments table caption {caption-side:top;text-align:left;white-space:normal}
.experiments table td,.experiments table th {white-space:normal;vertical-align:top;text-align:left;
  padding:.45em .5em;line-height:1.42;overflow-wrap:anywhere}
.experiments thead th {position:sticky;top:0;z-index:1;background:#e8f1ed;color:#203e35}
.experiments tbody th {font-weight:600;color:inherit;background:none}
.experiments tbody tr:nth-child(even) {background:#72988c0d}
.experiments .brief {font-size:.93em;font-weight:400;display:block;color:var(--text-2)}
.experiments .metric {white-space:nowrap}
.experiments .audit {min-width:49rem}
.experiments .audit details {margin:0;padding:0;background:transparent;border:none}
.experiments .audit summary {font-size:.96em;line-height:1.35}
.experiments .audit dl {margin:.4em 0;font-size:.94em}
.experiments .audit dt {margin-top:.45em;font-weight:600}
.experiments .audit dd {margin:0}
.experiments .audit .dd {font-size:.95em}
.experiments [hidden] {display:none!important}
@media(max-width:650px) {
 .experiments .grid {max-height:72vh}
 .experiments table,.experiments .audit {min-width:0;display:block}
 .experiments table caption,.experiments tbody,.experiments tr {display:block;width:100%}
 .experiments colgroup,.experiments thead {display:none}
 .experiments table td,.experiments table th {display:block;width:auto;border:0;padding:.25em .5em}
 .experiments tbody tr {padding:.55em 0;border-bottom:1px solid #ccd9d5}
 .experiments tbody td::before {content:attr(data-label) " ";color:var(--text-2);font-weight:600}
}
</style>"""

FILTER = """
<script>
(() => {
 const root = document.querySelector('.experiments');
 const input = root.querySelector('input');
 const groups = Array.from(root.querySelectorAll('details.group'), g => ({
   g, rows:Array.from(g.querySelectorAll('tbody tr'), tr => [tr,tr.textContent.toLowerCase()])
 }));
 let saved;
 function filter() {
   const query = input.value.toLowerCase().trim();
   const terms = query.split(/\\s+/);
   if(query && !saved) saved = groups.map(x=>x.g.open);
   let count=0;
   groups.forEach(({g,rows},i)=>{
     let n=0;
     for(const [tr,text] of rows) {
       tr.hidden = !terms.every(term=>text.includes(term));
       if(!tr.hidden) n++;
     }
     g.hidden = !n;
     if(query) g.open = n>0;
     else if(saved) g.open = saved[i];
     g.querySelector('summary small').textContent = query ? n+' / '+rows.length : rows.length;
     if(query) g.querySelector('.grid').scrollTop=0;
     count+=n;
   });
   if(!query) saved=undefined;
   root.querySelector('output').textContent = query ? count+' matching rows' : '';
 }
 input.addEventListener('input',filter);
 input.addEventListener('search',filter);
})();
</script>"""


def table(num, title, intro, headers, widths, rows, audit=False):
    assert len(headers) == len(widths) and sum(widths) == 100
    cols = "".join(f'<col style="width:{w}%">' for w in widths)
    head = "".join(f'<th scope=col>{h}</th>' for h in headers)
    body = []
    for cells in rows:
        assert len(cells) == len(headers)
        rest = "".join(f'<td data-label="{label}">{cell}</td>' for label, cell in zip(headers[1:], cells[1:]))
        body.append(f'<tr><th scope=row>{cells[0]}</th>{rest}</tr>')
    return f"""<details class=group><summary>{title} · <small>{len(rows)}</small></summary>
<div class=grid tabindex=0 role=region aria-label="{title}">
<table id=tab-{num} class="{'audit' if audit else 'notes'}">
<caption><b>Table {num}.</b> {intro}</caption><colgroup>{cols}</colgroup>
<thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table></div></details>"""


def notes(num, title, data):
    keys = ("trial", "scope", "result", "decision")
    assert len({r["trial"] for r in data}) == len(data)
    for r in data:
        assert set(r) == set(keys) and all(isinstance(v, str) and v.strip() for v in r.values())
    return table(num, title, f"{title}. The scope column identifies what each test measured.",
                 ["Change", "Scope", "Observed result", "Interpretation"], [18, 21, 39, 22],
                 [[escape(r[k]) for k in keys] for r in data])


def cost(values, scale=1, precision=1):
    a, b = values
    delta = (b/a - 1) * 100
    cls = "pos" if delta < 0 else "neg"
    digits = 3 if 0 < abs(delta) < .05 else 1
    change = f'{delta:+.{digits}f}%' if delta else 'same'
    if not delta:
        cls = ""
    return (f'<span class=metric>{a/scale:,.{precision}f} → {b/scale:,.{precision}f}</span> '
            f'<span class="dd {cls}">({change})</span>')


def detail(r):
    parts = []
    for mode, name in MODES.items():
        if mode not in r["times"]:
            continue
        v = r["times"][mode]
        parts.append(f'<dt>{name} · {v["n"]:,}</dt><dd>p50 {cost(v["median_us"], precision=2)} µs</dd>'
                     f'<dd>p99 {cost(v["p99_us"], precision=2)} µs</dd>'
                     f'<dd>Sum {cost(v["total_s"], precision=3)} s</dd>')
    assert len(parts) == len(r["times"])
    times = r["times"]
    first = next(m for m in ("mix_disk", "paired_disk", "cold_disk") if m in times)
    literals = f'{r["literal_pairs"]:,}' if r["literal_pairs"] else 'not recorded'
    summary = f'{MODES[first]} p99<br>{cost(times[first]["p99_us"])} µs'
    return (f'<details><summary>{summary}</summary><dl>{"".join(parts)}</dl>'
            f'Literal checks · {literals}<br>Optional count changes · {r["optional_count_changes"]}'
            f'<br>Without a saved explicit count · {r["without_explicit_count"]}</details>')


def comparisons(data):
    records = []
    for key, r in data.items():
        trial, ref, name = (escape(r[x]) for x in ("trial", "reference", "candidate"))
        records.append([
            f'{trial}<span class=brief>{escape(key)}<br>{ref} → {name}</span>',
            f'{r["text"]/1e9:.1f} GB<span class=brief>{r["pairs"]} pairs · {r["threads"]} CPUs</span>',
            cost(r["index_bytes"], 1e9, 2),
            cost(r["build_s"]) + f'<span class=brief>CPU s<br>{cost(r["cpu_s"], precision=0)}</span>',
            detail(r)
        ])
    return table(110, "Matched builds and search timings",
                 "Control → candidate. Times sum the builds in each row. Open a search cell for each workload’s median, p99 and total. Blue means lower cost.",
                 ["Experiment", "Input", "Index GB", "Build s", "Search"], [24, 13, 18, 20, 25], records, True)


def section(get):
    pairs = get("development")
    groups = [(label, get("trials_" + key)) for key, label in GROUPS]
    n = sum(d["pairs"] for d in pairs.values())
    literals = sum(d["literal_pairs"] for d in pairs.values())
    queries = sum(t["n"] for d in pairs.values() for t in d["times"].values())
    changes = sum(d["optional_count_changes"] for d in pairs.values())
    legacy = sum(d["without_explicit_count"] for d in pairs.values())
    sprint = groups[0][1][0]
    assert sprint["trial"] == "Sprint, full builds"
    return f"""<h2 id=sec-7>7. Development experiments</h2>
<section class=experiments>
<p>Faster row packing saved 20 seconds across two builds, but the full builds took
about 3 seconds longer and used 9% more CPU time. The index shrank by just 0.2%.
We kept the v18 builder. The records below include this trial, called Sprint,
and the other changes we tested, including unsuccessful ones.</p>
<p>There are {len(pairs)} series of paired builds and {sum(len(rows) for _, rows in groups)}
notes on individual tests and related variants. Some describe the same work at different levels
of detail. The release comparisons in <a href="#sec-4">Sec. 4</a> use the final implementations.</p>
<div class=lookup><label for=trial-filter>Filter experiments</label>
<input type=search id=trial-filter placeholder="Try Sprint, trigrams or staging" autocomplete=off>
<output for=trial-filter aria-live=polite></output></div>
{comparisons(pairs)}
<details><summary>How to read the {n} pairs and their checks</summary>
<p>Each pair used the same host, CPU allocation and input size. Each row compares its own
versions, identified below the experiment name. The labels pre16, rc17 and rc18 refer to
the v16, v17 and v18 controls. Rows with similar sizes may reuse the same inputs.
Input GB includes event separators. The displayed search metric is the warm disk mixed p99
where available, then the targeted disk p99 or the cold disk p99. We took the median of each
request’s rounds and pooled those medians within the row. Workloads differ across rows.</p>
<p>All {literals:,} recorded literal comparisons agreed on occurrences, distinct events and
ordered newest IDs. The recorded checks covered {queries:,} other combinations of request,
segment and mode, including repeats across trials. The paired runs matched on requested
answers. In {changes:,} observations, a count the caller had not requested was available in
only one response. In {changes-legacy:,} cases we could check that number against an explicit
request. The remaining {legacy:,} early observations lacked a saved explicit count.
The raw18 control reused a previous binary by mistake. The corrected trial is raw18a.</p></details>
{''.join(notes(111+i, title, rows) for i, (title, rows) in enumerate(groups))}
</section>{FILTER}"""
