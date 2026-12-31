"""Shared v16 comparisons for the plan and exact-search reports."""

from statistics import mean, median


def comparison(read):
    pair, data = read("pair"), read("singles")
    speed = lambda v, key: mean(x[key] for x in pair[v])
    size = data["size"]

    def gap(a, b):
        return f"{abs(b / a - 1):.1%} {'less' if b < a else 'more'}" if abs(b / a - 1) >= 0.0005 else "unchanged"

    def runs(v):
        return " and ".join(f"{r['all']:.1f}" for r in pair[v])

    def line(label, values, unit, digits=1):
        a, b = values
        return f"<tr><td class=l>{label}</td><td>{a:,.{digits}f} {unit}</td><td>{b:,.{digits}f} {unit}</td><td>{gap(a, b)}</td></tr>"

    versions = ("v15", "v16")
    rows = [
        line("Build time", [speed(v, "all") for v in versions], "s"),
        line("CPU time", [speed(v, "cpu_seconds") for v in versions], "s", 0),
        line("Peak memory, larger run", [max(x["peak_gb"] for x in pair[v]) for v in versions], "GB"),
        line("Index on disk", [size[v] / 1e9 for v in versions], "GB"),
    ]
    for name, f, k in (
        ("Count a string, RAM", "report", "s"),
        ("Newest ten, RAM", "agents", "events_s"),
        ("Count a string, cold disk", "report_cold", "s"),
    ):
        vals = [sorted(r[k] * 1e6 for r in read(prefix + f)["rows"]) for prefix in ("v15_again_", "")]
        rows.append(line(name + " · median", [median(a) for a in vals], "&micro;s", 2))
        rows.append(line(name + " · p99", [a[int(0.99 * len(a))] for a in vals], "&micro;s", 2))
    rows.append(line("Regex count, mean", [data["regex"][v] for v in versions], "ms"))
    rows.append(line("Open cached index, median", [data["opening"][v]["cached"][0] for v in versions], "s", 2))
    counts = data["checks"]["checked"]
    return f"""<p>On {data["text"] / 1e9:.1f} GB of text, v16 used <b>{gap(size["v15"], size["v16"])} disk space</b> and <b>{gap(speed("v15", "all"), speed("v16", "all"))} build time</b> than v15.
The two v16 builds took {runs("v16")} seconds. The two v15 builds took {runs("v15")} seconds.</p>
<div style="max-width:100%;overflow-x:auto"><table id=paired-v16 style="width:100%">
<caption style="caption-side:top"><b>v16 against v15.</b> One host, 128 CPUs, {data["events"]:,} events. Build order was v16, v15, v15, v16.</caption>
<tr><th class=l>Measurement</th><th>v15</th><th>v16</th><th>Change</th></tr>{"".join(rows)}</table></div>
<p>Each build time is the mean of two runs. Search percentiles use the median time for each query across two rounds in opposite order.
Peak memory excludes the filesystem cache. With two runs, small differences and changes in the slowest 1% need replication.</p>
<p>Both rounds agreed on {counts["report count"] + counts["report_cold count"]:,} literal counts, {counts["agents top"]:,} ordered result lists,
{counts["regex events"]:,} regex counts and {counts["cold identifier hashes"]:,} hashes of cold result lists. These totals include repeats.
For requests that only ask for the newest matches, the engine can skip the count.</p>"""


def heldout(data):
    def delta(a, b):
        return f"{100 * (b / a - 1):+.1f}%"

    rows = []
    for name, label in (("usual", "Mixed"), ("short", "Short events"), ("long", "Long events")):
        item = data[name]
        old, new = item["v15"], item["v16"]
        a, b = item["controls_s"]
        rows.append(
            f'<tr><td class=l>{label}</td><td>{item["text"] / 1e9:.2f}</td>'
            f'<td>{a:.1f}, {b:.1f}</td><td>{new["wall"]:.1f}</td><td>{delta(old["cpu"], new["cpu"])}</td>'
            f'<td>{delta(old["size"], new["size"])}</td><td>{delta(old["mean_ms"], new["mean_ms"])}</td></tr>'
        )
    stream = data["stream"]
    tail = stream["text_count_16"]
    t1, t2, t3 = tail["p99_ms"]

    def total(k):
        return sum(m[k] for m in data.values())

    return f"""<details id=heldout-v16><summary>Did the gains hold on new logs?</summary>
<p>We froze v16 before opening this test set. The files come from the same sources as the development data.
We held out whole source files and sampled complete sessions. This tests new sessions from familiar sources.</p>
<div style="overflow-x:auto"><table style="width:100%">
<caption style="caption-side:top"><b>Held-out logs.</b> Build times in seconds on 112 CPUs. Changes compare one v16 run with the mean of two v15 controls. Negative values are better.</caption>
<tr><th class=l>Sample</th><th>GB</th><th>v15 builds</th><th>v16 build</th><th>CPU time</th><th>Index size</th><th>Mean search time</th></tr>
{"".join(rows)}</table></div>
<p>The index shrank on all three samples and used less CPU time to build. Wall times fell within the spread of the two v15 builds.
These smaller samples give little evidence of a wall-time improvement. The search mix includes literals, regular expressions, filters and ranking.
We varied the order of the three engines for each search.</p>
<p>On a fourth sample, building the first file and appending the rest of the {stream["files"]} files took
{stream["v16"]["wall"]:.1f} s with v16 and {stream["v15"]["wall"]:.1f} s with v15. The resulting index used
{stream["v16"]["size"] / 1e9:.2f} GB and {stream["v15"]["size"] / 1e9:.2f} GB, respectively.
Mean search time changed by {delta(stream["v15"]["mean_ms"], stream["v16"]["mean_ms"])}.
The largest tail regression was in 16-thread text counts after incremental builds.
On {tail["n"]} searches, p99 rose from {t1:.2f} and {t2:.2f} ms to {t3:.2f} ms.
That estimate is sensitive to the slowest few searches.</p>
<p>Across all four samples, {total("comparisons"):,} comparisons agreed across versions.
A separate Python scan provided answers for {total("python_queries"):,} queries, covering {total("python_checks"):,} checks of counts and newest results per engine.
The remaining comparisons can detect a regression, but both versions could share a mistake.</p></details>"""
