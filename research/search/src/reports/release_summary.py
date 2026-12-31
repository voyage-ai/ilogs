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
