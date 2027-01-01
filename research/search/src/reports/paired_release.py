def paired_release(d, tiles):
    all_runs = d["all"]
    factor = 100e12 / all_runs["source"]
    timings = all_runs["times"]
    starts = all_runs["startup"]
    files = all_runs["files"]
    labels = {
        "count": "Occurrence count",
        "events": "Distinct events and newest ten",
        "mix_ram": "Mixed requests, RAM",
        "mix_disk": "Mixed requests, warm disk",
        "paired_ram": "Near thresholds, RAM",
        "paired_disk": "Near thresholds, warm disk",
    }

    def change(pair):
        return f"{pair[1] / pair[0] - 1:+.1%}"

    def values(pair, unit=1, digits=1):
        return " → ".join(f"{x / unit:,.{digits}f}" for x in pair)

    def build_row(label, r):
        size, wall, cpu = [r[k]["total"] for k in ("bytes", "wall_s", "cpu_s")]
        return f"""<tr><td class=l>{label}</td><td>{r["segments"]}</td>
<td>{values(size, 1e12, 2)}</td><td>{change(size)}</td><td>{values(wall, 60)}</td>
<td>{change(wall)}</td><td>{change(cpu)}</td></tr>"""

    def time_row(label, v):
        a, b = v["median_us"], v["p99_us"]
        return f"""<tr><td class=l>{label}</td><td>{v["n"]:,}</td><td>{values(a, digits=2)}</td>
<td>{change(a)}</td><td>{values(b, digits=2)}</td><td>{change(b)}</td></tr>"""

    def component(*names):
        return [sum(f.get(n, 0) for n in names) for f in files]

    components = [
        ("Event IDs in suffix order", component("rows.bin")),
        ("Membership sets", component("sets.bin")),
        ("Ranked matches", component("best.bin")),
        ("Fields and scores", component("cols.bin", "scores.bin", "cols.zcol", "scores.zcol")),
        ("Burrows–Wheeler transform", component("wt.bin")),
        ("Prefix tree and event records", component("ht.bin", "ev.bin")),
        ("Newest events by row block", component("mx.bin")),
        ("Anchors for long strings", component("an.bin")),
        ("Word and character lists", component("words.bin", "grams.bin")),
        ("Event and metadata offsets", component("doff.bin", "moff.bin")),
        ("Text", component("text.bin")),
    ]
    remaining = [v - sum(part[i] for _, part in components) for i, v in enumerate(all_runs["bytes"]["total"])]
    components.append(("Other files, including checksums", remaining))
    pieces = "".join(
        f"<tr><td class=l>{label}</td><td>{values(pair, 1e9)}</td><td>{(pair[0] - pair[1]) / 1e9:,.1f}</td></tr>"
        for label, pair in components
    )
    parts = [
        ("All", "all"),
        ("Development", "development"),
        ("Remaining segments", "transfer"),
        ("v16 first", "baseline_first"),
        ("v17 first", "candidate_first"),
    ]
    size, wall, cpu = [all_runs[k]["total"] for k in ("bytes", "wall_s", "cpu_s")]
    memory = all_runs["memory"]["step_peak_bytes"]["maximum"]
    checked = sum(timings[k]["n"] for k in labels if "_" in k)
    families = all_runs["families"]
    selected = [
        ("Short prefix, ranked", "mix", "rank_popular"),
        ("Longer prefix, ranked", "mix", "rank_rare"),
        ("Tool filter, ranked", "mix", "rank_filtered"),
        ("Regular expression, ranked", "mix", "rank_regex"),
        ("Literal, count", "mix", "literal_count"),
        ("Literal, newest", "mix", "literal_newest"),
        ("Frequent term with exclusion, newest", "paired", "common_except_newest"),
        ("Pair near the set threshold, newest", "paired", "marginal_pair_newest"),
    ]

    def family_row(label, suite, key):
        a, b = (families[f"{suite}_{mode}/{key}"] for mode in ("ram", "disk"))
        assert a["n"] == b["n"]
        cells = "".join(f"<td>{change(t[k])}</td>" for t in (a, b) for k in ("median_us", "p99_us", "total_s"))
        return f"<tr><td class=l>{label}</td><td>{a['n']:,}</td>{cells}</tr>"

    def tile_row(k):
        data = tiles[k]

        def total(key):
            return [sum(b[key][i] for b in data["builds"]) for i in range(2)]

        def multiple(pair):
            return f"{pair[1] / pair[0]:.1f}×"

        mix = data["timing"]["mix_disk"]
        cold = data["timing"]["cold_disk"]
        return f"""<tr><td class=l>{int(k) // 1024} KiB</td><td>{change(total("size"))}</td>
<td>{change(total("wall"))}</td><td>{multiple(mix["total_s"])}</td><td>{multiple(mix["p99_us"])}</td>
<td>{multiple(cold["total_s"])}</td><td>{values(data["reads"], 1e9)}</td></tr>"""

    assert all_runs["bytes"]["improved"] == all_runs["wall_s"]["improved"] == all_runs["segments"]
    ranked = families["mix_ram/rank_rare"]["p99_us"]
    ranked_disk = families["mix_disk/rank_rare"]["p99_us"]
    return f"""<h3 id=tb-v17>What changed with v17 on 1 TB?</h3>
<p>Across {all_runs["segments"]} segments, v17 used <b>{1 - size[1] / size[0]:.1%} less disk</b>.
The index was smaller and built faster on every segment. Summing the individual builds,
v17 cut wall time by <b>{1 - wall[1] / wall[0]:.1%}</b> and CPU time by
{1 - cpu[1] / cpu[0]:.1%} ({values(cpu, 3600)} CPU-hours).</p>
<div style="overflow-x:auto"><table id=tb17-fit style="width:100%">
<caption style="caption-side:top"><b>Fresh paired builds, v16 → v17.</b>
Both versions ran on the same host with 88 CPUs for each pair. Times sum each segment’s wall time.
The last two rows regroup the same pairs by build order.</caption>
<tr><th class=l>Group</th><th>Segments</th><th>Index (TB)</th><th>Size</th><th>Build (min)</th>
<th>Time</th><th>CPU time</th></tr>{"".join(build_row(label, d[group]) for label, group in parts)}</table></div>
<p>v17 stores small groups of event IDs with a shared table of high bits. Identical ranked
events can share a posting when their bytes and block widths match. The highest 8,192 ranks
get 4 KiB blocks, the next 24,576 get 16 KiB, and later ranks can use wider blocks. Coarser
blocks make the index smaller but can leave more candidates to check. The builder also packs
offsets, compresses metadata columns, starts lookup tables earlier and uses spare shared memory
for temporary data when space permits.</p>
<p>We developed v17 on segments 0–8 and froze its code before testing it on 9–20.
All come from the same collection, and earlier releases used all 21.
At the same mix and segment size, <b>100 TB</b> would take
{values(size, 1e12 / factor, 0)} TB of disk and {values(wall, 3600 / factor, 0)} hours on one 88-CPU worker.
This linear estimate excludes replication, input staging and coordination across hosts.</p>
<details><summary>Where the space went and what it costs to open an index</summary>
<div style="overflow-x:auto"><table id=tb17-files style="width:100%">
<caption style="caption-side:top"><b>Storage by component, v16 → v17.</b>
Both versions store the original normalized text in full.</caption>
<tr><th class=l>Component</th><th>Size (GB)</th><th>Saved (GB)</th></tr>{pieces}</table></div>
<p>During construction, the largest sampled sum of anonymous and shared memory in a job was
{values(memory, 1e9)} GB. This includes temporary files in shared memory. It excludes the disk cache.
Median segment open times rose from {starts["ram_open_s"][0]:.2f} to {starts["ram_open_s"][1]:.2f} s in RAM and from
{starts["disk_open_s"][0]:.2f} to {starts["disk_open_s"][1]:.2f} s in disk mode. Both modes decode the compressed metadata columns at startup in v17.</p>
</details>
<p>For mixed searches, median latency changed by {change(timings["mix_ram"]["median_us"])} in RAM
and {change(timings["mix_disk"]["median_us"])} on warm disk. A larger cost appears in the slowest
ranked searches for 10–28 byte prefixes. Their p99 rose from {ranked[0]/1000:.1f} to
{ranked[1]/1000:.1f} ms in RAM and from {ranked_disk[0]/1000:.1f} to {ranked_disk[1]/1000:.1f} ms on warm disk.</p>
<div style="overflow-x:auto"><table id=tb17-queries style="width:100%">
<caption style="caption-side:top"><b>Single-segment search times in µs, v16 → v17.</b>
Each row pools query and segment pairs. Network and merging time are excluded.</caption>
<tr><th class=l>Request</th><th>Pairs</th><th>Median (µs)</th><th>Change</th>
<th>p99 (µs)</th><th>Change</th></tr>{"".join(time_row(name, timings[key]) for key, name in labels.items())}
</table></div>
<p>All {timings["events"]["n"]:,} query and segment pairs matched the original v16 results
on occurrence counts, distinct event counts and the ordered IDs of the ten newest matches.
The first two rows use the mean of two RAM measurements per pair.
The remaining rows use the median of four timed rounds per pair after a warmup.
The two versions took turns on the same CPU in batches of 32.</p>
<details><summary>Which searches did we check?</summary>
<p>The mixed requests include literals, alternatives, regular expressions, substrings up to
1,000 bytes and searches ordered by classifier score. We sampled additional terms by frequency
near the thresholds for switching query plans. We used them in pairs, alternatives, exclusions
and role filters, requesting either a count or the ten newest matches.</p>
<p>All {checked:,} additional request and mode combinations agreed in every round on the requested
counts, ordered IDs and scores. For newest-only requests the engine may also know a count.
We checked each returned count against a separate count request. Across both versions and all rounds,
{all_runs["optional_count_changes"]:,} observations differed from their first warmup in whether that
optional count was available.</p>
<p>On a separate collection previously used to test v16, the two v16 builds and v17
agreed on 26,929 requests across ordinary, short and long events and 60 incremental additions.
A Python scan answered 446 of 448 searches. An independent randomized test made 293,386 comparisons
with no discrepancies. It omitted 1,952 comparisons under its reference and runtime rules.
Two calls exceeded the time limit with row lookup forcibly disabled. No default call timed out.</p></details>
<details><summary>Which searches slowed down?</summary>
<p>Ranking candidates by score can cost more even when the typical query changes little.
The longer prefixes below come from the first 10–28 bytes of sampled events. Length is a
proxy for rarity. These requests ask for 10 or 50 results. The tool filter uses a short prefix.</p>
<div style="overflow-x:auto"><table id=tb17-tail style="width:100%">
<caption style="caption-side:top"><b>Selected query families, change from v16.</b>
Positive values mean longer waits. The total sums each request’s median time and gives more
weight to slow requests.</caption>
<tr><th rowspan=2 class=l>Search</th><th rowspan=2>Pairs</th><th colspan=3>RAM</th><th colspan=3>Warm disk</th></tr>
<tr><th>Median</th><th>p99</th><th>Total</th><th>Median</th><th>p99</th><th>Total</th></tr>
{"".join(family_row(*x) for x in selected)}</table></div></details>
<details><summary>Why leave the text uncompressed?</summary>
<p>We tried packing LZ4 blocks into 4 KiB pages, with identical blocks in each group of 256
sharing a pointer. Both block sizes recovered the original bytes and matched the search results.
The smaller index still read more data on cold searches. Decompression also made warm searches
slower. In RAM, where the prototype decompresses the entire text on open, total mixed search time
changed by {change(tiles["1024"]["timing"]["mix_ram"]["total_s"])} and
{change(tiles["2048"]["timing"]["mix_ram"]["total_s"])}, respectively.</p>
<div style="overflow-x:auto"><table id=tb17-tiles style="width:100%">
<caption style="caption-side:top"><b>Compressed text compared with v17.</b>
Two 32-CPU paired builds per block size used the first twelfth of each input file in segments
0 and 3. Search multiples compare total time for 3,360 warm or 704 cold requests, with a separate
column for the warm p99. Read volume covers both cold rounds.</caption>
<tr><th class=l>Block</th><th>Index</th><th>Build</th><th>Warm</th><th>Warm p99</th>
<th>Cold</th><th>Reads (GB)</th></tr>{tile_row("1024")}{tile_row("2048")}</table></div></details>"""


def standard(read, versions=("v16", "v17")):
    from statistics import mean, median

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

    old, new = versions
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
        vals = [sorted(r[k] * 1e6 for r in read(prefix + f)["rows"]) for prefix in (old + "_again_", "")]
        rows.append(line(name + " · median", [median(a) for a in vals], "&micro;s", 2))
        rows.append(line(name + " · p99", [a[int(0.99 * len(a))] for a in vals], "&micro;s", 2))
    rows.append(line("Regex count, mean", [data["regex"][v] for v in versions], "ms"))
    rows.append(line("Open cached index, median", [data["opening"][v]["cached"][0] for v in versions], "s", 2))
    counts = data["checks"]["checked"]
    return f"""<p>On {data["text"] / 1e9:.1f} GB of text, {new} used <b>{gap(size[old], size[new])} disk space</b> and <b>{gap(speed(old, "all"), speed(new, "all"))} build time</b> than {old}.
The two {new} builds took {runs(new)} seconds. The two {old} builds took {runs(old)} seconds.</p>
<div style="max-width:100%;overflow-x:auto"><table id=paired-{new} style="width:100%">
<caption style="caption-side:top"><b>{new} against {old}.</b> One host, 128 CPUs, {data["events"]:,} events. Build order was {new}, {old}, {old}, {new}. The RAM rows use all 6,000 literal searches and 2,000 event searches per round. Table&nbsp;<a href="#tab-1">1</a> uses a subset of each.</caption>
<tr><th class=l>Measurement</th><th>{old}</th><th>{new}</th><th>Change</th></tr>{"".join(rows)}</table></div>
<p>Each build time is the mean of two runs. Search percentiles use the median time for each query across two rounds in opposite order.
Peak memory excludes the filesystem cache. With two runs, small differences and changes in the slowest 1% need replication.</p>
<p>Both rounds agreed on {counts["report count"] + counts["report_cold count"]:,} literal counts, {counts["agents top"]:,} ordered result lists,
{counts["regex events"]:,} regex counts and {counts["cold identifier hashes"]:,} hashes of cold result lists. These totals include repeats.
For requests that only ask for the newest matches, the engine can skip the count.</p>"""


def network_release(old, new):
    for field in ("segments", "workers", "documents", "requests", "passes", "ram",
                  "threads_per_build", "text_bytes", "segments_per_worker"):
        assert old[field] == new[field], field
    assert not new["ram"] and new["workers"] == 4 and new["passes"] == 3 and new["requests"] == 2000
    def times(pair):
        return " / ".join(f"{s*1e6:,.0f}" for s in pair)

    def row(name, d):
        t = d["timing"]
        return f"""<tr><td class=l>{name}</td><td>{times(t["count_s"])}</td>
<td>{times(t["events_s"])}</td><td>{times(t["events_max_s"])}</td><td>{times(d["echo_s"])}</td></tr>"""

    a, b = new["timing"]["events_s"]
    def first(run):
        mid, slow = run["per_pass"][0]["events_s"]
        return f"{mid*1e6:,.0f} µs and {slow*1e3:.2f} ms"
    return f"""<h3 id=tb17-network>What did a client see on four machines?</h3>
<p>For all 21 segments together, an event count and the newest ten IDs took
<b>{a*1e6:,.0f} µs at the median</b> and {b*1e3:.2f} ms at p99 with v17.
These are measured round trips including communication, search and merging.
The v16 and v17 runs used the same workload on separate allocations.
Host load and network conditions can affect the difference.</p>
<p>The first pass was slower. For event counts and the newest ten IDs, the median and p99 were
{first(old)} on v16 and {first(new)} on v17. Most of the difference between versions appeared on repeat searches.</p>
<div style="overflow-x:auto"><table id=tb17-client style="width:100%">
<caption style="caption-side:top"><b>1 TB across four hosts, median / p99 in µs.</b>
The first two timings cover client requests. The worker column measures search alone for
the slowest of the four workers on each events request. Echo sends a request without searching.</caption>
<tr><th class=l>Version</th><th>Occurrences</th><th>Events + newest ten</th>
<th>Slowest worker</th><th>Echo</th></tr>{row("v16",old)}{row("v17",new)}</table></div>
<p>Each machine built five or six segments with 64 CPUs, then served them from local disk with the
operating system cache intact. The client on one worker sent one query at a time over persistent
connections. Each worker had the queries in advance and received an ID padded to the query length.
We report percentiles over the median of three passes per query, plus 1,000 echoes per run.
All 6,000 v17 responses matched a separate merge of the individual segment results for occurrence
counts, distinct events and the ten newest IDs. The v17 files matched the sizes from the 88-CPU builds.</p>"""
