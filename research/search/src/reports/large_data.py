"""Results for paired 1 TB builds. The benchmark runs a separate search on each segment."""


def terabyte(d):
    old, new = d["v15"], d["v16"]
    n, q = d["segments"], d["segments"] * 2000
    scale = 100e12 / d["source"]

    def diff(x, y):
        return f"{(y / x - 1):+.1%}"

    def change(a):
        return diff(*d[a]["wall"])

    def row(label, x, y, digits=1):
        return f'<tr><td class=l>{label}</td><td>{x:,.{digits}f}</td><td>{y:,.{digits}f}</td><td>{diff(x, y)}</td></tr>'

    builds = [
        row("Index including text (TB)", old["bytes"] / 1e12, new["bytes"] / 1e12, 2),
        row("Build time summed over segments (min)", old["build_s"] / 60, new["build_s"] / 60),
        row("CPU time (CPU-hours)", old["cpu_s"] / 3600, new["cpu_s"] / 3600),
        row("Highest peak memory (GB)", old["peak_gb"], new["peak_gb"]),
    ]
    timing = []
    for key, name in [("count_s", "Occurrence count"), ("events_s", "Event count and newest ten")]:
        for i, label in enumerate(["median", "p99"]):
            timing.append(row(f"{name}, {label} (&micro;s)", old["segment_times"][key][i] * 1e6,
                              new["segment_times"][key][i] * 1e6, 2))
    components = sorted(set(old["files"]) | set(new["files"]),
                        key=lambda f: old["files"].get(f, 0) - new["files"].get(f, 0), reverse=True)
    saved = [(name, old["files"].get(name, 0) - new["files"].get(name, 0)) for name in components]
    parts = ", ".join(f"<code>{name}</code> ({delta / 1e9:.0f} GB)" for name, delta in saved[:3])
    return f"""<h3 id=tb-v16>1 TB of agent logs with v16</h3>
<p>Across {d["source"] / 1e12:.2f} TB of text and {d["events"] / 1e9:.2f} billion events, v16 used
<b>{1 - new["bytes"] / old["bytes"]:.1%} less disk</b> and <b>{1 - new["build_s"] / old["build_s"]:.1%} less total build time</b>.
The index shrank on all {d["all"]["smaller"]} segments. Builds were faster on {d["all"]["faster"]}.
The size improvement was more consistent than the build speedup, which depended on build order.
Peak memory increased by {new["peak_gb"] - old["peak_gb"]:.0f} GB.
Median search times changed little. At p99, occurrence counts took {new["segment_times"]["count_s"][1] / old["segment_times"]["count_s"][1] - 1:.0%} longer
and finding the newest ten events took {new["segment_times"]["events_s"][1] / old["segment_times"]["events_s"][1] - 1:.0%} longer.</p>
<div style="overflow-x:auto"><table id=tb16-pair style="width:100%">
<caption style="caption-side:top"><b>Paired builds and single-segment searches.</b> Within each pair, both builds ran on the same host with 128 CPUs.
The index includes routing tables, classifier scores, the original text and checksums.</caption>
<tr><th class=l>Measurement</th><th>v15</th><th>v16</th><th>Change</th></tr>
{"".join(builds + timing)}</table></div>
<p>Both versions agreed on all {q:,} combinations of search and segment, including the occurrence count,
event count and ordered IDs of the newest ten results. We averaged two in-memory timings for each combination
before taking percentiles. These times cover one segment and exclude network and merge time.
The first check compared the source byte count to the indexed length. We corrected it to include one separator per event and the extra newline record on the first segment, then verified both builds and all saved answers for every segment.</p>
<details><summary>Build order, memory and scale</summary>
<p>We split the logs into {n} segments and alternated which version built first. The first build typically spent more time
preparing the input. When v16 went first ({d["v16_first"]["n"]} segments), its total build time changed by {change("v16_first")}.
When v15 went first ({d["v15_first"]["n"]} segments), the change was {change("v15_first")}.
The sum of segment times measures the work of one 128-CPU worker building them in sequence.
The benchmark ran several workers concurrently. Preparing the local JSONL input from the source logs is outside the timer.
The timer starts with the engine reading that JSONL. Peak memory excludes the filesystem cache.</p>
<p>The largest storage savings came from {parts}.
The corpus includes the original 50 GB sample. The larger run tests scale and the effect of short events.
The <a href="#heldout-v16">held-out check</a> tests generalization to new files.</p>
<p><b>Projection to 100 TB.</b> At this mix of event lengths and segment sizes, a single copy of the index
would take about {new["bytes"] * scale / 1e12:,.0f} TB with v16 and {old["bytes"] * scale / 1e12:,.0f} TB with v15.
At 128 CPUs per worker the builds would take about {new["build_s"] * scale / 3600:,.0f} and
{old["build_s"] * scale / 3600:,.0f} worker-hours, respectively.
This linear estimate excludes replicas, network transfer, staging and scheduling delays. It does not predict distributed search latency.</p>
</details>"""


def pilots(d):
    """Development trials on subsets of the same corpus, outside the v16 comparison."""
    dual, shared = d["dual"], d["shared"]
    serial, parallel = [sum(p["wall_s"][key] for p in dual) for key in ("serial", "parallel")]
    n = sum(p["text"] for p in dual)
    blocks = sum(p["blocks"] for p in shared)
    hits = sum(p["shared"] for p in shared)
    saved = sum(p["saved"] for p in shared)
    index = sum(p["index"][0] for p in shared)

    def build(p):
        x, y = (p["wall_s"][k] for k in ("serial", "parallel"))
        return (f'<tr><td class=l>{p["text"] / 1e9:.1f} GB</td><td>{x:.0f} s</td>'
                f'<td>{y:.0f} s</td><td>{y / x - 1:+.1%}</td></tr>')

    def delta(pair):
        return f"{pair[1] / pair[0] - 1:+.1%}"

    def storage(p):
        cells = [delta(p["sets"]), delta(p["index"])]
        for mode in ("ram", "disk"):
            cells.extend(delta(p["targeted"][mode][key]) for key in ("p50", "p99"))
        return f'<tr><td class=l>{p["text"] / 1e9:.1f} GB</td>' + "".join(f"<td>{x}</td>" for x in cells) + "</tr>"

    return f"""<h3 id=tb-pilots>Can we build more per machine and store less?</h3>
<p>Running two v16 builds at once, one per CPU socket, cut elapsed time by <b>{1 - parallel / serial:.1%}</b>
across {n / 1e9:.0f} GB. Each segment took longer to finish, but the pair finished sooner.
Both schedules produced the same index sizes and agreed with the original v16 run on all 8,000
searches across four segments, including the order of the newest ten events.</p>
<details><summary>Two build schedules on the same server</summary>
<div style="overflow-x:auto"><table id=tb16-sockets style="width:100%">
<caption style="caption-side:top"><b>Elapsed time to finish both segments.</b>
The parallel build went first on the first pair and second on the next pair.</caption>
<tr><th class=l>Text</th><th>One at a time</th><th>Both at once</th><th>Change</th></tr>
{"".join(map(build, dual))}</table></div>
<p>Each run reserved the same 176 CPUs. The serial driver used 128 threads per build.
The parallel driver used all 176 CPUs across two workers and overlapped final writes.
This measures the two schedules as deployed. It cannot isolate the effect of socket placement.
We timed local JSONL input through completed files, including cleanup of temporary input parts.
The comparison covers segments 1–2 and 3–4, with one run per schedule on each pair.</p></details>
<p>We also tried sharing repeated blocks of the event index. Even after storing only the differences between
related sets of events, many of those differences were identical. Replacing each duplicate with a four-byte
pointer saved <b>{saved / 1e6:.0f} MB</b>, or <b>{saved / index:.1%} of the full index</b>, in two development samples.
The main cost was a longer tail for some searches on a warm disk cache.</p>
<details><summary>Block sharing, exactness and search latency</summary>
<div style="overflow-x:auto"><table id=tb16-blocks style="width:100%">
<caption style="caption-side:top"><b>Change from v16 with shared event blocks.</b>
Negative values mean smaller files or faster searches. Disk measurements use a warm filesystem cache.</caption>
<tr><th class=l>Text</th><th>Event sets</th><th>Full index</th><th>RAM median</th><th>RAM p99</th>
<th>Disk median</th><th>Disk p99</th></tr>
{"".join(map(storage, shared))}</table></div>
<p>For each group of 64 sets, the writer compares encoded blocks of at least 12 bytes.
It verifies every candidate byte for byte before writing a pointer directly to the original block.
An independent reader checked all {blocks:,} nonempty blocks against v16, including {hits:,} references.</p>
<p>We built each version once on 40 CPUs using the first sixth of each source file in segments 2 and 3,
rounded to whole records. Build times differed by less than two seconds on each sample.
For each sample we ran 3,840 paired requests in each mode, including counts and newest results for
intersections, alternatives, exclusions and filtered searches near the frequency thresholds.
All requested answers agreed. We took each request’s median over four timed rounds after a warm-up,
then calculated the percentiles across requests. These samples are part of the development corpus.
The 1 TB v16 numbers above exclude this prototype.</p></details>"""


def dictionary(d):
    """Development measurements for an exact literal search prototype."""
    assert sorted(map(int, d)) == [0, 2, 3, 5, 6]
    items = list(d.values())
    events = sum(x["events"] for x in items)
    checks = sum(2000 + x["targeted"] for x in items)
    scans = sum(x["direct"] for x in items)
    largest = max(x["model_saved"] / x["index"] for x in items)
    typical = [x["regular"][1][0] / x["regular"][0][0] - 1 for x in items]
    tail = max(x["targeted_us"][1][1] / x["targeted_us"][0][1] - 1 for x in items)

    def row(k, x):
        cells = []
        for test in ("regular", "targeted_us"):
            for i in range(2):
                a, b = (y[i] for y in x[test])
                cells.append(f"<td>{a:.1f} → {b:.1f}</td>")
        saved = x["model_saved"] / x["index"]
        label = "&lt;0.1%" if 0 <= saved < 0.001 else f"{saved:.1%}"
        return (f'<tr><td class=l>{k}</td><td>{x["shared"] / x["events"]:.0%}</td>'
                f'<td>{label}</td>{"".join(cells)}</tr>')

    return f"""<details id=tb-dictionary><summary>Can repeated events share one search index?</summary>
<p>In one sample, {max(x["shared"]/x["events"] for x in items):.0%} of events used a small set of repeated texts. We tried indexing each of those texts
once and keeping a list of the events with that exact text. The largest projected saving was <b>{largest:.1%}</b>
of a full index. The extra lookup increased latency by {min(typical):.0%} to {max(typical):.0%} at the median on the standard
queries. Searches for substrings of repeated texts often got faster at the median, but their p99 rose
by as much as {tail:.0%}. These results favor keeping v16’s layout.</p>
<div style="overflow-x:auto"><table id=tb16-dictionary style="width:100%">
<caption style="caption-side:top"><b>Shared texts and literal search latency.</b> The second column is the share of
events moved into the dictionary. The third is an estimate. Times are measured in microseconds from v16
to the prototype, including both counts and the newest ten IDs.</caption>
<tr><th class=l>Segment</th><th>Shared</th><th>Modeled saving</th><th>Standard median</th><th>Standard p99</th>
<th>Targeted median</th><th>Targeted p99</th></tr>
{"".join(row(k, x) for k, x in sorted(d.items()))}</table></div>
<p>We indexed texts of 1–64 bytes appearing at least 64 times in a compressed suffix trie.
Each node records occurrences weighted by repetition, the number of distinct events and the ten newest IDs.
For every substring of up to eight bytes in the dictionary we precomputed the combined answer from both indexes.
Longer queries merge both results at search time. The remaining events retain their original relative order.</p>
<p>We used the first tenth of each file, rounded to a complete record, in five development segments.
We recovered all {events:,} event texts byte for byte. The prototype and v16 agreed on {checks:,} searches,
including 2,000 standard queries per segment and substrings sampled from the dictionary.
We checked {scans} cases against direct scans near length and frequency cutoffs.
Each timing is the median of six in-memory trials per query, followed by percentiles across queries.
The two engines ran in separate passes with alternating order.</p>
<p>To estimate storage we replaced the text, offsets, row mapping, event sets, frequent-string tables,
BWT and newest-event bounds with the measured files for the remaining events. We added the trie,
posting lists, both directions of the ID mapping, text offsets and the in-memory answer table.
We charged all other files at their v16 sizes. Events with identical text can have different metadata.
The prototype handles literal searches only. It lacks a way to combine the two indexes for filters
and ranking, so full build time and any additional space for those operations remain unknown.</p></details>"""


def snapshot(data):
    """A packed copy needs to be restored before serving."""
    assert sorted(map(int, data)) == [0, 2, 3, 5]
    rows = list(data.values())
    assert all(x["control"] == x["raw"] for x in rows)

    def total(key):
        return sum(x[key] for x in rows)

    def times(key):
        return list(map(sum, zip(*(x[key] for x in rows))))

    def row(k, x):
        plain, packed = x["build_s"]
        return (f'<tr><td class=l>{k}</td><td>{x["text"]/1e9:.1f}</td><td>{x["raw"]/1e9:.1f}</td>'
                f'<td>{x["stored"]/1e9:.1f}</td><td>{1-x["stored"]/x["raw"]:.1%}</td>'
                f'<td>{plain:.1f}</td><td>{packed:.1f}</td><td>{x["restore_s"]:.1f}</td></tr>')

    raw, stored = total("raw"), total("stored")
    before, after = times("build_s")
    cpu, cpu_pack = times("cpu_s")
    return f"""<h3 id=stored-index>Smaller indexes between serving runs</h3>
<p>For logs we rarely search, we can trade startup time for storage. Packing ten files as the builder
finished them cut the stored index from {raw/1e9:.1f} to {stored/1e9:.1f} GB
(<b>{1-stored/raw:.0%} smaller</b>). The four builds took {before:.0f} seconds in total without packing
and {after:.0f} with it. Restoring the files took another {total("restore_s"):.0f} seconds.
Once restored, the index takes its full size in service.</p>
<details><summary>Storage, build cost and recovery by sample</summary>
<div style="overflow-x:auto"><table id=tb16-snapshot style="width:100%">
<caption style="caption-side:top"><b>Paired builds of a development index.</b>
Sizes in GB include the source text in both index columns. Times are in seconds.</caption>
<tr><th class=l>Segment</th><th>Text</th><th>Index</th><th>Packed</th><th>Saved</th>
<th>Build</th><th>Build + pack</th><th>Restore</th></tr>
{"".join(row(k, x) for k, x in sorted(data.items()))}</table></div>
<p>Text accounts for {(total("text")-total("text_stored"))/(raw-stored):.0%} of the saving.
We compressed the text, two offset arrays, columns, scores and five lookup tables in independent
1 MiB blocks with Zstandard level 1. The offset arrays store successive differences within each block.
An eight-byte entry per block gives its location and length. We kept blocks raw if compression
made them larger and hard-linked the remaining files, charging their full size once.</p>
<p>Each pair used 32 CPUs on the same host and the first tenth of each file rounded to whole events.
We reversed build order for two samples. Total CPU time rose {cpu_pack/cpu-1:.1%}.
One pair per sample cannot resolve small timing differences. Both builds used the same experimental
search engine. These figures are separate from the 1 TB comparison.</p>
<p>Restore time covers local reconstruction with 24 threads, with recently written files in the
filesystem cache. It excludes loading from remote storage, flushing restored files to disk, opening
the index and checking it. We verified checksums, compared every restored file byte for byte and
matched occurrence counts, event counts and the newest ten IDs for 2,000 queries per sample
across the control build, the original index and its restored copy.</p></details>"""



def reference_runs(data, baseline):
    names = {"scan": "C++ scan", "trigram": "C++ trigrams", "sa": "C++ suffix array", "duckdb": "DuckDB",
             "rg": "ripgrep", "grep": "GNU grep", "tantivy": "Tantivy"}
    assert set(data) == set(names)
    complete = [k for k in names if data[k]["shards"] == list(range(21))]
    assert set(names) - set(complete) <= {"sa"}
    ns = len(data["sa"]["shards"])
    assert ns in (20, 21) and data["sa"]["shards"] == list(range(ns))
    if ns < 21:
        names["sa"] += f" ({ns}/21 segments)"
    raw = baseline["v16"]

    def cells(values):
        return "".join(f"<td>{x}</td>" for x in values)

    def fit(name):
        row = data[name]
        workers = row["threads"] if row["build_s"] else "—"
        nums = [workers, f'{row["bytes"]/1e12:.2f}', f'{row["prep_s"]/60:.1f}',
                f'{row["build_s"]/60:.1f}' if row["build_s"] else "—",
                f'{(row["build_s"]+row["prep_s"])/60:.1f}']
        return f'<tr><td class=l>{names[name]}</td>{cells(nums)}</tr>'

    def time(x):
        if x >= 1:
            return f"{x:.2f} s"
        if x >= .001:
            return f"{x*1e3:.1f} ms"
        return f"{x*1e6:.1f} µs"

    def latency(name, field="events"):
        row = data[name]
        key = "events_s" if field == "events" else "count_s"
        denom = row["event_attempts"] if field == "events" else ns * 2000
        answered = row[field]
        assert 0 < answered <= denom
        values = [f"{answered:,} / {denom:,}"] + [time(x) for x in row[key] + row["matched_" + key]]
        return f'<tr><td class=l>{names[name]}</td>{cells(values)}</tr>'

    def category(label):
        return f'<tr><th class=l colspan=6>{label}</th></tr>'

    tri, sa, tv = data["trigram"], data["sa"], data["tantivy"]
    assert tri["events"] == tri["top"] == 42000
    assert sa["occ"] == ns * 2000
    assert not any(data[k]["missing_early"] for k in ("scan", "trigram"))
    assert tv["events"] == 21 * (2000 - 17)
    assert sa["events"] == sa["top"] and tv["events"] == tv["top"]
    assert all(data[k]["events"] == data[k]["event_attempts"] for k in ("rg", "grep", "scan", "duckdb"))
    assert all(data[k]["top"] == 2100 for k in ("scan", "duckdb"))
    assert not any(data[k]["diff_" + f] for k in names if k != "tantivy" for f in ("events", "top", "occ"))
    return f"""<h3 id=tb-baselines>Search speed and storage on the same 1 TB</h3>
<p>The C++ trigram index used {tri['bytes']/1e12:.2f} TB versus {raw['bytes']/1e12:.2f} TB for ilogs.
For an event count and the ten newest matches on one segment, its median was {time(tri["events_s"][0])}
versus {time(tri["matched_events_s"][0])} for ilogs. Both returned identical answers on all 42,000 requests.
The suffix array counted occurrences, including overlaps, slightly faster at the median.
For that task ilogs was faster at p99.</p>
<div style="overflow-x:auto"><table id=tb-local style="width:100%">
<caption style="caption-side:top"><b>Single-segment searches.</b> Each row pairs the baseline and v16
on precisely the requests the baseline answered. These times exclude network and merging costs.</caption>
<tr><th class=l>Engine</th><th>Answered / tried</th><th>Median</th><th>p99</th><th>v16 median</th><th>v16 p99</th></tr>
{category('Count matching events and return the newest ten')}
{''.join(latency(k) for k in ('scan','trigram','sa','duckdb'))}
{category('Count matching events only, with v16 also returning the newest ten')}
{latency('rg')}{latency('grep')}
{category('Count all occurrences')}
{latency('sa','occ')}
</table></div>
<p>Every completed literal result agreed with ilogs. The suffix array skipped event enumeration
on {sa["occ"]-sa["events"]:,} searches with over 20 million occurrences in a segment. Its occurrence counts
covered {sa["occ"]:,} searches across {ns} segments.
{"The last segment was interrupted, so we omit this engine from the build comparison." if ns < 21 else ""} The line-based engines replace embedded newlines with spaces,
so agreement on this query set need not extend to arbitrary strings.</p>
<details><summary>Build time, storage and token matching</summary>
<div style="overflow-x:auto"><table id=tb-baseline-fit style="width:100%">
<caption style="caption-side:top"><b>Storage in TB and minutes summed over all 21 segments.</b>
Preparation converts local JSONL to the input each tool needs. The ilogs build includes that work.
C++ build times exclude loading prepared files into memory. All times exclude input transfer to the machine.</caption>
<tr><th class=l>Engine</th><th>Build threads</th><th>TB</th><th>Prep</th><th>Build</th><th>Total</th></tr>
<tr><td class=l>ilogs v16</td><td>128</td><td>{raw['bytes']/1e12:.2f}</td><td>incl.</td>
<td>{raw['build_s']/60:.1f}</td><td>{raw['build_s']/60:.1f}</td></tr>
{''.join(fit(k) for k in complete)}
</table></div>
<p>The C++ engines store text and event offsets plus any index. The line scans use plain text.
DuckDB reports memory in use after the queries. Tantivy keeps token positions and event IDs
without the text. The ilogs index includes text, filters and ranking data.</p>
<p>Tantivy searches token phrases. Seventeen queries produced no tokens. It answered {tv['events']:,} of 42,000 requests, with
a median of {time(tv['events_s'][0])} and p99 of {time(tv['events_s'][1])}.
Compared with matching arbitrary substrings, event counts differed on {tv['diff_events']:,}
requests and newest results on {tv['diff_top']:,}. These are different search semantics.</p>
<p>Each segment used the same ordered queries. GNU grep took the first 40, ripgrep, DuckDB and the
C++ scan took the first 100, and the other engines tried all 2,000 per completed segment. The scan, ripgrep and DuckDB were
configured for 112 threads. GNU grep used one process. Both grep timings include process startup. The C++ indexes searched on one thread,
except that trigrams fall back to a scan for strings shorter than three bytes.
DuckDB ran two statements for the count and the newest events. The suffix array timed occurrence
counts after event lookup. We timed ilogs in the opposite order and averaged its two passes per request.
The second lookup can benefit from a warm cache. Hosts and build thread counts varied between engines.</p></details>"""


def archive_trial(data):
    rows = data["builds"]
    assert len(rows) == 8

    def total(key):
        return [sum(row[arm][key] for row in rows) for arm in ("baseline", "candidate")]

    def change(v):
        return v[1] / v[0] - 1

    def latency(key, label):
        row = data[key]
        values = [change(row[k]) for k in ("p50_us", "p99_us", "total_s")]
        cells = "".join(f"<td>{x:+.0%}</td>" for x in values)
        return f'<tr><td class=l>{label}</td><td>{row["n"]:,}</td>{cells}</tr>'

    n = sum(x["text"] for x in rows)
    events = sum(x["events"] for x in rows)
    index = total("index")
    wall = total("wall_s")
    text = sum(x[1] for x in (total("payload"), total("directory")))
    cold = data["cold"]
    warmed = ""
    extra = ""
    if "resident" in data:
        held = data["resident"]
        assert held["n"] == cold["n"]
        extra = latency("resident", "Cold disk, directory in RAM")
        warmed = f"""<p>A second run kept the directory in RAM, used a smaller lookup interval and
compared template fragments directly. At eight bytes per event for the directory, the median changed
by {change(held["p50_us"]):+.0%} and total time by {change(held["total_s"]):+.0%} against its own
v16 control on the same queries. We changed all three together.</p>"""
    return f"""<h3 id=archive-trial>How much can the live index share?</h3>
<p>A prototype cut the live index by <b>{-change(index):.1%}</b>, from {index[0]/1e9:.1f} to
{index[1]/1e9:.1f} GB on {n/1e9:.1f} GB of text. Build time barely moved.
Identical events point to one copy. A changed event can borrow up to eight spans from
earlier uncompressed events, so reading a span takes one hop. Including the directory,
the text itself fell to {text/1e9:.1f} GB. More compact row, set and score indexes account
for the rest of the savings.</p>
<p>The extra reads matter. On cold local disk, the median search took {change(cold["p50_us"]):.0%}
longer and the total rose {change(cold["total_s"]):.0%}. In RAM, long literals took
{change(data["long_ram"]["total_s"]):.0%} longer in total. We kept v16 as the reference.</p>
<details><summary>Builds, search latency and exactness on eight development samples</summary>
<p>Each sample takes roughly the first twelfth of every input file in one segment.
We built both versions on the same host with 32 threads, alternating which went first.
Summed build time went from {wall[0]:.0f} to {wall[1]:.0f} seconds and CPU time changed by
{change(total("cpu_s")):+.1%}. One pair per sample cannot establish a build speedup.
All {events:,} events reconstructed byte for byte. Both versions agreed on occurrences,
event counts and the newest ten IDs for {len(rows)*2000:,} sample–query pairs.</p>
<div style="overflow-x:auto"><table id=archive-latency style="width:100%">
<caption style="caption-side:top"><b>Search time relative to v16.</b> Negative values are faster.
Long literals are the 47 to 1,000 byte subset of the mixed requests.</caption>
<tr><th class=l>Requests and storage</th><th>Requests</th><th>Median</th><th>p99</th><th>Total</th></tr>
{latency("paired_ram", "Near thresholds, RAM")}
{latency("paired_disk", "Near thresholds, warm disk")}
{latency("mix_ram", "Mixed, RAM")}
{latency("mix_disk", "Mixed, warm disk")}
{latency("long_ram", "Long literals, RAM")}
{latency("long_disk", "Long literals, warm disk")}
{latency("cold", "Mixed, cold disk")}
{extra}</table></div>
<p>We pooled per-request medians from four alternating rounds on four samples.
The mix includes literal, regular expression and ranked queries. The other four samples
used a smaller mix with two rounds. Before each cold request we asked Linux to evict
the local index pages and cleared the engine’s page state. The process read
{cold["bytes_read"][0]/1e9:.1f} GB on v16 and {cold["bytes_read"][1]/1e9:.1f} GB on the prototype.
The cold and warm workloads differ. Each row compares matching requests on the two versions.
All requested answers matched. These measurements are local to a single segment and do
not establish the cost of searching 100 TB.</p>{warmed}</details>"""


def scale_trial(data):
    def totals(rows, field):
        return [sum(item[field][j] for item in rows.values()) for j in range(2)]

    def ratio(xs):
        return xs[1]/xs[0] - 1

    def row(name, group):
        rows = data[group]
        size = totals(rows, "size")
        wall = totals(rows, "wall_s")
        cpu = totals(rows, "cpu_s")
        return f"""<tr><td class=l>{name}</td><td>{size[0]/1e9:.1f} → {size[1]/1e9:.1f}</td>
<td>{ratio(size):+.1%}</td><td>{wall[0]:.0f} → {wall[1]:.0f}</td><td>{ratio(wall):+.1%}</td>
<td>{ratio(cpu):+.1%}</td></tr>"""

    def latency(name, group, workload):
        def cell(k):
            x = data[group][k][workload]
            return "".join(f'<td>{ratio(x[stat]):+.1%}</td>' for stat in ("p50_us", "p99_us", "sum_s"))
        return f'<tr><td class=l>{name}</td>{cell("0")}{cell("3")}</tr>'

    assert set(data) == {"plain", "archive", "cold_repeat", "cold_fresh"}
    same = data["cold_repeat"]
    fresh = data["cold_fresh"]
    def show(row, key):
        return " → ".join(f"{n / 1000:.1f}" for n in row[key])

    from statistics import median
    old, new = [median(v) for v in same["original_tail_ms"]]
    out = []
    for key, label in (("plain", "Raw"), ("archive", "Shared")):
        assert set(data[key]) == {"0", "3"}
        for what, desc in (("mix_ram","mixed RAM"), ("mix_disk","mixed warm disk"),
                           ("paired_ram","threshold RAM"), ("paired_disk","threshold warm disk")):
            out.append(latency(label + ", " + desc, key, what))
    out.append(latency("Raw, mixed cold disk", "plain", "cold_disk"))
    text = sum(item["text"] for item in data["plain"].values())
    cold = data["plain"]["3"]["cold_disk"]
    assert cold["tail_family"] == "rank_regex"
    times = [[round(t) for t in arm] for arm in cold["tail_ms"]]
    raw = data["plain"]
    shared = data["archive"]
    ram = sorted(ratio(x["mix_ram"]["sum_s"]) for x in shared.values())
    threshold = max(ratio(x[f"paired_{m}"]["p99_us"]) for x in raw.values() for m in ("ram","disk"))
    return f"""<h3 id=scale-trial>Do the savings hold on full segments?</h3>
<p>With the original text intact, the new index took <b>{-ratio(totals(raw,"size")):.1%} less space</b>
on two full development segments ({text/1e9:.1f} GB of text). Build CPU time fell
{-ratio(totals(raw,"cpu_s")):.1%}. Near the search thresholds, p99 latency rose at most {threshold:.1%}.
Sharing text saved more space but raised total time for mixed requests in RAM by
{ram[0]:.0%} to {ram[1]:.0%}.</p>
<p>
The first segment has long events and the other has over six times as many shorter events.
The raw prototype keeps the text contiguous and packs event offsets alongside the
changes to rows, sets and score lists. The shared prototype uses one-hop references
and an earlier version of the offset tables. Each had its own v16 control. With only two pairs per prototype, wall time is noisy.</p>
<div style="overflow-x:auto"><table id=scale-fit style="width:100%">
<caption style="caption-side:top"><b>Two builds per version, summed.</b> Each pair used 88 CPUs
on the same host. The order flipped between segments. Percent changes use each prototype’s own v16 control.</caption>
<tr><th class=l>Prototype</th><th>Index (GB)</th><th>Size</th><th>Build (s)</th>
<th>Wall</th><th>CPU</th></tr>
{row("Raw", "plain")}{row("Shared", "archive")}</table></div>
<p>Cold disk was less consistent. On the segment with shorter events, p99 rose
{ratio(cold["p99_us"]):.0%}, from {cold["p99_us"][0]/1000:.0f} to {cold["p99_us"][1]/1000:.0f} ms.
With 352 requests, that percentile is the fourth slowest. A ranked regular expression at
that point took {times[1][0]} and {times[1][1]} ms in the two rounds, against
{times[0][0]} and {times[0][1]} ms on v16. Total time changed by {ratio(cold["sum_s"]):+.1%}.</p>
<p>We rebuilt both indexes in reverse order and ran the same cold requests eight times.
The p99 was {show(same, "p99_us")} ms (v16 → raw). The median for that particular expression was
{old:.1f} → {new:.1f} ms. A second rebuild with a different draw of 352 requests gave
{show(fresh, "p99_us")} ms at p99. Total time changed by {ratio(same["sum_s"]):+.1%} on the
original requests and {ratio(fresh["sum_s"]):+.1%} on the second draw. All requested answers agreed.</p>
<details><summary>Typical and tail latency on each segment</summary>
<div style="overflow-x:auto"><table id=scale-search style="width:100%">
<caption style="caption-side:top"><b>Search time relative to the paired v16 build.</b> Negative is faster.
Total is the sum of per-query medians. The mix includes literals, regular expressions and ranking.</caption>
<tr><th></th><th colspan=3>39 million events</th><th colspan=3>250 million events</th></tr>
<tr><th class=l>Workload</th><th>Median</th><th>p99</th><th>Total</th><th>Median</th><th>p99</th><th>Total</th></tr>
{"".join(out)}</table></div>
<p>Every build matched the earlier 1 TB run on all 2,000 queries per segment,
including occurrence counts, distinct events and the newest ten IDs. Both prototypes
reproduced every byte of text. On each segment we also compared 3,840 requests near
thresholds and 1,680 mixed requests over four rounds. We tested the raw version on
352 more requests over two rounds with requests to evict the index pages before each search. Requested answers agreed.
For newest-only queries we allowed the engine to omit an unrequested count.
These two segments helped develop the prototypes. They do not measure transfer to new data.</p></details>"""


def distributed_search(d):
    assert (d["requests"], d["passes"], d["segments"], d["workers"]) == (2000, 3, 21, 4)
    assert d["segments_per_worker"] == [5, 5, 5, 6] and not d["ram"]
    assert d["documents"] == 4554170931 and d["threads_per_build"] == 64
    times = d["timing"]
    passes = d["per_pass"]
    assert len(passes) == d["passes"]
    def show(key):
        return " → ".join(f'{1e6 * run["events_s"][key]:,.0f}' for run in passes)

    def cells(values):
        return "".join(f"<td>{1e6 * v:,.0f}</td>" for v in values)

    def row(label, key):
        return f'<tr><td class=l>{label}</td>{cells(times[key + "_s"])}{cells(times[key + "_max_s"])}</tr>'

    return f"""<h3 id=tb-network>Searching all 21 segments over the network</h3>
<p>The median wait was <b>{1e6*times["events_s"][0]:,.0f} µs</b> for an exact event count
and the ten newest matching IDs across {d["documents"]/1e9:.2f} billion events.
Four machines ran v16 from local disk, with five or six segments each.
The client ran on one of them. It sent each request to all four, waited for every reply,
summed the counts and merged the IDs in segment order.</p>
<div style="overflow-x:auto"><table id=tb-client style="width:100%">
<caption style="caption-side:top"><b>Measured latency in µs on 1 TB.</b> The client time includes
communication and merging. The slowest worker time covers search alone.</caption>
<tr><th class=l>Request</th><th>Client median</th><th>Client p99</th><th>Worker median</th><th>Worker p99</th></tr>
{row("Occurrences", "count")}
{row("Events + newest ten", "events")}
<tr><td class=l>Echo</td>{cells(d["echo_s"])}<td>–</td><td>–</td></tr>
</table></div>
<details><summary>How we measured the requests and checked the answers</summary>
<p>One client issued one request at a time over persistent connections. Workers had identical
query lists. Each request sent a query ID with padding equal to the string length. We timed
1,000 echoes without a search, then three passes over 2,000 strings, alternating the order
of the two operations. Each column summarizes per-string medians across passes, except
for the echoes. For events and newest IDs, client medians by pass were {show(0)} µs
and p99s were {show(1)} µs. We left the OS cache intact after each build and between passes.
Other jobs shared these machines. There was no competing query load on this index.</p>
<p>We checked the query list, segment order and event counts, then compared every reply
with a separate merge of the 21 individual segment results. All 6,000 occurrence counts, event counts and newest lists matched. Each worker built its segments in sequence using 64 CPUs.
The index occupied {d["index_bytes"]/1e12:.2f} TB. The longest sum of build times on a worker
was {d["build_worker_max_s"]/60:.1f} minutes, excluding input staging and scheduling.</p></details>"""


def build_trials(d):
    from statistics import median

    def totals(samples, field):
        return [sum(values) for values in zip(*(item[field] for item in samples))]

    def change(values):
        return values[1] / values[0] - 1

    def seconds(pair):
        return " → ".join(f"{v:.1f}" for v in pair)

    def row(name, samples):
        size, wall, cpu = [totals(samples, k) for k in ("size", "wall", "cpu")]
        n = sum(x["text"] for x in samples)
        return f"""<tr><td class=l>{name}</td><td>{n/1e9:.1f}</td><td>{seconds(wall)}</td>
<td>{change(wall):+.1%}</td><td>{change(cpu):+.1%}</td><td>{change(size):+.1%}</td></tr>"""

    stage, early = [list(d[k].values()) for k in ("stage", "early")]
    small = d["columns"]
    assert len(stage) == len(early) == 2 and len(small) == 4
    assert all(x["size"][0] == x["size"][1] for x in stage + early)
    slow = max(stage, key=lambda r:r["step"][0])
    quick = min(stage, key=lambda r:r["step"][0])
    peak = sorted((x["peak"][1] - x["peak"][0]) / 1e9 for x in stage)
    assert peak[0] > 0
    col = totals(small, "columns")
    startup = [median(x["startup"]["disk_seconds"][j] for x in small) for j in range(2)]
    private = [median(x["startup"]["ram_RssAnon"][j] for x in small) * 1024 / 1e6 for j in range(2)]
    tail = max(v["p99"] for x in small for v in x["latency"].values())
    probes = sum(sum(v["n"] for v in x["latency"].values()) for x in small)
    more = extra = ""
    if "large_columns" in d:
        full = d["large_columns"]
        more = row("Compress columns", [full])
        at = full["startup"]["disk_seconds"]
        extra = f"""On the full segment, opening in disk mode took {at[0]:.2f} → {at[1]:.2f} s
(the mean of two opens per version)."""
    return f"""<h3 id=build-trials>Which changes cut the time to build?</h3>
<p>Keeping intermediate files in memory saved {1 - totals(stage,'wall')[1] / totals(stage,'wall')[0]:.1%}
across two builds. Most of that came from one segment, where preparing the files took
{seconds(slow["step"])} s. The other took {seconds(quick["step"])} s.
We cap temporary storage at one fifth of the memory budget and one third of free shared memory.
If the sort needs the space, the builder moves the files to disk. Peak anonymous and shared memory
together rose by {peak[0]:.1f} GB and {peak[1]:.1f} GB on the two segments.</p>
<div style="overflow-x:auto"><table id=build-changes style="width:100%">
<caption style="caption-side:top"><b>Each change compared with its own control.</b>
The first two changes each ran on two different full segments in opposite build orders.
Full segments used 88 CPUs and the four smaller samples used 32. Times sum across builds.
The changes overlap, so the percentages do not add up to a combined saving.</caption>
<tr><th class=l>Change</th><th>Text (GB)</th><th>Build (s)</th><th>Wall</th><th>CPU</th><th>Size</th></tr>
{row("Stage temporary files in memory", stage)}
{row("Prepare lookup tables earlier", early)}
{more}
{row("Compress columns, smaller samples", small)}</table></div>
<p>The lookup tables let the reader open a segment without recomputing summaries.
We can build them as soon as row IDs and columns are ready, while other lists are still being written.
Making the tables took longer in isolation ({seconds(totals(early,"step"))} s),
but less of that work delayed the end of each build.</p>
<details><summary>Column compression, memory costs and checks</summary>
<p>Search reads all the metadata columns and classifier scores at startup.
We compressed each file as independent 1 MiB zstd frames when that saved at least one eighth.
On the four smaller samples these files shrank from {col[0]/1e9:.2f} GB to {col[1]/1e6:.0f} MB.
The reduction in the whole index ranged from {min(-change(x["size"]) for x in small):.1%}
to {max(-change(x["size"]) for x in small):.1%}. Logs with less repetition may gain less.</p>
<p>With disk-backed search the median time to open a segment rose from {1000*startup[0]:.0f} to {1000*startup[1]:.0f} ms.
{extra} In RAM, each process holds its own decoded arrays. Median anonymous memory on the smaller samples
rose from {private[0]:.0f} to {private[1]:.0f} MB as file-backed memory fell. These medians use each sample’s
median of three new processes per version after one warmup.</p>
<p>Every pair agreed on 2,000 occurrence counts, distinct event counts and newest-ten lists.
We also compared nine or ten output files byte for byte for the scheduling changes.
A separate zstd decoder recovered both original column files. On the smaller samples, all
{probes:,} mixed and near-threshold requests across RAM and warm disk agreed on the requested answers
in a warmup and four timed rounds. The largest p99 increase across these sample and workload pairs
was {tail-1:.1%}. All samples here were used for development.</p></details>"""

def infini_trial(d):
    engines = {"igm": "infini-gram-mini", "infinigram": "infini-gram (GPT-2)"}
    names = {**engines, "v16": "ilogs v16", "sa": "C++ suffix array"}
    mini = d["igm"]
    a = mini["measurements"]
    tables, comparisons, coverage = [], [], []

    def latency(p):
        return " / ".join(f"{t:,.1f}" for t in p)

    for key, name in engines.items():
        x = d[key]
        rows = []
        for engine, run in x["measurements"].items():
            threads = ", ".join(map(str, run["threads"]))
            rows.append(f"""<tr><td class=l>{names[engine]}</td><td>{threads}</td>
<td>{run['index']/1e9:,.1f}</td><td>{run['build_s']/60:,.1f}</td>
<td>{latency(run['serial'])}</td><td>{latency(run['parallel'])}</td></tr>""")
        ids = ", ".join(map(str, x["segments"]))
        tables.append(f"""<div style="overflow-x:auto"><table id=counts-{key} style="width:100%">
<caption style="caption-side:top"><b>{name} and controls on the same {x["text"]/1e9:,.1f} GB of text.</b>
{len(x["segments"])} of 21 segments ({ids}). Count times in µs show p50 / p99.</caption>
<tr><th class=l>Engine</th><th>Threads</th><th>Index (GB)</th><th>Build (min)</th>
<th>Serial (µs)</th><th>Ideal parallel (µs)</th></tr>{''.join(rows)}</table></div>""")
        coverage.append(f"""<tr><td class=l>{name}</td><td>{x["local"]["occ"][1]:,}</td>
<td>{x["attempted"] - x["timeout"]:,}</td><td>{x["timeout"]:,}</td><td>{x["missing"]:,}</td></tr>""")
        for scope in ("local", "merged"):
            cells = "".join(
                f"<td>{changed:,} / {n:,}</td>"
                for changed, n in (x[scope][field] for field in ("occ", "events", "top"))
            )
            comparisons.append(f"<tr><td class=l>{name}</td><td>{scope.title()}</td>{cells}</tr>")
    local = mini["local"]
    return f"""<h3 id=infini>How much space can a smaller count index save?</h3>
<p>On {mini["text"]/1e9:,.1f} GB of text, infini-gram-mini used
{a["igm"]["index"]/a["v16"]["index"]:.0%} of the space of ilogs v16 and took
{a["igm"]["build_s"]/a["v16"]["build_s"]:.0f}× as long to build.
All {local["occ"][1]:,} local byte counts agreed. Finding the matching events was harder.
Of {mini["attempted"]:,} requests, {mini["timeout"]:,} timed out.
Among the {local["events"][1]:,} that finished, {local["events"][0]:,} distinct event counts
and {local["top"][0]:,} newest-ten {"list" if local["top"][0] == 1 else "lists"} differed from a direct scan.</p>
<p>These comparisons cover only the segments each engine finished counting.
Early completions may favor easier inputs. Each comparison uses its own matched controls.
The GPT-2 version looks for whole tokens, so its answers can differ from byte searches even
when both engines are correct.</p>
{''.join(tables)}
<p>Build times sum measured local builds. The suffix array excludes input preparation.
For each of 2,000 queries we sum the segment times for the serial estimate and take the slowest
segment for ideal parallel execution. Both estimates exclude communication and merging.
We average two v16 runs per query and exclude GPT-2 query tokenization.</p>
<details><summary>Coverage, timeouts and agreement with byte search</summary>
<div style="overflow-x:auto"><table id=infini-coverage style="width:100%">
<caption style="caption-side:top"><b>Local requests across 21 segments.</b>
We requested 42,000 counts per engine and allowed 20 seconds per query and segment to enumerate
matches for the first 100 queries. The last three columns cover these 2,100 requests.</caption>
<tr><th class=l>Engine</th><th>Counts</th><th>Answered</th><th>Timed out</th><th>Unobserved</th></tr>
{''.join(coverage)}</table></div>
<div style="overflow-x:auto"><table id=infini-agreement style="width:100%">
<caption style="caption-side:top"><b>Differences / requests answered by both engines.</b>
Local answers use individual segments. Merged answers cover each engine’s listed subset.</caption>
<tr><th class=l>Engine</th><th>Scope</th><th>Occurrences</th><th>Distinct events</th><th>Newest ten</th></tr>
{''.join(comparisons)}</table></div>
<p>We checked local occurrence counts against the byte suffix array and local events against a scan.
The comparisons with v16 gave the same totals. Merged answers use the suffix array as a reference.
Ten newer matches can settle a newest-ten list even if an older segment times out.
Unobserved requests include interrupted runs. Preemptions before counts were saved cost
{d["lost_s"]/3600:,.1f} allocation hours including staging, excluded from the build sums above.</p></details>"""
