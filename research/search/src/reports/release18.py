"""Paired comparisons for format 7. Inputs contain aggregate measurements only."""


def delta(t):
    return f"{t[1] / t[0] - 1:+.1%}"


def pair(t, unit=1, digits=1):
    return " → ".join(f"{v / unit:,.{digits}f}" for v in t)


def table(name, caption, headers, body):
    cols = "".join(f"<th>{h}</th>" for h in headers[1:])
    return f"""<div style="overflow-x:auto"><table id={name} style="width:100%">
<caption style="caption-side:top">{caption}</caption>
<tr><th class=l>{headers[0]}</th>{cols}</tr>{"".join(body)}</table></div>"""


def row(name, *values):
    return f"<tr><td class=l>{name}</td>" + "".join(f"<td>{v}</td>" for v in values) + "</tr>"


def paired18(data, audit):
    d = data["all"]
    assert d["segments"] == 21 and d["times"]["events"]["n"] == 42000
    factor = 100e12 / d["source"]
    staged = data["staged_jsonl_bytes"] * factor / 1e12
    size, wall, cpu = (d[k]["total"] for k in ("bytes", "wall_s", "cpu_s"))
    sizes = d["files"]
    assert size[0] > size[1] and d["bytes"]["improved"] == 21

    def build(label, r):
        n, t = r["bytes"]["total"], r["wall_s"]["total"]
        return row(label, r["segments"], pair(n, 1e12, 2), delta(n), pair(t, 60), delta(t), delta(r["cpu_s"]["total"]))

    fit = table(
        "tb18-fit",
        "<b>1 TB, v17 → v18.</b> Each pair ran on the same 88 CPUs. Times sum individual builds, excluding staging. The final two rows regroup the same 21 pairs by order.",
        ["Group", "Segments", "Index (TB)", "Size", "Build (min)", "Time", "CPU time"],
        [build(label, data[key]) for label, key in (
            ("All", "all"), ("Development", "development"), ("Remaining segments", "transfer"),
            ("v17 first", "baseline_first"), ("v18 first", "candidate_first")
        )],
    )
    files = {name: [s[name] for s in sizes] for name in ("rows.bin", "grams.bin", "text.bin")}
    files["Other"] = [v - sum(x[i] for x in files.values()) for i, v in enumerate(size)]
    components = table(
        "tb18-files", "<b>Space by component in GB.</b> Positive savings mean less space.",
        ["Component", "v17 → v18", "Saved"],
        [row(label, pair(vals, 1e9), f"{(vals[0]-vals[1])/1e9:,.2f}") for label, vals in zip(
            ["Event IDs in suffix order", "Three-byte strings", "Original text", "All other files"], files.values(), strict=True)],
    )
    q = d["times"]
    f = d["families"]
    labels = [
        ("Occurrences", "count"), ("Events and newest ten", "events"),
        ("Mixed, RAM", "mix_ram"), ("Mixed, warm disk", "mix_disk"),
        ("Near frequency thresholds, RAM", "paired_ram"), ("Near frequency thresholds, warm disk", "paired_disk"),
        ("Varying result limits, RAM", "guard_ram"), ("Varying result limits, warm disk", "guard_disk"),
    ]
    def timing(label, x):
        a, b = x["median_us"], x["p99_us"]
        return row(label, f'{x["n"]:,}', pair(a, digits=2), delta(a), pair(b, digits=2), delta(b))

    search = table(
        "tb18-queries", "<b>Single-segment search in µs, v17 → v18.</b> Each query and segment gets one vote. These timings exclude network and merging.",
        ["Request", "Pairs", "Median", "Change", "p99", "Change"],
        [timing(label, q[key]) for label, key in labels],
    )
    def family(label, suite, name):
        a, b = (f[f"{suite}_{mode}/{name}"] for mode in ("ram", "disk"))
        assert a["n"] == b["n"]
        return row(label, f'{a["n"]:,}', *(delta(t[k]) for t in (a, b) for k in ("median_us", "p99_us", "total_s")))

    chosen = [
        ("Short prefix, ranked", "mix", "rank_popular"), ("Long prefix, ranked", "mix", "rank_rare"),
        ("Literal, newest", "mix", "literal_newest"), ("Exclusion, newest", "paired", "common_except_newest"),
        ("Two terms, newest", "paired", "marginal_pair_newest"),
    ]
    limits = [1, 10, 50, 63, 64, 65, 500, 1000, 1025]
    tail = table(
        "tb18-tail", "<b>Change from v17 by search type.</b> Positive means slower. The total sums the median time of each request. Each of the last nine rows uses the same 40 terms per segment.",
        ["Search", "Pairs per mode", "RAM median", "RAM p99", "RAM total", "Disk median", "Disk p99", "Disk total"],
        [family(*args) for args in chosen] + [family(f"Top {k}", "guard", f"rank_k{k}") for k in limits],
    )
    checked = sum(q[key]["n"] for _, key in labels[2:])
    assert q["guard_disk"]["n"] == q["guard_ram"]["n"] == len(limits) * 40 * 21
    starts = d["startup"]
    rare = [f[f"mix_{m}/rank_rare"]["p99_us"] for m in ("ram", "disk")]
    assert audit["different"] == 0 and audit["default_timeouts"] == 0 and d["optional_count_changes"] == 0
    return f"""<h3 id=tb-v18>v18 on 1 TB of logs</h3>
<p>v18 used <b>{1 - size[1]/size[0]:.1%} less space</b> than v17 and was smaller on all 21 segments.
Summed build time fell by {1 - wall[1]/wall[0]:.1%}, with lower times on {d["wall_s"]["improved"]} segments.
The order of the builds mattered more than the version, so we saw no clear speedup.
For mixed searches, median latency changed by {delta(q["mix_ram"]["median_us"])} in RAM and
{delta(q["mix_disk"]["median_us"])} on warm disk.</p>
{fit}
<p>v18 finished sooner in aggregate when it ran first and later when it ran second.
We kept all 21 pairs, including the last pair, where a separate job started on the same host
during the v17 build. That pair accounts for {data["last_pair"]["wall_s"]["total"][0] - data["last_pair"]["wall_s"]["total"][1]:.0f}
of the {wall[0] - wall[1]:.0f} seconds saved across all pairs.</p>
<p>With the same mix and segment size, scaling linearly to 100 TB gives <b>{size[1]*factor/1e12:,.0f} TB</b>
of index, {(size[0] - size[1])*factor/1e12:,.1f} TB less than v17, and {wall[1]*factor/3600:,.0f} hours on one 88-CPU worker. That estimate covers one copy and
excludes data transfer, replication and coordination. We chose the design on segments 0–8 and froze the
engine before running it on 9–20. Earlier versions used the entire collection, so this checks transfer
within one source.</p>
{input_mix18(data["length_groups"])}
<details><summary>What could limit build speed at 100 TB?</summary>
<p>At the measured input mix, flushing all expanded JSONL to local disk adds {staged:.0f} TB to the
{size[1]*factor/1e12:.0f} TB of index writes. Even with perfect overlap, that takes at least
{(size[1]*factor/1e12+staged)*1000/3600:.0f} hours on a device sustaining 1 GB/s.
For two independent 88-CPU workers to finish in {wall[1]*factor/7200:.0f} hours, their
combined write rate would need to average {(size[1]+data["staged_jsonl_bytes"])/wall[1]*2/1e9:.2f} GB/s.
If the expanded files also come back from disk once, the minimum combined read and write
rate rises to {(size[1]+2*data["staged_jsonl_bytes"])/wall[1]*2/1e9:.2f} GB/s. These lower bounds omit
other temporary files and checksum reads. Keeping the expanded files in memory would avoid
those writes. A short-lived file in the page cache may also disappear before it reaches disk.</p></details>
<details><summary>How the pointers work</summary>
<p>Adjacent suffixes often refer to the same sequence of events after shifting one byte.
A row block can point to an existing sequence, sometimes skipping a gap. The builder reserves
the target blocks so the reader follows at most one such pointer. Separately, identical events
in the same group share postings for three-byte strings. The builder checks every byte before
sharing. Each logical event keeps its identity and still counts toward term frequency.</p>
{components}
<p>Median open time was {pair(starts["ram_open_s"], digits=2)} seconds in RAM and
{pair(starts["disk_open_s"], digits=2)} seconds in disk mode. Maximum sampled build memory,
including shared memory and excluding the filesystem cache, was
{pair(d["memory"]["step_peak_bytes"]["maximum"], 1e9)} GB. Total CPU cost was {pair(cpu, 3600)} CPU-hours.</p></details>
<p>The main tradeoff was in the slowest searches. For longer prefixes ranked by score, p99 fell from {rare[0][0]/1000:.1f} to
{rare[0][1]/1000:.1f} ms in RAM and from {rare[1][0]/1000:.1f} to {rare[1][1]/1000:.1f} ms on warm disk.
For a single string, p99 for the event count and newest ten rose {q["events"]["p99_us"][1] / q["events"]["p99_us"][0] - 1:.1%}.
For some requests with one-byte scores and at most 64 results, v18 limits the work spent
checking candidates before switching strategies. For newest matches, it can also combine
complete lists of events for several terms and exclude unwanted events directly.</p>
{search}
<details><summary>Search costs around the change in strategy at 64 results</summary>
<p>We tested short and long byte strings from the beginning and interior of sampled events with
different minimum scores. The requested limit alone does not determine which strategy runs.
The longer prefixes in the mixed workload use 10–28 bytes and ask for 10 or 50 results.</p>
{tail}</details>
<details><summary>How we verified the answers</summary>
<p>All 42,000 query and segment pairs matched both historical v16 runs and fresh v17 controls for
occurrences, distinct events and the ordered ten newest IDs. The first two rows use the average
of two RAM runs in opposite order. Each remaining row uses four timed rounds after warmup.
Both versions alternated in batches of 32 on the same CPU. All {checked:,} request and mode
combinations agreed on requested counts, ordered IDs and scores in every round. We checked
optional counts against explicit requests. No optional counts changed availability.</p>
<p>On separate logs previously used to test v16 and v17, {audit["requests"]:,} requests agreed
across three builds, including incremental additions. A separate Python scan answered
{audit["python"]:,} of {audit["attempted"]:,} checks. Three searches on short events exceeded the Python time limit.
With smaller chunks and a longer time limit, we rechecked all {audit["short_rechecked"]} short-event searches.
For some regular expressions the scan first ruled out events missing required substrings in order.
Python’s regular expression engine still checked every match.
Both versions matched Python on counts and the ordered ten newest IDs. The full test suite passed all {audit["tests"]} cases. A randomized reference test found no
differences in {audit["compared"]:,} comparisons and omitted {audit["omitted"]:,} under its
runtime and reference limits. One call exceeded the time limit with row lookup forced off. No default call timed out.</p></details>"""


def network18(prior, new):
    for key in ("segments", "workers", "documents", "requests", "passes", "ram",
                "threads_per_build", "text_bytes", "segments_per_worker"):
        assert prior[key] == new[key], key
    assert not new["ram"] and new["workers"] == 4 and new["passes"] == 3 and new["requests"] == 2000

    def fmt(pair):
        return " / ".join(f"{t * 1e6:,.0f}" for t in pair)

    def line(v, data):
        h = data["timing"]
        return row(v, fmt(h["count_s"]), fmt(h["events_s"]), fmt(h["events_max_s"]), fmt(data["echo_s"]))

    client = table(
        "tb18-client", "<b>1 TB across four hosts, median / p99 in µs.</b> Client times include the network, the search and the merge. The worker column measures search alone on the slowest worker for each event request. Echo omits search.",
        ["Version", "Occurrences", "Events + newest ten", "Slowest worker", "Echo"],
        [line("v17", prior), line("v18", new)],
    )
    passes = table(
        "tb18-passes", "<b>Individual passes, median / p99 in µs.</b> The first pass uses the cache left by the build.",
        ["Pass", "v17 count", "v18 count", "v17 events + newest ten", "v18 events + newest ten"],
        [row(i + 1, *(fmt(t["per_pass"][i][k]) for k in ("count_s", "events_s") for t in (prior, new))) for i in range(3)],
    )
    a, b = new["timing"]["events_s"]
    return f"""<h3 id=tb18-network>How long did a search take across the full terabyte?</h3>
<p>With v18 the client received a distinct event count and the ten newest IDs in
<b>{a*1e6:,.0f} µs at the median</b> and {b*1e3:.2f} ms at p99. We took the median
of three passes per query. Separate allocations ran v17 and v18, so differences include
host and network conditions. The median for an echo alone went from
{prior["echo_s"][0]*1e6:,.0f} to {new["echo_s"][0]*1e6:,.0f} µs. The median time spent searching
on the slowest worker per event request went from {prior["timing"]["events_max_s"][0]*1e6:,.0f}
to {new["timing"]["events_max_s"][0]*1e6:,.0f} µs.</p>
{client}
<details><summary>First and repeat searches</summary>
{passes}
<p>Each worker built five or six segments on 64 CPUs and opened them in disk mode.
One client on a worker sent requests serially over persistent connections. Workers received a
query ID padded to the length of a preloaded query. All 6,000 responses matched the independent
merge of occurrence counts, distinct events and the ordered ten newest IDs from earlier
single-segment runs. All index files matched the sizes from the paired 88-CPU builds.
Each allocation also served 1,000 echoes.</p></details>"""


def cold18(data):
    groups = data["families"]
    checks = data["checks"]
    assert checks["matching_result_list_hashes"] == 7200
    assert checks["unavailable_paired_counts"] + checks["matching_available_counts"] == 7200

    def line(label, values):
        mid, tail, pages = (values[k] for k in ("median_ms", "p99_ms", "median_4KiB_pages"))
        return row(label, pair(mid[:2], digits=3), delta(mid), pair(tail[:2], digits=2), delta(tail),
                   pair(pages[:2], digits=1))

    costs = table(
        "cold-v18", """<b>Cold searches on 50 GB, v17 → v18.</b> Times in milliseconds.
        Each row pools the same 300 requests repeated twice in alternating order. The final column shows
        median bytes read by the process divided by 4,096.""".replace("\n", " "),
        ["Search", "Median (ms)", "Change", "p99 (ms)", "Change", "4 KiB pages"],
        [line(name, t) for name, t in groups.items()],
    )
    hard = ("Both strings, newest", "Both strings, count", "Any string, count", "Newest by date")
    assert all(min(groups[k]["median_pct_by_round"]) > 0 for k in hard)
    changes = [groups[k]["median_ms"][2] for k in hard]
    return f"""<p>Cold searches involving two strings or a filter were more sensitive to the new layout.
For both-string searches, counts of either string and the newest matches filtered by date,
median latency rose <b>{min(changes):.0f}–{max(changes):.0f}%</b>. These cases slowed down in both rounds.</p>
<details><summary>Cold disk results by request type</summary>
{costs}
<p>We cleared cached pages of each index before each query, keeping the reader open.
The plain count row uses a different query sample from the 600 literal counts above.
All 7,200 ordered result-list hashes agreed. Of those requests,
{checks["matching_available_counts"]:,} returned counts from both versions and all agreed.
The other {checks["unavailable_paired_counts"]:,} omitted a count in one or both versions.</p></details>"""


def flat18(data):
    assert len(data) == 2 and [t["control_first"] for t in data] == [False, True]
    assert all(t["checks"] == 2000 for t in data)
    total = lambda key: [sum(x) for x in zip(*(r[key] for r in data))]
    wall = total("wall_s")
    peak = [max(x) for x in zip(*(r["peak_bytes"] for r in data))]
    return f"""<details><summary>Could extra memory shorten the build?</summary>
<p>We tried building two parts of the index at the same time. A temporary array held one
four-byte event ID for every suffix, letting the search tree read those IDs while the builder
packed them. We separately decoded and checked the packed IDs before accepting each index.</p>
<p>Across two development segments ({sum(t["text"] for t in data)/1e9:.1f} GB of text),
summed build time went from {wall[0]:,.1f} to {wall[1]:,.1f} seconds ({delta(wall)}), CPU time
changed by {delta(total("cpu_s"))}, and peak memory went from {peak[0]/1e9:.0f} to {peak[1]/1e9:.0f} GB.
Each comparison used 72 CPUs on one host. We reversed the order for the second pair.
The indexes had identical file sizes. Fourteen files per pair matched byte for byte,
and all 4,000 occurrence counts, event counts and lists of the newest ten IDs agreed.
We kept the lower-memory builder.</p></details>"""


def words18(data):
    def both(key):
        return [sum(x) for x in zip(*(r[key] for r in data))]

    def total(key):
        return sum(r[key] for r in data)

    words = both("words")

    def average(key):
        return [(a + b) / 2 for a, b in zip(both(key), both("reverse_" + key), strict=True)]
    assert len(data) == 2 and total("events") == 289040156
    return f"""<details><summary>How much space could a smaller word index save?</summary>
<p>We grouped offsets for 14 ranges of events under one base address and used a separate
list for unusually large gaps between matches. On {total("text")/1e9:.1f} GB of text this
reduced the word index from {words[0]/1e9:.2f} to {words[1]/1e9:.2f} GB.
The {1-words[1]/words[0]:.1%} saving on this file amounts to <b>{(words[0]-words[1])/total("control_index"):.2%}
of the complete v18 indexes</b>. Smaller directories saved {total("directory_saving")/1e6:.0f} MB
and shorter gaps saved {total("gap_saving")/1e6:.0f} MB.</p>
<p>We tested both build orders on two development segments with 32 CPUs.
Time spent writing the word and ranking indexes changed by {delta(both("wall_s"))} with
v18 first and {delta(both("reverse_wall_s"))} with v18 second. Averaged over both orders,
the two segments took {pair(average("wall_s"))} seconds, with a {delta(average("cpu_s"))}
change in CPU time. The timing gain did not hold in both orders. A separate decoder checked
{total("active_zones"):,} active ranges and {total("blocks"):,} blocks.
We did not time complete builds or searches on these two segments for this layout.</p></details>"""


def archive18(data):
    trials = [
        ("Per event", "arc19s"),
        ("Batch candidates", "batch19"),
        ("Also batch templates", "gather19"),
        ("Also limit literal reads", "gather19q"),
        ("Also use list search", "gather19ql"),
    ]
    blocks = [
        ("LZ4 per event", "solo19"),
        ("With dictionary", "dict19"),
        ("Up to 1,536 bytes", "sub19"),
        ("Up to 24 copy operations", "sub19x"),
        ("Templates + LZ4 up to 2 KiB", "combo19"),
        ("Templates + LZ4 up to 640 B", "combo19x"),
    ]
    a = data["arc19s"]
    n = a["index_bytes"]
    for _, key in trials + blocks:
        t = data[key]
        assert t["text"] == a["text"] and t["index_bytes"][0] == n[0]
        assert t["segments"] == 4 and t["literal_pairs"] == 8000
        assert all(t["timing"][name]["n"] == nreq for name, nreq in (
            ("cold_disk", 1408), ("mix_disk", 9890), ("rank_popular", 64), ("expression_count", 64),
            ("dev_disk", 1440)))
    assert all(data[k]["index_bytes"] == n for _, k in trials)

    def rates(label, key):
        t = data[key]
        x = t["timing"]
        cold = x["cold_disk"]
        return row(label, delta(t["build_s"]), delta(x["mix_disk"]["median_us"]), delta(x["mix_disk"]["p99_us"]),
                   delta(cold["median_us"]), delta(cold["p99_us"]), delta(cold["total_s"]), delta(t["read_bytes"]))

    costs = table(
        "archive-v18", "<b>Reading repeated passages on four smaller samples.</b> Changes relative to a fresh v18 build with raw text. A positive time change means slower.",
        ["Reader", "Build", "Warm median", "Warm p99", "Cold median", "Cold p99", "Cold total", "Cold bytes read"],
        [rates(*q) for q in trials],
    )

    def budget(label, key):
        t = data[key]
        x = t["timing"]
        return row(label, delta(t["index_bytes"]), delta(t["build_s"]),
                   *(delta(x[s][k]) for s, k in (
                       ("mix_disk", "median_us"), ("mix_disk", "p99_us"), ("mix_disk", "total_s"),
                       ("dev_disk", "p99_us"), ("cold_disk", "median_us"), ("cold_disk", "p99_us"))))

    compressed = table(
        "archive-lz-v18", "<b>Compressing one event at a time.</b> Warm and cold disk times compared with raw v18. The varying-limit column uses 1,440 warm requests.",
        ["LZ4 version", "Size", "Build", "Warm median", "Warm p99", "Warm total", "Varying limits p99", "Cold median", "Cold p99"],
        [budget(*q) for q in blocks],
    )
    cold = lambda k, f: delta(data[k]["timing"][f]["total_s"])
    rx = " → ".join(cold(k, "expression_count") for _, k in trials[:3])
    rank = [cold(k, "rank_popular").lstrip("+") for _, k in trials[2:4]]
    dictionary = data["dict19"]
    cost = dictionary["timing"]["mix_disk"]["total_s"]
    return f"""<details><summary>Can we shrink the original text as well?</summary>
<p>Storing repeated events once and referring to shared passages reduced the index from
{n[0]/1e9:.1f} to {n[1]/1e9:.1f} GB (<b>{1 - n[1]/n[0]:.1%} smaller</b>). All five readers used
the same layout. Fetching events one at a time more than doubled total cold search time.
We then grouped reads for regular expression candidates and fetched the passages
they refer to in a second batch.</p>
{costs}
<p>For the 64 cold regular expression counts, the change in total time across the first three readers
was {rx}. The third reader took {rank[0]} longer for 64 cold ranked searches with short prefixes.
Limiting how much text we read for simple literal checks and fetching candidates ahead
reduced that penalty to {rank[1]}. Allowing another search strategy based on lists
of three-byte strings slowed warm searches.</p>
<p>Next we tried LZ4 inside individual events, still sharing exact copies. With a small dictionary
of nearby text in memory, the index was <b>{1 - dictionary["index_bytes"][1]/n[0]:.1%} smaller</b>.
But total time on warm disk changed from {cost[0]:.2f} to {cost[1]:.2f} seconds.
A single match can force the reader to decompress an entire event. We tested four ways to
limit that cost and kept raw text as the default.</p>
{compressed}
<p>The dictionary takes 64 KiB per roughly 64 MiB of original text in these samples.
All but the first row use it. The third caps event length at 1,536 bytes. The fourth allows
up to 8,192 bytes and 24 copies, requiring more than 20 bytes saved per copy plus 24 per event.
The final two rows first look for a shared passage. If none pays off, they try LZ4,
applying the same copy and savings limits only above the indicated length.</p>
<p>These are development trials on {a["text"]/1e9:.1f} GB, taking roughly the first sixth of each
file in four segments. Each pair used 32 CPUs for the build and one for search. We reversed build
order on two samples. We verified byte-for-byte recovery, all 8,000 literal results and the mixed
and boundary requests. For each reader, warm disk results cover 9,890 mixed requests with four
timed rounds. We asked the OS to evict index pages before each of 1,408 cold requests in two rounds.
Times use the median per request. The total sums these medians. Read bytes cover both cold rounds.</p></details>"""


def archive_transfer18(d):
    assert d["segments"] == 2 and d["literal_pairs"] == 4000 and d["optional_count_changes"] == 0
    assert [p["first"] for p in d["per_pair"]] == ["v18", "archive"]
    x = d["timing"]
    families = [
        ("Mixed, RAM", "mix_ram", 3360),
        ("Mixed, warm disk", "mix_disk", 3360),
        ("Near frequency thresholds, warm disk", "paired_disk", 7680),
        ("Varying limits, warm disk", "dev_disk", 720),
        ("Cold disk", "cold_disk", 704),
        ("Short ranked prefixes, cold subset", "rank_popular", 32),
    ]

    def timing(label, key, n):
        a = x[key]
        assert a["n"] == n
        return row(label, f"{n:,}", pair(a["median_us"]), delta(a["median_us"]),
                   pair(a["p99_us"]), delta(a["p99_us"]), delta(a["total_s"]))

    rates = table(
        "archive-full-v18", "<b>Raw v18 → shared passages on two complete segments.</b> Latencies in µs. Total time sums each request’s median. The last row is part of the cold sample.",
        ["Search", "Requests", "Median", "Change", "p99", "Change", "Total"],
        [timing(*f) for f in families],
    )
    space = d["index_bytes"]
    a, b = [delta(p["build_s"]) for p in d["per_pair"]]
    return f"""<details><summary>How well did shared passages transfer to full segments?</summary>
<p>We took the third reader from the first archive table and tested it on {d["text"]/1e9:.1f} GB
from two other segments. It batches reads for candidate events, then fetches the passages
they point to. The index shrank from {space[0]/1e9:.1f} to {space[1]/1e9:.1f} GB
(<b>{1-space[1]/space[0]:.1%} smaller</b>). The median mixed search on warm disk was faster,
but p99 rose {delta(x["mix_disk"]["p99_us"]).lstrip("+")}. Cold searches read
{1-d["read_bytes"][1]/d["read_bytes"][0]:.1%} fewer bytes, but p99 rose {delta(x["cold_disk"]["p99_us"]).lstrip("+")}. We kept the raw text.</p>
{rates}
<p>On 72 CPUs, the change in build time was {a} with v18 first and {b} with the archive first.
Summed time was {pair(d["build_s"])} s ({delta(d["build_s"])}). CPU time changed by
{delta(d["cpu_s"])} and peak memory went from {d["peak_bytes"][0]/1e9:.1f} to {d["peak_bytes"][1]/1e9:.1f} GB.</p>
<p>We restored every byte of text. All 4,000 literal results agreed with both versions
in the 1 TB comparison, including counts and the ordered newest ten. All other paired
answers agreed, with no change in optional counts. Warm searches used four rounds of the
same requests as the 1 TB comparison. Cold searches used two rounds of a separate sample
with eviction before each request. Neither segment was part of the four smaller pilots.</p></details>"""


def stage18(data):
    a, b = data
    assert a["source"] == b["source"] and a["segments"] == b["segments"] == 6
    assert a["checked_files"] == b["checked_files"] == 8007
    assert all(r["stats"][key]["faster"] == 6 for r in data for key in ("ram", "overlap"))
    d, m, q = [b["stats"][k] for k in ("disk", "ram", "overlap")]

    def result(label, entry, key):
        x = entry["stats"][key]
        return row(label, f'{x["wall_s"]:.1f}', f'{x["wall_s"]/entry["stats"]["disk"]["wall_s"]-1:+.1%}',
                   f'{x["median_ratio_to_disk"]-1:+.1%}', f'{x["cpu_s"]:,.0f}', f'{x["peak_bytes"]/1e9:.1f}')

    costs = table(
        "stage-v18", "<b>Expansion + preparation, six segments.</b> Elapsed and CPU times sum the six runs. The median compares times within each segment. The last column is the largest sampled peak across builds, excluding the filesystem cache.",
        ["Where JSONL goes", "Elapsed (s)", "vs. disk", "Median change", "CPU (s)", "Peak GB"],
        [result(label, trial, key) for trial, labels in zip(data, [
            ["Disk", "RAM", "RAM, up to 12 files in flight"],
            ["Disk, reversed order", "RAM, reversed order", "RAM, up to 44 files in flight"],
        ], strict=True) for label, key in zip(labels, ("disk", "ram", "overlap"), strict=True)],
    )
    return f"""<h3 id=tb18-ingest>Can we skip writing the expanded logs to disk?</h3>
<p>On {b["source"]/1e9:.1f} GB of text, the input expanded to {b["expanded"]/1e9:.1f} GB of JSONL.
We tried keeping each file in memory just until the parser finished with it. With up to 44 files
in flight, expansion and preparation together took <b>{1-q["wall_s"]/d["wall_s"]:.1%} less time</b>
than staging to disk, using {q["cpu_s"]/d["cpu_s"]-1:.1%} more CPU time. These timings end before indexing.</p>
{costs}
<p>In the second trial, keeping the entire expanded segment in memory cut expansion time from
{d["stage_s"]:.1f} to {m["stage_s"]:.1f} seconds. Parsing itself took
{d["wall_s"]-d["stage_s"]:.1f} and {m["wall_s"]-m["stage_s"]:.1f} seconds.
Overlapping expansion with parsing saved a further {1-q["wall_s"]/m["wall_s"]:.1%} of elapsed
time and avoided keeping the entire input in memory. It beat the RAM control on five of six
segments, with most of that advantage coming from two. With just 12 files in flight in the first
trial, overlapping the two steps was slower than keeping the full segment in RAM.</p>
<details><summary>How we isolated input preparation</summary>
<p>Each trial used all six orders of the three methods, one order per segment. We reversed
each segment’s order for the second trial and increased the number of files allowed in flight.
We also used different allocations. The two slowest disk runs in the first trial were also the two that ran disk last,
both on one host. We cannot separate the effects of host and order. Both in-memory methods beat their paired disk control on every segment
in both trials. One second-trial run failed during cleanup and was rerun in full.</p>
<p>All methods used 32 logical CPUs, up to 12 concurrent Zstandard decoders, warm local compressed
files and memory-backed output for the prepared data. The two pipelines capped the expanded
files in flight at 48 GB. This cap excludes the prepared output. Peak memory includes anonymous
and shared pages sampled every half second. Timing excludes copying and warming the compressed
input, output verification and cleanup after the step. The pipelines remove files as they go.</p>
<p>The {b["inputs"]} input files contained well-formed JSONL. Across all six runs of each segment,
the sizes and SHA-256 hashes of all {b["checked_files"]:,} prepared files, including metadata
and completion records, matched. The text lengths and event counts also matched v18.</p></details>"""


def dual18(data):
    assert data["execution_order"] == [["parallel", "serial"], ["serial", "parallel"]]
    groups = [("Development", data)]
    if "transfer" in data:
        other = data["transfer"]
        assert other["execution_order"] == [["serial", "parallel"]]
        groups.append(("Other segments", other))

    def schedule(label, trial, r):
        assert trial["logical_cpus"] == 112 and trial["matching_searches_per_schedule_per_round"] == 4000
        s = trial["schedules"]
        a, b = s["serial"], s["parallel"]
        assert a["threads_per_worker"] == 112 and b["threads_per_worker"] == 56
        def values(key, digits):
            return pair([x[key][r] for x in (a, b)], digits=digits)
        w = [x["wall_s"][r] for x in (a, b)]
        order = "2 × 56" if trial["execution_order"][r][0] == "parallel" else "1 × 112"
        return row(label, order, values("wall_s", 1), delta(w),
                   pair([3600 * trial["source_GB"] / t for t in w], digits=0),
                   values("builder_cpu_s", 0), values("peak_anon_shared_GB", 0))

    trials = table(
        "dual-v18", "<b>One worker with 112 CPUs → two with 56 each.</b> Each row times both schedules on two segments. Peak memory includes anonymous and shared memory, sampled every half second, and excludes the disk cache.",
        ["Pair", "Ran first", "Build (s)", "Time", "GB/h", "CPU (s)", "Peak GB"],
        [schedule(label, trial, i) for label, trial in groups for i in range(trial["runs_per_schedule"])],
    )
    assert all(d["parallel_workers_spanning_numa_nodes"] == 1 for _, d in groups)
    sizes = [d["source_GB"] for _, d in groups]
    other_text = ""
    if len(groups) == 2:
        other_text = f""" On a different machine with two other segments ({sizes[1]:.1f} GB),
two workers finished {other["parallel_wall_reduction_pct"]:.1f}% sooner in a single trial."""
    s = data["schedules"]
    rates = [s[x]["source_GB_per_hour"] for x in ("serial", "parallel")]
    memory = [max(s[x]["peak_anon_shared_GB"]) for x in ("serial", "parallel")]
    return f"""<h3 id=tb18-scheduling>Building two segments at once</h3>
<p>On {sizes[0]:.1f} GB, dividing the same 112 logical CPUs between two builders
cut mean elapsed time by <b>{data["parallel_wall_reduction_pct"]:.1f}%</b> across both orders.
Throughput rose from {rates[0]:.0f} to {rates[1]:.0f} GB/h, and peak memory rose from
{memory[0]:.0f} to {memory[1]:.0f} GB.{other_text}</p>
{trials}
<details><summary>What the clock measures</summary>
<p>The serial schedule builds one segment at a time. Both schedules start with warm local
JSONL and use the same driver. Times include startup, final writes, checksums and removal
of temporary inputs. They exclude initial staging and validation. With two workers the
CPU sets are disjoint. One worker used CPUs from both sockets on each pair.</p>
<p>In every row, each schedule matched all 4,000 occurrence counts, event counts and ordered
lists of the ten newest IDs from six earlier runs across v16–v18. All file names and sizes
matched v18. We did not compare the file contents byte for byte. The 100 TB estimate uses
the 21 separate builds on 88 CPUs. It does not apply the speedup from these pairs.</p></details>"""


def full_ingest18(data):
    assert len(data) == 2 and [p["first"] for p in data] == ["disk", "ram"]
    def total(name):
        return [sum(column) for column in zip(*(p[name] for p in data), strict=True)]
    def line(p):
        order = "Disk" if p["first"] == "disk" else "RAM"
        return row(f'{p["source"]/1e9:.1f} GB', order, pair(p["stage_s"]), pair(p["build_s"]),
                   pair(p["total_s"]), delta(p["total_s"]), pair(p["peak_bytes"], 1e9, 0))
    cost = table(
        "stage-full-v18", "<b>Disk → RAM for the entire expanded input.</b> Each pair used the same machine and 88 logical CPUs. The timer starts with the compressed files in the local cache and ends when the index builder exits.",
        ["Text", "Ran first", "Expand (s)", "Build (s)", "Total (s)", "Time", "Peak GB"],
        [line(p) for p in data],
    )
    return f"""<details><summary>How much did RAM staging change a full build?</summary>
<p>We repeated the two schedules that expand a whole segment before parsing it.
On {sum(p["source"] for p in data)/1e9:.1f} GB of text, summed expansion time was
{pair(total("stage_s"))} seconds, and the complete runs took {pair(total("total_s"))}
seconds ({delta(total("total_s"))}). One pair ran slightly slower with RAM staging.
The preparation trials used different machines and fewer CPUs. We did not run the
overlapping parser through a full build.</p>
{cost}
<p>These two development segments ran in opposite orders on different machines.
Build time includes parsing, index construction and checksums. We retained the expanded inputs
until the end. Peak memory covers anonymous and shared pages sampled during the build and
excludes the disk cache. The timer excludes staging the compressed files, cleanup and search
validation. Both methods matched v18 on all file sizes and six earlier v16–v18 runs on all
4,000 occurrence counts, event counts and ordered lists of the newest ten IDs.</p></details>"""


def input_mix18(groups):
    assert len(groups) == 3 and all(g["segments"] == 7 for g in groups)
    assert sum(g["events"] for g in groups) == 4554170930
    assert sum(g["source"] for g in groups) == 1011494684966

    def scenario(label, g):
        scale = 100e12 / g["source"]
        return row(label, f'{g["source"]/1e9:.1f}', f'{g["source"]/g["events"]:.0f}',
                   delta(g["index"]), delta(g["wall_s"]), f'{g["index"][1]*scale/1e12:.1f}',
                   f'{g["wall_s"][1]*scale/3600:.0f}', f'{g["cpu_s"][1]*scale/3600:,.0f}')

    sensitivity = table(
        "tb18-mix", "<b>Three input mixes, seven segments each.</b> Size and build changes compare v18 with v17 on the measured inputs. The last three columns extrapolate v18 to 100 TB, with one 88-CPU worker and one index copy.",
        ["Mean event length", "Input GB", "Bytes/event", "Size", "Build time", "Index TB", "Elapsed h", "CPU h"],
        [scenario(label, g) for label, g in zip(("Shortest", "Middle", "Longest"), groups, strict=True)],
    )
    saved = [1 - g["index"][1]/g["index"][0] for g in groups]
    return f"""<details><summary>How sensitive is the 100 TB estimate to event length?</summary>
<p>We sorted the 21 segments by average bytes per event and split them into equal thirds.
The index savings held across all three groups ({min(saved):.1%} to {max(saved):.1%}).
Build time moved in both directions. The groups also differ in content and host conditions,
so the differences cannot be attributed to event length alone.</p>
{sensitivity}
<p>Each scenario repeats its group’s mix at the original segment sizes. We divide total text
bytes by total events, excluding the sentinel. The projections omit input staging, network
transfer and replication. The estimates apply only to these three mixes of logs.</p></details>"""
