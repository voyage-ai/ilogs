def trials16(d, table):
    from statistics import mean

    def pair(x, field, unit, places):
        v = [a[field] / unit for a in x]
        return f"{mean((v[0], v[3])):.{places}f} → {mean(v[1:3]):.{places}f}"

    def delta(query, field):
        def one(mode):
            ratio = query[mode]["all"][field]
            return f"{ratio - 1:+.1%}"

        return one("ram") + " / " + one("disk")

    lines = []
    for job, label in [
        ("2727609", "One step"),
        ("2727604", "Direct IDs"),
        ("2727603", "Denser rows"),
        ("2727637", "Copy packed IDs"),
        ("2727638", "+ balance set writes"),
        ("2727641", "+ share prefix entries"),
        ("2727683", "Adaptive run lengths"),
        ("2727684", "Byte run lengths"),
        ("2727725", "Pack three work arrays"),
        ("2727727", "Pack word postings"),
        ("2727738", "Release inputs sooner"),
    ]:
        x = d["builds"][job]
        r = x["runs"]
        lines.append(
            [
                label,
                f"{x['text'] / 1e9:.1f}",
                pair(r, "wall", 1, 1),
                pair(r, "total", 1e9, 1),
                pair(r, "peak", 1e9, 0),
                delta(x["query"], "sum_ratio"),
                delta(x["query"], "geomean_ratio"),
            ]
        )
    builds = table(
        "tab-97",
        "<b>Table 97.</b> Each row compares v15 with one candidate on the same node. "
        "Search columns show the change in time for RAM / warm disk. Lower is better throughout.",
        ["Change", "Text GB", "Build s", "Index GB", "Peak GB", "Search total", "Search geo. mean"],
        lines,
    )
    stress = []
    for j, label in zip(
        range(2727558, 2727562), ["Overlapping windows", "Different branches", "Mixed text", "Eight repeated passages"]
    ):
        x = d["overlap"][str(j)]
        r = x["runs"]

        def both(k, unit):
            v = [a[k] / unit for a in r]
            return f"{mean((v[0], v[3])):.2f} → {mean(v[1:3]):.2f}"

        def slowdown(mode):
            return f"{mean(pair[mode]['total'] for pair in x['paired'][:2]) - 1:+.1%}"

        stress.append([label, both(1, 1), both(3, 1e6), slowdown("ram"), slowdown("disk")])
    overlap = table(
        "tab-98",
        "<b>Table 98.</b> Only the prefix and event-set changes, compared with v15. "
        "Four generated workloads of about 12 MB. The last uses eight fixed passages.",
        ["Input", "Build s", "Index MB", "RAM total", "Warm disk total"],
        stress,
    )
    thresholds = []
    for i, name in enumerate(("Event sets, 1 in 140k", "Event sets, 1 in 80k", "Class counts, 8,192 rows")):
        x = d["cache_thresholds"][str(i)]
        ordinary, band = x["regular"], x["boundary"]
        focus = band["modes"]["ram"]["focus"]
        thresholds.append(
            [
                name,
                f"{1 - ordinary['size'][1] / ordinary['size'][0]:.1%}",
                f"{ordinary['modes']['ram']['ratio']:.2f}×",
                f"{band['modes']['ram']['ratio']:.2f}×",
                f"{focus['p50'][0]:.0f} → {focus['p50'][1]:.0f}",
                f"{focus['p99'][0]:.0f} → {focus['p99'][1]:.0f}",
            ]
        )
    cache = table(
        "tab-101",
        "<b>Table 101.</b> Raising the minimum frequency for cached answers. "
        "Time ratios are geometric means relative to the same engine with the original thresholds. "
        "The last two columns show 120 queries per row that depend on the affected cache.",
        ["Threshold", "Index saved", "Usual RAM", "Targeted RAM", "Median µs", "p99 µs"],
        thresholds,
    )
    cost = sum(j[1] for j in d["jobs"].values()) / 3600
    return f"""
<p><b>Which changes work together?</b> In the first full comparison against the released v15, reusing suffix order, copying fewer event IDs and starting independent builders earlier saved 16 seconds and 18 GB. We paid for some of the overlap with memory. Peak use rose from 311 to 348 GB, and on one mix of short events it rose by 31%. Releasing inputs sooner brought peak memory back down on a smaller development sample.</p>
{builds}
<p><b>Spend two extra GB on faster lookups.</b> With the same prefix and zone changes, adaptive coding of run lengths gave the smallest full index, 211 GB. Reading one byte per run took 213 GB. On separate hosts, the byte layout did better against its own v15 control on typical searches in both modes. The warm disk total still rose 5.9%, so this choice needs a cold test.</p>
<p><b>Use the text file as soon as it exists.</b> After writing each part we can read whole pages from the file and release the original copy. The shape builder can also wait for the file. We free both prefix lists as soon as the tree owns its copies and start the suffix sort with a smaller range. On 9.6 GB these changes saved 5.6 GB of peak memory over v15 and cut build time by 9%. Packing more temporary records added complexity without matching that reduction. All three smaller trials used byte run lengths.</p>
<p>The last candidate matched v15 on 23,015 searches across ordinary, short, long and incrementally added logs. Python checked 952 answers independently. The short-event build peaked at 22 GB against two controls at 21 and 22 GB. Some individual expressions on long events took over twice as long and at least a millisecond more. We are keeping the unseen sessions separate from these development runs.</p>
<p>One backward step recovers a run of event IDs from a neighboring range of rows. To check the result we compare a checksum for each block as we build the event lists. A denser layout saves more bytes but frequently slows the newest ten results for alternatives. Keeping the one-step rule lets us copy runs of packed IDs a word at a time. On the smaller inputs, balancing the writes by size did not beat the simpler writer consistently.</p>
<details><summary>Why overlapping windows are different from repeated events</summary>
<p>A window that slides by one character creates thousands of distinct prefixes. Two successive prefixes may differ by a single matching event. For a large tree we now keep fewer full lists and store a chain of matching lengths under one 65-byte prefix. Storing relative lengths lets neighboring chains reuse the same page. We check the query bytes against the source text and use ordinary suffix search if it leaves the chain.</p>
{overlap}
<p>The largest gain comes from excerpts of a single 10 KB text. Repeating eight fixed passages did not trigger the same pathology. We have no evidence that ordinary logs will see the stress-test speedup.</p></details>
<details><summary>Why small changes to cache thresholds can hide large regressions</summary>
<p>Removing some cached answers saved 0.4–1.7% of the index and barely changed typical times on the development workload. To test the requests most likely to suffer, we sampled substrings from a separate 7 GB slice and grouped them by occurrence count. On each side of the thresholds we timed intersections, alternatives, exclusions and filters. All answers agreed.</p>
{cache}
<p>The current engine stores event sets for strings with at least one occurrence per 200,000 text bytes, subject to minimums for segment size and event count. The first two rows show what happens to the newest ten matches for a pair of strings when one loses its set. For the last row we doubled the minimum for class counts from 4,096. The affected queries count events matching a string and a role. We kept both original thresholds.</p>
<p>The usual workload used 1,680 requests on 9.6 GB of text. The targeted workload used 3,840 requests on 7 GB, including four frequency bands and both counts and newest results. We timed four rounds per request on one CPU. Jobs 2727829–31 and 2727920–22 used development data. These deliberately selected cases measure how much a cache miss costs. Its prevalence depends on the workload.</p></details>
<details><summary>Controls, correctness and cost of these trials</summary>
<p>Each build row averages two runs per version, v15 first and last. The jobs in order were 2727609, 2727604, 2727603, 2727637, 2727638, 2727641, 2727683, 2727684, 2727725, 2727727 and 2727738. They used 128, 72, 72, 88, 88, 88, 128, 128, 72, 72 and 72 CPU threads. The four development mixes ran in job 2727739. Peak memory samples count anonymous process memory and shared temporary files, excluding the disk cache. Fingerprints cover decoded text, event identity, requested counts, rankings and IDs. Every requested answer agreed.</p>
<p>For each mode the first candidate and control alternate the same 1,680 requests, with one warm-up and four timed rounds pinned to the same CPU. Total time gives long searches more weight. The geometric mean gives each search the same weight. The windows use 600 requests per mode including filters, exclusions and intersections, plus 300 count checks per build against the text. These are development measurements. Cold reads and fresh sessions are separate tests.</p>
<p>The initial combined engine passed 549 tests. Across four development mixes, 23,015 searches agreed with v15. Python independently checked 950 answers. One group of 13 filtered expressions took 0.53 instead of 0.43 ms on average for the newest results with 16 threads. The listed comparisons and their selected verification jobs used {cost:.1f} shared CPU node-hours. No GPUs.</p>
</details>"""
