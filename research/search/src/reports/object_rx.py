"""Local compressed text. Keep measurements separate from the network replay."""

from statistics import median


def section(jl, table):
    def get(name):
        return jl(f"object_rx/{name}.json")

    def diff(x, ref):
        d = 100 * (x / ref - 1)
        return f'<span class="dd {"pos" if d < 0 else "neg"}">({d:+.0f}%)</span>'

    big = get("searchlarge16")
    exp = [get("search" + str(k)) for k in (4, 16, 64)]
    bounds = get("bounds")
    rows = []
    for x, k in zip([*exp, big], [4, 16, 64, 16]):
        raw, base, fast = [x["stats"][m]["agent"] for m in ("raw", "plain", "ahead")]
        change = lambda col, fast=fast, base=base: f"{fast[col]:.1f} {diff(fast[col], base[col])}"
        rows.append(
            [
                f"{x['raw'] / 1e6:.0f} MB",
                f"{k} KiB",
                f"{x['raw'] / x['packed']:.1f}×",
                f"{raw['mean']:.1f}",
                f"{base['mean']:.1f}",
                change("mean"),
                f"{base['p95']:.1f} → {fast['p95']:.1f}",
                f"{base['warm']:.1f} → {fast['warm']:.1f}",
            ]
        )
    a, b, c = [big["stats"][m]["agent"] for m in ("raw", "plain", "ahead")]
    ci = bounds["search"]["large16"]["ci"]
    ratio = b["mean"] / c["mean"]
    disk = get("disk")["rows"]

    def usec(batch):
        return median(1e6 * r[6] / r[5] for r in disk if r[1] == batch and not r[2])

    local = table(
        "tab-81",
        "<b>Table 81.</b> Measured time per expression count in ms. Each row compares raw text, compressed text and the same compressed text with read-ahead. Cold means only the text was evicted. Blue is a reduction from compressed text without read-ahead. The arrows show that same comparison. Ratios cover text and frame offsets. One CPU thread, jobs 2726539 and 2726540.",
        ["logs", "frame", "ratio", "raw mean", "coded mean", "ahead mean", "cold p95", "warm mean"],
        rows,
    )
    data = get("eval")
    layout = get("placement")
    r = "dev count, expression"
    base = data["base"][r]
    best = data["wtSparse"][r]
    names = {
        "base": "Usual local files",
        "cache": "All blocks seen during fitting",
        "static": "Text + full BWT",
        "wtSparse": "Same + selected blocks",
        "sparse": "Text + dictionary + frequent blocks",
        "wait": "Text + dictionary + blocks chosen by waits",
    }
    net = []
    for key, title in names.items():
        y = data[key][r]

        def show(metric, scale=1, y=y, key=key):
            return f"{y[metric] / scale:.0f}" + (" " + diff(y[metric], base[metric]) if key != "base" else "")

        net.append(
            [
                title,
                f"{layout[key]['bytes'] / 1e9:.1f}",
                show("gets"),
                f"{y['mb']:.0f}",
                f"{y['waits']:.0f}",
                show("ms"),
                f"{y['p95']:.0f}",
            ]
        )
    remote = table(
        "tab-82",
        "<b>Table 82.</b> Simulation of a cold expression count on one 50 GB segment. Weighted means and p95 over 408 complete traces. Local GB includes offsets and the sparse map. MB is transferred per count. Time in ms covers network waits only. Blue shows reductions from the first row. CPU replay, job 2726532.",
        ["local copy", "GB", "GETs", "MB", "waits", "mean ms", "p95 ms"],
        net,
    )
    alt = get("mix")
    other = lambda key: alt[key]["regex count"]["ms"]
    pack = get("pack")[-1]
    cap = (pack["encoded"] + pack["offsets"] + 32) / 1e9
    interval = bounds["eval"]["wtSparse"][1]
    return f"""
<h3 id=sec-1-2>1.2 Which parts of a remote index should stay local?</h3>
<p><b>Test a local copy of the compressed text and the full Burrows-Wheeler transform (BWT).</b>
The BWT finds the rows to inspect. The text verifies them. Reading either one over the network can hold up the next step.
This simple placement removed {100 * (1 - data["static"][r]["ms"] / base["ms"]):.0f}% of modeled network time. Filling the remaining space with selected blocks saved another {(data["static"][r]["ms"] - best["ms"]):.0f} ms.
Across all {data["base"]["dev count"]["n"]:,} held-out counts, the model went from {data["base"]["dev count"]["ms"]:.0f} to {data["wtSparse"]["dev count"]["ms"]:.0f} ms. Newest-ten searches went from {data["base"]["dev newest"]["ms"]:.0f} to {data["wtSparse"]["dev newest"]["ms"]:.0f} ms.</p>
<p><b>Measured on local disk.</b> The compressed reader used to skip read-ahead. We used the frame offsets to ask the OS for the compressed pages of several candidates together. The decoder still checks the same bytes.
On a second sample of {big["docs"]:,} events, cold searches were {ratio:.1f}× as fast as with the previous compressed reader.
Raw text averaged {a["mean"]:.1f} ms. Keep it on machines with enough space. See <a href="#tab-81">Table 81</a>.</p>
{local}
<details><summary>Checks, data and what still costs time</summary>
<p>Each run counted 180 expressions from agent searches and 12 additional pairs of words up to 80 bytes apart. The table covers the 180. The 12 pairs were slower and responded more strongly, from {big["stats"]["plain"]["pairs"]["mean"]:.0f} to {big["stats"]["ahead"]["pairs"]["mean"]:.0f} ms on the larger sample. The median agent query went from {b["median"]:.1f} to {c["median"]:.1f} ms. The mean depends on a few slow queries. For each query we took the median of three trials, rotating the order of the readers. Times include the Python call and exclude opening the index. Warm is the immediate repeat. Linux dropped the benchmark’s text file before each cold count. The rest of the index was read into memory first.</p>
<p>The larger test used 16 other slices of the logs and 180 other development families. {c["hits"]} of those expressions matched. The paired 95% bootstrap interval for the mean reduction was {ci[0]:.0f} to {ci[1]:.0f}%. All counts agreed across the readers and repeats. Independent scans verified the 12 pairs in each test. We did not use the project’s reserved confirmation set. These tests change both the documents and the queries, so the difference between rows is not a scaling curve.</p>
<p>In isolation, reading and checking a random 64 KiB frame took {usec(0):.0f} µs without hints, {usec(1):.0f} µs with one hint and {usec(32):.0f} µs in groups of 32. Medians of five shuffled trials of 2,048 frames on 512 MiB of logs, cold data file, job 2726531. Warm searches still pay to decode. On the larger sample, read-ahead used {c["read_kib"]:.0f} KiB per cold agent count against {b["read_kib"]:.0f} KiB without it.</p></details>
<p><b>Simulated over the network.</b> The fewest requests and the shortest waits came from different placements (<a href="#tab-82">Table 82</a>).
Keeping frequent blocks with the dictionary minimized GETs. Keeping the entire BWT cut more waits on unfamiliar expressions.
With extra blocks it took {best["waits"]:.0f} waits instead of {base["waits"]:.0f}. The interval for the reduction in network time was {interval[0]:.0f} to {interval[1]:.0f}%.</p>
{remote}
<details><summary>Which files, how the replay works and where it can mislead</summary>
<p>The reference keeps wt, listed and files under 1% of the index. The fixed alternative keeps wt, doff, cols, open and text in 64 KiB frames. Extra blocks get a share of each round’s weight divided equally among its missing blocks, plus 1/256 of its weight per block. The dictionary variants keep listed and small routing files, then choose blocks by weighted frequency or that same rule. No file address is reused across indexes.</p>
<p>We fit on the first half of the development projects or sessions. For the other half we removed shared query families and used the supplied weights. Of 435 expression counts in that split, 27 had incomplete traces and were excluded. The slowest cases may be underrepresented. Intervals use 4,000 paired resamples of 402 families. On 198 expressions from a second 5.5 GB mix, the fixed placement reduced modeled network time from {other("base"):.0f} to {other("static"):.0f} ms. Its local footprint there was not measured.</p>
<p>Joining reads separated by one 64 KiB block cut development GETs by 7% but saved no waits and transferred 6% more. We replayed v13 page requests with the experimental reading order, keeping the original issue steps. We joined adjacent 64 KiB blocks within a file and step up to 4 MiB. Each step costs 30 ms per group of up to 256 requests plus the larger of the biggest transfer time and the total bytes divided by 256 connections at 100 MB/s each. Local reads, decompression, CPU time and changes in query planning are excluded. All demands were covered. Earlier estimates of 171 million requests used a different engine, sample and HTTP server. Applying our percentages to that number would be misleading.</p>
<p>The {pack["raw"] / 1e9:.1f} GB text took {cap:.1f} GB including offsets ({pack["raw"] / 1e9 / cap:.1f}×). One CPU thread spent {pack["zip_s"]:.0f} s encoding and {pack["unzip_s"]:.0f} s decoding with Zstandard level 1, one pass excluding file reads. All {pack["checked"]:,} frames matched byte for byte, job 2726526. Only 64 KiB was checked at full size. The text is from the earlier index of the same size, and the file budgets use the HTTP prototype’s file inventory. They are estimates for a fresh build. The 16 KiB option needs a new placement budget.</p></details>
<p><b>Next experiment.</b> Compare the usual placement, the fixed alternative and the latter with selected blocks on one fresh segment. Keep local storage below 38 GB. Interleave requests, include timeouts and check counts and newest IDs against raw text. Measure bytes, GETs and elapsed time separately. Start with the fixed layout if the learned blocks save less than 10% of total time. Check warm traffic and literal counts before changing any defaults.</p>"""
