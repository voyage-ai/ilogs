"""v19 (format 8) against v18: paired builds, a whole node, searches. Inputs contain aggregate measurements only."""

from release18 import delta, pair, row, table

KINDS = [("boundary_audit", "Near the limits between plans"), ("mix_audit", "Mixed searches"), ("guard", "1 to 1,025 results")]


def paired19(d):
    h, tried, f, n = d["held"], d["tried"], d["families"], d["node"]
    assert h["segments"] == h["smaller"] == h["faster"] == 12 and d["rows"][0]["segment"] == 0
    new = [r for r in n["runs"] if r["version"] == "v19"]
    old = next(r for r in n["runs"] if r["version"] == "v18")
    rate = sum(r["text_gb"] for r in new) / sum(r["s"] for r in new) * 3600
    rate18, rate18z = (old["text_gb"] / (old["s"] + x) * 3600 for x in (0, n["unpack_s"]))
    ratio = [b / t for b, t in zip(h["bytes"], h["text"], strict=True)]

    def build(label, r):
        return row(label, r["segments"], pair(r["wall_s"], 60), delta(r["wall_s"]), delta(r["cpu_s"]), pair(r["bytes"], 1e9, 0), delta(r["bytes"]), pair(r["peak_gb"], 1, 0))  # fmt: skip

    fit = table(
        "tb19-fit",
        "<b>Builds, v18 → v19.</b> Each pair ran on the same 88 CPUs. Segments 9 to 20 were not used while v19 was made and were built once per version. Segments 0, 3 and 5 were built twice per version. Times are sums over the segments, memory is the highest of any build. Negative changes mean less.",
        ["Segments", "Number", "Build (min)", "Time", "CPU time", "Index (GB)", "Size", "Memory (GB)"],
        [build("9 to 20", h), build("of these, v18 built first", d["held_v18_first"]),
         build("of these, v19 built first", d["held_v19_first"]), build("0, 3 and 5", tried)],
    )  # fmt: skip
    nodes = table(
        "tb19-node",
        f"<b>Eight segments on one node of {n['cpus']} CPUs</b>, two builds side by side, in the order they ran. v19 reads compressed logs. The time of v18 leaves out {n['unpack_s']} s for unpacking them one after the other.",
        ["Version", "Time (s)", "GB of text per hour", "CPU seconds per GB", "Memory (GB)"],
        [row(r["version"], f"{r['s']:,.0f}", f"{r['gb_per_h']:,.0f}", f"{r['cpu_s_per_gb']:,.0f}", f"{r['peak_gb']:,.0f}") for r in n["runs"]],
    )  # fmt: skip
    search = table(
        "tb19-queries",
        "<b>Searches in one segment, v18 → v19</b>, in µs, over segments 9 to 20. Each request counts once per segment, as the mean over both orders in which the index files were read into memory. Negative changes mean faster.",
        ["Searches", "Requests", "Median", "Change", "p99", "Change", "Sum of all"],
        [row(f"{label}, {'in memory' if m == 'ram' else 'on disk, pages warm'}", f"{x['n']:,}", pair(x["median_us"]), delta(x["median_us"]), pair(x["p99_us"], 1, 0), delta(x["p99_us"]), delta(x["total_s"]))
         for k, label in KINDS for m in ("ram", "disk") for x in [f[f"{k}_{m}"]]],
    )  # fmt: skip
    long = f["mix_audit_disk/long128_newest"]["p99_us"]
    again = d["repeat"]
    one, two = again["first"], again["second"]
    rest = [r for r in d["rows"] if r["peak_gb"][1] > 1.03 * r["peak_gb"][0]]
    return f"""<h3 id=tb-v19>v19: faster builds and a smaller index</h3>
<p>On {h['segments']} segments that were not used while it was made ({h['text'][0] / 1e9:,.0f} GB of text), v19 builds in <b>{1 - h['wall_s'][1] / h['wall_s'][0]:.1%} less time</b>
with {1 - h['cpu_s'][1] / h['cpu_s'][0]:.1%} less CPU time, and its index is <b>{1 - h['bytes'][1] / h['bytes'][0]:.1%} smaller</b>: {ratio[1]:.2f} instead of {ratio[0]:.2f} times the text.
All 12 pairs agree in direction. The saving of time was {1 - d['held_v18_first']['wall_s'][1] / d['held_v18_first']['wall_s'][0]:.0%} where v18 was built first and {1 - d['held_v19_first']['wall_s'][1] / d['held_v19_first']['wall_s'][0]:.0%} where v19 was, so its exact size is uncertain.
Format 8 requires a rebuild.</p>
{fit}
<p>A whole node turned {rate:,.0f} GB of text per hour into an index, against {rate18:,.0f} GB with v18, or {rate18z:,.0f} GB with the unpacking of the logs.</p>
{nodes}
<p><b>At 50 TB (calculated, not measured).</b> If the other logs are like these, one copy of the index takes {50 * ratio[1]:,.0f} TB instead of {50 * ratio[0]:,.0f} TB, and the builds take {50000 / rate:,.0f} node-hours instead of {50000 / rate18:,.0f}, or {50000 / rate18z:,.0f} with unpacking. Segments are built apart from each other, so the work grows with the number of segments.</p>
{search}
<p>Search times are about the same. All answers were equal: {d['equal_answers']:,} comparisons, repeats included.</p>
<p><b>What got worse.</b></p>
<ul>
<li>From disk, the slowest 1% of searches for the newest events with a string of 128 characters went from {long[0]:,.0f} to {long[1]:,.0f} µs ({delta(long)}).</li>
<li>Reading ten metadata lines at random places takes 21 instead of 9 to 11 µs (sample of segment 0), because a line is now found through its run.</li>
<li>Builds of {len(rest)} of the 15 segments needed over 3% more memory, at most {max(r['peak_gb'][1] / r['peak_gb'][0] - 1 for r in rest):.0%}. The highest use over all segments fell.</li>
<li>Sorting logs that consist of long runs of one byte takes 4% more CPU time and 2% longer (invented logs).</li>
<li>With an empty file cache, the median of searches for strings of 48 to 1,000 characters rose by 4%, from 1.44 to 1.50 ms (segment 0). A second key costs one more read.</li>
<li>One guard is weaker. Python checks the first 32 events of each form of log line once per build, where it did so in every process. After that it checks a random sample, as before. The tests with odd logs pass.</li>
</ul>
<details><summary>What changed in v19</summary><ul>
<li><b>Less waiting in the sort.</b> Threads of the tree pass stay on one core, memory goes back to the system beside the next step, and several threads fill large tables where one did.</li>
<li><b>Less work beside the sort.</b> The processes that read events share what they learned about the form of a log line. Results for short texts that come back are kept. Metadata is compressed at a faster level.</li>
<li><b>One copy of the text in memory</b> for all steps of a build, and compressed logs are unpacked there instead of on the disk.</li>
<li><b>Metadata as runs.</b> A metadata line is mostly the line before with its numbers one higher, so only the first line of each run is stored. The table of the longest matches leaves out entries that no search reads, and second keys of the lookup table take less room.</li>
<li><b>A time limit that holds.</b> A search for the best events first tries a short way for about 2 ms. For more than 64 results the limit was only checked between large blocks. Two such searches on segment 5 took 8.0 ms in v18 and take 5.6 ms now.</li>
</ul></details>
<details><summary>Checks</summary><ul>
<li>The suite of 539 generated tests passes, and so do the newer tests of v16 to v18 except one, which fails with v18 in the same way because its test data is too small.</li>
<li>A search for the newest events may leave out its total when counting takes long. This differed between the versions for {d['optional_totals_changed']} search. The totals that were given were right.</li>
<li>In one of the two orders, the searches near the limits between plans were slower on segment {again['segment']} in memory. Over both orders the median changed by {delta(one['median_us'])}. We repeated the segment with new builds: {delta(two['median_us'])}, with a sum of {delta(two['total_s'])}. The table keeps the first run.</li>
<li>Search times depend on where the system places the index in memory. The same v18 code took 7.9 or 10.6 ms for one search. So all files were dropped from memory and read again before each comparison, in both orders.</li>
</ul></details>"""
