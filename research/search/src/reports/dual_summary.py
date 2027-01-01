"""Report build throughput on two sockets and the implied local write rate."""


def socket_trials(data, old, new):
    m, checks, p = (data[k] for k in ("measurements", "checks", "projection"))
    assert p["source_TB"] == 100 and checks["completed_pairs_used"] == 2
    assert checks["segments_tested"] == 4 and checks["matched_searches_per_schedule"] == 8000
    a, b = m["pairs"]
    schedules = p["schedules"]
    two, one = new + "_parallel", new + "_serial"
    saving = 1 - m["wall_s"][two] / m["wall_s"][one]
    rates = p[two]["min_local_GB_per_s"]
    assert a["order"] == b["order"][::-1] and set(a["order"]) == set(schedules)

    def line(name, mode):
        return f"""<tr><td class=l>{name}</td><td>{a["wall_s"][mode]:.1f}</td><td>{b["wall_s"][mode]:.1f}</td>
<td>{m["wall_s"][mode]:,.1f}</td><td>{schedules[mode]["source_GB_per_h"]:,.0f}</td></tr>"""

    return f"""<h3 id=sockets-{new}>Building two segments at once with {new}</h3>
<p>One builder per socket cut elapsed time by <b>{saving:.1%}</b> on {m["source_GB"]:.1f} GB of text.
Throughput rose from {schedules[one]["source_GB_per_h"]:,.0f} to {schedules[two]["source_GB_per_h"]:,.0f} GB per hour.
The two builders used 176 hardware threads in total. The single builder used 128.</p>
<div style="overflow-x:auto"><table id=dual-{new} style="width:100%">
<caption style="caption-side:top"><b>Build times in seconds for two pairs of segments.</b>
One machine per trial. Each schedule ran once on each pair with warm input and local output.
The second trial reversed the order. The comparison includes differences between the build drivers.</caption>
<tr><th class=l>Schedule</th><th>{a["source_GB"]:.1f} GB</th><th>{b["source_GB"]:.1f} GB</th>
<th>Total (s)</th><th>GB/h</th></tr>
{line(old + ", two × 88", old + "_parallel")}{line(new + ", one × 128", one)}{line(new + ", two × 88", two)}
</table></div>
<p>Each schedule matched the reference on all {checks["matched_searches_per_schedule"]:,} searches for occurrence counts,
distinct events and ordered newest IDs. Index file names and sizes matched the corresponding single-segment builds.</p>
<details><summary>How much disk bandwidth would 100 TB need?</summary>
<p>At the measured rate, building 100 TB would take about {schedules[two]["trial_mix_h"]:.0f} hours.
Adjusting for the mix of all 21 segments gives {schedules[two]["full_mix_h"]:.0f} hours.
We applied the ratio between concurrent and separate 88-thread builds on these four segments
to the sum of the 21 individual times. This assumes similar work per segment and enough memory for two builds.</p>
<p>Writing one copy of the resulting {p["standalone_88"][new]["index_TB"]:.0f} TB index in that time would require
at least {rates["index_only"]:.2f} GB/s sustained. Staging expanded logs on the same disk raises that to
{rates["with_local_staging"]:.2f} GB/s. Reading cold inputs and reading back the index for export would bring
total local traffic to at least {rates["with_cold_input_and_export"]:.2f} GB/s. These estimates exclude temporary
files, extra checksum reads, retries and replication.</p></details>"""
