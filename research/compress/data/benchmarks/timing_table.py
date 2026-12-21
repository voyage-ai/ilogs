"""Render report 01's Table 6: zip and unzip time per GB of input for every Table 5 method, laid out like Table 5 (methods as
columns), rows per dataset. Times per GB come from sec1_data.per_gb() (fixed cost paid once plus a fitted per-byte / per-row
cost; see the comment there), from the CPU timing runs (results/timing/, results/timing_full/, results/timing_long/) and the
GPU vLLM runs (results/vllm_zip/qwen3-0.6b_seg8192/). Replaces the block between the timing-table markers in
reports/01b_plan.html (report 01b).
Usage: python data/benchmarks/timing_table.py
"""
import re
from pathlib import Path

from sec1_data import CLASSICAL, CPU, EXTRA_SETS, GPU, ILOGS, NAME, SETS, T, Z, _dataset_of, per_gb
from size_table import HEAD

from report_blocks import PLAN as REPORT, fix_links  # tables live in report 01b (reports/01b_plan.html)


def fmt(s):
    if s is None:
        return "n/a"
    if s < 1:
        return f"{s * 1e3:.2g} ms" if s < 0.01 else f"{s * 1e3:.0f} ms"
    if s < 100:
        return f"{s:.1f} s"
    if s < 3600:
        return f"{s / 60:.0f} min" if s >= 600 else f"{s:.0f} s"
    if s < 2 * 86400:
        return f"{s / 3600:.1f} h"
    if s < 365 * 86400:
        return f"{s / 86400:.0f} d" if s >= 10 * 86400 else f"{s / 86400:.1f} d"
    return f"{s / (365 * 86400):.1f} y"


def main():
    E = per_gb()
    dss, xdss = [_dataset_of(s) for s in SETS], [_dataset_of(s) for s in EXTRA_SETS]
    methods = CLASSICAL + ILOGS
    cls = lambda m: "" if m in CLASSICAL else f' class="lz{" lz0" if m == ILOGS[0] else ""}"'  # noqa: E731
    pending = {m for (d, m), v in E.items() if d in dss and (v["how"].endswith("only") or "-10k" in v["how"])}
    xpending = {d for (d, m), v in E.items() if d in xdss and v["how"].endswith("only")}
    head = ("<thead><tr class=grp><th rowspan=2>dataset</th>"
            f"<th colspan={len(CLASSICAL)} class=gcl>classical compressors</th>"
            f"<th colspan={len(ILOGS)} class=\"lz lz0 glz\">ilogs <span>LM + arithmetic coding</span></th></tr><tr>"
            + "".join(f"<th{cls(m)}>{HEAD[m]}{'&Dagger;' if m in pending else ''}</th>" for m in methods) + "</tr></thead><tbody>")
    body = []
    for k, title in (("zip", "zip (compress), time per GB"), ("unzip", "unzip (decompress), time per GB")):
        body.append(f"<tr class=sep><td colspan={len(methods) + 1}>{title}</td></tr>")
        for d in dss:
            vals = {m: E[(d, m)][k] for m in methods if (d, m) in E}
            body.append(f"<tr><td>{NAME[d]}</td>" + "".join(
                f"<td{cls(m)}>{fmt(vals.get(m))}</td>" for m in methods) + "</tr>")
        mean = [fmt(sum(E[(d, m)][k] for d in dss) / len(dss)) if all((d, m) in E for d in dss) else "n/a" for m in methods]
        body.append("<tr class=mean><td>mean</td>" + "".join(f"<td{cls(m)}><b>{v}</b></td>" for m, v in zip(methods, mean)) + "</tr>")
        for d in xdss:  # datasets run with some methods only: own row, outside the mean
            body.append(f"<tr><td>{NAME[d]}{'&Dagger;' if d in xpending else ''}</td>" + "".join(
                f"<td{cls(m)}>{fmt(E[(d, m)][k] if (d, m) in E else None)}</td>" for m in methods) + "</tr>")
    body.append(f"<tr class=sep><td colspan={len(methods) + 1}>fixed cost per input, included once in every time above</td></tr>")
    fixed = [fmt(sum(E[(d, m)]["fixed"] for d in dss) / len(dss)) if all((d, m) in E for d in dss) else "n/a" for m in methods]
    body.append("<tr><td>start / load</td>" + "".join(f"<td{cls(m)}>{v}</td>" for m, v in zip(methods, fixed)) + "</tr>")
    env = T["env"]
    toggle = ('<a href="#tab-6-notes" style="white-space:nowrap" onclick="event.preventDefault();event.stopPropagation();'
              "const d=document.getElementById('tab-6-notes');d.open=!d.open;this.lastChild.textContent=d.open?' \u25b4':' \u25be'\">"
              "How the per-GB times are estimated<span> \u25be</span></a>")
    notes = ('<details id=tab-6-notes style="font-size:.9em;color:var(--text-2);margin:.3em 0 0;text-align:left"><summary style="display:none">'
             "Table 6 notes</summary><ul>"
             "<li><b>Fixed plus per-byte cost:</b> each time is a fixed cost paid once per input (last row: process start, paq8px <code>-8LT</code>&rsquo;s "
             "dictionary pre-training, model load) plus a per-byte cost fitted on two input sizes, so the fixed cost is never scaled up.</li>"
             "<li><b>Classical:</b> each file timed on its first 10,000 bytes and on the whole sample file (24 KB to 288 KB); t = F + r&middot;bytes, F &ge; 0.</li>"
             "<li><b>ilogs on CPU:</b> the 10,000-byte inputs plus one 100 KB input per dataset; the work for 1 GB is replayed with the context "
             "window and rebuild schedule (GPT-2 1,024, SmolLM2 8,192, Qwen3 40,960 tokens, keeping 3/4 at each rebuild), each row costing "
             "a + b&middot;context, fitted per dataset. Qwen3-0.6B&rsquo;s 100 KB run finished on PairLogs only; Loghub and SWE-chat use its fit. enwik8&rsquo;s 100 KB input is its first slice (99,578 bytes).</li>"
             "<li><b>ilogs on GPU:</b> measured throughput of the longest vLLM run per dataset (0.9 to 1.6 MB, 8,192-token segments batched), scaled to 1 GB, plus engine load once.</li>"
             f"<li><b>Hardware:</b> CPU slurm job(s) {env['slurm_job']}: {env['cpu']}, {env['cores_allowed']} cores, {env['torch_threads']} torch threads; "
             f"GPU: {Z['config']['gpu']}, vLLM {Z['config']['vllm']}. Fitted parameters: <code>data/benchmarks/sec1_data.py</code> (<code>per_gb()</code>), "
             "results in <code>data/benchmarks/results/timing*/</code>.</li></ul></details>")
    cap = (f"<b>Table 6.</b> Zip and unzip wall time per GB (10<sup>9</sup> bytes) of input for every <a href='#tab-5'>Table 5</a> method: "
           "mean over each dataset&rsquo;s inputs, then over Loghub, SWE-chat and PairLogs; fixed costs counted once (last row). "
           + (f"{', '.join(NAME[d] for d in xdss)} (below each mean): the classical compressors and GPT-2 only (n/a: not run), not in the means. " if xdss else "")
           + ("&Dagger;: provisional, from the 10 KB runs only. " if pending or xpending else "") + toggle + notes)
    block = ("<!-- timing-table:start (generated by data/benchmarks/timing_table.py) -->\n"
             f"<div class=wide><table id=tab-6 class=cmp><caption>{cap}</caption>\n{head}\n" + "\n".join(body) +
             "\n</tbody></table></div>\n<!-- timing-table:end -->")
    html = REPORT.read_text()
    a, b = html.index("<!-- timing-table:start"), html.index("<!-- timing-table:end -->") + len("<!-- timing-table:end -->")
    html = html[:a] + block + html[b:]
    html = re.sub(r" ?/\* timing-table css \*/.*?/\* end timing-table css \*/", "", html, flags=re.S)
    html = html.replace("</style>", " /* timing-table css */ table#tab-6 td{white-space:nowrap} /* end timing-table css */</style>", 1)
    REPORT.write_text(html)
    fix_links()
    print("wrote Table 6; provisional:", sorted(pending))


if __name__ == "__main__":
    main()
