"""Render report 01's Sec. 3.3 (speculative unzip on GPU: Tables 9-10) and its cost and reproducibility entries.

Reads data/benchmarks/results/vllm_spec/ (same-job GPU timings, unprofiled), vllm_spec_profile/ (profiled runs of each
implementation: v2_batched, v3_argmax_gate, v4_gap_gate; the no-spec reference at the top level), vllm_spec/waves/ (the
first, per-wave implementation) and spec_sim/ (data/benchmarks/spec_sim.py, model-free simulation; top1__*.json from
data/benchmarks/spec_top1.py). Replaces the blocks between the spec-section, spec-cost and spec-repro markers in
reports/01b_plan.html (report 01b) (inserted before Next steps, at the end of the cost list and of the reproducibility prompt on the
first run). Usage: python data/benchmarks/spec_table.py
"""
import json
import subprocess
import sys
from pathlib import Path

from report_blocks import PLAN as REPORT, fix_links  # tables live in report 01b (reports/01b_plan.html)
RES = Path("data/benchmarks/results")
SPEC, PROF, SIM = RES / "vllm_spec", RES / "vllm_spec_profile", RES / "spec_sim"
M = "Qwen3-0.6B-Base@fp8"
BASE = "pairlogs_1m_first2__seg8192"
SIMSET = "pairlogs_long-1m_first2"



def full_set():
    """Paragraph: speculative unzip on the full 1 MB benchmark of Table 1 (results/vllm_long_1m, spec and plain run of one job)."""
    d = Path("data/benchmarks/results/vllm_long_1m"); rows = []
    for f in sorted(d.glob("*_spec8batch__Qwen3-0.6B-Base@fp8.json"), key=lambda f: (f.name.split("__")[0], int(f.name.split("seg")[1].split("_")[0]))):
        r = json.loads(f.read_text()); b = d / f.name.replace("_spec8batch", "")
        if b.exists():
            b = json.loads(b.read_text())
            rows.append(f"{r['part'].replace('pairlogs', 'PairLogsLong')} {r['segment']:,}: {b['batch']['unzip_s'] / r['batch']['unzip_s']:.2f}x "
                        f"({r['batch']['segments']:,} segments)")
    if not rows:
        return ""
    return ("<p><b>Full benchmark.</b> On all inputs of both 1 MB parts (<a href=\"#tab-1\">Table 1</a>), with k = 8 and each spec run "
            "timed against the plain run of its own job, unzip changes by " + "; ".join(rows) + ". With about 1,000 or more segments in "
            "one batch each step is throughput-bound and the extra verify rows cost more than the accepted drafts save; only with a "
            "few hundred long segments, where the slowest segment sets the step count, does speculation pay, and on enwik8 (prose and "
            "markup, few repeats for n-gram drafts) not even then. So speculation should be switched on per run, or only for "
            "the tail of a batch when few segments are left.</p>")

def load(p):
    return json.loads(p.read_text()) if p.exists() else None


def run(d, spec=0, scope="batch"):
    return load(d / f"{BASE}{f'_spec{spec}{scope}' if spec else ''}__{M}.json")


def dd(new, ref, lower_better=True, unit="%"):
    """Change against ref in percent, blue when better."""
    c = (new / ref - 1) * 100
    good = c < 0 if lower_better else c > 0
    return f'<span class="dd {"pos" if good else "neg"}">{c:+.0f}{unit}</span>'


def stats(r):
    b, p, s = r["batch"], r.get("profile") or {}, r.get("spec_stats") or {}
    out = dict(unzip=b["unzip_s"], tokens=b["tokens"], ok=b["roundtrip"], zip=b["zip_s"])
    if s:
        out["tpr"] = b["tokens"] / s["rounds"]
    if p.get("unzip_steps"):
        out["steps"] = p["unzip_steps"]
    return out


def gpu_table():
    ref = run(SPEC)
    rows = []
    r0 = stats(ref)
    rows.append(f'<tr class=ref><td>no speculation (one token per segment and step)</td><td>{r0["unzip"]:.1f} s</td><td>1.00x</td>'
                f'<td>1</td><td>1</td><td>{"yes" if r0["ok"] else "<b class=neg>no</b>"}</td></tr>')
    simk = load(SIM / f"{SIMSET}__batch_o32-16-8-4-2-1.json") or {"by_k": {}}  # the GPU drafter's 6 orders
    for k in (8, 16, 32):
        r = run(SPEC, k)
        if r is None:
            continue
        s = stats(r)
        sim = simk["by_k"].get(str(k), {}).get("tokens_per_round")
        rows.append(f'<tr><td>n-gram drafts of up to {k} tokens, batch scope</td><td>{s["unzip"]:.1f} s {dd(s["unzip"], r0["unzip"])}</td>'
                    f'<td>{r0["unzip"] / s["unzip"]:.2f}x</td><td>{s["tpr"]:.2f}</td><td>{f"{sim:.2f}" if sim else "&ndash;"}</td>'
                    f'<td>{"yes" if s["ok"] else "<b class=neg>no</b>"}</td></tr>')
    return r0, "\n".join(rows)


def prof_table():
    """Profiled runs, one per implementation: ms per step and where it goes."""
    ref = run(PROF)
    groups = [("no speculation", None, [(0, ref)]),
              ("batched accept (kept): every verify row checked on the host, one search wave", "v2_batched",
               [(8, run(PROF / "v2_batched", 8)), (16, run(PROF / "v2_batched", 16))]),
              ("argmax gate: rows checked only while the draft is the row&rsquo;s argmax (6-order drafter)", "v3_argmax_gate",
               [(8, run(PROF / "v3_argmax_gate", 8)), (16, run(PROF / "v3_argmax_gate", 16))]),
              ("logit-gap gate: rows checked while the draft&rsquo;s logit is within 8 of the maximum (6-order drafter)", "v4_gap_gate",
               [(8, run(PROF / "v4_gap_gate", 8)), (16, run(PROF / "v4_gap_gate", 16))])]
    rows = []
    for g, _, runs in groups:
        rows.append(f"<tr class=sep><td colspan=8>{g}</td></tr>")
        for k, r in runs:
            if r is None:
                continue
            p, b = r["profile"], r["batch"]
            st = p["unzip_steps"]
            ms = lambda key: f'{1000 * p[key] / st:.1f}' if key in p else "&ndash;"
            own = sum(p.get(x, 0) for x in ("spec_draft", "spec_layout", "spec_bounds", "spec_accept", "spec_waves", "unzip_mask",
                                              "unzip_window", "unzip_search", "unzip_host"))
            waves = f'{p["spec_wave_count"] / st:.1f}' if "spec_wave_count" in p else "1"
            rows.append(f'<tr{" class=ref" if k == 0 else ""}><td>{"no drafts" if k == 0 else f"k = {k}"}</td><td>{b["unzip_s"]:.1f} s</td>'
                        f'<td>{st:,.0f}</td><td>{1000 * b["unzip_s"] / st:.1f}</td><td>{1000 * own / st:.1f}</td>'
                        f'<td>{ms("spec_draft")}</td><td>{ms("spec_bounds")}</td><td>{waves} ({ms("spec_waves") if k else ms("unzip_search")})</td></tr>')
    return "\n".join(rows)


SIM_ROWS = [("local", "local: the segment&rsquo;s own decoded tokens"),
            ("batch", "batch: every segment&rsquo;s decoded tokens (as unzip has them at that step)"),
            ("batch-vote", "batch, vote: most common next token among up to 64 occurrences"),
            ("batch-chain", "batch, chain: look up again when the copied draft is short"),
            ("batch-ig", "batch, infini-gram: longest seen context&rsquo;s most frequent next token"),
            ("batch+corpus_corpus20", "batch + 20 held-out PairLogs sessions (longer match)"),
            ("corpus_corpus20", "20 held-out PairLogs sessions only"),
            ("batch-oracle", "batch, oracle choice among occurrences (upper bound)"),
            ("model_Qwen3-0.6B-Base@fp8", "model draft as good as the target&rsquo;s own top-1 (upper bound)"),
            ("model_Qwen3-0.6B-Base@fp8_alpha0.8", "model draft keeping 80% of the target&rsquo;s correct guesses"),
            ("hybrid_Qwen3-0.6B-Base@fp8_T8", "hybrid: batch n-gram if its match has &ge; 8 tokens, else the ideal model draft"),
            ("hybrid_Qwen3-0.6B-Base@fp8_T8_alpha0.8", "hybrid with the 80% model draft")]


def sim_table():
    ref = load(SIM / f"{SIMSET}__batch.json")["by_k"]
    rows = []
    for tag, label in SIM_ROWS:
        d = load(SIM / f"{SIMSET}__{tag}.json")
        if d is None:
            continue
        cells = []
        for k in ("8", "32"):
            v, r = d["by_k"].get(k), ref.get(k)
            if v is None:
                cells += ["&ndash;", "&ndash;"]; continue
            if tag == "batch":
                cells += [f'{v["tokens_per_round"]:.2f}', f'{v["max_rounds"]:,}']
            else:
                cells += [f'{v["tokens_per_round"]:.2f} {dd(v["tokens_per_round"], r["tokens_per_round"], lower_better=False)}',
                          f'{v["max_rounds"]:,} {dd(v["max_rounds"], r["max_rounds"])}']
        rows.append(f'<tr{" class=ref" if tag == "batch" else ""}><td>{label}</td>' + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
    return "\n".join(rows)


def section():
    r0, gpu = gpu_table()
    top1 = load(SIM / f"top1__{SIMSET}__{M}.json")
    s8, s16 = (stats(run(SPEC, k)) if run(SPEC, k) else None for k in (8, 16))
    best = max((s for s in (s8, s16) if s), key=lambda s: r0["unzip"] / s["unzip"], default=None)
    sp = r0["unzip"] / best["unzip"] if best else float("nan")
    b8 = load(SIM / f"{SIMSET}__batch.json")["by_k"]["8"]
    hy = load(SIM / f"{SIMSET}__hybrid_{M}_T8.json")["by_k"]["8"]
    hya = load(SIM / f"{SIMSET}__hybrid_{M}_T8_alpha0.8.json")["by_k"]["8"]
    steps0 = run(PROF)["profile"]["unzip_steps"]
    steps8 = run(PROF / "v2_batched", 8)["profile"]["unzip_steps"]
    return f'''<h3 id=sec-3-3>3.3 Speculative unzip</h3>
<ul>
<li><b>Question:</b> unzip runs one forward per token, so with 8,192-token segments it is bound by the number of steps, not
by compute (about 60 sequences fit in KV memory; 0.6% MFU). Can draft-and-verify, as in speculative decoding, advance
several tokens per step?</li>
<li><b>Why it stays lossless:</b> a drafted token is accepted only if it equals the token the arithmetic decoder decodes at
that position, which is the original text&rsquo;s token. Drafts never change the decoded bits, only how many positions one
forward verifies, so a draft may use anything unzip has at that moment and need not be deterministic. Verify forwards
must give the same logits as zip&rsquo;s prefill, which batch-invariant mode guarantees (<a href="#sec-3-2">Sec. 3.2</a>);
every round trip in <a href="#tab-9">Table 9</a> passes.</li>
<li><b>Draft:</b> n-gram lookup, infini-gram style but over what unzip has decoded so far: the longest earlier occurrence
(orders 32, 16, 8, 4, 2, 1) of the segment&rsquo;s last tokens in any segment of the batch, and the up to k tokens that
followed it (<code>_NgramDrafter</code> in <code>ilogs/engine/vllm_coder.py</code>).</li>
<li><b>How it runs in vLLM 0.31:</b> its n-gram and suffix speculators exist only in the older V1 runner, where the
coder&rsquo;s hooks do not apply, so <code>VllmCoder(spec=k)</code> uses the V2 <code>draft_model</code> route with a
one-layer random stub as draft model and replaces its <code>propose</code> with the n-gram drafts. Each segment then gets
k + 1 verify rows per step; the logits processor checks every row&rsquo;s draft on the host (is the code value inside the
draft token&rsquo;s CDF interval?), decodes the first row that fails with one batched CDF search, and forces each row to
its decoded token so vLLM&rsquo;s greedy acceptance keeps exactly the decoded tokens.</li>
<li><b>Data:</b> the first 2 PairLogsLong sessions at 1 MB (650,845 tokens, 81 segments of up to 8,192), Qwen3-0.6B-Base
in FP8 as in <a href="#tab-1">Table 1</a>.</li>
</ul>
<table id=tab-9 class=cmp><caption><b>Table 9.</b> Speculative unzip on one H100: unzip wall time of the first 2 PairLogsLong
1 MB sessions (zip is unchanged, {r0["zip"]:.1f} s), speedup against no speculation (shaded row; parentheses: time change,
blue faster), tokens advanced per segment and step (measured; simulated with <code>spec_sim.py</code> on the same tokens and orders),
and the round-trip check. All rows in one slurm job (2655898), no profiling, model load excluded.</caption>
<thead><tr><th>unzip</th><th>time</th><th>speedup</th><th>tokens per step</th><th>simulated</th><th>round trip</th></tr></thead>
<tbody>
{gpu}
</tbody></table>
<details id=tab-9-notes><summary>Table 9 notes: where the step time goes, and the implementations that were slower (profiled runs)</summary>
<table class=cmp><caption>Profiled runs (<code>ILOGS_PROFILE=1</code>, which adds GPU syncs, so times are a little higher
than in <a href="#tab-9">Table 9</a>), one slurm job per group: unzip time, GPU steps, wall ms per step, of which the
coder&rsquo;s own work (drafting, CDF bounds, host decoding, masking), the n-gram drafter, the draft-interval bounds, and
search waves per step (ms per step).</caption>
<thead><tr><th>run</th><th>unzip</th><th>steps</th><th>ms / step</th><th>coder ms</th><th>drafter ms</th><th>bounds ms</th><th>search waves (ms)</th></tr></thead>
<tbody>
{prof_table()}
</tbody></table>
<ul>
<li><b>First version (per-wave decoding):</b> decoding row j of every segment in its own GPU call (up to k + 1 calls and
syncs per step) cost as much as the steps it saved: 145 to 150 s at k = 8 and 16 against 147.9 s without drafts, 233 s at
k = 32 (job 2654897; <code>results/vllm_spec/waves</code>).</li>
<li><b>Gating the host check</b> (argmax or logit-gap) computes fewer CDF bounds but was slower: correct n-gram drafts of
tokens the model finds unlikely (ids and paths copied from earlier) are common, and each costs an extra search wave.</li>
<li>The kept version also uses the 6-order drafter (orders 32, 16, 8, 4, 2, 1): 1% fewer tokens per step than 10 orders
in simulation and about half the drafter time.</li>
</ul></details>
<p>Steps fall {steps0 / steps8:.1f}x at k = 8 (profiled runs, <a href="#tab-9-notes">Table 9 notes</a>), but wall time only {sp:.2f}x: each step now verifies
about 9 rows per segment and runs the drafter and the bounds on top of the forward. And the step count is set by the
slowest segment, not the mean: all segments are decoded together, and the hardest needs {b8["max_rounds"]:,} rounds
for its 8,192 tokens (1.55 tokens per step) while the median segment needs about 3,000 (<a href="#tab-10">Table 10</a>,
slowest-segment column). The target model&rsquo;s own top-1 matches the next token {100 * top1["top1"]:.1f}% of the time
(mean correct run {top1["mean_run"]:.2f} tokens; job 2654875), which bounds any model-based draft.</p>
{full_set()}
<table id=tab-10 class=cmp><caption><b>Table 10.</b> Draft quality without a GPU (<code>data/benchmarks/spec_sim.py</code>,
same tokens and segments as <a href="#tab-9">Table 9</a>): tokens advanced per segment and step (mean over rounds) and the
slowest segment&rsquo;s rounds, which set the step count, for drafts of up to k = 8 and 32 tokens. Shaded: the batch
n-gram draft used on GPU; parentheses: change against it (blue: more tokens per step, fewer rounds). Model drafts
replay the target&rsquo;s top-1 correctness per position (<code>spec_top1.py</code>), so they are upper bounds for a
draft head that matches the target&rsquo;s top-1.</caption>
<thead><tr><th>draft</th><th>tokens / step, k=8</th><th>slowest segment, k=8</th><th>tokens / step, k=32</th><th>slowest segment, k=32</th></tr></thead>
<tbody>
{sim_table()}
</tbody></table>
<ul>
<li><b>N-gram drafts are saturated:</b> voting, chaining, infini-gram counts and held-out sessions change tokens per step
by at most 1% to 2%; only an oracle choice among occurrences (+25%) or a model draft does better.</li>
<li><b>A model draft would help the slowest segment most:</b> the hybrid (n-gram when its match is long, model otherwise)
cuts its rounds {b8["max_rounds"] / hy["max_rounds"]:.2f}x with an ideal draft and {b8["max_rounds"] / hya["max_rounds"]:.2f}x with
one that keeps 80% of the target&rsquo;s correct guesses, before the cost of running the draft model each step.</li>
<li><b>Next:</b> balance segments by predicted rounds (zip can simulate the drafts and split only the hardest segments,
trading some ratio for unzip time), move drafting and bounds off the critical path (overlap with the forward), and try a
small trained draft head on log data for the segments where n-gram drafts fail.</li>
</ul>'''


def cost():
    return ('<li>Speculative unzip (<a href="#sec-3-3">Sec. 3.3</a>; one H100 each, P4): top-1 agreement 2654875 (3.7 min), smoke '
            'test 2654887 (3.6 min), per-wave version 2654897 (20 min), profiled versions 2654931, 2654946 and 2654962 (9 to 11 min), '
            'final timings 2655898: about 1.2 GPU-hours, 0.15 node-hours, much of it container start and engine warm-up '
            '(each variant loads its own engine). Unzip runs at 4,300 to 6,000 tokens/s (0.5% to 0.7% MFU); the simulations ran '
            'on a login-node CPU core (15 to 60 s per draft and k).</li>')


def repro():
    return (' Sec. 3.3: <code>SIZE=1m SEGMENT=8192 QUANT=fp8 MODEL_ID=Qwen/Qwen3-0.6B-Base OUT=$PWD/data/benchmarks/results/vllm_spec '
            'EXTRA="--parts pairlogs --inputs 2" RUNS="--spec 0|--spec 8|--spec 16" sbatch slurm_scripts/il01_vllm_long.sbatch</code> '
            '(the stub draft model: a random one-layer Qwen3 at <code>/data20/chandan.singh/models/qwen3-spec-stub</code>, '
            '<code>SPEC_STUB</code> in <code>ilogs/engine/vllm_coder.py</code>; add <code>ILOGS_PROFILE=1</code> and '
            '<code>OUT=.../vllm_spec_profile</code> for the step breakdown), <code>SCRIPT=spec_top1.py</code> for the top-1 '
            'agreement, and <code>.venv/bin/python data/benchmarks/spec_sim.py --draft local batch batch-vote batch-chain batch-ig '
            'batch-oracle model hybrid --ks 8 32</code> (corpus drafts: <code>--draft corpus batch+corpus --corpus 20</code>; '
            '<code>--alpha 0.8</code> for the weaker model draft), then <code>python data/benchmarks/spec_table.py</code>.')


def put(h, name, body, anchor):
    """Replace the marked block, or insert it right before anchor (which must occur once) on the first run."""
    start, end = f"<!-- {name}:start (generated by data/benchmarks/spec_table.py) -->", f"<!-- {name}:end -->"
    block = f"{start}{body}{end}"
    if start in h:
        a, b = h.index(start), h.index(end) + len(end)
        return h[:a] + block + h[b:]
    assert h.count(anchor) == 1, anchor
    a = h.index(anchor)
    return h[:a] + block + h[a:]


def main():
    h = REPORT.read_text()
    h = put(h, "spec-section", "\n" + section() + "\n", "<h2 id=sec-next-steps>")
    h = put(h, "spec-cost", cost(), "</ul></details>\n<details><summary>Reproducibility</summary>")
    h = put(h, "spec-repro", repro(), '"</p></details>\n<script>')
    REPORT.write_text(h)
    fix_links()
    subprocess.run([sys.executable, "reports/make_index.py"], check=True)
    print("wrote Sec. 3.3")


if __name__ == "__main__":
    main()
