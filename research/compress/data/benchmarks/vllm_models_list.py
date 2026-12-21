"""Report 01 Sec. 1.1 tables, included by data/benchmarks/ablations_table.py: Table 2, every LM tried with ilogs, on CPU
(Table 5's ilogs columns, data/benchmarks/sec1_data.py) and on the GPU coder (data/benchmarks/results/vllm_models/<model>.json
from data/benchmarks/vllm_models.py, the 10 KB inputs; data/benchmarks/results/vllm_long_1m/, the 1 MB inputs), with candidates
not yet run and the outcome the vLLM 0.31 source predicts; Table 3, how the CPU and GPU coders differ.
Usage: python data/benchmarks/ablations_table.py (this file alone only prints the start of Table 2)
"""
import json, math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "data/benchmarks/results/vllm_models"
# repo: (weights in GB, layer type, prediction from the vLLM 0.31 source)
ATTN, HYB = "attn", "hybrid"
CANDIDATES = {
    "Qwen/Qwen3-1.7B": (4.1, ATTN), "Qwen/Qwen3-4B": (8.0, ATTN), "Qwen/Qwen2.5-0.5B": (1.0, ATTN),
    "Qwen/Qwen2.5-1.5B": (3.1, ATTN), "HuggingFaceTB/SmolLM2-360M": (0.7, ATTN), "HuggingFaceTB/SmolLM2-1.7B": (3.4, ATTN),
    "HuggingFaceTB/SmolLM3-3B": (6.2, ATTN), "meta-llama/Llama-3.2-1B": (2.5, ATTN),
    "google/gemma-3-270m": (0.5, ATTN),
    "google/gemma-3-1b-pt": (2.0, ATTN),
    "microsoft/Phi-4-mini-instruct": (7.7, ATTN), "ibm-granite/granite-3.3-2b-base": (5.1, ATTN),
    "allenai/OLMo-2-0425-1B": (5.9, ATTN),
    "ibm-granite/granite-4.0-h-350m": (0.7, HYB), "LiquidAI/LFM2-350M": (0.7, HYB), "tiiuae/Falcon-H1-0.5B-Base": (1.0, HYB),
}
# models tested (CPU and/or GPU): parameters, context window in tokens
MODELS = {"openai-community/gpt2": ("124M", "1,024"), "openai-community/gpt2-xl": ("1.5B", "1,024"),
          "HuggingFaceTB/SmolLM2-135M": ("135M", "8,192"), "Qwen/Qwen3-0.6B": ("0.6B", "40,960"), "Qwen/Qwen3-0.6B-Base": ("0.6B", "32,768"),
          "Qwen/Qwen3-0.6B-Base@fp8": ("0.6B", "32,768"), "Qwen/Qwen3-0.6B-FP8": ("0.6B", "40,960"),
          "Qwen/Qwen3-0.6B-GPTQ-Int8": ("0.6B", "40,960"), "RedHatAI/Qwen3-0.6B-quantized.w4a16": ("0.6B", "40,960"),
          "ibm-granite/granite-4.0-350m": ("350M", "32,768"), "Qwen/Qwen3.5-0.8B": ("0.8B", "")}
CPU_REPO = {"GPT-2": "openai-community/gpt2", "SmolLM2-135M": "HuggingFaceTB/SmolLM2-135M", "Qwen3-0.6B": "Qwen/Qwen3-0.6B"}
TOGGLE = ('<a href="#tab-1-notes" style="white-space:nowrap" onclick="event.preventDefault();event.stopPropagation();'
          "const d=document.getElementById('tab-1-notes');d.open=!d.open;this.lastChild.textContent=d.open?' \u25b4':' \u25be'\">"
          "NOTES<span> \u25be</span></a>")
# known without a run in vllm_models.py
KNOWN_FAIL = {"Qwen/Qwen3.5-0.8B": "engine refuses to start: no batch-invariant Gated DeltaNet kernels "
                                    "(<a href=\"#sec-3-2\">Sec. 3.2</a>)"}


def link(repo):
    repo, _, q = repo.partition("@")  # repo@fp8: the bf16 checkpoint quantized by vLLM when loading
    return f'<a href="https://huggingface.co/{repo}">{repo.split("/")[1]}</a>' + (f" ({q.upper()} by vLLM)" if q else "")


BITWISE = {"HuggingFaceTB/SmolLM2-135M": "smollm2-135m_bi"}  # runs in data/benchmarks/results/vllm_bitwise/summary.json


def bitwise(repo):
    p = ROOT / "data/benchmarks/results/vllm_bitwise/summary.json"
    runs = json.loads(p.read_text())["runs"] if p.exists() else {}
    run, q = runs.get(BITWISE.get(repo)), runs.get("qwen3-0.6b_bi", {}).get("decode_vs_prefill_equal", "?")
    if not run:
        return ""
    a, n = run["decode_vs_prefill_equal"].split("/")
    return f" at {int(n) - int(a)} of {n} positions (<a href=\"#tab-8\">Table 8</a>)"


def why(r):
    """Plain-words reason for a failure recorded by vllm_models.py."""
    e, stage = r.get("error", ""), r.get("stage", "")
    if e.startswith("StopIteration") or "mismatch" in e:
        return (f"engine starts, unzip diverges from zip ({'in the short warm-up' if stage.startswith('warm') else 'on the 10 KB inputs'})"
                + bitwise(r["model"]))
    if "batch_invariant mode is not supported" in e:
        return "refused at engine start: " + e.split(": ", 1)[-1]
    return e[:160]


def dd(new, ref, smaller_good=True, fmt="{:+.1f}%"):
    """Percent change of new against ref in parentheses; blue when it is an improvement."""
    x = 100 * (new / ref - 1)
    txt = fmt.format(x)
    if txt.lstrip("+-").rstrip("%").strip("0.") == "":
        return '<span class=sub>(0)</span>'
    return f'<span class="dd {"pos" if (x < 0 if smaller_good else x > 0) else "neg"}">({txt})</span>'


def gm(xs):
    return math.exp(sum(map(math.log, xs)) / len(xs))


WEIGHTS = {"@fp8": "FP8, vLLM", "@mxfp4": "MXFP4, vLLM", "-FP8": "FP8 block", "GPTQ-Int8": "int8 GPTQ", "w4a16": "int4 w4a16"}


def results():
    """{repo: dict(ok, ratio (10 KB geometric mean over the 8 inputs), unzip (s, summed over the sets), err, job)} for every
    model run with vllm_models.py, plus the models refused without a run (KNOWN_FAIL)."""
    import sys
    sys.path.insert(0, str(ROOT / "data/benchmarks"))
    from sec1_data import GROUPS
    files = [f for _, fs in GROUPS for f in fs]
    R = {}
    for f in sorted(RES.glob("*.json")):
        x = json.loads(f.read_text())
        sets = x.get("sets", {})
        ok = bool(x.get("works")) and all(v["works"] for v in sets.values())
        bad = [st for st in sets.values() if not st["works"]]
        if not x.get("error") and bad:  # failed on a dataset: the first failing set's error
            x = dict(x, error=bad[0].get("error", ""), stage=bad[0].get("stage", ""))
        v = [y["bytes"] / y["zipped"] for st in sets.values() for k, y in st.get("files", {}).items() if k in files] if ok else []
        R[x["model"]] = dict(ok=ok, ratio=gm(v) if len(v) == len(files) else None, err="" if ok else why(x),
                             unzip=sum(st["unzip_s"] for st in sets.values()) if ok else None,
                             jobs={str(x.get("slurm_job"))} | {str(st.get("slurm_job")) for st in sets.values()})
    for m, e in KNOWN_FAIL.items():
        R.setdefault(m, dict(ok=False, err=e, jobs=set()))
    return R


def cpu_ratios():
    """{repo: (ratio, round trip ok)} of the CPU coder: Table 5's ilogs columns, geometric mean over the 8 inputs."""
    from sec1_data import CPU, GROUPS, rows
    T = rows()
    files = [f for _, fs in GROUPS for f in fs]
    out = {}
    for m in CPU:
        v = [T[f]["bytes"] / T[f][m]["bytes"] for f in files if T[f].get(m)]
        if v:
            out[CPU_REPO[m]] = (gm(v), all(T[f][m]["roundtrip"] for f in files if T[f].get(m)))
    return out


def table_html():
    """Report 01 Table 2 (Sec. 1.1): every model tried, on CPU (10 KB) and on the GPU coder (10 KB and, where run, the 1 MB
    inputs with 8,192-token segments), against bf16 Qwen3-0.6B-Base on GPU; then collapsed notes with candidates not yet run."""
    from long_bench_table import DEFAULT_GPU, GPU_BASE, GPU_NAME, GREF, PARTS, load_gpu
    G, R, C = load_gpu(), results(), cpu_ratios()
    REF = f"Qwen/{DEFAULT_GPU}"
    if REF not in R:
        return "<p>Running.</p>"
    def mb(repo):  # {part: result} with GREF-token segments on the 1 MB inputs, or None
        d = {p: G.get((p, (GREF, 0, repo.split("/")[1]))) for p in PARTS}
        return d if all(d.values()) else None
    def r(g):
        return gm([f["ratio"] for f in g["files"].values()])
    def group(m):
        return 0 if m.startswith(f"Qwen/{GPU_BASE}") else 1 if "Qwen3-0.6B" in m else 2
    GN = [f"{GPU_BASE} (pretrained); {GPU_NAME} is the GPU model of <a href=\"#tab-1\">Table 1</a>", "Qwen3-0.6B (instruction tuned)", "Other models"]
    order = sorted(set(R) | set(C), key=lambda m: (group(m), m != REF, list(MODELS).index(m.split("@")[0]) if m.split("@")[0] in MODELS else 99, m))
    ref, refmb = R[REF], mb(REF)
    ncol = 4 + 2 + 2 * len(PARTS)
    body, last, jobs = [], None, set()
    for m in order:
        x = R.get(m, dict(ok=None, jobs=set()))
        if group(m) != last:
            last = group(m); body.append(f"<tr class=sep><td colspan={ncol}>{GN[last]}</td></tr>")
        jobs |= x["jobs"]
        base = m.split("@")[0]
        params, ctx = MODELS.get(base, ("", ""))
        w = next((v for k, v in WEIGHTS.items() if k in m), "bf16")
        c = C.get(m)
        ccell = ("<td>&ndash;</td>" if c is None else f"<td>{c[0]:.1f}</td>" if c[1] else "<td>&#x274C;</td>")
        cells = [f"<td title=\"context window: {ctx or '?'} tokens\">{link(base)}</td>", f"<td>{params}</td>", f"<td style=\"white-space:nowrap\">{w}</td>", ccell]
        if x["ok"] is None:
            body.append(f"<tr>{''.join(cells)}<td colspan={ncol - 4} class=sub style=\"text-align:left\">not run</td></tr>"); continue
        if not x["ok"]:
            body.append(f"<tr>{''.join(cells)}<td colspan={ncol - 4} style=\"text-align:left;color:var(--text-2)\">&#x274C; {x['err']}</td></tr>"); continue
        isref = m == REF
        def cell(v, rv, small_good, f):
            return f"<td>{f(v)}</td>" if isref else f"<td style=\"white-space:nowrap\">{f(v)} {dd(v, rv, small_good, '{:+.0f}%' if small_good else '{:+.1f}%')}</td>"
        ratio_f, time_f = (lambda v: f"{v:.2f}"), (lambda v: f"{v:.0f} s")
        cells += [cell(x["ratio"], ref["ratio"], False, ratio_f), cell(x["unzip"], ref["unzip"], True, time_f)]
        g = mb(m)
        for p in PARTS:
            if g is None or refmb is None:
                cells += ["<td class=sub>&ndash;</td>"] * 2; continue
            jobs.add(str(g[p]["slurm_job"]))
            cells += [cell(r(g[p]), r(refmb[p]), False, ratio_f), cell(g[p]["batch"]["unzip_s"], refmb[p]["batch"]["unzip_s"], True, time_f)]
        body.append(f"<tr{' class=ref' if isref else ''}>{''.join(cells)}</tr>")
    pn = {"enwik8": "enwik8", "pairlogs": "PairLogsLong"}
    head = ("<thead><tr class=grp><th rowspan=2>model</th><th rowspan=2>params</th><th rowspan=2>weights</th>"
            "<th>CPU</th><th colspan=2>GPU, 10 KB</th>" + "".join(f"<th colspan=2>GPU, 1 MB {pn[p]}</th>" for p in PARTS) +
            "</tr><tr><th>ratio</th>" + "<th>ratio</th><th>unzip</th>" * (1 + len(PARTS)) + "</tr></thead>")
    jobs = sorted(j for j in jobs if j and j != "None")
    cap = ("<b>Table 2.</b> Every language model tried with ilogs: compression ratio (original bytes / compressed bytes, geometric "
           "mean over the inputs) and GPU unzip wall time. CPU: the parallel-forward CPU coder (fp32, the fixed-order kernels of "
           "<code>ilogs/cpu/invariant</code>, Intel Xeon Platinum 8468V, 4 torch threads) on the eight 10 KB log and chat inputs of "
           "<a href=\"#tab-5\">Table 5</a>. GPU: the vLLM coder (vLLM 0.31, <code>VLLM_BATCH_INVARIANT=1</code>, one H100; "
           "<a href=\"#tab-3\">Table 3</a>), 10 KB: the same inputs, unzip summed over the three sets; 1 MB: the inputs of "
           f"<a href=\"#tab-1\">Table 1</a> with {GREF:,}-token segments, unzip of the whole part in one batch. Shaded: the reference "
           "(the GPU default, " + GPU_NAME + "); parentheses: change against it (blue: higher ratio or faster, red: lower or slower). "
           "&#x274C;: no round trip, with the reason; &ndash;: not run; vLLM: quantized by vLLM when loading the bf16 weights. Hover a model for its context window. GPU times come from separate jobs, so "
           f"small time changes are noise. <code>data/benchmarks/vllm_models.py</code>, slurm jobs {', '.join(jobs)}; "
           "candidates not yet run: <a href=\"#tab-2-notes\">Table 2 notes</a>.")
    todo = [(m, gb, k) for m, (gb, k) in CANDIDATES.items() if m not in R]
    notes = ""
    if todo:
        notes = (f"<details id=tab-2-notes><summary>Table 2 notes: {len(todo)} models not yet run on GPU</summary><ul><li>"
                 f"{sum(x[1] for x in todo):.0f} GB of weights to download, with what the vLLM 0.31 source predicts (only its attention "
                 "backends report batch invariance). <i>Attention only</i>, so the engine should start but the round trip needs a run "
                 "(SmolLM2-135M is attention only too and fails): " + ", ".join(f"{link(m)} ({g} GB)" for m, g, k in todo if k == ATTN) +
                 ".</li><li><i>Hybrid with mamba or short-convolution layers</i>, expected to be refused at engine start like Qwen3.5: " +
                 ", ".join(f"{link(m)} ({g} GB)" for m, g, k in todo if k == HYB) + ".</li></ul></details>")
    return (f"<div class=wide><table id=tab-2 class=cmp style=\"width:100%\"><caption>{cap}</caption>\n{head}<tbody>" + "".join(body)
            + "</tbody></table></div>" + notes)


CPU_GPU = [  # (aspect, CPU: ArithmeticCoder(parallel_zip=True), GPU: VllmCoder); Table 3
    ("Code", "<code>codec.py</code>, <code>prefill.py</code>, <code>invariant/</code>", "<code>vllm_coder.py</code>"),
    ("Weights and kernels", "fp32; fixed-order kernels make one forward over N tokens equal N one-token steps bitwise",
     "bf16 (or FP8); vLLM 0.31 with <code>VLLM_BATCH_INVARIANT=1</code>, so prefill and decode logits are bitwise equal"),
    ("Context on long inputs", "One window as long as the model allows (SmolLM2-135M: 8,192 tokens); when full it is rebuilt "
     "from the last 3/4 and coding goes on", "Independent segments of at most 8,192 tokens, each coded with only its own earlier "
     "tokens as context: context is lost at every boundary"),
    ("Probabilities to integers", "float32 softmax, float64 cumulative sum; at least 2 counts per token, total 2<sup>30</sup>",
     "Integer counts <code>floor(exp(logit &minus; max) &times; 2<sup>24</sup>)</code>, summed exactly on the GPU; at least 2 "
     "counts per token, total 2<sup>30</sup>; only the coded token&rsquo;s two bounds go to the host"),
    ("Unzip token search", "Binary search over the full CDF on the host (<code>native/range.c</code>)", "On the GPU, two levels: every 512th cumulative count, then the "
     "512 entries of that block"),
    ("Container", "<code>LC\\x03</code>, a flags byte, window, keep and stream lengths (about 10 bytes)",
     "<code>LPV1</code>, an 8-byte hash of the engine config (unzip refuses another model, vLLM version, GPU type or segment "
     "length), then about 4 bytes per segment"),
    ("Batching in the benchmarks", "One input at a time", "Every segment of every input of a dataset in one batch"),
]


def tab_cpu_gpu():
    """Report 01 Table 3 (Sec. 1.1): how the CPU and GPU parallel-forward coders differ."""
    o = ['<div class=wide><table id=tab-3 class=text><caption><b>Table 3.</b> The two parallel-forward coders: CPU '
         '(<code>ArithmeticCoder(parallel_zip=True)</code>) and GPU (<code>VllmCoder</code>). Both zip in one forward per window '
         'or segment, unzip one token per step, and use the same 32-bit range coder. On inputs that fit one window or segment '
         '(the 10 KB inputs of <a href="#tab-2">Table 2</a>) they differ only by precision and rounding: Qwen3-0.6B ratio 15.8 on '
         'CPU, 15.7 on GPU. Which models round-trip on each: <a href="#tab-2">Table 2</a>.</caption>'
         '<tr><th>aspect</th><th>CPU</th><th>GPU</th></tr>']
    o += [f"<tr><td>{a}</td><td>{c}</td><td>{g}</td></tr>" for a, c, g in CPU_GPU]
    return "".join(o) + "</table></div>"

def main():
    print(table_html()[:200])


if __name__ == "__main__":
    main()
