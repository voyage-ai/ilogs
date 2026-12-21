"""Generate reports/02_finetune_qwen_log_compression.html: the agent-log fine-tuning corpus (sources found, what was downloaded, corpus
statistics, swarm data) and the LoRA fine-tuning pipeline for Qwen3-0.6B-Base (parity checks, throughput / MFU).
Inputs: data/agent_logs/stats.json (data/agent_logs/profile.py), data/agent_logs/catalog.py, the licence, trace and quality
audits (license_audit.json, license_audit_raw.json, trace_audit.json, quality_rank.json), and the fine-tune benchmark
runs under /data20/chandan.singh/runs/lp03_ft (collected once into data/agent_logs/results/ft_bench.json).
Run: .venv/bin/python -m ilogs_research.report_02 [--collect]
"""
import datetime, glob, html, json, math, os, subprocess, sys
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data" / "agent_logs"))
import catalog as C  # noqa: E402

OUT = ROOT / "reports" / "02_finetune_qwen_log_compression.html"
STATS = ROOT / "data" / "agent_logs" / "stats.json"
BENCH = ROOT / "data" / "agent_logs" / "results" / "ft_bench.json"
OVERLAP = ROOT / "data" / "agent_logs" / "eval_overlap.json"  # data/agent_logs/eval_overlap.py
AL = ROOT / "data" / "agent_logs"
LIC = AL / "license_audit.json"       # licenses.py: per-session licence filter of the mixed sources
LIC_RAW = AL / "license_audit_raw.json"  # audit_licenses.py: Hugging Face licence tags and card lines
QUAL = AL / "quality_rank.json"       # rank_quality.py
TRACE = AL / "trace_audit.json"       # audit_traces.py
RUNS = Path("/data20/chandan.singh/runs/lp03_ft")
# benchmark runs shown in Table 8: (run dir, label, attention, rows per GPU, GPUs, rank, compile mode)
BENCH_RUNS = [
    ("bench_2654695/flex_B2", "flex, B 2 (reference)", "flex", 2, 1, 64, "default"),
    ("bench_2654695/flex_B3", "flex, B 3", "flex", 3, 1, 64, "default"),
    ("bench_2654695/flex_B3_mat", "flex, B 3, max-autotune", "flex", 3, 1, 64, "max-autotune"),
    ("bench_2654695/varlen_B2", "varlen, B 2", "varlen (cuDNN)", 2, 1, 64, "default"),
    ("bench_2654695/varlen_B3", "varlen, B 3", "varlen (cuDNN)", 3, 1, 64, "default"),
    ("bench_2654695/varlen_B3_mat", "varlen, B 3, max-autotune", "varlen (cuDNN)", 3, 1, 64, "max-autotune"),
    ("bench_2654730/fa4_B3", "varlen + FA4 flag, B 3", "varlen (cuDNN)", 3, 1, 64, "default"),
    ("bench_2654695/varlen_B3_r16", "varlen, B 3, rank 16", "varlen (cuDNN)", 3, 1, 16, "default"),
    ("bench_2654695/varlen_B3_r128", "varlen, B 3, rank 128", "varlen (cuDNN)", 3, 1, 128, "default"),
    ("bench_2654695/flex_B3_8gpu", "flex, B 3, 8 GPUs", "flex", 3, 8, 64, "default"),
    ("bench_2654695/varlen_B3_8gpu", "varlen, B 3, 8 GPUs", "varlen (cuDNN)", 3, 8, 64, "default"),
]
JOBS = [(2654616, "lp03-ft-smoke", 427, 8, "parity check (flex), 60-step runs on 1 and 8 GPUs"),
        (2654632, "lp03-ft-bench", 366, 8, "first variant sweep (varlen crashed: backward buffer of 259 GiB)"),
        (2654695, "lp03-ft-bench", 629, 8, "variant sweep after the varlen fix, 8-GPU runs"),
        (2654730, "lp03-ft-bench", 250, 8, "FA4 flag variants"),
        (2654801, "lp03-ft-profile", 63, 2, "CUDA-time profile, 2 GPUs"),
        (2655927, "lp03-ft-pilot", 60, 8, "pilot, crashed at start (bad --caps quoting in the sbatch)"),
        (2655940, "lp03-ft-pilot", 6510, 8, "first pilot, on the corpus before the licence and trace audits and minification (superseded)"),
        (2656142, "il02-ft-mfu", 235, 8, "MFU round 2, crashed (inductor compile worker pool)"),
        (2656144, "il02-ft-mfu", 165, 8, "MFU round 2, crashed (same)"),
        (2656151, "il02-ft-mfu", 424, 8, "MFU round 2: FA4, epilogues, RoPE, FP8, 8 GPUs"),
        (2656154, "il02-ft-mfu", 272, 8, "MFU round 2: flat gradient buffer"),
        (2656156, "il02-ft-mfu", 279, 8, "MFU round 2: quack CE, CUDA graphs"),
        (0, "il02-attn-bench / ft-check / ce-bench / ft-dbg", 621, 1, "kernel micro-benchmarks and parity checks, 1-2 GPUs (srun)"),
        (2656179, "il02-ft-pilot", 5624, 8, "second pilot, with PairLogs and the looser overlap filter (superseded)"),
        (2656298, "il02-ft-pilot", 4413, 8, "round 2 pilot, 26 agent-log sources, preempted at step 6,150 (P4)"),
        (2656435, "il02-ft-pilot", 1089, 8, "round 2 pilot, resumed to the end (step 7,332)"),
        (0, "il02-fable-* (2657265, 2657383, 2657405, 2657479, 2657482)", 1998, 1, "Sec. 6 design probes: model statistics, draft heads, structure and Jacobi probes, 1 GPU each (srun)"),
        (0, "il02-smoke-scan / smoke-heal / chk-prune (2659800, 2659802, 2659812, 2659823, 2659825)", 1828 + 865 + 72 + 619 + 120, 1, "Sec. 6.10 smoke tests and the unhealed check, 1 GPU each"),
        (2659815, "il02-prune-scan", 739, 8, "Sec. 6.10 first scan, cancelled (54M-token validation set)"),
        (2659827, "il02-prune-scan", 1466, 8, "Sec. 6.10 greedy layer scan, 16 rounds"),
        (2659817, "il02-heal-d8-kd", 3697, 8, "Sec. 6.10 healing, 8 layers removed, KD"),
        (2659818, "il02-heal-d8-ce", 2587, 8, "Sec. 6.10 healing, 8 layers removed, CE only"),
        (2659819, "il02-heal-d14-kd", 2878, 8, "Sec. 6.10 healing, 14 layers removed, KD"),
        (2660123, "il02-prune-scan-iter", 453, 8, "Sec. 6.10 scan of the healed 20-layer model, 6 rounds"),
        (2660124, "il02-heal-iter14-kd", 2573, 8, "Sec. 6.10 iterative 14-layer healing"),
        (2660125, "il02-heal-d14-long", 7228, 8, "Sec. 6.10 14-layer healing, 12,000 more steps"),
        (2660844, "il02-heal-d16-lr3e-5", 9159, 8, "Sec. 6.10 12-layer healing, full data, lr 3e-5"),
        (2660845, "il02-heal-d16-lr1e-4", 9026, 8, "Sec. 6.10 12-layer healing, full data, lr 1e-4"),
        (0, "il02-draft-smoke / smoke2 (2660201, 2660203)", 274 + 153, 1, "Sec. 6.11 draft head smoke tests, 1 GPU"),
        (2660204, "il02-draft-head", 5804, 8, "Sec. 6.11 general draft head, 7,000 steps"),
        (2660259, "il02-draft-head-d14", 2048, 8, "Sec. 6.11 draft head on the 14-layer trunk, 7,000 steps"),
        (2661480, "il02-heal-d14-lr1e-4", 9758, 8, "Sec. 6.10 14-layer healing, full data, lr 1e-4"),
        (2661495, "il02-draft-head-lm001", 1841, 8, "Sec. 6.11 draft head on the 12-layer trunk (ilogs-lm-0.01), 7,000 steps"),
        (2661499, "il02-draft-infer-test (and 2661532)", 2 * 240, 1, "Sec. 6.11 draft_infer.py self-tests, 1 GPU")]
# MFU round 2 (slurm_scripts/il02_ft_mfu.sbatch; forum_swarm + openresearcher, each capped at 300M tokens, 60 steps):
# (job, run, label, GPUs). Throughput is the steps 21-40 window (before any profiler window, after compilation).
MFU_RUNS = [(2656151, "varlen_B3_old", "cuDNN varlen, B 3 (round 1 best; reference)", 1),
            (2656151, "varlen_B3", "+ LoRA adds in matmul epilogues, RoPE tables outside the graph", 1),
            (2656151, "fa4_B3_old", "FA4 attention (without the two changes above)", 1),
            (2656151, "fa4_B3", "FA4 + epilogues + RoPE", 1),
            (2656151, "fa4_B3_fp8bwd", "  + FP8 dL/dx matmuls (frozen weights)", 1),
            (2656151, "fa4_B3_fp8all", "  + FP8 forward and dL/dx matmuls", 1),
            (2656151, "fa4_B3_mat", "  + max-autotune", 1),
            (2656151, "fa4_B3_8gpu", "FA4 + epilogues + RoPE, 8 GPUs", 8),
            (2656154, "fa4_B3_8gpu", "  + flat gradient buffer, one all-reduce, no host syncs, 8 GPUs", 8),
            (2656156, "fa4_B3_fusedce", "FA4 + epilogues + RoPE + flat grads (1 GPU)", 1),
            (2656156, "fa4_B3", "  + quack fused linear cross-entropy", 1),
            (2656156, "fa4_B3_cg", "  + CUDA graphs (reduce-overhead)", 1),
            (2656156, "fa4_B2", "  with B 2", 1),
            (2656156, "fa4_B3_8gpu", "  + quack CE, 8 GPUs (pilot configuration)", 8)]
MFU_PROFILE = (2656156, "fa4_B3_8gpu")
PREV_PILOT = 2656179  # second pilot (with PairLogs, looser overlap filter): its gains are quoted in the summary
R2_PILOT = 2656298  # round 2 pilot: the 26 agent-log sources of round 2, no general text (compared with the round 3 pilot in Table 1)
PILOT_RESUMES = [2656818, 2657639, 2657958]  # jobs that resumed the pilot after a P4 preemption (same run dir)
PILOT_JOB = 2656665  # round 3 pilot (slurm_scripts/il02_ft_pilot.sbatch): 40 agent-log sources + 20% FineWeb-Edu; elapsed time from sacct
GEN_CAP = 1124012077  # FineWeb-Edu training-token cap: 0.25 x the agent-log training tokens, so general text is 20% of the mix


def collect():
    out = {"runs": {}, "check": None, "profile": None}
    for d, *_ in BENCH_RUNS:
        recs = [json.loads(l) for l in open(RUNS / d / "log.jsonl")] if (RUNS / d / "log.jsonl").exists() else []
        tr = [r for r in recs if r.get("event") == "train"]
        if tr:
            last = [r for r in tr if r["step"] > 20]  # steady state (steps 21-60; compile happens in the first window)
            out["runs"][d] = dict(tok_s_gpu=sum(r["tok_s_gpu"] for r in last) / len(last), mfu=sum(r["mfu"] for r in last) / len(last),
                                  mem_gb=tr[-1]["mem_gb"], loss_last=tr[-1]["loss"],
                                  data=next(r for r in recs if r.get("event") == "data"))
    log = ROOT / "slurm_scripts/slurm_logs/lp03-ft-bench_2654730.out"
    for l in open(log):
        if l.startswith("CHECK "):
            out["check"] = json.loads(l[6:])
    prof = RUNS / "profile_2654801/varlen/profile.txt"
    if prof.exists():
        out["profile"] = {l.split(": ")[0]: float(l.split(": ")[1].rstrip("%")) / 100 for l in open(prof).read().split("\n\n")[0].splitlines()}
    pl = RUNS / f"pilot_{PILOT_JOB}" / "log.jsonl"
    if pl.exists():
        recs = [json.loads(l) for l in open(pl)]
        tr = [r for r in recs if r.get("event") == "train" and r["step"] > 100]
        ela = subprocess.run(["sacct", "-j", ",".join(map(str, [PILOT_JOB] + PILOT_RESUMES)), "-X", "-n", "-o", "ElapsedRaw"], capture_output=True, text=True).stdout.split()
        ela = [str(sum(int(x) for x in ela))] if ela else ela  # preempted at P4 and resumed from lora_last.pt: total time of all parts
        out["pilot"] = dict(data=next(r for r in recs if r.get("event") == "data"), evals=[r for r in recs if r.get("event") == "eval"],
                            tok_s_gpu=sum(r["tok_s_gpu"] for r in tr) / max(1, len(tr)), mfu=sum(r["mfu"] for r in tr) / max(1, len(tr)),
                            loss_last=tr[-1]["loss"] if tr else None, last_step=tr[-1]["step"] if tr else 0,
                            elapsed_s=int(ela[0]) if ela else 0, done=any(r.get("event") == "done" for r in recs) or (RUNS / f"pilot_{PILOT_JOB}" / "merged").exists())
    p2 = RUNS / f"pilot_{R2_PILOT}" / "log.jsonl"
    if p2.exists():
        recs = [json.loads(l) for l in open(p2)]
        out["r2_pilot"] = dict(data=next(r for r in recs if r.get("event") == "data"), evals=[r for r in recs if r.get("event") == "eval"])
    # general text: FineWeb-Edu rows before / after the Wikipedia URL filter
    import pyarrow.parquet as pq0, numpy as np
    out["general"] = dict(rows_raw=sum(pq0.read_metadata(f).num_rows for f in glob.glob("/data20/chandan.singh/data/agent_logs/raw/fineweb_edu/sample/10BT/*.parquet")),
                          rows_kept=sum(pq0.read_metadata(f).num_rows for f in glob.glob("/data20/chandan.singh/data/agent_logs/sessions/fineweb_edu/*.parquet")),
                          tokens=int(sum(np.load(f)["ntok"].sum() for f in glob.glob("/data20/chandan.singh/data/agent_logs/tokens/qwen3_min/fineweb_edu/part-*.docs.npy"))))
    pp = RUNS / f"pilot_{PREV_PILOT}" / "log.jsonl"
    if pp.exists():
        ev = [r for r in map(json.loads, open(pp)) if r.get("event") == "eval"]
        out["prev_pilot"] = {k: ev[0][k] / ev[-1][k] - 1 for k in ev[0] if k.startswith("bench_")}  # ratio change = bpb0 / bpb1 - 1
    # share of characters in base64-like runs (>= 200 chars of [A-Za-z0-9+/=]) for the evaluation data that stays above 1.5 bits/byte
    import re, pyarrow.parquet as pq
    b64 = re.compile(r"[A-Za-z0-9+/=]{200,}")
    share = lambda ts: sum(len(x) for t in ts for x in b64.findall(t)) / max(1, sum(map(len, ts)))
    out["base64_share"] = {
        "bench_swe_chat_long": share([open(f, encoding="utf-8").read() for f in (
            "/data20/chandan.singh/data/swe_chat/sessions/b87fd1f8-04af-4031-bfeb-2a57d393cf9e.jsonl",
            "/data20/chandan.singh/data/swe_chat/sessions/019ed936-c4f5-7a21-ad41-d1eed95dc4df.jsonl")]),
        "val_pi_sessions": share([t for f in sorted(glob.glob("/data20/chandan.singh/data/agent_logs/sessions/pi_sessions/*.parquet"))
                                  for t in pq.read_table(f, columns=["text"]).column("text").to_pylist()])}
    out["mfu"] = {}
    for job, run, *_ in MFU_RUNS:
        f = RUNS / f"mfu_{job}" / run / "log.jsonl"
        if f.exists():
            rec = next((r for r in map(json.loads, open(f)) if r.get("event") == "train" and r["step"] == 40), None)
            if rec:
                out["mfu"][f"{job}/{run}"] = dict(tok_s_gpu=rec["tok_s_gpu"], mfu=rec["mfu"], mem_gb=rec["mem_gb"], loss=rec["loss"])
    pf = RUNS / f"mfu_{MFU_PROFILE[0]}" / MFU_PROFILE[1] / "profile.txt"
    if pf.exists():
        out["profile2"] = {l.split(": ")[0]: float(l.split(": ")[1].rstrip("%")) / 100 for l in open(pf).read().split("\n\n")[0].splitlines() if l.endswith("%")}
    BENCH.parent.mkdir(parents=True, exist_ok=True)
    BENCH.write_text(json.dumps(out, indent=1) + "\n")


def dd(x, ref, fmt="{:+.1f}", scale=1.0):
    d = (x - ref) * scale
    cls = "pos" if d > 0 else "neg" if d < 0 else ""
    return f' <span class="dd {cls}">({fmt.format(d)})</span>'


def kb(n):
    return f"{n / 1e6:,.1f} MB" if n >= 1e6 else f"{n / 1e3:,.0f} KB"


def fig_lengths(per):
    """Session size (p10-p90 bar, median tick, max dot) per source, log x axis; inline SVG with hover titles."""
    rows = sorted(per.items(), key=lambda kv: -kv[1]["q_bytes"]["p50"])
    W, rowh, left, right = 760, 17, 150, 20
    H = 30 + rowh * len(rows)
    lo, hi = math.log10(1e3), math.log10(3e8)
    X = lambda v: left + (math.log10(max(v, 1e3)) - lo) / (hi - lo) * (W - left - right)
    kinds = sorted({C.SOURCES[s][0] for s in per})
    col = {k: c for k, c in zip(kinds, ["#2a6fdb", "#d1495b", "#3f8f5a", "#8a5cc2", "#d98a1c", "#3a9fb5", "#7d7d7d", "#b5651d", "#c2185b", "#5d6d7e"])}
    g = []
    for t in range(3, 9):
        x = X(10 ** t)
        g.append(f'<line x1="{x:.1f}" y1="18" x2="{x:.1f}" y2="{H - 4}" stroke="var(--border,#ddd)" stroke-width="0.6"/>'
                 f'<text x="{x:.1f}" y="12" font-size="10" text-anchor="middle" fill="currentColor">{["1 KB", "10 KB", "100 KB", "1 MB", "10 MB", "100 MB"][t - 3]}</text>')
    for i, (s, v) in enumerate(rows):
        y = 26 + i * rowh
        q = v["q_bytes"]; c = col[C.SOURCES[s][0]]
        tip = html.escape(f"{s} ({C.SOURCES[s][0]}): {v['sessions']:,} sessions; p10 {kb(q['p10'])}, median {kb(q['p50'])}, "
                          f"p90 {kb(q['p90'])}, max {kb(q['max'])}")
        g.append(f'<g><title>{tip}</title><text x="{left - 6}" y="{y + 4}" font-size="10.5" text-anchor="end" fill="currentColor">{s}</text>'
                 f'<rect x="{X(q["p10"]):.1f}" y="{y - 4}" width="{max(1.5, X(q["p90"]) - X(q["p10"])):.1f}" height="9" rx="2" fill="{c}" opacity="0.55"/>'
                 f'<line x1="{X(q["p50"]):.1f}" y1="{y - 6}" x2="{X(q["p50"]):.1f}" y2="{y + 7}" stroke="{c}" stroke-width="2.4"/>'
                 f'<circle cx="{X(q["max"]):.1f}" cy="{y + 0.5}" r="2.4" fill="{c}"/></g>')
    leg = " ".join(f'<span style="color:{col[k]}">&#9632;</span> {k}' for k in kinds)
    return (f'<svg viewBox="0 0 {W} {H}" width="100%" style="max-width:{W}px" role="img" aria-label="session sizes per source">{"".join(g)}</svg>'
            f'<div class=sub>{leg}</div>')


def render(st, b):
    per, tot = st["per_source"], st["total"]
    now = datetime.datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d %H:%M")
    kinds = {}
    for s, v in per.items():
        k = C.SOURCES[s][0]
        kinds[k] = kinds.get(k, 0) + v["tokens"]
    swarm_src = [s for s in per if C.SOURCES[s][0] == "swarm"]
    swarm_tok = sum(per[s]["tokens"] for s in swarm_src)
    real_src = [s for s in per if C.SOURCES[s][0].startswith("real")]
    real_tok = sum(per[s]["tokens"] for s in real_src)
    long_share = sum(per[s]["share_bytes_ge_100k"] * per[s]["bytes"] for s in per) / tot["bytes"]
    R = b["runs"]
    ref = R["bench_2654695/flex_B2"]
    best = R["bench_2654695/varlen_B3"]
    best8 = R["bench_2654695/varlen_B3_8gpu"]
    ck = b["check"]
    pil = b.get("pilot")
    jobs = JOBS + ([(PILOT_JOB, "il02-ft-pilot", pil["elapsed_s"], 8, f"round 3 pilot fine-tune, {pil['last_step']:,} steps, {pil['data']['train_tokens'] / 1e9:.2f}B tokens, evals every 1,000 steps; time of {1 + len(PILOT_RESUMES)} parts (jobs {', '.join(map(str, PILOT_RESUMES))} resumed it after P4 preemptions)")] if pil else [])
    node_h = sum(sec * g / 8 for _, _, sec, g, _ in jobs) / 3600

    # Table 2: corpus per source
    order = sorted(per, key=lambda s: (C.SOURCES[s][0], -per[s]["tokens"]))
    rows1 = []
    for s in order:
        v, (kind, url, lic, agents, taken, note) = per[s], C.SOURCES[s]
        rows1.append(f'<tr><td><a href="{url}">{s}</a></td><td>{kind}</td><td class=note>{html.escape(agents)}</td><td>{html.escape(lic)}</td>'
                     f'<td class=num>{v["raw_gb"]:.1f}</td><td class=num>{v["sessions"]:,}</td><td class=num>{v["bytes"] / 1e9:.2f}</td>'
                     f'<td class=num>{v["tokens"] / 1e9:.2f}</td><td class=num>{kb(v["q_bytes"]["p50"])}</td><td class=num>{kb(v["q_bytes"]["p90"])}</td>'
                     f'<td class=num>{v["share_bytes_ge_100k"]:.0%}</td><td class=num>{v["minify_saving"]:.1%}</td><td class=num>{v["dup_sessions"]:,}</td><td class=num>{v["secret_sessions"]:,}</td><td class=num>{v["eval_overlap_sessions"]:,}</td><td class=num>{v["nonagentic_sessions"]:,}</td></tr>')
    rows1.append(f'<tr class=mean><td>total</td><td></td><td></td><td></td><td class=num>{tot["raw_gb"]:.1f}</td><td class=num>{tot["sessions"]:,}</td>'
                 f'<td class=num>{tot["bytes"] / 1e9:.1f}</td><td class=num>{tot["tokens"] / 1e9:.1f}</td><td></td><td></td>'
                 f'<td class=num>{long_share:.0%}</td><td class=num>{1 - tot["bytes"] / tot["bytes_raw"]:.1%}</td><td class=num>{tot["dup_sessions"]:,}</td><td class=num>{tot["secret_sessions"]:,}</td><td class=num>{tot["eval_overlap_sessions"]:,}</td><td class=num>{tot["nonagentic_sessions"]:,}</td></tr>')
    notes1 = "".join(f"<li><b>{s}</b>: {html.escape(C.SOURCES[s][4])}{'; ' + html.escape(C.SOURCES[s][5]) if C.SOURCES[s][5] else ''}</li>" for s in order)

    # Table 3: licence audit per source
    lic, lraw = json.loads(LIC.read_text()), json.loads(LIC_RAW.read_text())
    rowsL = []
    for s in order:
        hf = lraw.get(s, {}).get("hf_license")
        hf = ", ".join(hf) if isinstance(hf, list) else (hf or "")
        if s in lic:
            d = lic[s]
            drops = sorted(((k[5:], n) for k, n in d["metadata"].items() if k.startswith("drop:")), key=lambda x: -x[1])
            verdict = "per session: kept " + ("MIT, Apache, BSD, ISC, CC0, CC-BY" if s != "pi_sessions" else "sessions from MIT and CC-BY upstream datasets")
            why = ", ".join(f"{html.escape(k)} {n:,}" for k, n in drops[:5]) + (f", {len(drops) - 5} more" if len(drops) > 5 else "")
            rowsL.append(f'<tr><td>{s}</td><td>{html.escape(C.SOURCES[s][2])}</td><td>{html.escape(hf)}</td><td>{verdict}</td>'
                         f'<td class=num>{d["built_sessions"]:,}</td><td class=num>{d["dropped_sessions"]:,}</td><td class=note>{why}</td></tr>')
        else:
            rowsL.append(f'<tr><td>{s}</td><td>{html.escape(C.SOURCES[s][2])}</td><td>{html.escape(hf)}</td><td>kept (whole source)</td>'
                         f'<td class=num>{per[s]["sessions_all"]:,}</td><td class=num>0</td><td></td></tr>')
    lic_drop = sum(d["dropped_sessions"] for k, d in lic.items() if k in C.SOURCES)  # PairLogs is excluded whole (Sec. 3.5)
    # Table 4: trace audit and quality ranking
    qual, trace = json.loads(QUAL.read_text()), json.loads(TRACE.read_text())
    tier_name = {3: "product", 2: "research scaffold", 1: "simulated world"}
    rowsQ = []
    for i, r in enumerate(qual, 1):
        s, a = r["source"], trace.get(r["source"], {})
        mods = ", ".join(m for m, _ in r["models"][:3])
        rowsQ.append(f'<tr><td class=num>{i}</td><td>{s}</td><td>{C.SOURCES[s][0]}</td><td>{r["harness"]} ({tier_name[r["harness"]]})</td><td class=note>{html.escape(r["harness_what"])}</td>'
                     f'<td class=num>{r["frontier"]:.0%}{"" if r["frontier_from"] == "sample" else "*"}</td><td class=note>{html.escape(mods)}</td>'
                     f'<td class=num>{a.get("tool_call_share", 0):.0%}</td><td class=num>{a.get("agentic_share", 0):.0%}</td>'
                     f'<td class=num>{per[s]["tokens"] / 1e9:.2f}</td><td class=num>{r["score"]:.2f}</td></tr>')
    top_tok = sum(per[r["source"]]["tokens"] for r in qual if r["score"] >= 1.5)
    n_top = sum(1 for r in qual if r["score"] >= 1.5)
    n_na = tot["nonagentic_sessions"]
    rows2 = "".join(f"<tr><td>{html.escape(n)}</td><td>{html.escape(w)}</td></tr>" for n, w in C.SWARM_PROJECTS)
    rows3 = "".join(f'<tr><td><a href="{u}">{html.escape(n)}</a></td><td class=num>{html.escape(sz)}</td><td>{html.escape(l)}</td><td>{html.escape(r)}</td></tr>'
                    for n, u, sz, l, r in C.CANDIDATES if u.rstrip("/") not in {v[1].rstrip("/") for v in C.TOKENIZER_ONLY.values()}
                    and not n.startswith(("OpenBMB/ChatDev", "SwarmWorld replications", "risenlab/agentlogs")))  # downloaded later: Sec. 3.7
    excl = "".join(f"<li><b>{html.escape(n)}</b>: {html.escape(r)}</li>" for n, r in C.EXCLUDED)

    rows4 = []
    for d, label, attn, B, g, r, mode in BENCH_RUNS:
        v = R.get(d)
        if not v:
            continue
        cls = ' class=ref' if d.endswith("flex_B2") else ""
        rows4.append(f'<tr{cls}><td>{label}</td><td>{attn}</td><td class=num>{B}</td><td class=num>{g}</td><td class=num>{r}</td><td>{mode}</td>'
                     f'<td class=num>{v["tok_s_gpu"] / 1e3:.1f}{"" if cls else dd(v["tok_s_gpu"] / 1e3, ref["tok_s_gpu"] / 1e3)}</td>'
                     f'<td class=num>{v["mfu"] * 100:.1f}{"" if cls else dd(v["mfu"] * 100, ref["mfu"] * 100)}</td><td class=num>{v["mem_gb"]:.0f}</td></tr>')
    prof = b["profile"] or {}
    fam = {"attention": "attention (cuDNN SM90 flash, forward + backward)", "matmul": "matmuls (cuBLAS nvjet)",
           "triton (fused elementwise / norm / CE)": "Triton (compiled elementwise: norms, RoPE, SiLU, residuals, CE softmax)", "other": "other"}
    prof2 = b.get("profile2") or {}
    fam["nccl"] = "NCCL all-reduce (and waiting for other ranks)"
    rows5 = "".join(f"<tr><td>{fam.get(k, k)}</td><td class=num>{prof.get(k, 0):.1%}</td><td class=num>{prof2.get(k, 0):.1%}</td></tr>"
                    for k in sorted(set(prof) | set(prof2), key=lambda k: -max(prof.get(k, 0), prof2.get(k, 0))))
    M = b.get("mfu", {})
    mref = M.get("2656151/varlen_B3_old")
    rowsM = []
    for job, run, label, g in MFU_RUNS:
        v = M.get(f"{job}/{run}")
        if not v or not mref:
            continue
        cls = " class=ref" if run == "varlen_B3_old" else ""
        rowsM.append(f'<tr{cls}><td>{html.escape(label).replace("  + ", "&nbsp;&nbsp;+ ")}</td><td class=num>{g}</td><td class=num>{job}</td>'
                     f'<td class=num>{v["tok_s_gpu"] / 1e3:.1f}{"" if cls else dd(v["tok_s_gpu"] / 1e3, mref["tok_s_gpu"] / 1e3)}</td>'
                     f'<td class=num>{v["mfu"] * 100:.1f}{"" if cls else dd(v["mfu"] * 100, mref["mfu"] * 100)}</td><td class=num>{v["mem_gb"]:.0f}</td></tr>')
    m8 = M.get("2656156/fa4_B3_8gpu"); m1 = M.get("2656156/fa4_B3")
    tokens_per_node_h = best8["tok_s_gpu"] * 8 * 3600

    # Table 1: summary, compression ratio of the base model vs the round 2 and round 3 pilots on the key evaluation sets
    rows0, r2 = "", b.get("r2_pilot")
    if pil and len(pil["evals"]) > 1:
        e0, e1 = pil["evals"][0], pil["evals"][-1]
        f2 = r2["evals"][-1] if r2 and len(r2["evals"]) > 1 else None
        z2 = r2["evals"][0] if f2 else None  # the round 2 pilot's own step 0 (its validation splits differ slightly after deduplication)
        def r0(label, what, k0, k2, k1, k20=None):
            k20 = k20 or k0
            c2 = (f'<td class=num>{k2:.2f}{dd(k2, k20, "{:+.2f}")}</td><td class=num>{k2 / k20 - 1:+.1%}</td>' if k2 else '<td></td><td></td>')
            return (f'<tr><td>{label}</td><td class=note>{what}</td><td class=num>{k0:.2f}</td>{c2}<td class=num>{k1:.2f}{dd(k1, k0, "{:+.2f}")}</td>'
                    f'<td class=num>{k1 / k0 - 1:+.1%}</td></tr>')
        mr = lambda e, ks: sum(8 / e[k] for k in ks) / len(ks) if e and all(k in e for k in ks) else None
        agent = [k for k in ("bench_swe_chat", "bench_swe_chat_long", "bench_pairlogs", "bench_pairlogs_long") if k in e0]
        what = {"bench_swe_chat": ("SWE-chat samples", "40 real Claude Code / Codex sessions"),
                "bench_swe_chat_long": ("SWE-chat long", "4 sessions of 1-3 MB, much of it base64"),
                "bench_pairlogs": ("PairLogs samples", "40 real coding-agent sessions (source not in training)"),
                "bench_pairlogs_long": ("PairLogsLong", "4 long sessions (source not in training)")}
        for k in agent:
            rows0 += r0(f"report 01: {what[k][0]}", what[k][1], 8 / e0[k], mr(f2, [k]), 8 / e1[k])
        rows0 += r0("<b>mean, report 01 agent logs</b>", f"mean ratio of the {len(agent)} sets above", mr(e0, agent), mr(f2, agent), mr(e1, agent)).replace("<tr>", "<tr class=mean>")
        v_old = [k for k in e0 if k.startswith("val_") and f2 and k in f2]
        v_new = [k for k in e0 if k.startswith("val_") and k[4:] in C.SOURCES and k not in v_old]
        rows0 += r0("<b>mean, validation: round 2 sources</b>", f"held-out 0.5% split of each of the {len(v_old)} round 2 sources with one", mr(e0, v_old), mr(f2, v_old), mr(e1, v_old), mr(z2, v_old)).replace("<tr>", "<tr class=mean>")
        if v_new:
            rows0 += r0("<b>mean, validation: round 3 sources</b>", f"the same for the {len(v_new)} round 3 sources with a validation split (not in the round 2 pilot)", mr(e0, v_new), None, mr(e1, v_new)).replace("<tr>", "<tr class=mean>")
        if "val_fineweb_edu" in e0:
            rows0 += r0("validation: FineWeb-Edu", "held-out web pages (general text; not in the round 2 pilot)", 8 / e0["val_fineweb_edu"], None, 8 / e1["val_fineweb_edu"])
        rows0 += r0("report 01: Loghub", "4 system logs (not agent logs)", 8 / e0["bench_loghub"], mr(f2, ["bench_loghub"]), 8 / e1["bench_loghub"])
        rows0 += r0("report 01: enwik8", "8 x 100 KB of Wikipedia (not agent logs)", 8 / e0["bench_enwik8"], mr(f2, ["bench_enwik8"]), 8 / e1["bench_enwik8"])
    # Table 11: pilot fine-tune, bits per byte at step 0 and at the last eval
    rows7, pil_txt, pil_sum, pil_ana, pil_leak = [], "", "", "", ""
    if pil and len(pil["evals"]) > 1:
        e0, e1 = pil["evals"][0], pil["evals"][-1]
        names = {"bench_swe_chat": "SWE-chat samples", "bench_pairlogs": "PairLogs samples", "bench_pairlogs_long": "PairLogsLong",
                 "bench_swe_chat_long": "SWE-chat long", "bench_loghub": "Loghub (4 logs)", "bench_enwik8": "enwik8 (8 x 100 KB)"}
        keys = [k for k in names if k in e0] + sorted(k for k in e0 if k.startswith("val_"))
        for k in keys:
            lab = f"report 01: {names[k]}" if k in names else f"val: {k[4:]}"
            rows7.append(f'<tr><td>{lab}</td><td class=num>{e0[k]:.4f}</td><td class=num>{e1[k]:.4f}{dd(e1[k], e0[k], "{:+.4f}")}</td>'
                         f'<td class=num>{8 / e0[k]:.2f}</td><td class=num>{8 / e1[k]:.2f}{dd(8 / e1[k], 8 / e0[k], "{:+.2f}")}</td>'
                         f'<td class=num>{(e0[k] / e1[k] - 1):+.1%}</td></tr>')
        agent = ["bench_swe_chat", "bench_pairlogs", "bench_pairlogs_long", "bench_swe_chat_long"]
        gain = {k: e0[k] / e1[k] - 1 for k in keys}
        vals = [k for k in keys if k.startswith("val_")]
        import statistics
        r2e = b.get("r2_pilot", {}).get("evals", [])
        g2 = {k: r2e[0][k] / r2e[-1][k] - 1 for k in r2e[0] if k in r2e[-1] and k != "step" and isinstance(r2e[0][k], float)} if len(r2e) > 1 else {}
        ag2 = sum(8 / r2e[-1][k] for k in agent) / sum(8 / r2e[0][k] for k in agent) - 1 if g2 else None
        gen = pil["data"]["tokens_per_source"].get("fineweb_edu", 0) / pil["data"]["train_tokens"]
        pil_sum = (f" The round 3 pilot ({pil['data']['train_tokens'] / 1e9:.2f}B tokens, {gen:.0%} FineWeb-Edu, {pil['elapsed_s'] / 3600:.1f} node-hours{'' if pil['done'] else ', in progress at step ' + str(e1['step'])})"
                   f" raises the mean compression ratio of the four report 01 agent-log sets by {sum(8 / e1[k] for k in agent) / sum(8 / e0[k] for k in agent) - 1:+.1%}"
                   + (f" (round 2 pilot on agent logs only: {ag2:+.1%})" if ag2 is not None else "")
                   + f" and changes Loghub by {gain['bench_loghub']:+.1%} and enwik8 by {gain['bench_enwik8']:+.1%}"
                   + (f" (round 2: {g2['bench_loghub']:+.1%}, {g2['bench_enwik8']:+.1%})" if g2 else "") + " (<a href=\"#tab-1\">Table 1</a>).")
        pil_leak = (f" An earlier pilot (job {PREV_PILOT}), trained with PairLogs and a looser overlap filter, gained {b['prev_pilot']['bench_swe_chat']:+.0%} on the SWE-chat samples and {b['prev_pilot']['bench_pairlogs']:+.0%} on the PairLogs samples (round 2: {g2.get('bench_swe_chat', 0):+.0%} and {g2.get('bench_pairlogs', 0):+.0%}), so part of that gain came from overlap with the evaluation data."
                    if b.get("prev_pilot") and g2 else "")
        top = sorted(vals, key=lambda k: -gain[k])
        ep = pil["evals"][-2]
        late = statistics.mean(ep[k] / e1[k] - 1 for k in agent)
        e1k = next(e for e in pil["evals"] if e["step"] >= 1000)
        early = statistics.mean((e0[k] / e1k[k] - 1) / (e0[k] / e1[k] - 1) for k in agent if e0[k] / e1[k] - 1 > 0.05)
        hi = [k for k in keys if e1[k] > 1.5]
        b64s = b.get("base64_share", {})
        nm = lambda k: k.replace("bench_", "Report 01 ").replace("val_", "val ")
        hi_b64 = [k for k in hi if b64s.get(k, 0) > 0.1]
        hi_oth = [k for k in hi if k not in hi_b64]
        hi_txt = (" and ".join(f"{nm(k)} ({b64s[k]:.0%} of characters in base64 runs of 200+ characters)" for k in hi_b64)
                  + (" stays" if len(hi_b64) == 1 else " stay") + " above 1.5 bits per byte before and after: base64 is close to incompressible for a text model"
                  " (6 bits per character at best), so ilogs could detect such runs and store them with a plain base64 decoder plus a byte coder instead."
                  if hi_b64 else "")
        if hi_oth:
            hi_txt += f" {', '.join(nm(k) for k in hi_oth)} also stay above 1.5 bits per byte."
        topa = [k for k in top if k[4:] in C.SOURCES]
        g2a = b.get("r2_pilot", {}).get("evals", [])
        gen_txt = ""
        if len(g2a) > 1 and "val_fineweb_edu" in gain:
            q = {k: g2a[0][k] / g2a[-1][k] - 1 for k in ("bench_loghub", "bench_enwik8")}
            gen_txt = (f" With FineWeb-Edu at {gen:.0%} of the tokens, the drop on Loghub and enwik8 is about half that of the round 2 pilot ({q['bench_loghub']:+.1%}, {q['bench_enwik8']:+.1%}),"
                       f" the FineWeb-Edu validation split itself stays at {gain['val_fineweb_edu']:+.1%}, and the agent-log gains are not reduced.")
        pil_ana = (f"<li><b>The pilot fine-tune helps most where the base model knew the format least.</b> The largest gains are on "
                   f"{', '.join(f'{k[4:]} ({gain[k]:+.0%})' for k in topa[:3])}, structured agent logs with repeated templates; the smallest on "
                   f"{', '.join(f'{k[4:]} ({gain[k]:+.0%})' for k in topa[-3:])}. The report 01 agent-log benchmarks gain "
                   f"{min(gain[k] for k in agent):.0%} to {max(gain[k] for k in agent):.0%} in ratio; on average {early:.0%} of their final gain was reached by step {e1k['step']:,}, "
                   f"and the last {e1['step'] - ep['step']:,} steps (learning rate decayed to 10%) changed them by {late:+.1%}. Whether more data helps needs a longer run "
                   f"with a fresh schedule. Loghub and enwik8 are not agent logs and get worse "
                   f"({gain['bench_loghub']:+.1%}, {gain['bench_enwik8']:+.1%}).{gen_txt} {hi_txt} (<a href=\"#tab-11\">Table 11</a>)</li>")
        pil_txt = f"""<h3 id=sec-4-2>4.2 Pilot fine-tune</h3>
<p>Job {PILOT_JOB} (<code>slurm_scripts/il02_ft_pilot.sbatch</code>): one pass over {pil['data']['train_tokens'] / 1e9:.2f}B tokens from
{len(pil['data']['sources']) - ('fineweb_edu' in pil['data']['sources'])} agent-log sources, each capped at 150M tokens (whole sessions, seeded), plus
{pil['data']['tokens_per_source'].get('fineweb_edu', 0) / 1e9:.2f}B tokens of FineWeb-Edu ({pil['data']['tokens_per_source'].get('fineweb_edu', 0) / pil['data']['train_tokens']:.0%} of the mix; <a href="#sec-3-6">Sec. 3.6</a>), {pil['data']['steps']:,} steps of {pil['data']['tokens_per_step']:,} token slots
(row fill {pil['data']['fill']:.1%}), rank 64, lr 2e-4 with 200 warmup steps and cosine decay to 10%. It ran at {pil['tok_s_gpu'] / 1e3:.1f}K tokens/s per GPU
({pil['mfu']:.1%} MFU). Evaluation every 1,000 steps on 2M held-out tokens per source (the 0.5% validation split, never trained on) and on the report 01
benchmark files, which <a href="#sec-3-5">Sec. 3.5</a> keeps out of the training data. Bits per byte here is the model's cross-entropy over the UTF-8 bytes,
coded in 8,192-token segments as ilogs's coder does, so ratio = 8 / bits per byte is the compression ratio ilogs's arithmetic coder would reach up to
its small overhead.{pil_leak}</p>
<div class="wide scroll"><table id=tab-11><caption><b>Table 11.</b> Pilot fine-tune: bits per byte and compression ratio before training (step 0) and after step {e1['step']:,}, for the report 01 benchmark files and each source's validation split. Diffs against step 0 in parentheses (blue = higher; for bits per byte lower is better); the last column is the relative change of the ratio.</caption>
<tr><th>evaluation data</th><th>bits/byte step 0</th><th>bits/byte step {e1['step']:,}</th><th>ratio step 0</th><th>ratio step {e1['step']:,}</th><th>ratio change</th></tr>{''.join(rows7)}</table></div>"""

    # Table 7: overlap with the report 01 evaluation data, per eval set
    ov = json.loads(OVERLAP.read_text())
    sets = {}
    for f, v in ov["eval_files"].items():
        sets.setdefault(v["set"], []).append(v)
    flag_by_set = {}
    for x in ov["flagged"]:
        for f, _ in x["eval"]:
            k = next(v["set"] for g, v in ov["eval_files"].items() if Path(g).name == f)
            flag_by_set.setdefault(k, set()).add(x["sha1"])
    rows6, max_left = [], 0.0
    order6 = ["swe_chat", "swe_chat (sessions)", "swe_chat_long", "pairlogs", "pairlogs (sessions)", "pairlogs_long", "loghub", "enwik8", "enwik8_long"]
    for k in sorted(sets, key=lambda k: order6.index(k) if k in order6 else 99):
        vs = sets[k]
        max_left = max(max_left, sum(v["rare_found_after"] for v in vs) / max(1, sum(v["fingerprints"] - v["boilerplate"] for v in vs)))
        nb = sum(v["fingerprints"] - v["boilerplate"] for v in vs)
        rows6.append(f'<tr><td>{html.escape(k)}</td><td class=num>{len(vs)}</td><td class=num>{sum(v["fingerprints"] for v in vs):,}</td>'
                     f'<td class=num>{sum(v["boilerplate"] for v in vs) / max(1, sum(v["fingerprints"] for v in vs)):.0%}</td>'
                     f'<td class=num>{sum(v["rare_found"] for v in vs) / max(1, nb):.1%}</td><td class=num>{len(flag_by_set.get(k, ())):,}</td>'
                     f'<td class=num>{sum(v["rare_found_after"] for v in vs) / max(1, nb):.1%}</td></tr>')
    n_flag, gb_flag = len(ov["exclude_sha1"]), sum(x["nbytes"] for x in ov["flagged"]) / 1e9
    exact = sum(1 for x in ov["flagged"] for f, h in x["eval"]
                if h >= 0.9 * next(v["fingerprints"] - v["boilerplate"] for g, v in ov["eval_files"].items() if Path(g).name == f))
    P = ov["params"]
    G = b.get("general", {"rows_raw": 1, "rows_kept": 1, "tokens": 0})
    G_ov = sum(1 for x in ov["flagged"] if x["source"] == "fineweb_edu")
    WA0 = json.loads((AL / "results" / "wikipedia_audit_before.json").read_text())  # audit_wikipedia.py before / after the 2026-12-07 filter
    WA1 = json.loads((AL / "results" / "wikipedia_audit.json").read_text())
    WA_TXT = ("from_wikipedia", "uses_material", "retrieved_from", "licence_note", "other_attribution")
    wa_tr = lambda r, ks: sum(r["status_by_kind"].get(k, {}).get("train", 0) for k in ks)
    S2_TXT, S2_COST, S2_NH = step2_section() or ("", "", 0.0)
    N_TXT, N_COST, N_GPU_NH, N_CPU_NH, N_SUM = night_section()
    _b, _p = _ho("base"), _ho("pilot")
    s2_sum = (f" On frozen held-out data the unmodified base model is best or tied on every set; the pilot's agent-log gain was memorization "
              f"({_p['sensitivity_heldout_agent']['0.001']['bpb_copies'] / _b['sensitivity_heldout_agent']['0.001']['bpb_copies'] - 1:+.1%} against the base on the cleanest held-out agent traces), "
              f"so the next model targets base quality at 18 layers and 4 KV heads through 32K tokens (<a href=\"#sec-7\">Sec. 7</a>)." if _b and _p else "")

    return compact(f"""<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Fine-tuning Qwen for log compression</title><link rel=stylesheet href="theme.css">
<style>.wide{{overflow-x:auto}} .dd{{font-size:.68rem;color:var(--text-2);font-weight:400}} .dd.pos{{color:var(--accent)}} .dd.neg{{color:var(--bad)}}
td.note{{color:var(--text-3);font-size:.72rem;max-width:26em}} td.num{{text-align:right;white-space:nowrap}} .sub{{font-size:.75rem;color:var(--text-3)}}
.scroll{{max-height:34em;overflow:auto}} .scroll th{{position:sticky;top:0;background:var(--bg,#fff)}}</style></head><body>
<nav class=topnav><a href="index.html">&larr; All reports</a></nav>
<h1>02. Fine-tuning Qwen for log compression: agent-log training data and a LoRA pipeline</h1>
<p class=box><b>Summary.</b> We collected {len(per)} sources of raw AI-agent logs ({tot["sessions"]:,} sessions, {tot["tokens"] / 1e9:.0f}B Qwen3 tokens,
{long_share:.0%} of the bytes in sessions of 100 KB or more; <a href="#tab-2">Table 2</a>) whose licences allow commercial use (<a href="#sec-3-1">Sec. 3.1</a>),
that hold tool-using agent traces (<a href="#sec-3-2">Sec. 3.2</a>) and that share no rare text window with the report 01 evaluation data (<a href="#sec-3-5">Sec. 3.5</a>),
plus FineWeb-Edu general text without Wikipedia (<a href="#sec-3-6">Sec. 3.6</a>). A LoRA fine-tune of Qwen3-0.6B-Base on them runs at {m8["tok_s_gpu"] / 1e3:.1f}K tokens/s
per H100 ({m8["mfu"]:.1%} MFU; <a href="#tab-9">Table 9</a>).{pil_sum}{heal_summary()} A design for the next fine-tune (<a href="#sec-6">Sec. 6</a>) ranks a confidence-based stop rule
for speculative unzip (1.17x in simulation, no training), local/global attention and log-specific tokens; it ranked a learned draft head lower, before the round 4 head above.{s2_sum}{N_SUM} Generated {now} ET.</p>
{f"""<div class=wide><table id=tab-1><caption><b>Table 1.</b> Compression ratio (original bytes / coded bytes, from the model's bits per byte) of Qwen3-0.6B-Base before and after LoRA fine-tuning. Round 2 pilot: the 26 agent-log sources of round 2 ({r2['data']['train_tokens'] / 1e9 if r2 else 0:.2f}B tokens). Round 3 pilot: {len([x for x in pil['data']['sources'] if x in C.SOURCES])} agent-log sources plus FineWeb-Edu general text at {pil['data']['tokens_per_source'].get('fineweb_edu', 0) / pil['data']['train_tokens']:.0%} of the {pil['data']['train_tokens'] / 1e9:.2f}B training tokens (<a href="#sec-3-6">Sec. 3.6</a>, <a href="#sec-4-2">Sec. 4.2</a>; full breakdown in <a href="#tab-11">Table 11</a>). No training or validation document shares any rare text window with a report 01 evaluation file, and PairLogs is not a training source (<a href="#sec-3-5">Sec. 3.5</a>). Diffs and changes are against the base model, evaluated at each run's step 0 (blue = higher ratio, better); the base column is the round 3 run's step 0.</caption>
<tr><th>evaluation data</th><th>what</th><th>Qwen3-0.6B-Base</th><th>round 2 pilot</th><th>change</th><th>round 3 pilot</th><th>change</th></tr>{rows0}</table></div>""" if rows0 else ""}
<ul class=lead>
<li><b>Goal</b>: training data and a fast LoRA pipeline to fine-tune ilogs's coder model on AI agent logs, long sessions and agent swarms in particular.</li>
<li><b>Data</b>: {len(real_src)} sources of real user sessions ({real_tok / 1e9:.1f}B tokens), {len(swarm_src)} swarm sources ({swarm_tok / 1e9:.1f}B, up to 1,000 agents), benchmark runs, research agents, tool use and computer use; 14 sources were added in round 3 (<a href="#tab-2">Table 2</a>). Public swarm projects mostly published code, not logs (<a href="#tab-5">Table 5</a>).</li>
<li><b>Pipeline</b>: [EOS] + 8,192-token segments packed into 16,512-token rows (what the coder codes), LoRA rank 64 on all linears, FlashAttention 4, a fused cross-entropy (<a href="#sec-4">Sec. 4</a>).</li>
<li><b>Layout</b>: <a href="#sec-1">Sec. 1</a> background, <a href="#sec-2">2</a> search and processing, <a href="#sec-3">3</a> corpus and audits, <a href="#sec-4">4</a> pipeline and pilot, <a href="#sec-5">5</a> analysis, <a href="#sec-6">6</a> design for a faster coder, <a href="#sec-7">7</a> held-out evaluation, the step 2 recipe, v9 to v11 and the integer format, <a href="#sec-8">8</a> next steps. Detail tables are collapsed; click to open.</li>
</ul>

<h2 id=sec-1>1. Background</h2>
<p>ilogs codes a text with a small language model and an arithmetic coder, so the compressed size is the model's cross-entropy on the text.
Qwen3-0.6B-Base was trained on general web text, while ilogs is meant for agent logs: JSON lines with prompts, reasoning, tool calls and long tool
outputs. Fine-tuning on such logs should lower the bits per byte and raise the compression ratio. This report collects the training data and builds
the training pipeline, and runs a first fine-tune (<a href="#sec-4-2">Sec. 4.2</a>).</p>

<h2 id=sec-2>2. Search and processing</h2>
<ul>
<li><b>Search</b> (2026-12-05): Hugging Face API sweeps (about 85 keywords, 45 organisations, the 1,064 repos with the <code>agent-traces</code> tag, swarm and multi-agent tags), two rounds of web and GitHub searches for swarm projects, and a search for non-coding agents (deep research, browsing, games). Parallel search agents sampled rows of each candidate to measure length and to check that tool outputs are present.</li>
<li><b>Selection</b>: raw multi-turn logs with tool outputs, long sessions first, licences that allow training (CC-BY, MIT, Apache, ODC-By), real users and swarms preferred over synthetic rollouts, and a 100 GB download budget (the ilogs rule; the user later approved going over it for the full swarm runs, so the total is {tot["raw_gb"]:.0f} GB). Datasets whose authors ask to stay out of training corpora (canary strings) were left out.</li>
<li><b>Licence filter</b> (<code>data/agent_logs/licenses.py</code>): only text that allows commercial use without copyleft (<a href="#sec-3-1">Sec. 3.1</a>).</li>
<li><b>Trace filter</b>: sessions with no tool call and no tool output are dropped, except in three multi-agent sources without a tool protocol (<a href="#sec-3-2">Sec. 3.2</a>).</li>
</ul>
<details class=more><summary>Conversion, tokenization and minification</summary><ul><li><b>Conversion</b> (<code>data/agent_logs/build.py</code>): one document per session. Native log files (Claude Code, Codex, pi and CLI stdout) are kept byte for byte. A dataset row holding one trajectory becomes one JSON line for the row's other fields, then one JSON line per message, span or turn. PairLogs uses the stored-chat JSONL of report 01. agentlogs becomes one JSON line per raw API event. The 40 sample sessions and 8 long sessions of report 01 are excluded by id, and every session overlapping a report 01 evaluation file is dropped (<a href="#sec-3-5">Sec. 3.5</a>).</li>
<li><b>Tokens and filters</b> (<code>research/compress/ilogs_research/finetune/prepare.py</code>, <code>data/agent_logs/profile.py</code>): the Qwen3 tokenizer without special tokens, as the coder encodes text. Exact duplicates (SHA-1 of the text) are dropped across sources, keeping the copy in the source listed first (real sessions first). Sessions with a credential pattern (API keys, tokens, private keys) are dropped. 0.5% of sessions (by hash) form the validation split.</li>
<li><b>Minification</b> (<code>data/agent_logs/minify.py</code>, applied in <code>prepare.py</code>): every line that parses as JSON, and every document that is one JSON value, loses the whitespace outside its string literals; strings, numbers, escapes and key order stay byte for byte, so the parsed values are identical and no information is lost. Other text is unchanged. This removes {1 - tot["bytes"] / tot["bytes_raw"]:.1%} of the bytes overall (<a href="#tab-2">Table 2</a>). Report 01's benchmark files are not minified, so the evaluation data stays as published.</li>
</ul></details>

<h2 id=sec-3>3. The corpus</h2>
<div class="wide scroll"><table id=tab-2><caption><b>Table 2.</b> Downloaded sources, grouped by kind. Raw GB is the download on disk; sessions, text GB and tokens (Qwen3, billions) are after the licence filter (<a href="#sec-3-1">Sec. 3.1</a>), minification, and removing exact duplicates, credential-flagged sessions, sessions overlapping the report 01 evaluation data (<a href="#sec-3-5">Sec. 3.5</a>) and sessions without tool calls or tool outputs (<a href="#sec-3-2">Sec. 3.2</a>); counts of the removed sessions are in the last four columns. Minify saving: bytes removed by lossless JSON minification. Median and p90 are session sizes in UTF-8 bytes; "&ge; 100 KB" is the share of the source's bytes in sessions of at least 100 KB. Source names link to the dataset pages; what was taken from each source is in the notes below.</caption>
<tr><th>source</th><th>kind</th><th>agents / models</th><th>licence</th><th>raw GB</th><th>sessions</th><th>text GB</th><th>tokens (B)</th><th>median</th><th>p90</th><th>&ge; 100 KB</th><th>minify saving</th><th>dups</th><th>credentials</th><th>eval overlap</th><th>no tool use</th></tr>
{''.join(rows1)}</table></div>
<details><summary>Table 2 notes: what was taken from each source</summary><ul>{notes1}</ul></details>

<figure id=fig-1><figcaption><b>Fig. 1.</b> Session sizes per source (after filtering), sorted by median. Bar: 10th to 90th percentile; tick: median; dot: largest session. Log scale; hover a row for its numbers.</figcaption>
{fig_lengths(per)}</figure>

<h3 id=sec-3-1>3.1 Licence audit</h3>
<p>Only text whose licence allows commercial use without copyleft is kept (MIT, Apache, BSD, ISC, CC0, CC-BY, ODC-By). Two sources were removed whole, PairLogs was removed for overlap with the evaluation data, and {lic_drop:,} sessions of the two sources that mix licences were dropped (<a href="#tab-3">Table 3</a>).</p>
<details class=more><summary>How the licences were checked</summary><p>Every source must allow commercial use without copyleft: MIT, Apache, BSD, ISC, CC0, CC-BY and ODC-By pass; GPL, AGPL, LGPL, MPL,
CC-BY-SA, non-commercial (PolyForm-NC, Elastic, FSL), custom terms, "other" with no stated grant and no licence fail. The licence of each Hugging Face
source was read from its card, licence files and gating terms (<code>data/agent_logs/audit_licenses.py</code>), of each GitHub source from the repository,
and of moltbook from each of its {len(lraw.get("moltbook", {}).get("repos", {})) or 30} repositories. Two sources were removed whole: Exgentic traces (no licence) and swarmeval (not agent traces, <a href="#sec-3-2">Sec. 3.2</a>); PairLogs was removed for overlap with the evaluation data (<a href="#sec-3-5">Sec. 3.5</a>).
Two sources mix licences per session and are filtered by their own metadata (<code>data/agent_logs/licenses.py</code>, applied in <code>build.py</code>):
SWE-chat sessions keep the licence of the repository they worked on, and pi_sessions copies sessions from {len([1 for v in lic["pi_sessions"]["metadata"]])} kinds of upstream licence.
This drops {lic_drop:,} sessions (<a href="#tab-3">Table 3</a>). Model providers' terms of service can restrict training on their outputs; they are not licences of the data and are not checked here.</p></details>
<div class="wide scroll"><table id=tab-3><caption><b>Table 3.</b> Licence audit per source. Catalog licence: what the dataset page states; tag: the Hugging Face licence tag (GitHub: the repository's licence). Sessions: converted sessions kept after the licence filter (before deduplication); dropped: sessions removed for their licence, with the licences found in the source's metadata (counts over all metadata rows, including sessions that build.py skips for other reasons).</caption>
<tr><th>source</th><th>catalog licence</th><th>tag</th><th>verdict</th><th>sessions</th><th>dropped</th><th>dropped licences</th></tr>{''.join(rowsL)}</table></div>

<h3 id=sec-3-2>3.2 Trace audit and quality ranking</h3>
<p>Sessions without any tool call or tool output are dropped ({n_na:,}). Ranked by frontier-model share plus harness tier, {n_top} sources score 1.5 or more and hold {top_tok / 1e9:.1f}B tokens ({top_tok / tot["tokens"]:.0%} of the corpus; <a href="#tab-4">Table 4</a>).</p>
<details class=more><summary>How traces were audited and sources scored</summary><p><code>data/agent_logs/audit_traces.py</code> reads 60 seeded sessions per source and counts tool calls, tool outputs and turns with patterns for each log
format (JSON tool_use / function_call / toolCall fields, harmony recipients, OpenClaw gateway lines, markdown tool calls), and reads the model names in the
sessions' metadata. A session counts as agentic with a tool call, a tool output and at least 4 turns. For training, a session without any tool call or
tool output is dropped ({n_na:,} sessions; <a href="#tab-2">Table 2</a>, last column), except in mast, societysim and rh_swarm, whose agents act through messages, game moves and
unit-tested answers rather than a tool protocol. The quality score (<code>data/agent_logs/rank_quality.py</code>) is the share of frontier models
(Claude Sonnet / Opus / Fable 4+, GPT-5+ without mini / nano / oss, o3 / o4, Gemini 2.5 / 3 Pro) plus the harness tier / 3, where tier 3 is a shipped agent
product recording its native log, 2 a research scaffold with tools, and 1 a simulated world without a tool protocol; a frontier model in a product scores 2.
{n_top} sources score 1.5 or more and hold {top_tok / 1e9:.1f}B tokens ({top_tok / tot["tokens"]:.0%} of the corpus; <a href="#tab-4">Table 4</a>).</p></details>
<div class="wide scroll"><table id=tab-4><caption><b>Table 4.</b> Sources ranked by quality score = frontier share + harness tier / 3. Frontier: share of sampled sessions naming a frontier model, among those that name a model (* from the dataset card or the run configuration when the logs do not name one). Tool calls: share of sampled sessions with a tool call; agentic: with a tool call, a tool output and 4+ turns. Tokens: after all filters (<a href="#tab-2">Table 2</a>).</caption>
<tr><th>#</th><th>source</th><th>kind</th><th>harness tier</th><th>harness</th><th>frontier</th><th>top models</th><th>tool calls</th><th>agentic</th><th>tokens (B)</th><th>score</th></tr>{''.join(rowsQ)}</table></div>

<h3 id=sec-3-3>3.3 Swarm data</h3>
<div class=wide><table id=tab-5><caption><b>Table 5.</b> Agent swarm projects and what each published (searched 2026-12-05). Rows marked "taken" are in the corpus; AI Village needs written permission for training, and the last three published logs that cannot be used.</caption>
<tr><th>project</th><th>what is public</th></tr>{rows2}</table></div>

<h3 id=sec-3-4>3.4 Found but not downloaded</h3>
<div class="wide scroll"><table id=tab-6><caption><b>Table 6.</b> Candidates found but not downloaded, with size, licence and the reason. Most were left out for the 100 GB budget; the first is the remaining part of a source in <a href="#tab-2">Table 2</a>.</caption>
<tr><th>dataset</th><th>size</th><th>licence</th><th>reason</th></tr>{rows3}</table></div>
<details><summary>Excluded on purpose (authors ask to stay out of training corpora, or unlawful material)</summary><ul>{excl}</ul></details>

<h3 id=sec-3-5>3.5 Overlap with the report 01 evaluation data</h3>
<p>PairLogs is removed whole, and every session that shares {"any rare" if P["min_hits"] <= 1 else "several rare"} {P["window"]}-token window with a report 01 evaluation file is dropped ({n_flag:,} sessions, {gb_flag:.1f} GB). Afterwards {max_left:.1%} of any evaluation set's rare windows remain in kept sessions (<a href="#tab-7">Table 7</a>).</p>
<details class=more><summary>How the overlap check works</summary><p>No report 01 evaluation text may reach training or validation. PairLogs, a report 01 benchmark source, is removed whole. SWE-chat is also a benchmark
source and stays a training source, so the corpus is checked against every report 01 evaluation file (<code>data/agent_logs/eval_overlap.py</code>). The check works on Qwen3 tokens, so it ignores format: it hashes every {P["window"]}-token window and keeps
1 in {P["sample"]} by hash value, so the same text gives the same fingerprints wherever it occurs. A fingerprint found in more than
{P["boilerplate_sessions"]} corpus sessions is boilerplate (system prompts, tool schemas) and ignored; the others are rare. A corpus session is excluded when
it shares {"any rare fingerprint" if P["min_hits"] <= 1 else f"at least {P['min_hits']} rare fingerprints"} with an evaluation file.
This removes {n_flag:,} sessions ({gb_flag:.1f} GB) before training (<code>research/compress/ilogs_research/finetune/data.py</code> and <code>profile.py</code> drop them by SHA-1).
{exact} of them hold at least 90% of an evaluation file's rare fingerprints, that is a copy of it (the report 01 long sessions: the PairLogs and SWE-chat
shards were built before their ids joined the build's exclusion list); the rest are sessions that share snippets with an evaluation file: the same
repositories and files, common code and log lines. After the exclusion, {max_left:.1%} of any evaluation set's rare fingerprints remain in kept sessions
(left after); what is shared with kept sessions is boilerplate found in more than {P["boilerplate_sessions"]} sessions (agent system prompts, tool schemas), which no evaluation file owns.</p></details>
<div class=wide><table id=tab-7><caption><b>Table 7.</b> Report 01 evaluation files against the corpus, per evaluation set. Fingerprints: sampled 32-token windows of the files; boilerplate: share found in more than {P["boilerplate_sessions"]} corpus sessions. Found before: share of the rare fingerprints present anywhere in the corpus; sessions excluded: corpus sessions flagged for the set; left after: share of rare fingerprints still present in sessions that are kept.</caption>
<tr><th>evaluation set</th><th>files</th><th>fingerprints</th><th>boilerplate</th><th>found before</th><th>sessions excluded</th><th>left after</th></tr>{''.join(rows6)}</table></div>

<h3 id=sec-3-6>3.6 General text</h3>
<p>Round 3 mixes <a href="https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu">FineWeb-Edu</a> (ODC-By 1.0) into training at 20% of the tokens, so the coder keeps its general text model. {G["rows_kept"]:,} pages ({G["tokens"] / 1e9:.2f}B tokens) remain after dropping {G["rows_raw"] - G["rows_kept"]:,} pages from Wikipedia, its sister projects and its mirrors (by URL or attribution text) and {G_ov:,} pages that overlap the evaluation data; the pilot samples {GEN_CAP / 1e9:.2f}B tokens.</p>
<details class=more><summary>How Wikipedia is kept out</summary><p>To keep the coder from losing its general text model, round 3 mixes general text into training at 20% of the tokens. The source is FineWeb-Edu
(<a href="https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu">HuggingFaceFW/fineweb-edu</a>, ODC-By 1.0, which allows commercial use): web pages
that a classifier rated as educational, a filtered subset of Common Crawl. 4 of the 14 shards of its 10B-token sample were downloaded
({G["rows_raw"]:,} pages). Wikipedia is a report 01 test set (enwik8), so it is kept out in two steps: <code>build.py</code> drops the
{G["rows_raw"] - G["rows_kept"]:,} pages ({(G["rows_raw"] - G["rows_kept"]) / G["rows_raw"]:.1%}) whose URL is on Wikipedia, a Wikimedia sister project or one of about 50 mirrors and forks, or whose text credits Wikipedia, and the
overlap check of <a href="#sec-3-5">Sec. 3.5</a> runs on the rest without the boilerplate exemption (a sentence quoted from Wikipedia on many web pages
would otherwise count as boilerplate); it drops {G_ov:,} more pages. {G["rows_kept"]:,} pages ({G["tokens"] / 1e9:.2f}B tokens) remain; the pilot samples
{GEN_CAP / 1e9:.2f}B tokens of them, 0.25 times its agent-log tokens. FineWeb-Edu is not counted in the agent-log tables (<a href="#tab-2">Tables 2</a> to <a href="#tab-5">5</a>).</p>
<p>Audit (<code>data/agent_logs/audit_wikipedia.py</code>, 2026-12-07). The first URL filter left {wa_tr(WA0, WA_TXT[:4]):,} training pages with Wikipedia text markers
("From Wikipedia, the free encyclopedia", "uses material from the Wikipedia article", "Retrieved from" a Wikipedia URL, the CC BY-SA note), mostly copies on
mirrors (thefullwiki, wiki-offline, mashpedia) and Wikimedia sister projects. A wider check found about 1,600 more under other attributions (Wikia imports with
"Creative Commons Licensed content from Wikipedia", "Wikipedia contributors") and about 1,500 on mirrors without attribution (wikivisually, kidzsearch, zxc.wiki,
wikien*.appspot, unionpedia and others among the top 300 wiki-like hosts). After the filter, {WA1["pages"]:,} pages remain and {wa_tr(WA1, WA_TXT):,} training pages carry
any of these markers. The {WA1["counts"].get("host", 0):,} pages left on wiki-like hosts are other sites (Conservapedia, wikiHow, Investopedia, Fandom wikis), and
{WA1["counts"].get("wiki_link", 0):,} pages only link to Wikipedia. Runs before 2026-12-07 (the pilot, the healing runs of <a href="#sec-6-10">Sec. 6.10</a> and the draft heads of
<a href="#sec-6-11">Sec. 6.11</a>) used the earlier filter, with about 0.2% of FineWeb pages copied from Wikipedia; the 12-layer runs use the new one.</p></details>

{tokonly_section()}
<h2 id=sec-4>4. Fine-tuning pipeline</h2>
<ul>
<li><b>Training unit</b>: [EOS] + one coder segment (a session's tokens cut every 8,192 tokens from its start), exactly what <code>ilogs/engine/vllm_coder.py</code> codes: the EOS token is the only context and positions start at 0. Units are packed into rows of 16,512 tokens (two full units fit); positions restart and attention is masked per unit, so a packed row trains the coder's own conditionals. Every segment token is a target.</li>
</ul>
<details class=more><summary>Model, speed and parity checks</summary><ul><li><b>Model</b> (<code>research/compress/ilogs_research/finetune/qwen3.py</code>): Qwen3-0.6B-Base re-implemented in 200 lines, frozen bf16 weights, LoRA (rank 64, &alpha; 64) on q, k, v, o, gate, up and down of all 28 layers (40.4M parameters, fp32 master, fused AdamW). q/k/v and gate/up run as one matmul each, LoRA included (a block-diagonal B keeps one update per projection, so merging is exact). <code>merge_and_save</code> writes a plain HF checkpoint for the vLLM coder.</li>
<li><b>Speed</b> (<code>research/compress/ilogs_research/finetune/train.py</code>; round 2 changes in <a href="#sec-4-1">Sec. 4.1</a>): torch.compile of the decoder stack with static shapes, varlen attention over the flattened rows (round 1: torch's cuDNN SM90 flash kernels; round 2: FlashAttention 4), a chunked fused cross-entropy that computes dL/dh in the forward pass and never stores the [tokens, 151,936] logits, one flat all-reduce of the LoRA gradients per step, and a background data thread.</li>
<li><b>Checks</b> (<code>research/compress/ilogs_research/finetune/check_model.py</code>, 2 swe_chat sample segments of 3,000 tokens packed in one row): NLL per token {ck["nll_varlen"]:.4f} (varlen) and {ck["nll_flex"]:.4f} (flex) against {ck["nll_hf"]:.4f} for transformers run on each segment alone ({ck["nll_rel_diff_varlen"]:.3%} and {ck["nll_rel_diff_flex"]:.3%}); fused CE gradient within {ck["ce_grad_rel_err"]:.2%} of autograd through full logits; merged checkpoint within {ck["merge_nll_rel_diff"]:.2%} of the LoRA model in NLL.</li>
</ul></details>
<div class=wide><table id=tab-8><caption><b>Table 8.</b> Training throughput on H100s, 60 steps on 4 corpus sources, rows of 16,512 tokens, mean over steps 21-60 (after compilation). Tokens/s counts real tokens (padding excluded); MFU = model FLOPs / (time &times; 989 TFLOP/s) with model FLOPs = 4 N<sub>linear</sub> + 4 V d + 6 r (in + out) per LoRA linear per token, plus 12 n<sub>heads</sub> d<sub>head</sub> per causal (q, kv) pair per layer. Diffs against the first working version (flex attention, B 2, shaded) in parentheses (blue higher). B = rows per GPU per step. The first varlen sweep crashed (backward buffer of 259 GiB, fixed by tight cu_seqlens); the FA4 flag routes nothing to FA4, since torch's varlen call keeps dispatching to cuDNN.</caption>
<tr><th>variant</th><th>attention</th><th>B</th><th>GPUs</th><th>rank</th><th>compile</th><th>K tokens/s per GPU</th><th>MFU %</th><th>memory GB</th></tr>
{''.join(rows4)}</table></div>
<h3 id=sec-4-1>4.1 Raising MFU</h3>
<p>Profiling each step and attacking the largest kernel family raised MFU on 8 GPUs from {best8["mfu"]:.1%} to {m8["mfu"]:.1%} (<a href="#tab-9">Table 9</a>): FlashAttention 4, LoRA adds in the matmul epilogues, RoPE tables outside the compiled graph, one flat gradient all-reduce with no host syncs, and quack's fused cross-entropy. FP8 for the frozen weights, max-autotune and CUDA graphs did not help.</p>
<details class=more><summary>What each change did</summary>
<p>Each change was profiled (<code>train.py --profile</code>, CUDA time per kernel family) and the next change aimed at the largest family
(<a href="#tab-10">Table 10</a>), with all variants of a round run side by side on one node (<code>slurm_scripts/il02_ft_mfu.sbatch</code>,
<a href="#tab-9">Table 9</a>). Kernel choices were timed alone first (<code>research/compress/ilogs_research/finetune/bench_attn.py</code>, <code>bench_ce.py</code>) and checked
against transformers and against each other (<code>check_model.py</code>).</p>
<ul>
<li><b>Attention</b>: FlashAttention 4's SM90 kernels (flash-attn-4, wrapped as torch custom ops in <code>research/compress/ilogs_research/finetune/kernels.py</code> so torch.compile keeps the graph) are 14% faster than cuDNN in the forward and 7% in the backward on the training shapes. NLL matches transformers within 0.05%; LoRA gradients differ from cuDNN's by 3.3%, the same as cuDNN against flex attention (3.2%), so this is the bf16 spread between correct kernels.</li>
<li><b>LoRA adds</b>: the adapter output is added in the base matmul's epilogue (addmm) in the forward and in dL/dx, which removes two elementwise passes over every projection's input and output per layer.</li>
<li><b>RoPE</b>: inductor had fused cos() and sin() into every layer's q / k norm + RoPE kernel, recomputing the tables per head and per layer; computing them once outside the compiled graph made those kernels memory bound again.</li>
<li><b>Gradients</b>: on 8 GPUs, 5% of the step was spent in NCCL waiting for other ranks. The LoRA gradients now live in one flat buffer (no copy kernels, no per-parameter memsets), the token count rides in the same all-reduce, and the loss stays on the GPU until a log step, so the step has no host syncs: the 8-GPU penalty fell from 9.5% to {1 - m8["tok_s_gpu"] / m1["tok_s_gpu"]:.1%}.</li>
<li><b>Cross-entropy</b>: quack's scaled-exp linear cross-entropy (GEMM with a fused log-sum-exp epilogue) is 23% faster than the compiled chunked CE (loss within 4e-7, dL/dh within 0.3%).</li>
<li><b>Rejected</b>: FP8 matmuls for the frozen weights (dL/dx only: slower, the per-row quantization costs more than the matmul saves at hidden size 1,024; forward too: no faster, NLL +0.27% and LoRA gradients 23% off), max-autotune, CUDA graphs, B 2 (no gain) and FA4's V-in-registers backward.</li>
</ul>
</details>
<div class=wide><table id=tab-9><caption><b>Table 9.</b> MFU round 2: throughput per GPU over steps 21-40 of 60 (forum_swarm and openresearcher, 300M tokens each, rows of 16,512 tokens, rank 64). Indented rows add one change to the row above. Diffs against the round 1 best (cuDNN varlen, B 3, shaded) in parentheses (blue higher). The pilot (<a href="#sec-4-2">Sec. 4.2</a>) uses the last row's configuration.</caption>
<tr><th>variant</th><th>GPUs</th><th>job</th><th>K tokens/s per GPU</th><th>MFU %</th><th>memory GB</th></tr>{''.join(rowsM)}</table></div>
<div class=wide><table id=tab-10><caption><b>Table 10.</b> Share of CUDA time per kernel family over 3 training steps: round 1 (cuDNN varlen, B 3, 1 GPU; job 2654801) and round 2 (FA4, epilogues, RoPE outside the graph, flat gradients, quack CE, B 3, rank 0 of 8 GPUs; job {MFU_PROFILE[0]}).</caption>
<tr><th>kernel family</th><th>round 1</th><th>round 2</th></tr>{rows5}</table></div>
{pil_txt}

<h2 id=sec-5>5. Analysis</h2>
<ol>
<li><b>Long, raw logs are plentiful; swarm logs are rare.</b> Real coding sessions and long benchmark runs give most of the long documents (<a href="#fig-1">Fig. 1</a>). Public swarm logs exist mainly from research runs (pybot, the autoresearch forums, Claude societies); the large public swarms (P vs NP, the GTA port) kept their transcripts on contributors' machines.</li>
<li><b>Mixture matters more than size.</b> A few sources dominate the tokens (<a href="#tab-2">Table 2</a>). For training, per-source caps (<code>train.py --caps</code>) can balance real sessions, swarms and synthetic rollouts; JSON-heavy sources such as agentlogs repeat structure and may need lower weight, and the quality ranking (<a href="#tab-4">Table 4</a>) suggests giving the frontier, product-harness sources more weight.</li>
<li><b>Attention now bounds the step.</b> After round 2, attention is {prof2.get("attention", 0):.0%} of CUDA time at about 550 TFLOP/s (forward and backward), close to what FA3-class kernels reach on H100 at head dimension 128, and matmuls are {prof2.get("matmul", 0):.0%}; the compiled elementwise share fell from {prof.get("triton (fused elementwise / norm / CE)", 0):.0%} to {prof2.get("triton (fused elementwise / norm / CE)", 0):.0%} (<a href="#tab-10">Table 10</a>). Attention is over half the model FLOPs at 8,192-token segments, so further gains need a faster attention backward. One 8-GPU node trains about {m8["tok_s_gpu"] * 8 * 3600 / 1e9:.1f}B tokens per hour, so one pass over the {tot["tokens"] / 1e9:.0f}B-token corpus would take about {tot["tokens"] / (m8["tok_s_gpu"] * 8 * 3600):.0f} node-hours.</li>
{pil_ana}

</ol>
<details class=more><summary>Caveats</summary><ul><li>The licence audit trusts the licence each publisher states; the outputs of closed models may also fall under their providers' terms (<a href="#sec-3-1">Sec. 3.1</a>). The trace audit samples 60 sessions per source, so its shares are within about 13 points at 95%. Some sessions in real-user sources contain personal paths and names masked imperfectly by their publishers. Exact deduplication does not catch the same session stored in two formats (for example dataclaw sessions inside PairLogs and in the dataclaw sources).</li></ul></details>

<h2 id=sec-6>6. Speed through the next fine-tune</h2>
<p>Written with a Claude Fable 5.2 agent that read report 01b and the coder, drafter and training code, and measured what it could in 5 single-GPU
jobs (0.07 node-hours) on the round 2 pilot model. Tags: [M] measured here (HF bf16 statistics, not the vLLM coder), [R] from report 01b or this report,
[E] estimate. The summary and the experiments to run first (<a href="#sec-6-8">Sec. 6.8</a>) are shown; the rest is collapsed. Code:
<code>research/compress/ilogs_research/finetune/spec/</code>; results: <code>data/agent_logs/results/spec/</code>.</p>
<ul>
<li><b>No training, sure gain</b>: stop drafting when the calibrated confidence of the draft falls below a threshold and allow up to 16 draft tokens: 1.17x faster unzip in simulation, same bytes (<a href="#tab-14">Table 14</a>).</li>
<li><b>Through the fine-tune</b>: local/global attention (every second layer sees 512 tokens plus 4 sink tokens; about 1.4x per step at 8,192 tokens [E]) and 4,096 log-specific token merges (28% to 30% fewer tokens [M]) are the best bets without retraining. Dropping whole layers costs many bits unhealed; round 4 heals 8 and 14 removed layers with distillation (<a href="#sec-6-10">Sec. 6.10</a>).</li>
<li><b>Learned draft head</b>: the first probes reached 36% to 44% top-1 against about 60% needed for 1.3x, so it is gated on a 0.4 node-hour bake-off (<a href="#tab-15">Table 15</a>).</li>
<li><b>Co-design</b>: writing the accepted draft length into the stream costs 0.9 to 1.6 bits per round, more than it saves; keep exact acceptance and add only zero-bit hints chosen by zip (<a href="#sec-6-5">Sec. 6.5</a>).</li>
</ul>
{collapse_secs(spec_summary_collapsed(SPEC_HTML), ["sec-6-3", "sec-6-5", "sec-6-6", "sec-6-7", "sec-6-9"])}
{prune_section()}
{draft_section()}
{S2_TXT}
{N_TXT}

<h2 id=sec-8>8. Next steps</h2>
<ul>
<li><b>v12</b>: evaluate the int-v2 QAT continuation of v11 (<a href="#sec-7-8">Sec. 7.8</a>) on the held-out sets against v11 and E4's gate (within 0.5% on every set).</li>
<li><b>Speed</b>: finish the layer pruning runs (<a href="#tab-24">Table 24</a>), measure the general draft head (<a href="#tab-25">Table 25</a>) in the simulator of <a href="#sec-6-5">Sec. 6.5</a> for its real speed-up, then retrain it on the final trunk, and run E0 and E1 of <a href="#tab-22">Table 22</a>.</li>
<li><b>Real compression</b>: code the report 01 benchmarks with the pilot's merged checkpoint in the vLLM coder and check the sizes against <a href="#tab-11">Table 11</a>.</li>
<li><b>Longer run</b>: 10 to 20B tokens with per-source caps tuned (5 to 10 node-hours, needs approval); the pilot saw {pil["data"]["train_tokens"] / tot["tokens"]:.0%} of the corpus.</li>
<li><b>More data, if wanted</b>: the rest of agentlogs (44 GB), Open-SWE-Traces or CoderForge for scale, AI Village with permission.</li>
</ul>

<details><summary>Computational cost</summary>
<ul>
<li>Downloads ({tot["raw_gb"]:.0f} GB from Hugging Face and GitHub), conversion (<code>build.py</code>, up to 96 processes), the licence and trace audits (minutes) and minification plus tokenization (<code>prepare.py</code>, 80 processes, about 1.5 hours) ran on the login node's CPUs (176 cores), no GPU.</li>
<li>GPU jobs, all at P4: {''.join(f"{j} {n} ({sec / 60:.1f} min, {g} GPUs: {w}); " for j, n, sec, g, w in jobs)}total {node_h:.2f} H100 node-hours.</li>
<li>Round 5 (<a href="#sec-7">Sec. 7</a>), P4, some moved to P3 when queued: {S2_COST}total {S2_NH:.1f} H100 node-hours, plus about 0.3 node-hours of 1-GPU held-out evaluations (about 10 minutes per model) and CPU-only overlap scans and caches (96 cores each, no GPU). Throughput on 8 GPUs after the fixes of <a href="#sec-7-3">Sec. 7.3</a>: 66K tokens/s per H100 for the 18-layer, 4-KV-head student, 61K with windowed layers.</li>
{N_COST}
<li>Training throughput, round 1: {best["tok_s_gpu"]:,.0f} tokens/s on 1 GPU ({best["mfu"]:.1%} MFU), {best8["tok_s_gpu"]:,.0f} tokens/s per GPU on 8 GPUs ({best8["mfu"]:.1%} MFU), {tokens_per_node_h / 1e9:.2f}B tokens per node-hour. Round 2: {m1["tok_s_gpu"]:,.0f} tokens/s on 1 GPU ({m1["mfu"]:.1%} MFU), {m8["tok_s_gpu"]:,.0f} tokens/s per GPU on 8 GPUs ({m8["mfu"]:.1%} MFU), {m8["tok_s_gpu"] * 8 * 3600 / 1e9:.2f}B tokens per node-hour.</li>
</ul></details>

<details><summary>Reproducibility</summary>
<pre>
cd /data/chandan.singh/misc/ilogs     # venv .venv -> /data20/chandan.singh/venvs/ilogs (uv; torch 2.15, transformers, pyarrow; flash-attn-4 4.0.0b42 optional)
export HF_HOME=/data20/chandan.singh/.cache/huggingface    # HF_TOKEN with access to the gated SWE-chat and PairLogs
.venv/bin/python data/agent_logs/download.py --list        # sources and subsets; then download.py NAME ... (raw/ under /data20/chandan.singh/data/agent_logs)
tar --zstd -xf .../raw/subagent_study/subagent_study_v56_supplement.tar.zst -C .../raw/subagent_study/extracted
.venv/bin/python data/agent_logs/audit_licenses.py                  # license_audit_raw.json (HF tags, card lines, GitHub licences)
.venv/bin/python data/agent_logs/build.py SOURCE ... --procs 96      # sessions/&lt;source&gt;/part-*.parquet (licenses.py drops copyleft / non-commercial sessions)
.venv/bin/python data/agent_logs/licenses.py                         # license_audit.json (Table 3), reads the build log for kept / dropped counts
.venv/bin/python data/agent_logs/audit_traces.py --n 60              # trace_audit.json (tool calls, turns, models per source)
.venv/bin/python data/agent_logs/rank_quality.py                     # quality_rank.json (Table 4)
.venv/bin/python -m ilogs_research.finetune.prepare --procs 80              # minify (minify.py) + tokens/qwen3_min/&lt;source&gt;/part-*.{{bin,docs.npy}}
.venv/bin/python data/agent_logs/eval_overlap.py --procs 64         # data/agent_logs/eval_overlap.json (sessions overlapping report 01 evals)
.venv/bin/python data/agent_logs/profile.py                          # data/agent_logs/stats.json
sbatch slurm_scripts/il02_ft_bench.sbatch                    # round 1: parity check + throughput variants (Table 8); il02_ft_profile.sbatch for Table 10
.venv/bin/python -m ilogs_research.finetune.bench_attn; .venv/bin/python -m ilogs_research.finetune.bench_ce      # kernel micro-benchmarks (1 GPU)
sbatch slurm_scripts/il02_ft_mfu.sbatch                      # round 2: check_model (FA4, FP8 parity) + variants side by side (Tables 8, 9)
CAPS='{{"*": 150000000}}' STEPS=0 sbatch slurm_scripts/il02_ft_pilot.sbatch   # round 2 pilot (catalog of 26 sources, no fineweb_edu; R2_PILOT)
CAPS='{{"*": 150000000, "fineweb_edu": 1124012077}}' STEPS=0 sbatch --job-name=il02-ft-pilot-r3 --time=04:30:00 slurm_scripts/il02_ft_pilot.sbatch   # round 3 pilot (Sec. 4.2, Tables 1, 11); fineweb cap = 0.25 x agent tokens; set PILOT_JOB
srun -p P4 --gres=gpu:1 --time=00:15:00 .venv/bin/python research/compress/ilogs_research/finetune/spec/probe.py    # Sec. 6: per-token statistics, MLP head, structure probes (also probe2.py, probe3.py, probe4.py)
.venv/bin/python research/compress/ilogs_research/finetune/spec/sim.py; ONLY=cal .venv/bin/python research/compress/ilogs_research/finetune/spec/sim.py   # round simulator (Tables 13, 14, 19); cpu_tok.py, bpe_rounds.py, profile_est.py for Sec. 6.3
.venv/bin/python -m ilogs_research.finetune.heldout_eval --build-only --procs 96     # round 5: frozen held-out sets (heldout_sets.json; CPU-only, ~35 min per set group)
MODELS="base=$BASE pilot=$R/pilot_2656665/merged" sbatch slurm_scripts/il02_heldout_eval.sbatch   # Tables 27-29 (one JSON per model in results/heldout/)
.venv/bin/python -m ilogs_research.finetune.heldout_eval --table base pilot ilogs-lm-0.01 ilogs-lm-0.02 ctx14 s2_kv4 s2_kv4_h   # text view and leakage flags
MULTI=1 MODEL=$BASE ROUNDS=12 OUT=$R/prune_scan_base_multi sbatch slurm_scripts/il02_prune_scan.sbatch           # six-domain layer scan from the base
ARGS="--windows 512 1024 2048 --per-type 2 --out data/agent_logs/results/attn_windows.json" sbatch slurm_scripts/il02_attnmass.sbatch   # Table 30
eval "$(.venv/bin/python -m ilogs_research.finetune.mix --tokens 0.8e9 | grep ^SOURCES)"; export SOURCES GENERAL TOKONLY CAP_UNITS CAPS
env KEEP=$R/prune_scan_base_multi/keep_drop10.json TEACHER=$BASE GEN_TEACHER=$BASE KD_ALPHA=0.5 GEN_KD_ALPHA=0.5 TOK_ROOT=qwen3_zip32 CUTS=logu:512:32768 B=3 STEPS=2000 LR=1e-4 \
    ONE_LAYOUT=1 MODEL=$R/base_kv4 OUT=$R/s2_kv4 [WINDOW_GLOBAL=1,6,11,21] sbatch slurm_scripts/il02_heal.sbatch   # A / H; K8: MODEL=$BASE, K2: MODEL=$R/base_kv2
srun -p P4 --gres=gpu:1 .venv/bin/python -m ilogs_research.finetune.draft_accept                 # Table 31
bash slurm_scripts/il02_s2_main.sh; bash slurm_scripts/il02_s2_hybrid.sh   # v9 (s2_main, 15,000 steps) and v10 (s2_main_h, 3,000 hybrid steps from v9)
bash slurm_scripts/il02_s2_k8_l20.sh                                       # 20-layer K8 arm (keep_drop8), 2,000 steps, compares with s2_kv8
sbatch slurm_scripts/il02_data_code_python.sbatch; sbatch slurm_scripts/il02_data_heldout_code2.sbatch   # code_python (training) and heldout_code2 (CPU)
eval "$(.venv/bin/python -m ilogs_research.finetune.mix --tokens 4.76e9 --version v2 | grep -v '^#')"   # mix v2: code share split over code_python + code_permissive
bash slurm_scripts/il02_s2_l20h.sh                                          # v11 = s2_l20h: CPU cache job, then 12,000 steps, merged at 6,000 (Tables 32, 33)
MODELS="s2_l20h=$R/s2_l20h/merged s2_l20h_6000=$R/s2_l20h/merged_step6000" sbatch slurm_scripts/il02_heldout_eval.sbatch   # one JSON per model
MODELS="s2_main_h_s4d8192=$R/s2_main_h/merged" EXTRA="--stride 4 --stride-near 8192" sbatch slurm_scripts/il02_heldout_eval.sbatch   # Table 34 (s 2/4/8, D 4,096/8,192)
MODELS="s2_main_qkhalf=$R/s2_main/merged" EXTRA="--qk-dims 0:32,64:96 --main-only" sbatch slurm_scripts/il02_heldout_eval.sbatch     # Table 35 (dims in the caption)
.venv/bin/python -m ilogs_research.finetune.draft_mlp prep --out $R/e8_mlp; OUT=$R/e8_mlp MINUTES=18 sbatch slurm_scripts/il02_e8_draft_mlp.sbatch   # Table 36
.venv/bin/python -m ilogs_research.finetune.kv_merge --model $R/s2_main_h/merged --out $R/e9_init --kv 2 --layers 1,6,8,13; bash slurm_scripts/il02_e9_gkv2.sh   # Table 37
ILOGS_INTFMT=ref,kc8 ILOGS_INTFMT_EVERY=5 .venv/bin/python -m ilogs_research.finetune.intfmt --main-only --models v9k_ref=$R/s2_main/merged v9k_kc8=$R/s2_main/merged   # Table 38 (1 GPU per job)
bash slurm_scripts/il02_e4_intqat.sh; sbatch slurm_scripts/il02_e4_intfmt.sbatch   # E4 arms, then held-out evals with EXTRA="--qat &lt;spec&gt;" (Table 39)
.venv/bin/python -m ilogs_research.finetune.intv2_tools build --src $R/e4_qat_int/merged --out /data20/chandan.singh/models/ilogs-int-v2-e4; .venv/bin/python -m ilogs_research.finetune.intv2_tools vector --model /data20/chandan.singh/models/ilogs-int-v2-e4/model.safetensors --out data/agent_logs/results/v11/int_v2_test_vector.json --devices cpu cuda   # E5-ref
bash slurm_scripts/il02_v12_intqat.sh                                       # v12 (Sec. 7.8): int-v2 QAT from v11, seed 1, 5,000 steps
.venv/bin/python -m ilogs_research.report_02 --collect                      # this report + reports/index.html
</pre>
<p>Prompt for a coding agent: "In /data/chandan.singh/misc/ilogs, build a fine-tuning corpus of raw AI agent logs for ilogs's coder model.
Search Hugging Face (API keyword, organisation and tag sweeps), GitHub and the web for long multi-turn agent trajectories with tool outputs, especially
logs of agent swarms; prefer real user sessions and permissive licences, skip datasets with training canaries, and stay within 100 GB of downloads.
Download with data/agent_logs/download.py (sources and subsets listed there; metadata in data/agent_logs/catalog.py) to
/data20/chandan.singh/data/agent_logs/raw, convert each session to one document with data/agent_logs/build.py (native files verbatim, rows as JSON
lines, the 48 report 01 benchmark sessions excluded). Keep only text whose licence allows commercial use without copyleft: audit every source's licence
(data/agent_logs/audit_licenses.py) and filter the mixed sources per session by their repository or upstream licence (data/agent_logs/licenses.py).
Check that each source holds agent traces (data/agent_logs/audit_traces.py: tool calls, tool outputs, turns, model names in 60 sampled sessions) and rank
the sources by frontier share + harness tier / 3 (data/agent_logs/rank_quality.py). Minify every JSON line and JSON document losslessly
(data/agent_logs/minify.py: whitespace outside strings only), tokenize with research/compress/ilogs_research/finetune/prepare.py (Qwen3 tokenizer, no special tokens), drop sessions
without tool calls or outputs (except mast, societysim, rh_swarm, termgrade and the general text), and
leave PairLogs (a report 01 benchmark source) out entirely and drop every session that shares any rare 32-token window with a report 01 evaluation file (data/agent_logs/eval_overlap.py: sampled window fingerprints, boilerplate found in more than 20 sessions ignored), and compute per-source statistics after exact deduplication and dropping credential-flagged and overlapping sessions with data/agent_logs/profile.py. Then build a LoRA
fine-tuning pipeline for Qwen3-0.6B-Base (ilogs/finetune): [EOS] + 8,192-token segments packed into 16,512-token rows with per-unit positions and
attention, LoRA on all linears, torch.compile, varlen attention, chunked fused cross-entropy, torchrun DDP; check parity against transformers
(check_model.py) and measure tokens/s and MFU for attention, batch, rank and compile variants (slurm_scripts/il02_ft_bench.sbatch).
Then raise MFU in rounds: profile CUDA time per kernel family (train.py --profile), attack the largest family, time kernels alone (bench_attn.py,
bench_ce.py), check parity, and run all variants of a round side by side on one node (slurm_scripts/il02_ft_mfu.sbatch): FlashAttention 4
as torch custom ops, LoRA adds in addmm epilogues, RoPE tables outside the compiled graph, a flat gradient buffer with one all-reduce and no host
syncs, quack's fused linear cross-entropy; FP8 for the frozen weights, max-autotune and CUDA graphs were tried and rejected. Round 3: search again (14 new permissive sources, data/agent_logs/catalog.py) and add FineWeb-Edu (4 shards of sample/10BT, Wikipedia and mirror URLs dropped in build.py, no boilerplate exemption in eval_overlap.py; catalog.GENERAL) at 20% of training tokens (cap 0.25 x agent-log tokens). Run a pilot: one pass over all agent-log sources capped at 150M tokens each plus FineWeb-Edu (slurm_scripts/il02_ft_pilot.sbatch), compared with the round 2 pilot on agent logs only, evaluating bits per byte on each source's validation split and on the report 01 benchmark files. Start the report with a table of the compression ratio of the base model and the pilot on the key evaluation sets (report 01 agent-log sets and their mean, the mean over validation sources, Loghub, enwik8). Render
reports/02_finetune_qwen_log_compression.html with python -m ilogs_research.report_02 --collect. Finally, with a Claude Fable agent, design the next fine-tune for unzip speed (Sec. 6): measure per-token statistics, the n-gram drafter's accept lengths, small draft heads and unhealed structure changes on the pilot model in short single-GPU jobs (research/compress/ilogs_research/finetune/spec/), simulate rounds under exact acceptance (sim.py), and rank inference speed-ups, speculative methods and bitstream co-design schemes by expected gain per node-hour.
Round 5 (Sec. 7): freeze held-out sets with research/compress/ilogs_research/finetune/heldout_eval.py (agent and system-log sources in no training mix, the report 01 code and MongoDB files, FineWeb-Edu pages
outside every split; drop a candidate sharing a SHA-1 with training, any window with a report 01 file, or 1% of its sampled windows with training; report the 0.1% rule too and flag
a model whose gap to the base moves by more than 1 point between the 0.1% and 5% rules). Score the base, the pilot and the exported models by set, by position to 32K and by segment
length. Heal lm-0.02 on 512-32K units (step 1). Scan layers greedily from the base weights on six domains (prune_scan.py MULTI=1), measure untrained windowing cost
(attn_mass.py --windows), then heal 18-layer students from the base (KD to the base only) with 4 KV heads, with and without windowed layers, and with 8 and 2 KV heads, on the
six-domain mix of research/compress/ilogs_research/finetune/mix.py; use --one-layout and --balance-steps on 8 GPUs. Measure the draft head's accepted length as a decoder steps (draft_accept.py).
Sec. 7.5-7.8: heal v9 (18 layers, 8 KV heads, 15,000 steps, QAT from 75%; il02_s2_main.sh) and v10 (3,000 hybrid steps from v9, base layers 1, 6, 11, 21 global, the rest W 1,024 + 4 sinks;
il02_s2_hybrid.sh). Add the 20-layer K8 arm (il02_s2_k8_l20.sh), permissive Python (il02_data_code_python.sbatch, mix.py --version v2) and a non-Python held-out code set from a
reserved Stack v2 shard (il02_data_heldout_code2.sbatch, heldout_code2), then heal the 20-layer hybrid for 12,000 steps on mix v2 (il02_s2_l20h.sh; v11 = ilogs-lm-0.04h) and score
every model with heldout_eval (gap to the base in bits per byte incl. copies at 8K, and at 32K from the position view; gate against v10: agent 0.1% gap at least 1 point lower, no set
more than 0.3 points higher). Negative results: strided global memory on v10 (heldout_eval --stride, --stride-near), q/k dims cuts on v9 (--qk-dims), an MLP draft head on v10
(il02_e8_draft_mlp.sbatch; gate a >= 1.0 agent and PairLogs, 0.6 enwik8), 2 KV heads in v10's global layers (kv_merge --layers, il02_e9_gkv2.sh, against E4's fp8 arm). Integer co-design
(ilogs-int-v2, data/agent_logs/results/v11_codesign_plan.md): E1 format costs on v9 with research/compress/ilogs_research/finetune/intfmt.py (results/v11/e1_formats.json), E2 integer v9/v10 builds and CUDA/CPU
test vectors (results/v11/int_v9_*, int_v10_*), E4 integer vs fp8 QAT twins from v10 (il02_e4_intqat.sh, heldout_eval --qat) plus the static int-v2 check (il02_e4_intfmt.sbatch,
e4_intfmt.jsonl: [bits per byte incl. copies, bits per token] per set), E5-ref exact int64 reference (ilogs/engine/intv2_ref.py, int_v2_test_vector.json). Launch v12 (il02_v12_intqat.sh).
Add each job's elapsed time from sacct to the cost section (GPU node-hours = elapsed x GPUs / 8; CPU-only jobs as CPU node-hours) and the median tokens/s per GPU from each run's log.jsonl."</p>
</details>
<script>
function openTarget(){{const t=document.getElementById(location.hash.slice(1));if(!t)return;let p=t;while(p){{if(p.tagName==="DETAILS")p.open=true;p=p.parentElement;}}t.scrollIntoView();}}
window.addEventListener("hashchange",openTarget);document.addEventListener("DOMContentLoaded",openTarget);
</script>
</body></html>
""", COLLAPSE_TABLES)



# compact layout: detail tables (and Fig. 1) collapsed under a one-line summary; long design subsections collapsed
PRUNE = AL / "results" / "prune"  # prune_check.py output (check.json); scan and healing runs live in RUNS
PRUNE_SCAN_JOB = 2659827  # relaunch (2659815 was cancelled: its validation set was 54M tokens); output dir keeps the first id
PRUNE_SCAN_DIR = RUNS / "prune_scan_2659815"
HEAL_RUNS = [("heal_drop8_kd", 8, "KD", 2659817), ("heal_drop8_ce", 8, "CE only", 2659818), ("heal_drop14_kd", 14, "KD", 2659819),
             ("heal_iter14_kd", 14, "KD, iterative: 6 more removed from the healed 20-layer model", 2660124),
             ("heal_drop14_kd_long", 14, "KD, 12,000 more steps from the 14-layer run", 2660125),
             ("heal_drop16_kd_big_nowiki_lr3e-5", 16, "KD, full data, lr 3e-5", 2660844),
             ("heal_drop16_kd_big_nowiki_lr1e-4", 16, "KD, full data, lr 1e-4", 2660845),
             ("heal_drop14_kd_big_nowiki_lr1e-4", 14, "KD, full data, lr 1e-4", 2661480)]
# per-token matmul weights of Qwen3-0.6B: 28 decoder layers of 15.73M (q 1024x2048, k and v 1024x1024, o 2048x1024, MLP 3 x 1024x3072) plus the 151,936 x 1,024 LM head
LAYER_W, HEAD_W = 2 * 1024 * 2048 + 2 * 1024 * 1024 + 3 * 1024 * 3072, 151936 * 1024
speedup = lambda left: (28 * LAYER_W + HEAD_W) / (left * LAYER_W + HEAD_W)  # weight-bound decode step, LM head included [E]


def heal_results():
    """Mean agent-log bits per byte (sets of the pilot's last evaluation), FineWeb-Edu and enwik8 at the last evaluation of the pilot and each healing run."""
    pev, _ = _last_eval(RUNS / f"pilot_{PILOT_JOB}" / "train.out")
    keys = sorted(k for k in pev if k.startswith("val_") and k != "val_fineweb_edu")
    f = lambda e: dict(agent=sum(e[k] for k in keys) / len(keys), web=e["val_fineweb_edu"], enwik8=e["bench_enwik8"], step=e["step"])
    out = {"pilot": f(pev)}
    for name, *_ in HEAL_RUNS:
        ev, _ = _last_eval(RUNS / name / "train.out")
        if ev:
            out[name] = f(ev)
    return out


def heal_summary():
    h = heal_results(); p = h["pilot"]
    df = RUNS / f"draft_head_{DRAFT_JOB}" / "results.json"
    d = json.loads(df.read_text())["history"][-1] if df.exists() else None
    if "heal_drop8_kd" not in h or "heal_drop14_kd" not in h:
        return ""
    rel = lambda n: h[n]["agent"] / p["agent"] - 1
    b12 = "heal_drop16_kd_big_nowiki_lr1e-4"
    return (f" Removing whole layers and healing them by distillation from the pilot costs {rel('heal_drop8_kd'):+.1%} bits per byte"
            f" on agent logs for 20 of 28 layers (a step about {speedup(20):.2f}x faster [E]) and {rel('heal_drop14_kd'):+.1%} for 14 layers ({speedup(14):.2f}x [E]),"
            + (f" {rel('heal_drop14_kd_long'):+.1%} after 12,000 more steps" if "heal_drop14_kd_long" in h else "")
            + (f"; 12 layers ({speedup(12):.2f}x [E]) cost {rel(b12):+.1%} after 16,000 steps on the full data" if b12 in h else "")
            + f"; unhealed, the same cuts cost far more (<a href=\"#sec-6-10\">Sec. 6.10</a>)."
            + (f" A general draft head on the 20-layer model predicts the next token {d['valmix']['top1'][0]:.0%} of the time on agent logs and"
               f" {d['fineweb_edu']['top1'][0]:.0%} on FineWeb-Edu (<a href=\"#sec-6-11\">Sec. 6.11</a>)." if d else ""))


def _last_eval(f):
    ev, tr = None, None
    if f.exists():
        for l in open(f, errors="replace"):
            if l.startswith('{"event": "eval"'):
                ev = json.loads(l)
            elif l.startswith('{"event": "train"'):
                tr = json.loads(l)
    return ev, tr


def prune_section():
    """Sec. 6.10: whole-layer pruning healed by full fine-tuning and distillation (round 4)."""
    chk = json.loads((PRUNE / "check.json").read_text())
    rows = [r for r in chk["results"] if r["load"] == "plain"]
    ref = rows[0]
    t23 = "".join(f"<tr><td>{r['dropped']}</td><td>{28 - r['n_dropped']}</td>" + "".join(
        f"<td>{r[k]:.3f}{dd(r[k], ref[k], '{:+.3f}') if r is not ref else ''}</td>" for k in ("agentlogs", "fineweb_edu", "ccbench")) + "</tr>" for r in rows)
    same = all(abs(a[k] - b[k]) < 1e-6 for a, b in zip(rows, [r for r in chk["results"] if r["load"] == "full_ft"]) for k in ("agentlogs", "fineweb_edu", "ccbench"))
    scan_f = PRUNE_SCAN_DIR / "prune_scan.json"
    if scan_f.exists():
        sc = json.loads(scan_f.read_text())
        scan_txt = (f"The greedy scan (job {PRUNE_SCAN_JOB}) dropped layers in the order {', '.join(map(str, sc['order']))}; bits per byte on its held-out mix "
                    f"go from {sc['base_bpb']:.3f} to " + ", ".join(f"{r['bpb']:.3f} ({r['round']} dropped)" for r in sc["rounds"] if r["round"] in (1, 4, 8, 14)) + ".")
    else:
        scan_txt = f"The greedy scan (job {PRUNE_SCAN_JOB}) is queued."
    def first_eval(f):
        for l in open(f, errors="replace"):
            if l.startswith('{"event": "eval"'):
                return json.loads(l)

    pev, _ = _last_eval(RUNS / f"pilot_{PILOT_JOB}" / "train.out")  # unpruned reference, same evaluation sets
    keys = sorted(k for k in pev if k.startswith("val_") and k != "val_fineweb_edu")
    agm = lambda e: sum(e[k] for k in keys) / len(keys)
    cols = lambda e, ref: "".join(f"<td>{x:.3f}{dd(x, y, '{:+.3f}') if ref else ''}</td>" for x, y in
                                  ((agm(e), agm(pev)), (e["val_fineweb_edu"], pev["val_fineweb_edu"]), (e["bench_enwik8"], pev["bench_enwik8"])))
    hr = [f"<tr><td>0</td><td>28</td><td>round 3 pilot</td><td>{PILOT_JOB}</td><td></td><td></td>{cols(pev, False)}<td></td></tr>"]
    for name, k, loss, job in HEAL_RUNS:
        f = RUNS / name / "train.out"
        ev, tr = _last_eval(f)
        if ev is None:
            hr.append(f"<tr><td>{k}</td><td>{28 - k}</td><td>{loss}</td><td>{job}</td><td colspan=6>queued</td></tr>"); continue
        hr.append(f"<tr><td>{k}</td><td>{28 - k}</td><td>{loss}</td><td>{job}</td><td>{ev['step']:,}</td><td>{agm(first_eval(f)):.3f}</td>"
                  f"{cols(ev, True)}<td>{tr['mfu'] if tr else 0:.1%}</td></tr>")
    h = heal_results(); p = h["pilot"]; rel = lambda n, k="agent": h[n][k] / p[k] - 1
    res_txt = ""
    if all(n in h for n in ("heal_drop8_kd", "heal_drop8_ce", "heal_drop14_kd")):
        res_txt = (f"<li><b>Result</b> (<a href=\"#tab-24\">Table 24</a>): healing removes most of the cost. With 20 layers, agent logs cost {rel('heal_drop8_kd'):+.1%} bits per byte"
                   f" (unhealed {agm(first_eval(RUNS / 'heal_drop8_kd' / 'train.out')) / p['agent'] - 1:+.0%}), FineWeb-Edu {rel('heal_drop8_kd', 'web'):+.1%} and enwik8 {rel('heal_drop8_kd', 'enwik8'):+.1%}."
                   f" Distillation beats the plain loss by only {h['heal_drop8_ce']['agent'] - h['heal_drop8_kd']['agent']:.3f} bits per byte."
                   f" With 14 layers the cost is {rel('heal_drop14_kd'):+.1%} on agent logs and {rel('heal_drop14_kd', 'enwik8'):+.1%} on enwik8 after 4,000 steps.")
        if "heal_drop14_kd_long" in h and "heal_iter14_kd" in h:
            ev8 = next(json.loads(l) for l in open(RUNS / "heal_drop14_kd_long" / "train.out", errors="replace")
                       if l.startswith('{"event": "eval"') and json.loads(l)["step"] == 4000)
            one8 = agm(ev8) / p["agent"] - 1
            res_txt += (f" Training longer closes most of that gap: 12,000 more steps bring 14 layers to {rel('heal_drop14_kd_long'):+.1%} on agent logs"
                        f" ({rel('heal_drop14_kd_long', 'web'):+.1%} FineWeb-Edu, {rel('heal_drop14_kd_long', 'enwik8'):+.1%} enwik8), close to 20 layers after 4,000 steps."
                        f" At the same 8,000 steps in total, one cut healed for longer ({one8:+.1%}) beats removing the layers in two stages, 8 then 6 more ({rel('heal_iter14_kd'):+.1%}).")
        res_txt += "</li>"
    if all(n in h for n in ("heal_drop16_kd_big_nowiki_lr3e-5", "heal_drop16_kd_big_nowiki_lr1e-4")):
        a, b = "heal_drop16_kd_big_nowiki_lr3e-5", "heal_drop16_kd_big_nowiki_lr1e-4"
        dv = next(json.loads(l) for l in open(RUNS / b / "train.out", errors="replace") if l.startswith('{"event": "data"'))
        res_txt += (f"<li><b>12 layers</b> (16 removed, order of the greedy scan): 16,000 steps on the full corpus (caps of 150M tokens per agent-log source and"
                    f" 2.9B FineWeb-Edu tokens: {dv['train_tokens'] / 1e9:.1f}B tokens, of which {dv['steps'] * dv['tokens_per_step'] / 1e9:.1f}B are seen, {dv['steps'] / dv['steps_per_pass']:.2f} passes; FineWeb-Edu after the Wikipedia fix of <a href=\"#sec-3-6\">Sec. 3.6</a>)."
                    f" lr 1e-4 reaches {rel(b):+.1%} on agent logs ({rel(b, 'web'):+.1%} FineWeb-Edu, {rel(b, 'enwik8'):+.1%} enwik8) and beats lr 3e-5 ({rel(a):+.1%})."
                    f" Weight reads per decode step, LM head included, drop {speedup(12):.2f}x for 12 layers against {speedup(14):.2f}x for 14 and {speedup(20):.2f}x for 20 [E];"
                    f" the 151,936-token LM head is {HEAD_W / (12 * LAYER_W + HEAD_W):.0%} of the weights left at 12 layers, so pruning the vocabulary is the next step for speed.")
        c = "heal_drop14_kd_big_nowiki_lr1e-4"
        if c in h:
            res_txt += (f" The same recipe with 14 layers reaches {rel(c):+.1%} on agent logs ({rel(c, 'web'):+.1%} FineWeb-Edu, {rel(c, 'enwik8'):+.1%} enwik8):"
                        f" two more layers buy {(h[b]['agent'] - h[c]['agent']) / p['agent']:.1%} of the pilot's bits per byte for {speedup(12) / speedup(14):.2f}x less speed [E].")
        res_txt += "</li>"
    return f"""<h3 id=sec-6-10>6.10 Layer pruning (round 4)</h3>
<p>Goal: a much faster coder by removing whole decoder layers. Each layer costs the same matmul FLOPs and KV reads per token and only the
LM head is shared, so with the LM head counted, a weight-bound decode step is about {speedup(20):.2f}x faster with 20 layers, {speedup(14):.2f}x with 14 and {speedup(12):.2f}x with 12 [E]
(more when attention over long contexts dominates, since KV reads scale with the number of layers). <a href="#sec-6-3-1">Sec. 6.3.1</a> advised against this because
of the unhealed cost; the runs below test whether healing removes it.</p>
<div class=wide><table id=tab-23><caption><b>Table 23.</b> Bits per byte of the round 3 pilot with layers removed and no retraining
({chk['tokens_per_set'] // 1000}K validation tokens per set; job {chk.get('job', '')}) [M]. Removing one late layer costs little; removing the contiguous block 20-26 makes the
model useless, so which layers go matters.</caption>
<thead><tr><th>layers removed</th><th>layers left</th><th>agentlogs</th><th>FineWeb-Edu</th><th>ccbench</th></tr></thead><tbody>{t23}</tbody></table></div>
<ul>
<li><b>Which layers</b>: a greedy scan removes, in each round, the layer whose removal raises bits per byte the least on a held-out mix of all
agent-log sources (150K tokens each) and FineWeb-Edu (1.5M tokens), without retraining (<code>research/compress/ilogs_research/finetune/prune_scan.py</code>, 8 GPUs, 16 rounds). {scan_txt}</li>
<li><b>Healing</b>: full fine-tuning of the pruned model (fp32 master weights, bf16 compute, frozen tied embedding), lr 3e-5, 4,000 steps of
8 x 3 rows (1.6B tokens), with the soft target 0.5 one-hot plus 0.5 teacher softmax from the unpruned pilot (fused chunked loss; "KD") or the
plain next-token loss ("CE only"). The mix is 25M tokens per agent-log source plus 600M FineWeb-Edu tokens, about 40% general text, so
the pruned model, and a draft head trained on its states, stays general.</li>
<li><b>Speed of the healing runs</b>: 68K to 70K tokens/s per H100 at 47% MFU (teacher forward included) on the 1-GPU smoke test, 57 GB per GPU.
Both load paths (bf16 and the fp32 copy used for training) give {"identical" if same else "different"} bits per byte in <a href="#tab-23">Table 23</a>.</li>
{res_txt}
</ul>
<div class=wide><table id=tab-24><caption><b>Table 24.</b> Healing runs (1 node each), bits per byte at the last evaluation against the unpruned round 3 pilot. "agent logs": mean over the
agent-log validation sets; "step 0": the same before healing; enwik8 is the report 01 general-text benchmark.</caption>
<thead><tr><th>layers removed</th><th>layers left</th><th>loss</th><th>job</th><th>step</th><th>agent logs, step 0</th><th>agent logs</th><th>FineWeb-Edu</th><th>enwik8</th><th>MFU</th></tr></thead><tbody>{''.join(hr)}</tbody></table></div>
"""


DRAFT_JOB = 2660204  # general draft head (research/compress/ilogs_research/finetune/draft_head.py) on the 20-layer healed trunk
DRAFT_RUNS = [(2660204, "20 layers"), (2660259, "14 layers, long healing"), ("lm001", "12 layers, ilogs-lm-0.01")]  # same recipe, 7,000 steps each
DRAFT_SETS = [("valmix", "agent logs (8 validation sources)"), ("pairlogs_long2", "PairLogsLong (2 files)"), ("fineweb_edu", "FineWeb-Edu"), ("enwik8_long2", "enwik8 (2 MB)")]


def _dr(job, ds, j):
    h = json.loads((RUNS / f"draft_head_{job}" / "results.json").read_text())["history"][-1][ds]
    return h["accept_len"] if j == "acc" else h["top1"][j]


def draft_section():
    f = RUNS / f"draft_head_{DRAFT_JOB}" / "results.json"
    if not f.exists():
        return ""
    r = json.loads(f.read_text()); h = r["history"][-1]; a = r["args"] if isinstance(r["args"], dict) else {}
    rows = ""
    for job, trunk in DRAFT_RUNS:
        fj = RUNS / f"draft_head_{job}" / "results.json"
        if not fj.exists():
            continue
        hj = json.loads(fj.read_text())["history"][-1]
        rows += "".join(f"<tr><td>{trunk}</td><td>{lab}</td><td>{hj[k]['top1'][0] * 100:.1f}%</td><td>{hj[k]['top1'][3] * 100:.1f}%</td><td>{hj[k]['top1'][7] * 100:.1f}%</td>"
                        f"<td>{hj[k]['accept_len']:.2f}</td><td>{hj[k]['trunk_top1'] * 100:.1f}%</td></tr>" for k, lab in DRAFT_SETS if k in hj)
    first = r["history"][0]
    return f"""<h3 id=sec-6-11>6.11 General draft head (round 4)</h3>
<p>A draft head on the 20-layer healed trunk (<a href="#tab-24">Table 24</a>): probe 4's recurrent MLP with a slim attention memory over earlier positions of the
same 8,192-token unit (<a href="#sec-6-2-4">Sec. 6.2.4</a>), {int(r['head_params']) / 1e6:.1f}M parameters, frozen tied output rows of the 32,768 most frequent tokens plus an escape row,
4 of its 8 memory heads with a recency bias. It is trained on a 7B-token mix with 40% FineWeb-Edu so that it drafts ordinary text too, loss weighted 0.8<sup>j-1</sup> by
depth j = 1..8 (<code>research/compress/ilogs_research/finetune/draft_head.py</code>, job {DRAFT_JOB}, 1 node, 171K tokens/s per H100, 42% MFU).
At step {h['step']:,} its depth-1 top-1 on agent logs is {h['valmix']['top1'][0] * 100:.1f}%, against the 36% to 44% of the attention-free probes and the 60% that
<a href="#tab-15">Table 15</a> asks for 1.3x; on general text it is {(h['valmix']['top1'][0] - h['fineweb_edu']['top1'][0]) * 100:.0f} points lower ({h['fineweb_edu']['top1'][0] * 100:.1f}% on FineWeb-Edu), where the trunk itself is also less sure.</p>
<div class=wide><table id=tab-25><caption><b>Table 25.</b> Draft head accuracy after 7,000 steps (teacher-forced, top-1 against the true token at draft depth 1, 4 and 8),
mean accepted length of an 8-token draft, and the trunk's own next-token top-1 for reference.</caption>
<thead><tr><th>trunk</th><th>evaluation data</th><th>depth 1</th><th>depth 4</th><th>depth 8</th><th>accepted of 8</th><th>trunk top-1</th></tr></thead><tbody>{rows}</tbody></table></div>
<p>The same recipe on the 14-layer trunk (job 2660259, 33 minutes at 275K tokens/s per H100, 40% MFU) loses about 1 point of depth-1 top-1, so the draft head keeps its
accuracy on the faster model. On the 12-layer trunk exported as ilogs-lm-0.01 (job 2661495, 31 minutes) it matches the 20-layer trunk's head
({_dr("lm001", "valmix", 0):.1%} depth-1 top-1 and {_dr("lm001", "valmix", "acc"):.2f} accepted of 8 on agent logs). It is shipped with the model in
/data20/chandan.singh/models/ilogs-lm-0.01/draft/ and runs without the training kernels through <code>research/compress/ilogs_research/finetune/draft_infer.py</code> (plain PyTorch, memory
extended incrementally after each verify, greedy drafts that stop at the escape row), whose predictions agree with the training code on 99.5% of positions.</p>
"""


TOKONLY_STATS = AL / "results" / "tokonly" / "stats.json"  # data/agent_logs/tokonly_stats.py


def tokonly_section():
    """Sec. 3.7: openly licensed logs downloaded and tokenized for tokenizer decisions only (catalog.TOKENIZER_ONLY)."""
    st = json.loads(TOKONLY_STATS.read_text()) if TOKONLY_STATS.exists() else {}
    rows, tot_t, tot_raw, done = "", 0, 0, 0
    for name, (kind, url, lic, agents, taken, note) in C.TOKENIZER_ONLY.items():
        x = st.get(name)
        if x:
            done += 1; tot_t += x["tokens"]; tot_raw += x["raw_bytes"]
            rows += (f'<tr><td><a href="{url}">{name}</a></td><td style="text-align:left">{html.escape(kind)}</td><td style="text-align:left">{html.escape(lic)}</td><td class=num>{x["raw_bytes"] / 1e9:,.1f}</td>'
                     f'<td class=num>{x["sessions"]:,}</td><td class=num>{x["dup_docs"] / max(1, x["docs"]):.0%}</td><td class=num>{x["tokens"] / 1e9:,.2f}</td>'
                     f'<td class=num>{x["bytes"] / max(1, x["tokens"]):.2f}</td><td class=num>{x["ids_used"]:,}</td></tr>')
        else:
            rows += f'<tr><td><a href="{url}">{name}</a></td><td style="text-align:left">{html.escape(kind)}</td><td style="text-align:left">{html.escape(lic)}</td><td colspan=6>being tokenized</td></tr>'
    return f"""<h3 id=sec-3-7>3.7 Logs for tokenizer decisions only</h3>
<p>{len(C.TOKENIZER_ONLY)} more openly licensed log datasets from the candidate list ({done} done so far), smallest first, are downloaded, converted with <code>build.py</code> and tokenized
like the corpus, and live under <code>tokens/qwen3_min_tokonly/</code>. They are not in the pilot's or the healing runs' training mix; from round 5, 13 system-log sources among them
(CC-BY-4.0, MIT and Apache-2.0; <code>heldout_eval.SYSLOG_TRAIN</code>) are a training domain and 9 others are held out for evaluation (<a href="#sec-7">Sec. 7</a>). They are also meant for
decisions on pruning and extending the vocabulary (<a href="#sec-6-3-2">Sec. 6.3.2</a>, <a href="#sec-6-3-3">6.3.3</a>); each source has a token-id frequency count
(<code>counts.npy</code>, after exact deduplication). So far {done} of {len(C.TOKENIZER_ONLY)} are tokenized: {tot_raw / 1e9:,.0f} GB downloaded, {tot_t / 1e9:,.1f}B tokens (<a href="#tab-26">Table 26</a>).
The simulation logs (swarmworld) are mostly numbers and take about 1.2 bytes per token, against 3 to 4 for the coding logs.</p>
<div class="wide scroll"><table id=tab-26><caption><b>Table 26.</b> Tokenizer-only sources: download size (GB), sessions, share of exact duplicate documents, Qwen3 tokens (billions, after
deduplication), bytes per token of the minified text and the number of distinct token ids used (<code>data/agent_logs/tokonly_stats.py</code>).</caption>
<thead><tr><th>source</th><th>kind</th><th>licence</th><th>GB</th><th>sessions</th><th>dup</th><th>tokens (B)</th><th>bytes / token</th><th>ids used</th></tr></thead><tbody>{rows}</tbody></table></div>
"""


HELDOUT = AL / "results" / "heldout"  # research/compress/ilogs_research/finetune/heldout_eval.py output, one JSON per model
HO_MODELS = [("base", "Qwen3-0.6B-Base", "28 layers, 8 KV heads"), ("pilot", "round 3 pilot", "28, LoRA on agent logs"),
             ("ilogs-lm-0.01", "ilogs-lm-0.01", "12, healed from the pilot"), ("ilogs-lm-0.02", "ilogs-lm-0.02", "14, healed from the pilot"),
             ("ctx14", "ctx14 (step 1)", "14, lm-0.02 healed on 512-32K units"),
             ("s2_kv4", "A", "18, 4 KV heads, base cut, base teacher"), ("s2_kv4_h", "H", "A with windowed layers"),
             ("s2_kv8", "K8", "18, 8 KV heads"), ("s2_kv2", "K2", "18, 2 KV heads"), ("s2_kv4_kd09", "A, KD 0.9", "A with KD weight 0.9")]
HO_SETS = [("heldout_agent", "agent traces (1% rule)"), ("heldout_syslog", "system logs"), ("heldout_code", "Python code"),
           ("heldout_json", "MongoDB JSON"), ("fineweb_val", "FineWeb-Edu pages")]
STEP2_JOBS = [  # (job, name, GPUs, what); elapsed from sacct
    (2662924, "il02-ctx-pilot14", 8, "step 1: lm-0.02 healed on 512-32K units"),
    (2662989, "il02-prune-scan-base", 8, "greedy layer scan from the base weights, six domains"),
    (2663024, "il02-attnwin", 1, "untrained windowing cost at W 512 / 1,024 / 2,048"),
    (2663090, "il02-s2-kv4", 8, "A, first job (time limit)"), (2663091, "il02-s2-kv4-h", 8, "H, first job (time limit)"),
    (2663172, "il02-s2-kv4", 8, "A, resumed"), (2663173, "il02-s2-kv4-h", 8, "H, resumed"),
    (2663296, "il02-s2-kv8", 8, "K8"), (2663297, "il02-s2-kv2", 8, "K2"), (2663300, "il02-s2-kv4-kd09", 8, "A with KD 0.9"),
    (2663298, "il02-profile-8gpu", 8, "8-GPU step profile"), (2663304, "il02-profile-8gpu-bal", 8, "8-GPU profile, balanced steps"),
    (2663109, "il02-draftacc", 1, "draft head accepted length")]


def _sacct_min(job):
    try:
        out = subprocess.run(["sacct", "-j", str(job), "-X", "-n", "-P", "-o", "ElapsedRaw"], capture_output=True, text=True, timeout=30).stdout.split()
        return int(out[0]) / 60 if out else None
    except Exception:
        return None


def _ho(name):
    f = HELDOUT / f"{name}.json"
    return json.loads(f.read_text()) if f.exists() else None


def _pct(x, ref, is_ref=False):
    return f'{x:.4f}' if is_ref else f'{x:.4f}{dd(x / ref - 1, 0, "{:+.1%}")}'


def step2_section():
    """Sec. 7: held-out evaluation (frozen sets), the long-context fix and the step 2 recipe for ilogs-lm-0.03."""
    R = {n: _ho(n) for n, _, _ in HO_MODELS}
    if not R["base"]:
        return ""
    B = R["base"]
    have = [(n, lab, what) for n, lab, what in HO_MODELS if R[n]]
    sets = json.loads((AL / "results" / "heldout_sets.json").read_text())
    sens = lambda n, t: R[n]["sensitivity_heldout_agent"][t]["bpb_copies"]
    s01 = B["sensitivity_heldout_agent"]["0.001"]
    # Table 27: main view, bits per byte incl. copies at S 8192, gap to base
    head = "".join(f"<th>{lab}</th>" for n, lab, _ in have)
    rows = f"<tr><td>agent traces (0.1% rule, gate)</td>" + "".join(f"<td class=num>{_pct(sens(n, '0.001'), sens('base', '0.001'), n == 'base')}</td>" for n, _, _ in have) + "</tr>"
    for s, lab in HO_SETS:
        rows += f"<tr><td>{lab}</td>" + "".join(f"<td class=num>{_pct(R[n]['sets'][s]['bpb_copies'], B['sets'][s]['bpb_copies'], n == 'base')}</td>" for n, _, _ in have) + "</tr>"
    for s, lab in (("zbench_pairlogs_long", "PairLogsLong (secondary, in training)"), ("zbench_enwik8", "enwik8 (secondary)")):
        if all(s in R[n].get("secondary", {}) for n, _, _ in have):
            rows += f"<tr><td class=sub>{lab}</td>" + "".join(f"<td class=num>{_pct(R[n]['secondary'][s]['bpb_copies'], B['secondary'][s]['bpb_copies'], n == 'base')}</td>" for n, _, _ in have) + "</tr>"
    flag = ""
    for n, lab, _ in have:
        if n != "base":
            g1, g5 = sens(n, "0.001") / sens("base", "0.001") - 1, sens(n, "0.05") / sens("base", "0.05") - 1
            flag += f"<td class=num>{g1:+.1%} / {g5:+.1%}{' FLAG' if abs(g5 - g1) > 0.01 else ''}</td>"
        else:
            flag += "<td></td>"
    rows += f"<tr><td class=sub>leakage check: gap at the 0.1% / 5% rule</td>{flag}</tr>"
    models_txt = "".join(f"<li><b>{lab}</b>: {what}</li>" for n, lab, what in have)
    # Table 28: bits per token by position, S 32768, for base, lm-0.02, ctx14, A, H
    pos_models = [n for n in ("base", "ilogs-lm-0.02", "ctx14", "s2_kv4", "s2_kv4_h") if R[n]]
    bk = list(B["sets"]["heldout_agent"]["by_position"]["buckets"])
    show_b = [b for b in bk if B["sets"]["heldout_agent"]["by_position"]["buckets"][b]["tokens"]]
    prow = ""
    for s, lab in HO_SETS[:4]:
        for n in pos_models:
            bb = R[n]["sets"][s]["by_position"]["buckets"]; b0 = B["sets"][s]["by_position"]["buckets"]
            cells = "".join(f"<td class=num>{bb[b]['bits_per_token']:.3f}{dd(bb[b]['bits_per_token'] / b0[b]['bits_per_token'] - 1, 0, '{:+.0%}') if n != 'base' else ''}</td>" for b in show_b)
            lab_n = dict((m, l) for m, l, _ in HO_MODELS)[n]
            prow += f"<tr><td>{lab if n == pos_models[0] else ''}</td><td>{lab_n}</td>{cells}</tr>"
    # Table 29: segment length (H at 32K against A at 8K)
    seg_models = [n for n in ("base", "s2_kv4", "s2_kv4_h") if R[n] and "by_segment" in R[n]["sets"]["heldout_agent"]]
    srow = ""
    for s, lab in HO_SETS:
        srow += f"<tr><td>{lab}</td>" + "".join(f"<td class=num>{R[n]['sets'][s]['by_segment'][S]:.4f}</td>" for n in seg_models for S in ("8192", "32768")) + "</tr>"
    # windowing sweep (untrained)
    W = json.loads((AL / "results" / "attn_windows.json").read_text())
    wd = W["overall"]["delta_all"]
    wrow = "".join(f"<tr><td>{g.replace('g', '{').replace('_', ', ')}}}</td>" + "".join(f"<td class=num>{wd[f'W{w}_{g}']:.3f}</td>" for w in (512, 1024, 2048)) + "</tr>"
                   for g in ("g1_11_16_21", "g1_6_11_16_21_24"))
    # draft head accepted length
    DA = json.loads((AL / "results" / "draft_accept_lm002.json").read_text())
    darow = "".join(f"<tr><td>{lab}</td>" + "".join(f"<td class=num>{DA['sets'][k][m][str(D)]:.2f}</td>" for m in ("every_start", "stepping") for D in (3, 7)) + "</tr>"
                    for k, lab in (("pairlogs_long2", "PairLogsLong (2 files of the head's eval)"), ("heldout_agent_0.1", "held-out agent traces (0.1% rule)"), ("enwik8_long2", "enwik8")))
    # cost
    jobs = [(j, n, g, w, _sacct_min(j)) for j, n, g, w in STEP2_JOBS]
    nh = sum(m * g / 8 / 60 for _, _, g, _, m in jobs if m)
    cost = "".join(f"{j} {n} ({m:.0f} min, {g} GPU{'s' if g > 1 else ''}: {w}); " for j, n, g, w, m in jobs if m)
    A, H = R["s2_kv4"], R["s2_kv4_h"]
    a01 = sens("s2_kv4", "0.001") / sens("base", "0.001") - 1 if A else 0
    txt = f"""<h2 id=sec-7>7. Generalization first: held-out evaluation and the step 2 recipe (round 5)</h2>
<p>On text that no model trained on, the unmodified base model is best or tied on every set (<a href="#tab-27">Table 27</a>). The round 3 pilot's gain on
agent logs was memorization: it is {sens('pilot', '0.001') / sens('base', '0.001') - 1:+.1%} against the base on the cleanest held-out agent traces, and every
model fine-tuned on agent logs looks better as more documents that overlap its training data are admitted. The goal of the next model (ilogs-lm-0.03, directed by the
ilogs-main session) is therefore base quality at fewer layers and fewer KV heads, kept through 32K tokens, with the base as the only teacher.
{f"After 2,000 steps the 18-layer, 4-KV-head student (A) is {a01:+.1%} on that gate set and the windowed hybrid (H) costs 0.2% to 1.7% more; neither breaks past 8K." if A else ""}</p>
<ul>
<li><b>Held-out sets</b> (<code>research/compress/ilogs_research/finetune/heldout_eval.py</code>, frozen in <code>data/agent_logs/results/heldout_sets.json</code>, sha {B['sets_sha1']}):
{sets['sets']['heldout_agent']['docs'].__len__()} agent traces from {len(sets['sets']['heldout_agent']['sources'])} sources and {len(sets['sets']['heldout_syslog']['docs'])} system-log documents from {len(sets['sets']['heldout_syslog']['sources'])} sources, none of whose
sources is in any training mix; 4 Python files and 20 MongoDB sample collections (report 01 evaluation files); {len(sets['sets']['fineweb_val']['docs']):,} FineWeb-Edu pages outside every training split.
A candidate document is dropped if it shares a SHA-1 with training, any 32-token window with a report 01 evaluation file, or at least 1% of its sampled windows (and at least 2) with training.
The gate metric is the stricter 0.1% rule ({s01['docs']} agent docs from {s01['sources']} sources); a model whose gap to the base moves by more than 1 point between the 0.1% and 5% rules is flagged for leakage.</li>
<li><b>Metric</b>: bits per minified byte including the coder's copy bytes (hoist, dedup), 8,192-token segments, as the coder codes them. Lower is better; diffs are the change against the base.</li>
<li><b>Models</b>: <ul>{models_txt}</ul></li>
</ul>
<div class=wide><table id=tab-27><caption><b>Table 27.</b> Held-out bits per byte (8,192-token segments, copies included) and the relative change against the base in parentheses
(positive = more bits than the base, worse). Last row: gap to the base on held-out agent traces at the 0.1% and 5% overlap rules; FLAG marks a gap that moves by more than 1 point.</caption>
<thead><tr><th>held-out set</th>{head}</tr></thead><tbody>{rows}</tbody></table></div>

<h3 id=sec-7-1>7.1 Long context</h3>
<p>The models healed on 8,192-token units break past 8K: lm-0.02 reaches 4.6 bits per token on agent traces at 16K to 32K against 2.0 for the base. Training on units of
512 to 32,768 tokens (log-uniform) fixes it in 2,000 steps (ctx14, job 2662924, 0.9 node-hours): its bits keep falling to 32K like the base's, but its gap from pruning stays
(<a href="#tab-28">Table 28</a>). All step 2 runs train on 512 to 32K units.</p>
<div class="wide scroll"><table id=tab-28><caption><b>Table 28.</b> Bits per token by position in 32,768-token segments; change against the base in parentheses (positive = worse).</caption>
<thead><tr><th>set</th><th>model</th>{''.join(f'<th>{b}</th>' for b in show_b)}</tr></thead><tbody>{prow}</tbody></table></div>

<h3 id=sec-7-2>7.2 The step 2 recipe</h3>
<ul>
<li><b>Cut</b>: a greedy layer scan from the base weights (job 2662989, 0.67 node-hours) on 1M validation tokens in each of six domains (agent logs, system logs, code,
JSON / YAML / XML / CSV, multilingual FineWeb-2, prose), scored as the mean over domains of bits relative to the unpruned base. The 18 kept layers are
0-6, 10, 11, 17-22, 24, 26 and 27; system logs (2.1x) and structured data (2.4x) suffer most before healing. The earlier cut from the pilot's weights on agent-log loss differs in one layer.</li>
<li><b>KV heads</b>: 4 (merged from 8 by <code>kv_merge.py</code>, mean init); the engine's attention reads per token scale with the KV heads. K8 and K2 bracket it.</li>
<li><b>Windowed layers (H)</b>: all layers except base layers 1, 6, 11 and 21 see the last 1,024 positions plus positions 0-3 (a query at p sees k if k &le; p and (k &ge; p &minus; 1023 or k &lt; 4)),
the same rule as the coder's engine, tested against a dense mask (<code>tests/test_window_mask.py</code>). The global layers have the highest single-layer windowing cost in the cut.
Untrained, a 512 window costs 1.66x the nats of a 1,024 window (<a href="#tab-30">Table 30</a>), so W stays 1,024.</li>
<li><b>Data</b>: 35% agent logs (hoisted and deduplicated as the coder codes them), 20% FineWeb-Edu, 15% permissive code from Common Pile's Stack v2 subset, 10% JSON / YAML / XML / CSV,
10% system logs (13 sources moved from the tokenizer-only set; CC-BY-4.0, MIT and Apache-2.0), 10% multilingual FineWeb-2; held-out sources and the report 01 evaluation files are filtered out.</li>
<li><b>Training</b>: full fine-tuning, KD 0.5 to the base (the only teacher), 2,000 steps (0.8B tokens) per arm, lr 1e-4, 8 GPUs. The main heal adds QAT in its last 25%
(K and V cast to e4m3 as the engine stores them, int8 weights with one scale per row).</li>
</ul>
<div class=wide><table id=tab-29><caption><b>Table 29.</b> Bits per byte by segment length on the same 512 KB per document: does a windowed model at 32K beat the plain model at 8K?</caption>
<thead><tr><th>held-out set</th>{''.join(f'<th>{dict((m, l) for m, l, _ in HO_MODELS)[n]} 8K</th><th>{dict((m, l) for m, l, _ in HO_MODELS)[n]} 32K</th>' for n in seg_models)}</tr></thead><tbody>{srow}</tbody></table></div>
<div class=wide><table id=tab-30><caption><b>Table 30.</b> NLL increase (nats per token, mean over 5 types, 2 inputs each, 32K context) of the untrained base when every layer outside the global set is windowed
(<code>research/compress/ilogs_research/finetune/attn_mass.py --windows</code>, job 2663024).</caption>
<thead><tr><th>global layers</th><th>W 512</th><th>W 1,024</th><th>W 2,048</th></tr></thead><tbody>{wrow}</tbody></table></div>

<h3 id=sec-7-3>7.3 Training speed on 8 GPUs</h3>
<p>The first 8-GPU runs were 4x slower than 1-GPU smokes. Two causes, both fixed: torch.compile built one graph per batch layout, one rank at a time while the others waited
(fixed by <code>--one-layout</code>, one fixed packed layout, and a warm-up), and each step waited for the rank with the most attention work, since a 32K unit has 50x the causal pairs of a row of
512-token units (fixed by <code>--balance-steps 64</code>, which groups micro-batches of similar cost into the same step within each 64-step window). Non-windowed runs went from
44K to 66K tokens/s per H100; loading the corpus is cached (15 to 1.5 minutes).</p>

<h3 id=sec-7-4>7.4 The draft head's accepted length</h3>
<p>The accepted lengths of <a href="#tab-25">Table 25</a> average a chain started at every position. A decoder starts a chain only after each verify, right after a miss,
so easy runs count once. Walking the text as a decoder does, lm-0.02's head accepts 35% to 40% fewer drafts, and the coder's engine agrees within 10% to 14%
(<a href="#tab-31">Table 31</a>; <code>research/compress/ilogs_research/finetune/draft_accept.py</code>). On held-out agent traces it accepts 25% to 30% fewer than on PairLogsLong, a training-like source.
With about 1.2 accepted drafts per step on held-out text, drafting does not pay on H100, so no draft head is planned for lm-0.03.</p>
<div class=wide><table id=tab-31><caption><b>Table 31.</b> Accepted drafts of lm-0.02's draft head, 24 segments of 8,192 tokens per set, at 3 and 7 drafts.</caption>
<thead><tr><th>text</th><th>every start, 3</th><th>every start, 7</th><th>decoder steps, 3</th><th>decoder steps, 7</th></tr></thead><tbody>{darow}</tbody></table></div>
"""
    return txt, cost, nh


# Sec. 7.5-7.8: results of the night of 2026-12-07/08 (v9, v10, the 20-layer arm, v11, negative results, integer co-design, v12).
# Every number comes from the result JSONs below (held-out: research/compress/ilogs_research/finetune/heldout_eval.py; v11/: the co-design plan's E1-E5).
V11 = AL / "results" / "v11"
NIGHT_MODELS = [("base", "base", "Qwen3-0.6B-Base, 28 layers, 8 KV heads"),
                ("s2_main", "v9", "ilogs-lm-0.03 (s2_main): 18 layers, 8 KV heads, 15,000 steps on the six-domain mix, QAT from 75%"),
                ("s2_main_h", "v10", "ilogs-lm-0.03h (s2_main_h): v9 plus 3,000 hybrid steps; base layers 1, 6, 11 and 21 global, the others W 1,024 + 4 sinks"),
                ("s2_kv8", "K8, 18 layers", "the 2,000-step K8 arm of <a href=\"#tab-27\">Table 27</a> (0.8B tokens, mix v1)"),
                ("s2_kv8_l20", "K8, 20 layers", "the same run with 20 layers (keep_drop8 of the base-weight scan)"),
                ("s2_l20h_6000", "v11 at 6,000", "the 20-layer hybrid at its midpoint"),
                ("s2_l20h", "v11", "ilogs-lm-0.04h (s2_l20h), released as ilogs-gpu-v11: 20-layer hybrid healed from K8 20 layers, 12,000 steps on mix v2, QAT from 75%")]
NIGHT_ROWS = [("gate", "agent traces (0.1% rule, gate)"), ("heldout_agent", "agent traces (1% rule)"), ("heldout_syslog", "system logs"),
              ("heldout_code", "Python code"), ("heldout_code2", "non-Python code"), ("heldout_json", "MongoDB JSON"), ("fineweb_val", "FineWeb-Edu pages"),
              ("zbench_pairlogs_long", "PairLogsLong (secondary, in training)"), ("zbench_enwik8", "enwik8 (secondary)")]
STRIDE_VARIANTS = [("s2_main_h_s2", "s 2"), ("s2_main_h_s4", "s 4"), ("s2_main_h_s8", "s 8"), ("s2_main_h_s4d4096", "s 4, D 4,096"), ("s2_main_h_s4d8192", "s 4, D 8,192")]
QK_VARIANTS = [("s2_main_qkhalf", "high half"), ("s2_main_qk3q", "high 3/4"), ("s2_main_qklohalf", "low half"), ("s2_main_qklo3q", "low 3/4"), ("s2_main_qkall", "all (parity)")]
E1_LABELS = [("k8", "K int8, one step per layer"), ("q8", "q int8, one step per layer"), ("kc8", "K / c int8 (c: k-norm gain of the RoPE pair)"),
             ("qc8", "q x c int8, one step per layer"), ("kc8qc16", "K / c int8 and q x c int16 (two int8 halves)"), ("kc8qr8", "K / c int8 and q x c int8, one step per row"),
             ("v8", "V int8, one step per layer and channel"), ("p7", "P 7 bits"), ("p12", "P 12 bits (table)"), ("ppoly", "P integer cubic (12 bits)"),
             ("x8", "RMSNorm outputs int8, one scale per row"), ("a8", "o input int8, one scale per row"), ("d8", "down input int8, one scale per row"),
             ("kc8qc16v8ppolyx8a8d8", "all of int-v2 (K / c, q x c int16, V, cubic P, GEMM inputs)"), ("kc8qr8v8ppolyx8a8d8", "the same with q x c int8 per row")]
def _v12_result():
    """Sec. 7.8 result sentence from the v12 static-scale gate (data/agent_logs/results/v11/v12_gate.json) and the QAT-simulator eval."""
    import json as _j
    g = _j.load(open(ROOT / "data/agent_logs/results/v11/v12_gate.json")) if (ROOT / "data/agent_logs/results/v11/v12_gate.json").exists() else None
    if not g:
        return ""
    full = [x for r in g["rows"] for x in (r["full_8k_pct"], r["full_32k_pct"])]
    ref = [x for r in g["rows"] for x in (r["ref_8k_pct"], r["ref_32k_pct"])]
    return (f"Result: with the full int-v2 formats and static scales, v12 is between {min(full):+.2f}% and {max(full):+.2f}% in bits per token "
            f"against float v11 on all {len(g['rows'])} held-out sets at 8K and 32K (gate: at most +0.5%; {'passed' if g['passed'] else 'failed'}). "
            f"Float v12 is {min(ref):+.2f}% to {max(ref):+.2f}% against v11, so the 5,000 QAT steps also improved the unquantized model. "
            "Its exact int64 build (ilogs-int-v2-l20h) runs on the integer CUDA engine and on a MacBook CPU with identical results, and was released as ilogs-gpu-v12.")


V12_RESULT = _v12_result()
NIGHT_START_ET = "2026-12-07T22:00:00"  # Fable's E1 / E2 jobs (il02-v11-e1*, il02-v11-e2*) are found by name from here on
# (job, label, GPUs per job (0 = CPU only), group); elapsed from sacct. A 1-GPU job counts as 1/8 node.
NIGHT_JOBS = [
    (2663452, "il02-s2-main", 8, "v9 and v10"), (2663695, "il02-s2-main-h", 8, "v9 and v10"),
    (2663579, "held-out eval, v9 at 5,000", 1, "v9 and v10"), (2663855, "held-out eval, v9 at 10,000", 1, "v9 and v10"),
    (2663995, "held-out eval, v9", 1, "v9 and v10"), (2664038, "held-out eval, v10, cancelled", 1, "v9 and v10"), (2664115, "held-out eval, v10", 1, "v9 and v10"),
    (2663700, "il02-s2-kv8-l20", 8, "20-layer arm and v11"), (2664572, "il02-s2-l20h", 8, "20-layer arm and v11"),
    (2664359, "held-out eval, K8 20 layers", 1, "20-layer arm and v11"), (2665031, "held-out eval, v11 at 6,000", 1, "20-layer arm and v11"),
    (2665130, "held-out eval, v11", 1, "20-layer arm and v11"), (2665038, "held-out eval, non-Python code of base, v9, v10", 1, "20-layer arm and v11"),
    (2664116, "stride s 2", 1, "stride and q/k"), (2664117, "stride s 4", 1, "stride and q/k"), (2664118, "stride s 8", 1, "stride and q/k"),
    (2664308, "stride s 4, D 4,096", 1, "stride and q/k"), (2664309, "stride s 4, D 8,192", 1, "stride and q/k"),
    (2663934, "stride s 2, cancelled", 1, "stride and q/k"), (2663935, "stride s 4, cancelled", 1, "stride and q/k"), (2663936, "stride s 8, cancelled", 1, "stride and q/k"),
    (2663932, "q/k high half", 1, "stride and q/k"), (2663933, "q/k high 3/4", 1, "stride and q/k"), (2664003, "q/k low half", 1, "stride and q/k"),
    (2664004, "q/k low 3/4", 1, "stride and q/k"), (2664014, "q/k all", 1, "stride and q/k"),
    (2664887, "il02-v11-e4-int", 8, "E4"), (2664888, "il02-v11-e4-fp8", 8, "E4"), (2665000, "held-out eval, E4 fp8", 1, "E4"),
    (2665002, "held-out eval, E4 int", 1, "E4"), (2665003, "il02-v11-e4-intfmt", 1, "E4"),
    (2665040, "il02-v11-e5ref", 1, "E5-ref"),
    (2665036, "il02-v11-e9", 8, "E9"), (2665037, "il02-v11-e9-heldout", 1, "E9"),
    (2664551, "il02-e8-smoke", 1, "E8"), (2664591, "il02-e8-draft-mlp", 1, "E8"),
    (2664571, "il02-s2-l20h-cache", 0, "data (CPU)"), (2664024, "il02-data-code-python", 0, "data (CPU)"),
    (2664039, "il02-data-heldout-code2, time limit", 0, "data (CPU)"), (2664946, "il02-data-heldout-code2", 0, "data (CPU)")]
NIGHT_TRAIN = {2663452: "s2_main", 2663695: "s2_main_h", 2663700: "s2_kv8_l20", 2664572: "s2_l20h", 2664887: "e4_qat_int", 2664888: "e4_qat_fp8", 2665036: "e9_gkv2"}


def _sacct_by_name(prefixes, start_et):
    """(job, name, elapsed minutes) of my jobs whose name starts with one of prefixes, started after start_et (ET)."""
    try:
        out = subprocess.run(["sacct", "-u", os.environ.get("USER", "chandan.singh"), "-S", start_et, "-X", "-n", "-P", "-o", "JobID,JobName,ElapsedRaw"],
                             capture_output=True, text=True, timeout=60, env={**os.environ, "TZ": "America/New_York"}).stdout
    except Exception:
        return []
    rows = [l.split("|") for l in out.split("\n") if l.count("|") == 2]
    return [(int(j), n, int(e) / 60) for j, n, e in rows if j.isdigit() and any(n.startswith(p) for p in prefixes)]


def _tok_s_gpu(run):
    """Median tokens/s per GPU over the logged training steps (first 256 steps skipped: compilation)."""
    f = RUNS / run / "log.jsonl"
    if not f.exists():
        return None
    v = sorted(r["tok_s_gpu"] for r in map(json.loads, f.read_text().splitlines()) if r.get("event") == "train" and r.get("step", 0) > 256 and "tok_s_gpu" in r)
    return v[len(v) // 2] if v else None


def _hv(n, key, view):
    """Bits per byte incl. copies of model n on one row: view '8k' = main view (8,192-token segments), '32k' = by_position (32,768)."""
    d = _ho(n)
    if key == "heldout_code2" and (not d or key not in d["sets"]):
        d = _ho(n + "_code2")  # base_code2, s2_main_code2, s2_main_h_code2: the same models scored with heldout_code2
    if not d:
        return None
    if key == "gate":
        return d.get("sensitivity_heldout_agent", {}).get("0.001", {}).get("bpb_copies") if view == "8k" else None
    s = d["sets"].get(key) or d.get("secondary", {}).get(key)
    if not s:
        return None
    return s["bpb_copies"] if view == "8k" else s.get("by_position", {}).get("bpb_copies")


def _gap(n, key, view, ref="base"):
    x, r = _hv(n, key, view), _hv(ref, key, view)
    return 100 * (x / r - 1) if x is not None and r else None


def _relc(p, fmt="{:+.1f}%"):
    """A relative change in percent as a coloured span (positive = more bits, worse; same classes as dd)."""
    if p is None:
        return ""
    return f'<span class="dd {"pos" if p > 0 else "neg" if p < 0 else ""}">({fmt.format(p)})</span>'


def night_section():
    """Sec. 7.5-7.8. Returns (html, cost html, GPU node-hours, CPU node-hours, summary sentence)."""
    if not _ho("s2_l20h") or not _ho("s2_main"):
        return "", "", 0.0, 0.0, ""
    lab = {n: l for n, l, _ in NIGHT_MODELS}
    have = [n for n, _, _ in NIGHT_MODELS if _ho(n)]

    def table(view):
        rows = ""
        for key, rl in NIGHT_ROWS:
            if all(_hv(n, key, view) is None for n in have):
                continue
            cells = ""
            for n in have:
                x, r = _hv(n, key, view), _hv("base", key, view)
                cells += f"<td class=num>{'' if x is None else _pct(x, r, n == 'base')}</td>"
            rows += f"<tr><td{' class=sub' if key.startswith('zbench') else ''}>{rl}</td>{cells}</tr>"
        return f"<thead><tr><th>held-out set</th>{''.join(f'<th>{lab[n]}</th>' for n in have)}</tr></thead><tbody>{rows}</tbody>"

    # gate of v11 against v10 (ilogs-main): agent 0.1% gap at least 1 point lower, no set more than 0.3 points higher
    keys8 = [k for k, _ in NIGHT_ROWS if k != "gate" and _gap("s2_l20h", k, "8k") is not None and _gap("s2_main_h", k, "8k") is not None]
    d_gate = _gap("s2_l20h", "gate", "8k") - _gap("s2_main_h", "gate", "8k")
    d_sets = {k: _gap("s2_l20h", k, "8k") - _gap("s2_main_h", k, "8k") for k in keys8}
    d32 = {k: _gap("s2_l20h", k, "32k") - _gap("s2_main_h", k, "32k") for k in keys8 if _gap("s2_main_h", k, "32k") is not None and _gap("s2_l20h", k, "32k") is not None}
    passed = d_gate <= -1 and max(d_sets.values()) <= 0.3
    rel = {k: 100 * (_hv("s2_l20h", k, "8k") / _hv("s2_main_h", k, "8k") - 1) for k in keys8}  # v11 vs v10, relative bits
    rel9 = {k: 100 * (_hv("s2_l20h", k, "8k") / _hv("s2_main", k, "8k") - 1) for k in keys8}
    main_keys = [k for k in keys8 if not k.startswith("zbench")]
    g = lambda n, k, v="8k": _gap(n, k, v)  # noqa: E731
    c2 = json.loads((AL / "results" / "heldout_code2.json").read_text())

    # stride (untrained, on v10) and q/k cuts (untrained, on v9)
    skeys = [k for k, _ in NIGHT_ROWS if k != "gate" and _hv("s2_main_h_s2", k, "8k") is not None]
    srows = ""
    for k in skeys:
        rl = dict(NIGHT_ROWS)[k]
        srows += f"<tr><td>{rl}</td><td class=num>{_hv('s2_main_h', k, '8k'):.4f}</td><td class=num>{_hv('s2_main_h', k, '32k'):.4f}</td>" + "".join(
            f"<td class=num>{_relc(_gap(n, k, '8k', 's2_main_h'))}</td><td class=num>{_relc(_gap(n, k, '32k', 's2_main_h'))}</td>" for n, _ in STRIDE_VARIANTS if _ho(n)) + "</tr>"
    s_hi = {n: max(_gap(n, k, "32k", "s2_main_h") for k in ("heldout_agent", "heldout_syslog")) for n, _ in STRIDE_VARIANTS if _ho(n)}
    qkeys = [k for k, _ in NIGHT_ROWS if k != "gate" and _hv("s2_main_qkhalf", k, "8k") is not None]
    qrows = "".join(f"<tr><td>{dict(NIGHT_ROWS)[k]}</td><td class=num>{_hv('s2_main', k, '8k'):.4f}</td>" + "".join(
        f"<td class=num>{_relc(_gap(n, k, '8k', 's2_main'))}</td>" for n, _ in QK_VARIANTS if _ho(n)) + "</tr>" for k in qkeys)
    qk_min = min(_gap(n, k, "8k", "s2_main") for n, _ in QK_VARIANTS[:4] for k in qkeys)
    qk_par = max(abs(_gap("s2_main_qkall", k, "8k", "s2_main")) for k in qkeys)
    qdims = {n: _ho(n)["qk_dims"] for n, _ in QK_VARIANTS}

    # E8: MLP draft head on v10
    E8 = json.loads((AL / "results" / "draft_mlp_v10.json").read_text())
    e8lab = [("heldout_agent_0.1", "held-out agent traces (0.1% rule)"), ("pairlogs_long2", "PairLogsLong (2 files)"), ("enwik8_long2", "enwik8")]
    e8rows = "".join(f"<tr><td>{l}</td>" + "".join(f"<td class=num>{E8['sets'][k]['stepping'][D]:.2f}</td>" for D in ("1", "2", "3"))
                     + f"<td class=num>{E8['sets'][k]['ngram_stepping']['3']:.2f}</td><td class=num>{E8['best_stepping'][k]:.2f} {dd(E8['best_stepping'][k], E8['sets'][k]['ngram_stepping']['3'], '{:+.2f}')}</td>"
                     + f"<td class=num>{E8['sets'][k]['old_head_stepping_lm002']['3']:.2f}</td></tr>" for k, l in e8lab)

    # E9: 2 KV heads in v10's global layers, against the fp8 QAT control (E4's fp8 arm)
    e9keys = [k for k, _ in NIGHT_ROWS if _hv("e9_gkv2", k, "8k") is not None and _hv("e4_qat_fp8", k, "8k") is not None]
    e9rows = "".join(f"<tr><td>{dict(NIGHT_ROWS)[k]}</td><td class=num>{_hv('e4_qat_fp8', k, '8k'):.4f}</td><td class=num>{_pct(_hv('e9_gkv2', k, '8k'), _hv('e4_qat_fp8', k, '8k'))}</td>"
                     + (f"<td class=num>{_hv('e4_qat_fp8', k, '32k'):.4f}</td><td class=num>{_pct(_hv('e9_gkv2', k, '32k'), _hv('e4_qat_fp8', k, '32k'))}</td>" if _hv('e9_gkv2', k, '32k') else "<td></td><td></td>")
                     + "</tr>" for k in e9keys)
    e9g = _gap("e9_gkv2", "gate", "8k", "e4_qat_fp8")
    e9p = _gap("e9_gkv2", "zbench_pairlogs_long", "32k", "e4_qat_fp8")
    e9kv = _ho("e9_gkv2")["kv_heads_per_layer"]

    # E1: untrained format costs on v9 (every 5th held-out row; % bits per token against the job's own fp32 reference)
    E1 = {r["variant"]: r for r in json.loads((V11 / "e1_formats.json").read_text())["rows"]}
    e1sets = [k for k, _ in HO_SETS]
    e1rows = "".join(f"<tr><td>{l}</td>" + "".join(f"<td class=num>{_relc(E1[v]['pct'][s], '{:+.2f}%')}</td>" for s in e1sets) + "</tr>" for v, l in E1_LABELS if v in E1)
    e1all = E1["kc8qc16v8ppolyx8a8d8"]["pct"]

    # E2 (integer v9 / v10 builds), E4 (integer vs fp8 QAT, trained), static int-v2 check, E5-ref build
    I9, I10, I2 = (json.loads((V11 / f).read_text()) for f in ("int_v9_heldout_subset.json", "int_v10_heldout_subset.json", "int_v2_heldout_subset.json"))
    TV9, TV10, TV2 = (json.loads((V11 / f).read_text()) for f in ("int_v9_test_vector.json", "int_v10_test_vector.json", "int_v2_test_vector.json"))
    # e4_intfmt.jsonl: per set [bits per byte incl. copies, bits per token] (checked against heldout/e4i_ref.json: bpb_copies 0.10915, bits_per_token 0.44566)
    IF = {r["name"]: r for r in map(json.loads, (V11 / "e4_intfmt.jsonl").read_text().splitlines())}
    ifr = lambda a, b, s: 100 * (IF[a][s][0] / IF[b][s][0] - 1)  # noqa: E731
    e4keys = ["gate"] + [k for k, _ in HO_SETS] + ["heldout_code2", "zbench_pairlogs_long", "zbench_enwik8"]
    cell = lambda p: f"<td class=num>{_relc(p, '{:+.2f}%')}</td>"  # noqa: E731
    e4rows = ""
    for k in e4keys:
        i9 = I9["sets"].get(k, {}).get("int_vs_float_pct"); i10 = I10["sets"].get(k, {}).get("int_vs_float_pct"); i2 = I2["sets"].get(k, {}).get("int_vs_float_pct")
        e8k, e32k = _gap("e4_qat_int", k, "8k", "e4_qat_fp8"), _gap("e4_qat_int", k, "32k", "e4_qat_fp8")
        sf = [ifr(a, b, k) if k in IF["e4i_ref"] else None for a, b in (("e4i_full", "e4i_ref"), ("e4f_full", "e4f_ref"), ("e4i_full", "e4f_ref"))]
        vals = [i9, i10, e8k, e32k, *sf, i2]
        if all(v is None for v in vals):
            continue
        e4rows += f"<tr><td{' class=sub' if k.startswith('zbench') else ''}>{dict(NIGHT_ROWS)[k]}</td>" + "".join(cell(v) for v in vals) + "</tr>"
    e2r = [v["int_vs_float_pct"] for I in (I9, I10) for v in I["sets"].values()]
    e4all = [x for k in e4keys for x in (_gap("e4_qat_int", k, "8k", "e4_qat_fp8"), _gap("e4_qat_int", k, "32k", "e4_qat_fp8")) if x is not None]
    sfi = [ifr("e4i_full", "e4i_ref", k) for k, _ in HO_SETS]; sff = [ifr("e4f_full", "e4f_ref", k) for k, _ in HO_SETS]; sfx = [ifr("e4i_full", "e4f_ref", k) for k, _ in HO_SETS]
    i2r = [v["int_vs_float_pct"] for v in I2["sets"].values()]
    tv2_tok = sum(len(r) for part in ("short", "long") for r in TV2[part]["tokens"])

    # cost: GPU node-hours = elapsed x GPUs / 8; CPU-only jobs as CPU node-hours
    fable = [(j, n, 1, "E1 and E2 (Fable)") for j, n, _ in _sacct_by_name(["il02-v11-e1", "il02-v11-e2"], NIGHT_START_ET)]
    jobs = [(j, n, gpu, grp, _sacct_min(j)) for j, n, gpu, grp in NIGHT_JOBS + fable]
    gpu_nh = sum(m * gpu / 8 / 60 for _, _, gpu, _, m in jobs if m and gpu)
    cpu_nh = sum(m / 60 for _, _, gpu, _, m in jobs if m and not gpu)
    groups = []
    for grp in dict.fromkeys(x[3] for x in jobs):
        js = [x for x in jobs if x[3] == grp and x[4]]
        nh = sum(m * (gpu / 8 if gpu else 1) / 60 for _, _, gpu, _, m in js)
        unit = "CPU node-hours" if all(gpu == 0 for _, _, gpu, _, _ in js) else "H100 node-hours"
        groups.append(f"<li><b>{grp}</b>: " + "; ".join(f"{j} {n} ({m:.0f} min, {f'{gpu} GPU' + ('s' if gpu > 1 else '') if gpu else 'CPU'})" for j, n, gpu, _, m in js) + f"; {nh:.2f} {unit}.</li>")
    tput = "; ".join(f"{NIGHT_TRAIN[j]} {t / 1e3:.1f}K" for j in NIGHT_TRAIN if (t := _tok_s_gpu(NIGHT_TRAIN[j])))
    cost = (f"<li>Night of 2026-12-07/08 (<a href=\"#sec-7-5\">Sec. 7.5</a> to <a href=\"#sec-7-8\">7.8</a>), P4: {gpu_nh:.2f} H100 node-hours (elapsed x GPUs / 8) and {cpu_nh:.2f} CPU node-hours, by group:<ul>{''.join(groups)}</ul>"
            f"Training throughput on 8 GPUs (median over logged steps, tokens/s per H100): {tput}.</li>")

    v9, v10, v11 = "s2_main", "s2_main_h", "s2_l20h"
    rng = lambda d, ks: f"{min(d[k] for k in ks):+.1f}% to {max(d[k] for k in ks):+.1f}%"  # noqa: E731
    summ = (f" Overnight, v9 (18 layers) and v10 (v9 with windowed layers) were healed on this recipe, and v11 (ilogs-gpu-v11: 20 layers, windowed, permissive Python added to the code share)"
            f" lowers held-out bits by {rng(rel, main_keys)} against v10 and {rng(rel9, main_keys)} against v9 on the six held-out sets at 8K (<a href=\"#tab-32\">Table 32</a>)."
            f" Its gap to the base on Python code is {g(v11, 'heldout_code'):+.1f}% (v10 {g(v10, 'heldout_code'):+.1f}%, v9 {g(v9, 'heldout_code'):+.1f}%) and on non-Python code {g(v11, 'heldout_code2'):+.1f}% (v10 {g(v10, 'heldout_code2'):+.1f}%);"
            f" on the gate set it is {g(v11, 'gate'):+.1f}% (v10 {g(v10, 'gate'):+.1f}%)."
            f" Integer QAT in the int-v2 formats stays within {max(abs(x) for x in e4all):.2f}% of fp8 QAT on every set (<a href=\"#tab-39\">Table 39</a>); strided global memory, q/k dimension cuts,"
            f" a cheap MLP draft head and 2 KV heads in the global layers failed (<a href=\"#sec-7-6\">Sec. 7.6</a>).")

    txt = f"""
<h3 id=sec-7-5>7.5 v9, v10 and v11 on held-out data</h3>
<p>The main heal of the step 2 recipe became v9, and a short hybrid heal from it became v10 (<a href="#tab-32">Table 32</a>). The windowed layers cost v10
{min(g(v10, k) - g(v9, k) for k in main_keys):+.1f} to {max(g(v10, k) - g(v9, k) for k in main_keys):+.1f} points of gap to the base at 8K and
{min(g(v10, k, '32k') - g(v9, k, '32k') for k in main_keys if g(v9, k, '32k') is not None):+.1f} to {max(g(v10, k, '32k') - g(v9, k, '32k') for k in main_keys if g(v9, k, '32k') is not None):+.1f} at 32K
(<a href="#tab-33">Table 33</a>). Python code had the largest gap ({g(v9, 'heldout_code'):+.1f}% for v9). Two changes target it. Keeping 20 layers instead of 18
lowers the 2,000-step K8 arm's gaps from {g('s2_kv8', 'heldout_code'):+.1f}% to {g('s2_kv8_l20', 'heldout_code'):+.1f}% on code and from {g('s2_kv8', 'gate'):+.1f}% to {g('s2_kv8_l20', 'gate'):+.1f}% on the gate set.
Mix v2 (<code>mix.py --version v2</code>) splits the 15% code share over permissive Python from new Stack v2 shards (<code>code_python</code>) and the earlier permissive code.
v11 is the 20-layer hybrid healed from the 20-layer arm for 12,000 steps on mix v2.</p>
<ul>
<li><b>v11 against v10</b>: {rng(rel, main_keys)} bits on the six held-out sets at 8K, every set lower. It passed ilogs-main's gate against v10 (gate set at least 1 point lower,
no set more than 0.3 points higher): the gate set moved {d_gate:+.2f} points, the largest set change was {max(d_sets.values()):+.2f} points, at 32K {min(d32.values()):+.2f} to {max(d32.values()):+.2f}{'' if passed else ' (FAILED)'}.</li>
<li><b>Code</b>: the Python gap fell from {g(v10, 'heldout_code'):+.1f}% (v10) to {g(v11, 'heldout_code'):+.1f}%, below v9's {g(v9, 'heldout_code'):+.1f}%. On non-Python code
(<code>heldout_code2</code>: {c2['total']['files']} files in {len(c2['languages'])} languages, {', '.join(c2['languages'])}, from Stack v2 shard {c2['shard']}, which no training mix reads) it fell from
{g(v10, 'heldout_code2'):+.1f}% to {g(v11, 'heldout_code2'):+.1f}%, so part of the gain is not specific to Python.</li>
<li><b>Midpoint</b>: at 6,000 of 12,000 steps v11 was {g('s2_l20h_6000', 'gate'):+.1f}% on the gate set; the second half of the run took it to {g(v11, 'gate'):+.1f}%.</li>
<li><b>Models</b>: <ul>{''.join(f'<li><b>{l}</b>: {w}</li>' for n, l, w in NIGHT_MODELS if n in have)}</ul></li>
</ul>
<div class="wide scroll"><table id=tab-32><caption><b>Table 32.</b> Held-out bits per byte (8,192-token segments, copies included) and the relative change against the base in parentheses
(positive = more bits than the base, worse). Non-Python code was scored for base, v9 and v10 in a second pass with the same checkpoints.</caption>{table('8k')}</table></div>
<div class="wide scroll"><table id=tab-33><caption><b>Table 33.</b> The same at 32,768-token segments (position view of the evaluation), change against the base in parentheses.
The gate set is only scored at 8K.</caption>{table('32k')}</table></div>

<h3 id=sec-7-6>7.6 Negative results</h3>
<ul>
<li><b>Strided global memory</b> (untrained, on v10; <code>heldout_eval.py --stride s [--stride-near D]</code>): the 4 global layers see every s-th key beyond a dense span of the last D keys
(default: the last s). Every variant costs at least {min(s_hi.values()):+.1f}% on agent traces or system logs at 32K, the context where stride would save time (<a href="#tab-34">Table 34</a>). Stride is closed.</li>
<li><b>q/k dimension cuts</b> (untrained, on v9; <code>--qk-dims</code>): keeping a subset of the 128 q/k dims after RoPE costs at least {qk_min:+.0f}% on every set (<a href="#tab-35">Table 35</a>);
keeping all 128 reproduces v9 within {qk_par:.3f}%. Unviable.</li>
<li><b>E8, an MLP draft head</b> on v10 (<code>research/compress/ilogs_research/finetune/draft_mlp.py</code>, {E8['head_params'] / 1e6:.2f}M parameters, {E8['draft_cost_vs_trunk_token']:.1%} of a trunk token per draft):
a decoder accepts {E8['best_stepping']['heldout_agent_0.1']:.2f} drafts per step on held-out agent traces, below the n-gram drafter's {E8['sets']['heldout_agent_0.1']['ngram_stepping']['3']:.2f}
(<a href="#tab-36">Table 36</a>). Gate ({E8['gate']['rule']}): {'passed' if E8['gate']['passed'] else 'failed'}.</li>
<li><b>E9, 2 KV heads in the global layers</b> of v10 (KV heads per layer {', '.join(map(str, e9kv))}; 2,000 steps from v10 with fp8 QAT, against E4's fp8 arm as control):
{e9g:+.1f}% on the gate set, {_gap('e9_gkv2', 'heldout_agent', '8k', 'e4_qat_fp8'):+.1f}% on agent traces (1% rule) and {e9p:+.1f}% on PairLogsLong at 32K (<a href="#tab-37">Table 37</a>), against a gate of +0.3%. Failed.</li>
</ul>
<div class=wide><table id=tab-34><caption><b>Table 34.</b> Strided global memory on v10 without training: v10's bits per byte (copies included) at 8K and 32K, and the relative change of each
variant (s = stride, D = dense span) in parentheses (positive = worse).</caption>
<thead><tr><th rowspan=2>held-out set</th><th colspan=2>v10</th>{''.join(f'<th colspan=2>{l}</th>' for n, l in STRIDE_VARIANTS if _ho(n))}</tr>
<tr>{'<th>8K</th><th>32K</th>' * (1 + sum(1 for n, _ in STRIDE_VARIANTS if _ho(n)))}</tr></thead><tbody>{srows}</tbody></table></div>
<div class=wide><table id=tab-35><caption><b>Table 35.</b> q/k dims kept after RoPE on v9 without training (8K): v9's bits per byte and the relative change of each cut in parentheses.
Dims kept: {'; '.join(f'{l} {qdims[n]}' for n, l in QK_VARIANTS)}.</caption>
<thead><tr><th>held-out set</th><th>v9</th>{''.join(f'<th>{l}</th>' for n, l in QK_VARIANTS if _ho(n))}</tr></thead><tbody>{qrows}</tbody></table></div>
<div class=wide><table id=tab-36><caption><b>Table 36.</b> E8: accepted drafts per step of a decoder (from token 1,024, 8,192-token segments) for the MLP head at 1 to 3 drafts, the n-gram drafter at 3,
the head's best with its difference to the n-gram drafter in parentheses (positive = better), and lm-0.02's attention draft head at 3 (<a href="#tab-31">Table 31</a>).</caption>
<thead><tr><th>text</th><th>MLP, 1</th><th>MLP, 2</th><th>MLP, 3</th><th>n-gram, 3</th><th>MLP best</th><th>lm-0.02 head, 3</th></tr></thead><tbody>{e8rows}</tbody></table></div>
<div class=wide><table id=tab-37><caption><b>Table 37.</b> E9: bits per byte of the fp8 QAT control (E4's fp8 arm, 8 KV heads everywhere) and of 2 KV heads in the 4 global layers, with the relative change
against the control in parentheses (positive = worse).</caption>
<thead><tr><th>held-out set</th><th>control 8K</th><th>E9 8K</th><th>control 32K</th><th>E9 32K</th></tr></thead><tbody>{e9rows}</tbody></table></div>

<h3 id=sec-7-7>7.7 Integer format co-design (ilogs-int-v2)</h3>
<p>ilogs-int-v2 is one integer program for the GPU and Mac coders (plan: <code>data/agent_logs/results/v11_codesign_plan.md</code>). Its results, by experiment:</p>
<ul>
<li><b>E1, untrained costs on v9</b> (<code>research/compress/ilogs_research/finetune/intfmt.py</code>, every 5th held-out row, static power-of-two scales calibrated on validation splits; <a href="#tab-38">Table 38</a>).
Plain int8 K is unusable ({E1['k8']['pct']['heldout_agent']:+.0f}% on agent traces: a few dims set the grid). Dividing K by the k-norm gain of its RoPE pair (K / c) brings it to
{E1['kc8']['pct']['heldout_agent']:+.2f}%, and q x c in two int8 halves adds nothing. The full int-v2 set costs {min(e1all.values()):+.2f}% to {max(e1all.values()):+.2f}%, over the 0.3% budget, so it needs QAT.</li>
<li><b>E2, integer v9 and v10</b> (int-v1 arithmetic on the derivative checkpoints, <code>results/v11/xplat_builder_v2.patch</code>): {min(e2r):+.2f}% to {max(e2r):+.2f}% bits per token against float
on a held-out subset; the CUDA and CPU hashes of the test vectors agree ({'yes' if TV9['cuda_equals_cpu'] and TV10['cuda_equals_cpu'] else 'NO'} for v9 and v10).</li>
<li><b>E4, integer QAT against fp8 QAT</b> (<code>il02_e4_intqat.sh</code>: two 2,000-step arms from v10 that differ only in the QAT spec, <code>k=c8,v=s8,x=int8,w=int8</code> against
<code>k=fp8,v=fp8,w=int8</code>): the integer arm is within {max(abs(x) for x in e4all):.2f}% of the fp8 arm on every set at 8K and 32K (gate: 0.5%). With the static scales and the cubic P
of int-v2 at eval time (<code>il02_e4_intfmt.sbatch</code>), the integer arm moves {min(sfi):+.2f}% to {max(sfi):+.2f}% from its own float, the fp8 arm {min(sff):+.2f}% to {max(sff):+.2f}%;
the integer arm in int-v2 is {min(sfx):+.2f}% to {max(sfx):+.2f}% from the fp8 arm's float.</li>
<li><b>E5-ref, the exact reference</b> (<code>ilogs/engine/intv2_ref.py</code>): the integer arm as an int64 program ({TV2['layers']} layers), with a test vector of {tv2_tok:,} tokens
(<code>results/v11/int_v2_test_vector.json</code>; CPU and CUDA agree: {'yes' if TV2['devices_agree'] else 'NO'}). The built model is {min(i2r):+.2f}% to {max(i2r):+.2f}% bits per token from its float
on the held-out subset. ilogs-main's integer engine matched the reference bit for bit (<code>data/benchmarks/intv2_check.py</code> in ilogs-main).</li>
</ul>
<div class=wide><table id=tab-38><caption><b>Table 38.</b> E1: cost of each int-v2 format piece on v9 without training, % bits per token against a dense fp32 reference (positive = worse).</caption>
<thead><tr><th>format</th>{''.join(f'<th>{l}</th>' for _, l in HO_SETS)}</tr></thead><tbody>{e1rows}</tbody></table></div>
<div class=wide><table id=tab-39><caption><b>Table 39.</b> Integer builds and integer QAT, relative change in bits (positive = worse). E2: integer v9 / v10 against float (bits per token, subset).
E4 trained: integer arm against fp8 arm (bits per byte, copies included, 8K and 32K). E4 static int-v2: int-v2 formats at eval time (every 5th row, bits per byte) for the integer arm against its float,
the fp8 arm against its float, and the integer arm against the fp8 arm's float. E5-ref: the int64 build against its float (bits per token, subset).</caption>
<thead><tr><th>held-out set</th><th>E2 v9</th><th>E2 v10</th><th>E4 int / fp8, 8K</th><th>E4 int / fp8, 32K</th><th>int arm int-v2 / float</th><th>fp8 arm int-v2 / float</th><th>int arm int-v2 / fp8 float</th><th>E5-ref build / float</th></tr></thead>
<tbody>{e4rows}</tbody></table></div>

<h3 id=sec-7-8>7.8 v12 (running)</h3>
<p>v12 continues v11 with int-v2 QAT (<code>k=c8,v=s8,x=int8,w=int8</code>, as E4's integer arm) for 5,000 steps at lr 3e-5 on unseen mix v2 data (seed 1), KD 0.5 to the base
(<code>slurm_scripts/il02_v12_intqat.sh</code>, jobs 2665196 and 2665197). {V12_RESULT or "Result: pending; this sentence will be replaced when the run and its held-out evaluation finish."}</p>
"""
    return txt, cost, gpu_nh, cpu_nh, summ


COLLAPSE_TABLES = [2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]


def _first_sentence(cap):
    import re
    t = re.sub(r"<[^>]+>", "", cap)
    t = re.sub(r"^\s*(Table|Fig\.) \d+\.\s*", "", t)
    m = re.match(r"(.{20,180}?[.;:])(\s|$)", t)
    return (m.group(1) if m else t[:180]).rstrip(".;:")


def compact(h, tables):
    import re
    for n in tables:
        m = re.search(rf'<div class="?wide(?: scroll)?"?><table id=tab-{n}><caption>(.*?)</caption>', h, re.S)
        if not m:
            continue
        end = h.index("</table></div>", m.end()) + len("</table></div>")
        rest = h[end:].lstrip()
        if rest.startswith("<details><summary>"):  # the table's own notes block goes inside too
            end = h.index("</details>", end) + len("</details>")
        h = h[:m.start()] + f'<details class=more><summary>Table {n}. {_first_sentence(m.group(1))}</summary>' + h[m.start():end] + "</details>" + h[end:]
    m = re.search(r'<figure id=fig-1><figcaption>(.*?)</figcaption>', h, re.S)
    if m:
        end = h.index("</figure>", m.end()) + len("</figure>")
        h = h[:m.start()] + f'<details class=more><summary>Fig. 1. {_first_sentence(m.group(1))}</summary>' + h[m.start():end] + "</details>" + h[end:]
    return h


def spec_summary_collapsed(h):
    """The design's own summary bullets (before its first section) go into a collapsed block."""
    k = h.find("<details class=more><summary><b id=sec-6-1>")
    return '<details class=more><summary>Full summary of the design</summary>' + h[:k] + '</details>\n' + h[k:] if k > 0 else h


def collapse_secs(h, ids):
    import re
    for sid in ids:
        m = re.search(rf'<h3 id={sid}>(.*?)</h3>', h)
        if not m:
            continue
        nxt = h.find("<h3 id=", m.end())
        for alt in ("<details class=more><summary><b id=sec-6-",):
            k = h.find(alt, m.end())
            if k >= 0 and (nxt < 0 or k < nxt):
                nxt = k
        nxt = len(h) if nxt < 0 else nxt
        h = h[:m.start()] + f'<details class=more><summary><b id={sid}>{m.group(1)}</b></summary>' + h[m.end():nxt] + "</details>\n" + h[nxt:]
    return h


# Sec. 6: design for the next fine-tune (written with a Claude Fable 5.2 agent, 2026-12-06; code research/compress/ilogs_research/finetune/spec/, results data/agent_logs/results/spec/)
SPEC_HTML = r'''<ul>
<li><strong>What was measured here</strong> (5 single-GPU srun jobs, 33 GPU-minutes in total, plus CPU analyses; <a href="#sec-6-2">Sec. 6.2</a>):
  the base and pilot models' per-token probabilities on 2.5M tokens, the n-gram drafter replayed per position, three
  draft heads trained for 8 to 10 minutes each, unhealed layer-drop and local-window probes, a Jacobi probe, log-specific
  BPE merges and vocabulary coverage. A policy simulator (<code>sim.py</code>) turns these arrays into rounds, rows and side-info bits.</li>
<li><strong>Rounds are bounded by surprises, and most surprises are intrinsic.</strong> On PairLogsLong the pilot model's top-1 is right
  on 80.8% of tokens; the 19.2% it misses carry 89.8% of the bits [M]. With exact acceptance, the shipped n-gram drafter
  advances 2.85 tokens per round (k = 8), a drafter equal to the model's own top-1 3.96, and an oracle choice between the
  two 5.11 (6.53 at k = 16) [M]. So a learned drafter can cut rounds by at most 1.8x to 2.3x on agent logs.</li>
<li><strong>An attention-free head on the last hidden state does not get there.</strong> A 30M-parameter recurrent MLP head (Hydra /
  ReDrafter style, 34M training tokens) reaches 44% top-1 at depth 1 against the model's 81%, and adds only 5% to 8% tokens
  per round on top of the n-gram [M]. A first probe of the same head with a slim attention memory reached 36.5% in 1,780
  steps and was still improving, so it is inconclusive (<a href="#sec-6-2-4">Sec. 6.2.4</a>). About 60% at depth 1 is needed for 1.3x.
  The head is therefore a gated bet: settle it with a 0.4 node-hour bake-off before any large run.</li>
<li><strong>The largest sure win needs no training:</strong> stop drafting when the calibrated cumulative confidence falls below about
  0.05 to 0.15 and raise k to 16. Rows per round fall from 8.3 to 5.6 at more tokens per round: 1.17x faster unzip with
  the n-gram alone and 1.24x to 1.30x with even the weak head, bytes unchanged [M simulated, with the row cost measured
  in job 2655898].</li>
<li><strong>Side information is not near-free.</strong> An explicit accept length costs 31% to 45% of the stream as written, and still
  2% to 6% (PairLogsLong) or 8% to 18% (validation mix) after conditioning the token code on it; it only saves rows, which
  the free confidence rule already does [M]. Signalling a branch index or a correction is the same thing as coding that
  token under the draft distribution q instead of the model's p, at an excess of log2 p(x)/q(x) bits; with the probed head
  that is far too expensive (2x fewer rounds for +88% bytes) [M]. Recommendation: keep exact acceptance and a zero-bit
  co-design (header hints, a cost-model stop rule, zip-side simulation for cuts), and re-evaluate q-coding ("bridging")
  with the simulator once a head with q close to p exists (<a href="#sec-6-5">Sec. 6.5</a>).</li>
<li><strong>For the KV-bound step, restrict attention rather than drop layers.</strong> Unhealed, on the pilot: dropping 4 layers costs
  +32% bits at best and 8 layers +121%, while giving every second layer a 512-token window plus the 4 sink tokens costs
  +15% and removes 44% of the KV reads at 8,192 tokens (1.41x per step [E from Table 9 of report 01b]) [M]. Healing is
  untested; it is the second experiment.</li>
<li><strong>Log-specific tokens:</strong> 4,096 BPE merges learned on the corpus on top of Qwen3 ids remove 28% of the tokens of
  PairLogsLong (not a training source) and 30% of the validation mix [M]. Zip scales with tokens (1.40x [E]); speculative
  unzip gains less (1.3x [E]) because the removed tokens were the easy ones: draft misses fall only 7% [M].</li>
<li><strong>Budget:</strong> de-risking experiments 2.3 node-hours, main run 4 to 7, head 0.5 to 1, checks 0.3; about 8 to 11 node-hours
  in total, above the 4 node-hour approval threshold of <code>AGENTS.md</code> (<a href="#sec-6-7">Sec. 6.7</a>, <a href="#sec-6-8">Sec. 6.8</a>).</li>
</ul>
<details class=more><summary><b id=sec-6-1>6.1 Constraints checked in the code</b></summary>

<ul>
<li><strong>Exactness.</strong> <code>ilogs/engine/vllm_coder.py</code>: compressed size is the model's cross-entropy; zip codes each segment from one
  prefill, unzip decodes token by token. Losslessness needs bit-identical logits for a row whether it is computed in a
  prefill, alone in a decode step, or as one of 1 + k verify rows. This comes from vLLM's batch-invariant mode
  (<code>VLLM_BATCH_INVARIANT=1</code>), within one vLLM version, GPU type, model and engine config; <code>fingerprint()</code> hashes the
  config into the header. The CDF is built from the logits with elementwise IEEE operations and exact integer sums
  (<code>cdf_rows</code>, <code>fused_cdf.py</code>), and the GPU range decoder repeats the C decoder's float64 arithmetic (<code>gpu_range.py</code>).</li>
<li><strong>Drafts are outside the format.</strong> <code>apply_spec_gpu</code> takes a draft only if the code value lies inside the draft token's
  interval, which is the decode test itself. So the drafter may be non-deterministic (the GPU n-gram tables are direct
  mapped and racy by design, <code>gpu_draft.py</code>). Consequence for every proposal below:</li>
<li>a learned drafter under exact acceptance may use any kernels, FP8, its own small KV cache: <strong>no determinism needed</strong>;</li>
<li>anything that puts drafter-dependent symbols into the stream (accept lengths that are obeyed, q-coded tokens) makes the
    drafter, its kernels and the round boundaries part of the format. The batch-scope n-gram tables could then not be
    used as they are (their content depends on scheduling across segments).</li>
<li><strong>Which hidden state a head can read.</strong> A round's forward has rows 0..k; row a (after a accepted drafts) gives the
  distribution from which the bonus token x_t is decoded. The newest valid hidden state is therefore h_{t-1}, and x_t is
  known. A head must predict x_{t+1}, x_{t+2}, ... from (h_{t-1}, x_t): the EAGLE / Hydra / DeepSeek MTP setting, not
  Medusa's (whose heads do not see x_t).</li>
<li><strong>Where the time goes [R]</strong> (report 01b Tables 1, 2, 9): plain decoding costs 1.9 ms + 10 us per row + KV bytes / 3.2
  TB/s per step. Late in an 8,192-token speculative run attention is 71% to 74% of kernel time, FP8 linears 11% to 13%,
  the LM head 2% to 3%, norms 6% to 7%, the coder's own kernels 1%, other (mostly its PyTorch work on the logits) 6%. At
  512 tokens: linears 35%, attention 17% to 20%, norms 18%, LM head 7%, other 18%, and 32% of the wall time is host time.
  Zip: linears 50% to 60%, attention 7% to 22%, LM head 9% to 10%, other 13% to 15%.</li>
<li><strong>Rows are not free.</strong> Job 2655898 (v1 coder, PairLogsLong, 8,192 tokens): spec8 0.386 ms per round at 7.1 draft rows,
  spec16 0.474 ms at 13.2, plain 0.228 ms per token [R, recomputed]. So a round costs c0 (1 + 0.05 per draft row) with
  c0 = 0.285 ms, and a plain step 0.80 c0. All "rel. time" columns below use this model [E]; v3 removed host waits, so
  the per-row share should be re-measured (experiment E0).</li>
<li><strong>Training</strong> (<code>research/compress/ilogs_research/finetune/</code>): units of [EOS] + segment packed in 16,512-token rows, frozen bf16 trunk, LoRA rank 64,
  FA4 varlen custom ops, quack fused CE, 77.1K tokens/s per GPU on 8 H100 (42.3% MFU), 2.2B tokens per node-hour [R].
  From the model shape: 4 N_linear = 1.76 GFLOP, LM head and CE 0.62, attention about 2.8 (mean context 4,097), so about
  5.3 GFLOP per token; attention is half of it.</li>
</ul>
</details>
<details class=more><summary><b id=sec-6-2>6.2 Measurements made for this design</b></summary>

<p>Models: Qwen3-0.6B-Base and the round 2 pilot (<code>/data20/chandan.singh/runs/lp03_ft/pilot_2656298/merged</code>; the round 3
pilot has no merged checkpoint yet). HF transformers in bf16, not the bit-exact vLLM path: statistics only. Data: the
first 2 PairLogsLong sessions, whole and minified (1,267,164 tokens, 156 segments of 8,192; report 01b uses their first
1 MB), the first 2 enwik8 1 MB slices (536,433 tokens), and "valmix": validation documents of 8 corpus sources (717,457
tokens). Jobs 2657265, 2657405, 2657479, 2657482 (P4, 1 GPU each).</p>
<div class=wide><table id=tab-12><caption><b>Table 12.</b> Base and pilot model, per token [M]. Ratio is 8 x bytes / model bits (HF bf16), not a coder run.</caption>
<thead>
<tr>
<th>set</th>
<th>model</th>
<th>bits per token</th>
<th>ratio</th>
<th>top-1 right</th>
<th>top-2 right</th>
</tr>
</thead>
<tbody>
<tr>
<td>PairLogsLong (2 sessions)</td>
<td>base</td>
<td class=num>1.415</td>
<td class=num>17.41</td>
<td class=num>79.6%</td>
<td class=num>84.6%</td>
</tr>
<tr>
<td></td>
<td>pilot</td>
<td class=num>1.285</td>
<td class=num>19.17</td>
<td class=num>80.8%</td>
<td class=num>85.9%</td>
</tr>
<tr>
<td>valmix</td>
<td>base</td>
<td class=num>2.010</td>
<td class=num>11.99</td>
<td class=num>71.0%</td>
<td class=num>77.2%</td>
</tr>
<tr>
<td></td>
<td>pilot</td>
<td class=num>1.572</td>
<td class=num>15.34</td>
<td class=num>75.8%</td>
<td class=num>81.6%</td>
</tr>
<tr>
<td>enwik8 (2 x 1 MB)</td>
<td>base</td>
<td class=num>2.964</td>
<td class=num>10.06</td>
<td class=num>56.8%</td>
<td class=num>67.2%</td>
</tr>
<tr>
<td></td>
<td>pilot</td>
<td class=num>3.107</td>
<td class=num>9.59</td>
<td class=num>55.3%</td>
<td class=num>65.8%</td>
</tr>
</tbody>
</table></div>
<p>Fine-tuning raises "draftability" with the ratio: top-1 +1.2 points on PairLogsLong, +4.8 on valmix. The pilot's top-1
misses hold 89.8% (PairLogsLong), 89.5% (valmix) and 90.1% (enwik8) of the bits.</p>
<h4 id=sec-6-2-1>6.2.1 Ceilings for exact acceptance</h4>

<div class=wide><table id=tab-13><caption><b>Table 13.</b> Tokens per round under exact acceptance, simulated per position with teacher forcing (<code>sim.py</code>), pilot model
[M]. n-gram: orders 32..1, lockstep batch scope, most recent occurrence, chained (3% to 10% above the shipped copy rule:
2.85 here against 2.56 in <code>spec_sim</code> on the 1 MB cut). "model top-1": a drafter that always proposes the model's own
top-1 (the limit of a head trained to imitate p). "oracle union": right when either is right (the limit of a perfect
selector). Rel. time = rounds x (1 + 0.05 x draft rows) / tokens; plain decoding is 0.80.</caption>
<thead>
<tr>
<th>drafter</th>
<th>PairLogsLong tok/round</th>
<th>rel. time</th>
<th>valmix tok/round</th>
<th>rel. time</th>
<th>enwik8 tok/round</th>
<th>rel. time</th>
</tr>
</thead>
<tbody>
<tr>
<td>n-gram, k 8 (shipped rule)</td>
<td class=num>2.85</td>
<td class=num>0.479</td>
<td class=num>2.19</td>
<td class=num>0.607</td>
<td class=num>1.36</td>
<td class=num>0.966</td>
</tr>
<tr>
<td>n-gram, k 16</td>
<td class=num>3.11</td>
<td class=num>0.542</td>
<td class=num>2.30</td>
<td class=num>0.690</td>
<td class=num>1.36</td>
<td class=num>1.121</td>
</tr>
<tr>
<td>model top-1, k 8</td>
<td class=num>3.96</td>
<td class=num>0.353</td>
<td class=num>3.40</td>
<td class=num>0.412</td>
<td class=num>2.18</td>
<td class=num>0.643</td>
</tr>
<tr>
<td>model top-1, k 16</td>
<td class=num>4.61</td>
<td class=num>0.390</td>
<td class=num>3.79</td>
<td class=num>0.475</td>
<td class=num>2.22</td>
<td class=num>0.809</td>
</tr>
<tr>
<td>oracle union, k 8</td>
<td class=num>5.11</td>
<td class=num>0.274</td>
<td class=num>3.94</td>
<td class=num>0.355</td>
<td class=num>2.30</td>
<td class=num>0.607</td>
</tr>
<tr>
<td>oracle union, k 16</td>
<td class=num>6.53</td>
<td class=num>0.276</td>
<td class=num>4.57</td>
<td class=num>0.394</td>
<td class=num>2.37</td>
<td class=num>0.760</td>
</tr>
</tbody>
</table></div>
<p>Reading: the n-gram and the model are complementary (the union is 29% above the model alone on PairLogsLong); the
ceiling for a learned drafter combined with the n-gram is 1.8x (k 8) to 2.1x (k 16 against n-gram k 16) fewer rounds on
agent logs and 1.7x on enwik8. The round after a miss is the weak spot: after an n-gram miss the n-gram's next first
draft is right 37.5% of the time, the model's top-1 68.4% (PairLogsLong; 26.0% and 60.3% on valmix) [M].</p>
<h4 id=sec-6-2-2>6.2.2 Stop rule (no training, bytes unchanged)</h4>

<div class=wide><table id=tab-14><caption><b>Table 14.</b> Drafting stops when the product of calibrated per-position confidences falls below a threshold (n-gram:
accuracy of its match order; head: binned confidence). "hybrid": per position, whichever of n-gram and the MLP head of
<a href="#sec-6-2-3">Sec. 6.2.3</a> has the higher calibrated confidence [M simulated; speed-up from the row-cost model, E].</caption>
<thead>
<tr>
<th>policy</th>
<th>PairLogsLong tok/round</th>
<th>rows/round</th>
<th>speed-up vs n-gram k 8</th>
<th>valmix speed-up</th>
<th>enwik8 speed-up</th>
</tr>
</thead>
<tbody>
<tr>
<td>n-gram k 8 (shipped)</td>
<td class=num>2.85</td>
<td class=num>8.31</td>
<td class=num>1.00x</td>
<td class=num>1.00x</td>
<td>1.00x (0.83x of plain)</td>
</tr>
<tr>
<td>n-gram k 16, stop &lt; 0.05</td>
<td class=num>3.01</td>
<td class=num>5.60</td>
<td class=num>1.17x</td>
<td class=num>1.17x</td>
<td class=num>1.18x</td>
</tr>
<tr>
<td>hybrid k 8, no stop</td>
<td class=num>3.07</td>
<td class=num>8.99</td>
<td class=num>1.05x</td>
<td class=num>1.07x</td>
<td class=num>0.95x</td>
</tr>
<tr>
<td>hybrid k 16, stop &lt; 0.05</td>
<td class=num>3.29</td>
<td class=num>6.47</td>
<td class=num>1.24x</td>
<td class=num>1.29x</td>
<td class=num>1.20x</td>
</tr>
<tr>
<td>hybrid k 16, stop &lt; 0.15</td>
<td class=num>3.15</td>
<td class=num>5.07</td>
<td class=num>1.25x</td>
<td class=num>1.30x</td>
<td class=num>1.18x</td>
</tr>
</tbody>
</table></div>
<p>The threshold follows from the cost model: one more draft row costs 0.05 c0 and pays a round's share with the probability
that the whole prefix is accepted, so drafting should continue while that probability exceeds about 0.05 x (tokens per
round) = 0.05 to 0.15. On enwik8 the rule brings speculation from 0.83x to 1.0x of plain decoding, which is what
spec-hint was meant to fix. Caveat: it needs vLLM to run a per-request number of draft rows (today padded rows are
skipped by the coder; whether the forward skips them must be checked, E0).</p>
<h4 id=sec-6-2-3>6.2.3 Attention-free draft head (negative result)</h4>

<p>Head: state s0 = W h_{t-1}; per draft step s = s + W_e E(previous token), two residual MLP blocks (width 1,536, hidden
4,096), output through the frozen tied LM head; 29.9M parameters; cross-entropy to the true token at depths 1 to 6 with
the head's own states and true tokens as inputs (which is the inference condition under exact acceptance, so there is
no exposure bias in the token inputs).</p>
<div class=wide><table id=tab-15><caption><b>Table 15.</b> Draft head probes on the frozen pilot trunk [M]. Top-1 by depth is teacher-forced on PairLogsLong / valmix /
enwik8; the model's own top-1 is 80.8% / 75.8% / 55.3%.</caption>
<thead>
<tr>
<th>head</th>
<th>training</th>
<th>depth 1 top-1</th>
<th>depth 2</th>
<th>depth 4</th>
<th>depth 8</th>
<th>bits at depth 1 (model: 1.29 / 1.57 / 3.11)</th>
</tr>
</thead>
<tbody>
<tr>
<td>recurrent MLP, full vocabulary</td>
<td>3.1M tokens reused 3.5x, 5 min (overfit: train loss 1.0 nat)</td>
<td>41.1 / 42.1 / 15.0%</td>
<td>30.4 / 34.9 / 10.7%</td>
<td>26.8 / 31.6 / 8.7%</td>
<td>23.6 / 27.1 / 7.3%</td>
<td>5.92 / 5.80 / 10.5</td>
</tr>
<tr>
<td>recurrent MLP, 32,768 tokens + escape</td>
<td>stream of 33.8M fresh tokens, 8.5 min, 6,060 steps</td>
<td>44.1 / 44.2 / 15.5%</td>
<td>33.1 / 37.4 / 12.7%</td>
<td>29.9 / 35.2 / 11.8%</td>
<td>27.8 / 32.0 / 10.6%</td>
<td>4.74 / 4.81 / 8.81</td>
</tr>
<tr>
<td>+ slim attention memory (8 x 64), 34.1M parameters</td>
<td>stream of 24.8M tokens, 8.3 min, 1,780 steps (undertrained: loss 3.3 to 3.9 nats and falling)</td>
<td>36.5 / 36.2 / 11.8%</td>
<td>29.0 / 31.3 / 9.8%</td>
<td>26.7 / 29.3 / 8.2%</td>
<td>20.2 / 20.2 / 5.4%</td>
<td>5.40 / 5.61 / 9.47</td>
</tr>
</tbody>
</table></div>
<p>Tenfold more data moved depth-1 accuracy by 3 points, so the limit is the architecture: h_{t-1} was computed to predict
x_t, and what follows x_t (often a copy from the context keyed on x_t) needs attention with x_t in the query. Used alone
the head gives 1.63 tokens per round on PairLogsLong; with the oracle union 3.51 against 2.85 for the n-gram, with a
calibrated selector 3.07 [M].</p>
<h4 id=sec-6-2-4>6.2.4 Slim attention memory (probe 4)</h4>

<p>The MLP head cannot look anything up, so the same head was given one attention read per draft step over a memory of
verified positions: key from (h_g, x_g), value from (h_g, x_g, x_{g+1}), 8 heads x 64 dimensions (2 KB of KV per token,
1.8% of the trunk's 114.7 KB), chains started at every position (<code>probe4.py</code>). In the time available it ran 1,780
optimizer steps against 6,060 for the MLP head (each step also recomputes the memory for 8 segments) and ended at 36.5%
depth-1 top-1 on PairLogsLong with the training loss still falling (3.3 to 3.9 nats against 2.2 to 2.5 for the MLP head
at its end) [M]. With the calibrated selector it gives 2.97 tokens per round at k = 8 (MLP head 3.07, n-gram 2.85). So
this probe does not show that the memory helps, and it does not show that it cannot: at equal steps it was behind the
MLP head, which may be the learning rate, the correlated batches (4 steps on the same 8 segments), or a real limit.
What the three probes do establish is that a head fitted for minutes on a frozen trunk stays near 40%, far from the
model's 81%, and that this number, not the code design, decides the speculative line. From <a href="#tab-13">Table 13</a> and
<a href="#tab-14">Table 14</a>, tokens per round grow from +8% at 44% depth-1 accuracy to +79% at the model's own accuracy with a
perfect selector, so roughly 60% is needed for a 1.3x gain over the n-gram [E].</p>
<h4 id=sec-6-2-5>6.2.5 Jacobi carry (negative result)</h4>

<p>Idea: after a miss, reuse the predictions of the rows behind the miss (already computed, with one wrong input token) as
the next round's drafts. Measured with a tree-masked forward on 7,200 n-gram miss events of PairLogsLong (control rows
with true tokens agree with the plain forward's top-1 on 96%): the carried draft is right 19% at depth 1 and 10% to 16%
after, against 37.5% to 50% for a fresh n-gram draft; expected accepted length 0.44 against 1.28 [M]. Only an oracle
choice between the two would help (1.69). Dropped.</p>
<h4 id=sec-6-2-6>6.2.6 Structure probes, unhealed</h4>

<div class=wide><table id=tab-16><caption><b>Table 16.</b> Pilot model with layers removed or attention restricted, no retraining, bits per token on 16 segments
(8 PairLogsLong, 8 valmix; reference 1.543) [M]. "sink 4": the first 4 positions of the segment stay visible.</caption>
<thead>
<tr>
<th>change</th>
<th>bits per token</th>
<th>change</th>
<th>KV reads at 8,192 [E]</th>
</tr>
</thead>
<tbody>
<tr>
<td>drop 2 layers (best: 12-13)</td>
<td class=num>1.731</td>
<td class=num>+12%</td>
<td class=num>-7%</td>
</tr>
<tr>
<td>drop 4 layers (best: 12-15)</td>
<td class=num>2.038</td>
<td class=num>+32%</td>
<td class=num>-14%</td>
</tr>
<tr>
<td>drop 8 layers (best: 8-15)</td>
<td class=num>3.411</td>
<td class=num>+121%</td>
<td class=num>-29%</td>
</tr>
<tr>
<td>drop 14 (every second)</td>
<td class=num>16.04</td>
<td class=num>+940%</td>
<td class=num>-50%</td>
</tr>
<tr>
<td>all layers window 1,024, no sink</td>
<td class=num>4.319</td>
<td class=num>+180%</td>
<td class=num>-75%</td>
</tr>
<tr>
<td>all layers window 1,024, sink 4</td>
<td class=num>1.861</td>
<td class=num>+21%</td>
<td class=num>-75%</td>
</tr>
<tr>
<td>every second layer window 1,024, sink 4</td>
<td class=num>1.698</td>
<td class=num>+10%</td>
<td class=num>-37%</td>
</tr>
<tr>
<td>every second layer window 512, sink 4</td>
<td class=num>1.777</td>
<td class=num>+15%</td>
<td class=num>-44%</td>
</tr>
<tr>
<td>every second layer window 128, sink 4</td>
<td class=num>2.023</td>
<td class=num>+31%</td>
<td class=num>-48%</td>
</tr>
<tr>
<td>3 of 4 layers window 512, sink 4</td>
<td class=num>1.942</td>
<td class=num>+26%</td>
<td class=num>-66%</td>
</tr>
<tr>
<td>lower 14 layers window 512, sink 4</td>
<td class=num>1.752</td>
<td class=num>+14%</td>
<td class=num>-44%</td>
</tr>
<tr>
<td>upper 14 layers window 512, sink 4</td>
<td class=num>2.062</td>
<td class=num>+34%</td>
<td class=num>-44%</td>
</tr>
</tbody>
</table></div>
<p>Two findings. (a) Keeping the sink tokens visible accounts for most of slide-evict's loss in report 01b (+180% to +21%).
(b) At equal KV savings, local windows cost about a tenth of what dropping layers costs before healing, and the lower
layers tolerate them best.</p>
<h4 id=sec-6-2-7>6.2.7 Tokens and vocabulary (CPU)</h4>

<div class=wide><table id=tab-17><caption><b>Table 17.</b> BPE merges learned on top of Qwen3 token ids on 17.6M training tokens of 41 sources (<code>cpu_tok.py</code>), applied
in order to held-out text: tokens remaining [M].</caption>
<thead>
<tr>
<th>merges added</th>
<th>train sample</th>
<th>valmix (41 sources)</th>
<th>PairLogsLong (not a source)</th>
<th>val swe_chat</th>
<th>val terminal_trials</th>
<th>FineWeb-Edu val</th>
<th>enwik8</th>
</tr>
</thead>
<tbody>
<tr>
<td class=num>256</td>
<td class=num>85.0%</td>
<td class=num>84.9%</td>
<td class=num>83.8%</td>
<td class=num>90.9%</td>
<td class=num>78.3%</td>
<td class=num>94.8%</td>
<td class=num>94.4%</td>
</tr>
<tr>
<td class=num>1,024</td>
<td class=num>77.0%</td>
<td class=num>78.1%</td>
<td class=num>77.8%</td>
<td class=num>85.5%</td>
<td class=num>72.7%</td>
<td class=num>91.9%</td>
<td class=num>92.4%</td>
</tr>
<tr>
<td class=num>4,096</td>
<td class=num>67.8%</td>
<td class=num>70.5%</td>
<td class=num>71.6%</td>
<td class=num>80.2%</td>
<td class=num>64.4%</td>
<td class=num>88.3%</td>
<td class=num>89.9%</td>
</tr>
</tbody>
</table></div>
<p>On PairLogsLong the tokens removed by 4,096 merges were top-1 right for the pilot 90.6% of the time and held 10.1% of the
bits; counting a merged token as a miss when any part was, misses fall by 7.1% while tokens fall by 28.4% [M]. So merges
shorten zip and every KV read in proportion to tokens, but not the number of speculative rounds.</p>
<p>Vocabulary: 72,536 distinct tokens in the 17.6M-token sample; the 32,768 most frequent cover 98.86% of training tokens
but miss 2.79% of validation tokens (65,536: 0.77%; never seen in the sample: 0.59%) [M]. A hard cut with a plain
escape would cost about 0.4 bits per token, so vocabulary pruning needs the two-level head of <a href="#sec-6-3-3">Sec. 6.3.3</a>.</p>
</details>
<h3 id=sec-6-3>6.3 Inference speed-ups obtained through the fine-tune</h3>

<p>Per-step factors come from the kernel shares of report 01b Table 9 (<code>profile_est.py</code>): linears, norms and attention scale
with layers, attention with KV bytes, LM head + coder + 80% of "other" with vocabulary [E].</p>
<div class=wide><table id=tab-18><caption><b>Table 18.</b> Estimated per-step speed-up by change (speculative unzip late in a run, and zip) [E], with what was measured
on the ratio side.</caption>
<thead>
<tr>
<th>change</th>
<th>unzip 8,192</th>
<th>unzip 2,048</th>
<th>unzip 512</th>
<th>zip 8,192</th>
<th>zip 512</th>
<th>ratio</th>
</tr>
</thead>
<tbody>
<tr>
<td>every second layer window 512 + sinks</td>
<td class=num>1.41x</td>
<td class=num>1.07x</td>
<td class=num>1.00x</td>
<td class=num>1.09x</td>
<td class=num>1.01x</td>
<td>unhealed +15% bits [M]; healed: unknown, target under 2%</td>
</tr>
<tr>
<td>3 of 4 layers window 512 + sinks</td>
<td class=num>1.79x</td>
<td class=num>1.12x</td>
<td class=num>1.00x</td>
<td class=num>1.15x</td>
<td class=num>1.01x</td>
<td>unhealed +26% [M]</td>
</tr>
<tr>
<td>KV heads 8 to 4 (GQA merge)</td>
<td class=num>1.51x</td>
<td class=num>1.16x</td>
<td class=num>1.06x</td>
<td class=num>1.11x</td>
<td class=num>1.05x</td>
<td>not measured</td>
</tr>
<tr>
<td>4,096 merged tokens, per step (shorter context)</td>
<td class=num>1.23x</td>
<td class=num>1.09x</td>
<td class=num>1.03x</td>
<td class=num>1.05x</td>
<td class=num>1.03x</td>
<td>about 0 [E]</td>
</tr>
<tr>
<td>... and fewer steps</td>
<td>x1.08 (spec), x1.40 (plain)</td>
<td>same</td>
<td>same</td>
<td>x1.40</td>
<td>x1.40</td>
<td></td>
</tr>
<tr>
<td>two-level head, 32,768 + escape</td>
<td class=num>1.06x</td>
<td class=num>1.13x</td>
<td class=num>1.14x</td>
<td class=num>1.18x</td>
<td class=num>1.24x</td>
<td>-0.3% to 0 [E]</td>
</tr>
<tr>
<td>drop 4 layers</td>
<td class=num>1.13x</td>
<td class=num>1.10x</td>
<td class=num>1.07x</td>
<td class=num>1.11x</td>
<td class=num>1.12x</td>
<td>unhealed +32% [M]; healed -3% to -6% [E]</td>
</tr>
<tr>
<td>drop 8 layers</td>
<td class=num>1.32x</td>
<td class=num>1.22x</td>
<td class=num>1.16x</td>
<td class=num>1.25x</td>
<td class=num>1.26x</td>
<td>unhealed +121% [M]; healed -8% to -15% [E]</td>
</tr>
</tbody>
</table></div>
<h4 id=sec-6-3-1>6.3.1 Layers: prune attention reach, not depth</h4>

<ul>
<li>Dropping layers is the expensive way to cut KV reads for this model: 28 narrow layers (d = 1,024) are all in use
  (<a href="#tab-16">Table 16</a>). Report 01b's guess of -3% to -6% ratio for 20 layers looks optimistic; I would not spend the main
  run on it. Keep one 4-layer configuration in the healing experiment as the reference point, and consider it later for
  the MacBook target, where FLOPs rather than KV reads bind.</li>
<li><strong>Local / global attention</strong> (as Gemma 3 interleaves local and global layers): global layers keep full attention and
  the sink behaviour; local layers read a 512-token window plus the first 4 positions. This attacks the 72% of the
  8,192-token step directly, shortens training (attention FLOPs per token fall from about 2.8 to 1.6 GFLOP, so the same
  MFU gives about 1.25x tokens/s [E]), and it helps zip. Pattern to train: lower-biased, e.g. layers 0-13 local except
  every fourth, upper layers global; choose among 3 patterns in the healing experiment (E3).
  Engine: vLLM applies <code>sliding_window</code> per layer through <code>layer_types</code> (report 01b Sec. 6.5), but a window that keeps a
  prefix exists only in FlashAttention 4, which batch-invariant mode disables. So either (a) train local layers without
  sinks (the fine-tune may relearn where to park attention; a config in E3), or (b) put the 4 sink keys into the window
  by construction (not available in vLLM 0.31). The engine gate E1 checks round trip and step time before any training.</li>
<li><strong>KV heads 8 to 4</strong> (each KV head then serves 4 query heads): halves KV bytes in every layer and is a plain config
  change for vLLM, so it has no engine risk; the ratio cost after healing is unknown. One configuration in E3.</li>
<li>Early exit and self-speculative layer skipping (LayerSkip, Draft&amp;Verify, SWIFT, Kangaroo) do not fit: a draft token
  through E layers reads E/28 of the KV bytes, sequentially per draft token, so k drafts cost k E/28 of a round (4 drafts
  through 7 layers = one extra round), and per-token exits leave ragged KV state in a batched engine.</li>
</ul>
<h4 id=sec-6-3-2>6.3.2 Tokens: merges on top of the Qwen3 ids</h4>

<ul>
<li>Implement as a deterministic post-pass over token ids (apply the M merges in learned order; invert by expanding), so
  the HF tokenizer is untouched and the merge table is hashed into the fingerprint. 4,096 merges at first; the curve is
  still falling (2,048: 74.9%, 4,096: 71.6% on PairLogsLong).</li>
<li>Effect: zip time and KV length fall with tokens (28% on agent logs, 10% on prose). Speculative unzip: rounds -7%,
  KV per round -28%, about 1.3x at 8,192 tokens [E]. Plain unzip (short segments): 1.4x fewer steps. At a fixed
  8,192-token segment the context covers 40% more bytes, which should raise the ratio slightly; or keep bytes per segment
  and take the speed.</li>
<li>dedup (v4) already removes long repeats; merges act on short frequent sequences, so the two overlap little, but the
  28% should be re-measured on v4's residual tokens.</li>
<li>Context / KV pruning by token (dropping "unimportant" tokens from the cache) is not proposed: the model reads far
  context for copies, eviction must be decided identically by zip and unzip, and the local/global pattern gets the same
  saving with a rule that is trivially identical on both sides.</li>
</ul>
<h4 id=sec-6-3-3>6.3.3 Vocabulary: two-level head with a trained escape row</h4>

<ul>
<li>Sort the vocabulary by corpus frequency and keep K = 32,768 (+ merged tokens) as the fast set. Add one output row
  ("escape") trained with cross-entropy to carry the summed probability of all other tokens. A row is coded as a
  (K + 1)-way symbol; on escape (2.8% of validation tokens) the remaining 119K logits are computed for that row only and
  the token is coded under their renormalised distribution. The total probability of a token equals the full softmax's
  up to the calibration of one scalar per row, so the ratio cost is small (target under 0.3%) [E].</li>
<li>Effective width about 36K: LM head and CDF work fall 4.2x. Zip 1.18x to 1.24x, unzip 1.06x to 1.14x [E]; the draft
  head's own output layer uses the same 32,768 rows (4.6x cheaper per draft step).</li>
<li>Training cost: one 1,024-vector, trained in the main run with a (K + 1)-way CE on a 2% subsample of positions.</li>
</ul>
<details class=more><summary><b id=sec-6-4>6.4 Learned speculation: what the literature offers and what fits</b></summary>

<p>Fit is judged against three facts: the step is bound by KV reads shared by all rows of a request (a row costs 5% of a
round); acceptance is exact match with the true token, so the draft should predict the data, not imitate the model's
sampling distribution; the newest valid state is h_{t-1} plus the known token x_t.</p>
<div class=wide><table id=tab-19><caption><b>Table 19.</b> Speculative decoding methods from the literature, how they draft, and how well they fit a 0.6B coder whose step is bound by KV reads and whose acceptance is exact.</caption>
<thead>
<tr>
<th>method</th>
<th>mechanism</th>
<th>fit</th>
</tr>
</thead>
<tbody>
<tr>
<td>Blockwise parallel decoding (Stern 2018), Medusa</td>
<td>k independent heads on the last hidden state, tree verification</td>
<td>no: heads do not condition on x_t or on earlier drafts; accuracy falls fastest exactly where rounds start</td>
</tr>
<tr>
<td>Hydra, ReDrafter</td>
<td>heads conditioned on the drafted tokens (Hydra: MLP; ReDrafter: RNN from the LLM state, beam)</td>
<td>the right interface (state from h_{t-1}, one cheap step per token). Measured here without attention: 44% top-1 (<a href="#tab-15">Table 15</a>)</td>
</tr>
<tr>
<td>EAGLE-1/2/3, HASS</td>
<td>one transformer layer autoregressing on (feature, token) pairs; EAGLE-2 dynamic tree from calibrated confidence; EAGLE-3 / HASS train on the head's own multi-step states</td>
<td>closest fit. Its attention reads a 1-layer KV over the context per draft step: k/28 of a round with the trunk's KV width. Use a slim KV (1 to 2 KB per token) so 8 steps cost about 1% to 2% of a round (<a href="#sec-6-6">Sec. 6.6</a>)</td>
</tr>
<tr>
<td>MTP (DeepSeek-V3)</td>
<td>sequential modules (previous module state + embedding of the next token, one block, shared head), trained jointly at weight 0.3 then 0.1</td>
<td>take the joint-training recipe: the trunk can be made "draftable" through the LoRA; test the NTP cost (E5)</td>
</tr>
<tr>
<td>Lookahead / Jacobi decoding, CLLM</td>
<td>reuse parallel guesses across iterations</td>
<td>measured: carried rows are right 19% after a miss, worse than the n-gram (<a href="#sec-6-2-5">Sec. 6.2.5</a>); dropped</td>
</tr>
<tr>
<td>LayerSkip, Draft&amp;Verify, SWIFT, Kangaroo</td>
<td>draft with a prefix of the layers</td>
<td>no: every draft token reads KV sequentially (<a href="#sec-6-3-1">Sec. 6.3.1</a>)</td>
</tr>
<tr>
<td>REST, prompt lookup, SuffixDecoding</td>
<td>retrieval / suffix-tree drafts with frequency-based draft length</td>
<td>this is the existing n-gram drafter; take the adaptive draft length (<a href="#tab-14">Table 14</a>) and feed its proposal to the head</td>
</tr>
<tr>
<td>SpecDec++, AdaEAGLE</td>
<td>learned stopping (predict acceptance)</td>
<td>take: calibrated confidence and the cost-model threshold</td>
</tr>
<tr>
<td>Sequoia, SpecInfer, EAGLE-2 trees</td>
<td>verify several branches per position</td>
<td>not now: needs tree masks, which batch-invariant vLLM does not offer, and the model's own top-2 adds only 5 points over top-1 (<a href="#tab-12">Table 12</a>); under exact acceptance a branch index in the stream is q-coding (<a href="#sec-6-5-3">Sec. 6.5.3</a>)</td>
</tr>
<tr>
<td>DistillSpec</td>
<td>distil the target into the draft (TVD)</td>
<td>not the objective here: acceptance is against the true token, so train on the data; p is at most a soft-label regulariser</td>
</tr>
</tbody>
</table></div>
<p>Choice: a <strong>recurrent draft head (state from h_{t-1}, one cheap step per drafted token), fed with the n-gram proposal,
chain drafts, calibrated stop</strong>, combined with the n-gram drafter by confidence. Whether it also gets a slim attention
memory, and whether the trunk must be trained jointly to make its hidden state "draftable" (the MTP route), is settled
by the bake-off E2 and by E5: the attention-free head on a frozen trunk failed (44%), and the first memory probe is
inconclusive. If neither reaches about 60% at depth 1, ship the stop rule and the n-gram only.</p>
</details>
<h3 id=sec-6-5>6.5 Co-design of the code and the speculative model</h3>

<h4 id=sec-6-5-1>6.5.1 Cost model</h4>

<p>Unzip time = sum over rounds of c0 (1 + 0.05 x draft rows) x (KV factor of the context). Exact acceptance gains
1 + a tokens per round, a = accepted drafts. With per-position accept probabilities pi_j the expected gain is
1 + sum_j prod_{i&lt;=j} pi_i. Bits: zero. The reference exchange rate of the existing knobs: eq-rounds buys 31% less unzip
time for 3.7% ratio (8:1), segment length 4,096 to 2,048 buys 20% for 11% (2:1) [R]. A side-info scheme is interesting
only above about 8:1.</p>
<h4 id=sec-6-5-2>6.5.2 Writing the accept length (rejected)</h4>

<p>Zip knows a for every round. Coding a under the drafter's calibrated confidences costs
-sum_{j&lt;=a} log2 c_j - log2(1 - c_{a+1}) bits per round. Measured (<a href="#tab-20">Table 20</a>): 0.9 to 1.6 bits per round, 31% to
45% of the stream on agent logs, because the stream itself is only about 4 bits per round. If the token code is then
conditioned on the flags (an accepted draft needs no bits, a miss excludes the draft token) the net cost falls to 2% to 6%
on PairLogsLong and 8% to 18% on valmix. What it buys is rows only (8.3 to 3.7 per round: at most 1.20x), and the
drafter becomes part of the format. The confidence stop of <a href="#tab-14">Table 14</a> gets 1.17x for zero bits and no format
change. An accept length obeyed by unzip is dominated.</p>
<div class=wide><table id=tab-20><caption><b>Table 20.</b> Side information measured with the simulator, k = 8 [M]. "gross": accept-length bits as a share of the
stream; "net": after conditioning the token code on it.</caption>
<thead>
<tr>
<th>set</th>
<th>drafter</th>
<th>accept-length bits per round</th>
<th>gross</th>
<th>net</th>
<th>rows saved per round</th>
</tr>
</thead>
<tbody>
<tr>
<td>PairLogsLong</td>
<td>n-gram</td>
<td class=num>1.63</td>
<td class=num>44.5%</td>
<td class=num>5.9%</td>
<td>8.31 to 3.67</td>
</tr>
<tr>
<td>PairLogsLong</td>
<td>n-gram where order &gt;= 8, else MLP head</td>
<td class=num>1.28</td>
<td class=num>36.6%</td>
<td class=num>2.2%</td>
<td>8.99 to 3.60</td>
</tr>
<tr>
<td>valmix</td>
<td>n-gram</td>
<td class=num>1.33</td>
<td class=num>38.7%</td>
<td class=num>17.5%</td>
<td>7.60 to 3.04</td>
</tr>
<tr>
<td>valmix</td>
<td>n-gram where order &gt;= 8, else MLP head</td>
<td class=num>1.08</td>
<td class=num>30.8%</td>
<td class=num>8.4%</td>
<td>8.99 to 3.15</td>
</tr>
<tr>
<td>enwik8</td>
<td>n-gram</td>
<td class=num>0.93</td>
<td class=num>22.1%</td>
<td class=num>14.8%</td>
<td>7.19 to 2.27</td>
</tr>
</tbody>
</table></div>
<h4 id=sec-6-5-3>6.5.3 Branch index, corrections, "stop here": all are q-coding</h4>

<p>A round ends because the input of the next row is unknown. The only way to continue past a miss inside one forward is
to give unzip the true token before the forward, from the stream. Whatever the syntax (a branch index in a draft tree, a
rank, a correction), the cheapest code for it is the token coded under the drafter's distribution q, and the token is
then not coded under p. So the general scheme is: <strong>each token is coded either under p (exact, known only after a
forward) or under q (known before it)</strong>, and the price of q-coding token x is</p>
<pre><code>Delta(x) = log2 p(x) - log2 q(x)   bits,
</code></pre>
<p>which zip can compute exactly. Bridging one miss saves about one round. With S bits and R rounds per file, bridging pays
against an exchange rate rho when Delta &lt; S / (rho R): on PairLogsLong S/R = 1.285 x 3.1 = 4.0 bits, so Delta &lt; 0.5 bits
at rho = 8 and &lt; 2 bits at rho = 2.</p>
<p>Stream layout that needs no second coder: per round, unzip decodes the q-coded tokens speculatively before the forward
(snapshotting the range decoder: interval, code value, bit position, which <code>gpu_range</code> already holds per segment),
verifies, and rewinds to the snapshot after the last valid one if a verified draft missed earlier. Zip emits, per round,
the valid q-coded tokens and then the p-coded ones.</p>
<p>Which positions are bridged must be known to unzip:
- <strong>Rule on the head's confidence</strong> (bridge when c_j &lt; tau): no flag bits. Measured with the MLP head: 5.16 tokens per
  round for +88% bytes (tau 0.3); about 5.2 excess bits per bridged token. Useless with this head.
- <strong>Flag chosen by zip</strong> (bridge the misses with Delta + flag cost below lambda), flags coded with contexts (depth,
  confidence decile): zip picks cheap bridges (the excess is even negative, -2.7%), but the flags cost 6.0% of the stream
  to bridge 1.2% of the tokens (about 6.7 bits per bridge), and 24% at lambda = 4 [M]. Rare events are expensive to flag.
- <strong>Fixed stride</strong> (q-code K - 1 tokens of every K, no verification, batches always full, zip fully parallel):
  +134% bytes at K = 2, +248% at K = 4 [M]. Rejected.</p>
<p>The data do contain the opportunity: at the pilot's top-1 misses the model itself pays 6.0 bits on average and even the
weak head is within 1 bit of it on 47% of them (median excess 1.29 bits) [M]. Exploiting it needs (a) a q close to p and
(b) a flag-free rule that predicts Delta. Both are properties of the head, so the head gets a second scalar output
trained to regress Delta (training has p and q at every position), and the rule becomes "bridge when the predicted
Delta &lt; lambda and the draft would not be verified anyway". Decision rule after E2: adopt bridging only if <code>sim.py</code> on
the new head's arrays shows at least 1.3x fewer rounds for at most 3% bytes (13:1).</p>
<p>Cost of adopting it: the head, its kernels, the n-gram tables and the round boundaries enter the format (deterministic
segment-local drafter, batch-invariant kernels for q, the CDF built by <code>fused_cdf</code>), and zip must replay the rounds:
either the head at all positions and depths in parallel (about +45% zip compute at k = 8) or about 2,700 sequential waves
across all segments (+10% to 20%) [E].</p>
<h4 id=sec-6-5-4>6.5.4 Recommended scheme</h4>

<ol>
<li><strong>Exact acceptance stays the only rule that touches correctness.</strong> Bytes identical to v4.</li>
<li><strong>Zero-bit co-design from zip's knowledge:</strong></li>
<li>a 2-byte advisory header per file: speculation on or off, k, and the stop threshold, chosen by zip's simulator with
     the cost model (replaces spec-hint; removes the enwik8 loss). Wrong hints cost time, never correctness.</li>
<li>draft length per round from calibrated confidence and the threshold c_row/c0 x tokens per round (<a href="#tab-14">Table 14</a>).</li>
<li>eq-rounds cuts computed with the hybrid drafter's simulated rounds, so batches stay full with the new drafter. Zip
     has the hidden states; for the cuts a proxy is enough (the model's own top-1 correctness, which zip already has,
     scaled by the head's measured agreement).</li>
<li><strong>Train the head for the acceptance metric</strong> (<a href="#sec-6-6">Sec. 6.6</a>), including a calibrated confidence and a Delta
   regressor, so that bridging can be switched on later as a labelled ratio-for-speed hyperparameter without retraining.</li>
</ol>
<h3 id=sec-6-6>6.6 How the speculative part should be trained</h3>

<ul>
<li><strong>Inputs.</strong> State s0 from h_{t-1} (final hidden after the norm, of the last verified row). Per draft step: embedding
  of the previous token (true token in training; equal to the draft while the chain is still accepted), embedding of
  the n-gram proposal for this position and of its match order (the head then learns when to trust the copy, and no
  separate selector is needed), and one read of a slim memory.</li>
<li><strong>Slim memory (if E2 confirms it).</strong> For every verified position g the head stores a key from (h_g, x_g) and a value from (h_g, x_g,
  x_{g+1}), 8 heads x 64 dimensions = 2 KB per token against the trunk's 114.7 KB. A draft step attends over the
  entries whose successor is decoded. Reading it for 8 draft steps costs about 14% of one trunk KV read at full length;
  with a 2,048-entry window, 4% at 8,192-token segments. It may run FP8 and non-deterministic kernels.</li>
<li><strong>Targets.</strong> The true tokens (hard labels), not the trunk's distribution: acceptance is equality with the truth.
  Output over the 32,768 fast tokens + escape (a token outside is a miss).</li>
<li><strong>Unroll.</strong> Chain started at every position of the packed row, D = 6 steps in training with the head's own states;
  inference runs to k = 16 (measured decay beyond depth 3 is shallow: 31%, 30%, 29%, 28% for the MLP head).</li>
<li><strong>Loss matched to the metric.</strong> Expected accepted length A = sum_j prod_{i&lt;=j} q_i(x_i). Its gradient puts the weight
  w_i = sum_{j&gt;=i} prod_{l&lt;=j} q_l(x_l) on log q_i(x_i). Train with L = -sum_i (eps + sg[w_i]) log q_i(x_i), eps = 0.1
  (plain CE keeps a signal where the prefix is unlikely). Depth 1 gets the largest weight, which is where rounds are lost.</li>
<li><strong>Start positions matched to deployment.</strong> Rounds start after misses. Give half of the loss weight to chains that
  start at positions following an n-gram miss (the loader replays the C drafter per unit on CPU and passes a mask) or
  where the trunk's own token loss exceeds 1 bit.</li>
<li><strong>Confidence and Delta.</strong> One temperature per depth fitted on validation; a scalar head regressing
  Delta = log2 p(x)/q(x) (Huber loss), used only if bridging is adopted.</li>
<li><strong>Chain, not tree.</strong> Rows cost 5% of a round each, tree masks are not available in batch-invariant mode, and a second
  candidate at depth 1 is better spent as bits (bridging) if at all.</li>
<li><strong>Draftable trunk.</strong> Add the head's loss to the trunk's LoRA gradient at weight 0.1 (DeepSeek's final MTP weight) in
  the main run only if E5 shows it: at least +5 points of depth-1 accuracy for at most +0.2% NTP bits.</li>
<li><strong>Combination with the n-gram at inference.</strong> Per position take the proposal with the higher calibrated confidence
  (n-gram: by match order and source recency; head: its own), stop on the cumulative threshold, k up to 16.</li>
</ul>
<h3 id=sec-6-7>6.7 Training setup, MFU plan and budget</h3>

<p>Reference: 5.3 GFLOP per token, 77.1K tokens/s per GPU, 2.2B tokens per node-hour at 42.3% MFU [R].</p>
<p><strong>Stage 0. De-risking experiments</strong> (<a href="#sec-6-8">Sec. 6.8</a>), 2.3 node-hours.</p>
<p><strong>Stage 1. Main run: trunk LoRA, one pass over 15B tokens</strong> (the 10 to 20B of report 02's next steps), with whichever of
these passed Stage 0:
- attention pattern (local / global masks from step 0; LoRA rank 64 everywhere, rank 128 on q, k, v, o of local layers);
- merged tokens: new embedding rows as a small trainable matrix next to the frozen tied embedding. Input row initialised
  to the mean of its parts, output logit computed as a second small GEMM; loss = -logit_true + logaddexp(lse_frozen,
  lse_new), with the fused CE kernel returning its log-sum-exp (a 50-line extension of <code>kernels.py</code>). Rows trained at
  10x the LoRA learning rate for the first 500 steps;
- the escape row (K + 1)-way CE on 2% of positions;
- the draft head's loss on 12.5% of positions (post-miss positions oversampled), weight 0.1 into the LoRA if E5 passed,
  else head-only gradients.
- FLOPs and MFU: the head adds per sampled chain step 0.15 GFLOP (MLP) + 0.13 (32,768-row output layer, forward and
  backward) + a slim attention pass over the row (under 1% of the trunk's attention), so 6 steps on 12.5% of positions add
  0.22 GFLOP per token (+4%), all dense GEMMs: MFU should not fall if the head's CE goes through the same quack kernel
  in one call over [positions x depth] and the chain is unrolled inside the compiled graph with static shapes (shifted
  views of the embedding tensor, no gathers). Local layers remove 1.2 GFLOP of attention per token; FA4 has the window +
  prefix mask, so those layers stay on FA4. Count the true (q, kv) pairs and the head in the MFU formula. Target: at
  least 42% MFU and 85K to 95K tokens/s per GPU [E]; profile 3 steps as every run does.
- Cost: 15B Qwen3 tokens are 10.7B merged tokens; at 2.2B x 1.2 per node-hour about <strong>4.1 node-hours</strong>; without merges
  and local layers 6.8.</p>
<p><strong>Stage 2. Head on the frozen final trunk, 2 to 3B tokens.</strong> Trunk forward only (2.1 GFLOP per token, no activations kept,
B 6 rows per GPU), head on 50% of positions x 6 steps (0.9 GFLOP per token): about 3.0 GFLOP per token, 135K tokens/s per
GPU at 42% MFU, 3.9B tokens per node-hour [E]: <strong>0.5 to 0.8 node-hours</strong>. Staged after Stage 1 because the head must be
fitted to the final hidden states; if joint training was used, this stage is a short polish.</p>
<p><strong>Stage 3. Checks in the real coder</strong>, 0.3 node-hours: merged checkpoint in vLLM, round trip and sha256 on the 2-input
subsets, unzip and zip timing at 512 / 2,048 / 8,192 with the new drafter against v4 in the same job (AGENTS.md rules),
then the full 1 MB benchmark.</p>
<p>Layer-drop distillation, if ever run: train the student on the data with plain CE (the target is the data's
cross-entropy, and 128B tokens are available), optionally plus an MSE on the final hidden state against the full model on
10% of positions (the LM head is shared, so matching hidden states matches logits without any vocabulary-sized op).
Teacher forward adds 2.1 GFLOP per token; not in the budget.</p>
<div class=wide><table id=tab-21><caption><b>Table 21.</b> Training stages of the proposed run and their cost in H100 node-hours (estimates).</caption>
<thead>
<tr>
<th>stage</th>
<th>what</th>
<th>node-hours [E]</th>
</tr>
</thead>
<tbody>
<tr>
<td class=num>0</td>
<td>experiments E0 to E5</td>
<td class=num>2.3</td>
</tr>
<tr>
<td class=num>1</td>
<td>main run, 15B tokens</td>
<td>4.1 to 6.8</td>
</tr>
<tr>
<td class=num>2</td>
<td>head, 2 to 3B tokens</td>
<td>0.5 to 0.8</td>
</tr>
<tr>
<td class=num>3</td>
<td>coder checks and benchmark</td>
<td class=num>0.3</td>
</tr>
<tr>
<td></td>
<td>total</td>
<td>7.2 to 10.2</td>
</tr>
</tbody>
</table></div>
<h3 id=sec-6-8>6.8 Experiments, ranked by information per node-hour</h3>

<div class=wide><table id=tab-22><caption><b>Table 22.</b> De-risking experiments ranked by information per node-hour: cost, what each decides, and its pass criterion.</caption>
<thead>
<tr>
<th>#</th>
<th>experiment</th>
<th>cost</th>
<th>decides</th>
<th>pass criterion</th>
</tr>
</thead>
<tbody>
<tr>
<td>E0</td>
<td>Confidence stop + k 16 in the real coder (n-gram only, order-based confidence), v4 at 8,192 and 2,048, 2-input subsets; also spec8 against spec16 for the v3 row cost</td>
<td>1 GPU, 30 min (0.06 node-h)</td>
<td>the row-cost model behind every estimate here; whether vLLM runs per-request draft lengths; ships a 1.1x to 1.17x gain with identical bytes</td>
<td>measured speed-up within 5 points of <a href="#tab-14">Table 14</a></td>
</tr>
<tr>
<td>E1</td>
<td>Engine gate for local / global: pilot checkpoint with <code>layer_types</code> alternating (window 512), no training; round trip, ms per step at 8,192</td>
<td>1 GPU, 20 min (0.04)</td>
<td>whether windows reduce KV reads in batch-invariant vLLM and stay exact; with or without sinks</td>
<td>round trip passes; step at least 1.3x faster</td>
</tr>
<tr>
<td>E2</td>
<td>Head bake-off on the frozen pilot: (a) MLP (reference, 44%), (b) + slim memory with a tuned learning rate and shuffled batches, (c) + n-gram proposal input, (d) + accept-weighted loss and post-miss starts; 150M streamed tokens each (5x the probes here); evaluate with <code>sim.py</code> (tokens per round, rel. time, bridging curve) on PairLogsLong, SWE-chat, valmix, enwik8</td>
<td>4 x 1 GPU x 45 min (0.4)</td>
<td>the head architecture; whether a learned head is worth shipping; whether bridging is worth a format change</td>
<td>depth-1 top-1 at least 60%, hybrid at least 1.3x over n-gram + stop; bridging: 1.3x fewer rounds for at most 3% bytes</td>
</tr>
<tr>
<td>E3</td>
<td>Healing: LoRA, 300M tokens each from the pilot: continue (reference), odd layers window 512 with sinks, the same without sinks, lower-biased local pattern, KV heads 8 to 4, drop layers 12-15</td>
<td>6 x 1 GPU x 70 min (0.9)</td>
<td>which structural change enters the main run</td>
<td>at most 2% ratio loss on the report 01 agent-log sets for at least 1.4x per step</td>
</tr>
<tr>
<td>E4</td>
<td>Merged tokens: 4,096 merges, embedding init as in Stage 1, 300M-token equivalent against the reference of E3</td>
<td>1 GPU x 70 min + CPU retokenisation (0.15)</td>
<td>whether bits per byte hold with the new tokens; token count on v4's residual</td>
<td>ratio change at least -0.5%</td>
</tr>
<tr>
<td>E5</td>
<td>Joint head loss into the LoRA: weight 0, 0.1, 0.3; 300M tokens each</td>
<td>3 x 1 GPU x 80 min (0.5)</td>
<td>joint or staged; the fallback if E2's best frozen-trunk head stays under 55%</td>
<td>+5 points depth-1 accuracy for at most +0.2% bits</td>
</tr>
</tbody>
</table></div>
<p>E0 and E1 first (0.1 node-hours together, no training). E2 next: it is the gate for the whole speculative line. E3 and
E4 can run on the same node side by side. E5 runs if E2 picks a head or if its best head is close (45% to 60%). Total
2.05 node-hours plus slack.</p>
<h3 id=sec-6-9>6.9 Risks</h3>

<ul>
<li><strong>Determinism.</strong></li>
<li>Exact acceptance: none added; the head is outside the format. Keep it that way in the first version.</li>
<li>Local windows: prefill and decode must apply the same window per layer bit-identically; report 01b ran sliding
    windows in zip only. E1 is the gate. FP8 KV failed for exactly this kind of asymmetry.</li>
<li>Two-level head: zip and unzip must slice the same rows and build the CDF from the same integers; the escape path
    renormalises over the remaining rows with the same block sums; the slice must be a batch-invariant GEMM.</li>
<li>Merges: a pure function of the token ids, applied before segmentation and dedup; the table goes into the fingerprint.</li>
<li>Bridging (if adopted): the head, its kernels, the drafter's tables and the round boundaries become format. The
    batch-scope n-gram tables are racy and scheduling dependent, so only a segment-local or strictly ordered scope can be
    used, which costs draft quality; vLLM preemption or chunked prefill must not change a segment's round sequence.</li>
<li>A fine-tuned model is a new format version in any case (FP8 quantisation at load is part of the fingerprint).</li>
<li><strong>The head may not get close to the model's top-1.</strong> Three probes gave 36% to 44% at depth 1. If neither a longer
  trained memory head nor joint training reaches about 60%, the learned head is worth about 1.05x to 1.1x over the stop
  rule and should be dropped; the plan then rests on E0, E3 and E4, which do not depend on it.</li>
<li><strong>Healing may not recover the local / global pattern</strong>, or only with sinks that the engine cannot provide. Fallbacks:
  KV heads 8 to 4, or the lower-layers-only pattern.</li>
<li><strong>Cost model.</strong> The 5% per row is from a v1 job; if rows are cheaper in v3 the stop rule gains less and longer drafts
  gain more. E0 measures it.</li>
<li><strong>Simulator approximations.</strong> HF bf16 instead of the exact engine; lockstep n-gram scope with chained one-step
  predictions (10% above <code>spec_sim</code>'s copy rule on tokens per round); in-sample confidence calibration; 2 PairLogsLong
  sessions. Relative comparisons are more reliable than absolute tokens per round.</li>
<li><strong>General text.</strong> Merges and the fast vocabulary are fitted to agent logs: enwik8 keeps 90% of its tokens and would see
  more escapes; check Loghub and enwik8 in E4 and keep FineWeb-Edu at 20%.</li>
<li><strong>MFU.</strong> The head adds small kernels and a second CE; if it is not fused into the compiled graph, tokens/s can fall by
  more than its 4% of FLOPs. Profile in E5 before the main run.</li>
</ul>'''


def main():
    if "--collect" in sys.argv or not BENCH.exists():
        collect()
    OUT.write_text(render(json.loads(STATS.read_text()), json.loads(BENCH.read_text())))
    print("wrote", OUT)
    subprocess.run([sys.executable, str(ROOT / "reports" / "make_index.py")], check=True)


if __name__ == "__main__":
    main()
