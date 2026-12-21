"""The chain of changes from the first GPU version to ilogs-gpu-v19 and later (STEPS, built with S), and the per-GB points
they are measured on (load_points). Used by data/benchmarks/sec3_overview.py (report 01 Sec. 3, report 00 Fig. 3's
accounting). Moved here from ilogs/report_04.py when report 04 was deleted (user, 2026-12-13).

Sources: research/compress/ilogs_research/versions.py (the chain of changes and their A/B evidence, condensed into STEPS), the per-GB points of
data/benchmarks/results/v15_gb/bench.jsonl via data/benchmarks/long_bench_table.py (v15.4 and later, read live) and Fig. 2a's
hover titles in reports/01_runs.html (v1 to v14.1, per-input estimates).
"""
import html, json, math, os, re, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
R01 = os.path.join(ROOT, "reports", "01_runs.html")
SUBTUNE = os.path.join(ROOT, "data", "benchmarks", "results", "subset_tune")
W = {"enwik8": 0.25, "pairlogs": 0.75}  # Fig. 2a weights (long_bench_table.PART_W)
V19_CURVE_JOBS, V19_GB1_JOBS = "2677990-94", "2677995-96"

CATS = ["model", "training", "engine kernels", "speculation", "preprocessing", "archive format", "CPU overlap", "segment length"]
CAT_NOTE = {
    "model": "architecture of the coder model: fewer layers, windows, integer format, vocabulary (each healed)",
    "training": "more or better training of the same architecture (longer heals, new data mix, teacher)",
    "engine kernels": "same bytes, faster GPU code: own engine, Triton/CUDA kernels, epilogues, packed head",
    "speculation": "speculative unzip: drafts, gating, row budget, corpus index",
    "preprocessing": "text transforms before the model: copies, hoist, side streams, line numbers, token pairs, copy hints",
    "archive format": "the per-GB archive itself: whole-chunk copies, vocabulary mask, splice markers, per-archive tuning",
    "CPU overlap": "host work overlapped with the GPU or vectorized (same bytes)",
    "segment length": "operating point on the ratio / time curve, not a new method",
}


def wavg(pl, en):
    return W["pairlogs"] * pl + W["enwik8"] * en


# ---- the chain. Each step goes from one per-GB point (version, segment) to the next; the steps telescope, so the
# per-category sums add up to the total. cats[0] is the primary category; it gets the ratio change and whatever time change
# is left after the secondary items, which carry their own A/B-measured time factors (unzip, zip: new time / old time).
# "measured" condenses the comment of the version in research/compress/ilogs_research/versions.py (or report 01b Table 0b) at the time it was cut.
def S(ver, frm, to, cat, change, measured, sub=(), date=""):
    return dict(ver=ver, frm=frm, to=to, cat=cat, change=change, measured=measured, sub=list(sub), date=date)


STEPS = [
    S("v2", ("v1", 8192), ("v2", 8192), "speculation", "speculative unzip with n-gram drafts where faster, no padding steps, host batching, sparse masks, equal simulated rounds (n3)",
      "same bytes as v1 at n3 = 0 (report 01b Sec. 7: N1-N3, ZN2)", date="12-04"),
    S("v3", ("v2", 8192), ("v3", 8192), "engine kernels", "Triton CDF kernels, zip bounds kept on the GPU, range decoder and n-gram drafter on the GPU",
      "same bytes as v2; no zip or unzip step waits for the host"),
    S("v4", ("v3", 8192), ("v4", 8192), "preprocessing", "dedup: long repeats become copies (LZMA streams) before segmentation",
      "fewer tokens for the model; model unchanged"),
    S("v5", ("v4", 8192), ("v5", 8192), "preprocessing", "hoist (long JSON string values decoded, after the structure), columnar copies, lighter framing, one coder call per step",
      "same model; ratio up on JSON logs"),
    S("v6", ("v5", 8192), ("v6", 8192), "model", "ilogs-lm-0.01: 12-layer prune of Qwen3-0.6B-Base, fine-tuned on agent logs and healed by distillation; copies 48/192",
      "plain unzip 1.8-2.1x faster than v5; ratio PairLogsLong -4 to -10%, enwik8 -15%"),
    S("v7", ("v6", 8192), ("v7", 8192), "model", "ilogs-lm-0.02: the same recipe with 14 layers", "finetune job 2661480; results/v6_full"),
    S("v8", ("v7", 8192), ("v8", 8192), "engine kernels", "own engine without vLLM: Triton kernels with fixed tiles, FP8 KV cache, one CUDA graph per unzip step",
      "ratio within 0.1% of v7; unzip 1.58-2.24x faster without speculation, up to 2.9x with it; zip 0.63-1.17x; 2 s start vs 40 s"),
    S("v9", ("v8", 8192), ("v9", 8192), "model", "ilogs-lm-0.03: 18 layers, 15,000 steps on units up to 32K with distillation and QAT; drafts per step chosen at run time",
      "keeps gaining past 16K (lm-0.02 collapses there); segments to 32K", date="12-07"),
    S("v10", ("v9", 8192), ("v10", 8192), "model", "14 of 18 layers windowed at 1,024 keys + 4 sinks (healed 3,000 steps)",
      "exact on the engine (0 of 4,804 rows differ); results/v10_full", date="12-08"),
    S("v11", ("v10", 8192), ("v11", 8192), "model", "20-layer hybrid (16 windowed) healed 12,000 steps with Python code added",
      "held-out bits vs v10: agent -1.6% / -1.3% (8K / 32K), Python -3.9%"),
    S("v12", ("v11", 8192), ("v12", 8192), "engine kernels", "integer model and engine (int8 K/V and GEMM inputs): the same bits on any device; zip calls of 2,048 rows",
      "same job vs v11: ratio -0.07% enwik8, +0.04% PairLogs; unzip 1.11-1.19x and zip 1.45-1.53x v11's time (the price of exactness)"),
    S("v13", ("v12", 8192), ("v13", 8192), "engine kernels", "faster integer engine: zip calls of 16,384 rows, int8 GEMM tiles, parallel tokenization, batched detokenization",
      "same bits as v12; tokenization 3.5-4x faster"),
    S("v14", ("v13", 8192), ("v14", 8192), "model", "int-v3 model: pruned vocabulary, tied int8 head, int8 queries (10,000-step heal)",
      "vs v13: ratio +0.2 to +0.5%, zip -12 to -16%, unzip -6 to +6.5% (results/v14_full)"),
    S("v14.1", ("v14", 8192), ("v14.1", 8192), "training", "full Qwen vocabulary restored, heal with system logs added",
      "vs v14: ratio +0.02 to +0.15%, zip +2-3%, unzip -0.2 to +2%"),
    S("v15-v15.4", ("v14.1", 8192), ("v15.4", 8192), "archive format", "one archive per GB: copies of 64+ tokens over the whole chunk, vocabulary bitmap, splice marker after each hole (model healed 5,000 steps with holes)",
      "64 MB: AgentTrove 23.68 to 26.02, SWE-smith 36.01 to 44.24 (v15); CLP +1.7% (mask), +7.5% (marker). Also the switch from per-input to per-GB estimates", date="12-09"),
    S("v15.4 32K", ("v15.4", 8192), ("v15.4", 32768), "segment length", "back to 32K segments (the long model's best ratio)",
      "v15.4-s16k vs 32K held-out: ratio -4 to -5% for -28 to -32% unzip time"),
    S("v16-v16.3", ("v15.4", 32768), ("v16.3", 32768), "archive format", "per-archive norm gains: 47K norm-gain values tuned on a 16 MB sample at zip time and stored in the header (lr 1.2e-2)",
      "22 held-out chunks: -11.0% bits byte-weighted (syslog -16.6%, agent -1.7%); about 2.4 GPU-min of tuning per GB"),
    S("v16.4-v16.7", ("v16.3", 32768), ("v16.7", 32768), "model", "shorter windows, each healed 2,500 steps: lower layers 512 then 256, global layers 1 and 8 windowed at 8,192, 4,096, then 2,048",
      "same-job steps: unzip -4.5 to -6.6% (2667935), -1 to -16% (2668304-05), -5 to -9% (2668411-12), -6 to -10% (2668496-97); ratio -0.1 to -0.7% each", date="12-10"),
    S("v16.8", ("v16.7", 32768), ("v16.8", 32768), "training", "7,500-step consolidation heal of the v16.7 model",
      "ratio +0.6 to +0.9%, same speed (2668957-58)"),
    S("v16.8 8K", ("v16.8", 32768), ("v16.8", 8192), "segment length", "the 8K fast line", "vs 16K: unzip 1.25-1.34x faster, zip -8 to -9%, ratio -5% (2669119-20)"),
    S("v16.8w", ("v16.8", 8192), ("v16.8w", 8192), "model", "healed at 8K with global layers 1 and 8 at 1,024",
      "unzip -2 / -4%, zip -2%, ratio -0.2% (2669587-88)"),
    S("v16.8w-l18", ("v16.8w", 8192), ("v16.8w-l18", 8192), "model", "18 layers (two dropped, 5K + 7.5K heals)",
      "unzip -5 to -6%, zip -6 to -7%, ratio -2.5% agent, -0.8% logs (2669101-02)"),
    S("gating", ("v16.8w-l18", 8192), ("v16.8w-l18-g", 8192), "speculation", "speculation gating: a global budget of verified rows per step, given to the drafts with the highest calibrated P(accept); depth 7",
      "steady unzip +6.5% at 8K (2669813), +9% at 4K (2669892); same bytes"),
    S("4K", ("v16.8w-l18-g", 8192), ("v16.8w-l18-g", 4096), "segment length", "4K segments become the default of the fast line",
      "8K to 4K: unzip -17 to -18%, ratio -4.5% (Table 0b row 2)"),
    S("v17.0-l14", ("v16.8w-l18-g", 4096), ("v17.0-l14-g", 4096), "model", "14 layers (four more dropped, 8K heal)",
      "+6.0% / +3.3% bits vs the 18-layer model (agent / syslog)"),
    S("v17.1", ("v17.0-l14-g", 4096), ("v17.1", 4096), "model", "v20l14: 14 layers from the agent-heavy l14a, static integer shifts, block-wise down GEMM (7.5K heal); CPU draft tables",
      "CPU drafts +2.8% steady over gating (2669893); bits +3.1 to +3.3% vs v18wd_long", sub=[("speculation", 1 / 1.028, 1.0)]),
    S("v17.1p", ("v17.1", 4096), ("v17.1p", 4096), "engine kernels", "packed vocabulary: head, CDF and decode over the archive's present ids only",
      "steady unzip +6.0% PairLogs, +5.3% enwik8; zip GPU -11 to -14%; same ratio (2671188/360/453)"),
    S("v17.3m-v17.4", ("v17.1p", 4096), ("v17.4", 4096), "model", "windows mostly 256, then all 256, then six at 128 with the two global layers at 2,048 (5K heals)",
      "unhealed steady unzip 1.19x / 1.29x / 1.38x; healed bits +0.63% / +1.62% / +2.74% vs v20l14"),
    S("v17.4q", ("v17.4", 4096), ("v17.4q", 4096), "speculation", "corpus n-gram index drafts (480 MB decoder-side table, not in the archive) and the fused gated step (10 Triton kernels)",
      "index: steady +3.0% PairLogs, +1.8% enwik8 (2672562); fused step +4.0% / +3.6% (2672637); same archives",
      sub=[("engine kernels", 1 / (1 + wavg(0.040, 0.036)), 1.0)]),
    S("v17.5", ("v17.4q", 4096), ("v17.5", 4096), "model", "v26s10 windows: locals 64 / 128, global layers at 1,024 and 2,048 (5K heal); KV 35 GB, about 2,000 slots",
      "steady unzip +12.0%, ratio -2.0% vs v17.4q (2673243)", date="12-11"),
    S("v17.5f", ("v17.5", 4096), ("v17.5f", 4096), "preprocessing", "typed-field side streams (timestamps, hex / UUIDs, random API ids in LZMA streams) and GB copies of 48 / 128 tokens",
      "fields: PairLogs unzip -13%, zip -12%, ratio -0.14% (2673143); syslog unzip -51%, ratio +8.4%; copies: unzip -2.2%, ratio +0.66% (2673040)"),
    S("v17.6", ("v17.5f", 4096), ("v17.6", 4096), "preprocessing", "token pairs: a shared 4,096-pair dictionary with trained rows (one step per common pair), 4,096-event segments; no corpus index; remeasured with int32 GEMM epilogues",
      "pairs: unzip -14% PairLogs, -8% enwik8, ratio -1.9 / -2.3% (2673510); GEMM epilogues: steady +8.3% / +8.0%, zip GPU -11% (2674951-52)",
      sub=[("engine kernels", 1 / (1 + wavg(0.083, 0.080)), 0.92)]),
    S("v18.1", ("v17.6", 4096), ("v18.1", 4096), "preprocessing", "line-number prefixes removed into a side stream (lnum2); extra-row budget 0.5 per slot (gate_k)",
      "lnum2: PairLogs unzip -9%, ratio +2.2% (2675354); gate_k 0.5: steady +2.2% PairLogs, +5.7% enwik8 (2675353)",
      sub=[("speculation", 1 / (1 + wavg(0.022, 0.057)), 1.0)]),
    S("v18.2", ("v18.1", 4096), ("v18.2", 4096), "engine kernels", "exact attention kernels: one-pass kernel for the local layers, rounding division by one float64 reciprocal",
      "steady unzip +22.9% / +22.6%, zip about -2%, same bytes (2675584)"),
    S("v18.3", ("v18.2", 4096), ("v18.3", 4096), "model", "v27g: the two global windows halved to 512 and 1,024 (5K heal); 2,449 slots",
      "steady +13.8% / +11.1%, ratio -2.6% PairLogs, -0.2% enwik8 (2676034)"),
    S("v18.4", ("v18.3", 4096), ("v18.4", 4096), "engine kernels", "re-tiled local attention kernel (a window tile of exactly W keys)",
      "steady +7.5% / +7.6%, same bytes (2676234)"),
    S("v18.5-v18.6", ("v18.4", 4096), ("v18.6", 4096), "CPU overlap", "CPU work overlapped or vectorized: numpy detokenizer, parallel hoist and tokenize, streaming unzip, one zip call build, pipelined unzip chunks",
      "PairLogs zip 156 to 141 s, unzip 71.4 to 67.7 s per 64 MB (2676346); v18.6 zip -9.4% / -7.2% (2676833); real 1 GB enwik9 zip 16.2 to 14.6 min"),
    S("v18.7", ("v18.6", 4096), ("v18.7", 4096), "engine kernels", "zip kernels: q/k norm and RoPE in int32, o requant fused into attention",
      "zip GPU -5.3% / -5.7%, unzip within 0.2% (2676820)"),
    S("v18.8", ("v18.7", 4096), ("v18.8", 4096), "training", "v28q: 15,000 more steps, new seed, mix 50% agent / 20% syslog / 30% general",
      "Fig. 2a-weighted bits -1.99% at 4K vs v27g", date="12-12"),
    S("v18.9", ("v18.8", 4096), ("v18.9", 4096), "model", "per-KV-head windows (report 01c Sec. 8): 4 of 8 KV heads of the two long layers short, locals 53 / 117 (2.5K heal)",
      "unhealed steady +12.9% / +12.3% (2677577); healed bits +0.49% vs control"),
    S("v18.10", ("v18.9", 4096), ("v18.10", 4096), "speculation", "row budget gate_k 0.25; int32 gate-up requant epilogue",
      "gate_k: steady +0.6% PairLogs, +5.3% enwik8 (2677652); epilogue: zip GPU -2.5% (2677657); same archives",
      sub=[("engine kernels", 1.0, 0.975)]),
    S("v18.11", ("v18.10", 4096), ("v18.11", 4096), "training", "5K heal of the per-KV-head split (short heads at 245) with v28q itself as teacher",
      "bits +0.04% vs v28q (the 2.5K heal: +0.43%)"),
    S("v18.12", ("v18.11", 4096), ("v18.12", 4096), "preprocessing", "zip-time copy hints (measured-price DP over copies), gated: skipped when few events could gain",
      "PairLogs ratio +2.0%, unzip -2.6%, zip +10.8% (2677671); enwik8 skipped; 1 GB enwik9 zip +20 s"),
    S("v18.13", ("v18.12", 4096), ("v18.13", 4096), "training", "kvw16_B: 2.5K more heal steps on 16K-event rows",
      "bits -0.06% / -0.09% / -0.21% at 4K / 8K / 16K"),
    S("8K", ("v18.13", 4096), ("v18.13", 8192), "segment length", "8K segments (the 13x end of the curve)", "Fig. 2a curve points"),
    S("v19", ("v18.13", 8192), ("v19", 8192), "archive format", "per-archive norm-gain tuning dropped: zip is reproducible, no tuning pass",
      "v18.11 ablation: ratio -2.1% at every segment, same zip time (Fig. 2c, in-sample); out of sample the tuning was worth about 0.3% bits on PairLogs, 3% on enwik8"),
    S("16K", ("v19", 8192), ("v19", 16384), "segment length", "16K segments, v19's default", "v18.13 at 16K: 13.6 min zip, 15.0 min unzip at 12.55 (tuned)"),
]
PROXY = {("v19", 8192): (("v18.11-no-gains", 8192), ("v18.11", 8192))}  # used while v19's own point is pending: v18.13 x (no-gains / tuned)
REF_ROWS = {"v14.1": "v14.1", "v16-v16.3": "v16.3", "v17.6": "v17.6", "v18.2": "v18.2", "v19": "v19"}


# ---- per-GB points ----
def tmin(s):
    v, u = s.replace(",", "").split()
    return float(v) * {"h": 60, "min": 1, "s": 1 / 60}[u]


def points_fig2a():
    """v1 to v14.1 from the hover titles of report 01 Fig. 2a (per-input 1 MB containers scaled to 1 GB; rounded there)."""
    s = open(R01, encoding="utf-8").read()
    f = s[s.find("id=fig-2a"):s.find("id=fig-2b")]
    out = {}
    hidden = os.path.join(ROOT, "data/benchmarks/results/fig2a_hidden_titles.json")  # series Fig. 2a no longer draws (v14.1, ...)
    extra = json.load(open(hidden)) if os.path.exists(hidden) else []
    for t in re.findall(r"<title>(.*?)</title>", f, re.S) + extra:
        t = html.unescape(t)
        m = re.match(r"ilogs-gpu-(v1(?:4\.1)?|v\d+)[:\s(]", t)
        g = re.search(r"([\d,]+)(?: seg\.)?: ratio ([\d.]+), zip about ([\d.,]+ (?:h|min|s)) and unzip about ([\d.,]+ (?:h|min|s)) per GB", t)
        if m and g:
            v = m[1]
            if v.startswith("v15") or v.startswith("v16") or v.startswith("v17") or v.startswith("v18"):
                continue
            out.setdefault((v, int(g[1].replace(",", ""))), (float(g[2]), tmin(g[3]), tmin(g[4]), "fig2a"))
    return out


def points_gb():
    """v15.4 and later from the GB bench rows (long_bench_table.gb_points; current estimator), both parts required."""
    cwd = os.getcwd()
    os.chdir(ROOT)
    sys.path.insert(0, os.path.join(ROOT, "data", "benchmarks"))
    try:
        import long_bench_table as L
        P = L.gb_points(L.load_v15())
    finally:
        os.chdir(cwd)
    old = {"v154gb": "v15.4", "v154l14gb": "v15.4-l14", "v154l14agb": "v15.4-l14a", "v161gb": "v16.1"}
    out = {}
    for (kind, label), d in P.items():
        if set(d) != set(W):
            continue
        r, z, u = L.wmean(d)
        if kind in old:
            v, seg = old[kind], int(label.split()[-1].replace(",", ""))
        else:
            m = re.match(r"^(v\S+?)(-short-window-model)? (\d+)K$", label)
            if not m:
                continue
            v, seg = m[1].replace("-long-window-model", "L"), int(m[3]) * 1024
        out[(v, seg)] = (r, z / 60, u / 60, "gb", {p: d[p][:3] for p in d})
    return out


def load_points():
    P = points_fig2a()
    P.update(points_gb())
    return P
