#!/usr/bin/env python3
"""Generate research/hutter_prize/reports/01_runs_hutter.html (never hand-edit the HTML): handoff writeup of the Hutter Prize
work on fx2-cmix-T (reproduction, every idea tried to shrink S and its measured effect, the tooling, and what to do next).

Inputs, all in research/hutter_prize/results/: scratch.jsonl (train_scratch.py; data-5 runs and the whole-stream s06 runs W16_*),
score.jsonl (score_model.py: whole-stream / data-5 scores of upstream checkpoints and of the qat_train.py runs), qat.jsonl
(qat_train.py), eval.jsonl (eval_model.py), cpp_check.json, bench.jsonl, qat_bench.jsonl, profile_*.txt, prize_rules.json,
replay.jsonl (cmix replays); plus the data-5 fine-tunes in /data20/chandan.singh/hutter/runs/data-5/*/ and the build in
/data20/chandan.singh/hutter/build/fx2-cmix-T/run.  Reruns research/compress/reports/make_index.py.
Run:  python3 research/hutter_prize/report_01.py
"""
import glob, hashlib, json, math, os, re, statistics, subprocess, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "reports"))
import arch_figure  # noqa: E402  (reports/arch_figure.py)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import neif2_table  # noqa: E402  (cmix-neif 2.0 section, Table N1)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))  # repo root
RES = os.path.join(HERE, "results")
H = "/data20/chandan.singh/hutter"
OUT = os.path.join(HERE, "reports/01_runs_hutter.html")
UP_COMMIT = "83f2603f3f7751da5f429fd32669807eb8510494"
REC = dict(S=100_424_672, archive=96_996_198, hours=37, writeup_loss=0.911)
FULL_TOKENS, FULL_ARTICLES, FULL_PRED = 586_459_020, 243_427, 586_215_331
LN2 = math.log(2)
MB = FULL_PRED / LN2 / 8 / 1e6  # MB of code per nat/token over the whole stream
CPU_LIMIT = 1.4
GROUPS = [
    ("Weight sharing", ["u6x2", "u6x2i", "u4x3", "u8x2"]),
    ("Extra loop compute, no new weights", ["u12p2", "u12p4", "u12p4m", "u12p4f", "u12x2"]),
    ("Per-pass adapters", ["u12p4_a64", "u12p4_a256", "u12x2_a64", "base12_a64"]),
    ("More distinct layers", ["base16"]),
]
DESC = {
    "base12": "12 blocks (record)", "u6x2": "6 blocks x2 (0-5, 0-5)", "u6x2i": "6 blocks, each twice (0,0,1,1,..)",
    "u4x3": "4 blocks x3", "u8x2": "8 blocks x2", "u12p2": "12, then 10-11 again", "u12p4": "12, then 8-11 again",
    "u12p4m": "0-7, 4-7 again, 8-11", "u12p4f": "0-3, then all 12", "u12x2": "12 blocks x2",
    "u12p4_a64": "u12p4 + rank-64 adapters", "u12p4_a256": "u12p4 + rank-256 adapters",
    "u12x2_a64": "u12x2 + rank-64 adapters", "base12_a64": "12 blocks + rank-64 adapters", "base16": "16 blocks",
    "base12_e32": "12 blocks, 32 epochs", "base12_e128": "12 blocks, 128 epochs", "base12_e256": "12 blocks, 256 epochs",
    "W16_u12p4": "12, then 8-11 again", "W16_u12p4_a256": "12, then 8-11 again + rank-256 adapters",
    "W16_u12p3k_a64": "12, then 8-10 again + rank-64 adapters (15 evaluations)", "W16_base12_a64": "12 blocks + rank-64 adapters",
    "W16_base16": "16 blocks", "W16_mlp1536": "MLP 1536 hidden units (no pruning)",
    "W16_mlp1536_p1": "MLP 1536, pruned to 768 at 50% of training", "W16_mlp1536_p8": "MLP 1536, pruned to 768 in 8 rounds (25% to 62.5%)",
}
QAT_DESC = {
    "q03_ctrl": "from q02_e16_lrh, 4 epochs, 15 levels (control)", "q03_mlp11": "MLP 11 levels", "q03_mlp9": "MLP 9 levels",
    "q03_mlp7": "MLP 7 levels (3-bit)", "q03_all11": "all 11 levels", "q03_all9": "all 9 levels", "q03_all7": "all 7 levels (3-bit)", "q03_all31": "all 31 levels (wider)", "q03_all31c": "all 31 levels, latents clamped to the 15-level range first",
    "q01_ctrl": "4 epochs", "q01_ctrl_e8": "8 epochs", "q02_e16": "16 epochs", "q02_e8_lrh": "8 epochs, lr / 2",
    "q02_e16_lrh": "16 epochs, lr / 2", "q01_lr4x": "4 epochs, lr x 4", "q02_e8_lr2x": "8 epochs, lr x 2",
    "q01_d05": "4 epochs, distill 0.5", "q01_d10": "4 epochs, distill 1.0", "q01_d05_lr4x": "4 epochs, distill 0.5, lr x 4",
    "q02_e8_d025": "8 epochs, distill 0.25", "q02_e8_d05": "8 epochs, distill 0.5", "q02_e16_d025": "16 epochs, distill 0.25",
    "q02_e16_d05": "16 epochs, distill 0.5", "q01_emb8": "4 epochs, 8-bit embeddings", "q01_emb8_d05": "4 epochs, 8-bit embeddings, distill 0.5",
}
QAT_GROUPS = [("Training length and learning rate", ["q01_ctrl", "q01_ctrl_e8", "q02_e16", "q02_e8_lrh", "q02_e16_lrh", "q01_lr4x", "q02_e8_lr2x"]),
              ("Distillation from the bf16 model (loss = (1 - a) CE + a KL)", ["q01_d05", "q01_d10", "q01_d05_lr4x", "q02_e8_d025", "q02_e8_d05", "q02_e16_d025", "q02_e16_d05"]),
              ("8-bit embedding and unembedding (more weight bytes)", ["q01_emb8", "q01_emb8_d05"]),
              ("Fewer weight levels: 4 more epochs from the best checkpoint (q02_e16_lrh) with 11, 9 or 7 levels, MLP only or all int4 sites",
               ["q03_ctrl", "q03_mlp11", "q03_mlp9", "q03_mlp7", "q03_all11", "q03_all9", "q03_all7", "q03_all31", "q03_all31c"])]


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []


def now():
    return subprocess.run(["date", "+%Y-%m-%d %H:%M"], capture_output=True, text=True,
                          env={**os.environ, "TZ": "America/New_York"}).stdout.strip()


def dd(x, fmt="{:+.4f}", good_low=True):
    cls = "pos" if (x < 0) == good_low and x != 0 else ("neg" if x != 0 else "")
    return f'<span class="dd {cls}">({fmt.format(x)})</span>'


def col(x, fmt="{:+.2f}", good_low=True):
    cls = "posb" if (x < 0) == good_low and x != 0 else ("negb" if x != 0 else "")
    return f'<b class="{cls}">{fmt.format(x)}</b>'


def net(r, b):
    """change of S at the contest's scale (MB): code + weights (int4 = 0.5 B per parameter, in compressor and archive)"""
    dn = r["nats_per_token"] - b["nats_per_token"]
    w = (r.get("params_total_final", r["params_total"]) - b.get("params_total_final", b["params_total"])) / 1e6  # pruned runs: final size
    return dn, dn * MB, w, dn * MB + w


def cpu(r, b):
    """transformer CPU time relative to the record: matrix weights used per token (every layer evaluation)"""
    return r["matmul_weights_used_per_token"] / b["matmul_weights_used_per_token"]


def build_info():
    d = f"{H}/build/fx2-cmix-T/run"
    parts = {f: os.path.getsize(f"{d}/{f}") for f in ["cmix_orig", "comp_dict", "comp_order", "comp_tfweights", "header.dat"]}
    return os.path.getsize(f"{d}/cmix"), hashlib.md5(open(f"{d}/cmix", "rb").read()).hexdigest(), parts


def profile_breakdown(path):
    cats = {"KDA": r"chunk_kda|chunk_gated_delta|recompute_w_u|l2norm|chunk_gla|kda", "matmuls": r"nvjet|gemm|cutlass|xmma|splitK",
            "conv1d": r"causal_conv1d", "flash-attn": r"flash::|flash_fwd|flash_bwd",
            "elementwise": r"triton_|elementwise|vectorized|reduce"}
    tot = {k: 0.0 for k in cats}; allk = 0.0
    for line in open(path):
        if line.startswith("CPU self time"):
            break
        p = re.split(r"\s{2,}", line.strip())
        if len(p) < 10 or p[2] != "0.000us" or re.search(r"DistributedDataParallel|Compiled Region|ProfilerStep", p[0]):
            continue
        t = p[6]
        v = float(re.sub(r"[a-z]+$", "", t)) * (1e-3 if t.endswith("us") else 1.0 if t.endswith("ms") else 1e3)
        allk += v
        for k, rx in cats.items():
            if re.search(rx, p[0]):
                tot[k] += v; break
    tot["other"] = allk - sum(tot.values())
    return allk / 2, {k: v / 2 for k, v in tot.items()}


def finetune_runs():
    out = []
    for mj in sorted(glob.glob(f"{H}/runs/data-5/loop_*/model.json")):
        m = json.load(open(mj))
        tr = jl(os.path.join(os.path.dirname(mj), "train.jsonl"))
        m["name"] = os.path.basename(os.path.dirname(mj))
        m["gate"] = tr[-1].get("gate_abs_mean") if tr else None
        out.append(m)
    return out


def same_math(r):
    d = r["rel_loss_diff"]
    return "yes" if abs(d) < 2e-4 else f"<b class=negb>no</b> (loss {100*d:+.1f}%)"


def render():
    allR = {os.path.basename(r["out"]): r for r in jl(f"{RES}/scratch.jsonl")}
    R = {k: v for k, v in allR.items() if not k.startswith(("smoke", "W16"))}  # data-5 runs
    W = {k: v for k, v in allR.items() if k.startswith("W16")}                 # whole-stream s06 runs
    b = R["base12"]
    ev = {r.get("tag"): r for r in jl(f"{RES}/eval.jsonl")}
    d5, full = ev["base-data5"], ev["base-full"]
    cpp = json.load(open(f"{RES}/cpp_check.json"))
    size, md5, parts = build_info()
    sc = {r["tag"]: r for r in jl(f"{RES}/score.jsonl")}
    Q = {os.path.basename(r["out"]): r for r in jl(f"{RES}/qat.jsonl")}
    for f in glob.glob(f"{H}/runs/qat/q0*/result.json"):  # runs whose RESULT line was lost to a preemption during scoring
        Q.setdefault(os.path.basename(os.path.dirname(f)), json.load(open(f)))
    pr = json.load(open(f"{RES}/prize_rules.json"))
    L, Zp = pr["record"]["S"], pr["Z_eur"]
    ship = sc["w_6mq4"]["nats_per_token"]
    bf16 = sc["w_6m"]["nats_per_token"]
    gap = ship - bf16

    # ---- whole-stream s06: seeds and looping
    seeds = [W[f"W16_base12_s{i}"] for i in range(3) if f"W16_base12_s{i}" in W]
    wb = dict(seeds[0]); wb["nats_per_token"] = statistics.mean(s["nats_per_token"] for s in seeds)
    sd = statistics.stdev(s["nats_per_token"] for s in seeds)
    s06 = {n: net(W[n], wb) for n in W if not n.startswith("W16_base12_s")}

    # ---- QAT
    def qrow(n):
        r = sc[f"qat_{n}"]; q = Q[n]
        dn = r["nats_per_token"] - ship
        wmb = (q["weight_bytes"] - Q["q01_ctrl"]["weight_bytes"]) * 2 / 1e6
        return dn, dn * MB, wmb, dn * MB + wmb
    qn = {n: qrow(n) for g in QAT_GROUPS for n in g[1] if f"qat_{n}" in sc and n in Q}
    qbest = min(qn, key=lambda n: qn[n][3])
    qd = min((n for n in qn if "_d0" in n or "_d1" in n), key=lambda n: qn[n][3])

    # ---- bigger upstream checkpoints (bf16, against the 6m bf16)
    big = {t: (sc[f"w_{t}"]["nats_per_token"] - bf16, (sc[f"w_{t}"]["params"] - sc["w_6m"]["params"]) / 1e6) for t in ("8m", "10m")}

    # ---- data-5 results used in the summary table
    def rng_net(names):
        v = [net(R[n], b)[3] for n in names if n in R]
        return min(v), max(v)
    share = rng_net(["u6x2", "u6x2i", "u4x3", "u8x2"])
    F = finetune_runs()
    ctrl = next((m for m in F if not m["loop_layers"]), None)
    c_n = ev[ctrl["name"]]["nats_per_token"]
    ft_best = min(ev[m["name"]]["nats_per_token"] - c_n for m in F if m["loop_layers"] and m["name"] in ev)
    e128 = net(R["base12_e128"], b)

    # ---- replay (pass-through)
    rp = {r["tag"]: r for r in jl(f"{RES}/replay.jsonl") if not r.get("invalid")}
    passthru = None
    if "6mq4_v2" in rp and "6m_v2" in rp:
        da = (rp["6mq4_v2"]["archive_bytes"] - rp["6m_v2"]["archive_bytes"]) / 1e6
        passthru = (da, gap * MB, da / (gap * MB))

    # pass-through used for every transformer-code number in Table 1: the measured replay ratio once both replays finish,
    # else 0.76 (read from the two replays at 27-69% of the stream: 0.72-0.81 per window)
    PT = passthru[2] if passthru else 0.76
    PT_TXT = f"{PT:.2f} (measured by the replays)" if passthru else "0.76 (provisional, from the replays at 27-69% of the stream)"
    v1j = json.load(open(f"{RES}/v1.json")); v1r = v1j["v1_vs_record"]; v1s = v1j["weights_steps_per_copy_bytes"]
    rw = json.load(open(f"{RES}/rewrite.json"))
    rw_mb = rw["net_per_copy_bytes"] * 2 / 1e6  # two copies of the weights in S, decoder growth included

    # ---- 2026-12-05/06 results used in Sec. 3 and Table 1
    w32 = allR.get("W32_base12")
    w32_txt = (f"{w32['nats_per_token']:.4f} nats/token against {wb['nats_per_token']:.4f} for 16 epochs ({w32['nats_per_token'] - wb['nats_per_token']:+.4f} for a doubling)"
               if w32 else "pending results")
    lr4 = qn["q01_lr4x"][0] - qn["q01_ctrl"][0]
    lr4_txt = f"{sc['qat_q01_lr4x']['nats_per_token']:.5f} vs {sc['qat_q01_ctrl']['nats_per_token']:.5f} nats/token ({lr4:+.5f}, {lr4 * MB:+.2f} MB)"
    q4p = allR["W16_base12_s0"]["nats_per_token"]
    q4_txt = " / ".join(f"{sc[f'qat_q04_{k}']['nats_per_token'] - q4p:+.4f}" for k in ("lr1x", "lr10x", "lr40x") if f"qat_q04_{k}" in sc)
    N_REF = 29321929  # data-5 reference symbols (scripts/lbpe/lbpe_collect.py)
    lb = lambda arm: [r["eval_nats"] / N_REF for k, r in allR.items() if re.fullmatch(f"lbpe_{arm}_s\\d", k)]
    wrt_ref = statistics.mean(lb("wrt")); r43 = lb("raw43")
    raw43 = statistics.mean(r43) - wrt_ref if r43 else None
    raw43_txt = (f"<span style='color:#f66'>{raw43:+.4f}</span> nats/ref symbol worse than <code>wrt</code> ({len(r43)} seeds), +0.0837 after crediting the dictionary it no longer needs (about +6.75 MB of S at pass-through 0.76; <code>lbpe_collect.py</code>), so the 64-epoch gain came from 49% more compute; it would also cost 49% more decode CPU"
                 if raw43 is not None else "pending")
    st = json.load(open(f"{RES}/sens_table.json"))["rows"]
    sens_min, sens_best = st[0]["ratio"], ", ".join(f"{r['group']} {r['ratio']:.1f}" for r in st[:3])
    pt_short = (f"{passthru[2]:.2f} of a transformer gain reaches the archive" if passthru
                else "about 0.76 when read at 27% of the stream; the final replays are running")

    # ---- throughput of concurrent runs on one H100 (results/conc_bench.jsonl)
    cb = jl(f"{RES}/conc_bench.jsonl")
    cb1 = {r["kind"]: r["agg_tokens_per_s"] for r in cb if r["n"] == 1}
    t8 = "".join(f"<tr><td>{r['kind']}</td><td class=r>{r['n']}</td><td class=r>{r['pack']}</td><td>{'yes' if r['mps'] else 'no'}</td>"
                 f"<td class=r>{r['agg_tokens_per_s'] / 1e6:.2f}M</td><td class=r>{col(100 * (r['agg_tokens_per_s'] / cb1[r['kind']] - 1), good_low=False) if r['n'] > 1 else ''}</td></tr>" for r in cb)

    # ---- Table 1: every idea, one line each
    def t1row(idea, why, where, code, w, tot, verdict, ref, cls=""):
        f = (lambda x: "&ndash;" if x is None else f"{x:+.2f}")
        if code is not None:  # rows given at pass-through 1: scale the code part (rows without a code split are given at 0.76 already)
            if tot is not None:
                tot = tot - code + code * PT
            code = code * PT
        return (f"<tr{f' class={cls}' if cls else ''}><td>{idea}</td><td>{why}</td><td>{where}</td><td class=r>{f(code)}</td><td class=r>{f(w)}</td>"
                f"<td class=r>{'&ndash;' if tot is None else col(tot)}</td><td>{verdict}</td><td>Sec. <a href='#{ref}'>{ref[4:].replace('-', '.')}</a></td></tr>")
    rows = [
        ("Continue QAT from the shipped int4 checkpoint", "the int4 model codes 0.029 nats/token (3.0 MB) worse than its bf16 parent",
         "whole stream / whole stream", qn[qbest][1], qn[qbest][2], qn[qbest][3], f"<b>works</b>: best is {QAT_DESC[qbest]}; gains flatten (4 / 8 / 16 epochs: "
         f"{qn['q01_ctrl'][3]:+.2f} / {qn['q01_ctrl_e8'][3]:+.2f} / {qn['q02_e16'][3]:+.2f} MB)", "sec-3-4"),
        ("+ distillation from the bf16 model", "a teacher with the unquantized function", "whole stream / whole stream", qn[qd][1], 0.0, qn[qd][3],
         f"no gain over plain QAT at 8-16 epochs ({qn['q02_e16'][3]:+.2f} MB at 16)", "sec-3-4"),
        ("+ exact weight rewrite (sort units, delta-code scales)", "hidden-unit order is arbitrary, so a canonical order need not be stored",
         "no training / C++ inference on 737k tokens", qn[qbest][1], qn[qbest][2] + rw_mb, qn[qbest][3] + rw_mb,
         f"<b>works, small</b>: {-rw['net_per_copy_bytes']:,} B per copy, {rw_mb:+.3f} MB of S; predictions bit-identical", "sec-4-3"),
        ("Fewer weight levels (11, 9 or 7 = 3-bit), MLP only or all", "an entropy-coded grid with fewer levels saves 0.4-1.6 MB of weights",
         "whole stream (4 ep from the best) / whole stream", qn["q03_mlp11"][1] - qn["q03_ctrl"][1], qn["q03_mlp11"][2] - qn["q03_ctrl"][2],
         qn["q03_mlp11"][3] - qn["q03_ctrl"][3], f"<b>fails</b>: best arm (MLP 11 levels, shown, against its 15-level control) loses {qn['q03_mlp11'][3] - qn['q03_ctrl'][3]:+.2f} MB; "
         f"3-bit MLP {qn['q03_mlp7'][3] - qn['q03_ctrl'][3]:+.2f}, 3-bit all {qn['q03_all7'][3] - qn['q03_ctrl'][3]:+.2f} MB", "sec-3-5"),
        ("8-bit embedding and unembedding", "most of the quantization error might sit in the embeddings", "whole stream / whole stream",
         qn["q01_emb8"][1], qn["q01_emb8"][2], qn["q01_emb8"][3], f"worse than plain QAT for the same 4 epochs ({qn['q01_ctrl'][3]:+.2f} MB)", "sec-3-4"),
        ("Loop the last 4 layers (no new weights)", "more compute per token for free weights", "whole stream (16 ep) / whole stream",
         s06["W16_u12p4"][1], s06["W16_u12p4"][2], s06["W16_u12p4"][3], f"no effect (seed sd {sd * MB:.2f} MB)", "sec-3-1"),
        ("Loop + per-pass rank-256 adapters", "let each pass specialise", "whole stream (16 ep) / whole stream", s06["W16_u12p4_a256"][1], s06["W16_u12p4_a256"][2],
         s06["W16_u12p4_a256"][3], "code gain cancelled by adapter bytes", "sec-3-1"),
        ("16 distinct layers (+1.93M params)", "plain extra capacity, the comparison for looping", "whole stream (16 ep) / whole stream",
         s06["W16_base16"][1], s06["W16_base16"][2], s06["W16_base16"][3], "code gain cancelled by weight bytes (and 1.33x CPU)", "sec-3-3"),
        ("Train with 1536 MLP units, prune to 768", "a larger model may find better features, then be cut to the shipped size",
         "whole stream (16 ep) / whole stream", min(s06["W16_mlp1536_p1"][1], s06["W16_mlp1536_p8"][1]), 0.0, min(s06["W16_mlp1536_p1"][3], s06["W16_mlp1536_p8"][3]),
         f"<b>fails</b>: pruned models code worse than training at 768 directly (one shot {s06['W16_mlp1536_p1'][3]:+.2f}, 8 rounds {s06['W16_mlp1536_p8'][3]:+.2f} MB; seed sd {sd * MB:.2f}); "
         f"unpruned 1536 is {s06['W16_mlp1536'][3]:+.2f} MB net", "sec-3-3"),
        ("Upstream's 10M checkpoint instead of 6M", "the record's authors trained larger models", "upstream's training / whole stream (bf16)",
         big["10m"][0] * MB, big["10m"][1], big["10m"][0] * MB + big["10m"][1], "weights cost 10x the code gain", "sec-3-3"),
        ("Share blocks to save weights (6x2, 4x3, 8x2)", "halve weight bytes", "data-5 (64 ep) / data-5", None, None, share[0],
         f"loses {share[0]:.1f} to {share[1]:.1f} MB", "sec-3-1"),
        ("Gated second pass fine-tuned onto the shipped model", "cheapest way to test looping", "data-5 (4 ep fine-tune) / data-5",
         ft_best * MB, None, None, "gates stay near 0; no gain", "sec-3-2"),
        ("Train the record's model 2x longer (128 epochs)", "training length was the largest lever on data-5", "data-5 (128 ep) / data-5",
         None, 0.0, None, f"data-5 loss {e128[0]:+.3f} nats/token, but data-5 is memorised (scores below the shipped model); "
         "not checked on the whole stream", "sec-3-3"),
        ("QAT at 4x the learning rate", "a data-5 run suggested a large gain", "whole stream / whole stream", lr4 * MB, 0.0, lr4 * MB,
         "worse than the default lr at 4 epochs; the data-5 gain came from undertraining", "sec-3-4"),
        ("Mixed precision: 7, 5 or 3 levels for selected layer groups", "insensitive layers could give up bits", "no training (post-hoc re-grid) / data-5",
         None, None, None, f"every group loses at least {sens_min:.0f}x the MB it saves; a QAT sweep (mp01) is running", "sec-3-5"),
        ("Ternary weights (QAT, several recipes)", "1.5 bits per weight would save 2.0-3.3 MB", "data-5 (64 ep or 32 QAT ep) / data-5",
         None, None, 3.0, "<b>fails</b>: best arm about +3.0 MB against its int4 control (data-5, scaled); stopped", "sec-3-5"),
        ("Oscillation freezing / damping, rate-aware QAT, latent averaging", "51.6% of latents sit next to a rounding boundary",
         "whole stream (4 ep from the best) / whole stream", None, None, 0.20, "<b>fails</b>: every arm +0.20 to +5.46 MB against its control (best shown)", "sec-3-6"),
        ("Slower-adapting int4 weight coder", "the coder's adaptation rate was not tuned", "no training / real coder on the v1 export", 0.0,
         2 * v1s["+ int4 model 16-bit shift 9"] / 1e6, 2 * v1s["+ int4 model 16-bit shift 9"] / 1e6,
         f"<b>works, small</b>: {-v1s['+ int4 model 16-bit shift 9']:,} B per copy (16-bit probabilities, shift 9), measured with the C++ decoder", "sec-3-6"),
        ("fp32 tensors stored as bf16", "97 KB per copy of fp32 parameters", "no training / whole stream", 0.0,
         2 * (v1s["+ fp32 as bf16, stock coder (ENC_PLANE4)"] + v1s["+ ENC_F32_BF16 (bf16 byte trees for the fp32 tensors)"]) / 1e6,
         2 * (v1s["+ fp32 as bf16, stock coder (ENC_PLANE4)"] + v1s["+ ENC_F32_BF16 (bf16 byte trees for the fp32 tensors)"]) / 1e6,
         f"<b>works, small</b>: {-(v1s['+ fp32 as bf16, stock coder (ENC_PLANE4)'] + v1s['+ ENC_F32_BF16 (bf16 byte trees for the fp32 tensors)']):,} B per copy, exact; no measurable loss change", "sec-3-7"),
        ("v1 = best QAT + rewrite + bf16 tensors + slower coder", "everything that needs no retraining, as the new baseline", "whole stream / whole stream",
         v1r["transformer_code_bytes_at_passthrough_1"] / 1e6, v1r["S_exact_part_bytes"] / 1e6,
        (v1r["transformer_code_bytes_at_passthrough_1"] + v1r["S_exact_part_bytes"]) / 1e6,
        f"<b>baseline since 2026-12-06</b>: {v1r['S_exact_part_bytes']:,} B of S exact (weights and decoder, both copies, real build); "
        f"whole stream {v1j['nats_per_token']['v1']:.6f} nats/token; cmix replay running", "sec-3-7"),
        ("Merge consecutive articles into one sequence", "articles sit in similarity order but start from an empty state", "data-5 (64 ep) / data-5",
         0.0244 * MB, 0.0, 0.0244 * MB, "<b>fails</b>: up to 131k tokens +0.0244 nats per symbol on all 3 seeds; 16k +0.0019", "sec-3-8"),
        ("Lightweight tokenizer (48 BPE merges)", "fewer positions per article", "data-5 (64 ep) / data-5", 0.0645 * MB, 0.0, 0.0645 * MB,
         "<b>fails</b>: +0.0645 nats per symbol, 25 seed sd", "sec-3-9"),
        ("Phrase codes for frequent substrings", "like the word dictionary, for phrases", "no training / whole stream (shipped model's nats)",
         None, None, 0.016, "not built: at best +0.016 to +0.14 MB", "sec-3-9"),
        ("Learned segmentation replacing the word dictionary", "codes chosen for compression rather than frequency", "data-5 (64 ep) / data-5",
         0.0157 * MB, None, 0.0157 * MB, "<b>fails</b>: best arm shown; every arm +0.016 to +0.28 nats per symbol, and no dictionary at matched compute is worse too", "sec-3-9"),
        ("Regrouped dictionary (corpus-tuned word classes)", "the first code byte acts as a word class", "data-5 (64 ep) / data-5",
         -0.0028 * MB, 0.02, -0.0028 * MB + 0.02, "<b>works, small</b>: -0.0028 nats per symbol, paired over 3 seeds; needs a stream rebuild and retraining", "sec-3-9"),
        ("Implied capitals after rule-based contexts", "a capital after a sentence end carries little information", "data-5 (64 ep) / data-5",
         0.0076 * MB, None, 0.0076 * MB, "<b>fails</b>: exact round trip and -1.2% symbols, but +0.0076 nats per reference symbol against the plain dictionary (3 seeds; +0.0047 on top of the regrouped one); PPMd and cmix also slightly worse", "sec-3-9"),
        ("Longer context across articles (position check)", "articles are independent sequences in the record", "no training / whole stream (loss by position)",
         None, None, None, "early positions are already the easiest", "sec-3-8"),
    ]
    # best to worst by change of S (rows without it: by code MB, then rows with no number last)
    def sort_key(r):  # the change of S as displayed (code part scaled by PT)
        code, tot = r[3], r[5]
        if tot is not None:
            return tot - code + code * PT if code is not None else tot
        return code * PT if code is not None else float("inf")
    rows.sort(key=sort_key)
    V1_PARTS = ("Continue QAT from the shipped int4 checkpoint", "+ exact weight rewrite (sort units, delta-code scales)",
                "Slower-adapting int4 weight coder", "fp32 tensors stored as bf16")
    t1 = "".join(t1row(*r, cls="v1" if r[0].startswith("v1 =") else "inv1" if r[0] in V1_PARTS else "") for r in rows)
    t1 += f"<tr class=sep><td colspan=8>Contest thresholds (record S = {L:,} B; award = {Zp:,} &euro; &times; (record &minus; S) / record, minimum 1%)</td></tr>"
    t1 += "".join(f"<tr><td>{p}% prize ({p * Zp // 100:,} &euro;)</td><td></td><td></td><td></td><td></td><td class=r><b>{-p / 100 * L / 1e6:+.2f}</b></td><td>S &le; {int(L * (1 - p / 100)):,} B</td><td></td></tr>" for p in (1, 2, 3))

    # ---- Table 2: reproduction and scores of the shipped and upstream models
    t2 = (f"<tr class=ref><td>writeup: shipped model, whole stream (training loss)</td><td class=r>{FULL_PRED:,}</td><td class=r>{REC['writeup_loss']:.3f}</td><td></td></tr>"
          f"<tr><td>shipped model (int4), whole stream</td><td class=r>{full['predicted_tokens']:,}</td><td class=r>{ship:.4f} {dd(ship - REC['writeup_loss'])}</td><td class=r>5.92M</td></tr>"
          f"<tr><td>shipped model, data-5 (first 5%)</td><td class=r>{d5['predicted_tokens']:,}</td><td class=r>{d5['nats_per_token']:.4f} {dd(d5['nats_per_token'] - REC['writeup_loss'])}</td><td></td></tr>"
          f"<tr><td>shipped weights, activation quantization off, data-5</td><td></td><td class=r>{sc['d5_6mq4_noact']['nats_per_token']:.4f} {dd(sc['d5_6mq4_noact']['nats_per_token'] - d5['nats_per_token'])}</td><td></td></tr>"
          f"<tr class=sep><td colspan=4>upstream bf16 checkpoints, whole stream (diffs against the shipped int4 model)</td></tr>")
    for t, lab in (("6m", "6m.tch (the shipped model before QAT)"), ("8m", "8m.tch (16 layers)"), ("10m", "10m.tch (d_model 256)")):
        r = sc[f"w_{t}"]
        t2 += f"<tr><td>{lab}</td><td></td><td class=r>{r['nats_per_token']:.4f} {dd(r['nats_per_token'] - ship)}</td><td class=r>{r['params']/1e6:.2f}M</td></tr>"
    t2 += (f"<tr class=sep><td colspan=4>256 random data-5 articles: GPU parallel vs the compressor's own C++ inference</td></tr>"
           f"<tr><td>GPU parallel (packed micro batches)</td><td class=r>{cpp['predicted_tokens']:,}</td><td class=r>{cpp['gpu_nats_per_token']:.6f}</td><td></td></tr>"
           f"<tr><td>C++ sequential, 1 core</td><td class=r>{cpp['predicted_tokens']:,}</td><td class=r>{cpp['cpp_nats_per_token']:.6f} {dd(cpp['cpp_nats_per_token'] - cpp['gpu_nats_per_token'], '{:+.6f}')}</td><td></td></tr>")

    # ---- Table 3: whole-stream s06
    t3 = "".join(f"<tr class=ref><td>{n}</td><td>12 blocks, seed {i}</td><td class=r>{W[n]['params_total']/1e6:.2f}M</td><td class=r>1.00x</td>"
                 f"<td class=r>{W[n]['nats_per_token']:.4f}</td><td></td><td></td><td></td></tr>" for i, n in enumerate(f"W16_base12_s{j}" for j in range(3)))
    for n in ["W16_u12p4", "W16_u12p3k_a64", "W16_u12p4_a256", "W16_base12_a64", "W16_base16", "W16_mlp1536", "W16_mlp1536_p1", "W16_mlp1536_p8"]:
        dn, code, w, tot = s06[n]
        pf = W[n].get("params_total_final", W[n]["params_total"])  # pruned runs: size and CPU after pruning (same as the 12-block baseline)
        cp = cpu(W[n], wb) if pf == W[n]["params_total"] else 1.0
        t3 += (f"<tr><td>{n}</td><td>{DESC[n]}</td><td class=r>{pf/1e6:.2f}M</td><td class=r>{cp:.2f}x</td>"
               f"<td class=r>{W[n]['nats_per_token']:.4f} {dd(dn)}</td><td class=r>{code:+.2f}</td><td class=r>{w:+.2f}</td><td class=r>{col(tot)}</td></tr>")

    # ---- Table 4: QAT
    t4 = (f"<tr class=ref><td>shipped int4 model</td><td class=r>{ship:.5f}</td><td></td><td></td><td></td><td></td></tr>"
          f"<tr class=ref><td>its bf16 parent (6m.tch), for reference</td><td class=r>{bf16:.5f} {dd(bf16 - ship, '{:+.5f}')}</td><td class=r>{gap * -MB:+.2f}</td><td></td><td></td><td></td></tr>")
    for title, names in QAT_GROUPS:
        t4 += f"<tr class=sep><td colspan=6>{title}</td></tr>"
        for n in names:
            if n not in qn:
                continue
            dn, code, w, tot = qn[n]
            t4 += (f"<tr><td>{QAT_DESC[n]}</td><td class=r>{sc['qat_' + n]['nats_per_token']:.5f} {dd(dn, '{:+.5f}')}</td><td class=r>{code:+.3f}</td>"
                   f"<td class=r>{w:+.2f}</td><td class=r>{col(tot, '{:+.3f}')}</td><td class=r>{Q[n]['train_wall_s']/3600:.1f}</td></tr>")

    # ---- Table 5: position
    w6 = sc["w_6mq4"]
    t5 = "".join(f"<tr><td>{p['lo']:,}-{min(p['hi'], 131072):,}</td><td class=r>{p['tokens']/1e6:.1f}M</td><td class=r>{p['nats_per_token']:.3f}</td></tr>" for p in w6["by_position"])

    # ---- Table 6: speed
    B = {r.get("job"): r for r in jl(f"{RES}/bench.jsonl") if r.get("job")}
    up = [r for r in jl(f"{RES}/bench.jsonl") if r.get("job") == "2649888" and r["pack"] == 1][0]
    bfs = [("upstream loop (fla 0.5.1)", up), ("pack 4 + batched Muon + 6 loader processes", B["2650639"]),
           ("+ fla 0.6.1", B["2650692"]), ("+ inductor autotuning", B["2650773"])]
    qb = jl(f"{RES}/qat_bench.jsonl")

    def qname(v):
        s = ["checkpointing (upstream)" if not v["no_ckpt"] else "no checkpointing"]
        if v["compile"]:
            s.append("torch.compile" + (", fix " + v["fix"] if v.get("fix") else "") + (" (aot_eager)" if v.get("backend") == "aot_eager" else "")
                     + (", quantizer eager" if v.get("quant_eager") else ""))
        s.append(f"pack {v['pack']}")
        return ", ".join(s)
    t6 = "<tr class=sep><td colspan=4>bf16 training (train_6m recipe)</td></tr>"
    t6 += "".join(f"<tr{' class=ref' if i == 0 else ''}><td>{n}</td><td class=r>{r['tokens_per_s']/1e6:.3f}"
                  f"{'' if i == 0 else ' ' + dd(100*(r['tokens_per_s']/up['tokens_per_s']-1), '{:+.0f}%', good_low=False)}</td>"
                  f"<td class=r>{100*r['mfu']:.1f}</td><td>yes</td></tr>" for i, (n, r) in enumerate(bfs))
    t6 += "<tr class=sep><td colspan=4>quantization-aware training (quantize recipe)</td></tr>"
    keep = [r for r in qb if r["variant"].get("fix") in (None, "pre") and r["variant"].get("backend") != "aot_eager" and not r["variant"].get("quant_eager")]
    t6 += "".join(f"<tr{' class=ref' if r is keep[0] else ''}><td>{qname(r['variant'])}</td><td class=r>{r['tokens_per_s']/1e6:.3f}"
                  f"{'' if r is keep[0] else ' ' + dd(100*(r['tokens_per_s']/keep[0]['tokens_per_s']-1), '{:+.0f}%', good_low=False)}</td><td></td>"
                  f"<td>{same_math(r)}</td></tr>" for r in keep)
    pre2 = [r for r in qb if r["variant"].get("fix") == "pre" and r["variant"]["pack"] == 2][0]
    kern, cats = profile_breakdown(f"{RES}/profile_pack4_bm_proc6_fla061.txt")
    prof = ", ".join(f"{k} {100*v/kern:.0f}%" for k, v in cats.items())
    qc, qe = ev["qatcheck_compiled"], ev["qatcheck_eager"]
    arch_svg, t7, arch = arch_figure.render(arch_figure.load(RES))

    # ---- Table A1: all data-5 runs; Table A2: gated fine-tune
    def row(n, r, ref=False):
        dn, code, w, tot = net(r, b)
        cells = "<td></td>" * 3 if ref else f"<td class=r>{code:+.2f}</td><td class=r>{w:+.2f}</td><td class=r>{col(tot)}</td>"
        return (f"<tr{' class=ref' if ref else ''}><td>{n}</td><td>{DESC.get(n, '')}</td><td class=r>{r['params_total']/1e6:.2f}M</td>"
                f"<td class=r>{cpu(r, b):.2f}x</td><td class=r>{r['nats_per_token']:.4f}{'' if ref else ' ' + dd(dn)}</td>{cells}"
                f"<td class=r>{r['tokens_per_s']/1e6:.2f}</td><td class=r>{r['train_wall_s']/60:.0f}</td></tr>")
    ta1 = row("base12", b, ref=True)
    for title, names in GROUPS:
        ta1 += f"<tr class=sep><td colspan=10>{title}</td></tr>" + "".join(row(n, R[n]) for n in names if n in R)
    ta1 += "<tr class=sep><td colspan=10>Training length (record's layout)</td></tr>" + "".join(
        row(n, R[n]) for n in ["base12_e32", "base12_e128", "base12_e256"] if n in R)
    ep = {R[n]["epochs"]: R[n]["nats_per_token"] for n in ["base12_e32", "base12", "base12_e128", "base12_e256"] if n in R}
    ta2 = ""
    for m in sorted(F, key=lambda m: (len(m["loop_layers"]) > 0, m["gate_lr_mult"], -len(m["loop_layers"]))):
        e = ev.get(m["name"])
        if not e:
            continue
        Ls = m["loop_layers"]
        vs = "" if m is ctrl else dd(e["nats_per_token"] - c_n, "{:+.5f}")
        ta2 += (f"<tr{' class=ref' if m is ctrl else ''}><td>{'none (control)' if not Ls else f'{Ls[0]}-{Ls[-1]}'}</td>"
                f"<td class=r>{'' if not Ls else format(m['gate_lr_mult'], 'g')}</td><td class=r>{len(Ls)*192:,}</td>"
                f"<td class=r>{e['nats_per_token']:.4f} {dd(e['nats_per_token'] - d5['nats_per_token'])}</td>"
                f"<td class=r>{vs}</td><td class=r>{'' if m['gate'] is None else format(m['gate'], '.3f')}</td></tr>")

    # ---- replay section text
    if passthru:
        da, dc, ratio = passthru
        rp_txt = (f"<li><b>Result</b>: archive {rp['6mq4_v2']['archive_bytes']:,} B with the int4 distributions vs {rp['6m_v2']['archive_bytes']:,} B with "
                  f"the bf16 ones: {da:+.2f} MB of archive for {dc:+.2f} MB of transformer code, a pass-through of <b>{ratio:.2f}</b>. "
                  f"Multiply the code columns of Table <a href='#tab-1'>1</a> by this to get archive bytes.</li>")
        if "v1" in rp:
            dv = rp["v1"]["archive_bytes"] - rp["6mq4_v2"]["archive_bytes"]
            cv = v1r["transformer_code_bytes_at_passthrough_1"]
            rp_txt += (f"<li><b>v1 replay</b> (2026-12-06): archive {rp['v1']['archive_bytes']:,} B, {dv:+,} B against the shipped int4 weights, for "
                       f"{cv:+,} B of transformer code: a pass-through of <b>{dv / cv:.2f}</b> for a continued-QAT gain, lower than the quantization-gap pair. "
                       f"With v1's exact part ({v1r['S_exact_part_bytes']:+,} B) v1 measures {(dv + v1r['S_exact_part_bytes']) / 1e6:+.3f} MB of S. "
                       f"Gains of this kind may reach the archive at about half their code size.</li>")
        pt_sum = f"cmix passes {ratio:.2f} of a transformer gain into the archive"
    else:
        rp_txt = ("<li><b>Result</b>: pending. The two replays on the corrected files were submitted 2026-12-05 08:27 ET "
                  "(about 15-21 h each on one core); results append to <code>results/replay.jsonl</code> (tags 6mq4_v2, 6m_v2), "
                  "and rerunning this script fills this line in.</li>")
        pt_sum = "how much of a transformer gain cmix passes into the archive is still being measured"

    # ---- cost
    gpu_s = (sum(r["train_wall_s"] + r.get("eval_s", 0) for r in allR.values() if r.get("train_wall_s"))
             + sum(m["wall_s"] for m in F) + sum(q["train_wall_s"] for q in Q.values() if q.get("train_wall_s"))
             + sum(r.get("seconds", 0) for r in sc.values()))
    gpu_h = gpu_s / 3600
    cpu_h = 15.4 + 15.9 + 8  # replays (one finished invalid, one preempted) + PPMd pass

    n_bullet, n_html = neif2_table.section()
    summary = (f"<ul>{n_bullet}<li><b>Previous goal</b>: cut the Hutter Prize record fx2-cmix-T (S = {REC['S']:,} B) by 2-3% (&minus;2.0 to &minus;3.0 MB). "
               f"<b>Status: not reached.</b> The best combination, v1 (the record's QAT continued 16 epochs at lr / 2, plus exact weight-coding changes), is estimated at "
               f"<b>{(v1r['S_exact_part_bytes'] + PT * v1r['transformer_code_bytes_at_passthrough_1']) / 1e6:+.2f} MB</b> "
               f"({100 * (v1r['S_exact_part_bytes'] + PT * v1r['transformer_code_bytes_at_passthrough_1']) / L:+.2f}% of S): {v1r['S_exact_part_bytes'] / 1e6:+.3f} MB exact (real build) plus "
               f"{v1r['transformer_code_bytes_at_passthrough_1'] / 1e6:+.3f} MB of transformer code times a pass-through of {PT_TXT}. That is below the 1% minimum award ({-L / 1e8:.2f} MB); the v1 cmix replay later measured about &minus;0.43 MB (Sec. <a href='#sec-3-10'>3.10</a>). "
               f"Earlier versions of this report counted transformer gains at pass-through 1, which overstated them by about 30%; Table <a href='#tab-1'>1</a> now applies the factor.</li>"
               f"<li><b>Reproduced</b>: the shipped transformer scores {ship:.4f} nats/token on the whole stream (writeup 0.911) on one H100, "
               f"and the GPU scorer agrees with the compressor's C++ inference to {100*cpp['rel_delta']:+.3f}%.</li>"
               f"<li><b>Did not work</b> (whole stream unless noted in Table <a href='#tab-1'>1</a>): looped layers, per-pass adapters, more layers and larger upstream checkpoints all net "
               f"between {min(s06['W16_base16'][3], s06['W16_u12p4_a256'][3]):+.2f} and {big['10m'][0] * MB + big['10m'][1]:+.1f} MB, because the "
               f"int4 weights count twice in S; distillation, 8-bit embeddings and a higher lr did not improve QAT; fewer weight levels, ternary, rounding-aware QAT, merged articles and "
               f"replacing the word dictionary all lose (<a href='#sec-3'>Sec. 3</a>).</li>"
               f"<li><b>Small gains and the new baseline</b>: v1 (2026-12-06) = the best QAT checkpoint plus changes that need no retraining: exact unit sort, fp32 tensors as bf16, "
               f"a slower int4 weight coder ({v1r['weights_per_copy_bytes']:,} B per weight copy and {v1r['decoder_code_per_copy_bytes']:+,} B of decoder, both counted twice) (Sec. <a href='#sec-3-7'>3.7</a>); "
               f"a regrouped word dictionary adds about &minus;0.2 MB but needs a stream rebuild (Sec. <a href='#sec-3-9'>3.9</a>).</li>"
               f"<li><b>Tooling left behind</b>: exact compiled QAT ({pre2['tokens_per_s']/keep[0]['tokens_per_s']:.1f}x upstream), "
               f"bf16 training at {bfs[2][1]['tokens_per_s']/up['tokens_per_s']:.1f}x upstream, resumable sweeps, and a whole-stream scorer "
               f"(about {sc['w_6mq4']['seconds']/60:.0f} min per int4 model on one H100). Generated {now()} ET.</li></ul>")

    return f"""<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Hutter Prize 01: fx2-cmix-T, what we tried and what to do next</title><link rel=stylesheet href="../../compress/reports/theme.css">
<style>.dd{{font-size:.68rem;color:var(--text-2);font-weight:400}} .dd.pos{{color:var(--accent)}} .dd.neg{{color:var(--bad)}}
td,th{{text-align:left}} td.r{{text-align:right;font-variant-numeric:tabular-nums}} .posb{{color:var(--accent)}} .negb{{color:var(--bad)}}
tr.v1 td{{font-weight:700}} tr.inv1 td{{background:rgba(90,140,255,.13)}} ul{{margin:.3em 0 .6em}} li{{margin:.1em 0}} h2{{margin-top:1.1em}} h3{{margin-top:.9em}}</style>
<script>addEventListener('DOMContentLoaded',()=>{{const o=()=>{{const t=document.getElementById(location.hash.slice(1));
if(t){{let d=t.closest('details');while(d){{d.open=true;d=d.parentElement.closest('details');}}}}}};o();addEventListener('hashchange',o);}});</script>
</head><body>
<nav class=topnav><a href="../../compress/reports/index.html">&larr; All reports</a></nav>
<h1>01. Hutter Prize: fx2-cmix-T reproduced, every idea we tried, and what to do next</h1>
<div class=box><b>Summary.</b> {summary}</div>
{n_html}

<details id=sec-t1><summary><b>Table 1. fx2-cmix-T (previous base): every idea tried, one line each</b> (click to expand)</summary>
<table id=tab-1><caption><b>Table 1.</b> Every idea tried, one line each, sorted best to worst by change of S (rows without one by code MB; rows with no number last). Change of S in MB at the contest's scale, <b>negative = smaller S = better</b> (blue):
code = &Delta;nats/token &times; {FULL_PRED:,} tokens / ln 2 / 8 &times; pass-through {PT_TXT} (the share of a transformer gain that reaches the archive after cmix's mixing, Sec. <a href="#sec-3-10">3.10</a>;
earlier versions of this table used 1, which overstated every transformer gain by about 30%), weights = &Delta;params &times; 0.5 B &times; 2 copies (int4 weights sit in the compressor and count again in S; exact bytes of the real build where measured).
<b>v1</b> (the current baseline) is in bold; the shaded rows are the changes it combines.
<b>Data</b> (column 3, training / scoring): "whole stream" = all {FULL_TOKENS:,} tokens of enwik9's token stream; "data-5" = its first 5% (29.3M tokens), whose differences are scaled to the whole stream's token count and overstate gains.
Scores are the transformer's loss on an H100; no row is a full cmix compression of enwik9 (Sec. <a href="#sec-3-10">3.10</a>). The last column links to the Sec. 3 subsection with the method, the analysis and possible errors. Rows on data-5 overstate the whole-stream effect.</caption>
<tr><th>idea</th><th>why</th><th>trained / scored on</th><th>code MB</th><th>weights MB</th><th>change of S (MB)</th><th>verdict</th><th>details</th></tr>{t1}</table>
</details>
<ul>
<li><b>The quantization gap is the one pocket that paid</b>: the int4 model codes {gap:.4f} nats/token ({gap * MB:.1f} MB) worse than its bf16 parent; continued QAT recovered {100 * qn[qbest][0] / -gap:.0f}% of it.</li>
<li><b>Capacity does not pay at this size</b>: every extra parameter costs 1 B of S, and a model that is better by 1 MB of code needs no more than 1M extra parameters to win; none came close.</li>
<li><b>Noise</b>: three seeds of the record's layout trained for 16 epochs on the whole stream differ by sd {sd:.4f} nats/token ({sd * MB:.2f} MB), as large as most architecture effects here.</li>
</ul>

<h2 id=sec-1>1. Setup</h2>
<ul>
<li><b>Contest</b>: S = compressor + self-extracting archive of enwik9; 1 CPU core, &lt;10 GB RAM, about 50 h, no GPU. Record fx2-cmix-T: S = {REC['S']:,} B, archive {REC['archive']:,} B, about {REC['hours']} h each way.</li>
<li><b>Model</b>: cmix (PPMd + about 460 models) with a 6M-parameter transformer (12 layers, d_model 192, KDA + sliding-window attention, PPMd prior embedding), int4 weights and 8-bit activations, weights embedded in the binary; every part and its size: Fig. <a href="#fig-1">1</a>, Table <a href="#tab-7">7</a> (<a href="https://github.com/astOwOlfo/fx2-cmix-transformer-v1/tree/{UP_COMMIT}">upstream @ {UP_COMMIT[:8]}</a>). The transformer alone codes about {ship * MB:.1f} MB; the rest of cmix brings the archive to {REC['archive']/1e6:.1f} MB.</li>
<li><b>Data</b>: the compressor's own token stream of enwik9 ({FULL_TOKENS:,} tokens, {FULL_ARTICLES:,} articles, 205 PPMd probabilities per token). data-5 = the first 9,286 articles (29.3M tokens). Training and scoring use the same data, as in the contest.</li>
<li><b>Upstream recipes</b>: train_6m (320 epochs bf16, lr 5e-4), then quantize (QAT from 6m.tch, lr 2.5e-6, 128 epochs), then cooldown (fp32 numerics with flex attention, the deployed numerics). All scores here use the cooldown numerics for int4 models.</li>
</ul>

<h2 id=sec-2>2. Reproduction and checks</h2>
<ul>
<li><b>Build</b>: <code>setup.sh</code> + <code>build_fx2_cmix_T.sh</code> (LLVM 17.0.6, UPX 3.96, upstream script unchanged): run/cmix {size:,} B ({parts['comp_tfweights']:,} B of int4 weights), md5 {md5[:12]}...; record compressor = S &minus; archive = {REC['S'] - REC['archive']:,} B.</li>
<li><b>Not run</b>: a full encode + decode of enwik9 under contest rules (<code>roundtrip.sh</code>, about 57 h each way on our Xeon 8468V, over the 24 h P4 limit; the attempt was killed).</li>
<li><b>Scoring</b>: the GPU scores the transformer in one parallel pass; it matches the writeup and the compressor's sequential C++ inference (Table <a href="#tab-2">2</a>). data-5 is harder than the whole stream ({d5['nats_per_token']:.4f} vs {ship:.4f}).</li>
<li><b>Quantization gap</b>: switching the shipped weights' activation quantization off makes data-5 worse, so the gap to bf16 sits in the int4 weights, not the 8-bit activations.</li>
</ul>
<table id=tab-2><caption><b>Table 2.</b> Shipped and upstream transformers, nats per predicted token. <b>Data:</b> no training (upstream's checkpoints); each row names its scoring data: whole stream = all of enwik9's token stream, data-5 = its first 5%, C++ rows = 256 random data-5 articles. Diffs against the writeup, the shipped model, or the GPU (C++ row).</caption>
<tr><th>model and data</th><th>predicted tokens</th><th>nats/token</th><th>params</th></tr>{t2}</table>

<h2 id=sec-3>3. What we tried, why, and what happened</h2>
<p>One collapsible per family of ideas, in the order of Table <a href="#tab-1">1</a>. Each starts with a short summary, then the method, the numbers and the caveats. Common caveats: data-5 models are undertrained (64 to 128 epochs still gains 0.21 nats/token), so data-5 differences scaled to the whole stream overstate gains and can change sign; three seeds of the same whole-stream run differ by sd {sd:.4f} nats/token ({sd * MB:.2f} MB); no change was measured with a full cmix compression (Sec. <a href="#sec-3-10">3.10</a>).</p>

<details id=sec-3-1><summary><b>3.1 Looped transformers</b>: no gain; the loop is within seed noise and adapters pay back their code gain in bytes</summary>
<p><b>In short.</b> Reusing layers adds compute without weight bytes, which matters because weights count twice in S. On data-5 and then on the whole stream with seeds, looping gave nothing that a few more distinct layers or adapters would not, and sharing blocks to save bytes lost {share[0]:.1f} to {share[1]:.1f} MB.</p>
<ul>
<li><b>Why</b>: the user's hypothesis was that a careful form of parameter looping could help.</li>
<li><b>Step 1, data-5 from scratch</b> (64 epochs, 15 layouts, Table <a href="#tab-a1">A1</a>): sharing blocks to halve the weights loses {share[0]:.1f} to {share[1]:.1f} MB; repeating 2-4 layers or the full stack gains at most a few tenths of a MB, and per-pass adapters gave the same gain with or without a loop.</li>
<li><b>Step 2, whole stream with seeds</b> (s06, 16 epochs each, Table <a href="#tab-3">3</a>): with three seeds of the baseline, the loop alone is within noise and the adapters' code gain is paid back in adapter bytes.</li>
<li><b>Caveats</b>: 16 epochs is short against the record's 320; a loop could matter more for a converged model, but the gated second pass on the converged shipped model (Sec. <a href="#sec-3-2">3.2</a>) did not use it either. The CPU budget (about {CPU_LIMIT}x the record's transformer time) caps the number of extra passes.</li>
</ul>
<table id=tab-3><caption><b>Table 3.</b> Runs from scratch, 16 epochs, bf16, one H100 each. <b>Data:</b> trained and scored on the whole stream (all {FULL_TOKENS:,} tokens). Diffs and change of S against the mean of the three baseline seeds ({wb['nats_per_token']:.4f}, sd {sd:.4f}).</caption>
<tr><th>run</th><th>layout</th><th>params</th><th>CPU</th><th>nats/token</th><th>code MB</th><th>weights MB</th><th>change of S (MB)</th></tr>{t3}</table>
</details>

<details id=sec-3-2><summary><b>3.2 Gated second pass on the shipped model</b>: at most {ft_best:+.5f} nats/token; the gates stay near 0</summary>
<p><b>In short.</b> The cheapest test of looping: add a gated second pass over some layers of the shipped model and fine-tune. The converged model does not learn to use it.</p>
<ul><li><b>Method</b>: x &larr; x + g (block(x) &minus; x) with a per-channel gate g initialised at 0, 4 epochs of QAT on data-5 against a no-loop control (Table <a href="#tab-a2">A2</a>).</li>
<li><b>Result</b>: at most {ft_best:+.5f} nats/token against the control; this led to the from-scratch runs of Sec. <a href="#sec-3-1">3.1</a>.</li>
<li><b>Caveats</b>: data-5 only and 4 epochs; a gate starting at 0 may need a larger learning rate to move (two gate learning rates were tried).</li></ul>
</details>

<details id=sec-3-3><summary><b>3.3 More capacity and longer training</b>: extra parameters pay back about what they cost; longer bf16 training is the open lever</summary>
<p><b>In short.</b> Every extra parameter costs about 1 B of S, and 16 layers, a 1536-unit MLP, upstream's 10M model and training wide then pruning all end near or above break-even. Training longer in bf16 is the largest lever we measured, but the record already trains 320 epochs, so its value is the gain beyond 320 epochs, which is still being measured.</p>
<ul><li><b>16 distinct layers</b> (whole stream, Table <a href="#tab-3">3</a>): {s06['W16_base16'][1]:+.2f} MB of code for {s06['W16_base16'][2]:+.2f} MB of weights, net {s06['W16_base16'][3]:+.2f} MB, within about one seed sd, at 1.33x CPU.</li>
<li><b>Upstream's own larger checkpoints</b> (Table <a href="#tab-2">2</a>, bf16, whole stream): 10m.tch codes {big['10m'][0]:+.4f} nats/token against 6m.tch ({big['10m'][0] * MB:+.2f} MB) for {big['10m'][1]:+.2f}M parameters ({big['10m'][1]:+.2f} MB of S); 8m.tch is worse than 6m.tch. 8m and 10m also score badly on the first 32 tokens of each article, a sign they were trained with merged articles.</li>
<li><b>Train with 1536 MLP units, prune to 768</b> (s07, whole stream, 16 epochs; <code>train_scratch.py --prune-mlp</code>, pruned by ||down column|| &times; RMS activation): one shot at 50% or 8 rounds from 25% to 62.5% end {s06["W16_mlp1536_p1"][0]:+.4f} / {s06["W16_mlp1536_p8"][0]:+.4f} nats/token against training at 768 directly, about 6 seed sd worse. The unpruned 1536 model gains {-s06["W16_mlp1536"][1]:.2f} MB of code for {s06["W16_mlp1536"][2]:.2f} MB of weights (net {s06["W16_mlp1536"][3]:+.2f}), the same break-even as 16 layers.</li>
<li><b>Longer training</b> (data-5, from scratch, 32 / 64 / 128 / 256 epochs: {' / '.join(f'{v:.3f}' for k, v in sorted(ep.items()))} nats/token): the largest lever on data-5, but at 128 epochs data-5 scores below the shipped model ({d5['nats_per_token']:.3f}), so part of it is memorisation. On the whole stream (s08), 32 epochs from scratch give {w32_txt}. The 64-epoch run and a 64-epoch continuation of upstream's 320-epoch 6m.tch at 1/4 of the peak lr are running.</li>
<li><b>Seed selection</b> (s09, running; user request 2026-12-06): 8 seeds (init and data order) of the record's 320-epoch bf16 recipe, stopped at 32 epochs (10% of the schedule, <code>--horizon 320</code>); the best is resumed to 320 epochs and quantized. Three 16-epoch seeds differ by up to 0.0028 nats/token (about 0.3 MB of code), so best-of-8 could be worth about 0.1-0.2 MB if the ranking holds to the end.</li>
<li><b>Caveats</b>: the 16-epoch comparisons are far from convergence, where extra capacity usually helps more; a capacity gain must still pay 1 B per parameter. Pruning was rated likely null by Fable before the run.</li></ul>
</details>

<details id=sec-3-4><summary><b>3.4 Continued QAT (the one idea that worked)</b>: {qn[qbest][3]:+.2f} MB from {QAT_DESC[qbest]}; distillation, 8-bit embeddings, a higher lr and window 2048 do not add to it</summary>
<p><b>In short.</b> The shipped int4 model codes {gap:.4f} nats/token ({gap * MB:.2f} MB) worse than its bf16 parent. Continuing the record's QAT from the shipped checkpoint recovers {100 * qn[qbest][0] / -gap:.0f}% of that gap, with diminishing returns in epochs; this checkpoint is the base of v1 (Sec. <a href="#sec-3-7">3.7</a>). No variant improved on plain QAT at 16 epochs and lr / 2.</p>
<ul><li><b>Prerequisite, exact compiled QAT</b>: upstream's QAT runs eager at {keep[0]['tokens_per_s']/1e6:.2f}M tokens/s because torch.compile drops the bf16 rounding of the weight scales (loss +2.4%). Making that rounding an opaque custom op (<code>qat_compile_fix.py</code>, fix "pre") keeps the loss within 1e-4 of eager at {pre2['tokens_per_s']/1e6:.2f}M tokens/s (Table <a href="#tab-6">6</a>). Check: 4 epochs of QAT fine-tuning on data-5 give {qc['nats_per_token']:.4f} compiled vs {qe['nats_per_token']:.4f} eager.</li>
<li><b>Method</b> (<code>qat_train.py</code>): start from the shipped QAT checkpoint (6m-q4-fp32.tch, keeping its learned scales), warm up 5% then cosine lr to 0, score the whole stream with the cooldown numerics. Starting QAT from bf16 6m.tch instead is a poor proxy: its scale initialisation starts at loss 2.2 (weight scales 1.6x and activation scales about 5x the trained ones).</li>
<li><b>Result</b> (Table <a href="#tab-4">4</a>): more epochs help with diminishing returns; lr / 2 is slightly better at 16 epochs; distillation from the bf16 model helps at 4 epochs (0.02 MB) but not at 8-16; 8-bit embeddings code worse and add bytes. Best: {QAT_DESC[qbest]}, {qn[qbest][3]:+.3f} MB. Checkpoint: <code>{H}/runs/qat/{qbest}/model.tch</code>.</li>
<li><b>Learning rate</b>: on the whole stream, 4 epochs at 4x lr are {lr4_txt} against 4 epochs at the default lr, so a higher lr hurts continued QAT. A data-5 run that looked like &minus;3.3 MB at 4x lr does not carry over: data-5 is undertrained, so any extra training there looks good. QAT from a 16-epoch bf16 model (q04, from W16_base12_s0) is different: there a higher lr helps ({q4_txt} nats/token against the bf16 parent at peak lr 2.5e-5 / 2.5e-4 / 1e-3), because QAT keeps training an undertrained model.</li>
<li><b>Window 2048</b> (score03, q04): at scoring time only, window 512 gives {sc["w_6mq4_win512"]["nats_per_token"]:.5f} and 2048 gives {sc["w_6mq4_win2048"]["nats_per_token"]:.5f} against {ship:.5f}; 4 QAT epochs trained at 2048 give {sc["qat_q04_win2048"]["nats_per_token"]:.5f} against {sc["qat_q03_ctrl"]["nats_per_token"]:.5f} for the same 4 epochs at 1024. Dropped.</li>
<li><b>Running (2026-12-06)</b>: q06, 64 epochs of continued QAT at lr / 2 and lr / 4 with an EMA of the weights over the second half; model soups (uniform averages of QAT checkpoints); q07, schedule shapes at 16 epochs (warmup-stable-decay with a 1-sqrt decay over the last 20% or 40%, linear decay; the current schedule is cosine) and an 8-seed screen of the data order, stopped at 4 of 16 epochs, with the best resumed to 16.</li>
<li><b>Caveats</b>: the control gets worse with more QAT from the best checkpoint (q02_e16_lrh {sc["qat_q02_e16_lrh"]["nats_per_token"]:.5f}, 4 more epochs q03_ctrl {sc["qat_q03_ctrl"]["nats_per_token"]:.5f}), so restarts cost; the weights column of Table 4 uses nominal bytes (log2 15 bits per weight, Sec. <a href="#sec-3-6">3.6</a>), so it is 0 for every 15-level arm; one seed per arm (a repeat of the 4-epoch control differs by 0.00007 nats/token).</li></ul>
<table id=tab-4><caption><b>Table 4.</b> QAT continued from the shipped checkpoint, scored with the cooldown numerics. <b>Data:</b> trained and scored on the whole stream (all {FULL_TOKENS:,} tokens). Diffs against the shipped model; weights = extra weight bytes x 2.</caption>
<tr><th>run</th><th>nats/token</th><th>code MB</th><th>weights MB</th><th>change of S (MB)</th><th>H100 h</th></tr>{t4}</table>
</details>

<details id=sec-3-5><summary><b>3.5 Fewer weight levels, mixed precision and ternary</b>: all fail; the model sits in an optimum tuned to its 15-level rounding</summary>
<p><b>In short.</b> Fewer levels would save weight bytes (counted twice), but every reduction tried loses more code than it saves: 11/9/7 levels everywhere or MLP only lose 1.4 to 9.9 MB, no layer group is cheap to reduce (post-hoc loss/bytes ratio of at least {sens_min:.0f}), and ternary QAT on data-5 is about 3 MB worse than its int4 control.</p>
<ul><li><b>Fewer levels</b> (q03, Table <a href="#tab-4">4</a>, 4 epochs from q02_e16_lrh): 11, 9 and 7 levels, MLP only or all sites, lose 1.4 to 9.9 MB net. Fable 5.2 checked the checkpoints: re-gridding moves the deployed MLP weights by 3% of their energy (1.3x the whole rounding error), which costs +0.08 nats/token on the first batch, and 4 epochs recover only to +0.017. Widening to 31 levels also fails: with the latents clamped to the 15-level range (first batch within 0.0003 of the control) it still ends {qn['q03_all31c'][0] - qn['q03_ctrl'][0]:+.4f} nats/token worse (net {qn['q03_all31c'][3] - qn['q03_ctrl'][3]:+.2f} MB); the gap opens during the lr warmup.</li>
<li><b>Mixed precision, sensitivity scan</b> (sens01, data-5, no retraining; <code>scripts/sens_bytes.py</code>, <code>sens_table.py</code>): each layer group of q02_e16_lrh re-gridded to 7, 5 or 3 levels. The best ratio of MB of loss to MB of bytes saved is {sens_min:.1f} ({sens_best}); the rule for a QAT candidate was a ratio under about 2. A QAT sweep on the least sensitive groups (mp01) is running to check how much retraining recovers.</li>
<li><b>Ternary, stage 1</b> (data-5; Fable plan, <code>scripts/qat_levels.py</code>, <code>--levels</code>): break-even against int4 is +0.025 nats/token for a ternary MLP (saves 2.0 MB) and +0.041 for all block matrices (3.3 MB). Best ternary arm (BitNet absmean, QAT from step 0) is about +3.0 MB against its int4 control; from bf16 parents, ternary with 4x lr +4.0 MB against its lr control; 7 levels +1.09 MB, 5 levels +2.49 MB; a 1152-unit ternary MLP +5.8 MB against the wide int4 model. None met the go rule (within +0.5 MB, or +0.3 MB for 5/7 levels), so the ternary line is stopped.</li>
<li><b>Caveats</b>: data-5 numbers for ternary and the scan; the int4 weight bytes in these comparisons are the entropy of the deployed codes (<code>int4_code_bytes</code>), not the nominal 4 bits.</li></ul>
</details>

<details id=sec-3-6><summary><b>3.6 Other ways to close the quantization gap</b>: oscillation control, rate-aware QAT and latent averaging all lose; a slower weight coder saves 0.056 MB</summary>
<p><b>In short.</b> q05 tested rounding-aware methods on top of continued QAT (4 epochs from q02_e16_lrh, whole stream). Every arm is worse than its control by 0.2 to 5.5 MB. Holding weights at a level costs more than the oscillation does, and making codes cheaper costs far more loss than it saves.</p>
<ul><li><b>Motive</b>: 51.6% of q02_e16_lrh's unclipped latents sit within 0.05 code units of a rounding boundary and 14.8% of codes change between checkpoints (oscillation, Nagel et al. 2022).</li>
<li><b>Results</b>, net MB of S against q03_ctrl (code at 0.0124 nats/token per MB plus code bytes x 2): control repeat +0.005; oscillation freezing <span style='color:#f66'>+0.88</span> / <span style='color:#f66'>+1.02</span> (two thresholds), with a tie break toward cheaper codes <span style='color:#f66'>+1.10</span>; damping <span style='color:#f66'>+0.94</span>; rate-aware QAT at lambda 1e-7 / 1e-6 <span style='color:#f66'>+3.33</span> / <span style='color:#f66'>+5.46</span> (code bytes fall 6% / 9%, loss rises 0.046 / 0.074); latent averaging over the last quarter <span style='color:#f66'>+0.20</span>.</li>
<li><b>Kept</b>: a slower-adapting int4 code model in the weight coder saves 27.8 KB per copy at no loss (about &minus;0.056 MB of S, emulated in <code>scripts/weight_sym/s5_coder_rate.py</code>); part of v1 (Sec. <a href="#sec-3-7">3.7</a>).</li>
<li><b>Correction found here</b>: result.json's <code>weight_bytes</code> is nominal (log2 15 bits per weight), identical for every 15-level arm, so the weights column of earlier QAT comparisons was always 0; <code>int4_code_bytes</code> now gives the real entropy (shipped 3.786 bits per weight; the coder spends 0.93% more).</li>
<li><b>Caveats</b>: these nets use the 0.0124 nats/token per MB pass-through factor, unlike the 1:1 code columns of Table 1; one seed each.</li></ul>
</details>

<details id=sec-3-7><summary><b>3.7 Free bytes without retraining, and v1</b>: rewrite, bf16 tensors and a slower coder save about 0.17 MB on top of the best QAT checkpoint</summary>
<p><b>In short.</b> Three changes shrink the stored weights without changing the model's predictions (or changing them by under 1e-5 nats/token). Together with the best QAT checkpoint they form "v1", the baseline for all later work (user decision 2026-12-06). v1 is being measured exactly (real exporter, C++ decoder, cmix replay).</p>
<ul><li><b>Exact weight rewrite</b> (<code>scripts/weight_sym/rewrite/</code>): sort the 12 MLPs' hidden units and the 18 KDA gate low-rank pairs, delta-code the sorted scales: the weight file goes from {rw['base_bytes']:,} to {rw['c2_bytes']:,} B, {rw_mb:+.3f} MB of S after {rw['decoder_growth_upx_bytes']} B of decoder code; the C++ inference gives byte-identical probabilities on {rw['infer_tokens']:,} tokens. Why the gain is small: Sec. <a href="#sec-4-3">4.3</a>.</li>
<li><b>fp32 tensors stored as bf16</b> (score03, <code>scripts/free_bytes.py</code>): {sc["fb_fp32bf16"]["nats_per_token"]:.5f} against {sc["qat_q02_e16_lrh"]["nats_per_token"]:.5f} nats/token; halves the 97 KB per copy of fp32 tensors, about &minus;0.1 MB of S (estimate). Scales on an 8-bit log grid cost +0.0003 nats/token for a few KB: not used.</li>
<li><b>Slower-adapting weight coder</b>: &minus;0.056 MB (Sec. <a href="#sec-3-6">3.6</a>).</li>
<li><b>Caveats</b>: the bf16 and coder savings are estimates until the real exporter and C++ decoder exist (v1 build in progress); the total is about 0.17 MB of the 2 to 3 MB target.</li></ul>
</details>

<details id=sec-3-8><summary><b>3.8 Context across articles</b>: worse; merging consecutive articles costs +0.0244 nats per symbol on data-5</summary>
<p><b>In short.</b> The record codes each article as an independent sequence. The shipped model's loss by position shows no sign of missing context, and training with consecutive articles merged into one sequence made the model worse.</p>
<ul><li><b>Position check</b>: the shipped model's whole-stream loss by position (Table <a href="#tab-5">5</a>) is lowest in the first 128 tokens of each article (article headers are formulaic).</li>
<li><b>Merge run</b> (s_merge, data-5, 64 epochs, <code>train_scratch.py --max-merge</code> = upstream's <code>max_merge_tokens</code>; the KDA state and the 1024-token window carry across boundaries in training and eval): control 1.0380 nats/ref symbol (sd 0.0028, 3 seeds). Paired by seed: documents of up to 131,072 tokens <span style='color:#f66'>+0.0244</span> on all 3 seeds; up to 16,384 tokens <span style='color:#f66'>+0.0019</span> (2 seeds).</li>
<li><b>Analysis and caveats</b>: merged runs predict about 9k more article-first symbols, which explains about 0.001; the rest is likely the training regime (fewer, longer documents give less varied micro batches). Not tried: train per article and score with merged context. Fable's CPU probe found that match, cache and cross-article inputs save at most 0.0014 nats/token, since the transformer already memorises repeats.</li></ul>
<table id=tab-5><caption><b>Table 5.</b> Shipped model, nats/token by position of the predicted token inside its article. <b>Data:</b> no training; scored on the whole stream.</caption>
<tr><th>position</th><th>tokens</th><th>nats/token</th></tr>{t5}</table>
</details>

<details id=sec-3-9><summary><b>3.9 Preprocessing: tokenizer, phrases, learned segmentation, dictionary, capitals</b>: only the regrouped dictionary gains (about &minus;0.2 MB, needs a rebuild); implied capitals lose (+0.0076 nats per symbol)</summary>
<p><b>In short.</b> The record's word dictionary (WRT) is hard to beat: replacing it with learned segmentations or a tokenizer is worse by 1.3 to 22 MB, and phrase codes cannot remove more than about 0.14 MB. Regrouping the same dictionary words by corpus statistics gains about 0.3 MB of code (about 0.2 MB of S), and the header-stream transforms about 0.15 MB; both change the stream and wait for one joint rebuild.</p>
<ul><li><b>Lightweight tokenizer</b> (s_tok, data-5, 48 BPE merges, 22% fewer positions): 1.1029 nats/symbol against 1.0383 for byte controls (3 seeds each), <span style='color:#f66'>+0.0645</span>, 25 seed sd. Killed.</li>
<li><b>Phrase replacement</b> (Fable, CPU, whole stream with the shipped model's per-symbol nats): a replace-all moves information but does not remove it; only nats spent after a phrase is already determined can go, and the model is calibrated. 628 phrases save +0.016 MB, 5,265 phrases +0.14 MB at best; not built. Scripts: <code>scripts/phrase_probe/</code>.</li>
<li><b>Preprocessing rethink</b> (Fable, CPU): header-stream timestamps and ids (about &minus;0.10 MB) and interlanguage links equal to the title (about &minus;0.05 MB) are measured and low risk; article order, space stuffing and census-bot numbers are speculative. Scripts: <code>scripts/prep_probe/</code>.</li>
<li><b>Learned segmentation replacing WRT</b> (s_lbpe, data-5, 64 epochs, 2-3 seeds per arm, nats per reference symbol plus dictionary cost against <code>wrt</code> 1.0394): <code>wsub</code> <span style='color:#f66'>+0.0157</span>, <code>wphr</code> <span style='color:#f66'>+0.0227</span>, <code>wfreq</code> <span style='color:#f66'>+0.0338</span>, <code>lsub</code> <span style='color:#f66'>+0.0533</span>, <code>bpe</code> <span style='color:#f66'>+0.278</span> (88 epochs to match positions: +0.170). PPMd and cmix without the transformer were also worse in every arm. The no-dictionary <code>raw</code> arm looked better at 64 epochs but trains on 49% more positions; at matched positions (43 epochs, s_lbpe4) it is {raw43_txt}. Scripts: <code>scripts/lbpe/</code>.</li>
<li><b>Regrouped dictionary</b> (<code>scripts/lbpe/dict_cluster.py</code>): same words and code lengths, moved between code blocks by balanced exchange clustering on 75M word pairs, so the first code byte is a better word class (held-out mutual information 0.819 &rarr; 1.009). Paired by seed against <code>wrt</code> (3 seeds): <code>wcl2a</code> <span style='color:#4af'>&minus;0.0028</span> (paired sd 0.0009), <code>wcl2</code> &minus;0.0023, <code>wcl1</code> &minus;0.0021, frequency order inside blocks +0.0001, shuffled words <span style='color:#f66'>+0.0285</span>. The hand-made grouping is worth about 2.3 MB to the transformer and the learned one adds about 10%. With PPMd &minus;0.0015, cmix &minus;0.14% and a 9 KB larger dictionary, <code>wcl2a</code> is worth roughly &minus;0.2 MB of S.</li>
<li><b>Implied capitals</b> (user request; Fable, <code>scripts/cap/</code>): after rule-based contexts such as a sentence end, the capital flag is implied and only its absence is coded. Exact round trip on the full 895 MB and 768k unit tests; &minus;1.21% symbols on data-5, &minus;1.39% on the main body. CPU: PPMd +0.0035 nats/symbol, cmix +0.21% (slightly worse); transformer (s_cap, data-5, 64 epochs, 3 seeds, nats per reference symbol): <code>wcap</code> 1.0470 against <code>wrt</code> 1.0394, <span style='color:#f66'>+0.0076</span>; <code>wcl2acap</code> 1.0441 against <code>wcl2a</code> 1.0366, <span style='color:#f66'>+0.0075</span>. Fewer symbols, but each implied capital moves its cost to the next word. Killed.</li>
<li><b>Caveats</b>: all data-5; every stream change needs new PPMd priors (7.5 h on one core) and a retrained transformer, so the gains here are not additive with QAT gains until one joint rebuild is trained and scored.</li></ul>
</details>

<details id=sec-3-10><summary><b>3.10 Pass-through: how much of a transformer gain reaches the archive</b>: {pt_short}</summary>
<p><b>In short.</b> cmix mixes the transformer with about 460 other models, so 1 MB less transformer code shrinks the archive by less than 1 MB. Two whole-stream replays measure the ratio; Table 1's code columns assume 1:1.</p>
<ul><li><b>Method</b>: replay two probability files through the record's cmix (<code>cmix -e ... --load-transformer-probs</code>, <code>ilhp01_replay.sbatch</code>): the shipped int4 model's and its bf16 parent's distributions ({gap * MB:.2f} MB apart in code). Files come from <code>score_model.py --save-probs</code> (224 GB each).</li>
<li><b>Bug found and fixed</b>: the first replay coded the archive at 113.25 MB with cmix reporting a transformer loss of 10.3 nats/token: my files put the prediction of token k in row k, while cmix reads row k as the distribution of token k+1. The rows were shifted, <code>score_model.py</code> now writes cmix's convention, and the replay script aborts if cmix's first loss reading exceeds 2 nats/token.</li>
{rp_txt}
<li><b>Caveats</b>: the ratio is measured for one pair of models (the quantization gap); a gain of a different kind (for example on rare words) could pass through at a different rate.</li></ul>
</details>

<h2 id=sec-4>4. Handoff: where things are and what to try next</h2>
<h3 id=sec-4-1>4.1 Where things are</h3>
<ul>
<li><b>Code and results</b>: <code>research/hutter_prize/</code> in the ilogs repo (<code>scripts/</code>, <code>sweeps/</code> one line per run, <code>results/*.jsonl</code> every number in this report, <code>report_01.py</code> builds this page).</li>
<li><b>Large files</b> (<code>{H}/</code>): <code>train_data/</code> whole-stream tokens + PPMd priors (230 GB), <code>data-5/</code>, <code>train/fx2-cmix-T/</code> upstream training code with the checkpoints in <code>models/</code> (6m.tch, 6m-q4-fp32.tch = shipped, 8m.tch, 10m.tch), <code>build/fx2-cmix-T/run/</code> the built compressor, <code>runs/qat/</code> and <code>runs/scratch/</code> every trained model (model.tch + result.json + train.jsonl), <code>replay/</code> cmix replays, <code>logs/</code> slurm logs.</li>
<li><b>Python envs</b>: <code>/data20/chandan.singh/venvs/hutter-fx2-fla061</code> (training and scoring), <code>hutter-fx2-uvpy</code> (upstream lockfile); both use the interpreter in <code>/data20/chandan.singh/cache/uv-python</code>. Toolchain for building cmix: <code>{H}/toolchain</code>.</li>
<li>Everything above is readable by all users. Probability files for replays are deleted after use (224 GB each); regenerate with <code>sweeps/score01_whole_6m_probs.txt</code>.</li>
<li><b>To run jobs as another user</b>: 25 files in <code>scripts/</code> and <code>sweeps/</code> hard-code my paths, and the outputs (<code>runs/</code>, <code>logs/</code>, <code>probs/</code>, <code>replay/</code>, <code>results/</code>, <code>TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton</code>) are not writable by others. Make a new dir R2 on /data20, copy <code>{H}/train</code> and <code>build</code> (under 0.4 GB), symlink <code>train_data</code>, <code>data-5</code> and <code>toolchain</code> read-only from mine, then run <code>grep -rl chandan.singh scripts sweeps</code> and replace <code>{H}</code> with R2, the repo path with your clone, and the Triton cache with your own; the venvs can stay where they are (read-only use).</li>
</ul>
<h3 id=sec-4-2>4.2 Pitfalls</h3>
<ul>
<li><b>P4 preemption</b>: training and scoring resume (submit with <code>--requeue</code>); cmix replays and full compressions cannot resume and take 15-57 h on one core.</li>
<li><b>/data20 is NFS</b> (about 100 MB/s cold): sweeps read the 230 GB priors once up front (<code>WARM=1</code>); do not write a 224 GB file in the same job that reads the priors.</li>
<li><b>Never torch.compile upstream QAT without the "pre" fix</b>; the loss silently gets 2.4% worse.</li>
<li><b>cmix probability files</b>: row k = distribution of token k+1; check cmix's printed "transformer loss" (about 0.9) before trusting a replay.</li>
<li><b>data-5 overstates gains</b> and is memorised by long runs; seed noise at 16 epochs is {sd * MB:.2f} MB. Confirm anything promising on the whole stream with seeds.</li>
</ul>
<h3 id=sec-4-3>4.3 Ideas not yet tried, roughly in order</h3>
<ul>
<li><b>Rest of the quantization gap</b> ({(gap + qn[qbest][0]) * MB:.1f} MB left): rounding-aware methods on top of QAT (learned rounding, GPTQ-style error feedback), finer scale groups for the most sensitive matrices (costs scale bytes), or QAT with the cooldown numerics in the loop.</li>
<li><b>Make the weights cheaper to code</b>: the weights take 2,930,652 B (upstream's lossless FX2TFWC2: 5,868,864 int4 weights at 3.786 bits each = 2.78 MB, the rest scales and small tensors) and count twice in S (the compressor and the self-extracting archive each carry a copy), so 5.86 MB or 5.8% of S. Each 0.1 bit/weight saved is worth 147 KB of S, so cutting 1 bit/weight (1.47 MB of S) pays if the loss rises by less than {1.47 / MB:.4f} nats/token. A review with Fable 5.2 measured the shipped weights on CPU (<code>scripts/weight_stats_[1-4].py</code>) and ranked the options below.
<ul>
<li><b>What the measurements show.</b> The int4 codes are i.i.d. clipped Gaussians (entropy 3.786 bits, matching the coder; 10.7% zeros, 8.7% at the clip ±7); per-tensor tables or row/column context save under 13 KB, less than their side information. Corresponding matrices in adjacent blocks are uncorrelated (cosine at chance; the block-to-block delta has 1.5-1.7x the energy of the matrix), and MLP and gate matrices are full rank (effective rank 161-163 against 169 for noise; only q/k are mildly low rank). The 15-level clip is the main inefficiency: on the bf16 parent's weights at about 3.79 bits, an unclipped, entropy-coded uniform grid has 3.4x lower weight MSE than the shipped clipped grid (0.0075 against 0.0254), or matches the best clipped MSE at about 0.2 bit less.</li>
<li><b>Reading of Table 1.</b> 16 layers buy 2.09 MB of code for 1.93 MB of weights and adapters 0.45 for 0.39, so the shipped size sits near the point where a weight bit is worth what it costs. Schemes that only remove information from the weights (sharing, deltas, pruning, fewer levels) should lose about what they save unless they target bits the loss does not use. The -0.06 and -0.16 MB nets are within seed noise (sd of a two-run difference about 0.24 MB).</li>
<li><b>1. Unclipped grid with a rate term (rate-aware QAT).</b> Widen from 15 to 63 levels (clamp ±31; still int8 in the kernels), start from the best continued-QAT checkpoint (function-preserving), and add λ·Σ bits(code) to the loss with λ = 2·ln2/{FULL_PRED/1e6:.1f}M = 2.4e-9 nats/token per weight bit (the true exchange rate, two copies). Bits come from a running per-type histogram with a straight-through gradient; the decoder's adaptive bit-tree just gets 63 symbols. Expected -0.3 to -1.0 MB. Cheapest decisive test: clamp ±15, no rate term, 4 epochs at lr/2 against a 4-epoch control (0.15 node-hours); the rate rises at most 0.16 bit (+0.24 MB), so it passes if the loss falls more than 0.0022 nats/token beyond the control. Full run with 3 values of λ: about 0.9 node-hours.</li>
<li><b>Measured since (q03): fewer levels fail</b>, and so do mixed precision and ternary (Sec. <a href="#sec-3-5">3.5</a>). The model sits in an optimum tuned to its exact 15-level rounding, and extra freedom (31 levels) destabilises it, so by the agreed rule the weight-rate line (ideas 1, 2 and 4) is closed; idea 3 (free bytes) and the exact rewrite remain (Sec. <a href="#sec-3-7">3.7</a>).</li>
<li><b>2. Sensitivity-aware bit allocation.</b> Every row now gets about 3.8 bits regardless of how much the loss cares; with the rate term of idea 1, insensitive rows can widen their step, down to all zeros (mixed 3/4-bit is the hard version). Gain at equal loss is about 0.36·σ² bits, σ = sd across rows of ln(Fisher × step²): 0.25 MB for a 2x spread, 1.0 MB for 4x. First test: one gradient pass on data-5 to measure σ (under 0.1 node-hours); drop the idea if σ &lt; 0.5.</li>
<li><b>3. Free bytes, no training.</b> The non-int4 part is 153 KB per copy (28,281 fp32 parameters at 27.5 bits each = 97 KB, scales 23 KB, names and metadata 6.6 KB). Store fp32 tensors as bf16 or 8-bit, drop names (fixed order), code scales as 8-bit log steps: about -0.12 to -0.15 MB of S for under 0.001 nats/token; costs one scoring pass and a decoder change.</li>
<li><b>4. Fewer q/k dims in softmax blocks 3, 7, 11</b> with a group penalty on (q_i, k_i) pairs: 101-105 of 192 dims carry 99% of the |q_i||k_i| product in blocks 3 and 11. At most -0.07 to -0.1 MB; only if idea 1 does not already zero them.</li>
<li><b>5. Not recommended: cross-layer deltas, low-rank or sparse adapters on a shared base.</b> Coding a delta saves -0.5·log2(1-ρ²) bits per weight; the measured correlation ρ is 0.000, and reaching 0.5 bit needs ρ about 0.8, i.e. layers sharing most of their energy, which is close to the hard sharing that lost 3-7 MB on data-5 (Table A1). A soft pull toward W_l-1 is a rate penalty with an arbitrary prior mean; idea 2 (zero mean, optimizer chooses where to drop bits) dominates it. Shared codebooks, tensor-train or Kronecker factors fail for the same reason given full-rank MLPs, vector or trellis quantization is bounded at about 0.25 bit (0.37 MB) at equal MSE, and a learned context model for the codes has nothing to model.</li>
<li><b>Not worth it: exact weight symmetries.</b> A second Fable 5.2 review (<code>scripts/weight_sym/</code>, using an emulation of the weight coder that reproduces the shipped file to 17 B) asked whether rewriting the weights by output-preserving symmetries (unit permutations, sign flips, rescalings, rotations) makes them cheaper to code. Activations are int8 before every int4 matmul, so permutations are bit-exact but relu&sup2; rescalings and rotations are not (rotations need requantization and QAT; transform coding gain 0.008 bit/weight, about 12 KB of S). On i.i.d. codes a canonical order saves only log2(n!) per group: 12 MLPs &times; 768! = 75,113 bits, and all discrete symmetries together at most 24 KB of S. Measured, cumulative: folding the KDA q/k/v row scales into the fp32 conv and setting embedding scales to 1 saves 8.6 KB of S (exporter only); sorting MLP units by up-row scale another 6.0 KB (bit-exact); a delta coder for the sorted scales with a tie-break another 11.5 KB (about 30 lines in the C++ decoder). Total about 26 KB of S, 2.6% of the 1% threshold. <b>Done for the exact part</b> on the best QAT checkpoint (<code>scripts/weight_sym/rewrite/</code>, outputs in <code>{H}/rewrite/</code>): sorting the 12 MLPs and 18 KDA gate low-rank pairs and the extended coder take the real weight file from {rw['base_bytes']:,} to {rw['c2_bytes']:,} B; minus {rw['decoder_growth_upx_bytes']} B of decoder code that is {rw_mb:+.3f} MB of S (Table 1). The C++ transformer inference (TransformerOpt, as linked into cmix) gives byte-identical probabilities and logits for the original and rewritten weights on {rw['infer_tokens']:,} tokens (256 articles, same SHA-256). The scale folds were left out because they move predictions at 1e-7 (another {rw['excluded_fold_per_copy_bytes'] * 2 / 1e3:.1f} KB of S).</li>
<li><b>Measured since (s07): training larger and pruning fails</b> (Sec. <a href="#sec-3-3">3.3</a>).</li>
<li><b>Outlook.</b> Fable's estimate for the stack (QAT -0.49, ideas 1+2 -0.3 to -1.0, idea 3 -0.13) is -0.9 to -1.6 MB: about 60% chance of the 1% threshold, about 15% of 2% (needs cheaper bits to make the 16-layer model net positive), and 3% needs a modelling gain (a longer or better bf16 recipe) or the cmix side. Two cheap diagnostics it suggested: a 1-epoch continued-QAT run (if it gives most of the -0.38 MB of 4 epochs, the gain is a numerics or scale mismatch being repaired), and checking the claim that the gap sits in the weights by QAT with activation quantization off from the start.</li>
</ul></li>
<li><b>CPU-side changes with no weight cost</b>: an online-adapted output bias or small head for the transformer during compression, or changes to how cmix mixes the transformer (needs C++ work and replays to measure).</li>
<li><b>Measure the pass-through first</b> (Sec. <a href="#sec-3-10">3.10</a>): it scales every number in Table 1.</li>
<li><b>Before any submission</b>: port changes to the C++ inference, check CPU time on one core, and run <code>roundtrip.sh</code> end to end (needs a partition with a longer time limit than P4's 24 h).</li>
</ul>

<h3 id=sec-4-4>4.4 Discussion log and experiments in flight (2026-12-05 and 2026-12-06)</h3>
<p>Dated notes on what was discussed with the user and Fable 5.2 and what is running. Finished results are written up in Sec. <a href="#sec-3">3</a>; this list only points there.</p>
<ul>
<li><b>2026-12-05, Fable brainstorm, CPU measurements.</b> (a) Pass-through read from the two running replays at 27% of the stream: 0.76 (0.72 to 0.81 per 10M-token window), so 1 MB of S = 0.0124 nats/token (Sec. <a href="#sec-3-10">3.10</a>). (b) Output-side online corrections of the shipped model's distribution (temperature, bias, order-1/2 bias, a dense 205x205 head, mixing with PPMd) save at most 0.0013 nats/token on a 36M-token sample: the model is calibrated (mean entropy 0.861 against loss 0.859). (c) Match, cache and cross-article inputs save at most 0.0014 nats/token. (d) One bf16 epoch is 6.2 H100-minutes, so the record's 320 epochs are about 4 node-hours.</li>
<li><b>Throughput / MFU</b> (Table <a href="#tab-8">8</a>): one run per H100 already gets nearly all the throughput; 2 to 4 runs per GPU under CUDA MPS add 4-5%, without MPS they lose 13-15%. MFU stays at 6-9% because the model is small (d_model 192) and its kernels are bound by memory bandwidth. The sweep launcher has <code>PER_GPU=k MPS=1</code>; short runs share a GPU two at a time.</li>
<li><b>2026-12-05 results</b>: lightweight tokenizer, phrase codes, preprocessing rethink, learned segmentation and the regrouped dictionary: Sec. <a href="#sec-3-9">3.9</a>; context across articles: Sec. <a href="#sec-3-8">3.8</a>; q05 rounding-aware QAT: Sec. <a href="#sec-3-6">3.6</a>; ternary stage 1 (stopped): Sec. <a href="#sec-3-5">3.5</a>; score03 window and free bytes, q04 learning rates: Sec. <a href="#sec-3-4">3.4</a> and Sec. <a href="#sec-3-7">3.7</a>.</li>
<li><b>2026-12-06, v1</b> (user decision): q02_e16_lrh + exact rewrite + fp32 tensors as bf16 + slower weight coder is the new baseline; later changes are built on it. Stream changes (regrouped dictionary, header-stream transforms, implied capitals) wait for one joint rebuild (Sec. <a href="#sec-3-7">3.7</a>).</li>
<li><b>2026-12-06, running</b>: mixed-precision QAT (mp01, Sec. <a href="#sec-3-5">3.5</a>); implied capitals on the GPU (s_cap, Sec. <a href="#sec-3-9">3.9</a>); q06 64-epoch QAT with EMA, model soups and q07 learning-rate schedules and data-order seeds (Sec. <a href="#sec-3-4">3.4</a>); s08 longer bf16 training and s09 seed selection (Sec. <a href="#sec-3-3">3.3</a>); cluster-specific weight deltas (test-time adaptation by article cluster, smoke test); cmix mixing changes in C++ (Fable, 5% prefix replays); report 02 on the model's frequent errors.</li>
<li><b>Replays are not checkpointed.</b> cmix has no save/restore; the user decided to leave the two replays at P4 without process checkpointing (DMTCP was considered).</li>
</ul>
<table id=tab-8><caption><b>Table 8.</b> Total training throughput of 1 to 4 concurrent runs on one H100 (<code>scripts/ilhp01_conc_bench.sh</code>). <b>Data:</b> trained on data-5 (4 epochs each); throughput measured after compilation. Diff in % against one run of the same kind.</caption>
<tr><th>kind</th><th>runs</th><th>pack</th><th>MPS</th><th>tokens/s (sum)</th><th>vs 1 run (%)</th></tr>{t8}</table>

<h2 id=sec-5>5. How the record works, and the size of every part of its transformer</h2>
<p>Sources: upstream's <code>README.md</code> and <code>writeup.md</code>, <code>src/predictor.cpp</code> and the training recipes in <code>{H}/build/fx2-cmix-T</code>. Sec. 5.1 is the short version; each later subsection adds detail.</p>
<h3 id=sec-5-1>5.1 The idea in one paragraph</h3>
<p>Compressing a file is the same problem as predicting it: an arithmetic coder turns a predictor that gives the true next symbol probability p into about -log2 p bits, so the archive size is the predictor's total cross-entropy on enwik9. fx2-cmix-T is the previous record fx2-cmix (Kaido Orav and Byron Knoll), a cmix-family compressor that mixes hundreds of hand-built statistical models, with one change: its small LSTM, trained online during compression, is replaced by a 6M-parameter transformer trained offline on GPUs for 26 hours. The transformer's weights ship inside both the compressor and the self-extracting archive (2.93 MB each), and it runs on one CPU core with int8 kernels within the 50-hour limit. Because the weights were trained on enwik9 itself, the compressor is specialised to that file.</p>
<h3 id=sec-5-2>5.2 The pipeline, end to end</h3>
<ol>
<li><b>Preprocess</b> enwik9 (inherited from fx2-cmix; code in <code>src/readalike_prepr/</code> and <code>src/preprocess/</code>), in three invertible steps:
<ul>
<li><i>Article order.</i> Articles are permuted so that similar articles sit next to each other (upstream clustered article embeddings; the permutation ships as <code>src/readalike_prepr/data/new_article_order</code>), which helps every model that learns from recent context.</li>
<li><i>Wiki clean-up</i> (from phda9, Alexander Rhatushnyak's earlier Hutter Prize entries; <code>phda9_preprocess.h</code>). The XML wrapper of each page (namespace, id, revision, timestamp, contributor) is moved out of the text into a separate header stream that is stored compactly, for example ids as differences from the previous id and timestamps as small numbers. HTML entities such as <code>&amp;amp;</code>, <code>&amp;quot;</code> and numeric <code>&amp;#...;</code> are turned into the characters they stand for, and the interlanguage links at the end of articles go to a third stream. The decompressor reverses each step exactly.</li>
<li><i>Word replacement</i> (a WRT-style dictionary transform, <code>dictionary.cpp</code>). A built-in list of 44,515 lowercase English words (<code>dictionary/english.dic</code>, 412 KB; upstream chose the order, and the first entries get the shortest codes) maps each word to a code of 1 to 3 bytes with the high bit set: the first 80 words get one byte (0x80 + index), the next 3,840 two bytes, the rest three bytes. Capitalisation becomes a flag byte before the code (0x40 for a capitalised word, 0x07 ... 0x06 around an all-caps run), and any literal byte that would clash with a code or flag is preceded by an escape byte 0x0C. Words not in the list stay as plain letters. Common words therefore become one or two symbols, so each model sees more text per symbol of context and word identity is explicit.</li>
</ul>
The result is a stream of {FULL_TOKENS:,} symbols that use only 205 distinct byte values (about 59% of enwik9's 10<sup>9</sup> bytes), so the transformer's vocabulary is 205.</li>
<li><b>Predict</b> each symbol from everything before it with the cmix predictor (Sec. 5.3). The symbol is coded as a sequence of binary decisions, each halving the range of remaining vocabulary indices (about 7.7 decisions per symbol), and every decision gets a probability.</li>
<li><b>Code</b> each decision with a binary arithmetic coder. The decompressor runs the identical predictor and reads the decisions back, so every model must give bit-identical outputs on both sides (hence the compiler flag <code>-mrecip=none</code>, which avoids CPU-dependent float instructions).</li>
<li><b>Package</b>: the compressed stream, the decompressor and its copy of the transformer weights form <code>archive9</code>; S = compressor size + archive9 size = {L:,} B.</li>
</ol>
<h3 id=sec-5-3>5.3 Inside the cmix predictor</h3>
<ul>
<li><b>Models (461 inputs).</b> A bracket model, the fxcm model (fx-cmix's large set of context models), direct, indirect and match models (what followed the last occurrence of the current context), a PPMd byte model, and the byte mixer, which carries the transformer's distribution. Each model outputs a probability for the next binary decision.</li>
<li><b>From a byte distribution to a decision.</b> PPMd and the transformer predict a full distribution over the 205 symbols. For the current decision, the byte model sums the probability of the symbols in the upper half of the remaining range and divides by the total over the range, then narrows the range once the decision is known.</li>
<li><b>Mixing.</b> Layer 1 has 23 gated linear mixers over the 461 stretched (logit) inputs; each picks its weight set by a different context (recent bytes, word, match length, line position and others) and learns online. Layer 2 is one mixer over the 23 outputs plus the fxcm and transformer inputs. An SSE stage (secondary estimation, a learned map from probability and a small context to a corrected probability) gives the final value. When the transformer's distribution makes the decision certain, its value is used directly.</li>
<li><b>The transformer's role.</b> It replaces the LSTM, which had 0.4M parameters, trained online and coded 1.23 nats per symbol on its own; the transformer codes 0.911. In the record's version, the PPMd distribution was the LSTM's input; it is now the transformer's second input (Sec. 5.4). How much of a transformer gain survives this mixing is what the replay in Sec. <a href="#sec-3-10">3.10</a> measures.</li>
</ul>
<h3 id=sec-5-4>5.4 Inside the transformer</h3>
<ul>
<li><b>Inputs and outputs.</b> One symbol is one token (no tokenizer). At each position the model sees the token embedding and an embedding of PPMd's predicted distribution for the next symbol (the prior embedding), and outputs a distribution over the 205 symbols. Each article is a separate sequence that starts with empty context (pieces of at most 2<sup>17</sup> tokens), so the transformer does not see across articles; the cmix models do.</li>
<li><b>Layers</b> (Fig. <a href="#fig-1">1</a>). 12 blocks with d_model 192. Nine blocks use Kimi Delta Attention (KDA), a linear-attention layer with a fixed-size recurrent state, so its cost per token does not grow with context; blocks 3, 7 and 11 use softmax attention over a sliding window of 1024 tokens with RoPE and query-key normalisation. Upstream found 75% linear layers gave lower loss than 20-100%, and a 512 window worse than 1024. Every block has a relu&sup2; MLP (192 to 768 to 192), which holds 60% of the parameters. Smaller pieces from modded-nanogpt: U-Net skip connections between early and late blocks, a per-block re-injection of the token embedding, embedding normalisation and a logit softcap of 15.</li>
<li><b>Training</b> (next-symbol cross-entropy on the whole stream, Muon optimizer, 8 RTX 5090 GPUs, 26 h): 320 epochs in bf16 without quantization (<code>training_recipes.train_6m</code>, giving models/6m.tch), then quantization-aware training in bf16 (<code>quantize</code>; 128 epochs in the recipe file, 256 in the writeup), then 16 epochs of QAT in fp32 at a small learning rate (<code>cooldown</code>, giving the shipped models/6m-q4-fp32.tch). The fp32 stage exists so the C++ port can be checked against a float32 reference.</li>
<li><b>Quantization</b> (a modified ParetoQ). Weights are 15-level integers (-7 to 7) with one bf16 scale per input channel; activations are 8-bit with one learned scale per site, so most matmuls run as int8 dot products. Embeddings and unembedding are quantized too. Upstream reports the quantized model's loss as 2.6% above bf16 (we measure 0.0288 nats/token, Table <a href="#tab-2">2</a>).</li>
<li><b>Storage.</b> The integer codes are stored with an adaptive range coder at 3.79 bits per weight instead of 4 (the FX2TFWC2 file, 2,930,652 B) and decoded once at startup. Sizes of every part are in Table <a href="#tab-7">7</a>.</li>
<li><b>Inference.</b> Hand-written AVX2 kernels (VPMADDUBSW does 32 int8 multiplies per instruction) for the matmuls and attention keep the transformer inside the time limit on one core. The transformer advances one token per symbol and its distribution is reused for all the binary decisions of that symbol.</li>
</ul>
<h3 id=sec-5-5>5.5 Architecture diagram and sizes</h3>
<figure id=fig-1>{arch_svg}
<figcaption><b>Fig. 1.</b> The shipped transformer (models/6m-q4-fp32.tch), drawn from its checkpoint by <code>scripts/arch_sizes.py</code>. Left: the data flow for one
byte (the model runs over each article as a sequence); grey blocks use KDA linear attention, orange blocks sliding-window softmax attention, and dashed blue
arcs are the U-Net skips. Right: every tensor of each block type with its shape, parameter count and storage format (blue int4, red fp32); every
block also has the same MLP. Totals: {arch['total']:,} parameters, {arch['int4']:,} of them int4.</figcaption></figure>
<table id=tab-7><caption><b>Table 7.</b> Parameter and byte budget of the shipped transformer by part. Stored bytes estimate each part at upstream's coding rates
(int4 at {arch_figure.INT4_BITS} bits per weight, fp32 at 4 B); the scales, names and coding overhead row is the remainder of the actual {arch['file']:,}-byte file.
Share of S counts both copies (compressor and self-extracting archive).</caption>
<tr><th>part</th><th>params</th><th>% of params</th><th>format</th><th>stored KB</th><th>% of S (2 copies)</th></tr>{t7}</table>

<details id=sec-6><summary><b>6. Tooling built</b>: compiled exact QAT, faster bf16 training, resumable sweeps, whole-stream scorer</summary>
<ul>
<li><b>Training speed</b> (Table <a href="#tab-6">6</a>): 2-4 micro batches per forward, Muon's Newton-Schulz batched by shape (bit-identical), batches built in worker processes into pinned shared memory, fla 0.6.1 (<code>make_venv_fla061.sh</code>; data-5 score within 3e-5). Kernel time at pack 4: {prof}. MFU is low because d_model 192 makes every op memory-bound.</li>
<li><b>Exact compiled QAT</b>: Sec. <a href="#sec-3-4">3.4</a>. Two earlier fixes ("bits", "op") were exact but lost the speedup.</li>
<li><b>Sweeps</b>: <code>ilhp02_sweep.sbatch</code> runs one sweep line per GPU (SCRIPT = train_scratch.py or qat_train.py), skips finished runs, and every run checkpoints every 500 steps and resumes after preemption (resume checked to 5e-5 of an uninterrupted run).</li>
<li><b>Scoring</b>: <code>score_model.py</code> scores any checkpoint on the whole stream with a parallel ordered loader ({sc['w_6mq4']['seconds']/60:.0f} min for an int4 model, {sc['w_6m_probs']['seconds']/60:.0f} min for bf16), with loss by position and article length, per-token nats and cmix probability files.</li>
</ul>
<table id=tab-6><caption><b>Table 6.</b> Training throughput, M tokens/s, one H100 (diffs against the first row of each block). <b>Data:</b> short benchmark runs on data-5 (speed does not depend on the data). MFU counts 6 x matrix
parameters + softmax attention. "Same math" = same loss as upstream on a fixed batch (within 2e-4).</caption>
<tr><th>setup</th><th>M tokens/s</th><th>MFU %</th><th>same math</th></tr>{t6}</table>
</details>

<details id=sec-a><summary>All from-scratch runs on data-5 (Table A1)</summary>
<table id=tab-a1><caption><b>Table A1.</b> Every early from-scratch run (64 epochs unless in the last block). <b>Data:</b> trained and scored on data-5 only (first 5%); net = data-5 differences scaled to the whole stream's token count. Diffs against base12 (shaded); code, weight
and net = change of S in MB at the contest's scale, negative = better (blue).</caption>
<tr><th>run</th><th>layout</th><th>params</th><th>CPU</th><th>nats/token</th><th>code</th><th>weight</th><th>net</th><th>M tok/s</th><th>min</th></tr>{ta1}</table>
</details>

<details id=sec-b><summary>Gated second pass fine-tunes (Table A2)</summary>
<table id=tab-a2><caption><b>Table A2.</b> Gated second pass fine-tunes, 4 epochs of QAT. <b>Data:</b> trained and scored on data-5 only. Diffs: against the shipped model ({d5['nats_per_token']:.4f}) and against the no-loop control.</caption>
<tr><th>loop layers</th><th>gate lr mult</th><th>extra params</th><th>nats/token</th><th>vs control</th><th>mean |g|</th></tr>{ta2}</table>
</details>

<details><summary>Computational cost</summary><ul>
<li><b>cmix-neif 2.0 (Table <a href="#tab-n1">N1</a>), final, 2026-12-07</b>: all Hutter GPU jobs on 2026-12-06 and 07 used about 110 H100-hours (13.8 node-hours), nearly all for the 23 cmix-neif 2.0 arms (the final four, &lambda; x3, &lambda; x4, low lr 16 epochs and the dictionary, used 19 H100-hours), run as single-GPU P3 jobs (at most 12 at once); an 8-epoch arm takes about 3.5 h of training plus 30 min of strict scoring. Continued QAT runs at 397K positions/s per H100 (23 min per full-stream epoch, about 3% MFU at 94% SM utilization; the model is 9.3M parameters at d_model 192), bf16 at 589K positions/s (about 5% MFU); distillation adds 30% per epoch, the repeated layer 5%. All Hutter CPU jobs that day used about 450 core-hours (CPU track knock-outs, tuning and fxcm removal about 130, profile 32, training-package build, and the fx2 replays), plus about 50 core-hours for the regrouped dictionary's training package (8 cores, 6 h).</li>
<li>GPU: about {gpu_h:.0f} H100-hours ({gpu_h/8:.1f} node-hours) in total, all jobs on single H100s at P4: {len(R)} data-5 runs, {len(W)} whole-stream runs (16 epochs: {W['W16_base12_s0']['train_wall_s']/3600:.1f} h each for 12 layers at {W['W16_base12_s0']['tokens_per_s']/1e6:.2f}M tokens/s), {len(Q)} QAT runs (16 epochs: {Q['q02_e16']['train_wall_s']/3600:.1f} h at {Q['q02_e16']['tokens_per_s']/1e6:.2f}M tokens/s), {len(F)} fine-tunes and the scoring passes.</li>
<li>CPU: about {cpu_h:.0f} core-hours of cmix (the PPMd pass over enwik9, one invalid and one preempted replay), plus the two replays in progress (about 15-21 h each).</li></ul></details>

<details><summary>Reproducibility</summary><pre>
Goal: reproduce Hutter Prize report 01 (ilogs repo, research/hutter_prize/reports/01_runs_hutter.html): every number comes
from research/hutter_prize/results/*.jsonl; large files under /data20/chandan.singh/hutter ($R). All jobs: P4, one H100 per run.
1. Build: research/hutter_prize/scripts/setup.sh, build_fx2_cmix_T.sh (fx2-cmix-T @{UP_COMMIT}).
2. Data: scripts/make_training_data.sh (compressor --ppmd-only pass -> $R/train_data, about 8 h on one core);
   python scripts/make_prefix_data.py $R/train_data $R/data-5 29321929   (data-5, 9,286 articles).
3. Env: scripts/make_venv_fla061.sh.
4. Table 2: LIST=research/hutter_prize/sweeps/score01_whole.txt (and score01_d5, score01_whole_bf16, score02_gapsplit)
   sbatch scripts/ilhp01_score.sbatch (score_model.py; results/score.jsonl); C++ check: scripts/ilhp01_cpp_check.sbatch.
5. Tables 3 and A1: SWEEP=research/hutter_prize/sweeps/s06.txt DATA=$R/train_data WARM=1 sbatch --requeue scripts/ilhp02_sweep.sbatch
   (data-5 sweeps s01-s04 with DATA=$R/data-5; train_scratch.py; results/scratch.jsonl).
6. Table 4: SCRIPT=qat_train.py RUNS=qat RESULTS=qat SWEEP=research/hutter_prize/sweeps/q01.txt (then q02.txt) DATA=$R/train_data
   WARM=1 sbatch --requeue scripts/ilhp02_sweep.sbatch (results/qat.jsonl, scores in results/score.jsonl as qat_*).
7. Sec. 3.10: LIST=research/hutter_prize/sweeps/score01_whole_6m_probs.txt and score01_whole.txt with --save-probs, then
   PROBS=$R/probs/&lt;tag&gt;.f16 TAG=&lt;tag&gt; sbatch --requeue scripts/ilhp01_replay.sbatch (results/replay.jsonl).
8. Table 6: ilhp01_bench.sbatch, ilhp02_profile.sbatch (train_bench.py), ilhp02_qat_bench.sbatch (qat_bench.py); QAT check ilhp01_qat_check.sbatch.
9. Table A2: sbatch --export=ALL,GLR=400 scripts/ilhp01_loop_sweep.sbatch, and GLR=40 VARIANTS="0-11 9-11".
10. Fig. 1 and Table 7: cd $R/train/fx2-cmix-T and run scripts/arch_sizes.py with the fla061 venv (writes results/arch_6m_q4.json).
11. Sec. 4.3 weight statistics: in the same dir, run scripts/weight_stats_1.py ... weight_stats_4.py with the fla061 venv (CPU, prints the numbers quoted). Symmetries: PYTHONPATH=scripts/weight_sym, run s1_baseline.py, s2_exact.py, s3_alt.py, s4_rot.py. Exact rewrite row of Table 1: follow scripts/weight_sym/rewrite/README.md (rewrite.py, make in cpp_infer, run_infer.sh), numbers in results/rewrite.json.
12. Sec. 3 / Sec. 4.4 (2026-12-05 batch): Table 8 = sbatch scripts/ilhp01_conc_bench.sh; sweeps s08.txt, s_tok.txt (data from scripts/make_tok_data.py --k 48) via scripts/ilhp02_sweep.sbatch (PER_GPU=2 MPS=1 for the shared runs), q04.txt with SCRIPT=qat_train.py, score03.txt via scripts/ilhp01_score.sbatch after scripts/free_bytes.py; q03.txt for the level tests.
13. 2026-12-05/06 batch (Sec. 3.3-3.9): sweeps q05.txt, t01a.txt, t01b*.txt, sens01.txt, mp01.txt, q06.txt, q07.txt, s09.txt (SCRIPT=qat_train.py
    for q*, mp*, sens*), s_merge.txt, s_lbpe*.txt, s_cap.txt via scripts/ilhp02_sweep.sbatch; data for preprocessing arms from scripts/lbpe/build_all.sh
    and scripts/cap/; tables from scripts/lbpe/lbpe_collect.py, scripts/score_levels.py, scripts/sens_bytes.py + sens_table.py.
14. python3 research/hutter_prize/report_01.py
Sec. N / Table N1 (cmix-neif 2.0): neif2_table.py reads results/neif2_runs.jsonl (GPU arms: scripts/neif2/nt/run_one.sh via submit.sh sweeps/nt_full*.txt; dS via scripts/neif2/nt/ds.py), results/neif2_container.jsonl (scripts/neif2/nt/step0_entropy.py <run>/model.tch /data20/chandan.singh/hutter/neif2/ckpt/shipped_qrow.npz - out.json) and the CPU-track notes (notes/neif2_cpu_track.md, notes/neif2_training.md, notes/neif2_plan.md).
Layout: Sec. 3 has one collapsible per idea family (summary, method, numbers, caveats); Table 1's last column links to it;
Sec. 6 (tooling) is a collapsible at the end.
</pre></details>
</body></html>
"""


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w").write(render())
    print("wrote", OUT)
    subprocess.run(["python3", os.path.join(ROOT, "research/compress/reports/make_index.py")], check=True)


if __name__ == "__main__":
    main()
