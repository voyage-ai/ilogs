"""Report 01b Sec. 10.4: ilogs-gpu-v13 (v12's integer model on a faster integer engine, 32K segments with the adaptive drafter),
why v9 -> v10 -> v11 moved little end to end, the pruned tokenizer for v14, and the plan for v14 / v15.

Reads: results/v13_full (v11 vs v13 in the same jobs, 8,192 and 32,768), results/v13_reflect (step_probe.json from
data/benchmarks/hybrid_step_probe.py, tokenize.json from data/benchmarks/tokenize_speed.py), results/v10_full and
results/v11_full (v9 vs v10, v10 vs v11 in the same jobs), results/vocab_prune (pruned_ilogs-tok-p1.json,
check_ilogs-tok-p1.json, lossless_p1.json from data/benchmarks/vocab_prune_check.py).
"""
import json, os

import numpy as np

from ilogs_research.report_01b_v4 import RES
from ilogs_research.report_01b_v11 import PARTS, _dd, _loadp, _ratio


def _g(xs):
    return float(np.exp(np.log(xs).mean())) if xs else float("nan")


def _j(*p):
    f = os.path.join(RES, *p)
    return json.load(open(f)) if os.path.exists(f) else None


def _v13_pairs():
    V = _loadp("v13_full")
    out = []
    for part, name in PARTS:
        for S in (8192, 32768):
            a, b = V.get((part, S, "v13")), V.get((part, S, "v11"))
            if a and b:
                out.append((part, name, S, a, b))
    return out


def tab_v13(n_tab):
    rows, g = "", {S: {"r": [], "z": [], "u": []} for S in (8192, 32768)}
    for part, name, S, a, b in _v13_pairs():
        ra, rb = _ratio(a), _ratio(b)
        za, zb, ua, ub = a["batch"]["zip_s"], b["batch"]["zip_s"], a["batch"]["unzip_s"], b["batch"]["unzip_s"]
        g[S]["r"].append(ra / rb); g[S]["z"].append(za / zb); g[S]["u"].append(ua / ub)
        ok = "yes" if a["batch"]["roundtrip"] and b["batch"]["roundtrip"] else "<b>no</b>"
        rows += (f"<tr><td>{name}</td><td>{S:,}</td><td>{rb:.3f}</td><td>{ra:.3f} {_dd(ra, rb, '{:+.2f}%')}</td><td>{zb:.1f}</td>"
                 f"<td>{za:.1f} ({za / zb:.2f}x)</td><td>{ub:.1f}</td><td>{ua:.1f} ({ua / ub:.2f}x)</td><td>{ok}</td></tr>")
    if not rows:
        return "<p><i>v13 benchmark running (results/v13_full).</i></p>"
    for S in (8192, 32768):
        if g[S]["r"]:
            gr = _g(g[S]["r"])
            rows += (f'<tr class=mean><td colspan=2>geometric mean, {S:,}</td><td></td><td><span class="dd {"pos" if gr > 1 else "neg"}">'
                     f'({100 * (gr - 1):+.2f}%)</span></td><td></td><td>({_g(g[S]["z"]):.2f}x)</td><td></td><td>({_g(g[S]["u"]):.2f}x)</td><td></td></tr>')
    return (f'<table id=tab-{n_tab}><caption><b>Table {n_tab}.</b> ilogs-gpu-v13 against ilogs-gpu-v11 in the same job on one H100: '
            'both with the adaptive n-gram drafter (spec 3) at 8,192- and 32,768-token segments (v13 ships at 32,768), 1 MB parts '
            '(code and MongoDB: held-out 4 MB). v13 is v12&rsquo;s integer model (ilogs-int-v2-l20h) on the integer engine with '
            '16,384-row zip calls, tokenization in parallel pieces and a portable fingerprint. Ratio with the change from v11 '
            '(blue: better); zip and unzip in wall seconds with the multiple of v11&rsquo;s time (below 1 = faster). Both columns '
            'use the new parallel tokenizer, which every engine version now shares. Jobs 2665563-2665566.</caption>'
            '<thead><tr><th>part</th><th>segment</th><th>v11 ratio</th><th>v13 ratio</th><th>v11 zip</th><th>v13 zip</th>'
            f'<th>v11 unzip</th><th>v13 unzip</th><th>round trip</th></tr></thead><tbody>{rows}</tbody></table>')


def tab_reflect(n_tab):
    P = _j("v13_reflect", "step_probe.json")
    if not P:
        return ""
    rows = ""
    for pos in (1024, 4096, 8192, 16384, 32768):
        c = [P.get(f"{v}@{pos}") for v in ("v9", "v10", "v11")]
        cell = lambda r, k: f"{r[k]:.2f}" if r else "&ndash;"  # noqa: E731
        ideal = 18 * pos / (4 * pos + 14 * min(pos, 1088))
        meas = c[0]["attention_ms"] / c[1]["attention_ms"] if c[0] and c[1] else None
        gshare = 100 * 4 * pos / (4 * pos + 14 * min(pos, 1088))
        rows += (f"<tr><td>{pos:,}</td>" + "".join(f"<td>{cell(r, 'attention_ms')}</td><td>{cell(r, 'step_ms')}</td>" for r in c)
                 + f"<td>{'' if meas is None else f'{meas:.2f}x'}</td><td>{ideal:.2f}x</td><td>{gshare:.0f}%</td></tr>")
    return (f'<table id=tab-{n_tab}><caption><b>Table {n_tab}.</b> Where an unzip step goes for v9 (ilogs-lm-0.03, 18 global layers), '
            'v10 (ilogs-lm-0.03h, 4 global + 14 windowed layers of 1,024 keys + 4 sinks) and v11 (ilogs-lm-0.04h, 4 global + 16 '
            'windowed) on the same FP8 engine: 130 slots, one row per slot at the given position, CUDA kernel time per step in ms '
            '(torch profiler, mean of 10; step = attention + GEMMs (0.75-0.84) + LM head and CDF (0.89) + other). v9 at 32,768 does '
            'not fit 130 full-length slots. Last columns: v9 over v10 attention time, the same ratio if attention time followed '
            'the KV bytes read (window 1,024 + 64-key block 0), and the 4 global layers&rsquo; share of v10&rsquo;s KV bytes. '
            'data/benchmarks/hybrid_step_probe.py.</caption><thead><tr><th>position</th><th>v9 attn</th><th>v9 step</th>'
            '<th>v10 attn</th><th>v10 step</th><th>v11 attn</th><th>v11 step</th><th>v9/v10 attn</th><th>KV-byte ideal</th>'
            f'<th>global share</th></tr></thead><tbody>{rows}</tbody></table>')


def _e2e():
    """(v9->v10 unzip speed-ups, v10->v11 ratio changes and speed-ups) from the same-job runs."""
    out = {}
    for d, a, b in (("v10_full", "v9ad3", "v10ad3"), ("v11_full", "v10ad3", "v11ad3")):
        V = _loadp(d)
        for part, _ in PARTS:
            for S in (8192, 32768):
                x, y = V.get((part, S, a)), V.get((part, S, b))
                if x and y:
                    out.setdefault((d, S), []).append((_ratio(y) / _ratio(x), x["batch"]["unzip_s"] / y["batch"]["unzip_s"]))
    return out


def tab_tok(n_tab):
    T = _j("v13_reflect", "tokenize.json")
    if not T:
        return ""
    rows = ""
    for part, name in PARTS:
        r = T.get(part)
        if r:
            rows += (f"<tr><td>{name}</td><td>{r['tokens'] / 1e6:.2f}</td><td>{r['encode_old_s']:.2f}</td><td>{r['encode_new_s']:.2f} "
                     f"({r['encode_old_s'] / r['encode_new_s']:.1f}x)</td><td>{r['decode_old_s']:.2f}</td><td>{r['decode_new_s']:.2f}</td>"
                     f"<td>{'yes' if r['identical'] and r['lossless'] else '<b>no</b>'}</td></tr>")
    return (f'<table id=tab-{n_tab}><caption><b>Table {n_tab}.</b> Tokenization in v13 (<code>VllmCoder.encode_texts</code>): each '
            'input cut into pieces of about 64 KB right after a newline that is followed by a non-space character (Qwen&rsquo;s '
            'pre-tokenizer always splits there) and all pieces encoded and checked in one batch on all cores, against one '
            f'<code>encode</code> per input as before; detokenization batched the same way. Wall seconds, {T["threads"]} CPU threads, '
            'one run; "same" = identical tokens and lossless decode. data/benchmarks/tokenize_speed.py.</caption>'
            '<thead><tr><th>part</th><th>M tokens</th><th>encode before</th><th>encode v13</th><th>decode before</th>'
            f'<th>decode v13</th><th>same</th></tr></thead><tbody>{rows}</tbody></table>')


def tab_vocab(n_tab):
    P, C, L = _j("vocab_prune", "pruned_ilogs-tok-p1.json"), _j("vocab_prune", "check_ilogs-tok-p1.json"), _j("vocab_prune", "lossless_p1.json")
    if not P:
        return ""
    cats = list(P["categories"].items())
    rows = "".join(f"<tr><td>{c}</td><td>{v['n']:,}</td></tr>" for c, v in cats)
    chk = ""
    if C:
        chk += " Benchmark parts (enwik8, PairLogsLong, code, MongoDB, loghub samples): " + ", ".join(
            f"{k} {v['increase_pct']:+.3f}%" for k, v in C.items() if isinstance(v, dict)) + " tokens, all lossless."
    if L:
        chk += " Training-mix samples: " + ", ".join(f"{k} {v['increase_pct']:+.3f}%" for k, v in L.items()) + "."
    return (f'<table id=tab-{n_tab}><caption><b>Table {n_tab}.</b> The pruned tokenizer ilogs-tok-p1 for v14 (policy chosen by the '
            'user): a non-ASCII token goes if it occurs at most 0.1 times per million tokens in each of agent logs, code and English '
            'web text (about 10 billion sampled tokens of the fine-tuning mix and the benchmarks) and never in a benchmark part; an '
            'ASCII token goes only if it never occurs; every token a kept token is merged from stays, as do the 256 bytes and the '
            f'special tokens. {P["vocab_before"]:,} &rarr; {P["vocab_after"]:,} tokens ({P["pruned"]:,} pruned, by category below). '
            'Change in token count:' + chk + ' research/compress/ilogs_research/vocab_prune.py, data/benchmarks/vocab_prune_check.py.</caption>'
            f'<thead><tr><th>category</th><th>tokens pruned</th></tr></thead><tbody>{rows}</tbody></table>')


def tab_ab(n_tab):
    A = _j("v13_reflect", "engine_ab.json")
    if not A:
        return ""
    rows = ""
    for part, seg in sorted({(r["part"], r["segment"]) for r in A["ab"]}, key=lambda x: (x[1], x[0])):
        b = [r for r in A["ab"] if r["part"] == part and r["segment"] == seg and r["engine"] == "before"]
        a = [r for r in A["ab"] if r["part"] == part and r["segment"] == seg and r["engine"] == "after"]
        if not (a and b):
            continue
        ub, ua = min(r["unzip_s"] for r in b), min(r["unzip_s"] for r in a)
        zb, za = min(r["zip_s"] for r in b), min(r["zip_s"] for r in a)
        same = len({r["sha"] for r in a + b}) == 1 and all(r["roundtrip"] for r in a + b)
        rows += (f"<tr><td>{dict(PARTS).get(part, part)}</td><td>{seg:,}</td><td>{zb:.1f}</td><td>{za:.1f}</td><td>{ub:.1f}</td>"
                 f"<td>{ua:.1f} {_dd(ua, ub, higher=False)}</td><td>{'yes' if same else '<b>no</b>'}</td></tr>")
    sp = "".join(f"<tr><td colspan=3>{r['case']}</td><td>{r['base_us'] / 1000:.2f}</td><td>{r['split_us'].get('32', r['split_us'].get(32)) / 1000:.2f} "
                 f"({r['base_us'] / r['split_us'].get('32', r['split_us'].get(32)):.2f}x)</td><td></td><td>{'yes' if r['same'] else '<b>no</b>'}</td></tr>"
                 for r in A["split"])
    return (f'<table id=tab-{n_tab}><caption><b>Table {n_tab}.</b> Same-bits engine changes after the v13 benchmark, from the read-only '
            'Fable critique of v13: the unzip step decodes on rows of the logits without copying them and reuses the block prefix of '
            'the bounds call, the head&rsquo;s epilogue row max for every call size, head tiles 64 x 64 x 128 below 1,024 rows (4-12% '
            'faster at 130-520 rows), and split-K integer attention for global layers when at most 48 tiles are live (key blocks '
            'spread over programs; int32 atomic max and adds give the same integers in any order). Top: v13 end to end on one H100, '
            'the engine before and after in the same job (best of 2, seconds; "same" = identical containers and exact round trip; '
            'jobs 2665653, 2665662). Bottom: the integer attention kernel alone on random int8 data (ms per call; split-K with 32 '
            'key blocks per program; data/benchmarks/iattn_split_check.py).</caption><thead><tr><th>part</th><th>segment</th>'
            '<th>zip before</th><th>zip after</th><th>unzip before</th><th>unzip after</th><th>same</th></tr></thead>'
            f'<tbody>{rows}<tr class=sep><td colspan=7>attention kernel: case, one tile per slot (base ms, split-K ms)</td></tr>{sp}</tbody></table>')


def summary_v13():
    pairs = _v13_pairs()
    if not pairs:
        return ("ilogs-gpu-v13 (<a href=\"#sec-10-4\">Sec. 10.4</a>) runs v12&rsquo;s integer model on a faster integer engine at "
                "32K segments; its benchmark is running. ")
    s = [p for p in pairs if p[2] == 32768] or pairs
    r = _g([_ratio(a) / _ratio(b) for *_, a, b in s]); z = _g([a["batch"]["zip_s"] / b["batch"]["zip_s"] for *_, a, b in s])
    u = _g([a["batch"]["unzip_s"] / b["batch"]["unzip_s"] for *_, a, b in s])
    return (f"ilogs-gpu-v13 (<a href=\"#sec-10-4\">Sec. 10.4</a>), v12&rsquo;s integer model on a faster integer engine at {s[0][2]:,}-token "
            f"segments, codes at {100 * (r - 1):+.2f}% of v11&rsquo;s ratio with {z:.2f}x its zip and {u:.2f}x its unzip time (geometric "
            f"means, same jobs), and its files decode bit for bit on a MacBook GPU. ")


def section(n0):
    """HTML of Sec. 10.4; tables n0 .. n0 + 4."""
    t13, tr, tt, tv, tab = n0, n0 + 1, n0 + 2, n0 + 3, n0 + 4
    E = _e2e()
    f = lambda d, S, i: (min(x[i] for x in E.get((d, S), [(1, 1)])), max(x[i] for x in E.get((d, S), [(1, 1)])))  # noqa: E731
    u8, u32 = f("v10_full", 8192, 1), f("v10_full", 32768, 1)
    r11, s11 = f("v11_full", 32768, 0), f("v11_full", 32768, 1)
    return f"""<h3 id=sec-10-4>10.4 ilogs-gpu-v13, and why v9 to v11 moved little</h3>
<p><b>Why v12 zipped slowly.</b> v12 ran with 2,048-row zip calls where v11 runs 16,384; per 2,048-row call both spend
the same GPU time (20.5 and 20.9 ms), but v11&rsquo;s kernels gain from bigger calls. With 16,384 rows v12 zips enwik8 1 MB in
25.0 s instead of 29.0 s with the same bytes (v11: 18.1 s). What remains, per 2,048 rows: the integer LM head and CDF (4.6 ms;
the int16 head runs as four int8 dots), the four requantization kernels of each layer (about 3 ms) and attention (about 8 ms).
Outside the model, tokenization took 3.8 s of the 24.4 s.</p>
<p><b>ilogs-gpu-v13</b> (<a href="#tab-{t13}">Table {t13}</a>) keeps v12&rsquo;s model and bits per segment and changes the engine
and coder: 16,384-row zip calls; int8 GEMM tiles of 128 x 64 x 128 for calls of 512 rows and more (8-10% of the zip forward);
the LM head&rsquo;s epilogue writes each column tile&rsquo;s row max so the CDF skips one full pass over the logits; speculative
unzip with the adaptive n-gram drafter now works on the integer engine (the step graphs kept bf16 logits buffers); 32,768-token
segments, which the user allows; tokenization in parallel pieces, 3.2x to 3.6x faster with identical tokens
(<a href="#tab-{tt}">Table {tt}</a>); and a portable fingerprint (the integer model&rsquo;s sha256 instead of the GPU name, found
by the Mac session: v12 files claimed to be H100-only although they decode anywhere). The Mac session decodes v12 containers
made on the H100 on the MacBook GPU (Metal integer kernels and exact fp32 matmuls in chunks of 1,024; the range coder&rsquo;s
float64 scaling stays on the CPU) to the same bytes.</p>
{tab_v13(t13)}
<p>v13 codes at v11&rsquo;s ratio or slightly better (-0.07% to +0.41%) but is still slower: zip 1.25x to 1.37x and unzip 1.11x to
1.44x v11&rsquo;s time, worst for code and MongoDB at 32,768 where few segments are live. The cost is per row, in the integer LM
head (four int8 dots) and CDF, and speculative unzip verifies 2-4 rows per slot. Three same-bits fixes found by a second Fable
critique and split-K integer attention take another 3-6% off unzip (<a href="#tab-{tab}">Table {tab}</a>); the rest needs the int8
head of v14.</p>
{tab_ab(tab)}
{tab_tok(tt)}
<details class="more fail"><summary>Unsuccessful: engine changes that did not pay (V-block skip +11% unzip, bigger head tiles, bigger zip attention tiles)</summary>
<p>Skipping the V load and both P.V dots of 64-key blocks where every integer P is 0 is exact, but the branch breaks the
kernel&rsquo;s load pipelining: unzip of enwik8 1 MB at 32,768 took 242-244 s against 219 s, zip 32-35 s against 30 s. Head
tiles larger than 32 x 128 x 64 are slower (5.4-6.3 ms per 2,048 rows against 4.0; three int32 accumulators and the int64
epilogue run out of registers), and zip attention tiles of 64 query positions took 30% longer than 16 or 32. Recomputing the
scores in pass 2 instead of the scratch buffer saves 3-7% at zip and costs 20% at unzip, so it is used for zip tiles only.</p>
</details>
<p><b>Why v9 &rarr; v10 &rarr; v11 changed little end to end</b> (<a href="#tab-{tr}">Table {tr}</a>). The hybrid engine does use the
windows: windowed attention runs at 88-91% of the speed-up its KV bytes allow, and in the same jobs v10 unzipped
{u8[0]:.1f}x to {u8[1]:.1f}x faster than v9 at 8,192-token segments and {u32[0]:.1f}x to {u32[1]:.1f}x at 32,768. What is left
is the 4 global layers: they read 52% (4K) to 81% (16K) of v10&rsquo;s KV bytes, and at 32,768 positions a step takes 17 ms
whether 14 or 16 layers are windowed. v10 &rarr; v11 added two windowed layers for ratio ({100 * (r11[0] - 1):+.1f}% to
{100 * (r11[1] - 1):+.1f}% at 32,768) at {s11[0]:.2f}x to {s11[1]:.2f}x the unzip speed, so it was a ratio release, not a speed one.
Speed now depends on the global layers, which v15 targets: capped global windows with sinks (at a fixed rotary distance, so
no layer extrapolates past its window), int4 global K or 3 global layers. With every layer&rsquo;s KV bounded, the cost per token
stops growing with the segment, which allows segments of 64K-128K and leaves room for heavier per-token co-design.</p>
{tab_reflect(tr)}
<p><b>Longer segments for v15.</b> The finetune session measured the user&rsquo;s idea of bigger segments with capped windows on
51 held-out documents of at least 128K tokens (v12&rsquo;s weights, no training, bits with copies against 32K segments).
Uncapped global layers gain 1.9% at 64K and 2.0% at 128K (syslog 8%, agent logs 2.8%, PairLogs 2.9%); capping the 4 global
layers at 16K plus 64 sinks loses 0.6% and at 8K 2.3% to 2.6%, and windowing or dropping a global layer loses more. Rotary
positions beyond Qwen3&rsquo;s 32K pretraining cost nothing net. So v15 keeps full global attention and makes it cheaper: 4-bit
global K with a scale per token, head and 32 channels (+0.5% / +0.7% at 32K / 128K untrained, 19% fewer global KV bytes with
V8, 44% with V4), with split-K attention (<a href="#tab-{tab}">Table {tab}</a>) for the few long segments of a 128K run.</p>
<p><b>The pruned tokenizer for v14</b> (<a href="#tab-{tv}">Table {tv}</a>). A smaller vocabulary shrinks the LM head and the CDF
(27% fewer rows). It needs a resized embedding, retokenized training data and a heal, so it is bundled with the v14 heal
(running in the finetune session): pruned vocabulary, an int8 LM head (one int8 dot instead of four, multiplier at most 63 so
products stay in int32) and static power-of-two activation scales, so requantization folds into the GEMM epilogues; each piece
must stay within +0.3% bits after a 500-step probe heal and the whole within +0.5% of v11. Untrained, the pruned vocabulary
costs 0.00% to +0.10% bits on every benchmark domain (code concatenations +0.35% at 32K) but +28% on the multilingual held-out
set, the price of dropping rare non-ASCII tokens; the bundle untrained is +0.4% to +1.9% above v12, which the heal has to
recover. Static int8 inputs of the FFN down projection cost 4% to 10% untrained (SiLU(gate) x up has heavy tails), so that
site keeps the row maximum. A read-only Fable critique of
this plan estimated that these pieces bring zip only to about v11&rsquo;s speed per row, and that 2x needs one-dot attention as well
(int8 q and a 7-bit P, probed by the finetune session; 7-bit P from a table cost 5-24% on v9) and a CDF without the row max.</p>
{tab_vocab(tv)}"""
