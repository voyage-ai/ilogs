"""Build the blog post (research/compress/index.html, served at voyage-ai.github.io/ilogs/research/compress/) from its text,
reports/00_index.md, and the benchmark data."""
import argparse
import html
import json
import math
import re
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "index.html"  # the folder's page: links into reports/ are relative to research/compress
SRC = ROOT / "reports" / "00_index.md"  # the post's text: edit this file
E = html.escape
GPTZIP = "https://github.com/jxmorris12/gptzip"
TUFA = "https://tufalabs.ai/research/tufazip/"
sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
AUTHORS = ("Chandan Singh", "Sahil Verma")
AUTHOR_URLS = {"Chandan Singh": "https://x.com/csinva", "Sahil Verma": "https://x.com/Sahil1V"}  # their X profiles (user, 2026-12-15)
REPO = "voyage-ai/ilogs"
METHOD = "ilogs-compress"  # our method's name in the figures (user, 2026-12-21; was "ilogs")
GITHUB_MARK = ('<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 '
               '0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 '
               '1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 '
               '2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 '
               '3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"/></svg>')
AFFILIATION = ("Voyage AI", "https://www.voyageai.com/")
_LEAF = re.search(r'<path class="leaf"[^>]*>', (Path(__file__).resolve().parent / "assets" / "voyage_ai_logo.svg").read_text()).group(0)  # the leaf of the wordmark
MORE_LOGHUB = (("cmix", "loghub_28proc"), ("nncp", "loghub_lstm"), ("trace", "loghub_b128mp"), ("ts_zip", "loghub_cpu1m_64p"),
               ("statesmix", "t1_loghub"), ("lstmcompress", "t1_loghub"), ("hybridllm", "t1_loghub"), ("llamazip", "t1_loghub__phi", "Phi"), ("llamazip", "t1_loghub__llama8b", "Llama-3.1-8B"), ("llamazip", "t1_loghub", "Qwen"),
               ("alphazip", "t1_loghub"), ("lmic", "t1_loghub"), ("llmzip", "t1_loghub"), ("adams", "t1_loghub_c512"),
               ("yan", "t1_loghub_b1024", "batch 1,024"), ("yan", "t1_loghub", "Yan et al., batch 256"), ("yan", "t1_loghub_7b", "7B"))  # the audited runs (authors' best settings for 1 MB inputs)  # Fig. 2 Loghub view
LOGTOOL_COLOR = "#a08a5c"  # the log compressors (Fig. 2's Loghub view)
LOG_TOOLS = (("logreducer", "LogReducer", "loghub_fix"), ("logshrink", "LogShrink", "loghub_fix"), ("denum", "Denum", "loghub"),
             ("loglite", "LogLite", "loghub"))  # _fix: lossless patches to bugs in the tools' own code (data/benchmarks/results/baseline_audit.md)
LOGO = (f'<svg class="leafmark" xmlns="http://www.w3.org/2000/svg" viewBox="0 -0.5 17 39" aria-hidden="true">{_LEAF}</svg>'
        '<span class="affil-name">Voyage AI</span>')  # the leaf, then the name set in the page's Lato (the wordmark's own lettering looked off)


def byline(side=False):
    """The line under the title: authors, affiliation (the Voyage AI wordmark), the date (ET) and the Code button, all left-aligned.
    side=True: the same for the left column on wide screens (authors, affiliation, date; then the Code button, which stays in
    view with the contents while scrolling, as on the published post)."""
    from datetime import datetime
    from zoneinfo import ZoneInfo
    pub = re.search(r"/(\d{4})/(\d{2})/(\d{2})/", POST_URL)  # the published post's date, not the build date
    day = datetime(*map(int, pub.groups())) if pub else datetime.now(ZoneInfo("America/New_York"))
    name, url = AFFILIATION
    if side:
        return (f'<div class="side-byline"><span class="authors">{" &amp; ".join(f'<a href="{AUTHOR_URLS[a]}">{E(a)}</a>' if a in AUTHOR_URLS else E(a) for a in AUTHORS)}</span>'
                f'<a class="affil" href="{url}" aria-label="{name}">{LOGO}</a>'
                f'<time datetime="{day:%Y-%m-%d}">{day:%b} {day.day}, {day.year}</time></div>',
                f'<a class="gh" href="https://github.com/{REPO}">{GITHUB_MARK}<span>Code</span><span class="repo">{REPO}</span></a>')
    return (f'<p class="byline"><span class="authors">{" &amp; ".join(f'<a href="{AUTHOR_URLS[a]}">{E(a)}</a>' if a in AUTHOR_URLS else E(a) for a in AUTHORS)}</span>'
            f'<a class="affil" href="{url}" aria-label="{name}">{LOGO}</a>'
            f'<time datetime="{day:%Y-%m-%d}">{day:%b} {day.day}, {day.year}</time>'
            f'<a class="gh" href="https://github.com/{REPO}">{GITHUB_MARK}<span>Code</span><span class="repo">{REPO}</span></a></p>')


PORTED = True  # report 00 follows long_bench_table.FIG1_FINAL only once its text is ported to the final release (all at once, user)


def data(series=None, segment_k=8):
    import long_bench_table as bench

    releases = bench.gb_points(bench.load_v15())
    candidates = {kind for kind, _ in releases if kind in bench.FIG1_KINDS and kind not in bench.LONGJ}
    if series is None:
        preferred = candidates & bench.BOLD or candidates
        if len(preferred) != 1:
            raise ValueError(f"Choose a release with --series. Available overview series: {sorted(candidates)}")
        series = next(iter(preferred))
    slot = series  # Fig. 1's slot ("v197sgb"); FIG1_FINAL fills it with the final release
    if PORTED and bench.FIG1_FINAL and series == "v197sgb":  # the final release's main line ("v21gb") gives the headline numbers
        series = bench.FIG1_FINAL[0]
    default = next((key for key in releases if key[0] == series and key[1].endswith(f" {segment_k}K")), None)
    if default is None:
        raise ValueError(f"No {segment_k}K operating point for {series}")
    current = releases[default]
    assert len(current) == len(bench.PARTS) and all(p[3] for p in current.values())
    version = default[1].rsplit(" ", 1)[0]
    version = {"v19.5a": "v19.5"}.get(version, version)  # candidate name used for the promoted release's benchmarks
    rows = {f"ilogs {version}": bench.wmean(current)}
    classical = bench.load_classical()
    for method in ("zstd -19 --long", "paq8px -8LT"):
        parts = {}
        for part in bench.PARTS:
            row = classical[part, method]
            assert row["ok"]
            parts[part] = row["ratio"], row["zip_gb"], row["unzip_gb"]
        rows[method] = bench.wmean(parts)
    gpu = bench.load_gpu(bench.DEFAULT_GPU)
    stock = {}
    for part in bench.PARTS:
        row = gpu[part, (8192, 0, bench.DEFAULT_GPU)]
        inputs = list(row["files"].values())
        scale = 1e9 / sum(f["bytes"] for f in inputs)
        assert row["batch"]["roundtrip"]
        stock[part] = (bench.gm([f["ratio"] for f in inputs]),
                       row["load_s"] + row["batch"]["zip_s"] * scale,
                       row["load_s"] + row["batch"]["unzip_s"] * scale)
    rows["ilogs v1"] = bench.wmean(stock)
    if not PORTED:  # until the port: v19.7 everywhere in report 00, whatever report 01 shows
        bench.FIG1_FINAL = None
    overview, _, _ = bench.figure_points({}, gb=releases, overview_series=slot)
    DROP = (" 512", " 1K", " 2K")  # the main model's three fastest, lowest-ratio segment lengths are left out of every blog plot (user, 2026-12-14)
    MAIN = {slot, series, "v197sgb", *(bench.FIG1_FINAL or ())[:1]} - {None}  # the main line, whichever kind name this build gives it
    overview = [p for p in overview if not (p.get("src", ("",))[0] in MAIN and str(p["src"][1]).endswith(DROP))]
    small = bench.FINAL_MB10.get((slot, default[1]), {}) if series in bench.FINAL_RUNS else bench.MB10.get(default, {})  # FINAL_MB10 fills in figure_points
    small_times = bench.wmean(small)[1:] if set(small) == set(bench.PARTS) else None
    global ABL_OVERVIEW
    if bench.FIG1_FINAL:  # Fig. 3's ablations were measured on v19.7: keep its v19.7 points when Fig. 1 shows the final release
        final, bench.FIG1_FINAL = bench.FIG1_FINAL, None
        try:
            ABL_OVERVIEW = bench.figure_points({}, gb=releases, overview_series=slot)[0]
        finally:
            bench.FIG1_FINAL = final
    return rows, current, small_times, version, overview, ablation_points(bench, releases, slot, "v19.7" if slot != series else version)


def ablation_points(bench, releases, current, version):
    """Select a compact history of the gains and copy-hint choices, plus the current release."""
    series_names = {
        "v1811sgb": "v18.11 · with gains",
        "v1811ngsgb": "v18.11 · no gains",
        "v194sgb": "v19.4 · copy hints",
        "v195asgb": "v19.5 · no copy hints",
    }
    series_names.setdefault(current, version)
    points = []
    for (kind, label), parts in releases.items():
        if kind not in series_names or set(parts) != set(bench.PARTS) or not all(p[3] for p in parts.values()):
            continue
        ratio, zip_s, unzip_s = bench.wmean(parts)
        segment = label.rsplit(" ", 1)[1]
        name = series_names[kind]
        color = bench.COL[kind]
        points.append(dict(label=None, x=unzip_s, y=ratio, color=color, marker="star", key=kind, group=(kind,),
                           gord=-int(segment.rstrip("K")), glabel=None, gcolor=color, gwidth=3 if kind == current else 0,
                           gdash=kind != current, series_name=name,
                           tip=f"{name}, {segment} segments · ratio {ratio:.1f}x · zip {duration(zip_s)} · "
                               f"unzip {duration(unzip_s)} · total {duration(zip_s + unzip_s)} per GB"))
    return points


def duration(seconds):
    if seconds < 60:
        return f"{seconds:.1f} s"
    if seconds < 3600:
        return f"{seconds / 60:.1f} min"
    return f"{seconds / 3600:.1f} h"


DATASET = {"enwik8": "Wikipedia", "pairlogs": "agent logs"}


def ten_mb(overview):
    """Fig. 3's 10 MB view: zip + unzip time for one 10 MB archive. ilogs v1: the 10 MB estimates of report 01 (small runs and
    64 MB runs interpolated, one model load); ilogs-v0.5: its model load plus its measured batch time scaled to 10 MB; classical,
    gptzip and tufazip: the per-GB time over 100 (they work through the input at a steady rate)."""
    import long_bench_table as bench
    G = bench.load_gpu(bench.DEFAULT_GPU)
    out = []
    for p in overview:
        kind, label = p["src"]
        if kind in bench.MB10_KINDS:
            d = bench.FINAL_MB10.get((kind, label)) or bench.MB10.get((kind, label))  # FIG1_FINAL: the release's own 10 MB rows
            if not d or len(d) < len(bench.PARTS):
                continue
        elif kind == "gpu":
            sg = int(re.findall(r"\d[\d,]*", label)[-1].replace(",", ""))
            d = {}
            for part in bench.PARTS:
                g = G[part, (sg, 0, bench.DEFAULT_GPU)]
                nb = sum(f["bytes"] for f in g["files"].values())
                d[part] = (p["parts"][part][0], g["load_s"] + g["batch"]["zip_s"] * 1e7 / nb, g["load_s"] + g["batch"]["unzip_s"] * 1e7 / nb)
        else:
            d = {part: (v[0], v[1] / 100, v[2] / 100) for part, v in p["parts"].items()}
        r, z, u = bench.wmean(d)
        out.append(dict(p, x=z + u, y=r, zip=z, unzip=u, tip=f'{p["tip"].split(":")[0]} · one 10 MB archive · ratio {r:.1f}x · zip {duration(z)} · '
                                            f'unzip {duration(u)} · total {duration(z + u)}'))
    return out


HF = "https://huggingface.co/"
CARDS = {  # hover cards in Figs. 1 & 2: (name, paper or code link, two or three short bullets on how we ran it); keys: the points' src kind
    "gptzip": ("gptzip", "https://github.com/jxmorris12/gptzip", (
        "A minimal coder: a pretrained language model & an arithmetic coder, one model pass per token", f'Swept three Hugging Face models: <a href="{HF}openai-community/gpt2">GPT-2</a>, <a href="{HF}HuggingFaceTB/SmolLM2-135M">SmolLM2-135M</a> '
        f'and <a href="{HF}Qwen/Qwen3-0.6B-Base">Qwen3-0.6B-Base</a>',
        "Original loop: one forward pass per token, no batching, on one H100",
        "Time estimated from a sample of each input set")),
    "gptzipb": ("gptzip", "https://github.com/jxmorris12/gptzip", (
        "A minimal coder: a pretrained language model & an arithmetic coder",
        f'Swept three Hugging Face models: <a href="{HF}openai-community/gpt2">GPT-2</a>, <a href="{HF}HuggingFaceTB/SmolLM2-135M">SmolLM2-135M</a> '
        f'& <a href="{HF}Qwen/Qwen3-0.6B-Base">Qwen3-0.6B-Base</a>',
        "Its own batch API (128, 32 & 16 chunks per batch)",
        "One H100; timed on the first input of each set")),
    "tufazip": ("tufazip v2", "https://tufalabs.ai/research/tufazip/", (
        "Built for enwik9 (1 GB of Wikipedia) in the Large Text Compression Benchmark", "Published code: trains a 163M Transformer as it compresses", "One H100")),
    "finezip": ("FineZip", "https://arxiv.org/abs/2409.17141", (
        "Codes each token's rank under the model & compresses the ranks with bzip2", "Our reimplementation on Qwen3-0.6B-Base (the published code has no licence)",
        "One LoRA adapter trained per GB & shared by every chunk, as in the paper",
        "Swept the chunk length: 128, 512 & 2,048 tokens; one H100")),
    "nacrith": ("Nacrith", "https://arxiv.org/abs/2602.19626", (
        "Mixes a small language model with simple online predictors before arithmetic coding", "Official code: SmolLM2-135M in llama.cpp", "4 processes on one H100")),
    "cmix": ("cmix v21", "https://www.byronknoll.com/cmix.html", (
        "Mixes thousands of models bit by bit on the CPU", "Official code; its mixer includes an LSTM trained online", "CPU: 24 to 28 single-thread processes on 1 MB files")),
    "nncp": ("NNCP v3.3", "https://bellard.org/nncp/", ("Trains a Transformer as it compresses", "Official code with its LSTM settings", "One H100")),
    "ts_zip": ("ts_zip", "https://bellard.org/ts_zip/", (
        "A small pretrained RWKV model with exact arithmetic, so a file decodes on another machine", "RWKV 169M, official CPU build (its GPU build stored our files uncompressed)", "64 single-thread processes on 1 MB files")),
    "trace": ("TRACE", "https://arxiv.org/abs/2203.16114", (
        "Trains a single Transformer layer as it compresses", "Official code at batch 128, as in the paper; several processes on one H100",
        "We fixed one decoder step that turned newlines into spaces")),
    "statesmix": ("StateSMix", "https://arxiv.org/abs/2605.02904", (
        "Trains a small Mamba model as it compresses & mixes it with n-gram counts", "Official C code",
        "One thread per input (with more, archives differ between runs), 8 inputs at once")),
    "lstmcompress": ("lstm-compress", "https://github.com/byronknoll/lstm-compress", (
        "Trains an LSTM as it compresses: cmix's LSTM alone, official code", "8 single-thread processes")),
    "hybridllm": ("Hybrid-LLM", "https://arxiv.org/abs/2603.25526", (
        "Codes text with a pretrained LLM", "Author's code with Llama-3.1-8B-Instruct on one H100", "On Wikipedia, its model may have seen the same articles in training",
        "Time extrapolated from the first 128 KB of each file")),
    "llamazip": ("llama-zip", "https://github.com/AlexBuz/llama-zip", (
        "Codes text with a pretrained LLM in llama.cpp", "Author's code in llama.cpp with 8-bit weights, one H100; the line sweeps Phi-3.1-mini, Llama-3.1-8B & Qwen3.5-35B-A3B (32K-token context)",
        "2 files per set, first 256 KB of each; time extrapolated", "On Wikipedia, its large models may have seen the same articles in training")),
    "alphazip": ("AlphaZip", "https://arxiv.org/abs/2409.15046", (
        "Codes each token's rank under a pretrained LLM", "Authors' encoder (token ranks under GPT-2 XL, then Brotli-11) & our decoder, as theirs has none",
        "2 files per set, 64 KB of each; time extrapolated")),
    "lmic": ("LMIC", "https://arxiv.org/abs/2309.10668", (
        "Codes text with a small byte-level Transformer (Delétang et al., 2023)", "Official code: a 6.4M-parameter byte Transformer trained on enwik9, 2,048-byte chunks",
        "Unzip time estimated (hollow marker); round trip not checked")),
    "llmzip": ("LLMZip", "https://arxiv.org/abs/2306.04050", (
        "Codes text with Llama, from the paper that estimated an upper bound on the entropy of English", "Authors' code with Llama-2-7b & a 511-token window, one H100",
        "A subset of files; time extrapolated")),
    "adams": ("Adams et al.", "https://arxiv.org/abs/2610.17586", (
        "Speeds up LLM coding by batching many chunks on the GPU", "Authors' code: Qwen2.5-0.5B, 512-token context (the paper's best-ratio setting), batch 256", "Exact only with cuDNN attention turned off")),
    "yan": ("Yan et al.", "https://arxiv.org/abs/2611.05871", (
        "Speeds up LLM coding with batching & arithmetic coding on the GPU", "Authors' code: arithmetic coding on the GPU",
        "Qwen2.5-0.5B-Instruct at batch 1,024 & 256 (the paper's setting), & Qwen2.5-7B at 256")),
    "ilogs": (f"{METHOD} (ours)", f"https://github.com/{REPO}", (
        "Qwen3-0.6B-Base pruned & healed on logs & prose, with copies for long repeats & drafts for short ones, in our own integer GPU kernels",
        "Two models: the main model (lower line) & a model whose attention looks further back (upper line), which is slower & compresses more",
        "Each point is one segment length (4K to 32K events for the main model, 8K to 32K for the other): longer segments give "
        "the model more context, raising the ratio & the time",
        "One H100 with 8 CPU cores (16 threads); every archive restored exactly")),
    "gpu": ("ilogs-v0.5 (our early version)", f"https://github.com/{REPO}", (
        "Stock Qwen3-0.6B-Base with FP8 weights in batch-invariant vLLM 0.31",
        "No fine-tuning & no custom engine; swept the segment length, 512 to 8,192 tokens")),
    "gzip": ("gzip", "https://www.rfc-editor.org/rfc/rfc1952", ("Python's gzip at level 9", "16 logical CPUs (8 cores); median of 5 runs")),
    "zstd": ("zstd", "https://www.rfc-editor.org/rfc/rfc8878", ("Command line, level 19 with long-range matching", "16 logical CPUs (8 cores)")),
    "xz": ("xz", "https://tukaani.org/xz/", ("Python's lzma, preset 9 extreme", "16 logical CPUs (8 cores); median of 5 runs")),
    "brotli": ("brotli", "https://www.rfc-editor.org/rfc/rfc7932", ("Quality 11", "16 logical CPUs (8 cores); median of 5 runs")),
    "PPMd": ("PPMd", "https://github.com/miurahr/pyppmd", ("pyppmd, model order 32", "16 logical CPUs (8 cores); median of 5 runs")),
    "paq8px": ("paq8px v217", "https://github.com/hxim/paq8px", (
        "Built from source, level 8 (-8L adds an LSTM trained online, -8LT also pretrained text models)", "16 single-thread processes")),
    "LogReducer": ("LogReducer", "https://www.usenix.org/conference/fast21/presentation/wei", (
        "Official code, with its decoder bugs fixed so every file is restored exactly", "One CPU stream, divided over 16 logical CPUs")),
    "LogShrink": ("LogShrink", "https://arxiv.org/abs/2309.09479", (
        "Official code, with its decoder bugs fixed so every file is restored exactly", "One CPU stream, divided over 16 logical CPUs")),
    "Denum": ("Denum", "https://arxiv.org/abs/2408.05760", (
        "Official code; it does not restore every file exactly", "One CPU stream, divided over 16 logical CPUs")),
    "LogLite": ("LogLite", "https://arxiv.org/abs/2507.10337", (
        "Official code; restores every file exactly", "One CPU stream, divided over 16 logical CPUs")),
}
LABELLED = {"gptzip", "gptzipb", "tufazip", "cmix", "nncp", "ts_zip", "llamazip", "yan", "gzip", "zstd", "xz", "brotli", "logtools"}  # the main baselines keep their labels


def card_key(p):
    kind, label = p["src"]
    if kind in ("v197sgb", "v197lgb"):  # both ilogs-v1 lines share one card
        return "ilogs"
    return label.split()[0] if kind in ("classical", "logtools") else kind


def trim_labels(points):
    """Only the main baselines keep a label; the others are found by hovering (their card names them). Ours always keep theirs."""
    ours = ("v197sgb", "v197lgb", "gpu")
    out = []
    for p in points:
        if p["src"] == ("classical", "paq8px -8"):  # the strongest classical setting: own label, outside the classical group (no connector line)
            out.append(dict(p, note=None))
        elif p["src"][0] == "llamazip" and p.get("group"):  # llama-zip as a line over three models: one label for the line, the card names the model
            out.append({**{k: v for k, v in p.items() if k not in ("lpos", "lnear", "gany")}, "gkeep": False, "label": None, "glabel": "llama-zip"})
        elif p["src"][0] == "cmix":  # directly right of its square, no leader line (user, 2026-12-13)
            out.append({**{k: v for k, v in p.items() if k not in ("lpos", "lnear", "gany")}, "lpos": "right", "noleader": True, "label": "cmix"})  # short label: fits between it & Nacrith's square
        elif p["src"][0] == "gpu":  # ilogs-v0.5: right of its line's top, away from the end of ilogs-v1's line
            out.append(dict(p, lpos="right"))
        elif p["src"][0] in ours:
            out.append(p)
        elif card_key(p) in LABELLED or p["src"][0] in LABELLED:  # placement hints were set for the fully labelled figure: let labels sit by their dots
            out.append({k: v for k, v in p.items() if k not in ("lpos", "lnear", "gany")})
        else:
            out.append(dict(p, label=None, glabel=None))
    return out


def with_cards(points, unit):
    """Attach the hover card key and the point's own numbers (setting, ratio, times in this view's unit)."""
    from long_bench_table import fmt
    out = []
    for p in points:
        k = card_key(p)
        if k not in CARDS:
            out.append(p)
            continue
        name, setting = CARDS[k][0], p["src"][1]
        for pre in (name + ", ", "gptzip, batched, ", "gptzip, ", "Yan et al., ", "FineZip, "):
            setting = setting[len(pre):] if setting.startswith(pre) else setting
        setting = re.sub(r"^([\d,]+) seg\.$", r"\1-token segments", setting)
        if k == "ilogs":  # "v19.7 8K" / "v19.7-long-window-model 16K": which model and segment length
            setting = ("long-window model" if p["src"][0] == "v197lgb" else "main model") + f", {setting.split()[-1]}-event segments"
        setting = "" if setting in (name, CARDS[k][0].split()[0]) or k in ("tufazip", "cmix", "nncp") else setting + " · "
        z, u = p.get("zip"), p.get("unzip")
        times = "".join(f" · {n} {fmt(v)}" for n, v in (("zip", z), ("unzip", u)) if v)  # a side still to come (Mac 16K unzip) is left out
        out.append(dict(p, card=k, cardnum=f"{setting}ratio {p['y']:.1f}x{times} {unit}".replace("x  ", "x ")))
    return out


CARD_JS = """<div id="bcard" role="tooltip" hidden></div><script>(()=>{const C=%s,c=document.getElementById("bcard");let t=null,cur=null;
const hide=()=>{t=setTimeout(()=>{c.hidden=true;cur=null},250)},keep=()=>clearTimeout(t);
// the point under the pointer, or the point that a name label (data-lk) belongs to: same series, same name if several share it, nearest
function pt(e){const q=s=>e.target.closest&&e.target.closest(s),g=q("[data-card]");if(g)return[g,g];const l=q("svg [data-lk]");if(!l)return[null];
const t=l.textContent.trim()+" ",m=e=>{const r=e.getBoundingClientRect();return[r.x+r.width/2,r.y+r.height/2]},[x,y]=m(l);
let c=[...l.closest("svg").querySelectorAll("g[data-card]")].filter(p=>(p.dataset.k||"").split(" ").includes(l.dataset.lk));
const n=c.filter(p=>p.dataset.num.startsWith(t));if(n.length)c=n;const d=p=>{const[a,b]=m(p);return(a-x)**2+(b-y)**2};
return[c.sort((a,b)=>d(a)-d(b))[0]||null,l]}
function show(g,a){keep();if(cur===g&&!c.hidden)return;cur=g;const d=C[g.dataset.card];if(!d)return;
c.innerHTML=`<a class="bc-name" href="${d[1]}" target="_blank" rel="noopener">${d[0]} &#8599;</a><div class="bc-num">${g.dataset.num}</div><ul>${d[2].map(b=>`<li>${b}</li>`).join("")}</ul>`;
c.hidden=false;const r=a.getBoundingClientRect(),w=c.offsetWidth,h=c.offsetHeight;let x=r.right+8,y=r.top-8;
if(x+w>innerWidth-8)x=r.left-w-8;if(x<8)x=8;if(y+h>innerHeight-8)y=innerHeight-h-8;if(y<8)y=8;c.style.left=x+"px";c.style.top=y+"px"}
document.addEventListener("pointerover",e=>{const[g,a]=pt(e);if(g)show(g,a);else if(c.contains(e.target))keep()});
document.addEventListener("pointerout",e=>{const[g]=pt(e);if(g||c.contains(e.target))hide()});
document.addEventListener("click",e=>{const[g,a]=pt(e);if(g){show(g,a);e.stopPropagation()}else if(!c.contains(e.target)){c.hidden=true;cur=null}});
})()</script>"""
CARD_CSS = """:not(pre) > code{background:none;border:0;padding:0;border-radius:0;color:inherit;font-family:'Courier New',Courier,monospace;font-size:1em}  /* inline code as LaTeX \\texttt: typewriter face only (user, 2026-12-13) */
:root{--accent:#1864ab}  /* one blue across the page: links, buttons, the ilogs-v1 line (user, 2026-12-13) */
#cite ~ pre code{background:none;border:0;padding:0;font-size:inherit}
#cite + p + pre{font-size:12.5px;background:#f3f5f7;border:1px solid #e1e5ea;border-radius:6px;padding:10px 12px;overflow-x:auto}
sup.fn{font-size:.72em;line-height:0;margin-left:1px}sup.fn a{font-weight:700}
.footnotes{font-size:.78em;line-height:1.45;color:var(--text-2)}.footnotes h2{font-size:1.15rem}.footnotes ol{padding-left:20px}.footnotes li{margin:6px 0}.fn-back{margin-left:2px}
a, a:hover, a:visited {text-decoration:none}  /* this page: links are not underlined (user, 2026-12-13) */
#bcard{position:fixed;z-index:50;max-width:330px;background:#fff;border:1px solid #d5dbe0;border-radius:8px;
box-shadow:0 6px 22px rgba(20,40,60,.16);padding:9px 12px 8px;font-size:13px;line-height:1.4;color:var(--text-2,#333)}
#bcard .bc-name{font-weight:700;color:#1864ab;text-decoration:none}
#bcard .bc-num{color:var(--text-3,#666);font-size:12px;margin:2px 0 4px}#bcard ul{margin:0;padding-left:16px}#bcard li{margin:1px 0}
#bcard a{color:#1864ab}
svg [data-lk]{cursor:pointer !important}
"""


_BETTER = [0]


def better(svg, left=46, top=26):
    """Mark the plot's top-left corner as the better region, styled apart from the data labels: a faint blue wash fading out of
    the corner (behind the data) and a small blue pill with an arrow and BETTER in spaced capitals (on top)."""
    _BETTER[0] += 1
    gid, x, y = f"better{_BETTER[0]}", left, top
    wash = (f'<defs><radialGradient id="{gid}" cx="{x}" cy="{y}" r="140" gradientUnits="userSpaceOnUse">'
            f'<stop offset="0" stop-color="#1864ab" stop-opacity="0.10"/><stop offset="1" stop-color="#1864ab" stop-opacity="0"/>'
            f'</radialGradient></defs><rect x="{x}" y="{y}" width="200" height="160" fill="url(#{gid})" pointer-events="none"/>')
    px, py = x + 8, y + 7
    pill = (f'<g aria-label="Better: higher ratio, less time" pointer-events="none">'
            f'<rect x="{px}" y="{py}" width="66" height="19" rx="9.5" fill="#e7f1fb" stroke="#a5c8ec" stroke-width="1"/>'
            f'<path d="M{px + 15} {py + 13.5} L{px + 8} {py + 6.5} M{px + 8} {py + 11} L{px + 8} {py + 6.5} L{px + 12.5} {py + 6.5}" '
            f'fill="none" stroke="#1864ab" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>'
            f'<text x="{px + 20}" y="{py + 13.3}" fill="#1864ab" font-size="10" font-weight="700" letter-spacing="1.2">BETTER</text></g>')
    open_end = svg.index(">", svg.index("<svg")) + 1
    head, sep, tail = svg[open_end:].partition("</svg>")
    return svg[:open_end] + wash + head + pill + sep + tail


FS = 12.5  # the blog's desktop charts: font size (px); the phone charts keep 11 (user, 2026-12-14: "make font sizes bigger")
AFS = 15  # axis labels (user, 2026-12-14: larger than the other chart text)


def benchmark_charts(overview, ablations):
    from svg_scatter import darken, legend_icon, scatter
    from long_bench_table import CLASSIC_GRAY, NEURAL_GRAY, fmt, tick

    notes = (dict(id="classical", text="Classical baselines", color=darken(CLASSIC_GRAY)),
             dict(id="neural", text="Language model baselines", color=darken(NEURAL_GRAY), below=True),
             dict(id="logtools", text="Log compressors", color=darken(LOGTOOL_COLOR)))
    # The shared plots supply ratio values in their tooltip text at higher precision.
    overview = [dict(p, tip=re.sub(r"(ratio )([0-9]+[.][0-9]+)",
                                   lambda m: f"{m[1]}{float(m[2]):.1f}", p["tip"])) for p in overview]
    LPOS = {}  # labels by their own squares (ts_zip: not FineZip's line end;
    overview = [dict(p, lpos=LPOS[p["src"][0]]) if p["src"][0] in LPOS else p for p in overview]  # StateSMix and lstm-compress nearly coincide)
    overview = trim_labels(overview)
    total = [dict(p, x=p["zip"] + p["unzip"],
                  tip=f'{p["tip"]} · zip + unzip {duration(p["zip"] + p["unzip"])} per GB') for p in overview]
    unzip = [dict(p, x=p["unzip"]) for p in overview]
    zip_ = [dict(p, x=p["zip"]) for p in overview]

    def panel(points, title, xlabel, width, height, *, zoom=False, nudge=None):
        points = [p for p in points if p.get("src", ("",))[0] not in ("gpu", "gptzip")]  # no ilogs-v0.5 and no unbatched gptzip in the blog's figures (user, 2026-12-13)
        points = [dict(p, **{k: "gptzip" for k in ("glabel", "label") if p.get(k) and "batched" in p[k]}) for p in points]  # batched gptzip is the only gptzip: plain name
        points = [dict(p, **{k: p[k].replace("ilogs-v1", METHOD) for k in ("glabel", "label", "tip") if isinstance(p.get(k), str) and "ilogs-v1" in p[k]}) for p in points]  # "ilogs", no version (user, 2026-12-13)
        points = [dict(p, gord=p["y"]) if p.get("src", ("",))[0] == "llamazip" else p for p in points]
        points = [dict(p, marker="circle") if p.get("marker") == "star" and p.get("src", ("",))[0] in ("v197sgb", "v197lgb") else p for p in points]  # report 01 stars the final release; report 00 keeps circles  # llama-zip's line bottom to top, by ratio (no fold in any view)
        desktop = scatter(points, title, xlabel, "Compression ratio", tick, 0.5 if zoom else 2,
                          W=width, H=height, xfmt=fmt, left=58 if zoom else 46,
                          notes=() if zoom else tuple(dict(n, **(nudge or {}).get(n["id"], {})) for n in notes),
                          bold_first=xlabel.split(" time")[0], tight=not zoom, fs=FS, afs=AFS)
        # A second viewBox keeps labels readable on phones without changing any plotted value.
        small = [dict(p, glabel="ilogs (vLLM)") if p.get("glabel") == "ilogs (early vLLM implementation)" else p
                 for p in points]
        mobile_notes = tuple(dict(n, text="Classical" if n["id"] == "classical" else n["text"]) for n in notes)
        mobile = scatter(small, title, xlabel, "Compression ratio", tick, 0.5 if zoom else 2,
                         W=335, H=290, xfmt=fmt, left=58 if zoom else 46,
                         notes=() if zoom else mobile_notes, bold_first=xlabel.split(" time")[0], tight=not zoom)
        if not zoom:
            desktop = better(desktop)  # desktop only: the phone chart has no free corner
        return f'<div class="chart-desktop">{desktop}</div><div class="chart-mobile">{mobile}</div>'

    LDX = {("classical", "paq8px -8"): 10, "yan": 20}  # Fig. 1: these labels sit left of their squares; closer to them (user, 2026-12-14)
    total = [dict(p, ldx=LDX.get(p["src"], LDX.get(p["src"][0], 0))) for p in total]
    hero = panel(with_cards(total, "per GB"), "Compression ratio against zip + unzip time", "Zip + unzip time for 1 GB", 780, 370)
    zoom = panel(ablations, "Unzip detail for selected ilogs versions", "Unzip time for 1 GB (detail)", 760, 275, zoom=True)
    series = {p["key"]: p for p in ablations}
    legend = "".join(f'<span>{legend_icon(p["color"], p["marker"], p["key"])}{E(p["series_name"])}</span>'
                     for p in series.values())
    ablation = f'<div class="benchmark-legend">{legend}</div><div class="benchmark-hero">{zoom}</div>'
    # Fig. 3: one panel, several views (per GB on the H100, on a Mac, one 10 MB archive, one dataset) switched by radio buttons
    import long_bench_table as bench
    mac = [p for p in bench.fig1_mac(overview)[0]]
    def per_part(part):
        return [dict(p, x=p["parts"][part][1] + p["parts"][part][2], y=p["parts"][part][0], zip=p["parts"][part][1], unzip=p["parts"][part][2],
                     tip=f'{p["tip"].split(":")[0]}, {DATASET[part]} only · ratio {p["parts"][part][0]:.1f}x · zip + unzip '
                         f'{duration(p["parts"][part][1] + p["parts"][part][2])} per GB') for p in overview if "parts" in p]
    def loghub():  # Loghub (about 10 of 14 systems unseen; HDFS, OpenSSH, Linux, Apache partly in hcompany_cu, finetune leak_audit_full.json): ilogs-v1 and the classical compressors, the only ones run there
        P, C = bench.loghub_points(), bench.loghub_classical()
        out = []
        for p in overview:
            k = p["src"][0]
            if k in P:
                v = P[k].get(int(p["src"][1].split()[-1][:-1]) * 1024)
                name = f"{METHOD} (ours)" + (", long-window model" if k == "v197lgb" else "")
            elif k == "classical":
                v = C.get(p["src"][1]); name = p["src"][1]
                p = dict(p, note=None)  # each classical point is labelled here; the group heading sat on the log compressors
            else:
                continue
            if v:
                out.append(dict(p, y=v["ratio"], zip=v["zip"], unzip=v["unzip"], x=v["zip"] + v["unzip"], parts=None,
                                tip=f'{name}, Loghub · ratio {v["ratio"]:.1f}x · zip {duration(v["zip"])} · unzip {duration(v["unzip"])} · '
                                    f'zip + unzip {duration(v["zip"] + v["unzip"])} per GB'))
        for kind, fn, *sub in MORE_LOGHUB:  # other baselines: their Fig. 1 point's style, Loghub's pooled ratio and per-GB times
            f = ROOT / "data/benchmarks/results" / kind / f"{fn}.json"  # (sub: which of the kind's Fig. 1 points, by its name)
            tmpl = next((p for p in overview if p["src"][0] == kind and (not sub or sub[0] in p["src"][1])), None)
            if not f.exists() or tmpl is None:
                continue
            r = json.loads(f.read_text())
            y = r["ratio_pooled"]  # per GB over the job's parallel inputs where the file has it (8 workers, as cmix)
            z, u = r.get("zip_s_per_GB_workers", r["zip_s_per_GB"]), r.get("unzip_s_per_GB_workers", r["unzip_s_per_GB"])
            name = tmpl.get("label") or tmpl["src"][1]
            out.append(dict(tmpl, y=y, zip=z, unzip=u, x=z + u, parts=None, note=None,  # own labels (the
                            **({"lpos": "left"} if kind == "nncp" else {}),  # bold note sat on NNCP's square here)
                            tip=f'{name}, Loghub · ratio {y:.1f}x · zip {duration(z)} · unzip {duration(u)} · zip + unzip {duration(z + u)} per GB'))
        for tool, name, fn in LOG_TOOLS:  # log compressors (official code, data/benchmarks/logcomp_bench.py): pooled ratio, one-stream
            f = ROOT / "data/benchmarks/results" / tool / f"{fn}.json"  # per-GB times over 16 workers as for the classical ones
            r = json.loads(f.read_text()) if f.exists() else {}
            fs = list(r.get("files", {}).values())
            if not fs or r.get("zip_s_per_GB") is None or r.get("unzip_s_per_GB") is None:  # Logzip: no decompressor
                continue
            y = r.get("ratio_pooled") or sum(x["bytes"] for x in fs) / sum(x["size"] for x in fs)
            z, u = r["zip_s_per_GB"] / 16, r["unzip_s_per_GB"] / 16
            ok = sum(bool(x["roundtrip"]) for x in fs)
            out.append(dict(label=name, y=y, zip=z, unzip=u, x=z + u, color=LOGTOOL_COLOR, tcolor=darken(LOGTOOL_COLOR), marker="square",
                            note="logtools", hl=True, src=("logtools", name),
                            tip=f'{name}, Loghub · ratio {y:.1f}x · zip {duration(z)} · unzip {duration(u)} · zip + unzip {duration(z + u)} per GB · '
                                f'{"every file restored exactly" if ok == len(fs) else f"{ok} of {len(fs)} files restored exactly"}'))
        LOGHUB_PTS[:] = out  # for the text's Loghub numbers (values())
        return out
    views = (("zip", "Zip", zip_, "Zip time for 1 GB"),  # no zip + unzip view: Fig. 1 shows it (user, 2026-12-13)
             ("unzip", "Unzip", unzip, "Unzip time for 1 GB"),
             ("maczip", "Mac zip", [dict(p, x=p["zip"]) for p in mac if p.get("zip")], "Zip time for 1 GB on a Mac"),
             ("macunzip", "Mac unzip", [dict(p, x=p["unzip"]) for p in mac if p.get("unzip")], "Unzip time for 1 GB on a Mac"),
             ("mb10", "10 MB", ten_mb(overview), "Zip + unzip time per 10 MB archive"),
             ("wiki", "Wikipedia", per_part("enwik8"), "Zip + unzip time for 1 GB, Wikipedia only"),
             ("logs", "Agent logs", per_part("pairlogs"), "Zip + unzip time for 1 GB, agent logs only"),
             ("loghub", "Loghub", loghub(), "Zip + unzip time for 1 GB, Loghub system logs (about 10 of 14 systems unseen in training)"))
    radios = "".join(f'<input type="radio" name="fig3-view" id="fig3-{k}" value="{k}"{" checked" if n == 0 else ""}>'
                     for n, (k, *_) in enumerate(views))
    labels = "".join(f'<label for="fig3-{k}">{name}</label>' for k, name, *_ in views)
    NUDGE = {"zip": {"neural": dict(dx=70, dy=-5)}}  # the zip view: "Language model baselines" sat on a square (user, 2026-12-14)
    UNIT = {"maczip": "per GB on the Mac", "macunzip": "per GB on the Mac", "mb10": "for one 10 MB archive", "wiki": "per GB of Wikipedia",
            "logs": "per GB of agent logs", "loghub": "per GB of Loghub"}
    panels = "".join(f'<div class="view view-{k}">{panel(with_cards(pts, UNIT.get(k, "per GB")), f"Compression ratio against {xl[0].lower() + xl[1:]}", xl, 780, 290, nudge=NUDGE.get(k))}</div>'
                     for k, name, pts, xl in views)
    rules = "".join(f"figure:has(#fig3-{k}:checked) .vsub-{k} {{display:block}} "
                    f"#fig3-{k}:checked ~ .segmented label[for=fig3-{k}] {{background:#1864ab; color:#fff}} "
                    f"#fig3-{k}:focus-visible ~ .segmented label[for=fig3-{k}] {{outline:2px solid #1864ab; outline-offset:2px}} "
                    f"#fig3-{k}:checked ~ .views .view-{k} {{display:block}}\n"
                    f"#fig3-{k}:checked ~ .segmented label[for=fig3-{k}]::after {{content:''; position:absolute; inset:-4px; border-radius:9px; "
                    f"border:1.5px solid #74b3ef; pointer-events:none; animation:seg-pulse 2.4s ease-in-out infinite}}\n" for k, *_ in views)
    toggle = (f'<style>{rules}</style><div class="view-toggle">{radios}<div class="views">{panels}</div>'
              f'<div class="segmented" role="radiogroup" aria-label="View">{labels}</div></div>')  # buttons below the chart
    return hero, ablation, toggle



FIG2 = """<div class="coding-flow">
  <section class="flow-lane" aria-labelledby="flow-zip">
    <h3 id="flow-zip">Zip</h3>
    <p>Score many known tokens in parallel.</p>
    <span class="flow-endpoint">Original text</span>
    <ol class="flow-steps">
      <li><strong>Tokenize the text</strong><span>Split it into model tokens.</span></li>
      <li class="flow-model"><strong>Score the known tokens</strong><span>For each position, the model predicts what comes next from the earlier tokens.</span></li>
      <li><strong>Arithmetic encode</strong><span>Use the model’s probabilities and the actual tokens to write bits.</span></li>
    </ol>
    <span class="flow-endpoint flow-out">Archive bits</span>
  </section>
  <section class="flow-lane decode" aria-labelledby="flow-unzip">
    <h3 id="flow-unzip">Unzip</h3>
    <p>Recover one token at a time.</p>
    <span class="flow-endpoint">Start with an empty prefix</span>
    <div class="flow-repeat">
      <ol class="flow-steps">
        <li class="flow-model"><strong>Predict the next token</strong><span>The model reads the tokens recovered so far.</span></li>
        <li><strong>Arithmetic decode</strong><span>Use those probabilities and the archive bits to read the next token.</span></li>
        <li><strong>Append the recovered token</strong><span>It becomes part of the prefix for the next prediction.</span></li>
      </ol>
      <span class="flow-repeat-label">Repeat until all tokens are recovered</span>
    </div>
  </section>
</div>"""

GROUPS = (  # the ablation figure: each group reverted to ilogs-v0.5's version (report 01 Sec. 3's kinds; segment length: the position along each curve)
    ("model", "No custom language model", "with the base Qwen3-0.6B-Base (28 layers, not fine-tuned) in place of our model", ("model",), "#d9480f", "sec-3-1"),
    ("engine", "No custom compression engine", "without our compression engine (no copies, side streams, drafts or CPU pipeline)",
     ("archive format", "speculation", "CPU"), "#7048e8", "sec-3-2"),
    ("kernels", "No custom kernels", "with vLLM and floating point in place of our GPU kernels", ("engine kernels",), "#0c8599", "sec-3-3"))

MEASURED = {"engine": "abl-noengine", "model": "abl-basemodel"}  # group -> bench tag of its measured ablation (slurm_scripts/il00_ablate.sh)
KERNELS_VIA = "abl-basemodel-noengine"  # kernels: ilogs-v0.5 (vLLM) over the base model in our engine with no compression engine


def measured_factors(tag):
    """{segment K: (ratio, zip, unzip) of the ablation arm over the v19.7 arm in the same job}, weighted 1/4 enwik8, 3/4 PairLogs
    (geometric), from data/benchmarks/results/v15_gb/bench.jsonl rows tagged "[tag]" and "[tag-ref]" (the latest of each)."""
    import json
    import math
    rows = {}
    for line in (Path(__file__).resolve().parents[1] / "data/benchmarks/results/v15_gb/bench.jsonl").read_text().splitlines():
        r = json.loads(line)
        for arm in (tag, tag + "-ref"):
            if r.get("arm", "").endswith(f"[{arm}]") and r.get("roundtrip"):
                rows[(arm, r["set"], r["segment"])] = r
    out = {}
    for seg in sorted({k[2] for k in rows}):
        f = [0.0, 0.0, 0.0]
        for st, w in (("rate_enwik8", 0.25), ("rate_pairlogs", 0.75)):
            a, b = rows.get((tag, st, seg)), rows.get((tag + "-ref", st, seg))
            if not (a and b):
                break
            for i, k in enumerate(("ratio", "zip_s", "unzip_s")):
                f[i] += w * math.log(a[k] / b[k])
        else:
            out[seg // 1024] = tuple(math.exp(x) for x in f)
    return out


def abl21(knob, seg=8192):
    """The final release's ablation <knob> (research/compress/ilogs_research/versions.py "ilogs-gpu-v21.1-abl-<knob>") against the v21.1 control of the same
    job (slurm_scripts/il00_ablate21.sh; bench.jsonl rows "[abl21-<knob>]" / "[abl21-ref]", the control the geometric mean of
    the job's first and last run): {"enwik8" / "pairlogs" / "mix": (ratio, zip, unzip) factors, arm over control; "slots": (arm,
    control)}, the mix weighted 1/4 enwik8, 3/4 PairLogs (geometric); None until both sets have a round-tripped arm."""
    import json
    import math
    arm, ref = {}, {}
    for line in (Path(__file__).resolve().parents[1] / "data/benchmarks/results/v15_gb/bench.jsonl").read_text().splitlines():
        r = json.loads(line)
        a = r.get("arm", "")
        if r.get("segment") != seg or not r.get("roundtrip") or r.get("set") not in ("rate_enwik8", "rate_pairlogs"):
            continue
        if a.endswith(f"[abl21-{knob}]"):
            arm[r["set"]] = r  # the latest
        elif a.endswith("[abl21-ref]"):
            ref.setdefault((r["set"], r.get("job")), []).append(r)
    out, mix = {}, [0.0, 0.0, 0.0]
    for st, part, w in (("rate_enwik8", "enwik8", 0.25), ("rate_pairlogs", "pairlogs", 0.75)):
        a = arm.get(st)
        refs = ref.get((st, a.get("job"))) if a else None
        if not refs:
            return None
        f = tuple(a[k] / math.exp(sum(math.log(x[k]) for x in refs) / len(refs)) for k in ("ratio", "zip_s", "unzip_s"))
        out[part] = f
        for i in range(3):
            mix[i] += w * math.log(f[i])
        out.setdefault("slots", (a.get("slots"), refs[0].get("slots")))
    out["mix"] = tuple(math.exp(x) for x in mix)
    return out


def abl21_rate(knob):
    """(ratio, zip x, unzip x) of abl21 arm <knob> over the v21.1 control on the per-GB footing of ilogs' own 8K points: each side's
    estimate (long_bench_table.gb_estimate) takes its CPU work, zip speed and drain from its 8K 64 MB run and its steady unzip rate
    from its 4K run (slurm_scripts/il00_ablate21.sh with segment 4096: enwik8 64 MB, PairLogs 128 MB, as the v21.1 curve's 8K
    points borrow it); the control's from the v21.1 rows of the same jobs. Ratio: the 8K runs' (abl21). Mix 1/4 enwik8, 3/4
    PairLogs (geometric). None until every run exists and the 4K runs reached a steady phase."""
    import long_bench_table as bench
    f8 = abl21(knob)
    if not f8:
        return None
    rows = [json.loads(line) for line in open(bench.GBRES) if "[abl21-" in line]

    def last(tag, st, seg, job=None, mb=None):
        c = [r for r in rows if r["arm"].endswith(f"[abl21-{tag}]") and r["set"] == st and r.get("segment") == seg and r.get("roundtrip")
             and (job is None or r["job"] == job) and (mb is None or r.get("mb") == mb)]
        return c[-1] if c else None

    def est(a8, r4):
        if not (a8 and r4 and bench.gb_steady(r4)):
            return None
        u = a8["unzip_stats"]
        rate = dict(r4, bytes=a8["bytes"], zip_s=a8["zip_s"], unzip_s=a8["unzip_s"], stats=a8["stats"],
                    unzip_stats=dict(r4["unzip_stats"], drain_s=u.get("drain_s") or u["unzip_gpu_s"]))
        return bench.gb_estimate(a8, rate)
    lz, lu = 0.0, 0.0
    for st, w, mb4 in (("rate_enwik8", 0.25, 64), ("rate_pairlogs", 0.75, 128)):
        a8 = last(knob, st, 8192, mb=64)
        a4 = last(knob, st, 4096, mb=mb4)
        if not (a8 and a4):
            return None
        e_a, e_r = est(a8, a4), est(last("ref", st, 8192, a8["job"]), last("ref", st, 4096, a4["job"]))
        if not (e_a and e_r):
            return None
        lz += w * math.log(e_a[0] / e_r[0])
        lu += w * math.log(e_a[1] / e_r[1])
    return f8["mix"][0], math.exp(lz), math.exp(lu)


def abl21_best(src):
    """An ABL21_ROWS source's (ratio, zip x, unzip x, wiki ratio, logs ratio): per GB (abl21_rate) when its 4K runs exist, else the
    8K 64 MB factors (abl21); a ("pair", a, b) source is arm a over arm b (both against their same-job controls, which cancel)."""
    def one(k):
        f = abl21(k)
        if not f:
            return None
        g = abl21_rate(k) or f["mix"]
        return g + (f["enwik8"][0], f["pairlogs"][0])
    if isinstance(src, tuple) and src[0] == "pair":
        if abl21_rate(src[1]) and abl21_rate(src[2]):
            x, y = one(src[1]), one(src[2])
        else:  # no per-GB estimate (the no-draft decoder records no steady phase): the 4K runs, the busiest GPU (PairLogs 128 MB)
            fx, fy = abl21(src[1], 4096), abl21(src[2], 4096)
            x, y = (fx and fx["mix"] + (fx["enwik8"][0], fx["pairlogs"][0])), (fy and fy["mix"] + (fy["enwik8"][0], fy["pairlogs"][0]))
        return tuple(p / q for p, q in zip(x, y)) if x and y else None
    return one(src)


ABL21_ROWS = (  # Table 1 (collapsed under Fig. 3): (group, change, source). source: an abl21 knob measured against ilogs-gpu-v21.1 at
    # 8K, ("group", key) for a Fig. 3 group point, or ("note", text) for a change the final version cannot run without (the text gives
    # the gain measured when it was added, from report 01)
    ("Model", "Our model (Qwen3-0.6B-Base instead)", ("group", "model")),
    ("Model", "Last fine-tune, on decontaminated data", "w53b"),
    ("Model", "Pruning 28 to 13 layers, with distillation", ("note", "Not separable; when added: unzip about 2x faster")),
    ("Model", "Sliding windows (53 to 1,024 tokens)", ("note", "Not separable; keeps each stream's cache the same size at any length")),
    ("Model", "Split head windows", ("note", "Not separable; when added: unzip about 12% faster at the same ratio")),
    ("Model", "Integer weights & activations", ("note", "Not separable; needed for bit-exact unzip on other machines")),
    ("Model", "Token pairs", ("note", "Not separable; fewer model steps for the same text")),
    ("Model", "Vocabulary trimmed via the archive header", ("note", "Token pairs require it; the output layer scores only the ids that occur")),
    ("Engine", "The whole compression engine", ("group", "engine")),
    ("Engine", "Copies of long repeats", "nocopies"),
    ("Engine", "Hoisting of repeated lines", "nohoist"),
    ("Engine", "N-gram mixture", "nmix"),
    ("Engine", "Side streams (timestamps, IDs)", "nofields"),
    ("Engine", "CPU drafts", "nocpudraft"),
    ("Engine", "Speculative unzip", ("pair", "nospec-nocopies", "nocopies-nmix")),  # measured with copies off: without speculation the engine
    # decodes only without copies and without the n-gram mixture (jobs 2688986, 2689143), so this row is "no drafts" over
    # "drafts" with both of those off in each (same archive bytes)
    ("Engine", "Base64 side stream", ("note", "Fires on none of these sets; about 1% higher ratio on base64-heavy files")),
    ("Engine", "LZMA fallback", ("note", "Fires on none of these sets; codes a frame with LZMA when that is smaller")),
    ("Kernels", "Our kernels (vLLM instead)", ("group", "kernels")),
    ("Kernels", "Pipelined zip", "nopipe"),
    ("Kernels", "Coder on the GPU", ("note", "Not separable; when added: unzip about 20% faster")))


def ablation_chart21(overview):
    """Fig. 3 on the final release: the ilogs curves (ilogs-gpu-v21.1 and its long-window line) and, per group of GROUPS, one point
    at 8K, the final release with that group taken out, measured against a same-job v21.1 control (abl21). Kernels: ilogs-v0.5
    (vLLM on the base model) over the base model in our engine without the compression engine (abl21 "basemodel-noengine"),
    times only. Returns (chart html, {group: (ratio %, zip x, unzip x, measured)}, table rows), or None until the runs exist."""
    import long_bench_table as bench
    from svg_scatter import scatter
    from long_bench_table import fmt, tick
    F = {k: abl21(k) for k in ("noengine", "basemodel", "basemodel-noengine")}
    if not all(F.values()):
        return None
    ours = [p for p in overview if p["src"][0] == "v197sgb"]
    longw = [p for p in overview if p["src"][0] == "v197lgb"]
    o8 = next(p for p in ours if p["src"][1].endswith(" 8K"))
    v05 = next(p for p in overview if p["src"][0] == "gpu" and p["src"][1].startswith("8,192"))
    ab = F["basemodel-noengine"]["mix"]
    meas = {"model": abl21_gb("basemodel", F["basemodel"]["mix"]), "engine": abl21_rate("noengine") or F["noengine"]["mix"],
            "kernels": (1.0, v05["zip"] / (o8["zip"] * ab[1]), v05["unzip"] / (o8["unzip"] * ab[2]))}
    pts, factors = [], {}
    for grp, kind in ((ours, "main model"), (longw, "long-window model")):
        for p in grp:
            pts.append(dict(p, x=p["zip"] + p["unzip"], key="ours", glabel=f"{METHOD} (ours)" if grp is ours else None, label=None, marker="circle",
                            mr=6 if p is o8 else 0, noleader=True,  # only the 8K point the ablations start from keeps its marker lsolid=True, gwidth=2.6,
                            tip=f'{METHOD} (ours), {kind}, {p["src"][1].split()[-1]} segments · ratio {p["y"]:.1f}x · '
                                f'zip + unzip {duration(p["zip"] + p["unzip"])} per GB'))
    for key, name, what, kinds, _, _ in GROUPS:
        fr, fz, fu = meas[key]
        color, name = "#4dabf7", name.replace("language model", "LM")  # one lighter blue for every ablation (user, 2026-12-14)
        factors[key] = (100 * (1 / fr - 1), fz, fu, True)
        r, z, u = o8["y"] * fr, o8["zip"] * fz, o8["unzip"] * fu
        pts.append(dict(label=None, x=z + u, y=r, zip=z, unzip=u, color=color, tcolor="#1c7ed6", gcolor="#1c7ed6", marker="circle", mr=6, key=key,
                        group=(key,), glabel=name, gany=True, lpos="left" if key == "model" else "right", noleader=True, tbold=False, src=(key, "8K"),
                        tip=f'Measured, {what}, 8K segments · ratio {r:.1f}x · zip {duration(z)} · unzip {duration(u)} · '
                            f'zip + unzip {duration(z + u)} per GB'))
    pq = next(p for p in overview if p["src"] == ("classical", "paq8px -8"))  # the strongest classical compressor, for scale
    pts.append(dict({k: v for k, v in pq.items() if k not in ("group", "glabel", "gany")}, x=pq["zip"] + pq["unzip"], label="paq8px -8",
                    lpos="left", noleader=True, tbold=False, tip=f'paq8px -8 (classical, no language model) · ratio {pq["y"]:.1f}x · zip + unzip {duration(pq["zip"] + pq["unzip"])} per GB'))
    pts = [p if p.get("key") == "ours" else {k: v for k, v in p.items() if k not in ("link", "lcolor")} for p in pts]
    chart = scatter(pts, "Ablations", "Zip + unzip time for 1 GB", "Compression ratio", tick, 2, W=780, H=290, xfmt=fmt, left=50,
                    bold_first="Zip + unzip", fs=FS, afs=AFS)
    rows = []  # the table: (what is off, ratio %, zip x, unzip x, zip + unzip at 8K in min, its change %)
    J0 = (o8["zip"] + o8["unzip"]) / 60
    for grp, what, src in ABL21_ROWS:
        if isinstance(src, tuple) and src[0] == "note":
            rows.append((grp, what, None, src[1]))
            continue
        if isinstance(src, tuple) and src[0] == "group":  # a Fig. 3 group: its measured factors (kernels: times only, ratios not split)
            fr, fz, fu = meas[src[1]]
            f = {"model": F["basemodel"], "engine": F["noengine"]}.get(src[1])
            e, pl = (f["enwik8"][0], f["pairlogs"][0]) if f else (None, None)
        else:  # a knob or a pair of knobs: per GB when the 4K runs exist (abl21_best)
            b = abl21_best(src)
            if not b:
                continue
            fr, fz, fu, e, pl = b
        J = (o8["zip"] * fz + o8["unzip"] * fu) / 60
        rows.append((grp, what, (fr, fz, fu, J, e, pl), None))
    import long_bench_table as bench
    v8 = next(r for r in json.load(open(bench.V21FINAL))["rows"] if r["model"] == "v21.1" and r["segment"] == 8192)["parts"]
    R0 = (o8["y"], v8["enwik8"][0], v8["pairlogs"][0])  # ilogs' 8K ratios (mix, Wikipedia, agent logs), as in Fig. 1 / Fig. 3
    return f'<div class="benchmark-hero">{chart}</div>', factors, (rows, J0, F, R0)


def abl21_gb(knob, mix, seg=8192):
    """(ratio, zip x, unzip x) of an abl21 arm on the per-GB footing of ilogs' own points: the arm's 1 GB estimate (gb_estimate, from
    its 64 MB run, which needs every slot busy for a third of the run) over ilogs-gpu-v21.1's published per-GB seconds per set
    (prn_gb_table_v21_1.json), weighted 1/4 enwik8, 3/4 PairLogs. Only the base model keeps its (116) slots busy at 64 MB; ilogs
    (3,141 slots) never does there, so for other arms this returns `mix` (the same-job 64 MB factors) unchanged."""
    import long_bench_table as bench
    v = next(r for r in json.load(open(bench.V21FINAL))["rows"] if r["model"] == "v21.1" and r["segment"] == seg)["parts"]
    f = {}
    for line in open("data/benchmarks/results/v15_gb/bench.jsonl"):
        if f"[abl21-{knob}]" in line:
            r = json.loads(line)
            if r["segment"] == seg and r["set"].startswith("rate_") and (e := bench.gb_estimate(r)):
                f[r["set"][5:]] = (e[0] / v[r["set"][5:]][1], e[1] / v[r["set"][5:]][2])
    if set(f) != {"enwik8", "pairlogs"}:
        return mix
    g = lambda k: math.exp(0.25 * math.log(f["enwik8"][k]) + 0.75 * math.log(f["pairlogs"][k]))  # noqa: E731
    return mix[0], g(0), g(1)


def ablation_table21(caption, rows, J0, R0):
    """Table 1 under Fig. 3: one row per change of ABL21_ROWS, tagged by group; measured rows show the change against ilogs at 8K:
    compression ratios (ilogs' 8K ratios R0 times the same-job factor), the change from ilogs in parentheses (blue up, red down)."""
    def rt(f, r0):
        if f is None:
            return "n/a"
        r = r0 * f
        d = round(r, 1) - round(r0, 1)  # the change in the shown values, so 12.5x next to 12.6x always gets its (-0.1)
        dd = "" if abs(d) < 0.05 else f' <span class="dd {"pos" if d > 0 else "neg"}">({d:+.1f})</span>'
        return f"{r:.1f}x{dd}"
    tr, last = [], None
    for grp, what, m, note in rows:
        g = f'<td class="grp">{grp}</td>' if grp != last else "<td></td>"
        cls = ' class="gstart"' if grp != last and last else ""
        last = grp
        if m is None:
            tr.append(f'<tr{cls}>{g}<td>{E(what)}</td><td class="note" colspan=6>{E(note)}</td></tr>')
            continue
        r, z, u, j, e, pl = m
        tr.append(f'<tr{cls}>{g}<td>{E(what)}</td><td class="cr">{rt(None if e is None else r, R0[0])}</td><td class="cr">{rt(e, R0[1])}</td>'
                  f'<td class="cr">{rt(pl, R0[2])}</td><td class="ct t0">{z:.2f}x</td><td class="ct">{u:.2f}x</td><td class="ct">{j:.1f}</td></tr>')
    # two column groups (user, 2026-12-14): spanning headers with a rule under each, a faint tint on the ratio cells and a
    # hairline before the time cells; note rows (one cell across both groups) stay untinted
    return (f'<table id="tab-ablate" class="abl"><caption>{caption}</caption><thead>'
            f'<tr class="cg"><th rowspan=2>Group</th><th rowspan=2>Taken out</th><th colspan=3 class="cr"><span>Compression ratio</span></th>'
            f'<th colspan=3 class="ct t0"><span>Time</span></th></tr>'
            f'<tr><th class="cr">Mix</th><th class="cr">Wikipedia</th><th class="cr">Agent logs</th><th class="ct t0">Zip</th><th class="ct">Unzip</th>'
            f'<th class="ct">Min for 1 GB</th></tr></thead>'
            f'<tbody><tr class="ref"><td></td><td>Nothing (ilogs)</td><td class="cr">{R0[0]:.1f}x</td><td class="cr">{R0[1]:.1f}x</td>'
            f'<td class="cr">{R0[2]:.1f}x</td><td class="ct t0"></td><td class="ct"></td><td class="ct">{J0:.1f}</td></tr>{"".join(tr)}</tbody></table>')


LOGHUB_PTS = []  # Fig. 2's Loghub view points, kept for the text
ABL_OVERVIEW = None  # data(): the v19.7 points for Fig. 3 while Fig. 1 shows the final release (bench.FIG1_FINAL)


def ablation_chart(overview):
    """Ours (ilogs-v1, the short-window model over segment lengths) and, per group of GROUPS, the same curve with that group's
    changes taken out: an ESTIMATE until measured, from report 01 Sec. 3's accounting (data/benchmarks/sec3_overview.py: each
    measured step's log change in ratio, zip and unzip time, summed over the group's kinds, applied to every point). Also
    ilogs-v0.5 (all three out), measured. Returns (chart html, {group: (ratio %, zip x, unzip x)})."""
    import math
    import sec3_overview as S3
    overview = ABL_OVERVIEW or overview
    OURS = f"{METHOD}-v19.7 (ours)" if ABL_OVERVIEW else f"{METHOD} (ours)"  # Fig. 3 stays on v19.7, named as such, once Fig. 1 moves on
    import long_bench_table as bench
    from svg_scatter import scatter
    from long_bench_table import fmt, tick
    _, acc, _ = S3.accounting(skip=("v19.9",))  # ours is v19.7: its chain from v1, without v19.9's kernels
    ours = [p for p in overview if p["src"][0] == "v197sgb"]
    v05 = [p for p in overview if p["src"][0] == "gpu"]
    blue = bench.ILOGS_BLUE
    pts, factors = [], {}
    for p in ours:
        pts.append(dict(p, x=p["zip"] + p["unzip"], key="ours", glabel=OURS, marker="circle", mr=6, noleader=True, lsolid=True, gwidth=2.6,
                        tip=f'{OURS}, {p["src"][1].split()[-1]} segments · ratio {p["y"]:.1f}x · zip + unzip {duration(p["zip"] + p["unzip"])} per GB'))
    for key, name, what, kinds, color, _ in GROUPS:
        lr, lz, lu = (sum(acc[k][i] for k in kinds) for i in range(3))
        meas = measured_factors(MEASURED[key]) if key in MEASURED else {}
        if key == "engine" and meas:  # ratio per length (exact), time as the geometric mean over lengths: the per-length time
            gz, gu = (math.exp(sum(math.log(f[i]) for f in meas.values()) / len(meas)) for i in (1, 2))  # factors differ by a few
            meas = {k: (f[0], gz, gu) for k, f in meas.items()}  # percent, within run-to-run noise of 64 MB runs (which do not fill
            # every slot at 8K and longer), and would put the points out of order in time
        if key == "kernels":  # vLLM over our kernels, both on the base model with ilogs-v0.5's archive: v0.5's measured per-GB times
            ab = measured_factors(KERNELS_VIA)  # over (ours x the base-model-no-engine factors) at the same nominal segment length;
            v05k = {int(q["src"][1].split()[0].replace(",", "")) // 1024: q for q in v05}  # the ratio is kept (a float model would
            meas = {}  # not pay the untrained base model's integer cost that this pair includes)
            for q in ours:
                k = int(q["src"][1].split()[-1][:-1])
                if k in ab and k in v05k:
                    v = v05k[k]
                    meas[k] = (1.0, v["zip"] / (q["zip"] * ab[k][1]), v["unzip"] / (q["unzip"] * ab[k][2]))
            # One factor for every length, the one at 8K: on the base model both engines' costs grow with segment length, at
            # different rates (vLLM's zip barely changes), so per-length factors (unzip 2.2x at 2K to 1.8x at 8K) do not carry
            # over to our windowed model, whose time hardly depends on length, and would bend the curve backwards.
            meas = {int(q["src"][1].split()[-1][:-1]): meas[8] for q in ours} if 8 in meas else {}
        fac = {int(p["src"][1].split()[-1][:-1]): ((1 / meas[k][0], meas[k][1], meas[k][2]) if (k := int(p["src"][1].split()[-1][:-1])) in meas
                                                   else (math.exp(lr), math.exp(-lz), math.exp(-lu))) for p in ours}
        f8 = fac[8]  # the text's numbers: 8K
        factors[key] = (100 * (f8[0] - 1), f8[1], f8[2], bool(meas))
        for p in ours:
            seg = p["src"][1].split()[-1]
            fr, fz, fu = fac[int(seg[:-1])]
            m = int(seg[:-1]) in meas
            r, z, u = p["y"] / fr, p["zip"] * fz, p["unzip"] * fu
            pts.append(dict(p, x=z + u, y=r, zip=z, unzip=u, color=color, tcolor=color, gcolor=color, gdash=not m, gwidth=1.6, mr=5, marker="circle",
                            tbold=False, key=key, group=(key,), glabel=name, parts=None, lpos="right", gany=True,
                            tip=f'{"Measured" if m else "Estimate"}, {what}, {seg} segments · ratio {r:.1f}x · zip {duration(z)} · unzip {duration(u)} · '
                                f'zip + unzip {duration(z + u)} per GB'))
    for p in (p for p in overview if p["src"][0] == "v197lgb"):  # the curve's upper part: the long-window model (8K-32K),
        pts.append(dict(p, x=p["zip"] + p["unzip"], key="ours", glabel=None, label=None, marker="circle", mr=6, noleader=True, lsolid=True, gwidth=2.6,  # one label (the lower part's); not ablated
                        tip=f'{OURS}, long-window model, {p["src"][1].split()[-1]} segments · ratio {p["y"]:.1f}x · '
                            f'zip + unzip {duration(p["zip"] + p["unzip"])} per GB'))
    # ilogs-v0.5 is not drawn in the blog's figures (user, 2026-12-13); its runs still set the kernel factor above
    pts = [p if p.get("key") == "ours" else {k: v for k, v in p.items() if k not in ("link", "lcolor")} for p in pts]  # Fig. 1's dotted join only within ilogs-v1
    chart = scatter(pts, "Ablations", "Zip + unzip time for 1 GB", "Compression ratio", tick, 2, W=780, H=290, xfmt=fmt, left=50,
                    bold_first="Zip + unzip", fs=FS, afs=AFS)
    return f'<div class="benchmark-hero">{chart}</div>', factors


CSS = """body {padding-block:1.25rem 3rem}
article {max-width:82ch; margin-inline:auto; line-height:1.5}
article p, article p.lead {max-width:none; margin-block:.65rem}
article p, article li {text-align:justify; hyphens:auto; -webkit-hyphens:auto}  /* justified, not ragged right (user) */
article > h2 {margin-block:1.2rem .45rem}
article > h3 {margin-block:1rem .35rem}
article details.more {margin-block:.7rem}
.abstract { --inset:clamp(.7rem, 2.5vw, 1.8rem); margin-inline:calc(-1 * var(--inset));
  padding:clamp(.9rem, 2vw, 1.25rem) calc(var(--inset) - 1px) 0; border:1px solid #cbd8de;
  border-radius:10px; background:#f6f9fa; }
.byline {display:flex; flex-wrap:wrap; align-items:center; gap:.3rem .9rem; margin:.5rem 0 .2rem; font-size:.92rem; color:var(--text-2)}
.byline .authors {color:#182e3b; font-weight:600}
.byline .authors a {color:inherit}
.byline .affil {display:inline-flex; align-items:center; gap:4px; color:#182e3b; text-decoration:none; line-height:1}
.byline .affil svg {height:17px; width:auto}
.byline .affil .affil-name {font-family:Lato, sans-serif; font-weight:700; font-size:15px; letter-spacing:-0.01em}
.byline .affil .leaf {color:#00a35c}
.byline > * + * {padding-left:.9rem; border-left:1px solid #cbd8de}
.byline > .gh {margin-left:0; border-left:0; padding:.3rem .7rem; font-size:.82rem; gap:.45rem}
.byline > .gh svg {width:15px; height:15px}
.byline > .gh .repo {font-size:.74rem; padding-left:.45rem}
html.toc-side .abstract .cta-row {display:none}
.abstract .cta-row {display:flex; flex-wrap:wrap; align-items:center; gap:.6rem 1.6rem; margin:.6rem 0 0; padding:.65rem 0 .75rem; border-top:1px solid #cbd8de}
.abstract .cta-row .contents {border-top:0; padding:0; margin:0}
.gh {display:inline-flex; align-items:center; gap:.55rem; padding:.45rem .85rem; border-radius:7px; background:#182e3b; color:#fff;
  font-size:.9rem; font-weight:600; text-decoration:none; transition:background .15s}
.gh:hover {background:#1864ab; color:#fff}
.gh:focus-visible {outline:2px solid #1864ab; outline-offset:2px}
.gh svg {width:18px; height:18px; fill:currentColor}
.gh .repo {padding-left:.6rem; border-left:1px solid rgba(255,255,255,.28); color:#c3d3db; font-weight:500;
  font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:.8rem}
@media (max-width:620px) {.byline > * + * {padding-left:0; border-left:0} .byline > .gh {margin-left:0}}
.abstract h1 {font-size:clamp(1.5rem,3.2vw,1.85rem); line-height:1.12; letter-spacing:-.035em;
  text-wrap:balance; color:#182e3b}
.abstract .box {margin:.65rem 0 .4rem}
.abstract ul {padding-left:1.2em; margin:.4em 0 .7em}
.abstract li::marker {color:#1864ab}
.abstract ul li + li {margin-top:.3em}
.abstract #fig-1 {background:white; border-color:#d6e0e4}
.abstract .contents {border-top:1px solid #cbd8de; padding:.5rem 0; margin:.6rem 0 0}
@media (max-width:850px) {.abstract {--inset:.7rem}}
.contents {display:flex; flex-wrap:wrap; align-items:baseline; gap:.35em 1.1em; margin:1em 0; font-size:.9em}
.contents ol {display:flex; flex-wrap:wrap; gap:.4em 1.25em; list-style:none; padding:0; margin:0}
.benchmark-hero, .benchmark-panels {text-align:center}
.benchmark-panels {display:grid; gap:.75rem}
.benchmark-panels h3 {margin:.75rem 0 0; font-size:.85rem; text-align:left}
article figure > figcaption {margin-top:.5rem}
article figcaption .sub {font-weight:normal}
.view-toggle {text-align:center}
.view-toggle input {position:absolute; opacity:0; pointer-events:none}
.view-toggle .segmented {display:inline-flex; flex-wrap:wrap; justify-content:center; border:1px solid #a5c8ec; border-radius:6px; margin:.5rem 0 .2rem; font-size:.82rem}
.view-toggle .segmented label {position:relative; padding:.28rem .85rem; cursor:pointer; color:#1864ab; user-select:none; transition:background .15s, color .15s}
.view-toggle .segmented label:first-child {border-radius:5px 0 0 5px}
.view-toggle .segmented label:last-child {border-radius:0 5px 5px 0}
.view-toggle .segmented label:hover {background:#e7f1fb}
@keyframes seg-pulse {0%, 100% {opacity:.55; transform:scale(1)} 50% {opacity:.15; transform:scale(1.03, 1.1)}}
@media (prefers-reduced-motion:reduce) {.view-toggle .segmented label::after {animation:none !important; opacity:.55}}
.view-toggle .segmented label + label {border-left:1px solid #a5c8ec}
.view-toggle .view {display:none}
figcaption .vsub {display:none}
.chart-mobile {display:none}
.benchmark-legend {display:flex; flex-wrap:wrap; justify-content:center; gap:.25rem 1rem; margin:.7rem 0 .1rem; font-size:.8rem}
.benchmark-legend span {display:inline-flex; align-items:center; gap:.32rem}
#fig-2 {padding:1rem}
.coding-flow {display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:.75rem; margin-top:.85rem}
.flow-lane {background:var(--surface-0); border:1px solid var(--border); border-radius:var(--radius);
  padding:.85rem; --flow-color:var(--accent); --model-fill:var(--callout)}
.flow-lane.decode {--flow-color:#176657; --model-fill:#eef7f3}
.flow-lane h3 {margin:0; font-size:1.05rem; color:var(--flow-color)}
.flow-lane > p {margin:.1rem 0 .75rem; font-size:.85rem}
.flow-endpoint {display:inline-block; padding:.16rem .55rem; border:1px solid var(--border);
  border-radius:1rem; font-size:.77rem; font-weight:650}
.flow-steps {list-style:none; padding:0; margin:0}
.flow-steps li {position:relative; margin-top:1.1rem; padding:.5rem .7rem; border-radius:6px;
  background:var(--surface-1); font-size:.85rem}
.flow-steps li::before, .flow-out::before {content:""; position:absolute; top:-.98rem; left:1rem;
  height:.55rem; border-left:1px solid var(--flow-color)}
.flow-steps li::after, .flow-out::after {content:""; position:absolute; top:-.5rem; left:.86rem;
  width:.28rem; height:.28rem; border:solid var(--flow-color); border-width:0 1px 1px 0; transform:rotate(45deg)}
.flow-steps strong {display:block; margin-bottom:.05rem; font-weight:650}
.flow-steps span {color:var(--text-2)}
.flow-steps .flow-model {background:var(--model-fill); box-shadow:inset 3px 0 var(--flow-color)}
.flow-out {position:relative; margin-top:1.1rem}
.flow-repeat {position:relative; padding-right:1.25rem}
.flow-repeat::before {content:""; position:absolute; top:1.18rem; right:.12rem; bottom:0;
  width:1.02rem; border:1px solid var(--flow-color); border-left:0; border-radius:0 7px 7px 0}
.flow-repeat::after {content:""; position:absolute; top:1.02rem; right:1.02rem;
  width:.3rem; height:.3rem; border:solid var(--flow-color); border-width:0 0 1px 1px; transform:rotate(45deg)}
.flow-repeat-label {position:relative; top:.52rem; display:table; margin:0 0 .55rem auto;
  padding:0 .38rem; background:var(--surface-0); color:var(--flow-color); font-size:.75rem; font-weight:650}
@media(max-width:520px) {.chart-desktop {display:none} .chart-mobile {display:block}}
@media(max-width:620px) {.coding-flow {grid-template-columns:1fr} #fig-2 {padding:.75rem}}
"""
FONT = ('<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
        '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Lato:ital,wght@0,400;0,700;0,900;1,400&amp;display=swap">')
FONT_CSS = "body, button, input, svg text {font-family:Lato, system-ui, sans-serif} code, .gh .repo {font-family:ui-monospace,SFMono-Regular,Menlo,monospace}"
REVEAL = """<script>
function revealFigure() {
  const target = document.getElementById(location.hash.slice(1));
  const details = target?.closest("details");
  if (details && !details.open) {
    details.open = true;
    target.scrollIntoView();
  }
}
addEventListener("hashchange", revealFigure);
revealFigure();
</script>"""


def values(series=None, segment_k=8):
    """The numbers the text may use ({{name}} in the markdown) and the figures and tables it places (::: blocks)."""
    import sec3_overview as S3
    rows, parts, small_times, version, overview, ablations = data(series, segment_k)
    if not small_times:
        raise ValueError(f"no 10 MB estimate for {version}")
    ratio, zip_s, unzip_s = rows[f"ilogs {version}"]
    _, v1_zip, v1_unzip = rows["ilogs v1"]
    neural = [p for p in overview if p.get("key") in ("gptzip", "gptzipb", "tufazip")]  # gptzip's naive loop and batched mode, tufazip
    best_neural_ratio = max(p["y"] for p in neural)
    fastest_neural_seconds = min(p["zip"] + p["unzip"] for p in neural)
    hero, ablation, toggle = benchmark_charts(overview, ablations)
    nums = dict(
        version=version, segment_k=segment_k, ratio=ratio, best_neural_ratio=best_neural_ratio,
        ratio_gain=float(f"{100 * (ratio / best_neural_ratio - 1):.1g}"),
        speedup=float(f"{fastest_neural_seconds / (zip_s + unzip_s):.2g}"),
        fastest_neural_days=fastest_neural_seconds / 86400, round_trip_min=(zip_s + unzip_s) / 60,
        zip_time=duration(zip_s), unzip_time=duration(unzip_s), zip_vs_v1=v1_zip / zip_s, unzip_vs_v1=v1_unzip / unzip_s,
        small_zip_s=small_times[0], small_unzip_s=small_times[1],
        pairlogs_ratio=parts["pairlogs"][0], enwik8_ratio=parts["enwik8"][0],
        zstd_space_pct=100 * rows["zstd -19 --long"][0] / ratio, fig1_anim=__import__("ilogs_research.fig1_anim", fromlist=["script"]).script(overview), n_steps=S3.accounting(skip=("v19.9",))[2] - 1, duration=duration)
    nums.update(analysis(overview, ratio, zip_s, unzip_s, small_times))
    import long_bench_table as _lbt
    cal = {k: tuple(c * f for c, f in zip((_lbt.ZIP_CAL, _lbt.UNZIP_CAL), _lbt.final_recal(k))) for k in ("v21gb", "v21lgb")}
    nums.update(zip_cal=cal["v21gb"][0], unzip_cal=cal["v21gb"][1], long_zip_cal=cal["v21lgb"][0], long_unzip_cal=cal["v21lgb"][1])  # each model's calibration to its real 1 GB archives (footnote)
    _runs = {(r["version"], r["segment"]): r for r in json.load(open(_lbt.CALIB_V21))["runs"]} if _lbt.CALIB_V21.exists() else {}
    _m, _l = _runs.get(("ilogs-gpu-v21.1", 16384)), _runs.get(("ilogs-gpu-v21-long-window", 32768))  # the footnote's measured 1 GB runs
    if _m and _l:
        nums.update(cal_zip_meas=_m["zip_min"], cal_zip_est=_m["est_zip_min"], cal_unzip_meas=_m["unzip_min"], cal_unzip_est=_m["est_unzip_min"],
                    cal_long_zip_meas=_l["zip_min"], cal_long_zip_est=_l["est_zip_min"], cal_long_unzip_meas=_l["unzip_min"] / 60, cal_long_unzip_est=_l["est_unzip_min"] / 60)
    nums["bib_author"] = "{{Voyage AI team}}"  # BibTeX author kept as one name (user, 2026-12-14); written via a placeholder since {{ }} is template syntax
    nums["base"] = {p["src"][0]: (p["y"], p["zip"] / 3600, p["unzip"] / 3600, (p.get("parts") or {}).get("pairlogs", (None,))[0])
                    for p in overview if p["src"][0] in ("cmix", "nncp", "ts_zip", "trace", "nacrith", "statesmix", "lstmcompress", "hybridllm",
                                                         "llamazip", "alphazip", "lmic", "llmzip", "adams")
                    and (p["src"][0] != "llamazip" or "Qwen" in p["src"][1])}  # llama-zip: a line over three models; the text quotes its 35B (Qwen) point
    nums["yan"] = {p["src"][1].split(", ", 1)[1]: (p["y"], p["zip"] / 3600, p["unzip"] / 3600) for p in overview if p["src"][0] == "yan"}
    lm = [p for p in overview if p["src"][0] in ("gptzip", "gptzipb", "tufazip", "nacrith", "finezip", "cmix", "nncp", "ts_zip", "trace", "statesmix",
                                                   "lstmcompress", "hybridllm", "llamazip", "alphazip", "lmic", "llmzip", "adams", "yan")]  # every language model baseline in Fig. 1
    best_lm, fast_lm = max(lm, key=lambda p: (round(p["y"], 2), -(p["zip"] + p["unzip"]))), min(lm, key=lambda p: p["zip"] + p["unzip"])
    nums.update(best_lm_ratio=best_lm["y"], best_lm_h=(best_lm["zip"] + best_lm["unzip"]) / 3600, fast_lm_ratio=fast_lm["y"],
                fast_lm_h=(fast_lm["zip"] + fast_lm["unzip"]) / 3600, fast_lm_name=fast_lm["src"][1].split(",")[0])
    nums["finezip"] = {int(re.search(r"([\d,]+)-token", p["src"][1])[1].replace(",", "")): (p["y"], p["zip"] / 3600, p["unzip"] / 3600)
                       for p in overview if p["src"][0] == "finezip"}  # by chunk length (tokens)
    def lh(kind, label_end):  # a Loghub point: (ratio, zip + unzip hours)
        q = next(p for p in LOGHUB_PTS if p["src"][0] == kind and p["src"][1].endswith(label_end))
        return q["y"], (q["zip"] + q["unzip"]) / 3600
    pq = next(p for p in overview if p["src"] == ("classical", "paq8px -8"))
    nums.update(paq_ratio=pq["y"], paq_h=(pq["zip"] + pq["unzip"]) / 3600, ilogs_h=nums["round_trip_min"] / 60)
    v1 = [p for p in overview if p["src"][0] in ("v197sgb", "v197lgb")]  # every ilogs-v1 point (both models, all segment lengths)
    pq_t = pq["zip"] + pq["unzip"]
    nums.update(gain_lo=100 * (min(p["y"] for p in v1) / pq["y"] - 1), gain_hi=100 * (max(p["y"] for p in v1) / pq["y"] - 1),
                speed_lo=pq_t / max(p["zip"] + p["unzip"] for p in v1), speed_hi=pq_t / min(p["zip"] + p["unzip"] for p in v1))  # abstract: against paq8px -8
    lg = next(p for p in overview if p["src"][0] == "v197lgb" and p["src"][1].endswith(" 8K"))  # as long_logs / long_wiki
    beat = min((p for p in overview if p["src"][0] in __import__("long_bench_table").NEURAL_KINDS + ("yan",) and p["y"] > pq["y"]), key=lambda p: p["zip"] + p["unzip"])
    nums.update(beat_paq_h=(beat["zip"] + beat["unzip"]) / 3600, beat_paq_name=CARDS.get(card_key(beat), (beat["src"][1],))[0])  # the fastest LM baseline above paq8px -8
    nums.update(long_x=(lg["zip"] + lg["unzip"]) / 3600 / nums["ilogs_h"])
    at10 = lambda kinds: min(p["zip"] + p["unzip"] for p in overview if p["src"][0] in kinds and p["y"] >= 10)  # noqa: E731 cheapest point at >= 10x
    nums.update(yan10_x=at10(("yan",)) / at10(("v197sgb", "v197lgb")))  # Sec. 2: to reach 10x, ilogs over Yan et al. (the fastest baseline that does)  # the long-window model's time over the main model's
    nums["lh"] = dict(ilogs=lh("v197sgb", " 8K"), long=lh("v197lgb", " 32K"), paq=lh("classical", "paq8px -8"), cmix=lh("cmix", ""),
                      llz=lh("llamazip", "Qwen3.5-35B-A3B"), denum=lh("logtools", "Denum"), logshrink=lh("logtools", "LogShrink"),
                      zstd=lh("classical", "zstd -19 --long"))
    nums["gptzipb"] = {p["src"][1].split(", ")[-1]: (p["y"], p["zip"] / 3600, p["unzip"] / 3600) for p in overview if p["src"][0] == "gptzipb"}  # baselines named in the text
    a21 = ablation_chart21(overview) if PORTED else None  # the final release's ablations once measured; v19.7's until then
    ablate, factors = a21[:2] if a21 else ablation_chart(overview)
    graphics = dict(hero=f'<div class="benchmark-hero">{hero}</div>', ablation=ablation, toggle=toggle, flow=FIG2, ablate=ablate)
    nums.update({f'{k}_{m}': v for k, f in factors.items() for m, v in zip(('ratio', 'zip', 'unzip'), f)})
    tables = {}
    if a21:
        rows, J0, F, R0 = a21[2]
        tables["ablate21"] = lambda cap: ablation_table21(cap, rows, J0, R0)
        nums.update(abl21=F, abl_slots=F["basemodel"]["slots"])
    return nums, graphics, tables


GPU_HOUR = 3.0         # $ per H100-hour: typical on-demand rate at specialist clouds, late 2026 (about $2 to $4)
STORAGE_GB_MONTH = 0.023  # $ per GB-month: Amazon S3 Standard


def analysis(overview, ratio, zip_s, unzip_s, small_times):
    """Numbers for Sec. 2's discussion of Fig. 2's views and of cost: per-dataset ratios, Mac times, 10 MB overhead, storage
    against GPU cost (GPU_HOUR, STORAGE_GB_MONTH)."""
    import long_bench_table as bench
    pt = {p["src"]: p for p in overview}
    find = lambda kind, end: next(p for (k, l), p in pt.items() if k == kind and l.endswith(end))  # noqa: E731
    ilogs, long_, v05 = find("v197sgb", " 8K"), find("v197lgb", " 8K"), find("gpu", "8,192 seg.")
    zstd, gz = pt["classical", "zstd -19 --long"], pt["gptzip", "gptzip, Qwen3-0.6B-Base"]
    mac = {p["src"]: p for p in bench.fig1_mac(overview)[0]}
    mi, mp = mac.get(ilogs["src"], {}), mac.get(("classical", "paq8px -8"), {})  # the classical paq8px setting (no LSTM)
    year = 12 * STORAGE_GB_MONTH
    zip_cost, unzip_cost = zip_s / 3600 * GPU_HOUR, unzip_s / 3600 * GPU_HOUR
    save_raw, save_zstd = year * (1 - 1 / ratio), year * (1 / zstd["y"] - 1 / ratio)
    w = lambda p, part: p["parts"][part][0]  # noqa: E731
    return dict(
        gpu_hour=GPU_HOUR, storage_gb_month=STORAGE_GB_MONTH,
        ilogs_logs=w(ilogs, "pairlogs"), ilogs_wiki=w(ilogs, "enwik8"), zstd_logs=w(zstd, "pairlogs"), zstd_wiki=w(zstd, "enwik8"),
        gptzip_logs=w(gz, "pairlogs"), gptzip_wiki=w(gz, "enwik8"), v05_wiki=w(v05, "enwik8"),
        long_logs=w(long_, "pairlogs"), long_wiki=w(long_, "enwik8"), long_total=duration(long_["zip"] + long_["unzip"]),
        zstd_zip=duration(zstd["zip"]), zstd_ratio=zstd["y"], zstd_mb=1000 / zstd["y"], ilogs_mb=1000 / ratio,
        mac_zip=duration(mi["zip"]) if mi.get("zip") else "pending", mac_unzip=duration(mi["unzip"]) if mi.get("unzip") else "pending",
        mac_clause=f" & {duration(mi['unzip'])} on a laptop" if mi.get("unzip") else "",  # no laptop time until the release has Mac runs
        mac_ilogs_note="" if mi.get("unzip") else "; its timed Mac runs are still in progress, so its line is not shown yet",
        mac_slower=(mi["unzip"] / unzip_s) if mi.get("unzip") else float("nan"),
        mac_paq_zip=duration(mp["zip"]) if mp.get("zip") else "pending",
        mb10_total=sum(small_times), mb10_fixed=sum(small_times) - (zip_s + unzip_s) / 100,
        zip_cost=zip_cost, unzip_cost=unzip_cost, raw_year=year, ilogs_year=year / ratio, zstd_year=year / zstd["y"],
        payback_raw=zip_cost / save_raw, payback_zstd=zip_cost / save_zstd, save_zstd=save_zstd)


def number_blocks(text):
    """Number figures and tables in order of appearance: Fig. 1, 2, ... in the main text; Fig. A1, A2, ... (appendix style) inside
    collapsed ::: details blocks; tables likewise. Rewrites each caption's leading **Fig. N.** / **Table N.** (adding it when
    missing) and the text of every link to the block's id, e.g. [Fig. 7](#fig-2) -> [Fig. 2](#fig-2)."""
    depth, count, label, word = 0, {}, {}, {"figure": "Fig.", "table": "Table"}
    for line in text.splitlines():
        if m := re.match(r"^:::\s*(figure|table)\s+(\S+)", line):
            key = (m[1], depth > 0)
            count[key] = count.get(key, 0) + 1
            label[m[2]] = (word[m[1]], ("A" if depth else "") + str(count[key]))
            depth += 1  # its closing ::: comes next
        elif re.match(r"^:::\s*details", line):
            depth += 1
        elif line.strip() == ":::":
            depth -= 1
    out, lines, i = [], text.splitlines(), 0
    while i < len(lines):
        out.append(lines[i])
        if m := re.match(r"^:::\s*(figure|table)\s+(\S+)", lines[i]):  # the caption's first line
            w, n = label[m[2]]
            i += 1
            while i < len(lines) and not lines[i].strip():
                out.append(lines[i])
                i += 1
            cap = re.sub(r"^\*\*(Fig\.|Table)\s*[A-Z]?\d+\.\*\*\s*", "", lines[i])
            out.append(f"**{w} {n}.** {cap}")
        i += 1
    text = "\n".join(out)
    for ident, (w, n) in label.items():
        text = re.sub(r"\[(?:Figs?\.|Tables?)\s*[A-Z]?\d+\]\(#" + re.escape(ident) + r"\)", f"[{w} {n}](#{ident})", text)
        text = re.sub(r"\b(Figs?\.|Tables?)(\s+)\[[A-Z]?\d+\]\(#" + re.escape(ident) + r"\)", lambda m: f"{m[1]}{m[2]}[{n}](#{ident})", text)  # Fig. [1](#id): only the number is linked
    return text


def highlight_bibtex(src):
    """BibTeX source to HTML spans (classes bt-*, coloured by BIB_CSS): entry type, cite key, field names, braced values
    (URLs underlined in their value colour), punctuation dimmed."""
    out = []
    for line in src.splitlines(keepends=True):
        m = re.match(r"(\s*)(@\w+)(\s*\{)(.*)$", line, re.S)
        if m:  # "@software{" (the key may follow on the same line)
            out.append(f'{E(m[1])}<span class="bt-type">{E(m[2])}</span><span class="bt-p">{E(m[3])}</span>')
            line = m[4]
            if not line.strip():
                out.append(E(line)); continue
        m = re.match(r"(\s*)(\w+)(\s*=\s*)(\{.*\}|\".*\"|\S+?)(\s*,?\s*)$", line, re.S)
        if m:  # "title = {...},"
            v = m[4]
            inner = E(v[1:-1]) if v[:1] in "{\"" else E(v)
            if re.match(r"https?://", v[1:-1] if v[:1] in "{\"" else v):
                inner = f'<span class="bt-url">{inner}</span>'
            val = (f'<span class="bt-p">{E(v[0])}</span><span class="bt-val">{inner}</span><span class="bt-p">{E(v[-1])}</span>'
                   if v[:1] in "{\"" else f'<span class="bt-val">{inner}</span>')
            out.append(f'{E(m[1])}<span class="bt-field">{E(m[2])}</span><span class="bt-p">{E(m[3])}</span>{val}<span class="bt-p">{E(m[5])}</span>')
            continue
        m = re.match(r"(\s*)([^\s,{}=]+)(\s*,\s*)$", line, re.S)
        if m:  # the cite key on its own line
            out.append(f'{E(m[1])}<span class="bt-key">{E(m[2])}</span><span class="bt-p">{E(m[3])}</span>')
            continue
        out.append(re.sub(r"([{}])", r'<span class="bt-p">\1</span>', E(line)))
    return "".join(out)


def highlight_code(code, lang, attrs):
    """markdown-it's fence highlighter: BibTeX gets highlight_bibtex; other languages stay plain (escaped by markdown-it)."""
    if lang.lower() in ("bibtex", "bib"):
        return f'<pre class="bib"><code class="language-bibtex">{highlight_bibtex(code)}</code></pre>\n'
    return ""


BIB_CSS = """pre.bib{background:#f6f8fa;color:#24292f;border-left:3px solid #1c7ed6;tab-size:4;font-size:.82rem;line-height:1.6}
pre.bib .bt-type{color:#cf222e;font-weight:600} pre.bib .bt-key{color:#8250df;font-weight:600} pre.bib .bt-field{color:#0550ae}
pre.bib .bt-val{color:#0a3069} pre.bib .bt-url{color:#0a3069;text-decoration:underline;text-decoration-color:#0a306966}
pre.bib .bt-p{color:#6e7781}"""


def inline_math(tex):
    """A small inline TeX subset as HTML (no math library on the page): x^{..} / x^d superscripts, x_{..} / x_d subscripts,
    \\times and \\cdot. Raised text uses sup.m / sub.m (MATH_CSS), which do not change the line's height."""
    t = E(tex).replace("\\times", "×").replace("\\cdot", "·")
    t = re.sub(r"\^\{([^}]*)\}|\^(\w)", lambda m: f'<sup class="m">{m[1] or m[2]}</sup>', t)
    t = re.sub(r"_\{([^}]*)\}|_(\w)", lambda m: f'<sub class="m">{m[1] or m[2]}</sub>', t)
    return f'<span class="math">{t}</span>'


MATH_CSS = """span.math{white-space:nowrap} sup.m,sub.m{font-size:.72em;line-height:0;position:relative;vertical-align:baseline}
sup.m{top:-.5em} sub.m{top:.25em}"""


def render_markdown(text, nums, graphics, tables):
    """The post's markdown (SRC) to HTML: {{expr[:spec]}} numbers, ::: details / figure / table blocks, {#id} headings.
    Returns the title, the abstract (text before the first ##) and the body."""
    from markdown_it import MarkdownIt
    md = MarkdownIt("commonmark", {"html": True, "highlight": highlight_code}).enable("table")
    text = re.sub(r"<!--.*?-->\s*", "", text, count=1, flags=re.S)  # the editing notes at the top
    text = re.sub(r"(?<![\\\w])\$(?=\S)([^$\n]+?)(?<=\S)\$", lambda m: inline_math(m[1]), text)  # $2^{14}$: inline math as HTML

    def number(m):
        expr, spec = m[1].strip(), m[2] or ""
        v = eval(expr, {"__builtins__": {}}, nums)  # the markdown is our own file
        return E(format(v, spec)) if isinstance(v, (int, float)) or spec else E(str(v))
    text = re.sub(r"\{\{(.+?)(?::([^{}:]*))?\}\}", number, text)
    text = number_blocks(text)
    # footnotes: "[^name]" in the text, "[^name]: text" (continuation lines indented) anywhere; numbered by first use, listed at the end
    fdefs = {m[1]: " ".join(x.strip() for x in m[2].splitlines()) for m in re.finditer(r"^\[\^([\w-]+)\]:[ \t]*(.*(?:\n[ \t]{2,}\S.*)*)", text, re.M)}
    text = re.sub(r"^\[\^([\w-]+)\]:[ \t]*.*(?:\n[ \t]{2,}\S.*)*\n?", "", text, flags=re.M)
    forder = []

    def fmark(m):
        assert m[1] in fdefs, f"footnote [^{m[1]}] has no definition"
        if m[1] not in forder:
            forder.append(m[1])
        k = forder.index(m[1]) + 1
        return f'<sup class="fn" id="fnref-{m[1]}"><a href="#fn-{m[1]}" aria-label="Note {k}">{k}</a></sup>'
    text = re.sub(r"\[\^([\w-]+)\](?!:)", fmark, text)
    text = number_blocks(text)
    refs = "\n\n" + "\n".join(l for l in text.splitlines() if re.match(r"^\[[^\]]+\]:\s", l))  # link definitions, for inline renders

    env = {}
    md.parse(refs, env)  # collect the [name]: url definitions

    def inline(s):
        return md.renderInline(s, env)

    out, stack, lines, i = [], [], text.splitlines(), 0
    while i < len(lines):
        line = lines[i]
        m = re.match(r"^:::\s*(figure|table)\s+(\S+)\s+(\S+)\s*$", line)
        if m:  # collect the caption up to the closing :::
            kind, ident, name = m.groups()
            j = i + 1
            while lines[j].strip() != ":::":
                j += 1
            paras = [p.strip() for p in re.split(r"\n\s*\n", "\n".join(lines[i + 1:j])) if p.strip()]
            head = inline(paras[0])
            def subp(p):  # "{view k1 k2} text": shown only while one of those Fig. 2 views is selected
                m = re.match(r"^\{view ([\w ]+)\}\s*", p)
                if not m:
                    return f'<div class="sub">{inline(p)}</div>'
                return f'<div class="sub vsub {" ".join("vsub-" + k for k in m[1].split())}">{inline(p[m.end():])}</div>'
            sub = "".join(subp(p) for p in paras[1:])
            if kind == "figure":
                html_ = f'<figure id="{ident}">\n{graphics[name]}\n<figcaption>{head}{sub}</figcaption>\n</figure>'
            elif name == "md":  # a markdown table: the first paragraph is the caption, the rest the table
                block = re.split(r"\n\s*\n", "\n".join(lines[i + 1:j]).strip(), maxsplit=1)
                tbl = md.render(block[1] if len(block) > 1 else "")
                assert "<table>" in tbl, f"no markdown table in {ident}"
                html_ = '<div class="wide">' + tbl.replace("<table>", f'<table id="{ident}"><caption>{head}</caption>', 1) + "</div>"
            else:
                html_ = tables[name](head + sub)
                assert f'id="{ident}"' in html_, (ident, name)
            out += ["", html_, ""]
            i = j + 1
            continue
        m = re.match(r"^:::\s*details(\.fail)?\s+(.+)$", line)
        if m:
            cls = "more fail" if m[1] else "more"
            out += ["", f'<details class="{cls}"><summary>{inline(m[2])}</summary>', ""]
            stack.append("details")
        elif line.strip() == ":::":
            assert stack, f"unmatched ::: at line {i + 1}"
            stack.pop()
            out += ["", "</details>", ""]
        elif m := re.match(r"^(#{2,4})\s+(.+?)\s*\{#([\w-]+)\}\s*$", line):
            n = len(m[1])
            out += ["", f'<h{n} id="{m[3]}">{inline(m[2])}</h{n}>', ""]
        else:
            out.append(line)
        i += 1
    assert not stack, "a ::: details block is not closed"
    body = md.render("\n".join(out))
    title_m = re.search(r"<h1>(.*?)</h1>\s*", body, re.S)
    title = title_m[1]
    body = body[title_m.end():]
    k = body.index("<h2")
    abstract, body = body[:k], body[k:]
    abstract = abstract.replace("<p>", '<p class="box">', 1)
    if forder:
        items = "".join(f'<li id="fn-{n}">{inline(fdefs[n])} <a class="fn-back" href="#fnref-{n}" aria-label="Back to the text">&#8617;</a></li>' for n in forder)
        notes = f'<section class="footnotes" aria-label="Footnotes"><h2 id="footnotes">Footnotes</h2><ol>{items}</ol></section>'
        k = body.find('<h2 id="cite">')  # notes before the citation, which stays last
        body = body[:k] + notes + body[k:] if k >= 0 else body + notes
    return title, abstract, body


def contents(body):
    items = "".join(f'<li><a href="#{i}">{t}</a></li>' for i, t in re.findall(r'<h2 id="([\w-]+)">(.*?)</h2>', body)
                    if i not in ("footnotes", "cite"))  # numbered sections only
    return f'<nav class="contents" aria-label="Table of contents"><strong>Contents</strong><ol>{items}</ol></nav>'


def side_contents(body):
    """The floating table of contents left of the article (wide screens): sections & their numbered subsections, the one in view
    highlighted (SIDE_TOC_JS); narrow screens keep the inline contents under the abstract."""
    items = []
    for tag, i, t in re.findall(r'<(h[23]) id="([\w-]+)">(.*?)</h[23]>', body):
        if tag == "h2" and i not in ("footnotes", "cite"):
            items.append(f'<li><a href="#{i}">{t}</a></li>')
        elif tag == "h3" and re.fullmatch(r"sec-\d+-\d+", i):
            items.append(f'<li class="sub"><a href="#{i}">{t}</a></li>')
    return f'<nav class="side-toc" aria-label="Table of contents"><div class="side-toc-title">Contents</div><ol>{"".join(items)}</ol></nav>'


SIDE_TOC_CSS = """
table.abl {margin:1rem auto; font-size:.82rem; width:auto}
table.abl .cr {background:rgba(28,126,214,.05)} table.abl tr.ref .cr {background:rgba(28,126,214,.09)}
table.abl .t0 {border-left:1px solid var(--border)}
table.abl tr.cg th {text-align:center; padding-bottom:0; border-bottom:0; font-weight:600}
table.abl tr.cg th span {display:block; border-bottom:1px solid currentColor; padding-bottom:.15rem; margin:0 .2rem}
table.abl tr.cg th[rowspan] {vertical-align:bottom; text-align:left}
table.abl .dd {font-size:.9em} table.abl .dd.pos {color:#1c7ed6} table.abl .dd.neg {color:#e03131}
table.abl caption {caption-side:top; text-align:left; font-size:.85rem; padding-bottom:.5rem; color:var(--text-2)}
table.abl th, table.abl td {padding:.25rem .6rem; text-align:right; white-space:nowrap}
table.abl th:first-child, table.abl td:first-child, table.abl th:nth-child(2), table.abl td:nth-child(2) {text-align:left}
table.abl tr.ref td {color:var(--text-2); font-style:italic}
table.abl td.note {text-align:left; color:var(--text-2); white-space:normal}
table.abl td.grp {font-weight:600}
table.abl tr.gstart td {border-top:1px solid var(--border, #ddd)}
/* wide screens: a left column (authors, affiliation, date; then the Code button & contents, sticky while scrolling), as on
   the published post; narrow screens keep the byline & contents in the abstract */
.side-col {display:none}
.side-toc {font-size:.82rem; line-height:1.35; margin-top:1.4rem}
@media (min-width:1000px) {
  body {max-width:1400px; padding-inline:1.5rem}
  .layout {display:grid; grid-template-columns:minmax(190px, 1fr) minmax(0, 82ch) minmax(0, 1fr); column-gap:clamp(24px, 3vw, 44px)}
  .layout > article {max-width:none; margin:0; min-width:0}
  .side-col {display:block; padding-top:1.2rem}
  .side-sticky {position:sticky; top:1.5rem; max-height:calc(100vh - 3rem); overflow-y:auto; padding-right:.5rem}
  .abstract .byline, .abstract .cta-row {display:none}
}
.side-col .side-byline {display:flex; flex-direction:column; align-items:flex-start; gap:.35rem; font-size:.9rem; color:var(--text-2)}
.side-col .side-byline .authors {color:#182e3b; font-weight:600} .side-col .side-byline .authors a {color:inherit}
.side-col .affil {display:inline-flex; align-items:center; gap:4px; color:#182e3b; text-decoration:none; line-height:1}
.side-col .affil svg {height:17px; width:auto}
.side-col .affil .affil-name {font-family:Lato, sans-serif; font-weight:700; font-size:15px; letter-spacing:-0.01em}
.side-col .affil .leaf {color:#00a35c}
.side-sticky .gh {margin-top:1rem; padding:.35rem .75rem; font-size:.82rem; gap:.45rem; white-space:nowrap}
.side-sticky .gh svg {width:15px; height:15px} .side-sticky .gh .repo {font-size:.74rem; padding-left:.45rem}
.side-toc-title {font-weight:700; color:#182e3b; text-transform:uppercase; letter-spacing:.06em; font-size:.72rem; margin:0 0 .5rem .8rem}
.side-toc ol {list-style:none; margin:0; padding:0; border-left:2px solid #dbe4e8}
.side-toc li {margin:0}
.side-toc a {display:block; padding:.28rem .4rem .28rem .8rem; margin-left:-2px; border-left:2px solid transparent; color:var(--text-2);
  text-decoration:none; transition:color .15s, border-color .15s}
.side-toc li.sub a {padding-left:1.6rem; font-size:.95em}
.side-toc a:hover {color:#1864ab}
.side-toc a.active {color:#1864ab; border-left-color:#1864ab; font-weight:600}
"""

SIDE_TOC_JS = """<script>(function(){
const nav=document.querySelector('.side-toc'); if(!nav) return;
const links=[...nav.querySelectorAll('a')], heads=links.map(a=>document.getElementById(a.getAttribute('href').slice(1)));
const wide=matchMedia('(min-width:1000px)');
function place(){document.documentElement.classList.toggle('toc-side',wide.matches);}
function mark(){let k=-1; const y=innerHeight*0.3; heads.forEach((h,i)=>{if(h&&h.getBoundingClientRect().top<y) k=i;});
  if(innerHeight+scrollY>=document.documentElement.scrollHeight-2) k=heads.length-1;
  links.forEach((a,i)=>a.classList.toggle('active',i===k));}
addEventListener('resize',()=>{place();mark();}); addEventListener('scroll',mark,{passive:true}); place(); mark();
})();</script>"""


POST_URL = "https://blog.voyageai.com/2026/12/15/way-faster-lossless-compression-with-llms/"  # where the post is published (user, 2026-12-15)
PAGES_URL = "https://voyage-ai.github.io/ilogs/research/compress/"  # this build's GitHub Pages copy, which serves the card image


def social_tags(title, abstract):
    """Link-preview tags (X, LinkedIn, Slack): the title, the summary box's text as the description & the card image that
    ilogs_research.og_card renders from the header box (media/og_card.png, 1200 x 630)."""
    import html as _h
    m = re.search(r'<p class="?box"?[^>]*>(.*?)</p>', abstract, re.S)
    text = re.sub(r"\s+", " ", _h.unescape(re.sub(r"<[^>]+>", "", m.group(1) if m else ""))).strip()
    desc = text if len(text) <= 200 else text[:200].rsplit(" ", 1)[0].rstrip(",;:") + "..."
    t, d, img = _h.escape(title, quote=True), _h.escape(desc, quote=True), PAGES_URL + "media/og_card.png"
    return (f'<meta name="description" content="{d}">\n'
            f'<meta property="og:type" content="article"><meta property="og:url" content="{POST_URL}">\n'
            f'<meta property="og:title" content="{t}"><meta property="og:description" content="{d}">\n'
            f'<meta property="og:image" content="{img}"><meta property="og:image:width" content="1200"><meta property="og:image:height" content="630">\n'
            f'<meta property="og:image:alt" content="{t}: summary & Fig. 1, compression ratio against zip + unzip time for 1 GB">\n'
            f'<meta name="twitter:card" content="summary_large_image"><meta name="twitter:title" content="{t}">\n'
            f'<meta name="twitter:description" content="{d}"><meta name="twitter:image" content="{img}">')


def page(series=None, segment_k=8):
    nums, graphics, tables = values(series, segment_k)
    title, abstract, body = render_markdown(SRC.read_text(encoding="utf-8"), nums, graphics, tables)
    plain = re.sub(r"<[^>]+>", "", title)
    side_b = byline(side=True)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{plain}</title>
{social_tags(plain, abstract)}
<link rel="stylesheet" href="reports/theme.css">
{FONT}
<style>
{CSS}{FONT_CSS}{CARD_CSS}{BIB_CSS}{MATH_CSS}{SIDE_TOC_CSS}
</style></head><body>
{__import__("ilogs_research.nav", fromlist=["bar"]).bar("compress", "../..")}
<div class="layout">
<aside class="side-col">{side_b[0]}<div class="side-sticky">{side_b[1]}{side_contents(body)}</div></aside>
<article>
<!-- Generated by ilogs_research/report_00.py from reports/00_index.md: edit the markdown, not this file. -->
<header class="abstract" aria-label="Abstract">
<h1>{title}</h1>
{byline()}
{abstract}
<div class="cta-row">{contents(body)}</div>
</header>
{body}
</article>
<div></div></div>
{SIDE_TOC_JS}
{CARD_JS % json.dumps({k: v for k, v in CARDS.items() if k != "gpu"})}
{REVEAL}
{nums["fig1_anim"]}
</body></html>
"""


def green(h):
    """The posts' shared colors: green, orange, link blue (ilogs_research/palette.py)."""
    from ilogs_research.palette import finish
    return finish(h)


def watch(args):
    """Rebuild whenever the markdown (or this script's inputs) change."""
    import time
    from datetime import datetime
    from zoneinfo import ZoneInfo
    now = lambda: datetime.now(ZoneInfo("America/New_York")).strftime("%H:%M:%S ET")
    last = None
    while True:
        m = SRC.stat().st_mtime
        if m != last:
            last = m
            try:
                OUT.write_text(green(page(args.series, args.segment_k)), encoding="utf-8")
                print(now(), "rebuilt", OUT.name, flush=True)
            except Exception as e:  # keep watching after a typo
                print(now(), "error:", repr(e), flush=True)
        time.sleep(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", help="Benchmark series key to feature. Defaults to the release highlighted in the benchmark overview.")
    parser.add_argument("--segment-k", type=int, default=8, help="Featured segment length in units of 1,024 events (default: 8).")
    parser.add_argument("--watch", action="store_true", help="Rebuild whenever reports/00_index.md is saved.")
    args = parser.parse_args()
    if args.watch:
        return watch(args)
    OUT.write_text(green(page(args.series, args.segment_k)), encoding="utf-8")
    subprocess.run([sys.executable, str(ROOT / "reports" / "make_index.py")], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
