"""Old vs new numbers of the baseline audit (data/benchmarks/results/baseline_audit.md): one markdown row per baseline, part and
tweak, read from the result files (ratio = geometric mean over inputs unless noted; zip / unzip in hours per GB; exact = byte-exact
round trip of every input). Rows whose files are missing are skipped. Prints the table; baseline_audit.md embeds it between the
<!-- table:start --> / <!-- table:end --> markers (--write).
Run: .venv/bin/python data/benchmarks/baseline_audit_table.py [--write]"""
import json, math, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "data/benchmarks/results"


def std(p):
    g = json.loads(p.read_text())
    if g.get("done") is False and not p.name.endswith(("_cpu100k.json",)):
        raise KeyError("not done")
    return g.get("ratio_gm"), g.get("zip_s_per_GB"), g.get("unzip_s_per_GB"), g.get("roundtrip")


def gz(name, part):
    def f(p):
        v = json.loads(p.read_text())["parts"][part]
        return v["ratio"], v["zip_s_per_GB"], v["unzip_s_per_GB"], v["roundtrip"]
    return f


def vllm(p):
    r = json.loads(p.read_text()); b = r["batch"]; nb = sum(x["bytes"] for x in r["files"].values())
    gm = math.exp(sum(math.log(x["ratio"]) for x in r["files"].values()) / len(r["files"]))
    return gm, r["load_s"] + b["zip_s"] / nb * 1e9, r["load_s"] + b["unzip_s"] / nb * 1e9, b["roundtrip"]


# (baseline, part, tweak, old file, new file, reader)
ROWS = []
for m, c, B in (("gpt2", 1024, 128), ("SmolLM2-135M", 8192, 32), ("Qwen3-0.6B-Base", 8192, 16)):
    for part in ("enwik8", "pairlogs"):
        ROWS.append((f"gptzip {m}", part, f"own batch API, {B} chunks", f"gptzip_estimate/{m}_{c}.json", f"gptzip_estimate/{m}_{c}_batch{B}.json", gz(m, part)))
for part, n in (("enwik8", 4), ("pairlogs", 3)):
    ROWS.append(("tufazip", part, f"{n} processes on the GPU", f"tufazip/{part}.json", f"tufazip/{part}_procs{n}.json", std))
    ROWS.append(("Nacrith", part, f"{n} processes on the GPU", f"nacrith/{part}.json", f"nacrith/{part}_procs{n}.json", std))
for part in ("enwik8", "pairlogs"):
    for c in (128, 512, 2048):
        ROWS.append(("FineZip", part, f"c{c}: one shared adapter per GB", f"finezip/{part}_c{c}_none.json", f"finezip/{part}_c{c}_shared.json", std))
for part, n in (("enwik8", 4), ("pairlogs", 3), ("loghub", 7)):
    ROWS.append(("TRACE", part, f"{n} processes, batch 512", f"trace/{part}.json", f"trace/{part}_procs{n}.json", std))
    ROWS.append(("TRACE", part, f"{n} processes, batch 128", f"trace/{part}.json", f"trace/{part}_b128_procs{n}.json", std))
for part, mn in (("enwik8", ""), ("pairlogs", "_min")):
    for s in (2048, 4096, 8192):
        ROWS.append(("ilogs-gpu-v1", part, f"seg {s}: gpu_memory_utilization 0.9", f"vllm_long_1m/{part}__seg{s}{mn}__Qwen3-0.6B-Base@fp8.json",
                     f"vllm_long_1m_tweak/{part}__seg{s}{mn}_gm09__Qwen3-0.6B-Base@fp8.json", vllm))
EXTRA = R / "baseline_audit_rows.json"  # rows added by other audit scripts: [baseline, part, tweak, old, new] with the std schema
if EXTRA.exists():
    ROWS += [tuple(r) + (std,) for r in json.loads(EXTRA.read_text())]


def h(s):
    return "-" if s is None else f"{s / 3600:,.1f}" if s >= 360 else f"{s / 3600:.2f}"


def cell(v):
    r, z, u, ok = v
    return f"{r:.2f}" if r else "-", h(z), h(u), {True: "yes", False: "no", None: "n/a"}[ok]


lines = ["| Baseline | Part | Tweak | Ratio old | Ratio new | Zip h/GB old | Zip h/GB new | Unzip h/GB old | Unzip h/GB new | Exact old | Exact new |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
for b, part, tw, old, new, rd in ROWS:
    try:
        n = cell(rd(R / new))
    except (FileNotFoundError, KeyError):
        continue
    try:
        o = cell(rd(R / old))
    except (FileNotFoundError, KeyError):
        o = ("-",) * 4
    lines.append(f"| {b} | {part} | {tw} | {o[0]} | {n[0]} | {o[1]} | {n[1]} | {o[2]} | {n[2]} | {o[3]} | {n[3]} |")
table = "\n".join(lines)
print(table)
if "--write" in sys.argv:
    md = R / "baseline_audit.md"
    s = md.read_text()
    a, b = s.index("<!-- table:start -->"), s.index("<!-- table:end -->")
    md.write_text(s[:a] + "<!-- table:start -->\n" + table + "\n" + s[b:])
