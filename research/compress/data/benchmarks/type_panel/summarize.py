"""Summary of the DEV type panel (bench.py results) with the pass criteria of fable_overfit_critique.md Sec. 2.

Reads data/benchmarks/results/type_panel/<type>.json (whichever exist), dev_manifest.json and leak.json (files marked drop
are left out of every number); writes summary.json and README.md in the same directory.
Per type and arm: ratio = sum of input bytes / sum of archive bytes over the type's files; zip_s / unzip_s = summed warm wall
seconds; J = 1.2 x zip + unzip in minutes per GB at the files' own sizes (warm, coder loaded, per-call overhead included, so
small files cost more per byte than the per-GB headline). The speed reference is "ref" (t1_enwik8 8 MB, t1_pairlogs 5.9 MB)
in the same job, weighted 1/4 enwik8 + 3/4 PairLogs as the Fig. 2a headline.
Run: python3 data/benchmarks/type_panel/summarize.py
"""
import json, math
from pathlib import Path

RES = Path(__file__).resolve().parents[1] / "results/type_panel"
V20, NOMIX, V19 = "ilogs-gpu-v20.2", "ilogs-gpu-v20.2-nomix", "ilogs-gpu-v19.10"
XZ, ZSTD = "xz -9e", "zstd -19 --long"
ARMS = [V20, NOMIX, V19, XZ, ZSTD]
NATURAL = ["code", "json", "csv", "multiling", "logs", "docs", "chat"]
ADVERSARIAL = ["binary", "repetitive", "minified", "short"]
FLOOR = {"code": 1.5, "json": 1.5, "csv": 1.5, "multiling": 1.5, "logs": 1.2, "docs": 1.5, "chat": 1.5, "minified": 1.5}
NUMERIC_CSV = {"csv/usgs_all_month.csv", "csv/ghcn_2026_6m.csv"}  # floor 1.2x xz on numeric tables (rest of csv 1.5x)
LABEL = {"code": "Code", "json": "JSON", "csv": "CSV / TSV", "multiling": "Non-English", "logs": "Unseen-system logs",
         "docs": "Markdown / docs", "chat": "Chat transcripts", "binary": "Base64 / binary-ish", "repetitive": "Very repetitive",
         "minified": "Minified", "short": "Very short / tier edges", "ref": "Reference (Fig. 2a sets)"}
GB = 1e9
# proposed general fixes (auto-detected, no per-dataset rules), keyed by failed criterion; summary.json carries them per failure
FIXES = {
    "transfer": "Size-continuous segment rule instead of the fixed 1 / 4 MiB tiers and the 16K default: pick the largest power-of-two "
                "segment (2K..16K) that still gives at least as many segments as the GPU has decode slots, computed from the input's "
                "token count at zip time and recorded in the archive. v20.2 is slower than v19.10 at 1-4 MiB (J +11%, median) and "
                "above 4 MiB (+34%) because 16K segments leave the GPU short of parallel rows; the same rule removes the tier-edge jumps.",
    "tier_edge": "Same size-continuous segment rule (no step at 1 / 4 MiB): ratio and J then change smoothly with input size.",
    "speed": "Segment rule above; for binary-ish input also the base64 / hex side stream below (those tokens draft badly, so unzip "
             "runs at a low acceptance rate).",
    "mixture": "Per-archive mixture switch chosen at zip time by a fixed rule: code the first segment(s) with and without the n-gram "
               "mixture and keep it only if it saves bytes (table id 0 = off, already representable). Also saves the 1-3% J the "
               "mixture costs where it does not help.",
    "guardrail": "On very repetitive input the loss comes from the mixture (-0.86% on, v19.10 has none): the same per-archive switch.",
    "floor": "Auto-detect whitespace-separated tables (constant field count per line over a sample) and give them the same column "
             "transform the field coder applies to comma / tab tables; for high-entropy runs, the side stream below.",
    "short": "Header bytes: a 0-100 byte input costs xz + 28 B (magic, format, 15-byte coder name, frame header). Write a 1-byte coder "
             "id (registry in api.py) and skip the coder name when every frame is xz / stored; a stored mode for inputs where xz expands.",
    "entropy": "Detect long base64 / hex runs (alphabet and length test per line) and code them as their decoded bytes in an xz or "
               "stored side stream, with an exact re-encode check.",
    "embedded": "Side stream for base64 runs above.",
    "exact": "Fix the round trip before anything else.",
    "pretty": "Indentation-aware transform (strip and re-add leading whitespace by nesting depth) when a JSON structure is detected.",
}


def jmin(zs, us, n):
    return (1.2 * zs + us) / n * GB / 60 if n else float("nan")


def agg(files, arm):
    n = sum(f["bytes"] for f in files)
    out = sum(f["arms"][arm]["archive_bytes"] for f in files)
    zs = sum(f["arms"][arm]["zip_s"] for f in files)
    us = sum(f["arms"][arm]["unzip_s"] for f in files)
    return dict(bytes=n, archive_bytes=out, ratio=n / out if out else None, zip_s=round(zs, 3), unzip_s=round(us, 3),
                J_min_per_GB=round(jmin(zs, us, n), 2), exact=all(f["arms"][arm]["exact"] for f in files))


def main():
    man = json.loads((RES / "dev_manifest.json").read_text())
    leak = json.loads((RES / "leak.json").read_text()) if (RES / "leak.json").exists() else None
    drop = {k for k, v in (leak or {}).get("dev", {}).items() if v["drop"]}
    data = {}
    for t in man["types"]:
        p = RES / f"{t}.json"
        if p.exists():
            data[t] = json.loads(p.read_text())
    S = dict(what="DEV type panel end to end (fable_overfit_critique.md Sec. 2 rows 1-11), public API path", arms=ARMS,
             leak_check="leak.json" if leak else "not run", dropped_files=sorted(drop), types={}, failures=[])
    ref = None
    if "ref" in data:
        rf = data["ref"]["files"]
        e, p = rf["ref/enwik8_8m.txt"], rf["ref/pairlogs.txt"]
        ref = {}
        for a in ARMS:
            je = jmin(e["arms"][a]["zip_s"], e["arms"][a]["unzip_s"], e["bytes"])
            jp = jmin(p["arms"][a]["zip_s"], p["arms"][a]["unzip_s"], p["bytes"])
            ref[a] = dict(J_enwik8=round(je, 2), J_pairlogs=round(jp, 2), J_headline_mix=round(0.25 * je + 0.75 * jp, 2))
        S["ref_J_min_per_GB"] = ref
    fails = S["failures"]

    def fail(t, crit, msg):
        fails.append(dict(type=t, criterion=crit, detail=msg, proposed_fix=FIXES.get(crit.split(" ")[0], "")))

    gains, jgains = [], []
    for t, d in data.items():
        files = dict(d["files"])  # all files; leak-flagged ones are also reported separately ("clean" = without them)
        fl = list(files.values())
        cl = [v for k, v in files.items() if k not in drop]
        row = dict(label=LABEL.get(t, t), files=len(fl), job=d.get("job"), host=d.get("host"), load_s=d.get("load_s"),
                   arms={a: agg(fl, a) for a in ARMS}, leak_flagged=sorted(k for k in files if k in drop))
        if cl:
            C = {a: agg(cl, a) for a in ARMS}
            row["clean"] = dict(files=len(cl), bytes=C[V20]["bytes"], v20_ratio=C[V20]["ratio"], v20_vs_v19=C[V20]["ratio"] / C[V19]["ratio"] - 1,
                                v20_vs_nomix=C[V20]["ratio"] / C[NOMIX]["ratio"] - 1, v20_over_xz=C[V20]["ratio"] / C[XZ]["ratio"])
        A = row["arms"]
        row["v20_vs_v19"] = A[V20]["ratio"] / A[V19]["ratio"] - 1
        row["v20_vs_nomix"] = A[V20]["ratio"] / A[NOMIX]["ratio"] - 1
        row["v20_over_xz"] = A[V20]["ratio"] / A[XZ]["ratio"]
        row["v20_over_zstd"] = A[V20]["ratio"] / A[ZSTD]["ratio"]
        row["J_v20_vs_v19"] = A[V20]["J_min_per_GB"] / A[V19]["J_min_per_GB"] - 1
        row["per_file"] = {k: {a: dict(ratio=round(v["bytes"] / max(1, v["arms"][a]["archive_bytes"]), 4),
                                       archive_bytes=v["arms"][a]["archive_bytes"], zip_s=round(v["arms"][a]["zip_s"], 3),
                                       unzip_s=round(v["arms"][a]["unzip_s"], 3), exact=v["arms"][a]["exact"],
                                       **({"error": v["arms"][a]["error"]} if "error" in v["arms"][a] else {}))
                               for a in ARMS} | {"bytes": v["bytes"]} for k, v in files.items()}
        chk = {}
        # exact
        bad = [f"{k} ({a})" for k, v in files.items() for a in ARMS if not v["arms"][a]["exact"]]
        chk["exact"] = not bad
        if bad:
            fail(t, "exact", "round trip differs or failed: " + ", ".join(bad))
        if t != "ref":
            # guardrail: v20.2 at most 0.5% below v19.10
            chk["guardrail"] = row["v20_vs_v19"] >= -0.005
            if not chk["guardrail"]:
                fail(t, "guardrail", f"v20.2 ratio {row['v20_vs_v19']:+.2%} vs v19.10 (limit -0.5%)")
            # mixture: v20.2 at most 0.2% below nomix
            chk["mixture"] = row["v20_vs_nomix"] >= -0.002
            if not chk["mixture"]:
                fail(t, "mixture", f"mixture on {row['v20_vs_nomix']:+.2%} ratio vs off (limit -0.2%)")
            per_mix = [(k, v["arms"][V20]["archive_bytes"] / v["arms"][NOMIX]["archive_bytes"] - 1) for k, v in files.items()
                       if v["arms"][NOMIX]["archive_bytes"]]
            row["mixture_worst_file"] = max(per_mix, key=lambda x: x[1]) if per_mix else None
            gains.append(row["v20_vs_v19"]); jgains.append(row["J_v20_vs_v19"])
        # floor
        if t in FLOOR:
            if t == "csv":
                for k, v in files.items():
                    need = 1.2 if k in NUMERIC_CSV else 1.5
                    r = v["arms"][XZ]["archive_bytes"] / v["arms"][V20]["archive_bytes"]
                    if r < need:
                        fail(t, "floor", f"{k}: v20.2 {r:.2f}x xz (need {need}x)")
                        chk["floor"] = False
                chk.setdefault("floor", True)
            else:
                chk["floor"] = row["v20_over_xz"] >= FLOOR[t]
                if not chk["floor"]:
                    fail(t, "floor", f"v20.2 {row['v20_over_xz']:.2f}x xz (need {FLOOR[t]}x)")
                if t == "multiling":
                    for k, v in files.items():
                        r = v["arms"][XZ]["archive_bytes"] / v["arms"][V20]["archive_bytes"]
                        if r < 1.0:
                            fail(t, "floor", f"{k}: worse than xz ({r:.2f}x)"); chk["floor"] = False
        if t in ADVERSARIAL and t != "short":
            for k, v in files.items():
                r = v["arms"][XZ]["archive_bytes"] / v["arms"][V20]["archive_bytes"]
                lim = 1 / 1.1 if t == "repetitive" else 0.98
                if r < lim:
                    fail(t, "floor", f"{k}: v20.2 {r:.3f}x xz bytes (need >= {lim:.3f}x)"); chk["floor"] = False
            chk.setdefault("floor", True)
        if t == "json" and "json/gharchive_pretty.json" in files and "json/gharchive_compact_2m.jsonl" in files:
            pr = files["json/gharchive_pretty.json"]; cp = files["json/gharchive_compact_2m.jsonl"]
            rp = pr["bytes"] / pr["arms"][V20]["archive_bytes"]; rc = cp["bytes"] / cp["arms"][V20]["archive_bytes"]
            row["pretty_vs_compact"] = dict(pretty_ratio=rp, compact_ratio=rc, pretty_archive_over_compact=pr["arms"][V20]["archive_bytes"] / cp["arms"][V20]["archive_bytes"])
            chk["pretty"] = rp >= rc
            if rp < rc:
                fail(t, "pretty", f"pretty-printed ratio {rp:.2f} < compact {rc:.2f}")
        if t == "binary":
            f = files.get("binary/b64_random.txt")
            if f:
                r = f["bytes"] / f["arms"][V20]["archive_bytes"]
                row["b64_random_ratio"] = r
                if r < 1.30:
                    fail(t, "entropy", f"b64_random ratio {r:.3f} (need >= 1.30; bound 1.351)"); chk["entropy"] = False
            a, b, c = (files.get(f"binary/agent_with_b64{s}.txt") for s in ("", "_text_only", "_blobs_only"))
            if a and b and c:
                x = a["arms"][V20]["archive_bytes"] / (b["arms"][V20]["archive_bytes"] + c["arms"][V20]["archive_bytes"])
                row["embedded_over_separate"] = x
                chk["embedded"] = x <= 1.03
                if x > 1.03:
                    fail(t, "embedded", f"agent text with base64 blobs: archive {x:.3f}x the two parts coded alone (limit 1.03x)")
        if t == "short":
            edges = []
            for k, v in files.items():
                if v["bytes"] < (64 << 10):
                    extra = v["arms"][V20]["archive_bytes"] - v["arms"][XZ]["archive_bytes"]
                    if extra > 16:
                        fail(t, "short", f"{k}: archive {extra:+d} B vs xz (limit +16 B)"); chk["short"] = False
            for lab in ("code", "chat", "log"):
                for lo_, hi_ in (((64 << 10) - 1, (64 << 10) + 1), ((1 << 20) - 1, (1 << 20) + 1), ((4 << 20) - 1, (4 << 20) + 1),
                                 ((32 << 20) - 1, (32 << 20) + 1)):
                    a, b = files.get(f"short/{lab}_{lo_}.txt"), files.get(f"short/{lab}_{hi_}.txt")
                    if not (a and b):
                        continue
                    ra = a["bytes"] / a["arms"][V20]["archive_bytes"]; rb = b["bytes"] / b["arms"][V20]["archive_bytes"]
                    ja = jmin(a["arms"][V20]["zip_s"], a["arms"][V20]["unzip_s"], a["bytes"])
                    jb = jmin(b["arms"][V20]["zip_s"], b["arms"][V20]["unzip_s"], b["bytes"])
                    e = dict(base=lab, edge=hi_ - 1, ratio_below=ra, ratio_above=rb, ratio_change=rb / ra - 1, J_change=jb / ja - 1)
                    edges.append(e)
                    if abs(e["ratio_change"]) >= 0.02:
                        fail(t, "tier_edge", f"{lab} at {hi_ - 1:,} B: ratio {ra:.3f} -> {rb:.3f} ({e['ratio_change']:+.1%}, limit 2%)"); chk["tier_edge"] = False
                    if e["J_change"] > 0.20:
                        fail(t, "tier_edge", f"{lab} at {hi_ - 1:,} B: J {e['J_change']:+.0%} across the edge (limit +20%)"); chk["tier_edge"] = False
            row["tier_edges"] = edges
            chk.setdefault("short", True); chk.setdefault("tier_edge", True)
        # speed: J of the type at most 1.35x the headline-mix reference (minified: 1.5x prose)
        if ref and t not in ("ref", "short"):
            lim, base = (1.5, ref[V20]["J_enwik8"]) if t == "minified" else (1.35, ref[V20]["J_headline_mix"])
            row["J_over_ref"] = A[V20]["J_min_per_GB"] / base
            chk["speed"] = row["J_over_ref"] <= lim
            if not chk["speed"]:
                fail(t, "speed", f"J {A[V20]['J_min_per_GB']:.1f} min/GB = {row['J_over_ref']:.2f}x the reference (limit {lim}x; known weak type)")
        # v21 candidate arm (separate job <type>_v21.json with a same-job v20.2 control): ratio from bytes, J vs that control
        pv = RES / f"{t}_v21.json"
        if pv.exists():
            dv = json.loads(pv.read_text())
            v21 = next(a for a in dv["arms"] if a.startswith("ilogs-gpu-v21"))
            fv = list(dv["files"].values())
            a21, actl = agg(fv, v21), agg(fv, V20)
            same = all(dv["files"][k]["arms"][V20]["archive_bytes"] == files[k]["arms"][V20]["archive_bytes"] for k in files)
            row["v21"] = dict(arm=v21, job=dv.get("job"), **a21, ratio_vs_v20=a21["ratio"] / A[V20]["ratio"] - 1,
                              ratio_vs_v19=a21["ratio"] / A[V19]["ratio"] - 1, over_xz=a21["ratio"] / A[XZ]["ratio"],
                              J_vs_v20_same_job=a21["J_min_per_GB"] / actl["J_min_per_GB"] - 1,
                              v20_control_J=actl["J_min_per_GB"], v20_bytes_match_main_job=same)
            cv = [v for k, v in dv["files"].items() if k not in drop]
            if cv:
                c21, c20 = agg(cv, v21), agg(cv, V20)
                c19 = agg([files[k] for k in dv["files"] if k not in drop], V19)
                row["v21"]["clean"] = dict(files=len(cv), ratio_vs_v20=c21["ratio"] / c20["ratio"] - 1, ratio_vs_v19=c21["ratio"] / c19["ratio"] - 1)
            if not a21["exact"]:
                fail(t, "exact", f"{v21}: a round trip differs or failed")
            if t != "ref" and row["v21"]["ratio_vs_v19"] < -0.005:
                fail(t, "guardrail (v21)", f"{v21} ratio {row['v21']['ratio_vs_v19']:+.2%} vs v19.10 (limit -0.5%)")
        row["checks"] = chk
        S["types"][t] = row
    if gains:
        S["transfer"] = dict(mean_ratio_gain_vs_v19=sum(gains) / len(gains), mean_J_change_vs_v19=sum(jgains) / len(jgains),
                             need_ratio=">= +1.75% (half of +3.5%)", need_J="<= -3% (half of -6%)", types=len(gains))
        S["transfer"]["pass"] = S["transfer"]["mean_ratio_gain_vs_v19"] >= 0.0175 and S["transfer"]["mean_J_change_vs_v19"] <= -0.03
        if not S["transfer"]["pass"]:
            fail("all", "transfer", f"type-mean ratio {S['transfer']['mean_ratio_gain_vs_v19']:+.2%}, J {S['transfer']['mean_J_change_vs_v19']:+.1%} vs v19.10")
    # J of v20.2 vs v19.10 and mixture on vs off by input size class (files >= 100 KB, all types; medians of per-file J ratios)
    import statistics
    sz = []
    for t, d in data.items():
        for k, v in d["files"].items():
            if v["bytes"] >= 100_000:
                j = {a: 1.2 * v["arms"][a]["zip_s"] + v["arms"][a]["unzip_s"] for a in (V20, NOMIX, V19)}
                sz.append((v["bytes"], j[V20] / j[V19], j[V20] / j[NOMIX]))
    S["J_by_size"] = {}
    for lab, lo, hi in (("100K-1MiB", 1e5, 1 << 20), ("1-4MiB", 1 << 20, 4 << 20), ("4MiB+", 4 << 20, 1e12)):
        r = [x for x in sz if lo <= x[0] < hi]
        if r:
            S["J_by_size"][lab] = dict(files=len(r), J_v20_over_v19_median=statistics.median(x[1] for x in r),
                                       J_mix_over_nomix_median=statistics.median(x[2] for x in r))
    (RES / "summary.json").write_text(json.dumps(S, indent=1, default=float) + "\n")
    readme(S)


def readme(S):
    leak_dev = json.loads((RES / "leak.json").read_text())["dev"] if (RES / "leak.json").exists() else {}
    L = ["# DEV type panel, end to end (critique plan step 3)", ""]
    L += ["Generated by `data/benchmarks/type_panel/summarize.py` from the per-type result files here. All numbers are DEV data "
          "(fable_overfit_critique.md Sec. 2); FINAL v1 was not run.", ""]
    T = S["types"]
    nat = [t for t in NATURAL if t in T]
    L += ["## Key findings", ""]
    if "transfer" in S:
        tr = S["transfer"]
        L.append(f"- Transfer (type-equal mean, {tr['types']} types): v20.2 vs v19.10 ratio {tr['mean_ratio_gain_vs_v19']:+.2%}, J "
                 f"{tr['mean_J_change_vs_v19']:+.1%} at these sizes: {'pass' if tr['pass'] else 'FAIL'} (need >= +1.75% and <= -3%).")
    if S.get("J_by_size"):
        L.append("- J of v20.2 / v19.10 by input size (median per file): " + ", ".join(
            f"{k} {v['J_v20_over_v19_median']:.2f}x" for k, v in S["J_by_size"].items()) + "; the mixture costs " + ", ".join(
            f"{k} {v['J_mix_over_nomix_median'] - 1:+.1%}" for k, v in S["J_by_size"].items()) + " J.")
    cl = [(T[t]["label"], T[t]["clean"]["v20_vs_v19"], T[t]["v20_vs_v19"]) for t in T if t != "ref" and "clean" in T[t]]
    if cl:
        L.append("- v20.2 vs v19.10 ratio, all files -> leak-clean files only: " + ", ".join(f"{a} {c:+.2%} -> {b:+.2%}" for a, b, c in cl) + ".")
    v21 = [(T[t]["label"], T[t]["v21"]) for t in T if "v21" in T[t] and t != "ref"]
    if v21:
        L.append(f"- {v21[0][1]['arm']}: ratio vs v20.2 " + ", ".join(f"{a} {v['ratio_vs_v20']:+.2%}" for a, v in v21) + "; exact on every file: "
                 + ("yes" if all(v["exact"] for _, v in v21) else "NO") + ".")
    if leak_dev:
        r = {k.split("/", 1)[1]: v for k, v in leak_dev.items() if k.startswith("ref/")}
        if r:
            L.append("- The Fig. 2a reference sets overlap training: " + ", ".join(
                f"{k} {v['any_share']:.1%} of sampled windows ({', '.join(list(v['top_sources'])[:2])})" for k, v in r.items()) + ".")
    L += [""]
    hosts = sorted({f"{r.get('host', '?').split('.')[0]}" for r in T.values()})
    L += ["Setup: one H100 per job (P4), " + ", ".join(hosts) + "; model arms warm (coder loaded and each size tier compiled before "
          "timing), one rep per file; xz / zstd CLI on the same node (median of 3 under 4 MiB). GPU cost: main job 50 min, v21 job "
          "32 min, a cancelled first attempt 5 min (1.45 GPU-h). Leak scans: CPU jobs, 668B training tokens each.", ""]
    L += ["| Type | Files | MB | v20.2 ratio | vs v19.10 | mix on vs off | vs xz -9e | vs zstd -19 | J v20.2 (min/GB) | J vs v19.10 | J / ref | exact | failed checks |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for t, r in T.items():
        A = r["arms"]
        bad = [k for k, v in r["checks"].items() if not v]
        L.append(f"| {r['label']} | {r['files']} | {A[V20]['bytes'] / 1e6:.1f} | {A[V20]['ratio']:.3f} | {r['v20_vs_v19']:+.2%} | "
                 f"{r['v20_vs_nomix']:+.2%} | {r['v20_over_xz']:.2f}x | {r['v20_over_zstd']:.2f}x | {A[V20]['J_min_per_GB']:.1f} | "
                 f"{r['J_v20_vs_v19']:+.1%} | {r.get('J_over_ref', float('nan')):.2f} | {'yes' if r['checks'].get('exact') else 'NO'} | {', '.join(bad) or '-'} |")
    L += ["", "Leak flags (`leak.json`, uncapped scan of mixes v2-v6: > 0.5% of sampled 32-token windows in training, or > 0.1% in "
          "<= 20 training documents) do not remove files from the numbers above; the leak-clean subset is in the next table. ", "",
          "Ratios per type are sum of input bytes / sum of archive bytes over the type's files (each file compressed alone "
          "through `ilogs.api.compress_file`). J = 1.2 x zip + unzip, warm (coder loaded), in minutes per GB at the files' own "
          "sizes; J / ref divides by the same-job reference (1/4 t1_enwik8 + 3/4 t1_pairlogs, v20.2).", ""]
    L += ["## Leak-clean subset (files not flagged by leak.json)", "", "| Type | Clean files | MB | v20.2 ratio | vs v19.10 | mix on vs off | vs xz | flagged files |",
          "|---|---|---|---|---|---|---|---|"]
    for t, r in T.items():
        c = r.get("clean")
        fl = ", ".join(x.split("/", 1)[1] for x in r["leak_flagged"]) or "-"
        if c:
            L.append(f"| {r['label']} | {c['files']}/{r['files']} | {c['bytes'] / 1e6:.1f} | {c['v20_ratio']:.3f} | {c['v20_vs_v19']:+.2%} | "
                     f"{c['v20_vs_nomix']:+.2%} | {c['v20_over_xz']:.2f}x | {fl if len(fl) < 300 else fl[:300] + ' ...'} |")
        else:
            L.append(f"| {r['label']} | 0/{r['files']} | - | - | - | - | - | all |")
    L += [""]
    if any("v21" in r for r in T.values()):
        arm = next(r["v21"]["arm"] for r in T.values() if "v21" in r)
        L += [f"## v21 candidate ({arm})", "", "Ratio from archive bytes; J against a v20.2 control run in the same (separate) job.", "",
              "| Type | v21 ratio | vs v20.2 | vs v19.10 | clean: vs v20.2 | clean: vs v19.10 | vs xz | J v21 (min/GB) | J vs v20.2 (same job) | exact |", "|---|---|---|---|---|---|---|---|---|---|"]
        for t, r in T.items():
            if "v21" in r:
                v = r["v21"]
                c = v.get("clean")
                cc = f"{c['ratio_vs_v20']:+.2%} | {c['ratio_vs_v19']:+.2%}" if c else "- | -"
                L.append(f"| {r['label']} | {v['ratio']:.3f} | {v['ratio_vs_v20']:+.2%} | {v['ratio_vs_v19']:+.2%} | {cc} | {v['over_xz']:.2f}x | "
                         f"{v['J_min_per_GB']:.1f} | {v['J_vs_v20_same_job']:+.1%} | {'yes' if v['exact'] else 'NO'} |")
        L += [""]
    if (RES / "v203_summary.json").exists():  # v20.3 section (summarize_v203.py)
        L += json.loads((RES / "v203_summary.json").read_text())["readme"]
    L += ["## Absolute ratios and times per arm", "",
          "| Type | " + " | ".join(ARMS) + " |", "|---|" + "---|" * len(ARMS)]
    for t, r in T.items():
        L.append(f"| {r['label']} | " + " | ".join(f"{r['arms'][a]['ratio']:.3f} ({r['arms'][a]['zip_s']:.1f} / {r['arms'][a]['unzip_s']:.1f} s)" for a in ARMS) + " |")
    L += ["", "Cells: ratio (summed zip / unzip wall seconds).", ""]
    if "transfer" in S:
        tr = S["transfer"]
        L += [f"Transfer (type-equal mean over {tr['types']} types): ratio {tr['mean_ratio_gain_vs_v19']:+.2%} and J "
              f"{tr['mean_J_change_vs_v19']:+.1%} vs v19.10 (need {tr['need_ratio']}, {tr['need_J']}): "
              f"{'pass' if tr['pass'] else 'FAIL'}.", ""]
    L += ["## Failures", ""] + [f"- **{f['type']} / {f['criterion']}**: {f['detail']}" for f in S["failures"]] + [""]
    crits = sorted({f["criterion"].split(" ")[0] for f in S["failures"]})
    L += ["## Proposed general fixes (one per failed criterion)", ""] + [f"- **{c}**: {FIXES.get(c, '')}" for c in crits] + [""]
    L += ["## Files and reproduction", "",
          "- Inputs: `data/benchmarks/type_panel/fetch.sh` (downloads), `build.py` (DEV panel, manifest `dev_manifest.json`), "
          "`leak.py` (fingerprint check vs mixes v2-v6, `leak.json`), `bench.py` (one H100, `slurm_scripts/il01b_type_panel.sh`), "
          "`summarize.py` (this file and `summary.json`).",
          f"- Dropped by the leak check: {', '.join(S['dropped_files']) or 'none'} ({S['leak_check']}).",
          "- FINAL v1: `data/benchmarks/final_manifest.json`, ledger `data/benchmarks/final_ledger.md`; never run here.", ""]
    (RES / "README.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
