"""DEV type panel of the long-window release candidate: fin_bench.py's multi-model run (fin_v7l.json; arms
ilogs-gpu-v21-cand-long-window = control, ilogs-gpu-v21-cand-v7l) -> fin_v7l_summary.json and a markdown table on stdout.

Same per-type numbers and DEV bar as the short-window candidate's check (fin_summarize.py panel() on fin_v7s.json): per type,
ratio = type bytes / type archive bytes, J = 1.2 x zip + unzip (warm, min/GB, each arm's times the mean of its two reps, per file
order control, cand, cand, control); bar over the 11 DEV types (Fig. 2a reference sets shown, not in the bar): type-mean ratio
>= +0.5%, no type ratio < -0.2%, type-mean J <= +3%, no type J > +10%, all exact, deterministic. Name-neutral check: the
candidate's coder name is 8 bytes shorter than the control's, so 8 bytes are charged to it on every file.
Run: .venv/bin/python data/benchmarks/type_panel/fin_summarize_v7l.py
"""
import json
from pathlib import Path

RES = Path(__file__).absolute().parents[3] / "data/benchmarks/results/type_panel"
TYPES = ["code", "json", "csv", "multiling", "logs", "docs", "chat", "binary", "repetitive", "minified", "short"]
NAMES = {"code": "Code", "json": "JSON", "csv": "CSV / TSV", "multiling": "Non-English", "logs": "Unseen-system logs",
         "docs": "Markdown / docs", "chat": "Chat transcripts", "binary": "Base64 / binary-ish", "repetitive": "Very repetitive",
         "minified": "Minified", "short": "Very short / tier edges", "ref": "Reference (Fig. 2a sets)"}
PAD = 8


def mean(x):
    return sum(x) / len(x)


def panel(d, pad=0):
    C, a = d["arms"][0], d["arms"][1]
    S = dict(control=C, arm=a, jobs=sorted({r["job"] for r in d["files"].values() if r.get("job")}), types={})
    for typ in TYPES + ["ref"]:
        fs = [r for r in d["files"].values() if r["type"] == typ]
        if not fs:
            continue
        T = {}
        for arm in (C, a):
            nb = sum(r["bytes"] for r in fs); ab = sum(r["arms"][arm]["archive_bytes"] + (pad if arm == a else 0) for r in fs)
            zs = sum(mean(r["arms"][arm]["zip_s"]) for r in fs); us = sum(mean(r["arms"][arm]["unzip_s"]) for r in fs)
            T[arm] = dict(ratio=nb / ab, J=(1.2 * zs + us) / nb * 1e9 / 60, zip=zs, unzip=us, MB=nb / 1e6)
        S["types"][typ] = dict(files=len(fs), control=T[C], cand=T[a], ratio_d=T[a]["ratio"] / T[C]["ratio"] - 1, J_d=T[a]["J"] / T[C]["J"] - 1,
                               zip_d=T[a]["zip"] / T[C]["zip"] - 1, unzip_d=T[a]["unzip"] / T[C]["unzip"] - 1,
                               exact=all(all(r["arms"][x]["exact"]) for r in fs for x in (C, a)),
                               deterministic=all(r["arms"][x]["deterministic"] for r in fs for x in (C, a)))
    done = [t for t in TYPES if t in S["types"]]
    rd = {t: S["types"][t]["ratio_d"] for t in done}; jd = {t: S["types"][t]["J_d"] for t in done}
    g = S["gate"] = dict(types=len(done), type_mean_ratio_d=mean(list(rd.values())), type_mean_J_d=mean(list(jd.values())),
                         worst_type_ratio_d=min(rd.values()), worst_type_J_d=max(jd.values()),
                         all_exact=all(S["types"][t]["exact"] for t in S["types"]), all_deterministic=all(S["types"][t]["deterministic"] for t in S["types"]))
    g["bar"] = {"type-mean ratio >= +0.5%": g["type_mean_ratio_d"] >= 0.005, "no type ratio < -0.2%": g["worst_type_ratio_d"] >= -0.002,
                "type-mean J <= +3%": g["type_mean_J_d"] <= 0.03, "no type J > +10%": g["worst_type_J_d"] <= 0.10,
                "all exact": g["all_exact"], "deterministic": g["all_deterministic"]}
    g["bar_pass"] = all(g["bar"].values())
    return S


def main():
    d = json.loads((RES / "fin_v7l.json").read_text())
    S = panel(d)
    P = panel(d, pad=PAD)["gate"]
    S["pad_check"] = dict(pad=PAD, type_mean_ratio_d=P["type_mean_ratio_d"], worst_type_ratio_d=P["worst_type_ratio_d"])
    S["files"] = len(d["files"]); S["file_select"] = d.get("runs", [{}])[-1].get("files") if d.get("runs") else None
    (RES / "fin_v7l_summary.json").write_text(json.dumps(S, indent=1) + "\n")
    g = S["gate"]
    L = [f"DEV type panel, **{S['arm']}** vs {S['control']} in one job ({S['files']} files; per file the order control, cand, cand, "
         f"control): type-mean ratio {g['type_mean_ratio_d']:+.2%}, type-mean J {g['type_mean_J_d']:+.1%}, worst type ratio "
         f"{g['worst_type_ratio_d']:+.2%}, worst type J {g['worst_type_J_d']:+.1%}.", "",
         "| Type | files | MB | control ratio | cand ratio (vs control) | control J (min/GB) | zip | unzip | J |", "|---|---|---|---|---|---|---|---|---|"]
    for t, v in S["types"].items():
        L.append(f"| {NAMES[t]} | {v['files']} | {v['control']['MB']:.1f} | {v['control']['ratio']:.3f} | {v['cand']['ratio']:.3f} ({v['ratio_d']:+.2%}) | "
                 f"{v['control']['J']:.1f} | {v['zip_d']:+.1%} | {v['unzip_d']:+.1%} | {v['J_d']:+.1%} |")
    L += ["", "DEV bar (as for the short-window candidate): " + "; ".join(f"{k}: {'pass' if v else 'FAIL'}" for k, v in g["bar"].items())
          + f". Overall: {'PASS' if g['bar_pass'] else 'FAIL'}.",
          f"Name-neutral check (candidate charged {PAD} bytes per file): type-mean ratio {P['type_mean_ratio_d']:+.2%}, worst type {P['worst_type_ratio_d']:+.2%}."]
    print("\n".join(L))


if __name__ == "__main__":
    main()
