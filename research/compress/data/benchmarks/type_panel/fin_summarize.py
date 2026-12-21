"""Summary of the last-round lever arms (fin_bench.py results fin_*.json) -> fin_summary.json and the README section text.

Per lever arm X against the same-job control C (ilogs-gpu-v21-cand-w53b-v203), per file: ratio change and J change, J = 1.2 x zip
+ unzip (warm, minutes per GB), each arm's times the mean of its two reps (order A..Z then Z..A). Per type (sweep files only cover
the files a lever can change): the type's other files have the same archive under X and C by construction (the rule does not fire,
checked on the CPU), so they enter both arms with the control's archive and the order-averaged times of the two v203w53b panel runs
(v203w53b_<type>.json, v203w53br_<type>.json). Gate: type-mean J (11 DEV types) lower, no type ratio below -0.2%, all exact and
deterministic.
"""
import json
import sys
from pathlib import Path

RES = Path(__file__).absolute().parents[3] / "data/benchmarks/results/type_panel"
C = "ilogs-gpu-v21-cand-w53b-v203"
TYPES = ["code", "json", "csv", "multiling", "logs", "docs", "chat", "binary", "repetitive", "minified", "short"]
NAMES = {"code": "Code", "json": "JSON", "csv": "CSV / TSV", "multiling": "Non-English", "logs": "Unseen-system logs",
         "docs": "Markdown / docs", "chat": "Chat transcripts", "binary": "Base64 / binary-ish", "repetitive": "Very repetitive",
         "minified": "Minified", "short": "Very short / tier edges", "ref": "Reference (Fig. 2a sets)"}


def mean(x):
    return sum(x) / len(x)


def jmin(zs, us, nb):
    return (1.2 * zs + us) / max(nb, 1) * 1e9 / 60


def panel_base(typ):
    """file -> (bytes, control archive bytes, zip_s, unzip_s): order-averaged over the two v203w53b panel runs"""
    a = json.loads((RES / f"v203w53b_{typ}.json").read_text())
    b = json.loads((RES / f"v203w53br_{typ}.json").read_text())
    out = {}
    for f, v in a["files"].items():
        ra, rb = v["arms"][C], b["files"][f]["arms"][C]
        out[f] = (v["bytes"], ra["archive_bytes"], mean([ra["zip_s"], rb["zip_s"]]), mean([ra["unzip_s"], rb["unzip_s"]]))
    return out


def lever(fn):
    d = json.loads((RES / fn).read_text())
    arms = d["arms"]
    assert arms[0] == C
    S = dict(file=fn, arms=arms[1:], jobs=sorted({r["job"] for r in d["runs"]}), files={}, types={}, gate={})
    for f, r in d["files"].items():
        c = r["arms"][C]
        row = dict(type=r["type"], bytes=r["bytes"], control=dict(ratio=r["bytes"] / max(1, c["archive_bytes"]),
                   J=jmin(mean(c["zip_s"]), mean(c["unzip_s"]), r["bytes"]), archive_bytes=c["archive_bytes"]))
        for a in arms[1:]:
            x = r["arms"][a]
            row[a] = dict(ratio_d=c["archive_bytes"] / max(1, x["archive_bytes"]) - 1,
                          zip_d=mean(x["zip_s"]) / mean(c["zip_s"]) - 1, unzip_d=mean(x["unzip_s"]) / mean(c["unzip_s"]) - 1,
                          J_d=(1.2 * mean(x["zip_s"]) + mean(x["unzip_s"])) / (1.2 * mean(c["zip_s"]) + mean(c["unzip_s"])) - 1,
                          same_frames=x["frames_sha"] == c["frames_sha"], exact=all(x["exact"]) and all(c["exact"]),
                          deterministic=x["deterministic"] and c["deterministic"], archive_bytes=x["archive_bytes"])
        S["files"][f] = row
    for typ in TYPES:
        base = panel_base(typ)
        meas = {f: r for f, r in d["files"].items() if r["type"] == typ}
        T = {}
        for a in arms:
            nb = ab = zs = us = 0
            for f, (b, arc, z, u) in base.items():
                nb += b
                if f in meas:
                    x = meas[f]["arms"][a]
                    ab += x["archive_bytes"]; zs += mean(x["zip_s"]); us += mean(x["unzip_s"])
                else:
                    ab += arc; zs += z; us += u
            T[a] = dict(ratio=nb / ab, J=jmin(zs, us, nb), zip=zs, unzip=us)
        S["types"][typ] = dict(measured=len(meas), files=len(base), control=T[C],
                               **{a: dict(ratio_d=T[a]["ratio"] / T[C]["ratio"] - 1, J_d=T[a]["J"] / T[C]["J"] - 1,
                                          zip_d=T[a]["zip"] / T[C]["zip"] - 1, unzip_d=T[a]["unzip"] / T[C]["unzip"] - 1) for a in arms[1:]})
        # control archive equals the earlier panel's (determinism across jobs)
        S["types"][typ]["control_same_as_panel"] = all(meas[f]["arms"][C]["archive_bytes"] == base[f][1] for f in meas)
    for a in arms[1:]:
        rd = {t: S["types"][t][a]["ratio_d"] for t in TYPES}
        jd = {t: S["types"][t][a]["J_d"] for t in TYPES}
        ok_x = all(r[a]["exact"] and r[a]["deterministic"] for r in S["files"].values())
        g = dict(type_mean_ratio_d=mean(list(rd.values())), type_mean_J_d=mean(list(jd.values())), worst_type_ratio_d=min(rd.values()),
                 worst_type=min(rd, key=rd.get), exact_deterministic=ok_x)
        g["pass"] = g["type_mean_J_d"] < 0 and g["worst_type_ratio_d"] >= -0.002 and ok_x
        S["gate"][a] = g
    return S


def panel(fn="fin_panel.json", pad=0):
    """the full DEV panel: final-eng vs the control in one job, every file, both orders per file (fin_v7s.json: the release
    candidate ilogs-gpu-v21-cand-v7s vs ilogs-gpu-v21-cand-final-eng-xz). pad: bytes added to every arm archive (name-neutral
    check: v7s's coder name is 9 bytes shorter than final-eng-xz's, so pad=9 charges it on every file, model frame or not)"""
    global C
    d = json.loads((RES / fn).read_text())
    C = d["arms"][0]
    a = d["arms"][1]
    S = dict(file=fn, arm=a, control=C, jobs=sorted({r["job"] for r in d["files"].values()}), types={}, files_changed=[], gate={})
    for typ in TYPES + ["ref"]:
        fs = {f: r for f, r in d["files"].items() if r["type"] == typ}
        if not fs:
            continue
        T = {}
        for arm in (C, a):
            nb = sum(r["bytes"] for r in fs.values()); ab = sum(r["arms"][arm]["archive_bytes"] + (pad if arm == a else 0) for r in fs.values())
            zs = sum(mean(r["arms"][arm]["zip_s"]) for r in fs.values()); us = sum(mean(r["arms"][arm]["unzip_s"]) for r in fs.values())
            T[arm] = dict(ratio=nb / ab, J=jmin(zs, us, nb), zip=zs, unzip=us)
        same = sum(r["arms"][a]["frames_sha"] == r["arms"][C]["frames_sha"] for r in fs.values())
        S["types"][typ] = dict(files=len(fs), same_frames=same, control=T[C], arm=T[a], ratio_d=T[a]["ratio"] / T[C]["ratio"] - 1,
                               J_d=T[a]["J"] / T[C]["J"] - 1, zip_d=T[a]["zip"] / T[C]["zip"] - 1, unzip_d=T[a]["unzip"] / T[C]["unzip"] - 1,
                               exact=all(all(r["arms"][x]["exact"]) for r in fs.values() for x in (C, a)),
                               deterministic=all(r["arms"][x]["deterministic"] for r in fs.values() for x in (C, a)))
        S["files_changed"] += [f for f, r in fs.items() if r["arms"][a]["frames_sha"] != r["arms"][C]["frames_sha"]]
    done = [t for t in TYPES if t in S["types"]]  # (a panel still running: the types done so far)
    S["types_done"] = len(done)
    rd = {t: S["types"][t]["ratio_d"] for t in done}; jd = {t: S["types"][t]["J_d"] for t in done}
    S["gate"] = dict(type_mean_ratio_d=mean(list(rd.values())), type_mean_J_d=mean(list(jd.values())), worst_type_ratio_d=min(rd.values()),
                     worst_type_J_d=max(jd.values()), all_exact=all(S["types"][t]["exact"] for t in S["types"]),
                     all_deterministic=all(S["types"][t]["deterministic"] for t in S["types"]))
    g = S["gate"]  # the DEV bar used for w53b-v203 (type_panel/README.md, FINAL bar line), applied to a model swap (not to lever panels)
    g["bar"] = {} if fn == "fin_panel.json" else {"type-mean ratio >= +0.5%": g["type_mean_ratio_d"] >= 0.005, "no type ratio < -0.2%": g["worst_type_ratio_d"] >= -0.002,
                "type-mean J <= +3%": g["type_mean_J_d"] <= 0.03, "no type J > +10%": g["worst_type_J_d"] <= 0.10,
                "all exact": g["all_exact"], "deterministic": g["all_deterministic"]}
    g["bar_pass"] = all(g["bar"].values()) if g["bar"] else None
    if not g["bar"]:
        del g["bar"], g["bar_pass"]
    C = "ilogs-gpu-v21-cand-w53b-v203"
    return S


def md_panel(S):
    g = S["gate"]
    L = [f"Full DEV panel, **{S['arm']}** vs {S.get('control', 'ilogs-gpu-v21-cand-w53b-v203')} in one job (jobs {', '.join(S['jobs'])}; {S['file']}; per file "
         f"the order control, arm, arm, control; each arm's times the mean of its two reps): type-mean ratio {pct(g['type_mean_ratio_d'])}, "
         f"type-mean J {pct(g['type_mean_J_d'], 1)}, worst type ratio {pct(g['worst_type_ratio_d'])}, worst type J {pct(g['worst_type_J_d'], 1)}; "
         f"all exact: {'yes' if g['all_exact'] else 'NO'}; both zips of every arm the same archive: {'yes' if g['all_deterministic'] else 'NO'}. "
         f"Files whose archive (past the coder name) differs: {', '.join(S['files_changed']) or 'none'}.", "",
         "| Type | files | same archive | control ratio | ratio | control J (min/GB) | zip | unzip | J |", "|---|---|---|---|---|---|---|---|---|"]
    for t, v in S["types"].items():
        L.append(f"| {NAMES[t]} | {v['files']} | {v['same_frames']}/{v['files']} | {v['control']['ratio']:.3f} | {pct(v['ratio_d'])} | "
                 f"{v['control']['J']:.1f} | {pct(v['zip_d'], 1)} | {pct(v['unzip_d'], 1)} | {pct(v['J_d'], 1)} |")
    if "bar" in g:
        L += ["", "DEV bar (as for w53b-v203): " + "; ".join(f"{k}: {'pass' if v else 'FAIL'}" for k, v in g["bar"].items())
              + f". Overall: {'PASS' if g['bar_pass'] else 'FAIL'}."]
        if S.get("pad_check"):
            p = S["pad_check"]
            L.append(f"Name-neutral check (candidate charged {p['pad']} bytes per file): type-mean ratio {pct(p['type_mean_ratio_d'])}, "
                     f"worst type {pct(p['worst_type_ratio_d'])}.")
    return "\n".join(L) + "\n"


def pct(x, d=2):
    return f"{100 * x:+.{d}f}%"


def md(S):
    L = []
    for a in S["arms"]:
        g = S["gate"][a]
        L.append(f"**{a}** vs control (jobs {', '.join(S['jobs'])}; {S['file']}): type-mean ratio {pct(g['type_mean_ratio_d'])}, "
                 f"type-mean J {pct(g['type_mean_J_d'], 1)}, worst type ratio {pct(g['worst_type_ratio_d'])} ({NAMES[g['worst_type']]}), "
                 f"exact and deterministic: {'yes' if g['exact_deterministic'] else 'NO'}; gate: {'PASS' if g['pass'] else 'fail'}.")
        L.append("")
        L.append("| File | MB | control ratio | ratio | zip | unzip | J | exact, same sha twice |")
        L.append("|---|---|---|---|---|---|---|---|")
        for f, r in S["files"].items():
            x = r[a]
            L.append(f"| {f} | {r['bytes'] / 1e6:.1f} | {r['control']['ratio']:.3f} | {pct(x['ratio_d'])} | {pct(x['zip_d'], 1)} | "
                     f"{pct(x['unzip_d'], 1)} | {pct(x['J_d'], 1)} | {'yes' if x['exact'] and x['deterministic'] else 'NO'} |")
        L.append("")
        L.append("| Type | files measured | ratio | J |")
        L.append("|---|---|---|---|")
        for t in TYPES:
            v = S["types"][t]
            if v["measured"]:
                L.append(f"| {NAMES[t]} | {v['measured']}/{v['files']} | {pct(v[a]['ratio_d'])} | {pct(v[a]['J_d'], 1)} |")
        L.append("")
    return "\n".join(L)


def main():
    out = {}
    for fn in [x for x in sys.argv[1:] if not x.startswith("--")] or sorted(p.name for p in RES.glob("fin_*.json") if p.name != "fin_summary.json"):
        if not fn.startswith(("fin_panel", "fin_t1", "fin_v7")) and json.loads((RES / fn).read_text()).get("arms", [None])[0] == C:  # lever sweeps vs w53b-v203 only
            out[fn] = lever(fn)
    if (RES / "fin_panel.json").exists():
        out["fin_panel.json"] = panel()
    if (RES / "fin_v7s.json").exists():  # the release candidate's DEV panel (multi-model fin_bench run)
        S = panel("fin_v7s.json")
        P = panel("fin_v7s.json", pad=9)["gate"]
        S["pad_check"] = dict(pad=9, type_mean_ratio_d=P["type_mean_ratio_d"], worst_type_ratio_d=P["worst_type_ratio_d"])
        out["fin_v7s.json"] = S
    (RES / "fin_summary.json").write_text(json.dumps(out, indent=1) + "\n")
    txt = "\n".join(md_panel(S) if k in ("fin_panel.json", "fin_v7s.json") else md(S) for k, S in out.items())
    if (RES / "fin_t1.json").exists():  # data/benchmarks/type_panel/fin_t1.py
        rows = json.loads((RES / "fin_t1.json").read_text())["rows"]
        txt += ("\nTable 1 sets (gb_archive_bench.py, GB_FMT0=1, archive level), both arms in one job per segment (512 / 1K: also the "
                "opposite order); pos 0 of a job pays the JIT warm-up, so compare zip times between rows of the same pos:\n\n")
        txt += "| Segment | set | arm | job (pos) | ratio | archive sha | exact | zip s | unzip s | mixture probe |\n|---|---|---|---|---|---|---|---|---|---|\n"
        for r in sorted(rows, key=lambda r: (r["segment"], r["set"], r["pos"], r["job"])):
            pr = r.get("nmix_probe")
            txt += (f"| {r['segment']} | {r['set']} | {r['version'].replace('ilogs-gpu-v21-', '')} | {r['job']} ({r['pos']}) | {r['ratio']:.4f} | "
                    f"{r['sha']} | {'yes' if r['roundtrip'] else 'NO'} | {r['zip_s']:.2f} | {r['unzip_s']:.2f} | "
                    f"{('kept' if pr['keep'] else 'off') + ', CPU ' + str(pr['cpu_s']) + ' s' if pr else 'skipped' if r['segment'] <= 1024 and 'final' in r['version'] else '-'} |\n")
    print(txt)
    if "--readme" in sys.argv:  # the README section between the fin markers
        rd = RES / "README.md"
        r = rd.read_text()
        a, b = "<!-- fin:start -->", "<!-- fin:end -->"
        head = (RES / "fin_readme_head.md").read_text() if (RES / "fin_readme_head.md").exists() else ""
        sec = f"{a}\n{head}\n{txt}\n{b}"
        rd.write_text(r[:r.index(a)] + sec + r[r.index(b) + len(b):] if a in r else r.rstrip("\n") + "\n\n" + sec + "\n")


if __name__ == "__main__":
    main()
