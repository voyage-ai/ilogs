"""ilogs-gpu-v20.3 on the DEV type panel (type panel fixes): v20.3 vs a same-job v20.2 control, per type and per fix.

Reads data/benchmarks/results/type_panel/v203_<type>.json (bench.py, ARMS="ilogs-gpu-v20.3 ilogs-gpu-v20.2", TP_PREFIX=v203_,
TP_TWICE=ilogs-gpu-v20.3; both arms write API format 3) and the main panel files <type>.json (format 2: v20.2, v20.2-nomix,
v19.10, xz, zstd; job 2682541). Writes v203_summary.json; summarize.py puts its "readme" lines into README.md.
  fix 1 (mixture switch)  = v20.3 vs v20.2 in the v203 job (same API format, same node, same process): ratio and J per type
  fix 2 (format 3 header) = v20.2 archive bytes in the v203 job (format 3) vs the main job (format 2): byte change per file,
                            and archive minus xz -9e for the 0-100 byte inputs (limit +16 B)
  guardrails              = v20.3 vs v19.10 ratio (main job bytes, header change folded in), mixture on vs off (v20.3 vs
                            v20.2-nomix, nomix bytes moved to format 3 by the same file's v20.2 byte change), CSV floor vs xz
Run: python3 data/benchmarks/type_panel/summarize_v203.py
"""
import json, statistics
from pathlib import Path

RES = Path(__file__).resolve().parents[1] / "results/type_panel"
V3, V2, NOMIX, V19, XZ = "ilogs-gpu-v20.3", "ilogs-gpu-v20.2", "ilogs-gpu-v20.2-nomix", "ilogs-gpu-v19.10", "xz -9e"
LABEL = {"code": "Code", "json": "JSON", "csv": "CSV / TSV", "multiling": "Non-English", "logs": "Unseen-system logs",
         "docs": "Markdown / docs", "chat": "Chat transcripts", "binary": "Base64 / binary-ish", "repetitive": "Very repetitive",
         "minified": "Minified", "short": "Very short / tier edges", "ref": "Reference (Fig. 2a sets)"}
GB = 1e9
T1_JOBS = ("2683535", "2683536")  # il01b_v203.sh MODE=t1 at segment 8192 / 16384 (rows in data/benchmarks/results/v15_gb/bench.jsonl)


def t1():
    """Table 1 sets (t1_enwik8, t1_pairlogs; gb_archive_bench.py GB_FMT0=1, 48/128/mk) per segment: v20.3 vs v20.2 in the same job"""
    rows = []
    for line in open(RES.parents[0] / "v15_gb/bench.jsonl"):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("job") in T1_JOBS and r.get("version") in (V3, V2):
            rows.append({k: r.get(k) for k in ("set", "segment", "version", "ratio", "zip_s", "unzip_s", "roundtrip", "sha", "out_bytes", "bytes", "nmix_probe", "job")})
    out = {}
    for r in rows:
        key = f"{r['set']}@{r['segment']}"
        out.setdefault(key, {}).setdefault(r["version"], []).append(r)
    T = {}
    for key, v in out.items():
        if V3 in v and V2 in v:
            a, b = v[V3][-1], v[V2][-1]
            T[key] = dict(ratio_v203=a["ratio"], ratio_v202=b["ratio"], ratio_change=a["ratio"] / b["ratio"] - 1,
                          J_v203_s=1.2 * a["zip_s"] + a["unzip_s"], J_v202_s=1.2 * b["zip_s"] + b["unzip_s"],
                          same_bytes_as_v202=a["sha"] == b["sha"], v203_shas=sorted({x["sha"] for x in v[V3]}), runs_v203=len(v[V3]),
                          deterministic=len({x["sha"] for x in v[V3]}) == 1, roundtrip=all(x["roundtrip"] for x in v[V3] + v[V2]),
                          probe=a.get("nmix_probe"))
    return dict(rows=rows, table=T)


def J(fs, arm):
    n = sum(f["bytes"] for f in fs)
    return (1.2 * sum(f["arms"][arm]["zip_s"] for f in fs) + sum(f["arms"][arm]["unzip_s"] for f in fs)) / n * GB / 60


def main():
    man = json.loads((RES / "dev_manifest.json").read_text())
    S = dict(what="ilogs-gpu-v20.3 vs a same-job ilogs-gpu-v20.2 control on the DEV type panel", types={}, short_header={}, files={})
    jobs = set()
    for t in man["types"]:
        p, q = RES / f"v203_{t}.json", RES / f"{t}.json"
        if not p.exists() or not q.exists():
            continue
        d, m = json.loads(p.read_text()), json.loads(q.read_text())
        jobs.add(d.get("job"))
        fs = list(d["files"].values())
        n = sum(f["bytes"] for f in fs)
        b3 = sum(f["arms"][V3]["archive_bytes"] for f in fs)
        b2 = sum(f["arms"][V2]["archive_bytes"] for f in fs)
        hdr = {k: f["arms"][V2]["archive_bytes"] - m["files"][k]["arms"][V2]["archive_bytes"] for k, f in d["files"].items()}
        b2_old = sum(m["files"][k]["arms"][V2]["archive_bytes"] for k in d["files"])
        b19 = sum(m["files"][k]["arms"][V19]["archive_bytes"] + hdr[k] for k in d["files"])
        bnm = sum(m["files"][k]["arms"][NOMIX]["archive_bytes"] + hdr[k] for k in d["files"])
        bxz = sum(m["files"][k]["arms"][XZ]["archive_bytes"] for k in d["files"])
        probes = [f["arms"][V3].get("nmix_probe") for f in fs if f["arms"][V3].get("nmix_probe")]
        j3, j2 = J(fs, V3), J(fs, V2)
        row = dict(label=LABEL.get(t, t), files=len(fs), bytes=n, job=d.get("job"), host=d.get("host"),
                   ratio_v203=n / b3, ratio_v202=n / b2, fix1_ratio=b2 / b3 - 1, J_v203=j3, J_v202=j2, fix1_J=j3 / j2 - 1,
                   fix2_ratio=b2_old / b2 - 1, fix2_bytes=sum(hdr.values()),
                   v203_vs_v19=b19 / b3 - 1, v203_mix_vs_nomix=bnm / b3 - 1, v203_over_xz=bxz / b3,
                   exact=all(f["arms"][a]["exact"] for f in fs for a in (V3, V2)),
                   same_sha_twice=all(f["arms"][V3].get("same_sha_twice", False) for f in fs),
                   mix_kept=sum(1 for p in probes if p["keep"]), probed=len(probes),
                   choice_cpu_s=sum(p.get("cpu_s", 0.0) for p in probes),
                   kept_equals_v202=all(f["arms"][V3]["archive_bytes"] == f["arms"][V2]["archive_bytes"] for f in fs
                                        if (f["arms"][V3].get("nmix_probe") or {}).get("keep")), zip_s_v203=sum(f["arms"][V3]["zip_s"] for f in fs),
                   zip_s_v202=sum(f["arms"][V2]["zip_s"] for f in fs))
        zs = lambda F, a, k: sum(f["arms"][a][k] for f in F)  # noqa: E731
        row["zip_change"] = zs(fs, V3, "zip_s") / zs(fs, V2, "zip_s") - 1
        row["unzip_change"] = zs(fs, V3, "unzip_s") / zs(fs, V2, "unzip_s") - 1
        pr = RES / f"v203r_{t}.json"  # the same panel with the arm order reversed (v20.2 first) and the threaded mixed derivation
        if pr.exists():
            dr = json.loads(pr.read_text())
            fr = list(dr["files"].values())
            row["rev"] = dict(job=dr.get("job"), fix1_J=J(fr, V3) / J(fr, V2) - 1, zip_change=zs(fr, V3, "zip_s") / zs(fr, V2, "zip_s") - 1,
                              unzip_change=zs(fr, V3, "unzip_s") / zs(fr, V2, "unzip_s") - 1,
                              same_bytes=all(dr["files"][k]["arms"][a]["archive_bytes"] == d["files"][k]["arms"][a]["archive_bytes"] for k in d["files"] for a in (V3, V2)),
                              exact=all(f["arms"][a]["exact"] for f in fr for a in (V3, V2)))
            row["fix1_J_two_orders"] = (row["fix1_J"] + row["rev"]["fix1_J"]) / 2
            jobs.add(dr.get("job"))
        S["types"][t] = row
        for k, f in d["files"].items():
            a3, a2 = f["arms"][V3], f["arms"][V2]
            S["files"][k] = dict(bytes=f["bytes"], v203=a3["archive_bytes"], v202=a2["archive_bytes"], v202_format2=m["files"][k]["arms"][V2]["archive_bytes"],
                                 nomix_format2=m["files"][k]["arms"][NOMIX]["archive_bytes"], xz=m["files"][k]["arms"][XZ]["archive_bytes"],
                                 J3=1.2 * a3["zip_s"] + a3["unzip_s"], J2=1.2 * a2["zip_s"] + a2["unzip_s"], probe=a3.get("nmix_probe"),
                                 exact=a3["exact"] and a2["exact"], same_sha_twice=a3.get("same_sha_twice"))
            if f["bytes"] <= 100:
                S["short_header"][k] = dict(bytes=f["bytes"], format2_minus_xz=m["files"][k]["arms"][V2]["archive_bytes"] - m["files"][k]["arms"][XZ]["archive_bytes"],
                                            format3_minus_xz=a3["archive_bytes"] - m["files"][k]["arms"][XZ]["archive_bytes"])
    T = S["types"]
    nat = [t for t in T if t != "ref"]
    if nat:
        S["type_mean"] = dict(fix1_ratio=statistics.mean(T[t]["fix1_ratio"] for t in nat), fix1_J=statistics.mean(T[t]["fix1_J"] for t in nat),
                              fix1_J_rev=statistics.mean(T[t]["rev"]["fix1_J"] for t in nat) if all("rev" in T[t] for t in nat) else None,
                              v203_vs_v19=statistics.mean(T[t]["v203_vs_v19"] for t in nat), types=len(nat))
    sz = {}
    for k, f in S["files"].items():
        if f["bytes"] >= 100_000:
            lab = "100K-1MiB" if f["bytes"] < 1 << 20 else "1-4MiB" if f["bytes"] < 4 << 20 else "4MiB+"
            sz.setdefault(lab, []).append(f["J3"] / f["J2"])
    S["J_by_size"] = {k: dict(files=len(v), J_v203_over_v202_median=statistics.median(v)) for k, v in sz.items()}
    S["jobs"] = sorted(j for j in jobs if j)
    S["t1"] = t1()
    (RES / "v203_t1.json").write_text(json.dumps(S["t1"], indent=1, default=float) + "\n")
    W = "ilogs-gpu-v21-cand-w53b-v203"  # main's request: v20.3's rules on the w53b model, with a same-job v20.3 control
    S["w53b"] = {}
    for t in man["types"]:
        p = RES / f"v203w53b_{t}.json"
        if p.exists():
            d = json.loads(p.read_text())
            fs = list(d["files"].values())
            n = sum(f["bytes"] for f in fs)
            bw, b3 = (sum(f["arms"][a]["archive_bytes"] for f in fs) for a in (W, V3))
            S["w53b"][t] = dict(label=LABEL.get(t, t), job=d.get("job"), ratio=n / bw, ratio_vs_v203=b3 / bw - 1,
                                ratio_vs_v19=sum(json.loads((RES / f"{t}.json").read_text())["files"][k]["arms"][V19]["archive_bytes"] + S["files"][k]["v202"]
                                                 - S["files"][k]["v202_format2"] for k in d["files"]) / bw - 1,
                                J=J(fs, W), J_vs_v203=J(fs, W) / J(fs, V3) - 1, exact=all(f["arms"][a]["exact"] for f in fs for a in (W, V3)),
                                same_sha_twice=all(f["arms"][W].get("same_sha_twice", False) for f in fs),
                                mix_kept=sum(1 for f in fs if (f["arms"][W].get("nmix_probe") or {}).get("keep")), files=len(fs),
                                v203_bytes_match=all(f["arms"][V3]["archive_bytes"] == S["files"][k]["v203"] for k, f in d["files"].items() if k in S["files"]))
            pr = RES / f"v203w53br_{t}.json"  # opposite order: v20.3 first in every type
            if pr.exists():
                dr = json.loads(pr.read_text())
                fr = list(dr["files"].values())
                bw2, b32 = (sum(f["arms"][a]["archive_bytes"] for f in fr) for a in (W, V3))
                r = S["w53b"][t]
                r["rev"] = dict(job=dr.get("job"), ratio_vs_v203=b32 / bw2 - 1, J_vs_v203=J(fr, W) / J(fr, V3) - 1,
                                exact=all(f["arms"][a]["exact"] for f in fr for a in (W, V3)),
                                same_bytes=all(dr["files"][k]["arms"][a]["archive_bytes"] == d["files"][k]["arms"][a]["archive_bytes"] for k in d["files"] for a in (W, V3)))
                r["ratio_two_orders"] = (r["ratio_vs_v203"] + r["rev"]["ratio_vs_v203"]) / 2
                r["J_two_orders"] = (r["J_vs_v203"] + r["rev"]["J_vs_v203"]) / 2
                jobs.add(dr.get("job"))
            jobs.add(d.get("job"))
    w = S["w53b"]
    nat = [t for t in w if t != "ref" and "J_two_orders" in w[t]]
    if nat and len(nat) == len([t for t in w if t != "ref"]):
        m_r = statistics.mean(w[t]["ratio_two_orders"] for t in nat)
        m_j = statistics.mean(w[t]["J_two_orders"] for t in nat)
        ex = all(w[t]["exact"] and w[t]["rev"]["exact"] for t in w)
        S["w53b_bar"] = dict(types=len(nat), mean_ratio=m_r, mean_J=m_j, worst_ratio=min(w[t]["ratio_two_orders"] for t in nat),
                             worst_J=max(w[t]["J_two_orders"] for t in nat), exact=ex,
                             checks={"type-mean ratio >= +0.5%": m_r >= 0.005,
                                     "no type ratio < -0.2%": all(w[t]["ratio_two_orders"] >= -0.002 for t in nat),
                                     "type-mean J <= +3%": m_j <= 0.03, "no type J > +10%": all(w[t]["J_two_orders"] <= 0.10 for t in nat),
                                     "all exact": ex})
        S["w53b_bar"]["pass"] = all(S["w53b_bar"]["checks"].values())
    S["segment_rule"] = segment_rule()
    S["readme"] = readme(S)
    (RES / "v203_summary.json").write_text(json.dumps(S, indent=1, default=float) + "\n")
    print("\n".join(S["readme"]))


def segment_rule():
    """fix 4 evidence from existing runs (no new GPU time): the panel's tier-edge pairs (short.json, v20.2) and the 2-32 MB segment
    sweep of v20 (data/benchmarks/results/small_tier/sweep_<set>_<cfg>_267994[23].json, jobs 2679942/43): ratio and J of a shorter
    segment against the current tier's"""
    out = dict(slots=3141, tier_edges={}, sweep={})
    sh = json.loads((RES / "short.json").read_text())["files"]
    for t in ("code", "chat", "log"):
        for lo, hi, a, b in ((1048575, 1048577, "2K", "8K"), (4194303, 4194305, "8K", "16K")):
            x, y = sh[f"short/{t}_{lo}.txt"]["arms"][V2], sh[f"short/{t}_{hi}.txt"]["arms"][V2]
            jx, jy = 1.2 * x["zip_s"] + x["unzip_s"], 1.2 * y["zip_s"] + y["unzip_s"]
            out["tier_edges"][f"{t}@{hi}"] = dict(short=a, long=b, ratio_short_vs_long=(lo / x["archive_bytes"]) / (hi / y["archive_bytes"]) - 1,
                                                 J_short_vs_long=jx / jy - 1)
    sw = RES.parent / "small_tier"
    for st in ("pl4e6", "e84e6", "pl1e7", "e81e7", "pl32e6", "e832e6"):
        base = next(iter(sorted(sw.glob(f"sweep_{st}_s16k_267994*.json"))), None)
        if base is None:
            continue
        b = json.loads(base.read_text())
        row = {}
        for cfg in ("s8k", "s4k", "s2k"):
            f = next(iter(sorted(sw.glob(f"sweep_{st}_{cfg}_267994*.json"))), None)
            if f:
                r = json.loads(f.read_text())
                row[cfg] = dict(ratio_vs_16k=r["ratio"] / b["ratio"] - 1,
                                J_vs_16k=(1.2 * r["zip_s"] + r["unzip_s"]) / (1.2 * b["zip_s"] + b["unzip_s"]) - 1)
        out["sweep"][st] = row
    return out


def readme(S):
    T = S["types"]
    L = ["## v20.3 (type panel fixes)", "",
         "ilogs-gpu-v20.3 = v20.2 + a per-archive switch for the n-gram mixture: zip runs the GPU pass plain, derives every "
         "segment's mixed bounds from the plain ones on the CPU (the kernel's integer formula), range-codes both and keeps the mixture "
         "only if the whole archive is shorter with it (2-byte wrapper included); no extra GPU pass, no sampling. API format 3 (all coders): 1-byte coder id instead of the name, no "
         "coder at all when the one frame is not a model frame, stored and raw LZMA2 frames instead of xz containers; format 2 "
         f"archives still decode. Same-job v20.2 control (jobs {', '.join(S['jobs'])}); `v203_<type>.json`, `v203_summary.json` "
         "(`summarize_v203.py`).", ""]
    if "type_mean" in S:
        m = S["type_mean"]
        L += [f"Type-equal mean over {m['types']} types: mixture switch ratio {m['fix1_ratio']:+.2%}, J {m['fix1_J']:+.1%} vs v20.2 (run 1"
              + (f"; run 2 {m['fix1_J_rev']:+.1%}" if m.get("fix1_J_rev") is not None else "") + "); "
              f"v20.3 vs v19.10 ratio {m['v203_vs_v19']:+.2%}. J of v20.3 / v20.2 by size (median per file): "
              + ", ".join(f"{k} {v['J_v203_over_v202_median']:.3f}x" for k, v in S["J_by_size"].items()) + ".", ""]
    if all("rev" in r for r in T.values()):
        L += ["J of v20.3 vs v20.2 in two same-job panels with opposite arm order (run 1: v20.3 first; run 2: v20.2 first and the mixed "
              "derivation in 4 CPU threads). Run 2 archives equal run 1's byte for byte: " + ("yes" if all(r["rev"]["same_bytes"] for r in T.values()) else "NO") + ".", "",
              "| Type | run 1: zip / unzip / J | run 2: zip / unzip / J | J, mean of both |", "|---|---|---|---|"]
        for r in T.values():
            v = r["rev"]
            L.append(f"| {r['label']} | {r['zip_change']:+.1%} / {r['unzip_change']:+.1%} / {r['fix1_J']:+.1%} | {v['zip_change']:+.1%} / "
                     f"{v['unzip_change']:+.1%} / {v['fix1_J']:+.1%} | {r['fix1_J_two_orders']:+.1%} |")
        L += [""]
    L += ["| Type | v20.3 ratio | switch: ratio vs v20.2 | switch: J vs v20.2 | mixture kept | format 3: ratio | v20.3 vs v19.10 | mix on vs off | vs xz | exact | same sha twice |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for t, r in T.items():
        L.append(f"| {r['label']} | {r['ratio_v203']:.3f} | {r['fix1_ratio']:+.2%} | {r['fix1_J']:+.1%} | {r['mix_kept']}/{r['probed']} | "
                 f"{r['fix2_ratio']:+.3%} | {r['v203_vs_v19']:+.2%} | {r['v203_mix_vs_nomix']:+.2%} | {r['v203_over_xz']:.2f}x | "
                 f"{'yes' if r['exact'] else 'NO'} | {'yes' if r['same_sha_twice'] else 'NO'} |")
    bad = [r["label"] for r in T.values() if not r["kept_equals_v202"]]
    L += ["", "Where the mixture is kept, the v20.3 archive has the v20.2 archive's size on every file" + (": yes." if not bad else f": NO ({', '.join(bad)}).")
          + " (Its bytes differ only in the 1-byte coder id; the Table 1 rows below compare archive shas.)"]
    sh = S["short_header"]
    if sh:
        L += ["", "Inputs of 0-100 bytes, archive minus xz -9e: format 2 " + ", ".join(sorted({f'{v["format2_minus_xz"]:+d}' for v in sh.values()}))
              + " B; format 3 " + ", ".join(sorted({f'{v["format3_minus_xz"]:+d}' for v in sh.values()})) + " B (limit +16 B)."]
    L += ["", "Switch columns: v20.3 vs the v20.2 control in the same job (both format 3). Format 3 column: the v20.2 archive in this job vs "
          "the main panel job (format 2). v20.3 vs v19.10 and mix on vs off use the main job's v19.10 / v20.2-nomix archives moved to "
          "format 3 by each file's v20.2 byte change. J = 1.2 x zip + unzip, warm, minutes per GB at the files' sizes.", ""]
    if S.get("w53b"):
        w = S["w53b"]
        L += ["ilogs-gpu-v21-cand-w53b-v203 (v20.3's rules on the w53b model) against a same-job v20.3 control; v19.10 from the main job "
              "(moved to format 3 by each file's v20.2 byte change, as above):", "",
              "| Type | ratio | vs v20.3 | vs v19.10 | J (min/GB) | J vs v20.3 | mixture kept | exact | same sha twice |", "|---|---|---|---|---|---|---|---|---|"]
        for r in w.values():
            L.append(f"| {r['label']} | {r['ratio']:.3f} | {r['ratio_vs_v203']:+.2%} | {r['ratio_vs_v19']:+.2%} | {r['J']:.1f} | {r['J_vs_v203']:+.1%} | "
                     f"{r['mix_kept']}/{r['files']} | {'yes' if r['exact'] else 'NO'} | {'yes' if r['same_sha_twice'] else 'NO'} |")
        if all("rev" in r for r in w.values()):
            L += ["", "Both arm orders (run A: w53b-v203 first; run B: v20.3 first, jobs " + ", ".join(sorted({str(r["rev"]["job"]) for r in w.values()}))
                  + "), change vs v20.3, mean of both orders:", "",
                  "| Type | ratio A / B / mean | J A / B / mean | exact |", "|---|---|---|---|"]
            for r in w.values():
                v = r["rev"]
                L.append(f"| {r['label']} | {r['ratio_vs_v203']:+.2%} / {v['ratio_vs_v203']:+.2%} / {r['ratio_two_orders']:+.2%} | "
                         f"{r['J_vs_v203']:+.1%} / {v['J_vs_v203']:+.1%} / {r['J_two_orders']:+.1%} | {'yes' if r['exact'] and v['exact'] else 'NO'} |")
            b = S.get("w53b_bar")
            if b:
                L += ["", f"FINAL bar ({b['types']} types, order-averaged): type-mean ratio {b['mean_ratio']:+.2%}, worst type {b['worst_ratio']:+.2%}; "
                      f"type-mean J {b['mean_J']:+.1%}, worst type {b['worst_J']:+.1%}; " + "; ".join(f"{k}: {'pass' if v else 'FAIL'}" for k, v in b["checks"].items())
                      + f". Overall: {'PASS' if b['pass'] else 'FAIL'}."]
        nat = [r for k, r in w.items() if k != "ref"]
        if nat:
            L += ["", f"Type-equal mean ({len(nat)} types): ratio {statistics.mean(r['ratio_vs_v203'] for r in nat):+.2%} and J "
                  f"{statistics.mean(r['J_vs_v203'] for r in nat):+.1%} vs v20.3; ratio {statistics.mean(r['ratio_vs_v19'] for r in nat):+.2%} vs v19.10. "
                  "v20.3 control bytes equal the v20.3 run above: " + ("yes" if all(r["v203_bytes_match"] for r in w.values()) else "NO") + ". " + ("Run A alone: " if all("rev" in r for r in w.values()) else "") +
                  "w53b-v203 ran first in each type; the two-order comparison above shows the first arm can pay up to +40% J on the "
                  "repetitive type and a few % elsewhere (first decode after the warm-up), so these J numbers lean against w53b-v203 "
                  "and need an opposite-order run before they count.", ""]
    sr = S.get("segment_rule")
    if sr:
        ed = sr["tier_edges"]
        sw = sr["sweep"]
        L += ["Not adopted:", "",
              "- **Size-continuous segment rule** (largest power-of-two segment, 2K-16K, that still gives at least as many segments as "
              f"decode slots). With {sr['slots']} slots no segment length gives enough segments below about 25 MB (2K x {sr['slots']} "
              "tokens), so the rule picks 2K there and 4K-8K up to about 200 MB, where v20.2 codes 8K / 16K. Existing measurements, no "
              "new GPU time: at the 1 MiB edge 2K vs 8K is " + ", ".join(f"{k.split('@')[0]} {v['ratio_short_vs_long']:+.1%} ratio / "
              f"{v['J_short_vs_long']:+.0%} J" for k, v in ed.items() if k.endswith("1048577")) + "; the v20 segment sweep above 4 MiB "
              "gives 8K vs 16K " + ", ".join(f"{k} {v['s8k']['ratio_vs_16k']:+.1%} / {v['s8k']['J_vs_16k']:+.0%}" for k, v in sw.items() if "s8k" in v)
              + " (ratio / J). Every shorter segment costs 0.4-9% ratio, past the 0.2% limit, so the tiers stay. One exception in "
              "the data: at the 4 MiB edge 8K beats 16K on both ratio and J for code (" + f"{ed['code@4194305']['ratio_short_vs_long']:+.1%}, "
              f"{ed['code@4194305']['J_short_vs_long']:+.0%})" + " and chat, which suggests the 8K tier could reach above 4 MiB; "
              "that needs a sweep on held-out 4-32 MB files before it is a rule.",
              "- **Whitespace-separated tables**: there is no column transform for comma / tab tables in ilogs to route them to "
              "(gb_fields: ts / hex / id; gb_xforms: lnum / dline / lnum2 / jkeys / wdict / wline / ncol). Pageviews (space-separated, "
              "sorted by title) needs a new transform (a column or front-coding side stream with its own decoder and Mac port); not "
              "built in this round.",
              "- **Base64 / hex side stream** (optional): not built.", ""]
    t = S.get("t1", {}).get("table")
    if t:
        L += ["Table 1 sets (gb_archive_bench.py, GB_FMT0=1, archive level: no API header), v20.3 vs v20.2 in the same job "
              f"(jobs {', '.join(T1_JOBS)}):", "", "| Set @ segment | v20.2 ratio | v20.3 ratio | change | J v20.2 / v20.3 (s) | same bytes as v20.2 | mixture kept | deterministic | exact |",
              "|---|---|---|---|---|---|---|---|---|"]
        for k, r in sorted(t.items()):
            p = r.get("probe") or {}
            L.append(f"| {k} | {r['ratio_v202']:.3f} | {r['ratio_v203']:.3f} | {r['ratio_change']:+.3%} | {r['J_v202_s']:.1f} / {r['J_v203_s']:.1f} | "
                     f"{'yes' if r['same_bytes_as_v202'] else 'no'} | {p.get('keep', '-')} | {'yes' if r['deterministic'] else 'NO'} ({r['runs_v203']} zips) | {'yes' if r['roundtrip'] else 'NO'} |")
        L += [""]
    return L


if __name__ == "__main__":
    main()
