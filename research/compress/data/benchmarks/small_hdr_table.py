"""Tables of the small-archive overhead probe (data/benchmarks/small_hdr_probe.py): reads results/small_hdr/{breakdown_fmt0,
recode}.json and every gpu_fmt*_<job>_<set>.json, prints (1) the version-2 overhead components per archive, (2) the cuts with bytes
saved and ratio change per set and size (Fig. 2a weights: PairLogs 3/4, enwik8 1/4, mean of the % changes), (3) zip / unzip
seconds of the full-vocabulary arm vs the packed one (fresh process each; mean and spread), and writes results/small_hdr/summary.json.
Run: .venv/bin/python data/benchmarks/small_hdr_table.py"""
import glob, json, statistics as S
from pathlib import Path

D = Path(__file__).resolve().parents[2] / "data/benchmarks/results/small_hdr"
W = {"pl": 0.75, "e8": 0.25}


def size(n):
    return n[2:].split("_")[0]


def main():
    B = json.loads((D / "breakdown_fmt0.json").read_text())
    RC = json.loads((D / "recode.json").read_text())
    runs = {}  # (fmt, tag) -> [run dicts]
    for f in sorted(glob.glob(str(D / "gpu_fmt*_*.json"))):
        r = json.loads(Path(f).read_text())
        for tag, v in r["sets"].items():
            for x in v["runs"]:
                runs.setdefault((r["fmt"], tag), []).append(dict(x, bytes=v["bytes"], job=r["job"], init_s=r["init_s"], import_s=r["import_s"], hello_s=r["hello_s"]))
    out = {}
    # (1) components
    names = [n for n in ("pl1m_0", "pl1m_1", "pl1m_2", "e81m_0", "e81m_1", "e81m_2", "pl10", "e810", "pl64", "e864") if n in B]
    groups = [("magic, version, fingerprint, flags", ["magic+version", "fingerprint", "flags"]),
              ("vocabulary record (+ length)", ["vocab len", "vocab record"]),
              ("marker id, m_far, m_near, n inputs", ["marker id", "m_far", "m_near", "n inputs"]),
              ("pair record head (mode, sha8, n, lengths)", ["pairs len", "pair record: mode/seg/rule", "pair record: dict sha8", "pair record: n", "pair record: mk len"]),
              ("pair marker counts (LZMA2)", ["pair record: mk pairs (LZMA2)"]),
              ("fields framing (kinds, placeholders, lengths)", ["fields len", "fields: n kinds", "fields: kind byte", "fields: placeholder", "fields: payload len"]),
              ("fields xz containers", ["fields: xz container"]),
              ("fields payloads (as raw LZMA2)", ["fields: payload (raw LZMA2)", "fields: payload (xform)"]),
              ("copy list (3 LZMA2 columns + length)", ["copies len", "copy list"]),
              ("per input: token count, body len, event count, hoist, frame", ["per input: token count", "per input: body len", "body: residual count", "body: hoist flag", "body: frame2 byte"]),
              ("per segment: event count", ["seg: event count"]),
              ("per segment: bit length", ["seg: bit length"]),
              ("per segment: padding bits (bytes)", ["seg: padding bits / 8"]),
              ("range-coded bits (bytes)", None)]
    comp = {}
    print("Table A. version-2 archive bytes by component (ilogs-gpu-v19.7, 8K segments)")
    print("%-58s" % "component" + "".join("%11s" % n for n in names))
    for g, ks in groups:
        row = {}
        for n in names:
            b = B[n]
            row[n] = (b["seg: range-coded payload"] - b["seg: padding bits / 8"]) if ks is None else sum(b.get(k, 0) for k in ks)
        comp[g] = row
        print("%-58s" % g + "".join("%11.0f" % row[n] for n in names))
    print("%-58s" % "total" + "".join("%11d" % B[n]["total"] for n in names))
    print("%-58s" % "segments" + "".join("%11d" % B[n]["segments"] for n in names))
    print("%-58s" % "overhead share %" + "".join("%11.2f" % (100 - 100 * comp["range-coded bits (bytes)"][n] / B[n]["total"]) for n in names))
    out["components"] = dict(comp, total={n: B[n]["total"] for n in names})
    # (2) cuts
    def ob(fmt, tag):
        r = runs.get((fmt, tag))
        return r[0]["out_bytes"] if r else None
    cuts = {}
    def add(cut, n, old, new):
        if old and new:
            cuts.setdefault(cut, {})[n] = dict(old=old, new=new, saved=old - new, dratio_pct=100 * (old / new - 1))
    for n, v in RC.items():
        if "_vs" not in n:
            add("compact layout (v5)", n, v["old"], v["compact"])
            b = B.get(n)
            if b:
                add(" - of which: xz containers of field payloads", n, v["old"], v["old"] - b["fields: xz container"])
                add(" - of which: derived segment counts, no body len / frame byte", n, v["old"], v["old"] - b["seg: event count"] - b["per input: body len"] - b["body: frame2 byte"] + b["per input: body len"] * 0)
    for n in set(t for (_, t) in runs if "_v" not in t):
        fp = ob(1, n + "_vf") or ob(1, n + "_vs151643p")  # vfull_max_tokens arm == ILOGS_VSUPER=151643 + VSUPER_PAIRS (same bytes)
        add("full vocabulary (regular ids, exact pairs) [packed v5 -> v5]", n, ob(1, n), ob(1, n + "_vs151643"))
        add("full vocabulary + all 4,096 pairs [packed v5 -> v5]", n, ob(1, n) or (RC.get(n) or {}).get("compact"), fp)
        add("compact + full vocabulary + all pairs [v2 -> v5]", n, ob(0, n), fp)
        add("compact + full vocabulary (exact pairs) [v2 -> v5]", n, ob(0, n), ob(1, n + "_vs151643"))
    print("\nTable B. cuts: bytes saved and ratio change (%), per archive; weighted = 3/4 PairLogs + 1/4 enwik8 (means over files of a size)")
    summ = {}
    for cut, d in cuts.items():
        print(cut)
        for sz in ("1m", "10", "32", "64"):
            per = {p: [v for n, v in d.items() if n.startswith(p) and size(n) == sz] for p in W}
            if not any(per.values()):
                continue
            m = {p: (S.mean(x["dratio_pct"] for x in per[p]), S.mean(x["saved"] for x in per[p])) for p in W if per[p]}
            wt = sum(W[p] * m[p][0] for p in m) if len(m) == 2 else None
            summ.setdefault(cut, {})[sz] = dict(pl=m.get("pl"), e8=m.get("e8"), weighted_pct=wt, n={p: len(per[p]) for p in W})
            print("   %-4s PairLogs %s   enwik8 %s   weighted %s" % (sz, "%6.0f B %+6.2f%%" % (m["pl"][1], m["pl"][0]) if "pl" in m else "      -        ",
                                                               "%6.0f B %+6.2f%%" % (m["e8"][1], m["e8"][0]) if "e8" in m else "      -        ",
                                                               "%+6.2f%%" % wt if wt is not None else "-"))
    out["cuts"], out["cut_summary"] = cuts, summ
    # (3) times: packed vs full vocabulary, compact archives (fresh process per run)
    print("\nTable C. zip / unzip s per archive, fresh process each (mean +- sd over runs; model load and warm-up excluded)")
    tm = {}
    for n in ("pl1m_0", "e81m_0", "pl1m_1", "e81m_1", "pl10", "e810", "pl32", "e832", "pl64", "e864"):
        for arm, tag in (("packed", n), ("full", n + "_vs151643"), ("full+pairs", n + "_vs151643p"), ("vfull", n + "_vf")):
            r = [x for x in runs.get((1, tag), []) if x["hello_s"] < 10]  # not the first process of a job (cold Triton cache: compiles)
            if not r:
                continue
            z, u = [x["zip_s"] for x in r], [x["unzip_s"] for x in r]
            sd = lambda a: S.stdev(a) if len(a) > 1 else 0.0  # noqa: E731
            tm[tag] = dict(zip=S.mean(z), zip_sd=sd(z), unzip=S.mean(u), unzip_sd=sd(u), n=len(r), out_bytes=r[0]["out_bytes"], roundtrip=all(x["roundtrip"] for x in r),
                           unzip_steps=S.mean(x["ustats"].get("unzip_steps") or 0 for x in r), capture=S.mean(x["ustats"].get("capture_s") or 0 for x in r))
            t = tm[tag]
            print("   %-20s %-10s n=%d zip %6.2f +- %4.2f  unzip %6.2f +- %4.2f  steps %5.0f  capture %4.2f  bytes %d  roundtrip %s" % (
                n, arm, t["n"], t["zip"], t["zip_sd"], t["unzip"], t["unzip_sd"], t["unzip_steps"], t["capture"], t["out_bytes"], t["roundtrip"]))
    out["times"] = tm
    print("\nTable D. native tokenizer prewarm at coder construction (ILOGS_TOK_PREWARM): zip s, fresh process each, v2 archives")
    pw = {}
    for n in ("pl1m_0", "e81m_0", "pl10", "e810"):
        for arm, tag in (("off", n + "_np"), ("on", n)):
            r = [x for (f, t), rr in runs.items() if f == 0 and t == tag for x in rr if x["hello_s"] < 10 and x["job"] == "2678856"]
            if not r:
                continue
            z = [x["zip_s"] for x in r]; pr = [x["zstats"].get("prep_s") or 0 for x in r]
            pw[tag] = dict(zip=S.mean(z), zip_sd=S.stdev(z) if len(z) > 1 else 0.0, prep=S.mean(pr), n=len(r), shas=sorted({x["sha"] for x in r}))
            print("   %-8s prewarm %-3s n=%d zip %6.2f +- %4.2f  prep %5.2f  shas %s" % (n, arm, len(r), pw[tag]["zip"], pw[tag]["zip_sd"], pw[tag]["prep"], pw[tag]["shas"]))
    out["prewarm"] = pw
    fixed = [dict(import_s=x["import_s"], init_s=x["init_s"], hello_s=x["hello_s"]) for (f, t), r in runs.items() for x in r]
    out["fixed"] = {k: dict(median=S.median(d[k] for d in fixed), max=max(d[k] for d in fixed)) for k in ("import_s", "init_s", "hello_s")}
    print("\nfixed per process:", out["fixed"])
    rt = {f"fmt{f} {t}": all(x["roundtrip"] for x in r) for (f, t), r in sorted(runs.items())}
    out["roundtrips"] = rt
    print("round trips:", sum(rt.values()), "of", len(rt), "exact;", [k for k, v in rt.items() if not v])
    (D / "summary.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
