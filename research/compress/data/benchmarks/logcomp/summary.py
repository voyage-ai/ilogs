"""Summary of the log-specific compressor baselines (data/benchmarks/logcomp_bench.py): writes results/<tool>/status.json and
prints a markdown table (tool, set, ratio, zip / unzip per MB and per GB, exact). Next to it: xz -9e and paq8px -8L from the
same files (long_bench_1m / long_bench_loghub classical results, an earlier job on the same CPU model) for reference.
Run: .venv/bin/python data/benchmarks/logcomp/summary.py
"""
import json, math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
R = ROOT / "data/benchmarks/results"
RUNS = [("logzip", ""), ("logzip", "_lzma"), ("logreducer", ""), ("logreducer", "_fix"), ("logshrink", ""), ("logshrink", "_fix"),
        ("denum", ""), ("loglite", ""), ("loglite", "_b")]  # _<tweak>: logcomp_bench.py TWEAKS
SETS = ["loghub", "pairlogs", "enwik8"]
CLASSICAL = {"loghub": R / "long_bench_loghub/t1_loghub__classical.json", "pairlogs": R / "long_bench_1m/pairlogs__classical.json",
             "enwik8": R / "long_bench_1m/enwik8__classical.json"}
# reasons that need reading the code; status.json gets them when a set has no usable result or no round trip
REASON = {
    ("logzip", "*", "unzip"): "official code has no decompressor: ratio and zip time only",
    ("logzip_lzma", "*", "unzip"): "official code has no decompressor: ratio and zip time only",
    ("logzip_lzma", "*", "notrun"): "not run: the kernel does not change Drain / template matching, which runs over 20 minutes "
                                    "on these long-line inputs (see the bz2 run)",
    ("logzip", "pairlogs", "note"): "partial: 2 of 6 sessions (ratio 0.81 and 0.84, the archive is larger than the input; 64 to 72 s "
                                     "each); the third ran over 20 minutes and the job was stopped",
    ("logzip", "enwik8", "note"): "partial: 3 of 8 slices (43 to 325 s each); the fourth ran over 20 minutes and the job was stopped",
    ("denum", "pairlogs", "run"): "denum_compress accepts only the 16 Loghub log names ('Unknown logname'): not applicable to generic text",
    ("denum", "enwik8", "run"): "denum_compress accepts only the 16 Loghub log names ('Unknown logname'): not applicable to generic text",
    ("denum", "loghub", "unzip"): "the only decoder (Denum_python_package/decompress.py, written for Apache per the README) does not restore "
                                  "the C++ archives: numbers come back with separators dropped; times reported, not exact. Audit (2026-12-13): the "
                                  "decoder has no recovery for the separators inside numeric tags (README: users must write one per tag); "
                                  "even the Python compress.py + decompress.py pair (after fixing its hard-coded input path "
                                  "/home/cyy-test/...) restores 1/4059 Apache lines, so no faithful exact decoder exists",
    ("logshrink", "pairlogs", "run"): "training.py's sampler needs >= 1,000 lines (PairLogs sessions have 54 to 980) and run.py cannot skip it",
    ("loglite", "pairlogs", "note"): "default build crashes on every session (JSON lines of 25 to 70 KB); run with the "
                                      "'large dataset' constants of constants.h",
    ("loglite_b", "pairlogs", "note"): "default build crashes on every session; 'large dataset' build runs 5 of 6 "
                                        "(entire-9eb064acd0634165, lines up to 70 KB, crashes in both builds)",
    ("loglite_b", "enwik8", "run"): "LogLite-b crashes on every enwik8 input (heap corruption / segfault) in both the default and "
                                    "the 'large dataset' build",
}


def classical(s):
    d = json.loads(CLASSICAL[s].read_text())
    out = {}
    for m in ("xz -9e", "paq8px -8L"):
        b = sum(f["bytes"] for f in d["files"].values()); c = sum(f["methods"][m]["bytes"] for f in d["files"].values())
        z = sum(f["methods"][m]["zip_s"] for f in d["files"].values()); u = sum(f["methods"][m]["unzip_s"] for f in d["files"].values())
        out[m] = dict(ratio=b / c, zip=z / b * 1e6, unzip=u / b * 1e6)
    return out


def fmt(x, nd=2):
    return "-" if x is None else f"{x:.{nd}f}" if x < 100 else f"{x:,.0f}"


def main():
    rows = ["| tool | set | ratio (pooled) | ratio gm | ratio w/o side files | zip s/MB | unzip s/MB | zip s/GB | unzip s/GB | exact | exact w/o whitespace | files ok |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    status, cpu = {}, 0.0
    for tool, tag in RUNS:
        name = tool + tag
        st = status.setdefault(tool, {})
        for s in SETS:
            f = R / tool / f"{s}{tag}.json"
            key = s + tag
            if not f.exists():
                st[key] = dict(status="not run", **({"reason": REASON[(name, "*", "notrun")]} if (name, "*", "notrun") in REASON else {}))
                continue
            d = json.loads(f.read_text())
            cpu += d.get("cpu_s", 0) or 0
            errs = {k: v["error"][-300:] for k, v in d["files"].items() if "error" in v}
            ok = d.get("n_files", 0)
            run_reason = REASON.get((name, s, "run")) or REASON.get((name, "*", "run"))
            if not ok:
                st[key] = dict(status="cannot run", reason=run_reason or "every input failed", errors=errs)
                rows.append(f"| {name} | {s} | - | - | - | - | - | - | - | - | - | 0/{len(d['files'])} |")
                continue
            ex = d.get("roundtrip")
            ent = dict(status="done" if d.get("done") else "partial", ratio_pooled=d["ratio_pooled"], roundtrip=ex,
                       roundtrip_nows=d.get("roundtrip_nows"), files_ok=f"{ok}/{len(d['files'])}")
            if ex is not True:
                ent["roundtrip_note"] = (REASON.get((name, s, "unzip")) or REASON.get((name, "*", "unzip"))
                                         or "decoder output differs from the input: " + ", ".join(
                                             f"{k} {v.get('lines_equal', '?')} lines equal" for k, v in d["files"].items()
                                             if v.get("roundtrip") is False))
            if errs:
                ent["errors"] = errs
            if (name, s, "note") in REASON:
                ent["note"] = REASON[(name, s, "note")]
            st[key] = ent
            exs = "n/a" if ex is None else "y" if ex else "n"
            nws = "n/a" if d.get("roundtrip_nows") is None else "y" if d["roundtrip_nows"] else "n"
            if ex is False:
                nexact = sum(v.get("roundtrip") is True for v in d["files"].values() if "error" not in v)
                exs = f"n ({nexact}/{ok})"
            rows.append(f"| {name} | {s} | {fmt(d['ratio_pooled'])} | {fmt(d['ratio_gm'])} | {fmt(d['ratio_archive_pooled'])} | {fmt(d['zip_s_per_MB'], 3)} | "
                        f"{fmt(d['unzip_s_per_MB'], 3)} | {fmt(d['zip_s_per_GB'])} | {fmt(d['unzip_s_per_GB'])} | {exs} | {nws} | {ok}/{len(d['files'])} |")
    for s in SETS:
        for m, v in classical(s).items():
            rows.append(f"| ({m}) | {s} | {fmt(v['ratio'])} | | | {fmt(v['zip'], 3)} | {fmt(v['unzip'], 3)} | {fmt(v['zip'] * 1e3)} | {fmt(v['unzip'] * 1e3)} | y | | |")
    for tool, st in status.items():
        (R / tool / "status.json").write_text(json.dumps(st, indent=1) + "\n")
    print("\n".join(rows))
    print(f"\ntotal tool CPU time (zip + unzip wall, one input at a time): {cpu / 3600:.3f} h")


if __name__ == "__main__":
    main()
