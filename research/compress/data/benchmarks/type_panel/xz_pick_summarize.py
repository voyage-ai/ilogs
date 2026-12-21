"""xz pick gate (2026-12-13): ilogs-gpu-v21-cand-final-eng-xz against a same-job ilogs-gpu-v21-cand-final-eng control.

    python data/benchmarks/type_panel/xz_pick_summarize.py   # reads xz_pick_dev.json, xz_pick_stress.json (fin_bench.py runs)
                                                            # writes data/benchmarks/results/type_panel/xz_pick.json

Per file: ratio = input / archive bytes; J = 1.2 x zip + unzip (warm wall seconds, mean of the two order-balanced reps per arm,
order C A A C), in minutes per GB. Per type: ratio change = geometric mean over the type's files (input > 0) of the per-file
ratio change; J = (1.2 x sum zip + sum unzip) / type bytes. DEV files below api.SMALL (64 KiB) were not rerun: the xz pick does
not reach them (same code path), so both arms get the control's archive and the fin_panel.json final-eng times.
Header: the arm's coder name is 3 bytes longer ("-xz"; both names are unregistered, so written in full), which is not part of
the method, so the arm is scored with the control's header (archive bytes - 3, as with xz_pick in final-eng's own entry);
the raw bytes are kept as raw_archive_bytes, and ref files are compared by frames_sha (archive without the header).
Gate (fixed before the runs): no type ratio below -0.2%, type-mean J change <= +1%, ratio up on at least one DEV type or stress
input, every round trip exact, every arm deterministic.
"""
import json
from pathlib import Path

RES = Path(__file__).absolute().parents[3] / "data/benchmarks/results/type_panel"
C, A = "ilogs-gpu-v21-cand-final-eng", "ilogs-gpu-v21-cand-final-eng-xz"
TYPES = ["code", "json", "csv", "multiling", "logs", "docs", "chat", "binary", "repetitive", "minified", "short", "ref"]


def mean(x):
    return sum(x) / len(x)


HDR = len(A) - len(C)


def arm(r, n, hdr=0):
    b = r["archive_bytes"] - hdr
    return dict(archive_bytes=b, raw_archive_bytes=r["archive_bytes"], frames_sha=r.get("frames_sha"), zip_s=mean(r["zip_s"]), unzip_s=mean(r["unzip_s"]),
                exact=all(r["exact"]), deterministic=len(set(r["sha"])) == 1, ratio=n / max(1, b),
                picked=bool(r.get("xz_pick", {}).get("picked")), pick=r.get("xz_pick"))


def jmin(z, u, n):
    return (1.2 * z + u) / max(n, 1) * 1e9 / 60


def summarize(fn, base=None):
    d = json.loads((RES / fn).read_text())
    files = {}
    for f, r in d["files"].items():
        files[f] = dict(type=r["type"], bytes=r["bytes"], control=arm(r["arms"][C], r["bytes"]), arm=arm(r["arms"][A], r["bytes"], HDR),
                        measured=True)
        if "xz" in r:
            x = r["xz"]
            files[f]["xz"] = dict(ratio=r["bytes"] / max(1, x["archive_bytes"]), zip_s=x["zip_s"], unzip_s=x["unzip_s"], exact=x["exact"])
    for f, r in (base or {}).items():  # files the xz pick cannot reach: control archive and times for both arms
        if f not in files:
            c = dict(archive_bytes=r["arms"][C]["archive_bytes"], zip_s=mean(r["arms"][C]["zip_s"]), unzip_s=mean(r["arms"][C]["unzip_s"]),
                     exact=all(r["arms"][C]["exact"]), deterministic=True, ratio=r["bytes"] / max(1, r["arms"][C]["archive_bytes"]), picked=False)
            files[f] = dict(type=r["type"], bytes=r["bytes"], control=c, arm=dict(c), measured=False)
    types = {}
    for t in sorted({v["type"] for v in files.values()}, key=lambda t: TYPES.index(t) if t in TYPES else 99):
        fs = [v for v in files.values() if v["type"] == t]
        pos = [v for v in fs if v["bytes"] > 0]
        g = 1.0
        for v in pos:
            g *= v["control"]["archive_bytes"] / max(1, v["arm"]["archive_bytes"])
        nb = sum(v["bytes"] for v in fs)
        jc = jmin(sum(v["control"]["zip_s"] for v in fs), sum(v["control"]["unzip_s"] for v in fs), nb)
        ja = jmin(sum(v["arm"]["zip_s"] for v in fs), sum(v["arm"]["unzip_s"] for v in fs), nb)
        types[t] = dict(files=len(fs), measured=sum(v["measured"] for v in fs), mb=nb / 1e6, picked=sum(v["arm"]["picked"] for v in fs),
                        ratio_c=nb / sum(v["control"]["archive_bytes"] for v in fs), ratio_a=nb / sum(v["arm"]["archive_bytes"] for v in fs),
                        ratio_d=g ** (1 / max(1, len(pos))) - 1, J_c=jc, J_a=ja, J_d=ja / jc - 1,
                        zip_d=sum(v["arm"]["zip_s"] for v in fs) / sum(v["control"]["zip_s"] for v in fs) - 1,
                        exact=all(v["control"]["exact"] and v["arm"]["exact"] for v in fs),
                        deterministic=all(v["control"]["deterministic"] and v["arm"]["deterministic"] for v in fs))
    return dict(jobs=sorted({r["job"] for r in d["runs"]}), runs=d["runs"], files=files, types=types)


def main():
    out = {}
    if (RES / "xz_pick_dev.json").exists():
        panel = json.loads((RES / "fin_panel.json").read_text())["files"]
        out["dev"] = summarize("xz_pick_dev.json", panel)
        T = {t: v for t, v in out["dev"]["types"].items() if t in TYPES[:11]}  # the 11 gate types (ref = Table 1 inputs, reported)
        jd = mean([v["J_d"] for v in T.values()])
        gate = {"no type ratio below -0.2%": all(v["ratio_d"] >= -0.002 for v in T.values()),
                "type-mean J change <= +1%": jd <= 0.01,
                "every round trip exact": all(v["exact"] for v in out["dev"]["types"].values()),
                "deterministic": all(v["deterministic"] for v in out["dev"]["types"].values()),
                "ref (Table 1 inputs) frames unchanged": all(v["control"]["frames_sha"] == v["arm"]["frames_sha"]
                                                                for v in out["dev"]["files"].values() if v["type"] == "ref")}
        out["dev"]["type_mean_J_d"] = jd
        out["dev"]["type_mean_ratio_d"] = mean([v["ratio_d"] for v in T.values()])
    if (RES / "xz_pick_stress.json").exists():
        out["stress"] = summarize("xz_pick_stress.json")
    if "dev" in out:
        up = any(v["ratio_d"] > 0 for v in T.values()) or any(v["arm"]["archive_bytes"] < v["control"]["archive_bytes"]
                                                               for v in out.get("stress", {}).get("files", {}).values())
        gate["ratio up on a DEV type or a stress input"] = up
        if "stress" in out:
            gate["stress exact"] = all(v["control"]["exact"] and v["arm"]["exact"] for v in out["stress"]["files"].values())
        out["gate"] = gate
        out["verdict"] = "PASS" if all(gate.values()) else "FAIL"
    (RES / "xz_pick.json").write_text(json.dumps(out, indent=1) + "\n")
    for k in ("dev", "stress"):
        if k not in out:
            continue
        print(f"== {k} (jobs {out[k]['jobs']})")
        for t, v in out[k]["types"].items():
            print(f"{t:11s} files {v['files']:3d} ({v['measured']:3d} run) picked {v['picked']:2d}  ratio {v['ratio_c']:9.3f} -> {v['ratio_a']:9.3f} "
                  f"(geo {100 * v['ratio_d']:+.2f}%)  J {v['J_c']:7.1f} -> {v['J_a']:7.1f} ({100 * v['J_d']:+.1f}%)  zip {100 * v['zip_d']:+.1f}%  exact {v['exact']} det {v['deterministic']}")
        for f, v in out[k]["files"].items():
            if v["arm"]["picked"] or "xz" in v:
                x = v.get("xz")
                print(f"   {f:40s} model {v['control']['ratio']:8.2f} ({v['control']['zip_s']:.2f}/{v['control']['unzip_s']:.2f} s)  "
                      f"arm {v['arm']['ratio']:8.2f} ({v['arm']['zip_s']:.2f}/{v['arm']['unzip_s']:.2f} s)" +
                      (f"  xz {x['ratio']:8.2f} ({x['zip_s']:.2f}/{x['unzip_s']:.2f} s)" if x else "") + f"  pick {v['arm'].get('pick')}")
    if "gate" in out:
        print(f"type-mean ratio {100 * out['dev']['type_mean_ratio_d']:+.2f}%, J {100 * out['dev']['type_mean_J_d']:+.2f}%")
        for g, ok in out["gate"].items():
            print(f"  {g}: {'PASS' if ok else 'FAIL'}")
        print(out["verdict"])


if __name__ == "__main__":
    main()
