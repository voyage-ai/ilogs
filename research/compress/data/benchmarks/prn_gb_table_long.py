"""Per-GB J table of the long-window release candidate ilogs-gpu-v21-cand-v7l (ilogs-gpu-v21-cand-long-window on the v7l_lr6 model
plus final-eng-xz's archive options) against a same-job ilogs-gpu-v21-cand-long-window, at 8K / 16K / 32K segments, on the same
per-GB estimator and sets as the long-window points of prn_gb_table_v21_full.json (long_bench_table.gb_points: Table 1's t1_enwik8 /
t1_pairlogs + the 64 MB rate runs of the same job; Fig. 2a weights; the long-window model fills its slots at 8K-32K, so every
segment length takes its steady rate from its own 64 MB run). Mirrors prn_gb_table.py --final (the short-window candidate): per
version, the bench's own (last) t1 row of each job, the first rate row; also Fig. 1's Loghub view (long_bench_table.loghub_points,
t1_loghub + rate_loghub of the same jobs) and the 10 MB view (long_bench_table.MB10). Each row also against the earlier
long-window curve (prn_gb_table_v21_full.json, v21lw: jobs 2684636-38).
Jobs: slurm_scripts/il01b_prn_gb.sh MODE=r2 CANDS=ilogs-gpu-v21-cand-v7l CTRL=ilogs-gpu-v21-cand-long-window ARM=64/192/mk
NOREP=1 HELD="t1_loghub rate_loghub", one H100 per segment length.
Run: .venv/bin/python data/benchmarks/prn_gb_table_long.py JOB [JOB ...]  -> data/benchmarks/results/v15_gb/prn_gb_table_v21_final_long.json"""
import json, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import long_bench_table as L  # noqa: E402

VERS = {"ilogs-gpu-v21-cand-long-window": "v21lw", "ilogs-gpu-v21-cand-v7l": "v21v7l"}
CAND, CTRL = "v21v7l", "v21lw"
OUT = Path("data/benchmarks/results/v15_gb/prn_gb_table_v21_final_long.json")
jobs = {a for a in sys.argv[1:] if not a.startswith("--")}


def _rows(f):  # skip a line another running job is still writing
    for l in open(f):
        try:
            yield json.loads(l)
        except json.JSONDecodeError:
            pass


GBRES = L.GBRES
R = list(_rows(GBRES))
keep = [r for r in R if r.get("version") not in VERS]
mine = [r for r in R if r.get("version") in VERS and r.get("job") in jobs]
res, mb10 = {}, {}
for ver, name in VERS.items():  # one version at a time: gb_points pairs a t1 row with the first rate row of the same job and arm
    last = {}
    for r in (x for x in mine if x["version"] == ver and " [" not in x["arm"]):
        k = (r["job"], r["set"])
        if r["set"].startswith("t1_"):
            last[k] = r  # the bench's own t1 row (the last), not the smoke zips
        else:
            last.setdefault(k, r)
    tmp = Path(tempfile.mkdtemp()) / "bench.jsonl"
    tmp.write_text("".join(json.dumps(r) + "\n" for r in keep + list(last.values())))
    L.GBRES = tmp
    L.NEWGB = [("prn", "GB archive", name, "#000", [ver])]
    L.MB10_KINDS.add("prn"); L.MB10.clear()
    for (kind, lab), d in L.gb_points(L.load_v15()).items():
        if kind != "prn" or len(d) < 2:
            continue
        seg = int(lab.split()[-1][:-1]) * 1024
        r, z, u = L.wmean(d)
        res[(name, seg)] = dict(ratio=r, zip_min=z / 60, unzip_min=u / 60, J=(1.2 * z + u) / 60, exact=all(x[3] for x in d.values()),
                                parts={p: list(v) for p, v in d.items()})
        m = L.MB10.get((kind, lab), {})
        if len(m) >= 2:
            r10, z10, u10 = L.wmean(m)
            mb10[f"{name} {seg}"] = dict(ratio=r10, zip_s=z10, unzip_s=u10, exact=all(x[3] for x in m.values()), parts={p: list(v) for p, v in m.items()})
    # Fig. 1 Loghub view: per-GB estimate as long_bench_table.loghub_points (rate row matched by job, arm and version)
    L.LOGHUB_SER = ((name, ver, "", "diamond"),)
    L.JOIN[name] = ("x", 1, (8192, 32768))
    for sg, v in sorted(L.loghub_points().get(name, {}).items()):
        res.setdefault(("loghub", name), {})[sg] = dict(ratio=v["ratio"], zip_s_per_gb=v["zip"], unzip_s_per_gb=v["unzip"],
                                                       J=(1.2 * v["zip"] + v["unzip"]) / 60, exact=v["ok"], jobs=v["jobs"])
L.GBRES = GBRES

prev = {o["segment"]: o for o in json.loads(Path("data/benchmarks/results/v15_gb/prn_gb_table_v21_full.json").read_text())["rows"] if o["model"] == "v21lw"}
rows = []
print(f"{'model':7} {'seg':>6} {'ratio':>17} {'zip min':>15} {'unzip min':>15} {'J':>16} exact | earlier v21lw curve")
for seg in sorted({s for n, s in res if n in VERS.values()}):
    for name in VERS.values():
        o = res.get((name, seg))
        if not o:
            continue
        o = dict(model=name, segment=seg, **o)
        c = res.get((CTRL, seg))
        line = f"{name:7} {seg:>6} {o['ratio']:7.3f}"
        if name == CAND and c:
            o["vs_control"] = dict(ratio_d=o["ratio"] / c["ratio"] - 1, zip_d=o["zip_min"] / c["zip_min"] - 1, unzip_d=o["unzip_min"] / c["unzip_min"] - 1,
                                   J_d=o["J"] / c["J"] - 1, J_abs_d=o["J"] - c["J"])
            v = o["vs_control"]
            line += (f" ({100 * v['ratio_d']:+5.2f}%) {o['zip_min']:6.2f} ({100 * v['zip_d']:+5.1f}%) {o['unzip_min']:6.2f} ({100 * v['unzip_d']:+5.1f}%)"
                     f" {o['J']:7.2f} ({100 * v['J_d']:+5.1f}%)")
        else:
            line += f" {'':9} {o['zip_min']:6.2f} {'':9} {o['unzip_min']:6.2f} {'':9} {o['J']:7.2f} {'':9}"
        p = prev.get(seg)
        if p:
            o["vs_earlier_v21lw"] = dict(ratio=p["ratio"], J=p["J"], ratio_d=o["ratio"] / p["ratio"] - 1, J_d=o["J"] / p["J"] - 1)
            line += f" {o['exact']} | {p['ratio']:.3f} J {p['J']:.2f}"
        print(line)
        rows.append(o)
lh = {n: res.get(("loghub", n), {}) for n in VERS.values()}
print("\nLoghub (per-GB estimate, Fig. 1 Loghub view):")
for sg in sorted(lh[CAND]):
    c, x = lh[CAND][sg], lh[CTRL].get(sg)
    print(f"  {sg:>6}: v7l {c['ratio']:.3f} J {c['J']:.2f}" + (f" ({100 * (c['ratio'] / x['ratio'] - 1):+.2f}%, J {100 * (c['J'] / x['J'] - 1):+.1f}%) | long-window {x['ratio']:.3f} J {x['J']:.2f}" if x else ""))
print("\nOne 10 MB archive (Fig. 1 / 2a 10 MB view; weighted 1/4 enwik8 + 3/4 PairLogs):")
for k, v in mb10.items():
    print(f"  {k:14} ratio {v['ratio']:.3f} zip {v['zip_s']:.1f} s unzip {v['unzip_s']:.1f} s exact {v['exact']}")
OUT.write_text(json.dumps(dict(jobs=sorted(jobs), candidate="ilogs-gpu-v21-cand-v7l", control="ilogs-gpu-v21-cand-long-window",
                               rows=rows, loghub=lh, mb10=mb10), indent=1) + "\n")
print("wrote", OUT)
