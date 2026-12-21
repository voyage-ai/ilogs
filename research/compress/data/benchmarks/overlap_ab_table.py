"""Per-GB table of the overlap-lever A/B jobs (slurm_scripts/il01b_overlap_ab.sh; plan
data/benchmarks/results/fable_linux_overlap_plan.md): one row per (arm, segment), arms = the env-flag tags of the job (rows tagged
"[ov-<tag>]" in data/benchmarks/results/v15_gb/bench.jsonl). Same estimator as data/benchmarks/prn_gb_table.py --r2 --r128
(long_bench_table.gb_points / wmean, calibrations ZIP_CAL / UNZIP_CAL, Fig. 2a weights): at 4K the PairLogs steady rate is the
98 MiB run ("[t128-ov-<tag>]"), 16K takes the steady rate of the same arm at 4K and its own drain, capture and CPU per byte.
Computed per rate replicate (A = first run of each rate set, B = the reversed-order rerun); the table shows B (warm) and the
mean of A and B. Also prints every archive sha per (set, segment, arm) and whether all arms agree, and the held-out code set's
(xcode) raw zip / unzip seconds. Writes data/benchmarks/results/overlap_ab/<jobs>.json.
Run: .venv/bin/python data/benchmarks/overlap_ab_table.py JOB [JOB ...]"""
import json, re, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import long_bench_table as L  # noqa: E402

jobs = [a for a in sys.argv[1:] if not a.startswith("--")]
ARM0 = "gb48/128/marker"


def _rows(f):
    for l in open(f):
        try:
            yield json.loads(l)
        except json.JSONDecodeError:
            pass


R = list(_rows(L.GBRES))
mine = [r for r in R if r.get("job") in jobs and re.search(r"\[(t128-)?ov-[\w.+-]+\]$", r["arm"])]
keep = [r for r in R if r.get("version") != "ilogs-gpu-v20" or r.get("job") not in jobs]
tags = []
for r in mine:
    t = re.search(r"ov-([\w.+-]+)\]$", r["arm"])[1]
    r["_tag"], r["_t128"] = t, "[t128-" in r["arm"]
    if t not in tags:
        tags.append(t)
L._varm = lambda ver: ARM0  # noqa: E731  (pseudo versions below)

# sha agreement per (set, segment): every arm's archives must be byte-identical
sha = {}
for r in mine:
    sha.setdefault((r["set"], r["segment"], r["mb"]), {}).setdefault(r["_tag"], set()).add(r.get("sha"))
print("sha per (set, segment, MB): arm -> shas")
sha_ok = True
for k, d in sorted(sha.items(), key=str):
    allv = set().union(*d.values())
    ok = len(allv) == 1
    sha_ok &= ok
    print(f"  {k[0]:14} {k[1]:>6} {k[2]:>5} {'SAME' if ok else 'DIFF'} {dict((t, sorted(v)) for t, v in d.items())}")
rt_ok = all(r["roundtrip"] for r in mine)
print("all round trips exact:", rt_ok, f"({len(mine)} runs)")


def compute(rep):
    res = {}
    for tag in tags:
        ver = f"ov#{tag}"
        rows, last = [], {}
        mt = [x for x in mine if x["_tag"] == tag]
        for r in mt:
            r = dict(r, version=ver, arm=ARM0, job=f"{r['job']}-{r['segment']}")  # gb_points pairs t1 and rate rows by job + arm
            if r["_t128"]:
                if r["segment"] != 4096:
                    continue
                k = (r["job"], "rate_pairlogs128")
            else:
                k = (r["job"], r["segment"], r["set"])
            if r["set"].startswith("t1_"):
                last.setdefault(k, r)
            elif r["set"].startswith("rate_"):
                last.setdefault(k, []).append(r)
        sel = {}
        for k, v in last.items():
            sel[k] = v if isinstance(v, dict) else (v[min(rep, len(v) - 1)])
        for k in [k for k in sel if k[1] == "rate_pairlogs128"]:
            b = sel.pop(k)
            k64 = (k[0], 4096, "rate_pairlogs")  # k[0] is already "<job>-4096"
            if k64 in sel:
                x = sel[k64]
                sel[k64] = dict(x, unzip_stats=b["unzip_stats"], unzip_s=x["unzip_s"] - x["unzip_stats"]["unzip_gpu_s"] + b["unzip_stats"]["unzip_gpu_s"])
        tmp = Path(tempfile.mkdtemp()) / "bench.jsonl"
        tmp.write_text("".join(json.dumps(r) + "\n" for r in keep + list(sel.values())))
        L.GBRES = tmp
        L.NEWGB = [("ov", "GB archive", ver, "#000", [ver])]
        for (kind, lab), d in L.gb_points(L.load_v15()).items():
            if kind != "ov" or len(d) < 2:
                continue
            seg = int(lab.split()[-1][:-1]) * 1024
            r, z, u = L.wmean(d)
            res[(tag, seg)] = (r, z / 60, u / 60, all(x[3] for x in d.values()), {p: list(v) for p, v in d.items()})
    return res


A, B = compute(0), compute(1)
out = []
print(f"\n{'arm':12} {'seg':>6} {'ratio':>7} {'zip min/GB':>18} {'unzip min/GB':>18} {'J (B)':>15} {'J (mean A,B)':>15}")
for seg in sorted({s for _, s in B}):
    ref = B.get((tags[0], seg)); refA = A.get((tags[0], seg))
    for tag in tags:
        b, a = B.get((tag, seg)), A.get((tag, seg))
        if not b:
            continue
        J, Jm = 1.2 * b[1] + b[2], (1.2 * b[1] + b[2] + (1.2 * a[1] + a[2] if a else 1.2 * b[1] + b[2])) / 2
        line = f"{tag:12} {seg:>6} {b[0]:7.3f}"
        if ref and tag != tags[0]:
            J0 = 1.2 * ref[1] + ref[2]
            J0m = (J0 + (1.2 * refA[1] + refA[2] if refA else J0)) / 2
            line += (f" {b[1]:6.2f} ({100 * (b[1] / ref[1] - 1):+5.1f}%) {b[2]:6.2f} ({100 * (b[2] / ref[2] - 1):+5.1f}%)"
                     f" {J:6.2f} ({100 * (J / J0 - 1):+5.2f}%) {Jm:6.2f} ({100 * (Jm / J0m - 1):+5.2f}%)")
        else:
            line += f" {b[1]:6.2f} {'':9} {b[2]:6.2f} {'':9} {J:6.2f} {'':9} {Jm:6.2f}"
        print(line, "exact" if b[3] else "NOT EXACT")
        out.append(dict(arm=tag, segment=seg, ratio=b[0], zip_min=b[1], unzip_min=b[2], J=J, J_meanAB=Jm, exact=b[3], parts=b[4],
                        A=dict(zip_min=a[1], unzip_min=a[2], J=1.2 * a[1] + a[2]) if a else None))
xc = {}
for r in mine:
    if r["set"] == "xcode":
        xc.setdefault((r["segment"], r["_tag"]), []).append((round(r["zip_s"], 2), round(r["unzip_s"], 2)))
if xc:
    print("\nxcode (held-out code, ~28 MB, one archive; seconds, model load excluded): segment arm -> (zip, unzip)")
    for k, v in sorted(xc.items()):
        print(" ", k, v)
o = Path("data/benchmarks/results/overlap_ab"); o.mkdir(parents=True, exist_ok=True)
(o / f"{'_'.join(jobs)}.json").write_text(json.dumps(dict(jobs=jobs, tags=tags, sha_same=sha_ok, roundtrip=rt_ok, rows=out,
                                                         sha={f"{k[0]}|{k[1]}|{k[2]}": {t: sorted(v) for t, v in d.items()} for k, d in sha.items()},
                                                         xcode={f"{k[0]}|{k[1]}": v for k, v in xc.items()}), indent=1))
