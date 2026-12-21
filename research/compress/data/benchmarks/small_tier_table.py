"""Tables of the small-input probe (data/benchmarks/small_tier_probe.py results in results/small_tier/): per size tier (1 MB: pl1m_*,
e81m_*; 10 MB: pl10, e810) and config, the Fig. 2a weighting (PairLogs 3/4, enwik8 1/4; ratio weighted geometric mean of the
part's geometric mean over its inputs, times weighted means) of ratio, zip and unzip seconds (warm process, model load excluded),
J = 1.2 zip + unzip, against base; also fresh-process rows. Writes results/small_tier/summary.json and prints the tables.
Run: python data/benchmarks/small_tier_table.py [JOB ...] (sweep jobs to use; default all, latest file per set and config)"""
import glob, json, math, sys
from collections import defaultdict
from pathlib import Path

R = Path(__file__).resolve().parent / "results/small_tier"
W = {"pl": 0.75, "e8": 0.25}
TIERS = {"1MB": lambda s: "1m_" in s, "10MB": lambda s: s in ("pl10", "e810"),
         **{k: (lambda k: lambda s: s[2:] == k)(k) for k in ("1e6", "2e6", "4e6", "1e7", "32e6")}}  # exact-size cuts (bytes)


def load(kind, jobs):
    rows = {}
    for f in sorted(glob.glob(str(R / f"{kind}_*.json"))):
        d = json.loads(Path(f).read_text())
        if jobs and str(d.get("job")) not in jobs:
            continue
        rows.setdefault((d["set"], d["cfg"]), []).append(d)
    return rows


def wsum(per):
    """per: {part: [(ratio, zip, unzip), ..]} -> weighted (ratio, zip, unzip)"""
    out, ws = [0.0, 0.0, 0.0], 0.0
    for p, xs in per.items():
        w = W[p]; ws += w
        out[0] += w * sum(math.log(x[0]) for x in xs) / len(xs)
        out[1] += w * sum(x[1] for x in xs) / len(xs)
        out[2] += w * sum(x[2] for x in xs) / len(xs)
    return math.exp(out[0] / ws), out[1] / ws, out[2] / ws


def sweep_table(jobs):
    rows = load("sweep", jobs)
    res = {}
    for tier, f in TIERS.items():
        by = defaultdict(lambda: defaultdict(list))
        sets = sorted({s for s, _ in rows if f(s)})
        for (s, c), ds in rows.items():
            if f(s):
                d = ds[-1]
                assert d["roundtrip"], (s, c)
                # unzip without graph capture: in one warm process a config's first new row-bucket shapes JIT-compile inside the
                # capture (up to 75 s); fresh processes on a warm Triton cache do not pay that (fresh rows below)
                by[c][s[:2]].append((d["ratio"], d["zip_s"], d["unzip_s"] - (d["ustats"].get("capture_s") or 0)))
        cfgs = {c: per for c, per in by.items() if sum(len(v) for v in per.values()) == len(sets)}  # configs run on every set
        if "base" not in cfgs:
            continue
        b = wsum(cfgs["base"])
        res[tier] = {}
        print(f"\n{tier} ({', '.join(sets)}): ratio, zip s, unzip s (excl. capture), J; diff vs base")
        for c, per in sorted(cfgs.items(), key=lambda kv: 1.2 * wsum(kv[1])[1] + wsum(kv[1])[2]):
            r, z, u = wsum(per)
            J, Jb = 1.2 * z + u, 1.2 * b[1] + b[2]
            res[tier][c] = dict(ratio=r, zip_s=z, unzip_s=u, J=J, d_ratio_pct=100 * (r / b[0] - 1), d_J=J - Jb)
            print(f"  {c:18s} {r:7.3f} ({100 * (r / b[0] - 1):+5.1f}%)  zip {z:6.2f} ({z - b[1]:+5.2f})  unzip {u:6.2f} ({u - b[2]:+6.2f})  J {J:6.2f} ({J - Jb:+6.2f})")
    return res


def fresh_table(jobs):
    rows = defaultdict(list)
    for f in sorted(glob.glob(str(R / "fresh_*.json"))):
        d = json.loads(Path(f).read_text())
        if jobs and str(d.get("job")) not in jobs:
            continue
        rows[(d["role"], "cold" if d["cold"] else "warm", d["set"], d["cfg"], d["job"])].append(d)
    out = {}
    print("\nfresh processes: median end-to-end s (n), call s, import s, init s")
    for k, ds in sorted(rows.items()):
        med = lambda xs: sorted(xs)[len(xs) // 2]  # noqa: E731
        e = med([d["end_to_end_s"] for d in ds]); c = med([d["call_s"] for d in ds])
        im = med([sum(d["imports"].values()) for d in ds]); it = med([d["init"]["total"] for d in ds])
        ok = all(d.get("roundtrip", True) for d in ds)
        out["|".join(map(str, k))] = dict(n=len(ds), end_to_end_s=e, call_s=c, import_s=im, init_s=it, roundtrip=ok, ratio=ds[0]["ratio"], sha=ds[0]["sha"])
        print(f"  {' '.join(map(str, k)):45s} e2e {e:6.2f} (n={len(ds)}) call {c:6.2f} imp {im:5.2f} init {it:5.2f} ratio {ds[0]['ratio']:.3f} {ds[0]['sha']} {'ok' if ok else 'FAIL'}")
    return out


def fresh_tiers(jobs, ref="base_old", cold=False):
    """fresh-process A/B: per tier and config, the weighted (Fig. 2a) median end-to-end zip and unzip seconds (process launch to
    result, warm Triton cache), call seconds, ratio, J = 1.2 zip + unzip, against ref"""
    rows = defaultdict(list)
    for f in sorted(glob.glob(str(R / "fresh_*.json"))):
        d = json.loads(Path(f).read_text())
        if (jobs and str(d.get("job")) not in jobs) or d["cold"] != cold:
            continue
        rows[(d["set"], d["cfg"], d["role"])].append(d)
    med = lambda xs: sorted(xs)[len(xs) // 2]  # noqa: E731
    out = {}
    for tier, f in TIERS.items():
        cfgs = sorted({c for s, c, _ in rows if f(s)})
        res = {}
        for c in cfgs:
            for key in ("end_to_end_s", "call_s"):
                per = defaultdict(list)
                for s in sorted({s for s, c2, _ in rows if f(s) and c2 == c}):
                    z, u = rows.get((s, c, "zip")), rows.get((s, c, "unzip"))
                    if z and u:
                        assert all(d["roundtrip"] for d in u), (s, c)
                        per[s[:2]].append((z[0]["ratio"], med([d[key] for d in z]), med([d[key] for d in u])))
                if per:
                    r, zz, uu = wsum(per)
                    res.setdefault(c, {})[key] = dict(ratio=r, zip_s=zz, unzip_s=uu, J=1.2 * zz + uu,
                                                      n=min(len(rows[(s, c, "unzip")]) for s in {s for s, c2, _ in rows if f(s) and c2 == c}))
        r0 = ref if ref in res else "base" if "base" in res else None  # v20 runs have no base_old arm
        if r0 is None:
            continue
        out[tier] = res
        b = res[r0]["end_to_end_s"]
        print(f"\nfresh A/B {tier} ({'cold' if cold else 'warm'} caches): end-to-end (call) seconds, weighted; diff vs {r0}")
        for c, v in sorted(res.items(), key=lambda kv: kv[1]["end_to_end_s"]["J"]):
            e, cl = v["end_to_end_s"], v["call_s"]
            print(f"  {c:10s} ratio {e['ratio']:7.3f} ({100 * (e['ratio'] / b['ratio'] - 1):+5.1f}%)  zip {e['zip_s']:6.2f} ({e['zip_s'] - b['zip_s']:+6.2f}) [{cl['zip_s']:5.2f}]"
                  f"  unzip {e['unzip_s']:6.2f} ({e['unzip_s'] - b['unzip_s']:+6.2f}) [{cl['unzip_s']:5.2f}]  J {e['J']:6.2f} ({e['J'] - b['J']:+6.2f})  n={e['n']}")
    return out


if __name__ == "__main__":
    jobs = set(sys.argv[1:])
    s = sweep_table(jobs)
    f = fresh_table(jobs)
    ft = fresh_tiers(jobs)
    fc = fresh_tiers(jobs, cold=True)
    (R / "summary.json").write_text(json.dumps(dict(sweep=s, fresh=f, fresh_tiers=ft, fresh_tiers_cold=fc), indent=1))
