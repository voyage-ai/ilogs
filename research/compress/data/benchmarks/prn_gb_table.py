"""Per-GB table of the pruned-model candidates (ilogs-gpu-v20-p13-cand / -p12-cand) against the ilogs-gpu-v19.10 control run in
the same jobs (slurm_scripts/il01b_prn_gb.sh). Uses data/benchmarks/long_bench_table.py's gb_points / wmean on
bench.jsonl restricted, for these three versions, to the given jobs; each job ran the 64 MB rate sets twice, so the table is
computed once per rate replicate (A = first run, B = second; A of the first version in a job includes cold JIT) and\nthe times of B are used (A shown for reference). J = 1.2 x zip + unzip (min per GB).
--r128: at 4K the PairLogs rate run is the 128 MB one tagged "[t128-...]" in the given jobs (its unzip GPU stats only: zip and CPU per byte stay on the
64 MB run; the 64 MB run leaves the pruned models little or no steady phase at 4K; 8K and 16K take their steady rate from 4K as gb_points does). --nmix: v19.11 and the -nmix candidates. --r2: round 2 (LR 1.2e-4 re-heals) against v19.11 and v19.10.
Run: .venv/bin/python data/benchmarks/prn_gb_table.py [--nmix] [--r128] [--v21 | --full | --final | --v211] JOB [JOB ...]"""
import json, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import long_bench_table as L  # noqa: E402

NMIX, R128, R2, R3 = "--nmix" in sys.argv, "--r128" in sys.argv, "--r2" in sys.argv, "--r3" in sys.argv
# --r3: ilogs-gpu-v20 (= ilogs-gpu-v20-p13lr4-cand with a 16K default; the bench sets the segment) at 512 / 1K / 32K against
# v19.11; 32K takes its steady rate from 4K (gb_points), i.e. from the round-2 4K job 2679809 (its p13lr4 rows count as v20;
# its v19.11 rows give the control's 32K steady rate)
V21 = "--v21" in sys.argv  # v21 candidates (v6-13L heal at 22.5K / 30K steps) against a same-job ilogs-gpu-v20.2
FULL = "--full" in sys.argv  # full v21 curve: w53b on v20.3 rules (short windows) + the long-window model on v20.3 rules
# --final: the release candidate ilogs-gpu-v21-cand-v7s (final-eng-xz on the v7s_lr12 model) against a same-job
# ilogs-gpu-v21-cand-final-eng-xz, 512 to 32K (32K takes its steady rate from the 4K job, as gb_points does), each row also
# against the reference curve (w53b-v203: prn_gb_table_v21_full.json at 512 / 1K / 2K / 32K, w53b at 4K-16K from
# prn_gb_table_v21.json, whose v20.3 rules write v20.2's bytes on these sets) -> prn_gb_table_v21_final.json
FINAL = "--final" in sys.argv
# --v211: ilogs-gpu-v21.1 (batched mixture probe) against a same-job ilogs-gpu-v21 (slurm_scripts/il01b_v211_gb.sh), the
# --final layout and estimator; reference curve = the v21 release rows of prn_gb_table_v21_final.json -> prn_gb_table_v21_1.json
V211 = "--v211" in sys.argv
FINAL = FINAL or V211
CAND, CTRL = ("v21.1", "v21") if V211 else ("v21v7s", "v21fx")
R2 = R2 or R3 or V21 or FULL or FINAL
REF = {"v21w53b": "v20.2", "v21lw": "v19.9lw"} if FULL else {CAND: CTRL} if FINAL else {}  # each candidate's same-job control
VERS = {"ilogs-gpu-v21": "v21", "ilogs-gpu-v21.1": "v21.1"} if V211 else {"ilogs-gpu-v21-cand-final-eng-xz": "v21fx", "ilogs-gpu-v21-cand-v7s": "v21v7s"} if FINAL else {"ilogs-gpu-v20.2": "v20.2", "ilogs-gpu-v21-cand-w53b-v203": "v21w53b", "ilogs-gpu-v19.9-long-window-model": "v19.9lw",
        "ilogs-gpu-v21-cand-long-window": "v21lw"} if FULL else {"ilogs-gpu-v20.2": "v20.2", "ilogs-gpu-v21-cand-s22500": "v21s22500", "ilogs-gpu-v21-cand-s30000": "v21s30000", "ilogs-gpu-v21-cand-w53": "v21w53", "ilogs-gpu-v21-cand-w53b": "v21w53b"} if V21 else {"ilogs-gpu-v19.11": "v19.11", "ilogs-gpu-v20": "P13lr4"} if R3 else {"ilogs-gpu-v19.11": "v19.11", "ilogs-gpu-v20-p12lr4-cand": "P12lr4", "ilogs-gpu-v20-p13lr4-cand": "P13lr4"} if R2 else ({"ilogs-gpu-v19.11": "v19.11", "ilogs-gpu-v20-p13-nmix-cand": "P13+nmix", "ilogs-gpu-v20-p12-nmix-cand": "P12+nmix"} if NMIX else
        {"ilogs-gpu-v19.10": "v19.10", "ilogs-gpu-v20-p13-cand": "P13", "ilogs-gpu-v20-p12-cand": "P12"})
jobs = {a for a in sys.argv[1:] if not a.startswith("--")}
def _rows(f):  # skip a line another running job is still writing
    for l in open(f):
        try:
            yield json.loads(l)
        except json.JSONDecodeError:
            pass
R = list(_rows(L.GBRES))
if R3:
    R = [dict(r, version="ilogs-gpu-v20") if r.get("job") == "2679809" and r.get("version") == "ilogs-gpu-v20-p13lr4-cand" else r for r in R]
    jobs.add("2679809")
if FULL:  # 32K takes its steady rate from 4K: w53b's 4K job 2683577 (v20.3 writes v20.2's bytes on these sets; its v20.2 rows too)
    R = [dict(r, version="ilogs-gpu-v21-cand-w53b-v203") if r.get("job") == "2683577" and r.get("version") == "ilogs-gpu-v21-cand-w53b" else r for r in R]
    jobs.add("2683577")
keep = [r for r in R if r.get("version") not in VERS]
mine = [r for r in R if r.get("version") in VERS and r.get("job") in jobs]
def compute(R128):
  res = {}
  for rep, (ver, name) in ((rep, vn) for rep in (0, 1) for vn in VERS.items()):
      # one version at a time: gb_points takes a t1 row's rate run as the first row of the same job and arm, whatever the version.
      # rep 0: the first rate row of (job, version, set) (cold JIT for the job's first version); rep 1: the last readable one
      # (warm; the second run, or the first when the second's line in bench.jsonl was garbled by a concurrent append)
      rows, last = [], {}
      j4 = next((x["job"] for x in mine if x["version"] == ver and x.get("segment") == 4096 and " [" not in x["arm"]), None)
      for r in (x for x in mine if x["version"] == ver):
          if "[t128-" in r["arm"]:  # 128 MB PairLogs steady run (not the kv / warm-up tuning arms): stands in for the 4K job's
              if not R128 or "kv" in r["arm"] or "warm" in r["arm"] or j4 is None:
                  continue
              k = (j4, "rate_pairlogs128")
              r = dict(r, job=j4, arm=r["arm"].split(" [")[0], segment=4096)
          elif " [" in r["arm"]:
              continue
          else:
              k = (r["job"], r["set"])
          if r["set"].startswith("t1_") and FINAL:  # --final: the bench's own t1 row (the last), not the candidate's cold smoke zips
              last[k] = r
          elif r["set"].startswith("t1_"):
              last.setdefault(k, r)
          elif rep == 1 or k not in last:
              last[k] = r
      if (j4, "rate_pairlogs128") in last:  # the 64 MB row with the 128 MB run's unzip GPU stats (steady rate, drain, capture):
          # zip and the CPU per byte stay on the 64 MB run, as for every other version and segment
          b, x = last.pop((j4, "rate_pairlogs128")), last[(j4, "rate_pairlogs")]
          last[(j4, "rate_pairlogs")] = dict(x, unzip_stats=b["unzip_stats"],
                                             unzip_s=x["unzip_s"] - x["unzip_stats"]["unzip_gpu_s"] + b["unzip_stats"]["unzip_gpu_s"])
      rows = list(last.values())
      tmp = Path(tempfile.mkdtemp()) / "bench.jsonl"
      tmp.write_text("".join(json.dumps(r) + "\n" for r in keep + rows))
      L.GBRES = tmp
      L.NEWGB = [("prn", "GB archive", name, "#000", [ver])]
      if FINAL:  # Fig. 1's 10 MB view (long_bench_table.MB10: t1 + 64 MB rate run of one job interpolated to 10^7 bytes)
          L.MB10_KINDS.add("prn"); L.MB10.clear()
      for (kind, lab), d in L.gb_points(L.load_v15()).items():
          if kind != "prn" or len(d) < 2:
              continue
          if FINAL and rep == 1 and len(L.MB10.get((kind, lab), {})) >= 2:
              m = L.MB10[(kind, lab)]
              r10, z10, u10 = L.wmean(m)
              MB10OUT[(name, int(lab.split()[-1][:-1]) * 1024 or 512)] = dict(ratio=r10, zip_s=z10, unzip_s=u10, exact=all(x[3] for x in m.values()),
                                                                             parts={p: list(v) for p, v in m.items()})
          seg = int(lab.split()[-1][:-1]) * 1024 or 512  # gb_points labels by seg // 1024 ("0K" = 512, the only segment below 1K run)
          r, z, u = L.wmean(d)
          res.setdefault((name, seg), []).append((r, z / 60, u / 60, all(x[3] for x in d.values()), {p: list(v) for p, v in d.items()}))
  return res


MB10OUT = {}
res = compute(R128)
print(f"{'model':7} {'seg':>6} {'ratio':>16} {'zip min':>15} {'unzip min':>15} {'J':>15} exact  (A/B zip; A/B unzip)")
out = []
V10 = json.load(open("data/benchmarks/results/v15_gb/prn_gb_table_r128.json"))["rows"] if R2 else []
for seg in sorted({s for _, s in res if not (R3 and s in (2048, 4096, 8192, 16384))}):
    if FULL and seg == 4096:  # the 4K rows only feed 32K's steady rate (w53b's 4K point: prn_gb_table_v21.json)
        continue
    ref = res.get((next(iter(VERS.values())), seg))
    for name in VERS.values():
        x = res.get((name, seg))
        if not x:
            continue
        if FULL or FINAL:
            ref = res.get((REF.get(name, name), seg))
        r = x[0][0]; z, u = x[-1][1], x[-1][2]; J = 1.2 * z + u
        ok = all(a[3] for a in x)
        line = f"{name:7} {seg:>6} {r:7.3f}"
        if ref and name != next(iter(VERS.values())) and not ((FULL or FINAL) and name not in REF):
            r0 = ref[0][0]; z0, u0 = ref[-1][1], ref[-1][2]; J0 = 1.2 * z0 + u0
            line += f" ({100 * (r / r0 - 1):+5.2f}%) {z:6.2f} ({100 * (z / z0 - 1):+5.1f}%) {u:6.2f} ({100 * (u / u0 - 1):+5.1f}%) {J:6.2f} ({J - J0:+5.2f})"
        else:
            line += f" {'':9} {z:6.2f} {'':9} {u:6.2f} {'':9} {J:6.2f} {'':8}"
        v10 = next((o for o in V10 if o["segment"] == seg and o["model"] == "v19.10"), None) if R2 and not (V21 or FINAL) else None
        if v10:  # round 2: also against v19.10 (prn_gb_table_r128.json, jobs 2679290-93 + 2679317)
            line += f" | v19.10: {100 * (r / v10['ratio'] - 1):+5.2f}% J {J - v10['J']:+5.2f}"
        print(line + f" {ok}  ({'/'.join(f'{a[1]:.2f}' for a in x)}; {'/'.join(f'{a[2]:.2f}' for a in x)})")
        out.append(dict(model=name, segment=seg, ratio=r, zip_min=z, unzip_min=u, J=J, exact=ok, reps=[a[:4] for a in x],
                        parts=x[-1][4]))  # parts: {part: [ratio, zip s/GB, unzip s/GB, exact]} as gb_points returns (Fig. 2a)
if FINAL:  # each row also against the reference curve (w53b-v203 / w53b, see FINAL above)
    if V211:  # reference: the release curve (v21 = v21-cand-v7s rows of prn_gb_table_v21_final.json, jobs 2687225-31)
        fin = json.loads(Path("data/benchmarks/results/v15_gb/prn_gb_table_v21_final.json").read_text())["rows"]
        refc = {o["segment"]: dict(o, source="prn_gb_table_v21_final.json (v21)") for o in fin if o["model"] == "v21v7s"}
    else:
        full = json.loads(Path("data/benchmarks/results/v15_gb/prn_gb_table_v21_full.json").read_text())["rows"]
        v21 = json.loads(Path("data/benchmarks/results/v15_gb/prn_gb_table_v21.json").read_text())["rows"]
        refc = {o["segment"]: dict(o, source="prn_gb_table_v21_full.json (w53b-v203)") for o in full if o["model"] == "v21w53b"}
        refc.update({o["segment"]: dict(o, source="prn_gb_table_v21.json (w53b)") for o in v21 if o["model"] == "v21w53b" and o["segment"] not in refc})
    print(f"\n{'model':7} {'seg':>6} {'ratio':>7} {'vs ref':>8} {'J':>6} {'vs ref':>7}   reference: {'v21 release' if V211 else 'w53b-v203'} curve")
    for o in out:
        rf = refc.get(o["segment"])
        if rf:
            o["vs_reference"] = dict(source=rf["source"], ratio=rf["ratio"], J=rf["J"], zip_min=rf["zip_min"], unzip_min=rf["unzip_min"],
                                     ratio_d=o["ratio"] / rf["ratio"] - 1, J_d=o["J"] - rf["J"])
            print(f"{o['model']:7} {o['segment']:>6} {o['ratio']:7.3f} {100 * (o['ratio'] / rf['ratio'] - 1):+7.2f}% {o['J']:6.2f} {o['J'] - rf['J']:+7.2f}")
    # Fig. 1 Loghub view inputs: t1_loghub + rate_loghub in the 2K-16K jobs, per-GB estimate as long_bench_table.loghub_points,
    # with the rate row matched by version too (loghub_points matches job and arm only; these jobs hold two versions)
    lh = {}
    for ver, name in VERS.items():
        t = Path(tempfile.mkdtemp()) / "bench.jsonl"
        t.write_text("".join(json.dumps(r) + "\n" for r in R if r.get("version") == ver and r.get("job") in jobs))
        L.GBRES, L.LOGHUB_SER = t, ((name, ver, "", "star"),)
        L.JOIN[name] = ("x", 0, (2048, 16384))
        for sg, v in sorted(L.loghub_points().get(name, {}).items()):
            lh.setdefault(name, {})[sg] = dict(ratio=v["ratio"], zip_s_per_gb=v["zip"], unzip_s_per_gb=v["unzip"], J=(1.2 * v["zip"] + v["unzip"]) / 60,
                                               exact=v["ok"], jobs=v["jobs"])
    mb10 = {f"{n} {sg}": v for (n, sg), v in sorted(MB10OUT.items(), key=lambda x: (x[0][1], x[0][0]))}
    print("\nOne 10 MB archive (Fig. 1 / 2a 10 MB view; weighted 1/4 enwik8 + 3/4 PairLogs):")
    for k, v in mb10.items():
        print(f"  {k:14} ratio {v['ratio']:.3f} zip {v['zip_s']:.1f} s unzip {v['unzip_s']:.1f} s exact {v['exact']}")
    print("\nLoghub (per-GB estimate):")
    for sg in sorted(lh.get(CAND, {})):
        c, x = lh[CAND][sg], lh.get(CTRL, {}).get(sg)
        if x is None:  # no same-job control (v21.1's Loghub job 2688645 ran v21.1 alone)
            print(f"  {sg:>6}: {CAND} {c['ratio']:.3f} J {c['J']:.2f}")
            continue
        print(f"  {sg:>6}: {CAND} {c['ratio']:.3f} ({100 * (c['ratio'] / x['ratio'] - 1):+.2f}%) J {c['J']:.2f} ({c['J'] - x['J']:+.2f}) | {CTRL} {x['ratio']:.3f} J {x['J']:.2f}")
    Path(f"data/benchmarks/results/v15_gb/prn_gb_table_{'v21_1' if V211 else 'v21_final'}.json").write_text(json.dumps(dict(jobs=sorted(jobs), rows=out, loghub=lh, mb10=mb10), indent=1))
elif FULL:
    Path("data/benchmarks/results/v15_gb/prn_gb_table_v21_full.json").write_text(json.dumps(dict(jobs=sorted(jobs), rows=out), indent=1))
elif V21:  # one candidate per call (each with its own same-job v20.2 control): merge into the file, keyed by candidate
    HELD = ("xcode", "xmultiling", "t1_loghub", "rate_loghub")
    cand = next(n for v, n in VERS.items() if n != "v20.2" and any(r["version"] == v for r in mine))
    held = [dict(model=VERS[r["version"]], set=r["set"], segment=r["segment"], ratio=r["ratio"], zip_s=r["zip_s"], unzip_s=r["unzip_s"],
                 roundtrip=r["roundtrip"], sha=r["sha"], job=r["job"], **({"control_for": cand} if VERS[r["version"]] == "v20.2" else {}))
            for r in mine if r["set"] in HELD and " [" not in r["arm"]]
    for o in out:
        if o["model"] == "v20.2":
            o["control_for"] = cand
    f = Path("data/benchmarks/results/v15_gb/prn_gb_table_v21.json")
    old = json.loads(f.read_text()) if f.exists() else dict(jobs={}, rows=[], heldout=[])
    mine_ = lambda o: o["model"] == cand or o.get("control_for") == cand  # noqa: E731
    old["jobs"][cand] = sorted(jobs)
    old["rows"] = [o for o in old["rows"] if not mine_(o)] + out
    old["heldout"] = [o for o in old["heldout"] if not mine_(o)] + held
    f.write_text(json.dumps(old, indent=1))
    print(f"{'model':10} {'set':12} {'seg':>6} {'ratio':>8} {'zip s':>7} {'unzip s':>8} rt  sha")
    for h in sorted(held, key=lambda h: (h["segment"], h["set"], h["model"] != "v20.2")):
        print(f"{h['model']:10} {h['set']:12} {h['segment']:>6} {h['ratio']:8.3f} {h['zip_s']:7.1f} {h['unzip_s']:8.1f} {h['roundtrip']} {h['sha']}")
else:
    Path(f"data/benchmarks/results/v15_gb/prn_gb_table{'_v21' if V21 else '_r3_v20' if R3 else '_r2' if R2 else ''}{'_nmix' if NMIX else ''}{'_r128' if R128 and not (R3 or V21) else ''}.json").write_text(json.dumps(dict(jobs=sorted(jobs), rows=out), indent=1))
