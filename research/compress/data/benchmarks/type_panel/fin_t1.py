"""Table 1 check of the last round (il01b_fin_eng.sh MODE=t1 job logs) -> data/benchmarks/results/type_panel/fin_t1.json.
Rows in run order per job: per set (t1_enwik8, t1_pairlogs) each arm of T1_ARMS (the first run of a job pays the JIT warm-up)."""
import json, re, sys
from pathlib import Path

LOG = Path("/data20/chandan.singh/runs/slurm_logs")
RES = Path(__file__).absolute().parents[3] / "data/benchmarks/results/type_panel"
JOBS = sys.argv[1:] or ["2684863", "2684864", "2685283", "2685284", "2685285", "2685286"]
rows = []
for j in JOBS:
    f = next(LOG.glob(f"il01b-fin-t1*_{j}.out"))
    txt = f.read_text()
    seg, arms = int(re.search(r"SEG=(\d+)", txt)[1]), re.search(r"T1_ARMS=(.*)", txt)[1].split()
    L = [l for l in txt.splitlines() if l.startswith("{")]
    for i, l in enumerate(L):
        g = lambda k: float(re.search(r'"%s": ([\d.]+)' % k, l)[1])
        pr = re.search(r'"nmix_probe": (\{[^}]*\})', l)
        rows.append(dict(job=j, segment=seg, set=["t1_enwik8", "t1_pairlogs"][i // len(arms)], version=arms[i % len(arms)], pos=i,
                         ratio=g("ratio"), zip_s=g("zip_s"), unzip_s=g("unzip_s"), roundtrip='"roundtrip": true' in l,
                         sha=re.search(r'"sha": "(\w+)"', l)[1], nmix_probe=json.loads(pr[1]) if pr else None))
note = ("gb_archive_bench.py GB_FMT0=1, 64 MB cap, 48/128/mk, archive level (no API header), one H100 per job; pos = run order in "
        "the job (pos 0 pays the JIT warm-up). 512 / 1K: both arm orders (jobs 2685283/84 control first, 2685285/86 final-eng first).")
(RES / "fin_t1.json").write_text(json.dumps(dict(note=note, rows=rows), indent=1) + "\n")
for r in rows:
    print(r["segment"], r["set"], r["version"][-9:], r["pos"], f"{r['ratio']:.4f}", r["sha"], r["roundtrip"], f"zip {r['zip_s']:.2f} unzip {r['unzip_s']:.2f}")
