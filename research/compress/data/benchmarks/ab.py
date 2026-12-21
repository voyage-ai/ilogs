"""Standard same-job A/B for GB archive levers: submit interleaved arms on one GPU, then summarize paired deltas.

Submit (one slurm job, one GPU; arms run in ABAB... order, REPS rounds, every set):
  .venv/bin/python data/benchmarks/ab.py submit NAME --version ilogs-gpu-v17.4q-s4k \
      --arm base: --arm s2k:GB_SEGMENT=2048 --arm idx0:ILOGS_NGRAM_INDEX=0 [--sets rate_pairlogs,rate_enwik8] [--mb 64]
      [--reps 2] [--arm-spec 64/192/mk/g0] [--time 2:30:00]
  Every arm gets GB_VERSION, GB_SEGMENT=4096 (unless set) and GB_TAG=<arm name>; extra env after the colon, comma separated
  (SPEC=48/128/mk sets that arm's gb_archive_bench spec instead of --arm-spec).
  The job runs from a frozen snapshot of the code taken at submit time (ilogs/, ilogs_research/ and data/benchmarks/*.py copied to
  /data20/chandan.singh/runs/ab_snap/NAME_TIME; results, data and .venv symlinked), so edits made while it waits or runs
  cannot mix builds. The snapshot's git HEAD and dirty files are logged. --no-snap runs from the live checkout.
Summarize (any time, reads data/benchmarks/results/v15_gb/bench.jsonl):
  .venv/bin/python data/benchmarks/ab.py show JOBID [--json out.json]
  Per set and arm: mean steady unzip tokens/s, ms per unzip step, accepted per step, zip GPU s, zip s, unzip s, slots, ratio,
  the spread over repeats, and the change against the first arm; flags a round trip failure, and whether archives are
  byte-identical to the first arm (proposal-only changes must be).
"""
import argparse
import json
import os
import shlex
import statistics as st
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # research/compress
REPO = ROOT.parents[1]  # the ilogs checkout (package ilogs/, .venv)
BENCH = ROOT / "data/benchmarks/results/v15_gb/bench.jsonl"
SLURM = ("-p P4 --qos=p4_qos --gres=gpu:1 -N1 -n1 -c16 --mem=240G --exclude=voyage-gpu-[1-2],voyage-gpu-5,voyage-gpu-11,voyage-gpu-6,voyage-gpu-8,"
         "voyage-gpu-34,voyage-gpu-41 -o slurm_scripts/slurm_logs/%x_%j.out")


def submit(a):
    arms = []
    for spec in a.arm:
        name, _, env = spec.partition(":")
        kv = dict(x.split("=", 1) for x in env.split(",") if x)
        kv.setdefault("GB_VERSION", a.version)
        kv.setdefault("GB_SEGMENT", "4096")
        kv["GB_TAG"] = name
        arms.append(kv)
    run = ROOT if a.no_snap else snapshot(a.name)
    lines = ["set -x", f"cd {run}", f"echo snapshot {run}; cat SNAPSHOT 2>/dev/null"] + ([] if a.no_snap else [f"export PYTHONPATH={run}"])  # the snapshot's ilogs / ilogs_research shadow the editable installs
    for s in a.sets.split(","):
        for _ in range(a.reps):
            for kv in arms:  # SPEC=... in an arm overrides --arm-spec (e.g. other copy thresholds)
                env = " ".join(f"{k}={shlex.quote(v)}" for k, v in kv.items() if k != "SPEC")
                lines.append(f"{env} {REPO}/.venv/bin/python data/benchmarks/gb_archive_bench.py {s} {a.mb} {kv.get('SPEC', a.arm_spec)} --no-base")
    cmd = ["sbatch", "--parsable", "-J", f"il01b-{a.name}", "--time", a.time, *SLURM.split(), "--wrap", "\n".join(lines)]
    jid = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    print(jid)


def snapshot(name):
    """Copy the code an archive run imports (ilogs, ilogs_research, data/benchmarks/*.py); symlink everything else (results land in the shared bench.jsonl)."""
    import shutil
    import time
    snap = Path("/data20/chandan.singh/runs/ab_snap") / f"{name}_{time.strftime('%Y%m%d_%H%M%S')}"
    ign = shutil.ignore_patterns("__pycache__", "*.pyc")
    snap.mkdir(parents=True)
    shutil.copytree(REPO / "ilogs", snap / "ilogs", ignore=ign)  # the package (repo root) and the research package
    shutil.copytree(ROOT / "ilogs_research", snap / "ilogs_research", ignore=ign)
    for x in ROOT.iterdir():
        if x.name not in ("ilogs_research", "data"):
            (snap / x.name).symlink_to(x)
    (snap / "data").mkdir()
    for x in (ROOT / "data").iterdir():
        if x.name != "benchmarks":
            (snap / "data" / x.name).symlink_to(x)
    b = snap / "data" / "benchmarks"
    b.mkdir()
    for x in (ROOT / "data" / "benchmarks").iterdir():
        if x.suffix == ".py":
            shutil.copy2(x, b / x.name)
        elif x.name != "__pycache__":
            (b / x.name).symlink_to(x)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--short", "ilogs", "research/compress/ilogs_research",
                            "research/compress/data/benchmarks"], cwd=REPO, capture_output=True,
                           text=True).stdout
    (snap / "SNAPSHOT").write_text(f"HEAD {head}\n{dirty}")
    return snap


def rate(u):
    return (u.get("steady_tokens") or 0) / u["steady_s"] if u.get("steady_s") else None


def show(a):
    rows = [json.loads(l) for l in open(BENCH)]
    rows = [r for r in rows if r.get("job") == str(a.job)]
    if not rows:
        sys.exit(f"no rows for job {a.job}")
    by = defaultdict(lambda: defaultdict(list))
    order = []
    for r in rows:
        tag = r["arm"].split("[")[-1].rstrip("]") if "[" in r["arm"] else r["arm"]
        if tag not in order:
            order.append(tag)
        by[(r["set"], r["mb"])][tag].append(r)
    out = {}
    for (s, mb), arms in by.items():
        print(f"\n{s} {mb:g} MB")
        print(f"{'arm':14s} {'n':>2s} {'steady tok/s':>14s} {'ms/step':>8s} {'acc':>6s} {'zipGPU':>7s} {'zip':>6s} {'unzip':>6s}"
              f" {'slots':>6s} {'ratio':>8s}  same-archive  rt")
        ref = None
        for tag in order:
            rs = arms.get(tag)
            if not rs:
                continue
            u = [r["unzip_stats"] for r in rs]
            m = dict(
                n=len(rs),
                steady=st.mean([x for x in map(rate, u) if x] or [0]),
                steady_sd=st.pstdev([x for x in map(rate, u) if x] or [0]),
                ms=st.mean(1000 * x["unzip_gpu_s"] / max(x["unzip_steps"], 1) for x in u),
                acc=st.mean(x.get("accepted_per_step") or 0 for x in u),
                zip_gpu=st.mean(r["stats"].get("zip_gpu_s") or 0 for r in rs),
                zip=st.mean(r["zip_s"] for r in rs), unzip=st.mean(r["unzip_s"] for r in rs),
                slots=rs[0].get("slots"), ratio=st.mean(r["ratio"] for r in rs),
                sha=sorted({r.get("sha") for r in rs}), rt=all(r["roundtrip"] for r in rs))
            ref = ref or m
            d = lambda k: f"({100 * (m[k] / ref[k] - 1):+.1f}%)" if ref is not m and ref[k] else ""  # noqa: E731
            same = "-" if ref is m else ("yes" if m["sha"] == ref["sha"] else "no")
            print(f"{tag:14s} {m['n']:2d} {m['steady']:9.0f}{d('steady'):>9s} {m['ms']:8.2f} {m['acc']:6.3f}"
                  f" {m['zip_gpu']:7.1f} {m['zip']:6.0f} {m['unzip']:6.0f} {m['slots']!s:>6s} {m['ratio']:8.4f}"
                  f"{d('ratio'):>9s}  {same:>4s}  {'ok' if m['rt'] else 'FAIL'}   sd {m['steady_sd']:.0f}")
            out.setdefault(f"{s}_{mb:g}", {})[tag] = m
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


def main():
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("submit")
    s.add_argument("name"); s.add_argument("--version", required=True); s.add_argument("--arm", action="append", required=True)
    s.add_argument("--sets", default="rate_pairlogs,rate_enwik8"); s.add_argument("--mb", default="64")
    s.add_argument("--reps", type=int, default=2); s.add_argument("--arm-spec", default="64/192/mk/g0")
    s.add_argument("--time", default="2:30:00"); s.add_argument("--no-snap", action="store_true")
    v = sp.add_parser("show"); v.add_argument("job"); v.add_argument("--json")
    a = p.parse_args()
    submit(a) if a.cmd == "submit" else show(a)


if __name__ == "__main__":
    main()
