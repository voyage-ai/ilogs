"""v24w global-layer probes (2026-12-11): untrained (unhealed) cuts on the two 2048-window layers (stored 3 and 10) of v24w's
final merge, 4K segments only, GB-stream bits (splice_damage.py, marker B, heldout_agent + heldout_syslog) vs v24w unmodified.

  (1) window cuts: stored 3 at 1024 / 512 / 256; stored 10 at 1024; both at 1024
  (2) K4 keys on stored 3 and 10 only (QAT g=k4 via splice_damage --k4-layers; intv4_k4_draft.py's K4, keys only, values stay
      s8): KV record 200 bytes per (token, KV head) instead of 256 (K 64 + m 4 + E 1 + 3 padding; V8 128)
  (3) (2) combined with each cut of (1)

P and bits % follow win_grid.py (P = sum over stored layers of mean_{p=1..S} min(W, p); bits % = mean over the two sets of the
% change in bpb_gb_llm). KV bytes = sum over stored layers of mean_{p=1..S} min(W, p) * bytes per position (256 for K8 + V8,
200 with K4), the attention-read bytes per slot-step (per KV head).

  python data/benchmarks/glob_grid.py submit      # one 1-GPU P4 job per cell (slurm_scripts/il02_v15_splice_damage.sbatch)
  python data/benchmarks/glob_grid.py table       # results/v24_glob/table.json + printed table
"""
import json, os, subprocess, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/benchmarks/results/v24_glob"
MODEL = "/data20/chandan.singh/runs/lp03_ft/v24w_heal/merged"
BASE = [128, 256, 128, 2048, 128, 256, 128, 256, 256, 128, 2048, 256, 256, 128]
GLOB, S = [3, 10], 4096
QAT0 = "k=c8,q=r8,v=s8,x=int8,w=int8,h=int8,e=m63,a=s8,n=s8,d=b128"  # v24w's ilogs_qat
B8, B4 = 256, 200  # KV bytes per (token, KV head): K8 + V8; K4 record + V8

WIN = {"g3_1024": {3: 1024}, "g3_512": {3: 512}, "g3_256": {3: 256}, "g10_1024": {10: 1024}, "both_1024": {3: 1024, 10: 1024}}
CELLS = {"ref": ({}, False), **{k: (o, False) for k, o in WIN.items()}, "k4": ({}, True), **{f"k4+{k}": (o, True) for k, o in WIN.items()}}
HEALS = {"v25k4_s2500": ({}, True)}  # healed: v24w + 2.5K steps with K4 keys on 3, 10 (v25k4_package.py), vs the same v24w reference


def mean_read(w):
    p = np.arange(1, S + 1)
    return float(np.minimum(w or S, p).mean())


def apply(over):
    return [over.get(i, w) for i, w in enumerate(BASE)]


def kv_bytes(wins, k4):
    return sum(mean_read(w) * (B4 if k4 and i in GLOB else B8) for i, w in enumerate(wins))


def spec(over):
    by = {}
    for i, v in over.items():
        by.setdefault(v, []).append(i)
    return ";".join(",".join(map(str, sorted(ix))) + f":{v}" for v, ix in by.items())


def submit():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cells.json").write_text(json.dumps({k: dict(over={str(i): v for i, v in o.items()}, k4=k4, windows=apply(o)) for k, (o, k4) in CELLS.items()}, indent=1) + "\n")
    for name, (over, k4) in CELLS.items():
        if (OUT / f"damage_{name}_B.json").exists():
            continue
        extra = f"--S {S} --out {OUT}" + (f" --windows {spec(over)}" if over else "") + (f" --k4-layers {','.join(map(str, GLOB))} --qat {QAT0},g=k4" if k4 else "")
        env = dict(os.environ, MODEL=MODEL, NAME=name, MARKER="B", EXTRA=extra)
        j = subprocess.run(["sbatch", "--parsable", "--time=00:30:00", f"--job-name=il02-glob-{name}",
                            "--exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-41,voyage-gpu-8",
                            str(ROOT / "slurm_scripts/il02_v15_splice_damage.sbatch")], env=env, cwd=ROOT, capture_output=True, text=True)
        print(name, extra, "->", j.stdout.strip() or j.stderr.strip())


def bits(name):
    f = OUT / f"damage_{name}_B.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    return {s: d["sets"][s][str(S)]["bpb_gb_llm"] for s in d["sets"]}


def table():
    ref, p0, b0 = bits("ref"), sum(map(mean_read, BASE)), kv_bytes(BASE, False)
    g0 = sum(mean_read(BASE[i]) for i in GLOB) * B8  # the globals' KV bytes in v24w
    rows = []
    for name, (over, k4) in {**CELLS, **HEALS}.items():
        b = bits(name)
        if not b or not ref:
            continue
        w = apply(over)
        per = {s: (b[s] / ref[s] - 1) * 100 for s in b}
        db = float(np.mean(list(per.values())))
        p, kb = sum(map(mean_read, w)), kv_bytes(w, k4)
        gb = sum(mean_read(w[i]) * (B4 if k4 else B8) for i in GLOB)
        dkb = (1 - kb / b0) * 100
        rows.append(dict(cell=name, windows=w, k4_globals=k4, P=round(p), P_saved_pct=round((1 - p / p0) * 100, 2), kv_bytes_saved_pct=round(dkb, 2),
                         glob_kv_bytes_saved_pct=round((1 - gb / g0) * 100, 1), bits_pct=round(db, 3), bits_pct_agent=round(per["heldout_agent"], 3),
                         bits_pct_syslog=round(per["heldout_syslog"], 3), bits_per_pct_bytes=round(db / dkb, 4) if dkb > 0 else None))
    for r in rows:  # Pareto frontier: no other cell saves more bytes at lower bits
        r["frontier"] = not any(o["kv_bytes_saved_pct"] > r["kv_bytes_saved_pct"] and o["bits_pct"] < r["bits_pct"] for o in rows)
    res = dict(model=MODEL, S=S, base_windows=BASE, P_ref=round(p0), kv_bytes_ref=round(b0),
               P_formula="sum over stored layers of mean_{p=1..S} min(W, p); sinks left out",
               kv_bytes_formula=f"sum over stored layers of mean_p min(W, p) * bytes per (token, KV head): {B8} (K8 + V8), {B4} with K4 keys (intv4_k4_draft record)",
               bits="splice_damage marker B, heldout_agent + heldout_syslog, mean of the two sets' % change in bpb_gb_llm vs v24w unmodified, S = 4096, unhealed",
               rows=rows)
    (OUT / "table.json").write_text(json.dumps(res, indent=1) + "\n")
    print(f"S={S} P_ref {round(p0)}  KV bytes ref {round(b0)}")
    print(f"{'cell':<14}{'P':>6}{'P sv%':>7}{'KV sv%':>8}{'glob sv%':>9}{'bits%':>8}{'agent':>8}{'syslog':>8}{'bits/%B':>9}  front")
    for r in sorted(rows, key=lambda r: r["kv_bytes_saved_pct"]):
        print(f"{r['cell']:<14}{r['P']:>6}{r['P_saved_pct']:>7.1f}{r['kv_bytes_saved_pct']:>8.1f}{r['glob_kv_bytes_saved_pct']:>9.1f}{r['bits_pct']:>8.3f}"
              f"{r['bits_pct_agent']:>8.3f}{r['bits_pct_syslog']:>8.3f}{(r['bits_per_pct_bytes'] or 0):>9.4f}  {'*' if r['frontier'] else ''}")


if __name__ == "__main__":
    {"submit": submit, "table": table}[sys.argv[1]]()
