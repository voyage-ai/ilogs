"""il02-hp (2026-12-12): 5K-step 1-node LR / KD arms from prn12_start (seed 52, same data order). Prints
(1) training curves: mean loss and step_bits_mean (the hard-label bits, comparable across KD weights; loss mixes in the teacher target)
over the 512 steps ending at 1K / 2.5K / 5K, and (2) final-merge quality_diag Fig. 2a bits and per-set % vs hp_c and v19 (kvw16_B)
from results/quality_diag/v28q_table.json (run v28q_table.py first). Writes results/quality_diag/hp_table.json.
Run: .venv/bin/python data/benchmarks/hp_table.py
Result (jobs 2679147-51, evals 2679222-30): Fig. 2a vs hp_c at 4K / 8K: LR 6e-5 -0.60 / -0.61%, LR 1.2e-4 -1.10 / -1.11%, KD 0.8 -0.04 / -0.03%,
KD 0.2 +0.34 / +0.34%; LR 1.2e-4's training-bits gap vs hp_c went +0.83% (1K) -> +0.05% (2.5K) -> -1.28% (5K), still widening.
Cost 3.98 node-h train + 0.14 node-h eval (1-GPU)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = Path("/data20/chandan.singh/runs/lp03_ft")
ARMS = {"hp_c": "LR 3e-5, KD 0.5", "hp_lr2": "LR 6e-5", "hp_lr4": "LR 1.2e-4", "hp_kd8": "KD 0.8", "hp_kd2": "KD 0.2", "hp_lr8": "LR 2.4e-4", "hp_lr16": "LR 4.8e-4"}
AT = (1000, 2500, 5000)


def curve(arm):
    f = RUNS / arm / "log.jsonl"
    rows = [json.loads(l) for l in f.read_text().splitlines() if '"train"' in l] if f.exists() else []
    rows = [r for r in rows if r.get("event") == "train"]
    out = {}
    for s in AT:
        w = [r for r in rows if s - 512 < r["step"] <= s]
        if w and max(r["step"] for r in rows) >= s - 64:
            out[s] = dict(loss=sum(r["loss"] for r in w) / len(w), bits=sum(r["step_bits_mean"] for r in w) / len(w))
    return out, (rows[-1]["step"] if rows else 0)


def main():
    tab = json.loads((ROOT / "data/benchmarks/results/quality_diag/v28q_table.json").read_text())
    out = {}
    c0 = curve("hp_c")[0]
    print("training (mean over 512 steps ending at step; bits = step_bits_mean, diff vs hp_c)")
    for a, d in ARMS.items():
        c, last = curve(a)
        out[a] = dict(desc=d, last_step=last, curve=c)
        cells = [f"{s}: loss {v['loss']:.4f} bits {v['bits']:.4f}" + (f" ({100 * (v['bits'] / c0[s]['bits'] - 1):+.2f}%)" if s in c0 and a != "hp_c" else "")
                 for s, v in c.items()]
        print(f"  {a:7s} {d:16s} last {last:5d} | " + " | ".join(cells))
    print("final merge quality_diag (% bits, negative = better)")
    for a in ARMS:
        row = tab.get(a, {})
        out[a]["eval"] = row
        for seg in (4096, 8192):
            r = row.get(f"qd{seg}")
            if not r:
                continue
            vs = r["vs"]
            line = " ".join(f"{ref}: " + " ".join(f"{k}={x:+.2f}" for k, x in vs.get(ref, {}).items() if x is not None) for ref in ("hp_c", "kvw16_B") if ref in vs)
            print(f"  {a:7s} {seg:5d} fig2a {r['fig2a_bpb']:.4f} | {line}")
    (ROOT / "data/benchmarks/results/quality_diag/hp_table.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
