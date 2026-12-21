"""Preprocessing round 4: CPU estimate of the numeric-column side stream (ilogs/archive/numcol.py, kind "ncol") on a pre_score.py
capture of v19, per MIN_SIG: the real side payload (gb_numcol.extract on the captured transformed texts) against the model
bits, events and simulated steps of the residual events inside the numbers it takes (pre_numest.spans), plus one placeholder
event per number (hit, 0.3 bits, 1/8 step, when the previous number of the same column was taken too; else a miss, 3 bits).
Ratio change = archive bits / (archive bits - model bits + payload + placeholder bits). Context effects on other tokens are
not modelled. Run: .venv/bin/python data/benchmarks/pre_ncol_est.py SET [SET ...] -> results/pre/ncol_est_<SET>.json
"""
import json, os, pickle, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
import pre_numest as N  # noqa: E402
import pre_profile as PP  # noqa: E402
from ilogs.archive import numcol as gb_numcol  # noqa: E402

SIGS = [int(s) for s in os.environ.get("SIGS", "8,10,12,14").split(",")]


def run(gset):
    x = PP.load(gset, 64, "base", PP.D)
    texts = pickle.load(open(PP.D / f"{gset}_64_base_texts.pkl", "rb"))
    sp = N.spans(x)
    tot_ev = len(x["bits"]); tot_steps = float(np.where(x["bits"] < 1, 1 / 8, 1.0).sum())
    arch = None
    for line in open(ROOT / "data/benchmarks/results/pre/score.jsonl"):
        r = json.loads(line)
        if r["set"] == gset and r["variant"] == "base" and r.get("version") == "ilogs-gpu-v19":
            arch = 8 * r["arch_bytes"]
    out = dict(set=gset, arch_bits=arch, events=tot_ev, steps=tot_steps, rows=[])
    for S in SIGS:
        take = np.array([b"." in r[2] and len(r[2].split(b".")[1]) >= gb_numcol.MIN_FRAC and gb_numcol._sig(r[2].decode()) >= S for r in sp], bool)
        t0 = time.time(); o, raw = gb_numcol.extract(texts, min_sig=S); te = time.time() - t0
        if raw:
            t0 = time.time(); ok = gb_numcol.restore(o, raw) == texts; tr = time.time() - t0
        else:
            ok, tr = True, 0.0
        r = N.evaluate(sp, take, f"sig>={S}")
        side = 8 * len(raw) if raw else 0
        if not raw:  # no-op below MIN_COUNT
            r.update(model_bits=0.0, ph_bits=0.0, events_removed=0, ph_events=0, steps_removed=0.0, ph_steps=0.0, numbers=0)
        row = dict(min_sig=S, numbers=r["numbers"], payload_bytes=len(raw), model_bytes=round(r["model_bits"] / 8), roundtrip=ok,
                   extract_s=round(te, 2), restore_s=round(tr, 2),
                   ratio_pct=round(100 * (arch / (arch - r["model_bits"] + side + r["ph_bits"]) - 1), 2),
                   events_pct=round(-100 * (r["events_removed"] - r["ph_events"]) / tot_ev, 2),
                   steps_pct=round(-100 * (r["steps_removed"] - r["ph_steps"]) / tot_steps, 2))
        out["rows"].append(row)
        print(gset, json.dumps(row), flush=True)
    json.dump(out, open(ROOT / f"data/benchmarks/results/pre/ncol_est_{gset}.json", "w"), indent=1)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        run(s)
