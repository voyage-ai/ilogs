"""il02-sink table (2026-12-12): per arm (sink_C, sink_P16, sink_P16W, sink_P8) and kvw16_B, from quality_diag score --save-bits at
4,096 and 8,192 events (each 8K segment = two 4K segments of the same grid, so a 4K segment's second half is a cold start):
  - bpb per set and Fig. 2a (geometric mean of bpb, 3/4 PairLogs + 1/4 enwik8) at 4K and at 8K
  - 4K-vs-8K excess: Fig. 2a(4K) / Fig. 2a(8K) - 1, and per set
  - excess by distance from the cut (0-64, 64-256, 256-1K, 1K-4K events): for every 8K segment longer than 4,096 events,
    the cold second half (4K segment 2j + 1) minus the same events inside the 8K segment, summed per band, as % of the set's 8K
    bits (seed_code.py's cut measurement, on quality_diag's per-segment float QAT grids instead of the int file's static steps);
    Fig. 2a band value = 3/4 PairLogs + 1/4 enwik8 of those percentages
  - % vs kvw16_B and vs the control sink_C; ilogs-main's rule: GO if 4K Fig. 2a bits drop >= 0.5% vs sink_C with 8K not worse.
Writes data/benchmarks/results/kv_prefix/table.json. Run: .venv/bin/python data/benchmarks/kvp_table.py [tags ...]"""
import json, math, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
QD = ROOT / "data/benchmarks/results/quality_diag/score"
BITS = Path("/data20/chandan.singh/results/quality_diag_bits")  # quality_diag score --save-bits
OUT = ROOT / "data/benchmarks/results/kv_prefix"
SETS = ["agent", "syslog", "pairlogs", "enwik8"]
BANDS, BN = [0, 64, 256, 1024, 4096], ["0-64", "64-256", "256-1K", "1K-4K"]
HALF = 4096


def fig2a(b):
    return math.exp(0.75 * math.log(b["pairlogs"]) + 0.25 * math.log(b["enwik8"]))


def pct(x, y):
    return round(100 * (x / y - 1), 3)


def arm(tag):
    d = QD / tag
    r = dict(bpb4={}, bpb8={}, excess_set={}, band_set={})
    for s in SETS:
        j4, j8 = (json.loads((d / f"{s}_ev{n}.json").read_text()) for n in (4096, 8192))
        r["bpb4"][s], r["bpb8"][s] = j4["bpb"], j8["bpb"]
        r["excess_set"][s] = pct(j4["bpb"], j8["bpb"])
        b4, b8 = (dict(np.load(BITS / tag / f"{s}_ev{n}_bits.npz")) for n in (4096, 8192))  # dict: decompress once
        o4 = np.concatenate([[0], np.cumsum(b4["lens"])]); o8 = np.concatenate([[0], np.cumsum(b8["lens"])])
        ex = np.zeros(len(BN))
        for j, n8 in enumerate(b8["lens"]):
            if n8 <= HALF:
                continue
            assert b4["lens"][2 * j] == HALF and b4["lens"][2 * j + 1] == n8 - HALF
            cold = b4["bits"][o4[2 * j + 1]:o4[2 * j + 2]].astype(np.float64)
            warm = b8["bits"][o8[j] + HALF:o8[j + 1]].astype(np.float64)
            ex += [(cold[a:c] - warm[a:c]).sum() for a, c in zip(BANDS[:-1], BANDS[1:])]
        tot8 = float(b8["bits"].astype(np.float64).sum())
        r["band_set"][s] = {n: round(100 * float(x) / tot8, 4) for n, x in zip(BN, ex)}
    r["fig2a4"], r["fig2a8"] = fig2a(r["bpb4"]), fig2a(r["bpb8"])
    r["excess_fig2a"] = pct(r["fig2a4"], r["fig2a8"])
    r["band_fig2a"] = {n: round(0.75 * r["band_set"]["pairlogs"][n] + 0.25 * r["band_set"]["enwik8"][n], 4) for n in BN}
    return r


def main():
    tags = sys.argv[1:] or ["kvw16_B", "sink_C", "sink_P16", "sink_P16W", "sink_P8"]
    rows = {t: arm(t) for t in tags if all((BITS / t / f"{s}_ev{n}_bits.npz").exists() for s in SETS for n in (4096, 8192))}
    for t, r in rows.items():
        for ref in ("kvw16_B", "sink_C"):
            if ref in rows and ref != t:
                q = rows[ref]
                r[f"vs_{ref}"] = dict(fig2a4=pct(r["fig2a4"], q["fig2a4"]), fig2a8=pct(r["fig2a8"], q["fig2a8"]),
                                      set4={s: pct(r["bpb4"][s], q["bpb4"][s]) for s in SETS}, set8={s: pct(r["bpb8"][s], q["bpb8"][s]) for s in SETS},
                                      excess_fig2a_pp=round(r["excess_fig2a"] - q["excess_fig2a"], 3),
                                      band_fig2a_pp={n: round(r["band_fig2a"][n] - q["band_fig2a"][n], 4) for n in BN})
        if t.startswith("sink_P") and "vs_sink_C" in r:
            v = r["vs_sink_C"]
            r["verdict"] = "GO" if v["fig2a4"] <= -0.5 and v["fig2a8"] <= 0 else "STOP"
        print(f"{t:10s} fig2a 4K {r['fig2a4']:.5f} 8K {r['fig2a8']:.5f} excess {r['excess_fig2a']:+.3f}% bands " +
              " ".join(f"{n}={x:+.3f}" for n, x in r["band_fig2a"].items()) +
              "".join(f" | vs {k[3:]}: 4K {v['fig2a4']:+.3f}% 8K {v['fig2a8']:+.3f}%" for k, v in r.items() if k.startswith("vs_")) +
              (f" | {r['verdict']}" if "verdict" in r else ""))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "table.json").write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
