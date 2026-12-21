"""v28q heal evals: per merge, quality_diag score (Fig. 2a-weighted: geometric 3/4 PairLogs + 1/4 enwik8 bpb) at 4K and 8K events and
the four sets, % vs v27g and vs pair_v26p4096 (negative = fewer bits), plus pair_eval ev4096 per set (results/pair_pack/<tag>).
Writes data/benchmarks/results/quality_diag/v28q_table.json. Run: .venv/bin/python data/benchmarks/v28q_table.py [tags ...]"""
import json, math, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
QD, PP = ROOT / "data/benchmarks/results/quality_diag/score", ROOT / "data/benchmarks/results/pair_pack"
SETS = ["agent", "syslog", "pairlogs", "enwik8"]
REFS = {"v27g": ("v27g", "v27g_merged"), "pair_v26p4096": ("pair_v26p4096", "pair_v26p4096")}  # quality_diag name, pair_pack tag
# il02-kvw (2026-12-12): head-split arms kvw_A / kvw_B (and their _step<N>) are also compared with v28q and the native control kvw_C
KVW_REFS = {"v28q": ("v28q", "v28q"), "kvw_C": ("kvw_C", "kvw_C")}


def load(d, suffix):
    return {s: json.loads((d / f"{s}_{suffix}.json").read_text())["bpb"] for s in SETS if (d / f"{s}_{suffix}.json").exists()}


def fig2a(b):
    return math.exp(0.75 * math.log(b["pairlogs"]) + 0.25 * math.log(b["enwik8"])) if "pairlogs" in b and "enwik8" in b else None


def pct(x, y):
    return None if x is None or y is None else round(100 * (x / y - 1), 3)


def main():
    tags = sys.argv[1:] or sorted(p.name for p in QD.glob("v28q*")) + sorted(p.name for p in QD.glob("kvw_*")) + sorted(p.name for p in QD.glob("kvw2_*")) + sorted(p.name for p in QD.glob("kvw16*")) + sorted(p.name for p in QD.glob("scan16_*")) + sorted(p.name for p in QD.glob("kvw3_*")) + sorted(p.name for p in QD.glob("strd_*")) + sorted(p.name for p in QD.glob("prn*")) + sorted(p.name for p in QD.glob("hp_*")) + sorted(p.name for p in QD.glob("lc13_*")) + sorted(p.name for p in QD.glob("lc12_*"))
    out = {}
    for t in tags:
        row = {}
        refs = dict(REFS, **KVW_REFS) if t.startswith("kvw_") else REFS
        if t.startswith("kvw2_"):  # kvw2 (5K, packed v28q teacher): also vs the 2.5K v15c-teacher arm with the same masks (kvw_A / kvw_B)
            arm = "kvw_" + t.split("_")[1]
            refs = dict(REFS, **KVW_REFS, **{arm: (arm, arm)})
        if t.startswith("kvw16_"):  # kvw16 (16K-event heal of kvw2_<arm>): vs v28q and the starting arm
            arm = "kvw2_" + t.split("_")[1]
            refs = dict(KVW_REFS, **{arm: (arm, arm)})
        if t.startswith("kvw16b_"):  # kvw16b (5K more 16K steps from kvw16_<arm>, teacher v18wc_long): vs v28q and kvw16_<arm>
            arm = "kvw16_" + t.split("_")[1]
            refs = dict(KVW_REFS, **{arm: (arm, arm)})
        if t.startswith("scan16_"):  # il02-scan (ScanAttn heals of v19 = kvw16_B, and the native control scan16_N): vs v19 and the control
            refs = {"kvw16_B": ("kvw16_B", "kvw16_B"), **({"scan16_N": ("scan16_N", "scan16_N")} if t != "scan16_N" else {})}
        if t.startswith("kvw3_"):  # il02-kvw3 (6 of 8 KV heads at 245 in layers 3 / 10, healed from v19): vs v19 and the native control scan16_N
            refs = {"kvw16_B": ("kvw16_B", "kvw16_B"), "scan16_N": ("scan16_N", "scan16_N")}
        if t.startswith("strd_"):  # il02-strd (stride-2 long heads in layers 3 / 10 of v19, unhealed dirs and heals): vs v19 and the native control scan16_N
            refs = {"kvw16_B": ("kvw16_B", "kvw16_B"), "scan16_N": ("scan16_N", "scan16_N")}
        if t.startswith("prn"):  # il02-prn (13 / 12-layer cuts of v19 = kvw16_B, healed at 4K-event units from prn13_start / prn12_start): vs v19 and v28q
            refs = {"kvw16_B": ("kvw16_B", "kvw16_B"), "v28q": ("v28q", "v28q")}
        if t.startswith("hp_"):  # il02-hp (5K-step 1-node LR / KD arms from prn12_start, seed 52): vs v19 and the control hp_c
            refs = {"kvw16_B": ("kvw16_B", "kvw16_B"), **({"hp_c": ("hp_c", "hp_c")} if t != "hp_c" else {})}
        if t.startswith("lc13_"):  # il02-lc (13L layer choice, 5K-step 1-node heals, seed 53, LR 1.2e-4: lc13_d5 = drop stored 5, lc13_d7 = drop 7): vs v19 and lc13_d5
            refs = {"kvw16_B": ("kvw16_B", "kvw16_B"), **({"lc13_d5": ("lc13_d5", "lc13_d5")} if t != "lc13_d5" else {})}
        if t.startswith("lc12_"):  # il02-lc 12L pair choice (5K-step 1-node heals, seed 52, LR 1.2e-4: lc12_p57 = drop stored 5+7, lc12_p47 = 4+7): vs v19 and hp_lr4 (= drop 4+5, same recipe)
            refs = {"kvw16_B": ("kvw16_B", "kvw16_B"), "hp_lr4": ("hp_lr4", "hp_lr4")}
        for seg in (4096, 8192, 16384):  # 16384: kvw16 evals (il02_kvw_eval.sbatch SEGS="8192 16384")
            b = load(QD / t, f"ev{seg}")
            if not b:
                continue
            row[f"qd{seg}"] = dict(bpb=b, fig2a_bpb=fig2a(b), vs={r: dict({s: pct(b[s], rb[s]) for s in b if s in rb}, fig2a=pct(fig2a(b), fig2a(rb)))
                                                                  for r, (q, _) in refs.items() for rb in [load(QD / q, f"ev{seg}")]})
        if "qd8192" in row and "qd16384" in row:  # the model's own 16K-vs-8K change (negative = 16K segments code better)
            b8, b16 = row["qd8192"]["bpb"], row["qd16384"]["bpb"]
            row["gain16k_vs_8k"] = dict({s: pct(b16[s], b8[s]) for s in b16 if s in b8}, fig2a=pct(fig2a(b16), fig2a(b8)))
            print(f"{t:22s} 16K vs own 8K                     " + " ".join(f"{s}={x:+.2f}%" for s, x in row["gain16k_vs_8k"].items() if x is not None))
        pe = load(PP / t, "ev4096")
        if pe:
            row["pair_eval_ev4096"] = dict(bpb=pe, vs={r: dict({s: pct(pe[s], rb[s]) for s in pe if s in rb}, fig2a=pct(fig2a(pe), fig2a(rb)))
                                                       for r, (_, p) in refs.items() for rb in [load(PP / p, "ev4096")]})
        out[t] = row
        for k, v in row.items():
            for r, d in v.get("vs", {}).items():
                print(f"{t:22s} {k:17s} vs {r:14s} " + " ".join(f"{s}={x:+.2f}%" for s, x in d.items() if x is not None))
    f = ROOT / "data/benchmarks/results/quality_diag/v28q_table.json"
    old = json.loads(f.read_text()) if f.exists() else {}
    f.write_text(json.dumps(dict(old, **out), indent=1) + "\n")


if __name__ == "__main__":
    main()
