"""Token pairs: table of bits per original byte (pair_eval.py results) against v24w and the literal control.
Run: .venv/bin/python data/benchmarks/pair_table.py [TAG ...]   (default: every result dir); writes results/pair_pack/summary.json
"""
import json, sys
from pathlib import Path

D = Path(__file__).resolve().parent / "results" / "pair_pack"
SETS = ["enwik8", "pairlogs", "agent", "syslog"]


def load(tag):
    out = {}
    for f in sorted((D / tag).glob("*.json")):
        r = json.loads(f.read_text())
        out[f.stem] = r
    return out


def main():
    tags = sys.argv[1:] or sorted(p.name for p in D.iterdir() if p.is_dir() and p.name != "int")
    res = {t: load(t) for t in tags}
    ref = load("v24w")
    rows = []
    keys = sorted({k for r in res.values() for k in r}, key=lambda k: (k.split("_", 1)[1], SETS.index(k.split("_")[0]) if k.split("_")[0] in SETS else 9))
    print(f"{'model':34s} {'set/seg':26s} {'bpb':>8s} {'vs v24w':>8s} {'ev/tok':>7s}")
    for k in keys:
        s = k.split("_")[0]
        base = ref.get(f"{s}_tok4096")
        for t in tags:
            r = res[t].get(k)
            if not r:
                continue
            d = 100 * (r["bpb"] / base["bpb"] - 1) if base else None
            rows.append(dict(model=t, key=k, set=s, bpb=r["bpb"], vs_v24w_pct=None if d is None else round(d, 2), events_per_token=r["events_per_token"]))
            print(f"{t:34s} {k:26s} {r['bpb']:8.4f} {'' if d is None else f'{d:+7.2f}%':>8s} {r['events_per_token']:7.4f}")
    (D / "summary.json").write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
