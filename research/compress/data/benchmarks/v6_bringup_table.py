"""Summary of the v6 bring-up sweep (data/benchmarks/results/v6_bringup): v5 (Qwen3-0.6B-Base, fp8) against ilogs-lm-0.01
(fp8 and bf16), plain and spec8 n-gram unzip, first 2 inputs of each 1 MB part, one job per segment length (all variants of a
segment length on the same GPU). Ratio = total input bytes / total zipped bytes of the part; times are batch wall seconds.
    python data/benchmarks/v6_bringup_table.py [results_dir]
"""
import json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
D = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data/benchmarks/results/v6_bringup"


def rows():
    out = []
    for f in sorted(D.glob("*.json")):
        d = json.load(open(f))
        m = re.match(r"(\w+?)_(?:1m|100k)_first\d+__seg(\d+)(_spec(\d+)\w+?)?_min_(\w+?)__(.+)\.json", f.name)
        if not m:
            continue
        part, seg, spec, tag, model = m.group(1), int(m.group(2)), int(m.group(4) or 0), m.group(5), m.group(6)
        files = d["files"]
        b = sum(v["bytes"] for v in files.values()); z = sum(v["zipped"] for v in files.values())
        out.append(dict(part=part, seg=seg, spec=spec, model=model, ratio=b / z, zip_s=d["batch"]["zip_s"],
                        unzip_s=d["batch"]["unzip_s"], rt=d["batch"]["roundtrip"], job=d.get("slurm_job")))
    return out


if __name__ == "__main__":
    R = rows()
    ref = {(r["part"], r["seg"], r["spec"]): r for r in R if r["model"].startswith("Qwen3-0.6B-Base")}
    print(f"{'part':9s} {'seg':>6s} {'spec':>4s} {'model':26s} {'ratio':>7s} {'d%':>6s} {'zip':>7s} {'unzip':>8s} {'x v5':>6s} rt")
    for r in sorted(R, key=lambda r: (r["part"], r["seg"], r["spec"], r["model"])):
        v = ref.get((r["part"], r["seg"], r["spec"]))
        dr = f"{100 * (r['ratio'] / v['ratio'] - 1):+.1f}" if v else ""
        sp = f"{v['unzip_s'] / r['unzip_s']:.2f}" if v else ""
        print(f"{r['part']:9s} {r['seg']:6d} {r['spec']:4d} {r['model']:26s} {r['ratio']:7.3f} {dr:>6s} {r['zip_s']:7.1f} {r['unzip_s']:8.1f} {sp:>6s} {r['rt']}")
