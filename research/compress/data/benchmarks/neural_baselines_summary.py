"""Print one table of the cmix / NNCP / ts_zip / TRACE baseline results (results/<tool>/<set>[_<tag>].json, written by
bellard_bench.py and trace_bench.py): ratio, zip and unzip seconds per MB and per GB, round trip, hardware, jobs.
Run: python3 data/benchmarks/neural_baselines_summary.py"""
import json
from pathlib import Path

R = Path(__file__).resolve().parent / "results"
ROWS = [("cmix", ""), ("cmix", "_100k"), ("nncp", ""), ("nncp", "_default_smoke"), ("ts_zip", "_cpu100k"), ("trace", "")]


def fmt_t(s):
    return f"{s / 3600:.1f} h" if s >= 3600 else f"{s / 60:.1f} min" if s >= 60 else f"{s:.1f} s"


def main():
    print("| tool | set | files | ratio (gm) | zip / MB | unzip / MB | zip / GB | unzip / GB | exact | hardware | jobs |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for tool, tag in ROWS:
        for s in ("enwik8", "pairlogs", "loghub"):
            f = R / tool / f"{s}{tag}.json"
            if not f.exists():
                continue
            d = json.loads(f.read_text())
            if "zip_s_per_GB" not in d:
                print(f"| {tool}{tag} | {s} | {len(d['files'])} | (running) | | | | | | | |"); continue
            print(f"| {tool}{tag} | {s} | {d['n_files']} | {d['ratio_gm']:.2f} | {d['zip_s_per_MB']:.0f} s | {d['unzip_s_per_MB']:.0f} s | "
                  f"{fmt_t(d['zip_s_per_GB'])} | {fmt_t(d['unzip_s_per_GB'])} | {'y' if d['roundtrip'] else 'n'} | "
                  f"{d['hardware']}{', ' + str(d['workers']) + ' at once' if d.get('workers', 1) > 1 else ''} | {', '.join(d['slurm_job'])} |")


if __name__ == "__main__":
    main()
