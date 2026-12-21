"""Print plotted vs audit (2026-12-13) numbers for cmix / NNCP / ts_zip: ratio_gm, zip and unzip s per GB, round trip.
Run: python3 data/benchmarks/bellard_compare.py"""
import json
from pathlib import Path

R = Path(__file__).resolve().parent / "results"
ROWS = [("cmix", "", "plotted"), ("cmix", "_nodict", "no dictionary"), ("cmix", "_24proc", "24 procs"), ("cmix", "_28proc", "28 procs"),
        ("nncp", "", "plotted"), ("nncp", "_lstm", "--profile lstm"), ("nncp", "_lstm_fast", "--profile lstm_fast"),
        ("ts_zip", "_cpu100k", "plotted (100 KB, 4x16)"), ("ts_zip", "_cpu1m_64p", "1 MB, 1-thread procs")]
print(f"{'tool':7} {'variant':24} {'set':9} {'ratio_gm':>8} {'zip s/GB':>9} {'unzip s/GB':>10} {'procs':>5} exact done")
for s in ("enwik8", "pairlogs", "loghub"):
    for tool, tag, label in ROWS:
        f = R / tool / f"{s}{tag}.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        if "ratio_gm" not in d:
            print(f"{tool:7} {label:24} {s:9} (running: {len(d['files'])} files)"); continue
        print(f"{tool:7} {label:24} {s:9} {d['ratio_gm']:8.2f} {d['zip_s_per_GB']:9.0f} {d['unzip_s_per_GB']:10.0f} {d['workers']:5} "
              f"{'yes' if d['roundtrip'] else 'NO':5} {d.get('done')}")
    print()
