"""Write the "tweak" and "note" fields of the 2026-12-13 baseline-audit result files (results/{cmix,nncp,ts_zip}/<set>_<tag>.json).

sbatch --export splits on commas and il01_bellard.sh splits ARGS on spaces, so the jobs could only pass short tags; the full
text lives here. Only files written by the audit are touched (never the plotted <set>.json files).
Run: python3 data/benchmarks/bellard_tweak_notes.py"""
import json
from pathlib import Path

R = Path(__file__).resolve().parent / "results"
SETS = ("enwik8", "pairlogs", "loghub")
NOTES = {
    ("cmix", "nodict"): (
        "no dictionary (cmix -c in out)",
        "cmix's usage text offers 'cmix -c [input] [output]' without a dictionary next to the dictionary form; english.dic "
        "(WRT word replacement plus pretraining on the word list) is cmix's English-text setting. Same build, same 1 MB / "
        "384 KiB inputs; one process per input, all inputs of the set at once (pairlogs 6, loghub 14). Start-up drops from "
        "~148 s to ~3 s, but the ratio is lower than with english.dic, so the dictionary stays."),
    ("cmix", "24proc"): (
        "24 single-thread processes at once (8 inputs x 3 identical copies) instead of 8",
        "Throughput check: the node has 176 cores and ~944 GB, a dictionary process peaks at ~16-20 GB, so many more than 8 "
        "processes fit. Each input runs 3 times at once (archives identical, ratio from copy 0, times averaged over copies), "
        "per GB = load + per-byte time x 1e9 / 24. Same command and dictionary as enwik8.json. Shared node: other jobs ran on it."),
    ("cmix", "28proc"): (
        "28 single-thread processes at once (14 inputs x 2 identical copies) instead of 8",
        "Throughput check as enwik8_24proc.json: each input runs twice at once (archives identical), per GB = load + per-byte "
        "time x 1e9 / 28. Same command and dictionary as loghub.json. Shared node: other jobs ran on it."),
    ("cmix", "24proc_pl"): (
        "24 single-thread processes at once (6 inputs x 4 identical copies) instead of 8",
        "Throughput check as enwik8_24proc.json, per GB = load + per-byte time x 1e9 / 24. Same command and dictionary as pairlogs.json."),
    ("nncp", "lstm"): (
        "--profile lstm instead of --profile enwik8 --preprocess 4096,512",
        "NNCP's own LSTM profile (readme: 'Two models are available: Transformer (slower but best ratio) and LSTM (faster)'; "
        "nncp -h lists the profiles default, enwik8, enwik9, lstm, lstm_fast). The enwik8 profile (20-layer d1024 Transformer, "
        "retraining) is tuned for 100 MB and learns little from 1 MB; the LSTM profile (4 layers x 352 cells, lr 4e-3, batch 32) "
        "adapts faster. Screen on enwik8_0 (enwik8_screen.json): lstm 3.88 at 50 s, enwik8 profile 3.10 at 457 s. One process at a "
        "time on one H100 (8 at once on one GPU was 10x slower per process: enwik8_lstm_8proc.json); per GB = load + per-byte x 1e9."),
    ("nncp", "lstm_fast"): (
        "--profile lstm_fast instead of --profile enwik8 --preprocess 4096,512",
        "NNCP's fastest built-in profile (4 layers x 512 cells, batch 256, lr 1e-2). About the plotted enwik8 profile's ratio "
        "at 60-75x its speed. One process at a time on one H100; per GB = load + per-byte x 1e9."),
    ("ts_zip", "cpu1m_64p"): (
        "full Table 1 inputs (1 MB / 384 KiB, not 100 KB slices), 1 thread per process, inputs x copies processes at once on 64 cores",
        "CPU layout probe (il01_tszcpu_probe.sh): wall time per process hardly changes with -T (4 to 16 threads), so many "
        "single-thread processes give the most throughput on 64 cores (64 x 1: 11.6 KB/s zip vs 1.6 KB/s for 4 x 16). Each input "
        "runs K times at once (enwik8 8 x 8 = 64, pairlogs 6 x 10 = 60, loghub 14 x 4 = 56 processes; archives identical, ratio "
        "from copy 0, times averaged), per GB = load + per-byte x 1e9 / processes. ts_zip picks batch size from the input "
        "length (batch 32 at 100 KB, 128 at 400 KB), context 1024 tokens. GPU path still stores raw (status_gpu_probe2.json)."),
}

for (tool, tag), (tweak, note) in NOTES.items():
    for s in SETS:
        f = R / tool / f"{s}_{tag}.json"
        if tag == "24proc_pl":
            f = R / tool / f"{s}_24proc.json"
            if s != "pairlogs":
                continue
        elif tag == "24proc" and s == "pairlogs":
            continue
        if f.exists():
            d = json.loads(f.read_text())
            d.update(tweak=tweak, note=note)
            f.write_text(json.dumps(d, indent=1))
            print("noted", f.relative_to(R))
