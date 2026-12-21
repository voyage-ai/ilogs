"""Job 2668924 (64 MB-cap held-out GB archives at 16K): split the gains arm's size change into the header and the coded bits.
The sets are smaller than the 64 MB cap (heldout_agent 20.3 MB, heldout_syslog 33.8 MB), so the header is a larger share."""
import json
from pathlib import Path
R = Path(__file__).resolve().parents[4] / "benchmarks/results/v15_gb/bench.jsonl"
rows = [json.loads(x) for x in open(R) if '"2668924"' in x]
for ver in ("v16.3", "v16.7"):
    for s in ("heldout_agent", "heldout_syslog"):
        g = {("gains" if "/gains" in r["arm"] else "nogains"): r for r in rows if r["set"] == s and f"[{ver}]" in r["arm"]}
        if len(g) < 2:
            continue
        n0, n1, hb = g["nogains"]["out_bytes"], g["gains"]["out_bytes"], g["gains"]["stats"]["gains_bytes"]
        gi = g["gains"]["gains_info"]
        print(f"{ver} {s}: input {g['gains']['bytes'] / 1e6:.1f} MB, ratio {g['nogains']['ratio']:.2f} -> {g['gains']['ratio']:.2f} "
              f"({100 * (n0 / n1 - 1):+.2f}%); header {hb} B = {100 * hb / n0:.2f}% of the nogains archive; coded bytes {100 * (n1 - hb - n0) / n0:+.2f}%; "
              f"tune S = {gi['sample_tokens'] // gi['segments'] if gi['segments'] else 0} (segments {gi['segments']}), sample = {100 * gi['tokens'] / g['gains']['stats']['tokens']:.0f}% of the archive's tokens")
