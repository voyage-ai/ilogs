"""UTF-8 size (MiB) and document count of every task split -> results/text_sizes.json (for CPU time estimates).

Usage: python -m al.text_sizes
"""

import json
from pathlib import Path

from al.tasks import SPLITS, TASKS, load_split

out = {}
for t in TASKS:
    out[t] = {}
    for s in SPLITS:
        x = load_split(t, s)[0]
        out[t][s] = {"docs": len(x), "MiB": sum(len(d.encode("utf-8", "surrogatepass")) for d in x) / 2**20}
(Path(__file__).resolve().parents[1] / "results" / "text_sizes.json").write_text(json.dumps(out, indent=1))
print(json.dumps({t: round(sum(v["MiB"] for v in d.values())) for t, d in out.items()}))
