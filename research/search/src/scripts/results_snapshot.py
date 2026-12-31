"""Verify the paired staged builds and emit public summaries without query data.

Pass the directory containing the four check logs and their per-job subdirectories.
"""
import json
import re
import sys
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def summarize(root):
    rows = {}
    for work in root.glob("*/files.json"):
        d = work.parent
        packed = read(work)
        logs = [x.read_text() for x in root.glob("check_*.log") if f" {sum(packed.values())} bytes frozen" in x.read_text()]
        assert len(logs) == 1 and logs[0].endswith("done\n")
        k = int(re.search(r"^segment (\d+)$", logs[0], re.M)[1])
        assert k not in rows and "verified bytes and answers" in logs[0]
        a, b = [read(d / (tag + ".json")) for tag in "ab"]
        for field in ("host", "threads", "text", "events"):
            assert a[field] == b[field]
        assert a["threads"] == 32
        assert sum(b["files"].values()) == b["size"]
        assert {f.removesuffix(".pkt") for f in packed} == set(b["files"])
        assert len(packed) == len(b["files"])
        changed = {f[:-4]: n for f, n in packed.items() if f.endswith(".pkt")}
        assert len(changed) == 10
        assert all(n == b["files"][f] for f, n in packed.items() if not f.endswith(".pkt"))
        searches = [read(d / f"query{tag}.json")["rows"] for tag in "abc"]
        assert all(len(x) == 2000 for x in searches)
        for trial in zip(*searches):
            for key in ("occ", "events", "top"):
                assert trial[0][key] == trial[1][key] == trial[2][key]
        rows[k] = dict(text=b["text"], events=b["events"], control=a["size"], raw=b["size"],
                       stored=sum(packed.values()), text_stored=changed["text.bin"],
                       build_s=[x["seconds"]["all"] for x in (a, b)],
                       cpu_s=[a["cpu"], b["cpu"]], peak_gb=[a["peak_gb"], b["peak_gb"]],
                       restore_s=float((d / "restore.time").read_text().split()[0]))
    assert sorted(rows) == [0, 2, 3, 5]
    return rows


if __name__ == "__main__":
    print(json.dumps(summarize(Path(sys.argv[1])), indent=2, sort_keys=True))
