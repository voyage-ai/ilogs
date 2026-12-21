"""Loghub eval sets for report 01 Fig. 2 (Loghub tab): never fine-tuned on (catalog.py and heldout_eval.py exclude Loghub and
its re-uploads; the fingerprint check is data/loghub/overlap_check.py).

Source: the 14 systems of Loghub 2.0 (Jiang et al., ISSTA 2024; Zhu et al., ISSRE 2023) as raw text in the unofficial
Hugging Face upload bolu61/loghub_2 (data/<system>.txt, holdout/zookeeper.txt). Zenodo returns 403 from this cluster.
Only the first PREFIX bytes of each file are fetched (HTTP range requests); Loghub's licence allows research use, and we only
evaluate on it, as report 01 already does with the 2k samples.

Sets (files under /data20/chandan.singh/data/loghub/, cut at line ends):
  t1/<system>.log        T1 bytes per system, equal for every system (one input each): the analogue of Table 1's files
  rate/<system>_<k>.log  64 MiB in 1 MiB inputs, different text from t1: each system's text before its t1 slice; the three
                         small systems (Linux, Proxifier, Apache) give all they have and the other 11 share the rest equally
  t1 is the slice right after the rate text (the last T1 bytes for the small systems).
Writes /data20/chandan.singh/data/loghub/manifest.json (bytes per system and set, sha256 of each set's concatenation).
Run: .venv/bin/python data/loghub/make_sets.py
"""
import hashlib, json, urllib.request
from pathlib import Path

BASE = "https://huggingface.co/datasets/bolu61/loghub_2/resolve/main/"
SYSTEMS = {"Apache": "data/apache.txt", "BGL": "data/bgl.txt", "Hadoop": "data/hadoop.txt", "HDFS": "data/hdfs.txt",
           "HealthApp": "data/healthapp.txt", "HPC": "data/hpc.txt", "Linux": "data/linux.txt", "Mac": "data/mac.txt",
           "OpenSSH": "data/openssh.txt", "OpenStack": "data/openstack.txt", "Proxifier": "data/proxifier.txt",
           "Spark": "data/spark.txt", "Thunderbird": "data/thunderbird.txt", "Zookeeper": "holdout/zookeeper.txt"}
OUT = Path("/data20/chandan.singh/data/loghub")
PREFIX = 8 << 20  # bytes fetched per system
T1 = 384 << 10    # t1 bytes per system
RATE = 64 << 20   # rate set bytes
PIECE = 1 << 20   # rate input size


def fetch(name, path):
    f = OUT / "raw" / f"{name}.txt"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(BASE + path, headers={"Range": f"bytes=0-{PREFIX - 1}", "User-Agent": "bench-client"})
        f.write_bytes(urllib.request.urlopen(req).read())
    raw = f.read_bytes()
    return raw[:raw.rfind(b"\n") + 1]  # whole lines only


def cut(raw, n):
    """The first n bytes of raw, ending at a line end (at least one line)."""
    if n >= len(raw):
        return raw
    return raw[:raw.rfind(b"\n", 0, n) + 1 or raw.find(b"\n") + 1]


def main():
    raws = {k: fetch(k, p) for k, p in SYSTEMS.items()}
    small = {k: len(v) - T1 for k, v in raws.items() if len(v) - T1 < RATE // len(raws)}
    big = [k for k in raws if k not in small]
    share = (RATE - sum(small.values())) // len(big)
    man = dict(source=BASE, prefix_bytes=PREFIX, t1_bytes_per_system=T1, systems={})
    h = {"t1": hashlib.sha256(), "rate": hashlib.sha256()}
    for d in ("t1", "rate"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
        for f in (OUT / d).glob("*.log"):
            f.unlink()
    for k, raw in raws.items():
        rate = cut(raw, small.get(k, share))
        t1 = cut(raw[len(rate):], T1)
        assert len(t1) > T1 * 0.9, (k, len(t1))
        (OUT / "t1" / f"{k}.log").write_bytes(t1)
        h["t1"].update(t1)
        pieces, i = [], 0
        while i < len(rate):
            p = cut(rate[i:], PIECE)
            pieces.append(p); i += len(p)
        for j, p in enumerate(pieces):
            (OUT / "rate" / f"{k}_{j:02d}.log").write_bytes(p)
            h["rate"].update(p)
        man["systems"][k] = dict(file=SYSTEMS[k], t1_bytes=len(t1), rate_bytes=len(rate), rate_inputs=len(pieces))
        print(k, man["systems"][k])
    man["t1_bytes"] = sum(v["t1_bytes"] for v in man["systems"].values())
    man["rate_bytes"] = sum(v["rate_bytes"] for v in man["systems"].values())
    man["sha256"] = {k: v.hexdigest() for k, v in h.items()}
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    print(man["t1_bytes"], man["rate_bytes"], man["sha256"])


if __name__ == "__main__":
    main()
