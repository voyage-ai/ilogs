"""A real, non-repeated 10^9-byte Loghub 2.0 archive (report 01c release gate: time an actual 1 GB log corpus), from text that
neither training (data/loghub/results/overlap.json) nor the t1_loghub / rate_loghub sets (the first 8 MiB of each system,
data/loghub/make_sets.py) have used.

Source: the full raw files of bolu61/loghub_2 (14 systems, 5.0 GB in all). Every system's new text starts at the first line end
at or after byte PREFIX (8 MiB). Apache, Linux and Proxifier are shorter than 8 MiB, so they have none. The seven medium systems
give all their new text; the four big ones (BGL, HDFS, Spark, Thunderbird) share the rest of 10^9 bytes equally.
Only the needed byte ranges are fetched (HTTP range requests, ~1.0 GB).

Sets (under /data20/chandan.singh/data/loghub/gb/, cut at line ends, 1 MiB inputs as gb_enwik9):
  gb/<system>_<k>.log      the 10^9-byte archive, systems in name order, each system's text contiguous
  ratesub/<system>_<k>.log 64 MiB stratified subset of gb: the first share x 64 MiB of each system's gb text (the analogue of
                           rate_enwik8 = the first 10^8 bytes of enwik9), 1 MiB inputs
  t1sub/<system>.log       ~6 MB stratified subset: the next share x 6 MB of each system's gb text, one input per system
Writes /data20/chandan.singh/data/loghub/gb/manifest.json (byte offsets per system, sha256 of each set's concatenation).
Run: .venv/bin/python data/loghub/make_gb.py
"""
import hashlib, json, urllib.request
from pathlib import Path

BASE = "https://huggingface.co/datasets/bolu61/loghub_2/resolve/main/"
SIZES = {"Apache": ("data/apache.txt", 4975683), "BGL": ("data/bgl.txt", 719447452), "Hadoop": ("data/hadoop.txt", 31887283),
         "HDFS": ("data/hdfs.txt", 1565682217), "HealthApp": ("data/healthapp.txt", 20483511), "HPC": ("data/hpc.txt", 32610624),
         "Linux": ("data/linux.txt", 2135395), "Mac": ("data/mac.txt", 15437759), "OpenSSH": ("data/openssh.txt", 70536064),
         "OpenStack": ("data/openstack.txt", 61407564), "Proxifier": ("data/proxifier.txt", 2519391), "Spark": ("data/spark.txt", 1629352119),
         "Thunderbird": ("data/thunderbird.txt", 886308864), "Zookeeper": ("holdout/zookeeper.txt", 10330307)}
ROOT = Path("/data20/chandan.singh/data/loghub")
OUT = ROOT / "gb"
PREFIX = 8 << 20          # bytes of each system already used (make_sets.py PREFIX)
TOTAL = 10 ** 9           # archive bytes
RATE, T1, PIECE = 64 << 20, 6_000_000, 1 << 20
BIG = ("BGL", "HDFS", "Spark", "Thunderbird")
SLACK = 1 << 20           # extra bytes fetched to find line ends


def fetch(name, start, n):
    """bytes [start, start + n) of a system's file, cached under raw_gb/."""
    f = ROOT / "raw_gb" / f"{name}_{start}_{n}.txt"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(BASE + SIZES[name][0], headers={"Range": f"bytes={start}-{start + n - 1}", "User-Agent": "bench-client"})
        data = urllib.request.urlopen(req).read()
        assert len(data) == n, (name, len(data), n)
        f.write_bytes(data)
    return f.read_bytes()


def cut(raw, n):
    """The first n bytes of raw, ending at a line end."""
    if n >= len(raw):
        return raw
    return raw[:raw.rfind(b"\n", 0, n) + 1 or raw.find(b"\n") + 1]


def pieces(raw):
    out, i = [], 0
    while i < len(raw):
        p = cut(raw[i:], PIECE)
        out.append(p); i += len(p)
    return out


def main():
    avail = {k: s - PREFIX for k, (_, s) in SIZES.items() if s > PREFIX}
    medium = {k: v for k, v in avail.items() if k not in BIG}
    take = dict(medium)
    share = (TOTAL - sum(medium.values())) // len(BIG)
    take.update({k: share for k in BIG})
    texts = {}
    for k in sorted(take):
        n = min(take[k] + SLACK, avail[k])
        raw = fetch(k, PREFIX, n)
        raw = raw[raw.find(b"\n") + 1:]  # start at a line start after the 8 MiB already used
        texts[k] = raw
    # trim to exactly <= 10^9 bytes at line ends: medium systems whole (to their last line end), big ones to fill the rest
    for k in medium:
        texts[k] = texts[k][:texts[k].rfind(b"\n") + 1]
    rest = TOTAL - sum(len(texts[k]) for k in medium)
    for i, k in enumerate(BIG):
        texts[k] = cut(texts[k], rest // (len(BIG) - i))
        rest -= len(texts[k])
    total = sum(map(len, texts.values()))
    assert total <= TOTAL and total > TOTAL - 4096, total
    for d in ("gb", "ratesub", "t1sub"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
        for f in (OUT / d).glob("*.log"):
            f.unlink()
    h = {d: hashlib.sha256() for d in ("gb", "ratesub", "t1sub")}
    man = dict(source=BASE, licence="Loghub (logpai/loghub): free for research use; this upload is unofficial", skip_prefix_bytes=PREFIX,
               total_bytes=total, systems={}, excluded_systems=sorted(set(SIZES) - set(texts)),
               note="excluded systems are shorter than 8 MiB, so all their text is already in t1_loghub / rate_loghub")
    for k in sorted(texts):
        t = texts[k]
        for j, p in enumerate(pieces(t)):
            (OUT / "gb" / f"{k}_{j:04d}.log").write_bytes(p)
        r = cut(t, round(len(t) / total * RATE))
        for j, p in enumerate(pieces(r)):
            (OUT / "ratesub" / f"{k}_{j:03d}.log").write_bytes(p)
        s = cut(t[len(r):], round(len(t) / total * T1))
        (OUT / "t1sub" / f"{k}.log").write_bytes(s)
        man["systems"][k] = dict(file=SIZES[k][0], file_bytes=SIZES[k][1], gb_bytes=len(t), share=len(t) / total,
                                 ratesub_bytes=len(r), t1sub_bytes=len(s))
        print(k, man["systems"][k], flush=True)
    for d in h:  # set hashes in the order the bench reads the files (sorted names)
        for f in sorted((OUT / d).glob("*.log")):
            h[d].update(f.read_bytes())
    man["sha256"] = {d: v.hexdigest() for d, v in h.items()}
    man["ratesub_bytes"] = sum(v["ratesub_bytes"] for v in man["systems"].values())
    man["t1sub_bytes"] = sum(v["t1sub_bytes"] for v in man["systems"].values())
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    print(json.dumps({k: man[k] for k in ("total_bytes", "ratesub_bytes", "t1sub_bytes", "sha256")}))


if __name__ == "__main__":
    main()
