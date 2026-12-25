"""Scores of every event for text classifiers (ilogs.classify: n-gram dictionaries, no language model), as fields one can rank and filter by.
  ILOGS_HOME=... python ilogs_search/scores.py INDEX_SHARD [--classifiers phishing,cyber,... or files] [--procs N]      (a Python with the ilogs package)
Writes scores.bin / scores.txt: one byte per event and classifier, the logit of its probability from -8 to 8 (0 to 255). A text's score is that of its highest window. Then best.bin (ilogs_grams best): which 3 bytes the events with the highest scores hold, and peaks.bin (ilogs_peaks): the best events per value of a field.
"""

import argparse, json, multiprocessing as mp, os, subprocess, sys, time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
from ilogs import classifier as C


def code(raw):
    return np.clip(np.rint((np.clip(raw, -8, 8) + 8) * 255 / 16), 0, 255).astype(np.uint8)


def stretches(pre, size=1 << 22):
    """the events of all parts in stretches of about `size` bytes of text: (part, first event, past the last)"""
    for p in pre:
        off = np.fromfile(p + ".doff", np.uint64).astype(np.int64)
        cut = np.unique(np.searchsorted(off, np.arange(0, os.path.getsize(p + ".text"), size)))
        for lo, hi in zip(cut, np.append(cut[1:], len(off))):
            yield p, int(lo), int(hi)


def stretch(a):
    k, (pre, lo, hi), names = a
    names_, ms = C._resolve(names)
    off = np.fromfile(pre + ".doff", np.uint64).astype(np.int64)
    end = np.append(off[1:], os.path.getsize(pre + ".text"))[lo:hi]
    off = off[lo:hi]
    out = np.zeros((len(ms), hi - lo), np.uint8)
    if hi > lo:
        with open(pre + ".text", "rb") as f:
            f.seek(off[0])
            t = f.read(end[-1] - off[0])
        x = [t[a + 1 : b].decode("utf-8", "replace") for a, b in zip(off - off[0], end - off[0])]
        for w in {m.window for m in ms}:
            same = [q for q, m in enumerate(ms) if m.window == w]
            raw = C._scan([ms[q] for q in same], x, w, threads=1)[0]
            for c, q in enumerate(same):
                out[q] = code(raw[:, c])
    return k, names_, out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("index")
    p.add_argument("--classifiers", default=",".join(C.CATEGORIES))
    p.add_argument("--procs", type=int, default=mp.cpu_count())
    a = p.parse_args()
    names = a.classifiers.split(",")
    t0 = time.time()
    pre = [l.split(None, 2)[2].strip() for l in open(a.index + "/parts.txt")]
    C._resolve(names)  # loaded once, shared by the forked workers
    todo = [(k, x, names) for k, x in enumerate(stretches(pre))]
    with mp.get_context("fork").Pool(min(a.procs, len(todo))) as pool:
        res = sorted(pool.imap_unordered(stretch, todo, chunksize=1), key=lambda r: r[0])
    s = np.concatenate([r[2] for r in res], 1)
    at = 0
    with open(a.index + "/scores.bin.tmp", "wb") as f, open(a.index + "/scores.txt.tmp", "w") as g:
        for k, nm in enumerate(res[0][1]):
            pad = -at % 64
            f.write(b"\0" * pad)
            at += pad
            g.write(f"{nm} uint8 {at} {s.shape[1]} 0\n")
            f.write(s[k].tobytes())
            at += s.shape[1]
    for x in ("best.bin", "peaks.bin"):  # of other scores
        if os.path.exists(f"{a.index}/{x}"):
            os.remove(f"{a.index}/{x}")
    for x in ("scores.bin", "scores.txt"):
        os.replace(f"{a.index}/{x}.tmp", f"{a.index}/{x}")
    programs = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.environ.get("ILOGS_BUILD", "build"))
    subprocess.run([programs + "/ilogs_grams", a.index, str(a.procs), "best"], check=True, stdout=sys.stderr)
    if os.path.exists(a.index + "/cols.txt"):  # the best events per value of a field
        subprocess.run([programs + "/ilogs_peaks", a.index, str(a.procs)], check=True, stdout=sys.stderr)
    print(
        json.dumps(
            {
                "docs": int(s.shape[1]),
                "bytes": at,
                "seconds": round(time.time() - t0, 1),
                "share_flagged": {nm: float((s[k] >= 128).mean().round(5)) for k, nm in enumerate(res[0][1])},
            }
        )
    )


if __name__ == "__main__":
    main()
