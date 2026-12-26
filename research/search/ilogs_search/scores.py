"""Scores of every event for text classifiers (ilogs.classify: n-gram dictionaries, no language model), as fields one can rank and filter by.
  ILOGS_HOME=... python ilogs_search/scores.py INDEX_SHARD [--classifiers phishing,cyber,... or files] [--procs N]      (a Python with the ilogs package)
Writes scores.bin / scores.txt: one byte per event and classifier, the logit of its probability from -8 to 8 (0 to 255). A text's score is that of its highest window. Then best.bin (ilogs_grams best): which 3 bytes the events with the highest scores hold, and peaks.bin (ilogs_peaks): the best events per value of a field.
"""

import argparse, ctypes, json, multiprocessing as mp, os, subprocess, sys, time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
from ilogs import classifier as C, _ngram

HERE = os.path.dirname(os.path.abspath(__file__))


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


def classes():
    """the class of every code point (1: of a word, 2: space, 3: other), from the tokens of ilogs"""
    c = np.full(0x110000, 3, np.uint8)
    x = "".join(f"a{chr(i)} " for i in range(len(c)))  # "a?": one token of 2, one of 1, or two tokens
    start, end = np.frombuffer(_ngram.tokens([x], 0, 1, 0), np.int64).reshape(-1, 5)[:, 1:3].T
    c[start[(end - start == 2) & (start % 3 == 0)] // 3] = 1
    alone = np.ones(len(c), bool)
    alone[start[start % 3 == 1] // 3] = False  # a token of its own
    c[alone & (c == 3)] = 2
    return c


def all_at_once(pre, ms, threads):
    """The scores by ilogs_scores.so (scores.cpp), which looks up every n-gram once for all classifiers; None for
    classifiers that it cannot read: it knows those of ilogs.CATEGORIES and what is trained like them"""
    lib = os.path.join(HERE, os.environ.get("ILOGS_BUILD", "build"), "ilogs_scores.so")
    windows = {m.window for m in ms}
    same = all(m._native[1:5] == (2, 1, 0, 1) and not m._native[7] for m in ms)
    if not (same and len(ms) <= 200 and len(windows) == 1 and 0 < min(windows) <= 2048):
        return None
    if not os.path.exists(lib):
        print(f"{lib} is missing (make -C ilogs_search): the scores take five times as long", file=sys.stderr)
        return None
    text = [np.memmap(p + ".text", np.uint8, "r") if os.path.getsize(p + ".text") else np.zeros(0, np.uint8) for p in pre]
    off = [np.fromfile(p + ".doff", np.uint64) for p in pre]
    out = np.zeros((len(ms), sum(map(len, off))), np.uint8)
    table = [np.frombuffer(m._native[0], np.uint8) for m in ms]
    at = lambda v: (ctypes.c_void_p * len(v))(*(x.ctypes.data for x in v))
    num = lambda v: (ctypes.c_uint64 * len(v))(*v)
    scale = np.concatenate([m._scale for m in ms]).astype(np.float32)
    const = np.concatenate([m._const for m in ms]).astype(np.float32)
    one = lambda x: ctypes.c_void_p(x.ctypes.data)
    cls = classes()
    ctypes.CDLL(lib).ilogs_scores(
        threads, len(pre), at(text), at(off), num([len(x) for x in off]), num([len(x) for x in text]),
        len(ms), at(table), num([len(x) // 8 for x in table]), at([m._keys for m in ms]), at([m._values for m in ms]),
        num([len(m._keys) for m in ms]), one(scale), one(const), ctypes.c_uint64(min(windows)), one(cls), one(out),
    )  # fmt: skip
    return out


def one_by_one(pre, names, procs):
    """the scores by ilogs.classify itself, in many processes"""
    todo = [(k, x, names) for k, x in enumerate(stretches(pre))]
    with mp.get_context("fork").Pool(min(procs, len(todo))) as pool:
        res = sorted(pool.imap_unordered(stretch, todo, chunksize=1), key=lambda r: r[0])
    return np.concatenate([r[2] for r in res], 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("index")
    p.add_argument("--classifiers", default=",".join(C.CATEGORIES))
    p.add_argument("--procs", type=int, default=mp.cpu_count())
    a = p.parse_args()
    names = a.classifiers.split(",")
    t0 = time.time()
    pre = [l.split(None, 2)[2].strip() for l in open(a.index + "/parts.txt")]
    names_, ms = C._resolve(names)  # loaded once, shared by forked workers
    s = all_at_once(pre, ms, a.procs)
    if s is None:
        s = one_by_one(pre, names, a.procs)
    at = 0
    with open(a.index + "/scores.bin.tmp", "wb") as f, open(a.index + "/scores.txt.tmp", "w") as g:
        for k, nm in enumerate(names_):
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
    programs = os.path.join(HERE, os.environ.get("ILOGS_BUILD", "build"))
    subprocess.run([programs + "/ilogs_grams", a.index, str(a.procs), "best"], check=True, stdout=sys.stderr)
    if os.path.exists(a.index + "/cols.txt"):  # the best events per value of a field
        subprocess.run([programs + "/ilogs_peaks", a.index, str(a.procs)], check=True, stdout=sys.stderr)
    print(
        json.dumps(
            {
                "docs": int(s.shape[1]),
                "bytes": at,
                "seconds": round(time.time() - t0, 1),
                "share_flagged": {nm: float((s[k] >= 128).mean().round(5)) for k, nm in enumerate(names_)},
            }
        )
    )


if __name__ == "__main__":
    main()
