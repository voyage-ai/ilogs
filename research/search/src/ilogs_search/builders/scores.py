"""Scores of every event for text classifiers (ilogs.classify: n-gram dictionaries, no language model), as fields one can rank and filter by.
  ILOGS_HOME=... python ilogs_search/builders/scores.py SEGMENT [--classifiers phishing,cyber,... or files] [--procs N]      (a Python with the ilogs package)
Writes scores.bin / scores.txt: one byte per event and classifier, the logit of its probability from -8 to 8 (0 to 255). A text's score is that of its highest window.
The scores of a prepared part do not change when its events come into a larger segment: they are kept next to its text (PART.scores) and taken from there.
"""

import argparse, contextlib, ctypes, functools, json, multiprocessing as mp, os, sys, time, zlib
import numpy as np

import processes

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".."))
from ilogs import classifier as C, _ngram

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAGIC = 0x31524353474F4C49  # "ILOGSCR1", of PART.scores


def code(raw):
    return np.clip(np.rint((np.clip(raw, -8, 8) + 8) * 255 / 16), 0, 255).astype(np.uint8)


def text_of(p):
    """the file with the text of a prepared part, or of a whole segment (a folder)"""
    return p + ("/text.bin" if os.path.isdir(p) else ".text")


def starts_of(p):
    return np.fromfile(p + ("/doff.bin" if os.path.isdir(p) else ".doff"), np.uint64)


def stretches(pre, size=1 << 22):
    """the events of all parts in stretches of about `size` bytes of text: (part, first event, past the last)"""
    for p in pre:
        off = starts_of(p).astype(np.int64)
        cut = np.unique(np.searchsorted(off, np.arange(0, os.path.getsize(text_of(p)), size)))
        for lo, hi in zip(cut, np.append(cut[1:], len(off))):
            yield p, int(lo), int(hi)


def stretch(a):
    k, (pre, lo, hi), names = a
    names_, ms = C._resolve(names)
    off = starts_of(pre).astype(np.int64)
    end = np.append(off[1:], os.path.getsize(text_of(pre)))[lo:hi]
    off = off[lo:hi]
    out = np.zeros((len(ms), hi - lo), np.uint8)
    if hi > lo:
        with open(text_of(pre), "rb") as f:
            f.seek(off[0])
            t = f.read(end[-1] - off[0])
        x = [t[a + 1 : b].decode("utf-8", "replace") for a, b in zip(off - off[0], end - off[0])]
        for w in {m.window for m in ms}:
            same = [q for q, m in enumerate(ms) if m.window == w]
            raw = C._scan([ms[q] for q in same], x, w, threads=1)[0]
            for c, q in enumerate(same):
                out[q] = code(raw[:, c])
    return k, names_, out


@functools.cache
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


def _addresses(arrays):
    return (ctypes.c_void_p * len(arrays))(*(x.ctypes.data for x in arrays))


def _numbers(v):
    return (ctypes.c_uint64 * len(v))(*v)


_TABLES = {}


def loaded(names):
    """what stands for these classifiers as long as this process runs: files of the user can change meanwhile"""
    return tuple((x, None if x in C.CATEGORIES else os.stat(x).st_mtime_ns) for x in names)


def joint(names, threads):
    """ilogs_scores.so (scores.cpp) with the table of all classifiers, made once: it looks up every n-gram once for all
    of them. None for classifiers that it cannot read: it knows those of ilogs.CATEGORIES and what is trained like
    them"""
    if loaded(names) in _TABLES:
        return _TABLES[loaded(names)]
    _TABLES[loaded(names)] = None
    ms = C._resolve(names)[1]
    path = os.path.join(HERE, os.environ.get("ILOGS_BUILD", "build"), "ilogs_scores.so")
    windows = {m.window for m in ms}
    same = all(m._native[1:5] == (2, 1, 0, 1) and not m._native[7] for m in ms)
    if not (same and len(ms) <= 200 and len(windows) == 1 and 0 < min(windows) <= 2048):
        return None
    if not os.path.exists(path):
        print(f"{path} is missing (make -C ilogs_search): the scores take five times as long", file=sys.stderr)
        return None
    lib = ctypes.CDLL(path)
    lib.ilogs_scores_table.restype = ctypes.c_void_p
    table = [np.frombuffer(m._native[0], np.uint8) for m in ms]
    made = lib.ilogs_scores_table(
        threads, len(ms), _addresses(table), _numbers([len(x) // 8 for x in table]), _addresses([m._keys for m in ms]),
        _addresses([m._values for m in ms]), _numbers([len(m._keys) for m in ms]),
    )  # fmt: skip
    _TABLES[loaded(names)] = lib, ctypes.c_void_p(made), ms
    return _TABLES[loaded(names)]


def all_at_once(pre, names, threads):
    """The scores of the events of all parts by ilogs_scores.so, or None"""
    j = joint(names, threads)
    if j is None:
        return None
    lib, table, ms = j
    text = [np.memmap(f, np.uint8, "r") if os.path.getsize(f) else np.zeros(0, np.uint8) for f in map(text_of, pre)]
    off = list(map(starts_of, pre))
    out = np.zeros((len(ms), sum(map(len, off))), np.uint8)
    scale = np.concatenate([m._scale for m in ms]).astype(np.float32)
    const = np.concatenate([m._const for m in ms]).astype(np.float32)
    one = lambda x: ctypes.c_void_p(x.ctypes.data)
    lib.ilogs_scores(
        table, threads, len(pre), _addresses(text), _addresses(off), _numbers([len(x) for x in off]),
        _numbers([len(x) for x in text]), one(scale), one(const), ctypes.c_uint64(ms[0].window), one(classes()), one(out),
    )  # fmt: skip
    return out


def one_by_one(pre, names, procs):
    """the scores by ilogs.classify itself, in many processes"""
    todo = [(k, x, names) for k, x in enumerate(stretches(pre))]
    with processes.Pool(min(procs, len(todo))) as pool:
        res = pool.map(stretch, todo)
    return np.concatenate([r[2] for r in res], 1)


@functools.cache
def stamp(names):
    """what the scores of a part depend on besides its text: the classifiers of loaded(), in this order"""
    x = 0
    for (name, _), m in zip(names, C._resolve([name for name, _ in names])[1]):
        x = zlib.crc32(name.encode(), x)
        for v in (m._keys, m._values, m._scale, m._const):
            x = zlib.crc32(np.ascontiguousarray(v).data.cast("B"), x)
    return x


def scores(pre, names, threads):
    """a row per classifier, with the events of all parts; what is not in PART.scores yet is found and written there"""
    kept, new = {}, []
    for p in pre:
        n = os.path.getsize(p + ".doff") // 8
        head = np.array([MAGIC, stamp(loaded(names)), len(names), n], np.uint64)
        x = np.fromfile(p + ".scores", np.uint8) if os.path.exists(p + ".scores") else np.zeros(0, np.uint8)
        if len(x) == 32 + len(names) * n and np.array_equal(x[:32].view(np.uint64), head):
            kept[p] = x[32:].reshape(len(names), n)
        else:
            new.append((p, n, head))
    if new:
        s = all_at_once([p for p, _, _ in new], names, threads)
        if s is None:
            s = one_by_one([p for p, _, _ in new], names, threads)
        at = 0
        for p, n, head in new:
            kept[p] = s[:, at : at + n]
            at += n
            with contextlib.suppress(OSError):  # parts that are only to be read
                with open(p + ".scores.tmp", "wb") as f:
                    f.write(head.tobytes() + kept[p].tobytes())
                os.replace(p + ".scores.tmp", p + ".scores")
    return np.concatenate([kept[p] for p in pre], 1)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("index")
    p.add_argument("--classifiers", default=",".join(C.CATEGORIES))
    p.add_argument("--procs", type=int, default=mp.cpu_count())
    p.add_argument("--keep", type=int, default=0, help="1: keep the scores of every prepared part next to it")
    p.add_argument("--nice", type=int, default=0, help="step back for other processes that want the same CPUs")
    a = p.parse_args(argv)
    os.nice(a.nice)
    names = a.classifiers.split(",")
    t0 = time.time()
    names_ = C._resolve(names)[0]  # loaded once, shared by forked workers
    if a.keep:
        s = scores([l.split(None, 2)[2].strip() for l in open(a.index + "/parts.txt")], names, a.procs)
    else:
        from archived import raw_input

        with raw_input(a.index) as src:
            s = all_at_once([src], names, a.procs)
            s = one_by_one([src], names, a.procs) if s is None else s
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
    packed = os.path.join(a.index, "scores.zcol")
    if os.path.isfile(packed):
        os.remove(packed)
    for x in ("scores.bin", "scores.txt"):
        os.replace(f"{a.index}/{x}.tmp", f"{a.index}/{x}")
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
