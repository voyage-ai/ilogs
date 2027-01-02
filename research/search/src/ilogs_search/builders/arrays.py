"""Files of named arrays (LAYOUT.md): write(path, arrays, ndocs, stamp) and read(path)"""

import concurrent.futures
import os

import numpy as np

MAGIC = 0x3259415252414C49  # "ILARRAY2"
ENTRY = np.dtype([("name", "S24"), ("width", "<u8"), ("offset", "<u8"), ("n", "<u8")])
HEADER = 64


class Texts:
    """The texts of the prepared parts of a segment that is being built. index: its folder, or None for parts alone.
    With ILOGS_TEXT (TextPieces in index/text.hpp) the parts lose their texts to pieces in memory, which go when text.bin
    is there"""

    PIECE = 1 << 28

    def __init__(self, index=None):
        self.pieces = os.environ.get("ILOGS_TEXT", "").split() if index else []
        if not self.pieces:
            return
        self.pieces = [f"/proc/{self.pieces[0]}/fd/{x}" for x in self.pieces[1:]]
        self.whole, self.place = index + "/text.bin", {}
        rows = [line.split(None, 2) for line in open(index + "/parts.txt")]
        size = lambda: sum(map(os.path.getsize, self.pieces))  # noqa: E731
        end = size() if not os.path.exists(self.whole) else 0
        end = os.path.getsize(self.whole) if os.path.exists(self.whole) else end
        for (at, _, part), to in zip(rows, [int(x[0]) for x in rows[1:]] + [end]):
            self.place[part.strip()] = int(at), to - int(at)

    def size(self, part):
        return self.place[part][1] if self.pieces else os.path.getsize(part + ".text")

    def read(self, part, a, e):
        """bytes [a, e) of the text of a part"""
        a, e = int(a), int(e)
        if not self.pieces:
            return self._file(part + ".text", a, e)
        a, e = a + self.place[part][0], e + self.place[part][0]
        if a < e and not os.path.exists(self.whole):
            size = self.PIECE
            some = range(a // size, (e - 1) // size + 1)
            x = [self._file(self.pieces[k], max(a - k * size, 0), min(e - k * size, size)) for k in some]
            if not any(y is None for y in x):
                return x[0] if len(x) == 1 else np.concatenate(x)
        x = self._file(self.whole, a, e) if a < e else np.zeros(0, np.uint8)
        if x is None:
            raise OSError(f"{self.whole} is cut off")
        return x

    @staticmethod
    def _file(path, a, e):
        with open(path, "rb", buffering=0) as f:
            x = np.fromfile(f, np.uint8, e - a, offset=a)
        return x if len(x) == e - a else None


def by_parts(f, n, step=1 << 22):
    """[f(a, b) for the stretches of up to `step` of n events], by several threads: numpy lets others run meanwhile"""
    with concurrent.futures.ThreadPoolExecutor(min(16, os.cpu_count() or 1)) as pool:
        return list(pool.map(lambda a: f(a, min(n, a + step)), range(0, n, step)))


def counted(codes, size, weights=None):
    """np.bincount(codes, weights, minlength=size) for whole numbers"""
    out = np.zeros(size, np.int64 if weights is None else np.float64)
    for x in by_parts(
        lambda a, b: np.bincount(codes[a:b], None if weights is None else weights[a:b], minlength=size), len(codes)
    ):
        out += x
    return out


def starts(codes):
    """where a stretch of equal numbers starts"""
    n = len(codes)
    found = by_parts(lambda a, b: a + 1 + np.flatnonzero(codes[a + 1 : b + 1] != codes[a : min(b, n - 1)]), n)
    return np.concatenate([np.zeros(min(1, n), np.int64), *found])


def spans(codes, size):
    """per number below `size` the first place that has it and the last one + 1; (0, 0) where none has"""
    first, end, at = np.zeros(size, np.int64), np.zeros(size, np.int64), starts(codes)
    of = codes[at]
    first[of[::-1]] = at[::-1]  # the last one that is written stays
    end[of] = np.append(at[1:], len(codes))[: len(at)]
    return first, end


def stamp_of(session):
    """belongs to the session column: a file made for other events is not used. As in arrays.hpp"""
    mix, x = 0x9E3779B97F4A7C15, len(session)
    for v in session[:: len(session) // 1024 + 1].tolist():
        x = (x ^ v) * mix & 0xFFFFFFFFFFFFFFFF
        x ^= x >> 29
    return x


def write(path, arrays, ndocs, stamp):
    """whole or not at all: under another name first"""
    arrays = {k: np.ascontiguousarray(v) for k, v in arrays.items()}
    table, at = np.zeros(len(arrays), ENTRY), HEADER + ENTRY.itemsize * len(arrays)
    for i, (name, a) in enumerate(arrays.items()):
        at += -at % 64
        table[i] = (name.encode(), a.itemsize, at, len(a))
        at += a.nbytes
    with open(path + ".tmp", "wb") as f:
        f.write(np.array([MAGIC, ndocs, len(arrays), at, stamp, 0, 0, 0], np.uint64).tobytes())
        f.write(table.tobytes())
        for t, a in zip(table, arrays.values()):
            f.write(b"\0" * (int(t["offset"]) - f.tell()))
            f.write(a.data if len(a) else b"")
    os.replace(path + ".tmp", path)
    return at


def read(path):
    """name -> array, mapped from the file"""
    raw = np.memmap(path, np.uint8, "r")
    head = raw[:HEADER].view(np.uint64)
    if int(head[0]) != MAGIC or int(head[3]) != len(raw):
        raise ValueError(f"{path} is not a file of arrays, or cut off")
    table = raw[HEADER : HEADER + ENTRY.itemsize * int(head[2])].view(ENTRY)
    types = {1: np.uint8, 4: np.uint32, 8: np.uint64}
    return {
        t["name"].decode(): raw[int(t["offset"]) : int(t["offset"]) + int(t["n"] * t["width"])].view(
            types[int(t["width"])]
        )
        for t in table
    }
