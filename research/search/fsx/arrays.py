"""Files of named arrays (LAYOUT.md): write(path, arrays, ndocs, stamp) and read(path)"""

import os

import numpy as np

MAGIC = 0x3259415252414C49  # "ILARRAY2"
ENTRY = np.dtype([("name", "S24"), ("width", "<u8"), ("offset", "<u8"), ("n", "<u8")])
HEADER = 64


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
        f.flush()
        os.fsync(f.fileno())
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
