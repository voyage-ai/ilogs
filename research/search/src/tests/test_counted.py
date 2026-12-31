"""Repeats with a count, 64 places of a text at a time (query/regex/gaps.hpp): drawn expressions on short texts, whole and
in parts, against the automaton (where the first match to end does, and where it begins) and Python's re (is there one?). The counts lie around
the borders of the blocks of 64. Then one text on which the automaton takes seconds per MB.
  SEED=1 python tests/test_counted.py [SECONDS=20]"""

import ctypes
import os
import random
import re
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import rxparse

lib = os.path.join(tempfile.mkdtemp(), "counted.so")
zstd = os.environ.get("ZSTD", "/data20/chandan.singh/fast-search/src/zstd/lib")
subprocess.check_call(
    [*"g++ -O2 -march=native -std=c++17 -shared -fPIC -I.".split(), "-I" + zstd, "../tests/test_counted.cpp", "-o", lib],
    cwd=HERE + "/ilogs_search",
    stderr=subprocess.DEVNULL,
)
L = ctypes.CDLL(lib)
Z, U, P = ctypes.c_size_t, ctypes.c_uint64, ctypes.c_void_p
L.counted_open.restype, L.counted_open.argtypes, L.counted_close.argtypes = P, [ctypes.c_char_p, Z], [P]
L.counted_find.restype = ctypes.c_long
L.counted_find.argtypes = [P, ctypes.c_int, ctypes.c_char_p, Z, Z, Z, Z, ctypes.POINTER(U)]
L.counted_back.restype, L.counted_back.argtypes = ctypes.c_long, [P, ctypes.c_int, ctypes.c_char_p, Z, Z]
r = random.Random(int(os.environ.get("SEED", 1)))
LETTERS = [b"a", b"b", b"x", b"_", b" ", b"-", b"\n", "é".encode(), b"1", b"a", b"b"]
CLASSES = ["a", "b", "x", "[^x]", "[ab]", "[^a]", r"\w", r"\s", r"\W", r"\d", ".", "(?s:.)", r"[^\n]", "[a-z]", r"[^\s-]"]
FEW = [0, 0, 0, 1, 1, 2, 3, 8, 31, 40, 62, 63, 64, 65, 100, 127, 128, 129, 130, 200]


def item(depth):
    z, a = r.random(), r.choice(FEW)
    b = max(1, a + r.choice([0, 1, 2, 7, 60, 62, 63, 64, 65, 127, 128, 190]))
    if z < 0.4:
        return r.choice(CLASSES)
    if z < 0.75:
        return r.choice(CLASSES) + r.choice(["{%d,%d}" % (a, b)] * 3 + ["{%d,}" % a, "{%d}" % b, "{%d,%d}?" % (a, b), "*", "+"])
    if z < 0.8:
        return r.choice([r"\b", r"\B", "(?=[ab])", "(?<=[ab_])", "$"])
    if depth < 2 and z < 0.92:
        inner = "|".join(sequence(depth + 1) for _ in range(r.choice([1, 2, 3])))
        return f"(?:{inner})" + r.choice(["", "", "?", "{1,2}", "{0,3}"])
    return r.choice(["ab", "bax", "x_"])


def sequence(depth=0):
    return "".join(item(depth) for _ in range(r.choice([1, 2, 3, 4] if not depth else [1, 1, 2])))


def text():
    c = r.random()
    w = LETTERS if c < 0.4 else r.sample(LETTERS, 3) if c < 0.7 else [r.choice(LETTERS)] * 40 + r.sample(LETTERS, 3)
    return b"".join(r.choice(w) for _ in range(r.choice([0, 1, 5, 63, 64, 65, 128, 129, 300, 700])))


taken = texts = found = starts = bad = 0
far, end = U(), time.time() + float((sys.argv[1:] or [20])[0])
while time.time() < end and bad < 5:
    x = sequence().encode()
    prog = rxparse.program(x, False)
    o = prog and L.counted_open(prog, len(prog))
    if not o:
        continue
    taken += 1
    for _ in range(8):
        t = text()
        n = len(t)
        want, got = (L.counted_find(o, i, t, 0, n, n, n, far) for i in (0, 1))
        texts, found = texts + 1, found + (want >= 0)
        # Python takes a power of the length for each repeat; most of them are left to the automaton
        real = bool(re.search(x, t, re.M)) if n < 130 and b"$" not in x and len(re.findall(rb"[{*+]", x)) < 3 else want >= 0
        # in two parts, the second from where the first one stopped: the same answer
        k = r.randrange(n + 1)
        parts = L.counted_find(o, 1, t, 0, k, n, n, far)
        if parts < 0:
            parts = L.counted_find(o, 1, t, max(k, far.value), n, n, n, far)
        if got != want or real != (got >= 0) or (parts >= 0) != real:
            bad += 1
            print("WRONG", x, t if n < 200 else n, "loop", got, "automaton", want, "re", real, "in parts", k, parts)
            break
        # where the match begins that ends there, and from any other place
        for e in {got, r.randrange(n + 1)} - {-1}:
            a, b = (L.counted_back(o, i, t, e, n) for i in (0, 1))
            starts += a >= 0
            if a != b:
                bad += 1
                print("WRONG START", x, t if n < 200 else n, "end", e, "loop", b, "automaton", a)
                break
    L.counted_close(o)
print(taken, "expressions,", texts, "texts,", found, "with a match,", starts, "starts,", bad, "wrong")
t = bytes(r.choices(b"ab", k=1 << 20))
prog = rxparse.program(b"a[^x]{900}bq1", False)
o = L.counted_open(prog, len(prog))
for s in (t, t + b"bq1"):
    a = time.time()
    got, want = L.counted_find(o, 1, s, 0, len(s), len(s), len(s), far), len(s) if s[-904:-903] == b"a" and s != t else -1
    a = time.time() - a
    slow = a > 0.1
    bad += got != want or slow
    print("WRONG" if got != want else "SLOW" if slow else "ok", "a[^x]{900}bq1 on 1 MB:", got, want, f"{a * 1e3:.2f} ms")
print("FAILED" if bad else "ok")
sys.exit(bad != 0)
