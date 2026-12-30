"""The automaton alone on one long event that needs very many states: the memory stays small and the answer right. A few seconds. HUGE=1: more states than their
numbers can hold (2 minutes, and up to 30 GB if they were kept). python tests/test_states.py"""

import ctypes, os, random, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import rxparse

lib = os.path.join(tempfile.mkdtemp(), "states.so")
zstd = os.environ.get("ZSTD", "/data20/chandan.singh/fast-search/src/zstd/lib")
subprocess.check_call(
    [
        "g++",
        "-O2",
        "-march=native",
        "-std=c++17",
        "-shared",
        "-fPIC",
        "-I.",
        "-I" + zstd,
        "../tests/test_states.cpp",
        "-o",
        lib,
    ],
    cwd=HERE + "/ilogs_search",
    stderr=subprocess.DEVNULL,
)
L = ctypes.CDLL(lib)
U, Z = ctypes.c_uint64, ctypes.c_size_t
L.states_find.restype = ctypes.c_long
L.states_find.argtypes = [ctypes.c_char_p, Z, ctypes.c_char_p, Z, ctypes.POINTER(U), ctypes.POINTER(U)]
r = random.Random(int(os.environ.get("SEED", 1)))
letters = lambda n: bin(r.getrandbits(n) | 1 << n)[3:].encode().translate(bytes.maketrans(b"01", b"ab"))
END = b"DEFGHIJKLMNOPQRSTUVWXYZ0123456789zw"
HUGE = os.environ.get("HUGE") == "1"
n, k = (60000000, 25) if HUGE else (2000000, 20)
body, tail = letters(n), letters(k)
# (expression, whether it matches when the letter k + 1 before END is c)
CASES = [(rb"[ab]*a[ab]{%d}(?:cq3|%s)" % (k, END), lambda c: c == b"a")]
if not HUGE:
    CASES += [
        (rb"a[^x]{20}D(?=EF)", lambda c: c == b"a"),
        (rb"b[^x]{20}D(?!EF)", lambda c: False),
        (rb"(?<=a)[ab]{20}DE\B", lambda c: c == b"a"),
        (rb"a[^x]{20}\bDE", lambda c: False),
        (rb"(?:aa|bb|ab|ba)[^x]{150}DE(?=FG)", lambda c: True),
        (rb"[ab]a[^x]{150}DE(?=FG)", lambda c: text[-len(END) - 151 :][:1] == b"a"),
    ]
bad = 0
for x, right in CASES:
    for c in (b"a", b"b"):
        text = body + c + tail + END
        size, states, t = U(), U(), time.time()
        prog, want = rxparse.program(x, False), right(c)
        got = L.states_find(prog, len(prog), text, len(text), size, states)
        ok = (got >= 0) == want and got >= -1 and size.value < 300e6
        bad += not ok
        print("ok   " if ok else "WRONG", x.decode()[:50], c.decode(), "match ends at", got, "right:", want,
              f"{states.value} states, {size.value / 1e6:.0f} MB, {time.time() - t:.1f} s", flush=True)  # fmt: skip
if not HUGE and not bad:  # many threads at once share a limit, 1 GB and 8 MB for each. (Without one they take 60 GB)
    x, text, most, N, t = rb"[ab]a[^x]{150}DE(?=FG)", body + END, U(), 40, time.time()
    prog = rxparse.program(x, False)
    want = len(body) + 4 if body[-151:-150] == b"a" else -1  # known behind the lookahead
    L.states_many.argtypes = [ctypes.c_char_p, Z, ctypes.c_char_p, Z, ctypes.c_int, ctypes.c_long, ctypes.POINTER(U)]
    good = L.states_many(prog, len(prog), text, len(text), N, want, most)
    ok = good == N and most.value < 2.2e9  # (vectors have up to twice the room that they use)
    bad += not ok
    print(
        "ok   " if ok else "WRONG",
        good,
        "of",
        N,
        f"threads right, {most.value / 1e6:.0f} MB in all, {time.time() - t:.1f} s",
    )
sys.exit(bad > 0)
