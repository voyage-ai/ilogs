"""exact.hpp alone against Python's re, on short random texts of few letters, where all kinds of coincidences happen:
is there a match, and where does the first one begin and end? test_exact.py [n]; SEED. LONG=1: also texts of 20 to 60 KB,
which use other ways to find a string again. SMALL=1: groups of parts that can all be empty, with references to them, on each
of the texts of up to 5 letters out of three."""

import ctypes, itertools, os, random, re, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import rxparse

lib = os.path.join(tempfile.mkdtemp(), "exact.so")
subprocess.check_call(
    "g++ -O2 -march=native -std=c++17 -shared -fPIC -I. -I".split()
    + [os.environ.get("ZSTD", "/data20/chandan.singh/fast-search/src/zstd/lib"), "../tests/test_exact.cpp", "-o", lib],
    cwd=HERE + "/ilogs_search",
    stderr=subprocess.DEVNULL,
)
L = ctypes.CDLL(lib)
L.exact_open.restype = L.exact_walk.restype = ctypes.c_void_p
P, Z, U = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint64
L.exact_open.argtypes, L.exact_walk.argtypes, L.exact_close.argtypes = [ctypes.c_char_p, Z], [P], [P, P]
L.exact_match.argtypes = [P, ctypes.c_char_p, Z, U, ctypes.POINTER(U), ctypes.POINTER(Z)]
r = random.Random(int(os.environ.get("SEED", 1)))
MOST = 10**9  # steps, as in pcre.hpp
unroll = rxparse._unroll
one = lambda: r.choice(["a", "b", "c", r"\w", ".", "[ab]", "[^a]", " ", r"\W", "[a-c]", "B", r"\n", "_"])
rep = lambda: r.choice(["*", "+", "?", "{2}", "{1,3}", "{2,}", "{0,5}", "*?", "+?", "??", "{1,2}?"])
if sys.version_info >= (3, 11):
    rep = lambda f=rep: f() if r.random() < 0.9 else r.choice(["*+", "++", "?+", "{1,3}+"])


def piece(depth, groups):
    x = r.random()
    if x < 0.4:
        return one() + (rep() if r.random() < 0.45 else "")
    if x < 0.6 and groups[0]:
        return "\\%d" % r.randint(1, groups[0]) + (rep() if r.random() < 0.15 else "")
    if x < 0.68:
        return r.choice([r"\b", "^", "$", r"\B", r"\A", r"(?:\b|(?<=\\[nrt]))"])
    if depth > 2:
        return one()
    if x < 0.85:
        s = "(" + body(depth + 1, groups) + ")"
        groups[0] += 1  # after its end: a group is not open where it is referred to
        return s + (rep() if r.random() < 0.25 else "")
    if x < 0.9:
        return "(?:" + body(depth + 1, groups) + ")" + rep()
    if x < 0.94 and sys.version_info >= (3, 11):
        return "(?>" + body(depth + 1, groups) + ")"
    if x < 0.98:
        return r.choice(["(?=", "(?!"]) + body(depth + 1, groups) + ")"
    return r.choice(["(?<=", "(?<!"]) + one() + one() + ")"


def body(depth, groups):
    s = "".join(piece(depth, groups) for _ in range(r.randint(1, 4)))
    return s + "|" + "".join(piece(depth, groups) for _ in range(r.randint(1, 2))) if r.random() < 0.15 else s


USUAL = [r"(\w+).*\1", r"\b(\w+)\b.*\b\1\b", r"(\w{3,}) .*c\1", r"<(\w+)>[^<]*</\1>", r"(\w+)\W+\1b", r"(a+)(b*).*\2\1c",
         r"([ab]+).*\1_", r"(?i)(\w{4,})\W.*\1\n", r"(\w+)(?!.*\1).*_", r"(?=.*?(\w\w))c\1", r"(\w+) (\w+).*\2 \1",
         r"([ab]{3,}).*_\1", r"(\w{4,}).*[ _]\1c", r"(a+)[ab]*c\1", r"((\w{2,})).+ \2", r"(?>\w+) \w_", r"(\w+)_c"]  # fmt: skip


def text():
    n = r.choice([3, 8, 20, 60, 150])
    if os.environ.get("LONG") and r.random() < 0.05:
        n = r.randint(20000, 60000)
        words = ["".join(r.choice("abcABC_defg") for _ in range(r.randint(1, 9))) for _ in range(r.choice([20, 5000]))]
        return " ".join(r.choice(words) for _ in range(n // 5))[:n].encode()
    t = "".join(r.choice(r.choice(["ab", "ab c", "abcB_ \n<>/", "abc "])) for _ in range(n))
    for _ in range(r.choice([0, 0, 0, 1, 3])):  # one letter many times
        i = r.randint(0, n)
        t = t[:i] + r.choice("aab_") * r.randint(3, 30) + t[i:]
    return t.rstrip("\n").encode()


def empties():
    """an expression with a group of parts that can be empty, which is referred to"""
    part = lambda: r.choice(["[ab]", "a", "b", r"\w", "[^ ]", "(?:a|b)", "(?:ab|a)"]) + r.choice(["*", "*?", rep()])
    some = lambda: r.choice(["(?:%s){2}", "(?:%s){1,2}", "(?:%s){2}?", "(?:%s|b*)", "(?:%s)?", "%s"]) % part()
    group = "(" + "".join(some() for _ in range(r.randint(1, 3))) + ")"
    between = r.choice(["", "", "", " ", "[ab]*", ".*", ".*?", r"\W*", r"\b"])
    end = r.choice(["_", "[ab_]", r"[ab]\W", r"[ab]\W+?", "b", r"\1_", r"\1*_", "$", ""])
    if (
        r.random() < 0.7
    ):  # shortcuts of a repeat that everything begins with: `echo` (the group is its text), `slides` (one byte many times)
        run = lambda: (
            r.choice(["a", "[ab]", r"\w", "[^ ]", "[^_]"]) + r.choice(["*", "+", "*?", "+?", "{2,}", "{1,}?", "*+"])
        )
        cond = lambda: r.choice(["", "", "", r"\b", r"\B", "(?=a)", "(?!b)", "(?<=a)", "(?<!b)", "(?<=aa)"])
        sep = lambda: r.choice(["", "", "", " ", "_", "b", "[ab]", ".", "(?:a|b)", "(?:a| )", "a{2}"])
        x = r.choice(["(%s)", "(%s)", "((%s))", "%s", "(%s%s)", "(?:(%s)|b)", "(?:(%s)%s)+", "(?:(%s)%s){2}"])
        x = x.replace("%s", "\0", 1).replace("\0", run()).replace("%s", r.choice([run(), run(), sep()]))
        y = r.choice([run, run, sep])() if r.random() < 0.6 else ""
        ref = (
            r.choice([r"\1", r"\1", r"\1*", r"\1+", r"(?:\1|\1b)", r"(?=\1)", r"(?!\1)", ""])
            if "(" in x.replace("(?:", "")
            else ""
        )
        return (
            cond()
            + x
            + cond()
            + y
            + cond()
            + sep()
            + ref
            + r.choice(["", "_", "$", " ", r"\b", "[ab]", "b", "(?<=ab)"])
        )
    return r.choice(["", "", "", "^", r"\b", " ", "b?"]) + group + between + "\\1" + end


SMALL = os.environ.get("SMALL")
every = ["".join(t).encode() + b"_" for k in range(1, 6) for t in itertools.product("ab ", repeat=k)]
ok = bad = skip = late = gave = other = 0
import signal


def stop(*a):
    raise TimeoutError


signal.signal(signal.SIGALRM, stop)


def pcre2(p, ic, t):
    """(1, where its first match is) or (0, None), as the search asks it: the one that has to be right"""
    x = ctypes.CDLL(os.environ.get("ILOGS_PCRE2", "libpcre2-8.so.0"))
    x.pcre2_compile_8.restype = x.pcre2_match_data_create_8.restype = P
    x.pcre2_get_ovector_pointer_8.restype = ctypes.POINTER(Z)
    x.pcre2_compile_8.argtypes = [ctypes.c_char_p, Z, ctypes.c_uint32, P, P, P]
    x.pcre2_match_data_create_8.argtypes = [ctypes.c_uint32, P]
    x.pcre2_match_8.argtypes = [P, ctypes.c_char_p, Z, Z, ctypes.c_uint32, P, P]
    x.pcre2_get_ovector_pointer_8.argtypes = x.pcre2_code_free_8.argtypes = x.pcre2_match_data_free_8.argtypes = [P]
    err, at = ctypes.c_int(), Z()
    c = x.pcre2_compile_8(p, len(p), 0x400 | 8 * ic, ctypes.byref(err), ctypes.byref(at), None)  # MULTILINE, CASELESS
    m = x.pcre2_match_data_create_8(1, None)
    n = x.pcre2_match_8(c, t, len(t), 0, 0, m, None) if c else -99
    v = x.pcre2_get_ovector_pointer_8(m)
    y = (1, (v[0], v[1])) if n >= 0 else (0 if n == -1 else n, None)
    x.pcre2_match_data_free_8(m)
    x.pcre2_code_free_8(c)
    return y


def unrolled(p, ic, prog):
    """whether groups with what refers to them became alternatives: \\w+(.)\\1 is \\w+(?:aa|bb|..). These find the same
    events and starts, but which of them comes first, and so the end, can be another than PCRE2 takes"""
    rxparse._unroll = lambda q, *a, **k: list(q)
    try:
        return rxparse.program(p, ic) != prog
    finally:
        rxparse._unroll = unroll


for _ in range(int(sys.argv[1]) if len(sys.argv) > 1 else 3000):
    p = empties() if SMALL else r.choice(USUAL) if r.random() < float(os.environ.get("USUAL", 0.1)) else body(0, [0])
    ic = r.random() < 0.2
    if re.search(r"\)(?:[*+?]|\{[\d,]*\})\+", p) and "\\" in p:
        skip += 1  # re mixes up the groups inside a possessive repeat (PCRE2 and exact.hpp agree)
        continue
    try:
        R = re.compile(p.encode(), re.M | (re.I if ic else 0))
        prog = rxparse.program(p.encode(), ic)
    except (re.error, OverflowError, RecursionError):
        skip += 1
        continue
    x = L.exact_open(prog, len(prog)) if prog else None
    if not x:
        skip += 1
        continue
    w = L.exact_walk(x)
    # lazy, or a loop, perhaps of what can be empty
    loose = re.search(r"[*+?}]\?|\)[*+?{]", p) or unrolled(p.encode(), ic, prog)
    for t in every if SMALL else (text() for _ in range(8)):
        signal.setitimer(signal.ITIMER_REAL, 1)
        try:
            m = R.search(t)
            signal.setitimer(signal.ITIMER_REAL, 0)
        except TimeoutError:
            late += 1
            continue
        steps, at = U(0), (Z * 2)()
        got = L.exact_match(w, t, len(t), MOST, ctypes.byref(steps), at)
        if got == -1:  # not decided: the search counts it in regex_gave_up. That is no wrong answer, but has to be rare
            assert steps.value > MOST, ("gave up too early", steps.value, p)
            gave += 1
            continue
        want = m is not None
        # (the end: a program without references does not say that a repeat is lazy, and engines differ on loops of
        # what can be empty)
        same = not m or tuple(at) == m.span() or (at[0] == m.start() and loose)
        if got == want and same:
            ok += 1
        elif (got, tuple(at) if got else None) == pcre2(p.encode(), ic, t):
            other += 1  # re differs from both, as it counts the rounds of a loop that match nothing in another way
        else:
            bad += 1
            if bad < 15:
                print("DIFFERENT", got, tuple(at), m and m.span(), repr(p), ic, t[:200], steps.value)
    L.exact_close(x, w)
often = gave > max(2, ok // 2000)
print(
    "FAILED" if bad or often else "ok",
    ok,
    "different",
    bad,
    "skipped",
    skip,
    "too slow for re",
    late,
    "gave up",
    gave,
    "only re differs",
    other,
)
sys.exit(bad > 0 or often)
