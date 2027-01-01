"""Alternatives whose pieces lie across each other: in A.*B|C.*D a match of the first one can begin before a C and end
behind a D. Every way of reading is forced in turn, on events in which the pieces of 2 to 6 alternatives are mixed, in one
line, over several lines and over the borders of events, against PCRE2.
One of five has a loop instead, which goes over the border of two pieces of a text.
Then long texts, in which each place of the last piece leads back through hundreds of KB: a way that is only tried must
end in time, so no search may take more than 3 times as long as reading all of them, and 50 ms.
RUNS=1: long runs of one kind of byte instead, just shorter and longer than asked for (query/regex/longest.hpp).
  SEED=1 python tests/test_across.py FOLDER [EXPRESSIONS=240]          (ILOGS_PCRE2: path of libpcre2-8.so)"""

import collections
import ctypes
import json
import multiprocessing as mp
import os
import pickle
import random
import signal
import subprocess
import sys
import time

import numpy as np

H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [H, H + "/ilogs_search/builders", H + "/ilogs_search/builders"]
W, COUNT = os.path.abspath(sys.argv[1]), int((sys.argv[2:] or [240])[0])
# what decides how a text is read, each value of it with the scan too, which else runs only where it was faster
SCAN = ["", "ILOGS_SCAN=1", "ILOGS_SCAN=2", "ILOGS_NOSCAN=1"]
WAYS = [
    "ILOGS_SMALL=1",
    "ILOGS_NOROWS=1",
    "ILOGS_RX_STEPS=1",
    "ILOGS_RX_STEPS=20",
    "ILOGS_SHAPES=1",
    "ILOGS_SHAPES=2",
    "ILOGS_SHAPES=3",
]
WAYS += [f"ILOGS_RX_WAY={i}" for i in (1, 2, 3, 4)] + ["DISK=1"]
MODES = SCAN + [f"{x} {y}" for x in WAYS for y in SCAN[1:]]
SCORE = "pii"
LONG, PLACES, ASKED = 24, 1500, 60  # long texts, places in each, seconds until a search is given up


def pcre2():
    """match(expression, ignore case, texts): the numbers of those that match"""
    P, Z = ctypes.c_void_p, ctypes.c_size_t
    x = ctypes.CDLL(os.environ.get("ILOGS_PCRE2", "libpcre2-8.so.0"))
    x.pcre2_compile_8.restype = x.pcre2_match_data_create_8.restype = P
    x.pcre2_compile_8.argtypes = [ctypes.c_char_p, Z, ctypes.c_uint32, P, P, P]
    x.pcre2_match_data_create_8.argtypes = [ctypes.c_uint32, P]
    x.pcre2_match_8.argtypes = [P, ctypes.c_char_p, Z, Z, ctypes.c_uint32, P, P]
    x.pcre2_match_context_create_8.restype = P
    x.pcre2_match_context_create_8.argtypes, x.pcre2_set_match_limit_8.argtypes = [P], [P, ctypes.c_uint32]
    more = x.pcre2_match_context_create_8(None)
    x.pcre2_set_match_limit_8(more, 2**32 - 1)  # it gives up after 10 million steps else

    def match(p, ic, T):
        err, at, p = ctypes.c_int(), Z(), p.encode()
        c = x.pcre2_compile_8(
            p, len(p), 0x400 | 8 * ic, ctypes.byref(err), ctypes.byref(at), None
        )  # MULTILINE, CASELESS
        m = x.pcre2_match_data_create_8(1, None)
        got = [x.pcre2_match_8(c, t, len(t), 0, 0, m, more) if c else -99 for t in T]
        assert min(got) >= -1, (p, min(got))
        return [i for i, g in enumerate(got) if g >= 0]

    return match


def draw(r):
    """an expression, and events made of its pieces"""
    letters = "bcdfghjkqvwxz"
    words = [
        "".join(r.choice(letters) for _ in range(r.choice([3, 4, 5, 7]))) + r.choice(["", "", "7", "_"])
        for _ in range(9)
    ]
    between = [".*"] * 5 + ["[^;]*", ".*?", ".{0,40}", ".{3,200}", r"[\s\S]*", r"[\s\S]{0,300}", "[a-z .]*", ".+"]
    alternatives, pieces = [], []
    for _ in range(r.choice([2, 2, 2, 3, 3, 4, 5, 6])):
        mine = [r.choice(words) for _ in range(r.choice([1, 2, 2, 2, 3]))]
        out = []
        for w in mine:
            c = r.random()
            if c < 0.08:
                w = r"\b" + w
            elif c < 0.14:
                w = "(?<=[ .])" + w
            elif c < 0.2:
                w += "(?=[ .;])"
            elif c < 0.26:
                w += "(?!7)"
            elif c < 0.32:
                w = w[:-1] + "[" + w[-1] + "x]"
            out.append(w)
        x = out[0]
        for w in out[1:]:
            x += r.choice(between) + w
        c = r.random()
        alternatives.append("^" + x if c < 0.04 else x + "$" if c < 0.08 else x)
        pieces.append(mine)
    x = "|".join(alternatives)
    if r.random() < 0.15:
        x = "(?:" + x + ")" + r.choice(["", r"\b", "[ .]"])
    fill = "the of and to in a is that for on it as was be at by an or are not from but this all".split()

    def filler(n):
        o = ""
        while len(o) < n:
            o += r.choice(fill) + r.choice([" ", " ", " ", ". ", "; " if r.random() < 0.2 else " "])
        return o

    T = []
    for _ in range(12):
        order = [(k, w) for k, m in enumerate(pieces) for w in m if r.random() < 0.8]
        r.shuffle(order)
        if r.random() < 0.6:  # those of each alternative in their order, still across the others
            left = {k: iter([w for w in pieces[k] if (k, w) in order]) for k in range(len(pieces))}
            order = [(k, next(left[k], "")) for k, _ in order]
        # around the 8 KB that are read at a time, and the 64 bytes that are looked at at once
        long, t = r.random() < 0.12, ""
        for _, w in order:
            t += filler(r.choice([0, 5, 30, 64, 130, 400] + [2000, 8100, 9000] * long))
            t += (w.upper() if r.random() < 0.05 else w) + r.choice(
                [" ", " ", ".", "; ", "\n" if r.random() < 0.4 else " "]
            )
        t += filler(r.choice([0, 0, 70, 500]))
        if r.random() < 0.2 and len(t) > 40:  # over the border of two events, where nothing matches
            i = r.randrange(len(t))
            T += [t[:i], t[i:]]
        else:
            T.append(t)
    return x, r.random() < 0.15, T


def draw_runs(r):
    """the same for [0-9a-f]{40} and the like, alone, in order, as alternatives and next to other pieces"""
    digits, small = "0123456789", "abcdefghijklmnopqrstuvwxyz"
    kinds = [
        ("[0-9]", digits),
        (r"\d", digits),
        ("[0-9a-f]", digits + "abcdef"),
        ("[a-z]", small),
        ("[A-Z]", small.upper()),
    ]
    kinds += [("[-0-9,. ]", digits + "-,. "), (r"[\[\]{}0-9, -]", "[]{}, -" + digits), (r"\w", small + digits + "_")]
    kinds += [
        ("[A-Za-z0-9+/=]", small + small.upper() + digits + "+/="),
        ("[0-9:]", digits + ":"),
        (r"[^\s]", small + ".;"),
    ]
    lengths = [7, 8, 8, 9, 12, 20, 32, 40, 63, 64, 65, 128, 254, 255, 256, 300]

    def run():
        (x, of), n = r.choice(kinds), r.choice(lengths)
        return x + "{%d%s}" % (n, r.choice(["", ",", ",", ",%d" % (n + r.choice([0, 1, 9])), ",400"])), of, n

    parts, pieces = [], []
    for _ in range(r.choice([1, 1, 1, 2, 3])):
        some = [run() for _ in range(r.choice([1, 1, 1, 2]))]
        x = r.choice(["", " ", "; ", ".*"]).join(s[0] for s in some)
        c = r.random()
        x = r"\b" + x if c < 0.1 else x + r"\b" if c < 0.2 else "id=" + x if c < 0.3 else x + "z" if c < 0.35 else x
        parts.append("^" + x if 0.35 < c < 0.4 else x + "$" if 0.4 < c < 0.45 else x)
        pieces += some
    T = []
    for _ in range(12):
        t = ""
        for _, of, n in r.sample(pieces, r.randint(1, len(pieces))) * r.choice([1, 1, 2]):
            t += r.choice(["", "id=", "the ", "\n", "; "])
            t += "".join(r.choice(of) for _ in range(max(1, n + r.choice([-2, -1, -1, 0, 0, 1, 5, -n // 2, 60]))))
            t += r.choice(["", " ", "; ", "z", "\n", " of it"])
        i = r.randrange(len(t))
        T += [t[:i], t[i:]] if r.random() < 0.2 and 0 < i else [t]
    return "|".join(parts), r.random() < 0.15, T


def over_pieces(r):
    """an expression with a loop between two pieces, and texts in which its match lies over a border of the 8 KB that are
    read at a time, the loop ending at any place around it"""
    loop, inside = r.choice([(r"\w", "w"), ("[a-z]", "k"), ("[^;]", "a "), (r"\S", "x7")])
    a, b = r.choice(["#", "%q", r"\d", "qz", "[=@]"]), r.choice([";", ";foo", ";[A-Z]", ";;"])
    x = f"{a}{loop}{r.choice(['*', '+', '{0,400}'])}{b}"
    then = r.choice(["", "", "%", "yy", "[QZ]9"])  # a gap and one more piece
    if then:
        x += r.choice([".*", "[^;]*", r"[\s\S]*"]) + then
    if r.random() < 0.3:
        x += "|" + r.choice(["zzq", "QQ.*ZZ", r"~\w*~"])
    fill = "the of and to in a is that for on it as was be at by an or are not from but this all".split()
    base, T = " ".join(r.choice(fill) for _ in range(20000)), []
    for _ in range(10):
        n = r.choice([1, 30, 64, 100, 200, 390])
        m = {r"\d": "7", "[=@]": "@"}.get(a, a) + (inside * n)[:n] + b.replace("[A-Z]", "Q")
        i, k = 8192 * r.choice([1, 1, 2, 3]) - r.randrange(len(m) + 3), r.randrange(40000)
        t = base[k : k + i - 1] + " " + (m if r.random() < 0.8 else m[:-1]) + " "
        t += base[: r.choice([0, 100, 9000])] + then.replace("[QZ]", "Z")
        T.append(t + base[: r.choice([0, 100, 9000])])
    return x, False, T


def long_texts(r):
    """expressions, and texts of about 400 KB with many places of their last pieces. Those of the
    first ones come after them, but in a few texts"""
    words = ["".join(r.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(r.randrange(3, 9))) for _ in range(4000)]
    T = []
    for i in range(LONG):
        t = [r.choice(words) for _ in range(60000)]
        for j in r.sample(range(3000, 59000), PLACES):
            t[j] = f"fo_bar{r.choice(words)}" if j % 2 else f"{r.randrange(10**4):04d}x{r.choice(words)}"
        for j in range(0, 1000, 2):  # what ends a loop: a loop is taken for endless where this is rarer than 1 in 4096
            t[j] = "\n" if j % 4 else ";"
        for j in range(59000, 60000):  # so often that they are no rare strings
            t[j] = "zname" if j % 2 else "QRS"
        if i % 8 == 0:
            t[r.randrange(1500, 50000)] = "zname QRS"
        T.append(" ".join(t))
    return ["zname.*o_bar", "[A-Z]{3}[^;]*[0-9]{4}x", "zname.*o_bar|QRS[^;]*[0-9]{4}x", "(zname|QRS)[^;]*r[a-f]"], T


def long_child():
    """each search in the long texts: the answer and its seconds"""
    from search import Search

    S = Search(W + "/long", ram="DISK" not in os.environ)
    S.raw("warm", threads=1)
    for x in pickle.load(open(W + "/long.pkl", "rb")):
        for threads in (1, 4):
            for kind, ask in (("count", dict(count=True, limit=0)), ("newest", dict(limit=10)),
                              ("score", dict(limit=10, rank=SCORE))):  # fmt: skip
                signal.alarm(ASKED)  # ends the process, also within the search
                t = time.time()
                a = S.raw(regex=x, threads=threads, **ask)
                t = time.time() - t
                got = a["events"] if kind == "count" else sorted(int(d) for d in a["top"])
                print(json.dumps([x, threads, kind, got, t]), flush=True)


def child():
    """asks all expressions in the mode of the environment; prints what differs"""
    from search import Search

    Q, N, source, scores = pickle.load(open(W + "/work.pkl", "rb"))
    S = Search(W + "/index", ram="DISK" not in os.environ)
    r, bad, asked = random.Random(5), collections.Counter(), 0
    one = np.array([x == "a" for x in source])
    for x, ic, right in Q:
        for a in (False, True):  # with a filter
            want = right[one[right]] if a else right
            q = dict(
                regex=x, ignore_case=ic, threads=r.choice([1, 1, 4]), **(dict(where=["source", "Eq", "a"]) if a else {})
            )
            new = want[::-1]
            g = dict(collections.Counter(source[i] for i in want))
            k = r.choice([1, 10])
            best = want[np.lexsort((-want, -scores[want]))][:10]
            for kind, ask, y in (
                ("count", lambda: S.raw(count=True, limit=0, **q)["events"], len(want)),
                ("newest", lambda: list(S.raw(limit=k, **q)["top"]), new[:k].tolist()),
                ("count and newest", lambda: (lambda o: [o["events"], *o["top"]])(S.raw(count=True, limit=10, **q)), [len(want), *new[:10]]),
                ("score", lambda: list(S.raw(limit=10, rank=SCORE, **q)["top"]), best.tolist()),
                ("by group", lambda: dict(S.raw(limit=0, by="source", **q)["groups"]), g),
            ):  # fmt: skip
                asked += 1
                signal.alarm(ASKED)
                try:
                    got = ask()
                except RuntimeError as e:  # of the scan, which counts in the tests what it reads
                    got = str(e)
                if got != y:
                    bad[kind] += 1
                    if sum(bad.values()) < 3:
                        print(
                            "DIFFERENT",
                            kind,
                            repr(x),
                            "ignore_case" * ic,
                            "filter" * a,
                            str(got)[:80],
                            "for",
                            str(y)[:80],
                        )
    print(asked, sum(bad.values()), dict(bad))


def scores_of(index):
    for line in open(index + "/scores.txt"):
        name, kind, at, n, _ = line.split()
        if name == SCORE:
            from archived import column_data

            return np.frombuffer(column_data(index, "scores"), kind, int(n), offset=int(at)).astype(np.int64)


def right(q):
    return np.array(pcre2()(q[0], q[1], ALL), np.int64)


if __name__ == "__main__":
    if "ACROSS" in os.environ:
        sys.exit(long_child() if os.environ["ACROSS"] == "long" else child())
    from add import build

    r = random.Random(int(os.environ.get("SEED", 1)))
    os.makedirs(W, exist_ok=True)
    Q, T = [], []
    for i in range(COUNT):
        x, ic, t = draw_runs(r) if "RUNS" in os.environ else over_pieces(r) if i % 5 == 4 else draw(r)
        Q.append((x, ic))
        T += t
    # a loop counts as a gap when it allows more than 64 of the bytes that occur: all printable ones, and some others
    T += ["".join(map(chr, range(32, 127))), "".join(map(chr, range(126, 31, -1))), "é ü ß 漢字 ∑ 🙂 ñ ø"]
    source = [r.choice("aab") for _ in T]
    with open(W + "/logs.jsonl", "w") as f:
        f.writelines(json.dumps({"text": t, "source": s}) + "\n" for t, s in zip(T, source))
    build([W + "/logs.jsonl"], W + "/index", 8, 0, (SCORE,), several=True)
    ALL = [t.encode() for t in T]
    with mp.get_context("fork").Pool(min(16, os.cpu_count())) as p:
        found = p.map(right, Q, 4)
    scores = scores_of(W + "/index")
    pickle.dump(([(*q, y) for q, y in zip(Q, found)], len(T), source, scores), open(W + "/work.pkl", "wb"))
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("ILOGS_") or k in ("ILOGS_PCRE2", "ILOGS_BUILD", "ILOGS_BIN")
    }

    def run(mode, what="1"):
        e = dict(env, ACROSS=what, **dict(x.split("=") for x in mode.split()))
        o = subprocess.run([sys.executable, os.path.abspath(__file__), W], env=e, capture_output=True, text=True)
        return mode, o.returncode, o.stdout, o.stderr

    from multiprocessing.pool import ThreadPool

    asked = wrong = 0
    for mode, code, out, err in ThreadPool(min(len(MODES), max(4, os.cpu_count() // 4))).imap(run, MODES):
        lines = out.strip().split("\n")
        if code or not lines[-1][:1].isdigit():
            wrong += 1
            late = f"a search did not end in {ASKED} s" if code == -signal.SIGALRM else "FAILED"
            print(f"{mode or 'as it chooses'}: {late}", err.strip()[-300:])
            continue
        n, k = map(int, lines[-1].split()[:2])
        asked, wrong = asked + n, wrong + k
        if k:
            print(
                f"{mode or 'as it chooses'}: {k} of {n} different",
                lines[-1].split(" ", 2)[2],
                *lines[:-1][:1],
                sep="\n   ",
            )
    # the long texts, one way after the other, as times are compared
    LX, T2 = long_texts(r)
    with open(W + "/long.jsonl", "w") as f:
        f.writelines(json.dumps({"text": t}) + "\n" for t in T2)
    build([W + "/long.jsonl"], W + "/long", 8, 0, (SCORE,), several=True)
    pickle.dump(LX, open(W + "/long.pkl", "wb"))
    ALL = [t.encode() for t in T2]
    truth, by = {}, scores_of(W + "/long")
    for x in LX:
        d = right((x, False))
        truth[x, "count"], truth[x, "newest"] = len(d), d[-10:].tolist()
        truth[x, "score"] = sorted(d[np.lexsort((-d, -by[d]))][:10].tolist())
    reading, slow = {}, [(-1e9, "")]

    def long_faults(mode):
        """the searches in this way, and what is wrong"""
        _, code, out, err = run(mode, "long")
        lines, bad = [json.loads(x) for x in out.strip().split("\n") if x], []
        if code:
            why = f"one did not end in {ASKED} s" if code == -signal.SIGALRM else "FAILED " + err.strip()[-300:]
            bad.append(f"after {len(lines)} searches {why}")
        # a way that is forced has a second for each of its two parts; without rows.bin, which every build writes, the
        # events of the rows take ten times as long as the plans expect
        more = 0.05 + 2 * any(x in mode for x in ("SMALL", "RX_STEPS", "NOROWS"))
        for x, threads, kind, got, t in lines:
            key = (x, threads, kind)
            all_read = reading.setdefault(key, t)
            y = truth[x, kind]
            if got != y or t > 3 * all_read + more:
                bad.append(f"{key}: {got}, right {y}, {t:.3f} s, reading {all_read:.3f} s")
            slow.append((t - 3 * all_read - more, f"{t:.3f} s, reading {all_read:.3f} s, {mode} {key}"))
        return len(lines), bad

    def long_way(mode):
        many, bad = long_faults(mode)
        if bad:  # another program can have taken the time: only what is wrong twice
            of = [x.split(")")[0] if x[0] == "(" else "end" for x in long_faults(mode)[1]]
            bad = [x for x in bad if (x.split(")")[0] if x[0] == "(" else "end") in of]
        return mode, many, bad

    first = [long_way("ILOGS_NOROWS=1")]  # reads all of them
    for mode, many, bad in [*first, *ThreadPool(max(1, min(8, os.cpu_count() // 8))).imap(long_way, MODES)]:
        asked, wrong = asked + many, wrong + len(bad)
        for x in bad[:3]:
            print(f"long texts, {mode or 'as it chooses'}: {x}")
    print("long texts: the slowest search", max(slow)[1])
    sizes = [len(y) for y in found]
    print(
        f"across: {len(T)} events, {COUNT} expressions with {min(sizes)} to {max(sizes)} matches, {len(MODES)} ways, {asked} searches, {wrong} different"
    )
    sys.exit(wrong > 0)
