"""The newest, the best by a score or by time, the oldest, all events and their numbers, for strings with typos or in any
case together with other conditions: the ways to search that take turns by the clock, against brute force. Few strings
have stored sets of events, as in a large segment.
  SEED=1 python tests/test_turns.py FOLDER [ROUNDS=3] [EVENTS=20000]
ILOGS_BUILD=build_clock: also with the clock for tests, which lets them change over anywhere"""

import collections
import json
import os
import random
import shutil
import sys

import numpy as np

H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [H, H + "/ilogs_search/builders", H + "/ilogs_search/builders"]
from add import build
from search import Search

W = os.path.abspath(sys.argv[1])
ROUNDS, SIZE = [int(x) for x in (sys.argv[2:4] + ["3", "20000"][len(sys.argv[2:4]) :])]
SEED = int(os.environ.get("SEED", 1))
CLOCK = os.environ.get("ILOGS_BUILD") == "build_clock"
r = random.Random(SEED)
VOC = [
    "alpha",
    "beta",
    "Return",
    "return",
    "value",
    "Error",
    "error",
    "x",
    "self",
    "caf\u00e9",
    "aaaa",
    "abab",
    "0123",
    "\n",
]
NONE_ICASE = '"Retry" is not left out' not in open(H + "/search.py").read()  # `none` goes with ignore_case


def text():
    if r.random() < 0.04:
        return ""
    n = r.choice([1, 3, 8, 30]) if r.random() > 0.01 else 400
    return "".join(r.choice(VOC) + r.choice([" ", " ", "", " " * r.randrange(1, 12), ","]) for _ in range(n))


def near(T, p, k):
    """which of the texts have a string within k typos of p: the states of all texts at once, a byte at a time"""
    order = np.argsort([-len(t) for t in T], kind="stable")
    size = np.array([len(T[i]) for i in order])
    data = np.frombuffer(b"".join(T[i] for i in order), np.uint8)
    at = np.concatenate([[0], np.cumsum(size)[:-1]]).astype(np.int64)
    eq = np.zeros(256, np.uint64)
    for i, c in enumerate(p):
        eq[c] |= np.uint64(1 << i)
    one, end = np.uint64(1), np.uint64(1 << (len(p) - 1))
    R = [np.full(len(T), (1 << e) - 1, np.uint64) for e in range(k + 1)]
    found = np.zeros(len(T), bool)
    for j in range(int(size.max(initial=0))):
        n = int(np.searchsorted(-size, -j, "left"))  # the texts with more than j bytes
        b = eq[data[at[:n] + j]]
        was = R[0][:n].copy()
        R[0][:n] = (was << one | one) & b
        for e in range(1, k + 1):
            x = R[e][:n].copy()
            R[e][:n] = (x << one | one) & b | was | was << one | R[e - 1][:n] << one | one
            was = x
        found[:n] |= R[k][:n] & end != 0
    out = np.zeros(len(T), bool)
    out[order] = found
    return out


def piece(T, low, high):
    for _ in range(100):
        t = r.choice(T)
        if len(t) >= low:
            m = r.randint(low, min(high, len(t)))
            a = r.choice([0, len(t) - m, r.randint(0, len(t) - m)])
            return t[a : a + m]
    return "alphabet"[:low]


def with_typo(p):
    i, c = r.randrange(len(p)), r.choice("a ze")
    return r.choice([p[:i] + c + p[i:], p[:i] + c + p[i + 1 :], p[:i] + p[i + 1 :]])


n, bad = collections.Counter(), 0

# bytes that no text has: the marks between events (0xFF) and at their ends must not match them
os.makedirs(W, exist_ok=True)
with open(W + "/marks.jsonl", "w") as f:
    for t in ("hello alphabet", "gamma ray", "alphabet", "gammaalphabet", "zz"):
        f.write(json.dumps({"text": t}) + "\n")
build([W + "/marks.jsonl"], W + "/marks", 1, 0, (), several=True)
S = Search(W + "/marks")
for p, k, should in (
    (b"bet\xffgam", 1, []),
    (b"alphabet\xffgamma", 2, []),
    (b"lphabet\xff", 1, [3, 2, 0]),
    (b"\xffgamma r", 1, [1]),
):
    got = list(S.raw(fuzzy=p, typos=k)["top"])
    n["searches"] += 1
    if got != should or [h["id"] for h in S.search(fuzzy=p, typos=k)["hits"]] != should:
        bad += 1
        print("DIFFERENT, marks", p, k, "got", got, "for", should, flush=True)
del S
# few rows of a piece are put in order by the text after them: the end of the last event counts there, too
for t in (["hello eturn     ", "zz", "etur"], ["return val", "x return valuex y", "return v"]):
    shutil.rmtree(W)
    os.makedirs(W)
    with open(W + "/ends.jsonl", "w") as f:
        for x in t:
            f.write(json.dumps({"text": x}) + "\n")
    build([W + "/ends.jsonl"], W + "/ends", 1, 0, (), several=True)
    S = Search(W + "/ends")
    for p in ("eturn       ", "return value", "retrn value"):
        for k in (1, 2, 3):
            should = (
                np.flatnonzero(near([x.encode() for x in t], p.encode(), k))[::-1].tolist()
                if len(p) >= 3 * k + 3
                else []
            )
            got = list(S.raw(fuzzy=p, typos=k)["top"]) if len(p) >= 3 * k + 3 else []
            n["searches"] += 1
            if got != should:
                bad += 1
                print("DIFFERENT, ends", repr(p), k, "got", got, "for", should, t, flush=True)
    del S
for round in range(ROUNDS):
    shutil.rmtree(W, ignore_errors=True)
    os.makedirs(W)
    T = [text() for _ in range(SIZE)]
    when = np.zeros(SIZE, np.int64)
    if round % 2:  # an event that is JSON says its time; many have the same
        when[:] = [r.choice([0, 1782860000 + r.randrange(20), 3999999999]) for _ in T]
        T = [json.dumps({"timestamp": int(x), "content": t}, ensure_ascii=False) for x, t in zip(when, T)]
    if r.random() < 0.5:
        T[-1], when[-1] = "", 0
    source = np.array([r.choice(["a", "a", "b", "rare" if r.random() < 0.05 else "a"]) for _ in T])
    os.environ["SET_TOP"] = r.choice(["20", "200", "200000"])
    ends = sorted({SIZE, *(r.randrange(1, SIZE) for _ in range(r.choice([0, 2])))})
    S = None
    for a, b in zip([0] + ends, ends):
        with open(f"{W}/{a}.jsonl", "w") as f:
            for i in range(a, b):
                f.write(json.dumps({"text": T[i], "source": source[i]}) + "\n")
        if S is None:
            build([f"{W}/{a}.jsonl"], W + "/i", 8, 0, (), several=True)
            S = Search(W + "/i")
        else:
            S.add([f"{W}/{a}.jsonl"], threads=8)
    alive = np.ones(SIZE, bool)
    if r.random() < 0.5:
        gone = r.sample(range(SIZE), SIZE // 10) + [SIZE - 1]
        S.delete(gone)
        alive[gone] = False
    if CLOCK:
        import ilogs_search
    raw = [t.encode() for t in T]
    low = [t.lower() for t in raw]

    def has(x, icase):
        x = x.encode()
        return np.array([x.lower() in t for t in low]) if icase else np.array([x in t for t in raw])

    for _ in range(30):
        q, w, icase = {}, alive.copy(), r.random() < 0.3
        if icase:
            q["ignore_case"] = True
        else:
            k = r.choice([1, 1, 2, 3])
            while not 3 * k + 3 <= len(q.get("fuzzy", "").encode()) <= 64:
                q["fuzzy"] = r.choice([" " * 8, with_typo(piece(T, 3 * k + 5, 20)), with_typo(piece(T, 3 * k + 5, 60))])
            q["typos"] = k
            w &= near(raw, q["fuzzy"].encode(), k)
        if icase or r.random() < 0.6:
            q["text"] = piece(T, 1, r.choice([1, 3, 8, 70]))
            w &= has(q["text"], icase)
        if r.random() < 0.4:
            q["any"] = [piece(T, 1, r.choice([3, 12])) for _ in range(r.choice([2, 5, 400]))]
            w &= np.logical_or.reduce([has(x, icase) for x in q["any"]])
        if r.random() < 0.25:
            q["none"] = [piece(T, 2, 10)]
            w &= ~has(q["none"][0], icase and NONE_ICASE)
        if r.random() < 0.4:
            x = r.choice(["a", "b", "rare"])
            q["where"] = ["source", "Eq", x]
            w &= source == x
        want = np.flatnonzero(w)[::-1]
        best = want[np.lexsort((-want, -when[want]))]
        want = want.tolist()
        for _ in range(12):
            clock = r.randrange(1, 1 << 40) if CLOCK else 0
            if CLOCK:
                ilogs_search.set_param("clock", clock)
            a, k = dict(q, threads=r.choice([1, 8, 8, 16])), r.choice([1, 3, 10, 64, 65, 300, 5000])
            kind = r.choice(["newest", "newest", "newest", "newest and count", "count", "time", "oldest", "all", "by"])
            if kind == "newest":
                got, should = list(S.raw(limit=k, **a)["top"]), want[:k]
            elif kind == "newest and count":
                x = S.raw(limit=k, count=True, **a)
                got, should = [x["events"], *x["top"]], [len(want), *want[:k]]
            elif kind == "count":
                got, should = S.raw(limit=0, count=True, **a)["events"], len(want)
            elif kind == "time":
                got, should = list(S.raw(limit=k, rank="time", **a)["top"]), best[:k].tolist()
            elif kind == "oldest":
                got, should = S.oldest(limit=k, typed=False, **a).tolist(), want[::-1][:k]
            elif kind == "all":
                got, should = S.all_events(typed=False, **a).tolist(), want[::-1]
            else:
                got = {x: y for x, y in dict(S.raw(limit=0, by="source", **a)["groups"]).items() if y}
                should = dict(collections.Counter(source[want].tolist()))
            n["searches"] += 1
            n["with a match"] += bool(want)
            if got != should:
                bad += 1
                n["different: " + kind] += 1
                if bad < 9:
                    print(
                        "DIFFERENT",
                        kind,
                        k,
                        a,
                        "clock",
                        clock,
                        "segments",
                        ends,
                        "got",
                        str(got)[:150],
                        "for",
                        str(should)[:150],
                        flush=True,
                    )
    if CLOCK:
        ilogs_search.set_param("clock", 0)
    del S
shutil.rmtree(W)
print(f"turns {SEED}, {SIZE} events: {dict(n)}, {bad} different")
sys.exit(bad > 0)
