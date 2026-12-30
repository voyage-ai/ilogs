"""Nothing is left out of a ranking without a word: strings in more than five million places, on one and more threads, and
words in very many spellings. And the bar that shares of an index or servers pass on to each other: only events with a
higher score than `floor` count, whichever number an event has, so that with the next lower number as the floor
(serve.py) those with an equal score count too.
  SEED=1 python tests/test_floor.py FOLDER [many|cases|floor]"""

import json
import math
import os
import random
import shutil
import sys

H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [H, H + "/ilogs_search/builders"]
from add import build
from search import Search
import serve

W = os.path.abspath(sys.argv[1])
r = random.Random(int(os.environ.get("SEED", 1)))
shutil.rmtree(W, ignore_errors=True)
os.makedirs(W)
n = 0
part = sys.argv[2] if len(sys.argv) > 2 else ""


def write(name, events):
    with open(f"{W}/{name}.jsonl", "w") as f:
        for x in events:
            f.write(json.dumps({"text": x, "source": "x"}) + "\n")
    return [f"{W}/{name}.jsonl"]


if part in ("", "many"):
    # the pair is in too many events for a list of its own, the letter is no word that has one: both come from their rows
    times = [r.choice([0, 0, 1, 30, 150, 700]) for _ in range(40000)]
    texts = ["go up q " * t + "gone " * (i % 5 == 0) + "alpha" * (i % 3 == 0) for i, t in enumerate(times)]
    assert sum(times) > 5000000
    build(write("many", texts), W + "/many", 8, 0, (), several=True)
    S = Search(W + "/many")
    have = {
        "go up": [i for i, t in enumerate(times) if t],  # a pair: stands in no list, as it is too frequent
        "o up q": [],  # only inside of a word
        "up q ": [i for i, t in enumerate(times) if t],
        "q": [i for i, t in enumerate(times) if t],  # a word of one letter is in no list either
    }
    for x, want in have.items():
        exact = [x != "q"]
        a = [S.rank_raw([x], exact=exact, limit=10**6, threads=t) for t in (1, 8)]
        n += 2
        assert a[0]["top"] == a[1]["top"] and a[0]["scores"] == a[1]["scores"], x
        assert a[0]["df"] == [len(want)] and sorted(a[0]["top"]) == want, (x, a[0]["df"], len(want))
    a = S.rank_raw(["go up", "alpha"], exact=[True, False], limit=10**6)
    assert sorted(a["top"]) == [i for i, t in enumerate(times) if t or i % 3 == 0]
    S = None
    shutil.rmtree(W + "/many")

if part in ("", "cases"):  # a word that no list has, as it is too long, in more spellings than can be followed
    word = "abcdefghij" * 7
    texts = ["".join(r.choice([c, c.upper()]) for c in word) if i % 3 else "other" for i in range(6000)]
    build(write("cases", texts), W + "/cases", 4, 0, (), several=True)
    S = Search(W + "/cases")
    a = S.rank_raw([word], limit=10**6)
    want = [i for i in range(6000) if i % 3]
    assert a["df"] == [len(want)] and sorted(a["top"]) == want, (a["df"], len(want))
    n += 1

if part in ("", "floor"):
    # few different scores, the first event with each of them
    events = [r.choice(["ab", "ab cd", "ab ab", "cd", "", "ab cd ef", "ef ef"]) for _ in range(9000)]
    ends = [0, 1, 40, 4500, 9000]
    for first in ("ab", "ab cd", "ab ab", "ab cd ef"):
        events[0] = first
        S = None
        shutil.rmtree(W + "/few", ignore_errors=True)
        shutil.rmtree(W + "/few.new", ignore_errors=True)
        for i, (a, b) in enumerate(zip(ends, ends[1:])):
            f = write("few", events[a:b])
            if S is None:
                build(f, W + "/few", 2, 0, (), several=True)
                S = Search(W + "/few")
            else:
                S.add(f, threads=2)
        for words in (["ab"], ["ab", "cd"], ["cd", "ef", "ab"]):
            a = S.rank_raw(words, limit=10**6)
            every = list(zip(a["scores"], a["top"]))
            assert every == sorted(every, reverse=True) and any(not i for i in a["top"])
            for x in sorted(set(a["scores"])):
                for k in (1, 7, 10**4):
                    for t in (1, 8):
                        for floor, more in (
                            (x, [y for y in every if y[0] > x]),
                            (math.nextafter(x, 0), [y for y in every if y[0] >= x]),
                        ):
                            b = S.rank_raw(words, limit=k, floor=floor, threads=t)
                            n += 1
                            assert list(zip(b["scores"], b["top"])) == more[:k], (
                                first,
                                words,
                                x,
                                k,
                                t,
                                floor == x,
                                b["top"][:5],
                            )
            # as a server asks its shares one after the other, in any order, each with the bar so far (serve.py, _one)
            for k in (1, 5, 300):
                for _ in range(6):
                    order, top = r.sample(range(len(ends) - 1), len(ends) - 1), []
                    for i in order:
                        least = serve.bits(top[-1][0]) + (top[-1][1] >= ends[i + 1]) if len(top) == k else 0
                        share = serve._module().Share(len(ends) - 1, [(i, i + 1)], 1e9, [])
                        b = S.rank_raw(
                            words, limit=k, floor=serve.unbits(least - 1) if least else -1, idf=a["idf"], share=share
                        )
                        n += 1
                        assert all(ends[i] <= d < ends[i + 1] for d in b["top"])
                        top = sorted(top + list(zip(b["scores"], b["top"])), reverse=True)[:k]
                    assert top == every[:k], (words, k, order)

shutil.rmtree(W)
print(f"floor: {n} searches, 0 different")
