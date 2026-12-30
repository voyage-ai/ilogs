"""The newest matches of an expression whose rows are all known: read back from the end, from the rows, or from the sets
of all rows, in turns. Every way is forced, the sets also after some turns of the others, on events of which a few are
long and hold most of the rows, against PCRE2. And the sets, which cost the same for 1 match as for all, are not what a
search for something that nearly every event has begins with.
  SEED=1 python tests/test_all_sets.py FOLDER [EXPRESSIONS=150]          (ILOGS_PCRE2: path of libpcre2-8.so)"""

import collections
import json
import os
import pickle
import random
import subprocess
import sys

H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [H, H + "/ilogs_search/builders", H + "/ilogs_search/builders", H + "/tests"]
W, COUNT = os.path.abspath(sys.argv[1]), int((sys.argv[2:] or [150])[0])
# with ILOGS_RX_STEPS the turns are of random lengths, and end with the sets after any of them
MODES = ["", "ILOGS_NOROWS=1", "DISK=1"]
MODES += [f"ILOGS_RX_STEPS={n}{x}" for n in (20, 300, 3000) for x in ("", " DISK=1")]
CLASSES = [r"\d", "[a-z]", "[A-Z]", "[0-9a-f]", "[A-Z0-9]", "[^a-z]", "[;:,.]", r"[^\x00-\x7f]", "[xyz]", "[#$%&]"]


def draw(r):
    x = ""
    for _ in range(r.choice([1, 1, 2, 2, 3])):
        n = r.choice([1, 1, 2, 3, 4, 6])
        x += r.choice(CLASSES) + ("" if n == 1 else "{%d}" % n)
    return x


def texts(r):
    word = lambda: "".join(r.choice("abcdefghijklmnopqrstuvw") for _ in range(r.randint(2, 7)))  # noqa: E731
    kinds = [
        lambda: str(r.randrange(10 ** r.randint(1, 9))),
        lambda: word().upper(),
        lambda: "%08x" % r.randrange(1 << 32),
        lambda: r.choice(["#", "$%", "&&", "é", "漢字", "x", "yz", "zzz", ";:,."]),
    ]
    o = []
    for i in range(9000):
        if r.random() < 0.002:  # a long one, of one kind only
            k = r.choice(kinds)
            o.append(" ".join(k() for _ in range(r.choice([2000, 20000]))))
        else:  # the newest third: words only, so that some are far back
            p = 0.0 if i > 6000 and r.random() < 0.99 else 0.15
            o.append(" ".join(r.choice(kinds)() if r.random() < p else word() for _ in range(r.randint(1, 14))))
    return o


def child():
    from search import Search

    S = Search(W + "/index", ram="DISK" not in os.environ)
    r, bad, asked, sets = random.Random(3), 0, 0, 0
    for x, right in pickle.load(open(W + "/work.pkl", "rb")):
        for k in (1, 10, 100, 3000):
            a = S.raw(regex=x, limit=k, threads=r.choice([1, 1, 4]))
            asked += 1
            sets += "all sets" in a["plan"]
            if list(a["top"]) != right[::-1][:k]:
                bad += 1
                if bad < 3:
                    print("DIFFERENT", repr(x), k, a["plan"], str(list(a["top"])[:5]), "for", right[::-1][:5])
    print(asked, bad, sets)


if __name__ == "__main__":
    if "ALL_SETS" in os.environ:
        sys.exit(child())
    from add import build
    from test_across import pcre2

    r = random.Random(int(os.environ.get("SEED", 1)))
    os.makedirs(W, exist_ok=True)
    T, Q = texts(r), sorted({draw(r) for _ in range(COUNT)})
    with open(W + "/logs.jsonl", "w") as f:
        f.writelines(json.dumps({"text": t}) + "\n" for t in T)
    build([W + "/logs.jsonl"], W + "/index", 8, 0, (), several=True)
    match, B = pcre2(), [t.encode() for t in T]
    pickle.dump([(x, match(x, False, B)) for x in Q], open(W + "/work.pkl", "wb"))
    env = {k: v for k, v in os.environ.items() if k[:6] != "ILOGS_" or k in ("ILOGS_PCRE2", "ILOGS_BUILD", "ILOGS_BIN")}
    n = collections.Counter()
    for mode in MODES:
        e = dict(env, ALL_SETS="1", **dict(x.split("=") for x in mode.split()))
        o = subprocess.run([sys.executable, os.path.abspath(__file__), W], env=e, capture_output=True, text=True)
        lines = o.stdout.strip().split("\n")
        assert not o.returncode and lines[-1][:1].isdigit(), (mode, o.stderr[-300:])
        asked, bad, sets = map(int, lines[-1].split())
        n.update(asked=asked, bad=bad, sets=sets, forced=sets if "STEPS" in mode else 0)
        print(
            f"{mode or 'as it chooses'}: {asked} answers, {bad} different, {sets} from all sets",
            *lines[:-1],
            sep="\n  ",
        )
    assert n["forced"], "no search went the way of the sets"
    assert not n["bad"], n
    print("ok")
