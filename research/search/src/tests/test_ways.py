"""The way that a search of an expression chooses itself against every way that can be forced: at most twice the best
one and 20 ms, 30 on 8 threads, where [a-z]+.{0,200}x7 takes up to 49 ms instead of 10 (2 ms are its first stage,
RxScan::LATE), and the same counts (loops of up to n bytes, classes, looks
ahead; 1 and 8 threads). The slowest of 5 runs counts, and none is repeated: a choice can be right by luck. Made-up
texts, some of them long.
  SEED=1 python tests/test_ways.py FOLDER [MEGABYTES=40]"""

import json
import os
import random
import subprocess
import sys
import time

H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [H, H + "/ilogs_search/builders", H + "/ilogs_search/builders"]
W, SIZE = os.path.abspath(sys.argv[1]), int(float((sys.argv[2:] or [40])[0]) * 1e6)
WAYS = ["", "ILOGS_SCAN=1", "ILOGS_NOSCAN=1", "ILOGS_RX_WAY=1", "ILOGS_RX_WAY=2", "ILOGS_RX_WAY=3", "ILOGS_RX_WAY=4"]
MOST = 60  # seconds for the searches of one way: the others are not compared then
EXPRESSIONS = [
    r"\w[^x]{0,300}x(?!7)",
    r"\w[^x]{0,300}x",
    r"\w[^x]{0,30}x(?!7)",
    r"\d[^;]{0,100};\d",
    r"[a-z]+.{0,200}x7",
    r"q[^x]{0,300}x(?!7)",
    r"^[0-9a-f]{40}",
    r"[0-9a-f]{40}$",
    r"(?<!\d)[0-9]{6}(?!\d)",
    r"[A-Z][a-z]+ [A-Z][a-z]+",
    r"\w+@\w+\.\w+",
    r"zq.{0,300}qz",
]
LOOPS = [r"\w[^x]{0,300}x(?!7)", r"[a-z]+.{0,200}x7", r"[a-z]{3}[^x;]*x", r"q\w*[^x]{0,30}x"]  # for the texts of MADE


def texts(r):
    words = ["run", "stop", "alpha", "x1", "42", "1999", "foo_bar", "Run", "Stop", "xx", "a", "job 7", "e-mail", "q;"]
    letters = "".join(map(chr, range(32, 127))) + "\n\t" + "abcdefghijklmnopqrstuvwyz" * 8  # x is rare
    prose = " ".join("".join(r.choices(letters[100:], k=r.randrange(1, 10))) for _ in range(60000))
    size, T = 0, []
    while size < SIZE:
        n = r.choice([3, 8, 8, 20, 60, 200]) if r.random() < 0.995 else r.choice([3000, 30000])
        t = " ".join(r.choices(words, k=n))
        if r.random() < 0.4:  # many short and a few very long ones, in which the first x comes late
            k = int(64 * 1500 ** (r.random() ** 10))
            a = r.randrange(len(prose) - k)
            t = prose[a : a + k] + r.choice([" ax ", "x ", " x. ", " x7 "]) + r.choice(["", prose[a : a + k // 2]])
        elif r.random() < 0.5:  # of any characters: the automaton makes states all the time
            t = "".join(r.choices(letters, k=r.choice([20, 70, 100, 200, 500, 5000, 9000])))
        if r.random() < 0.3:
            t = t.replace("x", "y")  # nothing for the end of the loops
        if r.random() < 0.05:
            t = "%040x" % r.getrandbits(160) + r.choice(["", " ", "\n"]) + t
        if r.random() < 0.02:
            t += r.choice(
                [" me@host.org", " Ada Lovelace", " 123456", " zq a qz", " x7", "\n%040x" % r.getrandbits(160)]
            )
        T.append(t)
        size += len(t)
    return T


def made(r, least, most, share, late):
    """texts of least to most bytes; the x that the LOOPS look for stands in a share of them only: at the very end if
    late, else anywhere in the second half. So the index can leave out nothing, or little, and the texts are read"""
    prose = "".join(r.choices("abcdefghijklmnopqrstuvwyz" * 3 + "      .,;:\n", k=max(2 * most, SIZE // 8)))
    size, T = 0, []
    while size < SIZE:
        k = r.randrange(least, most)
        a = r.randrange(len(prose) - k)
        t, m = prose[a : a + k], k if late else r.randrange(k // 2, k)
        T.append(t[:m] + r.choice([" ax7", "bx "]) + t[m:] if r.random() < share else t)
        size += len(T[-1])
    return T


# One kind of text each, where a choice made after the first few texts, or from one kind of them, can be wrong for good
MADE = {
    "hits": lambda r: made(r, 1000, 5000, 0.98, False),  # nearly every text has a match
    "long": lambda r: made(r, 17000, 60000, 0.05, False),  # none is short
    "ends": lambda r: made(r, 17000, 60000, 0.98, True),  # a match at the very end of long texts
    "one": lambda r: ["".join(made(r, 17000, 60000, 0.05, False)), "short"],  # one text of many MB
}


def child():
    from search import Search

    begin = time.time()
    for index, x in [("index", x) for x in EXPRESSIONS] + [(m, x) for m in MADE for x in LOOPS]:
        if x in (EXPRESSIONS[0], LOOPS[0]):
            S = Search(f"{W}/{index}")
            S.raw("warm", threads=1)
        for threads in (1, 8):
            T, chosen = [], os.environ["WAYS_CHILD"] == "chosen"
            for _ in range(5):
                t = time.perf_counter()
                n = S.raw(regex=x, threads=threads, count=True, limit=10)["events"]
                T.append(time.perf_counter() - t)
                if not chosen and sum(T) > 2:
                    break
            best = max(T) if chosen else min(T)
            print(json.dumps([x if index == "index" else f"{x} ({index})", threads, best, n]), flush=True)
            if time.time() - begin > MOST and os.environ["WAYS_CHILD"] == "forced":
                return


def ask(way):
    env = dict(os.environ, WAYS_CHILD="forced" if way else "chosen", **dict([way.split("=")] if way else []))
    p = subprocess.run([sys.executable, __file__, W, str(SIZE / 1e6)], env=env, capture_output=True, text=True)
    assert not p.returncode, (way, p.stderr[-2000:])
    return {(x, threads): (t, n) for x, threads, t, n in map(json.loads, p.stdout.splitlines())}


def main():
    from add import build

    os.makedirs(W, exist_ok=True)
    for name, make in {"index": texts, **MADE}.items():
        with open(f"{W}/{name}.jsonl", "w") as f:
            f.writelines(json.dumps({"text": t}) + "\n" for t in make(random.Random(int(os.environ.get("SEED", 1)))))
        build([f"{W}/{name}.jsonl"], f"{W}/{name}", 8, 0, (), several=True)
    R, wrong, late, worst = {w: ask(w) for w in WAYS}, 0, [], (0, "")
    for k, (t, n) in R[""].items():
        for w in WAYS[1:]:
            if k in R[w] and R[w][k][1] != n:
                wrong += 1
                print("DIFFERENT", k, n, "for", R[w][k][1], w)
        best, w = min((R[w][k][0], w) for w in WAYS[1:] if k in R[w])
        more = 0.02 if k[1] == 1 else 0.03
        worst = max(worst, (t / (2 * best + more), f"{k} {t:.3f} s, {w} {best:.3f} s"))
        if t > 2 * best + more:
            late.append(k)
    for k in [
        *late,
        *(k for k in R[""] if k[0].endswith(")") and k[0][-5:] and " (" in k[0] and os.environ.get("WAYS_SHOW")),
    ]:
        print("SLOW", k, " ".join(f"{w or 'chosen'} {R[w][k][0]:.3f}" for w in WAYS if k in R[w]))
    print(f"ways: {len(R[''])} searches, {wrong} different, {len(late)} too slow; the nearest to the limit: {worst[1]}")
    sys.exit(bool(wrong or late))


if __name__ == "__main__":
    child() if "WAYS_CHILD" in os.environ else main()
