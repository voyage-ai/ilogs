"""A damaged file is no error of an index whose files lie before it in the addresses of a process. Hints and reads may name
a place behind the end of a file, and the system puts files that are mapped one after the other side by side.
So every file has addresses of its own behind it. The test fails too when no damaged file came next after a good
one: then it tested nothing.
  python tests/test_neighbors.py FILE.jsonl WORKDIR     SEED: environment"""

import os, random, shutil, sys

sys.path[:0] = [d := os.path.dirname(os.path.abspath(__file__)) + "/..", d + "/ilogs_search/builders"]
from add import build
from search import Search

logs, work = sys.argv[1:3]
shutil.rmtree(work, ignore_errors=True)
os.makedirs(work)
work = os.path.realpath(work)
lines = open(logs, "rb").read().splitlines(keepends=True)[:3000]
r = random.Random(int(os.environ.get("SEED", 1)))
for i in range(4):  # of different sizes, so that they fill the gaps of each other
    open(f"{work}/{i}.jsonl", "wb").writelines(lines[: [3000, 1100, 700, 300][i]])
    build([f"{work}/{i}.jsonl"], f"{work}/{i}", 8, 300.0, ("phishing", "cyber"), several=True)
    shutil.copytree(f"{work}/{i}", f"{work}/bad{i}")


def next_files():
    """{folder of a good one: [(its file, the file of a damaged one that comes next, bytes between)]}, up to 2 MB"""
    out, last = {}, None
    for line in open("/proc/self/maps"):
        at, _, offset, *_, path = (line.rstrip("\n").split(None, 5) + [""] * 6)[:6]
        a = int(at.split("-")[0], 16)
        if not path.startswith(work) or int(offset, 16):  # no file, or a further part of one
            continue
        if last and a - last[0] < 2 << 20 and "/bad" in path and "/bad" not in last[1]:
            out.setdefault(os.path.dirname(last[1]), []).append((os.path.basename(last[1]), path, a - last[0]))
        last = (a + (os.path.getsize(path) + 4095) // 4096 * 4096, path)  # what is behind the file is nobody's
    return out


def ask(S):
    """errors of searches that read all parts of an index"""
    n = 0
    for w in ("e", "error", "the file", "zq", "\n", "}"):
        for f in (dict(count=True), dict(), dict(ignore_case=True), dict(regex=w + "[a-z]+")):
            try:
                S.raw(**({} if "regex" in f else {"text": w}), **f)
            except RuntimeError as e:
                assert " is damaged: " in str(e), e
                n += 1
    return n


S, touching, errors, asked = {}, 0, 0, 0
for turn in range(150):
    i = r.choice(["0", "1", "2", "3", "bad0", "bad1", "bad2", "bad3"])
    S.pop(i, None)
    S[i] = Search(f"{work}/{i}", ram=False)
    for good, v in next_files().items():
        for name, path, between in v:
            touching += between == 0
            whole = open(path, "rb").read()
            T = S[os.path.basename(good)]
            with open(path, "r+b") as f:
                f.write(bytes(x ^ 0xFF for x in whole[:4096]))
            sys.modules["ilogs_search"].forget_pages()  # as after some minutes: compared again
            n = ask(T) + ask(T)
            asked += 1
            errors += n > 0
            if n:
                print(f"{name} of the good index, {os.path.basename(path)} behind it: {n} errors of 48 searches")
            with open(path, "r+b") as f:
                f.write(whole[:4096])
print(f"damaged files next after a good one {asked}, {touching} without room between, errors with {errors}", flush=True)
again = int(os.environ.get("AGAIN", 0))
if not asked and again < 4:  # a matter of luck: the system chooses the addresses for each process
    os.execve(sys.executable, [sys.executable, *sys.argv], {**os.environ, "AGAIN": str(again + 1)})
assert asked, "no damaged file came next after a good one: nothing was tested"
assert not touching and not errors, "the files of two indexes are side by side"
print("ok")
