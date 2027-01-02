"""meta.run (index/meta.hpp): every metadata line comes back byte for byte, whatever its numbers do. test_meta_runs.py FOLDER"""

import json, os, random, shutil, sys

import orjson
import common

sys.path.insert(0, os.path.join(common.HERE, "..", "ilogs_search", "builders"))
import add  # noqa: E402
from search import Search  # noqa: E402

W = os.path.abspath(sys.argv[1])
r = random.Random(11)


def write(name, metas):
    shutil.rmtree(W, ignore_errors=True)
    os.makedirs(W)
    with open(f"{W}/{name}.jsonl", "w") as f:
        for i, m in enumerate(metas):
            f.write(json.dumps({"text": f"event {i % 50} {name}", **m}, ensure_ascii=False) + "\n")
    add.build([f"{W}/{name}.jsonl"], f"{W}/ix", 8)
    for ram in (True, False):
        s = Search(f"{W}/ix", ram=ram)
        path = json.loads(s.ix.meta_line(0))["path"]  # as the build names the file
        for d, m in enumerate(metas):
            want = orjson.dumps({"path": path, "linenum": d, "metadata": m}) + b"\n"
            got = s.ix.meta_line(d)
            assert got == want, (name, d, got, want)
    return os.path.exists(f"{W}/ix/meta.run"), os.path.exists(f"{W}/ix/moff.bin")


def session(k, n, starts=(0, 1, 8, 95, 996, 10**17 - 3), **more):
    a = r.choice(starts)
    return [{"session": f"s{k:03d}-00{k}", "line": a + i, **more} for i in range(n)]


regular = [m for k in range(60) for m in session(k, r.randint(1, 90))]
assert write("regular", regular) == (True, False)
odd = []
for k in range(80):
    # numbers of 19 digits and more do not count on
    x = session(k, r.randint(20, 80), (0, 7, 10**18 - 5, 10**18 + 1), note="Ä 09 – 1.05 v2.9")
    for i, m in enumerate(x):
        if k % 4 == 1:
            m["down"] = 1000 - i  # smaller by one: a line of its own
        if k % 4 == 2:
            m["many"] = [7] * 40 + [i]  # more numbers than a run can name
        if k % 4 == 3 and i % 17 == 0:
            m["zero"] = f"0{i}"
        if k % 8 == 4:
            m["same"], m["step"], m["minus"] = 5, 2 * i, -i
        if k % 8 == 0:
            m["hex"] = f"a{i}b{i}"
    odd += x
assert write("odd", [m for x in (odd[:1500], regular * 12) for m in x]) == (True, False)
assert write("unlike", [{"id": f"{r.getrandbits(64):x}"} for _ in range(2000)]) == (False, True)
print("metadata runs: all lines equal")
