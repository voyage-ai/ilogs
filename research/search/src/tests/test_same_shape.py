"""A table of counts (tabulate) must not be used for a segment that is added later and only looks like one it was made
from: the same log of another host, with a name as long, or the same log once more. Also with such segments inside the
table, and when tabulate() adds them to it.
  python tests/test_same_shape.py FOLDER"""

import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__)) + "/.."
sys.path[:0] = [HERE, HERE + "/ilogs_search/builders", HERE + "/ilogs_search/builders"]  # builders: up to v14
from add import build
from search import Search

W, N = os.path.abspath(sys.argv[1]), 5000
shutil.rmtree(W, ignore_errors=True)
os.makedirs(W)


def log(host):
    with open(f"{W}/{host}.jsonl", "w") as f:
        for i in range(N):
            f.write(json.dumps({"text": f"error {i}", "source": host}) + "\n")
    return f.name


def check(S, hosts, dead, what):
    want = {h: hosts.count(h) * N for h in hosts}
    for d in dead:
        want[hosts[d // N]] -= 1
    want = {h: n for h, n in want.items() if n}
    for q in ({}, {"text": "error"}):
        got = {k: int(v) for k, v in S.raw(**q, by="source", limit=0)["groups"].items()}
        assert got == want, (what, q, got, want)
        for h in ("hostA", "hostB", "hostC"):
            n = S.raw(**q, where=["source", "Eq", h], count=True)["events"]
            assert n == want.get(h, 0), (what, q, h, n, want)


for later in (["hostB"], ["hostA"], ["hostB", "hostA", "hostA"], ["hostB", "hostC", "hostB"]):
    for first in range(min(3, len(later) + 1)):  # so many are added before the table is made
        D = f"{W}/{'_'.join(later)}_{first}"
        build([log("hostA")], D, 4, 0, (), several=True)
        S, hosts = Search(D, new_dir=D + "_new", threads=4), ["hostA"]
        for h in later[:first]:
            S.add(log(h), threads=4)
            hosts.append(h)
        S.tabulate(threads=4)
        assert S.ix.tables
        dead = set()
        check(S, hosts, dead, ("tabulated", hosts))
        for h in later[first:]:
            S.add(log(h), threads=4)
            hosts.append(h)
            check(S, hosts, dead, ("added", hosts, first))
            assert len(S.ix.tables) == 1, "a table is used once"
            d = {len(hosts) * N - 1, 3}
            S.delete(d)
            dead |= d
            check(S, hosts, dead, ("deleted", hosts, first))
            check(Search(D, new_dir=D + "_new", threads=4), hosts, dead, ("opened", hosts, first))
            if len(hosts) == 3:
                S.tabulate(threads=4)  # adds to the table
                check(S, hosts, dead, ("tabulated more", hosts, first))
        S.tabulate(threads=4)
        assert S.ix.tables[0][1:] == (0, len(hosts)), S.ix.tables
        check(S, hosts, dead, ("tabulated", hosts, first))
        check(Search(D, new_dir=D + "_new", threads=4), hosts, dead, ("opened at last", hosts, first))
        S.merge(threads=4)
        check(S, hosts, dead, ("merged", hosts, first))
        shutil.rmtree(D)
        shutil.rmtree(D + "_new", ignore_errors=True)
print("same shape: ok")
