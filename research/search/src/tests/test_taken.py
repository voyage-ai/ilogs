"""Counts of runs of one class between the borders of a line, under filters, against Python's re: test_taken.py INDEX (a small index).
Such an expression is one piece, so its cover is also that of its only atom: rx_plan took the complete ranges of the cover
(yes.clear()), then rx_grow went on with it for the atom, and the rows it completed were lost. It needs a filter that makes
rx_by_cost plan with 300 steps first, and many open rows. How far the cover grows depends on the time: each is asked 5 times"""

import re, sys

import common
from search import Search, typed_regex

S = Search(sys.argv[1])
docs = common.events(S.ix)
FILTERS = [None, ["bytes", "Gt", 300], ["bytes", "Lte", 300], ["bytes", "Gt", 3000], ["tool", "Eq", "Bash"]]
SETS = [
    sorted(map(int, S.raw(where=w, limit=len(docs), count=True)["top"])) if w else range(len(docs)) for w in FILTERS
]
ok = bad = 0
for c in ("[a-f0-9]", "[0-9a-fA-F]", "[0-9a-z]", "[A-Za-z0-9_]", "[0-9]", "[a-z]"):
    for k in ("{8}", "{12}", "{16}", "{32}", "{40}", "{64}", "{20,}"):
        for q in (f"^{c}{k}$", f'"{c}{k}"', f"^{c}{k}"):
            p = re.compile(typed_regex(q).encode(), re.M)
            hit = {i for i, d in enumerate(docs) if p.search(d)}
            for w, ids in zip(FILTERS, SETS):
                m = [i for i in ids if i in hit]
                for threads in (1, 1, 1, 1, 8):
                    a = S.raw(regex=q, typed=True, where=w, threads=threads, limit=5, count=True)
                    if a["events"] == len(m) and sorted(map(int, a["top"])) == m[-5:]:
                        ok += 1
                    else:
                        bad += 1
                        if bad < 13:
                            print("DIFFERENT", q, w, f"{threads} threads: {a['events']} not {len(m)}")
print("ok", ok, "different", bad)
sys.exit(bad > 0)
