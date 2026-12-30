"""Names with a byte 0 in the audit tools, and a step given with a field of names.
python tests/test_names.py FOLDER"""

import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__)) + "/.."
sys.path[:0] = [HERE, HERE + "/ilogs_search/builders", HERE + "/ilogs_search/builders"]  # builders: up to v14
from add import build
from audit import Audit
from search import Search

W = os.path.abspath(sys.argv[1])
shutil.rmtree(W, ignore_errors=True)  # segments that an earlier run added would count
os.makedirs(W)
NAMES = ["x", "x\0", "x\0y"]
events = [{"text": f"foo {i}", "source": "abcd"[i % 4], "session": NAMES[i // 4]} for i in range(12)]
with open(W + "/names.jsonl", "w") as f:
    f.writelines(json.dumps(e) + "\n" for e in events)
build([W + "/names.jsonl"], W + "/index", 4, 0, (), several=True)
S = Search(W + "/index")
for more in range(2):  # one segment, then two
    n = len(events) * (more + 1)
    for step in (1, 2, 60):
        for q in ({}, {"text": "foo"}, {"regex": "fo+ \\d"}):
            got = {k: int(v) for k, v in S.raw(**q, by="source", step=step, limit=0)["groups"].items()}
            assert got == dict.fromkeys("abcd", n // 4), (step, q, got)
    a = Audit(S)
    for i, name in enumerate(NAMES):
        card = a.outline(name)["card"]
        assert card["session"] == name and card["events"][0] == f"e{4 * i}", (name, card)
    rows = {x["key"]: x for x in a.group("foo", by="session", examples=1)["rows"]}
    got = {name: [e["ref"] for e in rows[name]["examples"]] for name in NAMES}
    assert got == {name: [f"e{4 * i}"] for i, name in enumerate(NAMES)}, got
    if not more:
        S.add(W + "/names.jsonl")
print("names: ok")
