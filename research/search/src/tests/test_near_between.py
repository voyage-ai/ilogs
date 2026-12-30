"""near() where an event of another session is between a and b: it does not count, whether b is a text or a filter.
python tests/test_near_between.py FOLDER"""

import json
import os
import shutil
import sys

C = os.path.dirname(os.path.abspath(__file__)) + "/.."
sys.path[:0] = [C, C + "/ilogs_search/builders", C + "/ilogs_search/builders"]  # builders: up to v14
from add import build
from audit import Audit
from search import Search

W = os.path.abspath(sys.argv[1])
shutil.rmtree(W, ignore_errors=True)
os.makedirs(W)
log = [("A", "assistant", "error one"), ("B", "user", "fixed too"), ("A", "user", "fixed it")]
with open(W + "/a.jsonl", "w") as f:
    for session, role, text in log:
        f.write(
            json.dumps({"text": json.dumps({"role": role, "content": text}), "source": "x", "session": session}) + "\n"
        )
build([W + "/a.jsonl"], W + "/i", 2, 0, (), several=True)
A = Audit(Search(W + "/i", threads=2))
for b in ("fixed", {"where": ["role", "Eq", "user"]}):
    for within, n in ((1, 1), (2, 1), (None, 1)):
        for absent in (False, True):
            got = A.near("error", b, within=within, absent=absent, own=False)
            assert (got["total"], got["of"]) == (1 - n if absent else n, 1), (b, within, absent, got)
    assert A.near("it", "error", order="before", own=False)["total"] == 1
shutil.rmtree(W)
print("near between: ok")
