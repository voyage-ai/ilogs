"""An Audit that answers in threads while its index changes: a search that ended after its time limit is not taken for one
of a later index, and a result that was found meanwhile is not kept for it. python tests/test_audit_kept.py FOLDER [TURNS]"""

import contextlib
import json
import os
import shutil
import sys
import threading
import time

H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [H, H + "/ilogs_search/builders"]
from add import build
from audit import Audit, TimeLimit
from search import Search

W, TURNS, N = sys.argv[1], int((sys.argv[2:] or [100])[0]), 3000
shutil.rmtree(W, ignore_errors=True)
os.makedirs(W)
with open(W + "/log.jsonl", "w") as f:
    for i in range(N):
        f.write(json.dumps({"text": f"timeout {i}", "source": "s"}) + "\n")
build([W + "/log.jsonl"], W + "/index", 4, several=True)
S = Search(W + "/index", new_dir=W + "/new", threads=4)
A = Audit(S, threads=4)
gone = late = 0


def delete(n):
    global gone
    S.delete(range(gone, gone + n))
    gone += n


for _ in range(TURNS):
    delete(1)
    A._call.seconds, A._call.until, A._call.end = 0, 0, 0  # a tool whose time is over
    with contextlib.suppress(TimeLimit):
        A._all_events({"text": "timeout"})
        late -= 1
    late += 1
    for x in list(A._running.values()):
        x.result()
    delete(1)
    delete(1)
    A._call.until = A._call.end = time.monotonic() + 60
    found = len(A._all_events({"text": "timeout"}).ids)
    assert found == N - gone, ("late", found, N - gone)
assert late > TURNS // 4, late  # else nothing was tested
A._call.until = None

run, inside, go = A._run, threading.Event(), threading.Event()


def slow(q, limit):
    found = run(q, limit)
    if "7" not in repr(q) and not inside.is_set():
        inside.set()
        assert go.wait(60)
    return found


delete(1)
A._run = slow
call = threading.Thread(target=lambda: A._recent_or_run({"text": "timeout"}))
call.start()
assert inside.wait(60)
delete(10)
A._recent_or_run({"text": "timeout 7"})  # another call, on the new index
go.set()
call.join()
found = len(A._recent_or_run({"text": "timeout"}).ids)
assert found == N - gone, ("kept", found, N - gone)
shutil.rmtree(W)
print("ok", late, "late searches")
