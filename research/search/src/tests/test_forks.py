"""Processes that are forked while other threads search: none may wait for a lock that such a thread held (core/lock.hpp),
and their answers are the same. python tests/test_forks.py INDEX [SECONDS=40]"""

import os, signal, sys, threading, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
from search import Search

S = Search(sys.argv[1])
T = float(sys.argv[2]) if len(sys.argv) > 2 else 40
# short searches that keep something for the next one: orders of segments, filters, automata, sets of events
Q = [
    dict(rank="time", limit=3),
    dict(text=b"e", rank="time", limit=3, where=["tool", "Eq", "Bash"]),
    dict(rank="time", limit=3, where=["role", "NotEq", "tool"]),
    dict(regex=b"err[a-z]+", limit=3),
    dict(regex=rb"(\w)\1e", limit=3, where=["role", "NotEq", "tool"]),
    dict(text=b"the", limit=3, count=True, where=["time", "Gte", 1000]),
    dict(any=[b"error", b"file"], limit=3, count=True),
]
ask = lambda q: (lambda a: (a["events"] if q.get("count") else 0, list(a["top"])))(S.raw(**q))
want = [ask(q) for q in Q]
stop, wrong = [], []


def busy(k):
    while not stop:
        k += 1
        if ask(Q[k % len(Q)]) != want[k % len(Q)]:
            wrong.append(k)


threads = [threading.Thread(target=busy, args=(k,)) for k in range(6)]
[t.start() for t in threads]
forks, hung, end = 0, 0, time.time() + T
while time.time() < end and not hung:
    kids = {}
    for _ in range(8):
        pid = os.fork()
        if not pid:
            os._exit(sum(ask(q) != w for q, w in zip(Q, want)))
        kids[pid] = time.time() + 20
        forks += 1
    while kids:
        for pid in list(kids):
            done, code = os.waitpid(pid, os.WNOHANG)
            if done:
                del kids[pid]
                if code:
                    wrong.append(code)
            elif time.time() > kids[pid]:
                os.kill(pid, signal.SIGKILL)
                os.waitpid(pid, 0)
                del kids[pid]
                hung += 1
        time.sleep(0.001)
stop.append(1)
[t.join() for t in threads]
print("ok" if not hung and not wrong else "FAILED", forks, "forks,", hung, "hung,", len(wrong), "wrong", flush=True)
os._exit(bool(hung or wrong))
