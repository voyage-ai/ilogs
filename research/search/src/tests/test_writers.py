"""Search.add and delete while a merge runs in another thread: nothing that was added may be lost, nothing that was deleted may
come back, also after the index is opened again. python tests/test_writers.py INDEX NEW.jsonl WORK"""

import itertools, json, os, sys, threading

H = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [H + "/..", H + "/../ilogs_search/builders"]
import add
from search import Search

index, W = sys.argv[1], sys.argv[3]
os.makedirs(W, exist_ok=True)
build, waiting, go_on = add.build, threading.Event(), threading.Event()


def slow_merge(files, out, *a, **k):  # a merge gets prepared parts, add a log file; it waits here, as a long one would
    r = build(files, out, *a, **k)
    if isinstance(files, list):
        waiting.set()
        assert go_on.wait(300)
    return r


add.build = slow_merge


def batch(name, n=300):
    f = f"{W}/{name}.jsonl"
    part = list(itertools.islice(lines, n))
    assert len(part) == n
    open(f, "wb").writelines(part)
    return f, [json.loads(x)["text"].encode() for x in part]


def texts(S):
    o = []
    for s in range(S.ix.num_shards):
        o += S.ix.text_slice(s, 0, S.ix.shard_n(s) - 1).split(b"\xff")[1:]
    return o


def numbers(S, q):  # of all events with q, and how many the count says
    a = S.raw(q, limit=S.ix.ndocs(), count=True)
    assert len(a["top"]) == a["events"]
    return sorted(map(int, a["top"]))


for n, (drop, merged) in enumerate(itertools.product((False, True), (3, 2, 1))):
    lines = iter(open(sys.argv[2], "rb"))
    D = f"{W}/new{n}"
    S = Search(index, new_dir=D)
    base = S.ix.ndocs()
    docs, dead = texts(S), set()
    for i in range(3):
        f, t = batch(f"{n}_{i}")
        S.add(f)
        docs += t
    old = [base + 5, base + 300, base + 777, base + 899, base - 1]  # deleted before the merge
    S.delete(old)
    dead |= set(old)
    waiting.clear()
    go_on.clear()
    failed = []

    def merge():
        try:
            S.merge(last=merged, drop=drop)
        except BaseException as e:
            failed.append(e)

    t = threading.Thread(target=merge)
    t.start()
    if merged > 1 or drop:
        assert waiting.wait(300)
    for i in range(2):  # while the merge runs
        f, x = batch(f"{n}_during{i}")
        S.add(f)
        docs += x
    late = [base + 6, base + 880, base + 905]  # one of the merged segments (or not), one of a new one
    S.delete(late)
    dead |= set(late)
    go_on.set()
    t.join()
    assert not failed, failed
    f, x = batch(f"{n}_after")
    S.add(f)
    docs += x
    if drop:  # the events deleted before the merge are gone from the files, and later events moved up
        first = base + 300 * (3 - merged)
        gone = sorted(d for d in old if d >= first)
        dead = {d - sum(g < d for g in gone) for d in dead if d not in gone}
        docs = [x for d, x in enumerate(docs) if d not in gone]
    for state in ("now", "opened again"):
        assert texts(S) == docs, (drop, merged, state, S.ix.ndocs(), len(docs))
        assert S.dead == dead, (drop, merged, state, sorted(S.dead), sorted(dead))
        for q in [b"e", b"error", b"the "] + [d[:25] for d in docs[-1000::97] if d]:
            assert numbers(S, q) == [i for i, x in enumerate(docs) if q in x and i not in dead], (drop, merged, state)
        S = Search(index, new_dir=D)
    left = {
        f"{D}/{x}" for x in os.listdir(D) if os.path.isdir(f"{D}/{x}") and not x.endswith(".prep")
    }  # .prep: the text
    assert left == {d for d, _ in S.new}, "folders that no segment uses"
    print("drop" if drop else "keep", "last", merged, "ok", flush=True)
print("all right")
