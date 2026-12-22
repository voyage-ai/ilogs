"""Query kinds beyond counting, on the agent-log index (one thread, RAM), against brute force when --check: count, events (distinct documents and the newest
10), and count ignoring case, by query class, number of matches and length. No query text is written.
  python scripts/bench_kinds.py INDEX QUERIES OUT [--check]"""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fsx", os.environ.get("FSX_BUILD", "build")))
import fsx
ix = fsx.Index(sys.argv[1], True); rows = []; check = "--check" in sys.argv; MOST, LIM = 100000, 300000
if check: T = [ix.text_slice(s, 0, ix.shard_n(s) - 1) for s in range(ix.num_shards)]
def tm(f):
    t = time.perf_counter(); r = f(); return time.perf_counter() - t, r
Q = json.load(open(sys.argv[2])) if not check else None
if check:
    import random
    r = random.Random(2); Q = []
    for _ in range(int(sys.argv[3])):
        t = r.choice(T); L = r.choice([3, 5, 9, 20, 40, 60, 200]); p = r.randrange(max(1, len(t) - L)); Q.append({"cls": "x", "q": t[p:p + L]})
for x in Q:
    q = x["q"] if check else x["q"].encode()
    c_s, c = tm(lambda: ix.count_il(q)); e_s, (occ, docs, top) = tm(lambda: ix.events(q, MOST, 10)); i_s, (ic, st) = tm(lambda: ix.icount(q, LIM)) if len(q) <= 200 else (None, (0, 0))
    assert occ == c, (len(q), occ, c)
    if check:
        dv = [d.count(q) and 1 for t in T for d in t.split(b"\xff")] if b"\xff" not in q else None
        if dv and docs >= 0: assert docs == sum(dv), (docs, sum(dv))
        assert docs >= 0 or c > MOST
        if len(q) <= 200 and st <= LIM:
            lq, n = q.lower(), 0
            for t in T:
                lt = t.lower(); i = lt.find(lq)
                while i >= 0: n += 1; i = lt.find(lq, i + 1)
            assert n == ic, (q, n, ic)
        continue
    rows.append({"cls": x["cls"], "len": len(q), "count": int(c), "docs": int(docs), "count_s": c_s, "events_s": e_s, "icount_s": i_s, "icount": int(ic), "steps": int(st)})
if check: print("ok", len(Q), "queries"); sys.exit()
json.dump(rows, open(sys.argv[3], "w"))
