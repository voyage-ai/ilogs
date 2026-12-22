"""events(): distinct documents, newest 10 and distinct sessions against brute force, for strings of every frequency. python tests/test_events.py INDEX [n]"""
import json, os, random, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fsx", os.environ.get("FSX_BUILD", "build")))
import fsx
ix = fsx.Index(sys.argv[1], True); r = random.Random(3); docs = []; one = ix.num_shards == 1
for s in range(ix.num_shards): docs += ix.text_slice(s, 0, ix.shard_n(s) - 1).split(b"\xff")[1:]
ses = [json.loads(ix.meta_line(d))["metadata"].get("session", d) for d in range(len(docs))]; tree = 0; seen = set()
for _ in range(int(sys.argv[2]) if len(sys.argv) > 2 else 1500):
    d = r.choice(docs); L = r.choice([1, 2, 3, 4, 5, 8, 9, 14, 20, 40, 60, 100]); p = r.randrange(max(1, len(d) - L + 1)); q = d[p:p + L]
    if not q or q in seen: continue
    seen.add(q)
    if r.random() < .05: q += b"\x01"
    m = [i for i, x in enumerate(docs) if q in x]; occ, n, top, g = ix.events(q, 10**9, 10)
    assert n == len(m), (len(q), n, len(m)); assert list(top) == m[::-1][:10], (len(q), top, m[::-1][:10])
    for k in (11, 50, 1000):  # further results, by both ways and by the planner's choice
        for plan in (0, 1, 2):
            fsx.set_param("ev_plan", plan); fsx.set_param("ev_threads", r.choice([1, 4])); o, n2, t2, _ = ix.events(q, 10**9, k); assert (n2, list(t2)) == (len(m), m[::-1][:k]), (len(q), k, plan, len(t2), len(m))
    fsx.set_param("ev_plan", 0)
    if g >= 0: tree += 1; assert not one or g == len({ses[i] for i in m}), (len(q), g)
print("ok", len(seen), "strings,", tree, "answered by the tree alone")
