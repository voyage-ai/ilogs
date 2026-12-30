"""Numbers of events (also per value of a field, with and without the newest events) against brute force: frequent strings, one without others, one of several, ignoring case, typos, filters. ILOGS_PLAN=3..8 forces
the ways of query.hpp. python tests/test_counts.py INDEX [n]"""

import os, sys

H = os.path.dirname(os.path.abspath(__file__))
a = open(H + "/test_query.py").read()
exec(a[: a.index("for n in range(N):")])


def freq(lo=1, hi=9):  # of 3 strings the most frequent one
    return max((cut(lo, hi) for _ in range(3)), key=lambda q: sum(q in docs[i] for i in range(0, len(docs), 97)))


for n in range(N):
    x = r.random()
    cl, no, ic, fz, f = [], [], False, b"", None
    s = freq if r.random() < 0.7 else cut
    if x < 0.3:
        cl = [[s()]]
    elif x < 0.55:
        cl = [[s() for _ in range(r.randrange(2, 7))]]
    elif x < 0.7:
        cl = [[s()], [s()]]
    elif x < 0.75:
        cl = [[s(), s()], [s()]]
    elif x < 0.85:
        ic = True
        cl = [[s()]]
    elif x < 0.93:
        fz = (
            (cut(8, 14) + b"        ")[: max(8, len(fz))]
            if False
            else next(q for q in iter(lambda: cut(8, 14), None) if len(q) >= 8)
        )
    if r.random() < 0.35 and not ic:
        no = [s(2, 9) for _ in range(r.randrange(1, 3))]
    if r.random() < 0.6:
        f = filt()
    if r.random() < 0.3:  # a range of times or lengths
        k = r.choice(["time", "bytes"])
        u, v = sorted(r.choice(F)[k] + r.choice([0, 0, 1, -1, 37]) for _ in range(2))
        g = ["And", [[k, "Gte", max(u, 0)], [k, "Lte", v]]]
        f = r.choice([g, ["Not", g], ["And", [g, f]] if f else g])
    by, step = r.choice(
        [
            ("", 1),
            ("", 1),
            ("tool", 1),
            ("tool", 1),
            ("role", 1),
            ("error", 1),
            ("model", 1),
            ("source", 1),
            ("session", 1),
            ("time", 3600),
            ("time", 86400),
            ("time", r.choice([60, 5000, 7200, 604800])),
        ]
    )
    lo = (lambda b: b.lower()) if ic else (lambda b: b)
    m = [
        i
        for i, d in enumerate(docs)
        if i not in GONE
        and (f is None or ev(f, F[i]))
        and all(any(lo(c) in lo(d) for c in y) for y in cl)
        and not any(q in d for q in no)
        and (not fz or close(fz, d, 1))
    ]
    q = dict(
        any=cl[0] if cl and len(cl[0]) > 1 else (),
        none=no,
        where=f,
        ignore_case=ic,
        by=by,
        step=step,
        fuzzy=fz,
        typos=1,
        threads=r.choice([1, 4]),
    )
    one = [y[0] for y in cl if len(y) == 1]
    k = r.choice([0, 0, 1, 10, 200])
    a = S.raw(one, limit=k, count=True, **q)
    assert list(a["top"]) == m[::-1][:k], ("newest", n, q, one, a["plan"])
    assert a["events"] == len(m), ("count", n, q, one, a["plan"], a["events"], len(m))
    if by:
        g = collections.Counter(F[i]["time"] // step * step if by == "time" else F[i][by] for i in m)
        assert a["groups"] == dict(g), ("groups", n, q, one, a["plan"])
    plans[a["plan"].split(";")[0]] += 1
    hits += bool(m)
print("ok", N, "queries,", hits, "with matches; plans", dict(plans.most_common()))
