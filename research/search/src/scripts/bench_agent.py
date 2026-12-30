"""Per-query latency on the agent-log corpus: count and, for matches, one snippet (+-500 bytes), one query at a time from Python.
Writes per query class, length, count, seconds (no query text), and for ilogs the outcome of the 24-byte table
(0 not used, 1 answered, 2 over the candidate cap -> FM-index) and its candidates.
  python scripts/bench_agent.py --engine ilogs|igm|infinigram --index DIR --queries FILE --mode ram|cold --out FILE [--per 50]
"""

import argparse, collections, json, os, time
from bench_query import Ilogs, IGM, InfiniGram, evict


def main():
    ap = argparse.ArgumentParser()
    for x in ("engine", "index", "queries", "mode", "out"):
        ap.add_argument("--" + x, required=True)
    ap.add_argument("--per", type=int, default=0, help="at most this many queries per class and length group")
    a = ap.parse_args()
    qs = json.load(open(a.queries))
    if a.per:
        seen, keep = collections.Counter(), []
        for q in qs:
            k = (q["cls"], q["len"] if q["cls"] == "span" else 0)
            seen[k] += 1
            if seen[k] <= a.per:
                keep.append(q)
        qs = keep
    eng = {"igm": IGM, "infinigram": InfiniGram, "ilogs": Ilogs}[a.engine](a.index, a.mode)
    if a.engine == "infinigram":
        eng.prepare([q["q"] for q in qs])
    eng.fast = a.engine == "ilogs"
    last = None
    if eng.fast:
        import ilogs_search

        last = ilogs_search.last_lookup
    cold, rows = a.mode == "cold", []
    for q in qs:
        s = q["q"]
        if last:
            last()
        if cold:
            evict(eng.files)
        t = time.perf_counter()
        c = eng.count(s)
        dt = time.perf_counter() - t
        r = {"cls": q["cls"], "len": q["len"], "count": int(c), "s": dt}
        if last:
            r["kg"], r["cands"] = last()
        rows.append(r)
    for q, r in zip(qs[::-1], rows[::-1]):  # snippets in a second pass, in reverse order
        if not r["count"]:
            continue
        s = q["q"]
        if cold:
            evict(eng.files)
        t = time.perf_counter()
        if eng.fast:
            eng.snippets(s, 1, 500)
        else:
            seg = eng.find(s)
            i = next(i for i, (lo, hi) in enumerate(seg) if hi > lo)
            eng.snippet(i, seg[i][0], len(s.encode()), 500)
        r["snip_s"] = time.perf_counter() - t
    json.dump(
        {
            "engine": a.engine,
            "mode": a.mode,
            "host": os.uname().nodename,
            "index_bytes": sum(map(os.path.getsize, eng.files)),
            "rows": rows,
        },
        open(a.out, "w"),
    )
    v = sorted(r["s"] for r in rows)
    print(
        a.engine,
        a.mode,
        len(v),
        "count mean %.1f p50 %.1f p99 %.1f us"
        % (sum(v) / len(v) * 1e6, v[len(v) // 2] * 1e6, v[int(0.99 * len(v))] * 1e6),
    )


if __name__ == "__main__":
    main()
