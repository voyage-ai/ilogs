"""bench_rx.py INDEX CODE OUT: count of every expression of the agents, one thread, best of 2, 16 processes"""

import json, os, sys, time
from multiprocessing import Pool

idx, code, out = sys.argv[1:4]
out = os.path.abspath(out)
sys.path.insert(0, code)
os.chdir(code)
Q = sorted(
    {
        (x["q"], bool(x["ic"]))
        for x in json.load(open("/data20/chandan.singh/fast-search/data/alog/queries_grep.json"))
        if x["cls"] == "regex"
    }
)


def go(k):
    from search import Search

    S = Search(idx)
    r = []
    for i in range(k, len(Q), 16):
        b = 1e9
        for _ in range(2):
            t = time.perf_counter()
            try:
                n = S.raw(regex=Q[i][0], ignore_case=Q[i][1], typed=True, threads=1, limit=0, count=True)["events"]
            except Exception:
                n = -1
            b = min(b, time.perf_counter() - t)
        r.append((i, b, n))
    return r


if __name__ == "__main__":
    with Pool(16) as p:
        r = sorted(x for y in p.map(go, range(16), 1) for x in y)
    json.dump(r, open(out, "w"))
    t = sorted(x[1] for x in r)
    print(
        "mean %.2f ms median %.3f ms 99%% %.0f ms"
        % (sum(t) / len(t) * 1e3, t[len(t) // 2] * 1e3, t[len(t) * 99 // 100] * 1e3),
        flush=True,
    )
