"""An expression with other clauses, on a log with some long events: before a long text is read for these, the newest events
may go on with the sets of their strings (RxSets::sets_are_due). Newest 1, 3 and 20 and counts against Python, under
filters, as it comes and with the ways in turns after every batch (ILOGS_RX_STEPS).
  SEED=1 python tests/test_long_clause.py FOLDER [SEARCHES=300]"""

import json, os, random, re, subprocess, sys

H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [H, H + "/ilogs_search/builders"]
from add import build
from search import Search

W, N = os.path.abspath(sys.argv[1]), int((sys.argv[2:] or [300])[0])
SEED = int(os.environ.get("SEED", 1))
r = random.Random(SEED)
words = ["alpha", "beta", "gamma7", "delta_x", "err: ", "code=", "42", "7", " ", " ", "zeta", "\n", "omega/", "kappa"]
rare = ["needle", "thimble", "pin99"]


def text():
    n = r.choice([3, 8, 30, 30, 200, 9000 if r.random() < 0.3 else 60])
    t = [r.choice(words) for _ in range(n)]
    for x in rare:
        if r.random() < 0.15:
            t[r.randrange(n)] = x
    return "".join(t)


if not os.path.exists(W + "/index"):
    os.makedirs(W, exist_ok=True)
    with open(W + "/logs.jsonl", "w") as f:
        for i in range(12000):
            f.write(json.dumps({"text": text(), "source": r.choice(["host1", "host2"]), "session": f"s{i // 40}", "line": i % 40}) + "\n")
    build([W + "/logs.jsonl"], W + "/index", 8, 0, (), several=True)
rows = [json.loads(x) for x in open(W + "/logs.jsonl")]
S = Search(W + "/index")
r = random.Random(SEED + 1)
long = sum(len(x["text"]) > 32768 for x in rows)
assert long > 100, long
for i in range(N):
    a, b = (r.choice(words + rare).strip() or "beta" for _ in range(2))
    rx = r.choice([f"{a}.*{b}", f"{a}[a-z ]+{b}", f"{a}[0-9]+", f"({a}|{b})[: ]+\\w", f"{a}\\w*{b}"])
    q = dict(regex=rx)
    for k in ("text", "any", "none"):
        if r.random() < 0.5:
            q[k] = r.sample(rare + ["zeta", "nothing", "gamma7"], r.choice([1, 2]))
    host = r.choice([None, None, "host1"])
    if host:
        q["where"] = ["source", "Eq", host]
    c = re.compile(rx)
    want = [
        j
        for j, x in enumerate(rows)
        if (not host or x["source"] == host)
        and all(y in x["text"] for y in q.get("text", []))
        and (not q.get("any") or any(y in x["text"] for y in q["any"]))
        and not any(y in x["text"] for y in q.get("none", []))
        and c.search(x["text"])
    ][::-1]
    T = r.choice([1, 4])
    for k in (1, 3, 20):
        got = S.raw(**q, limit=k, threads=T)["top"]
        assert list(got) == want[:k], (SEED, i, q, k, list(got), want[:k])
    assert S.raw(**q, limit=0, count=True, threads=T)["events"] == len(want), (SEED, i, q)
if "ILOGS_RX_STEPS" not in os.environ:
    for s in ("3", "50"):
        subprocess.run([sys.executable, __file__, W, str(N)], check=True, env=dict(os.environ, ILOGS_RX_STEPS=s))
    print("ok", N, "searches,", long, "long events")
