"""ripgrep on the same regular expressions as bench_types.py: rx_check.py INDEX LINES QUERIES_GREP OUT [n]: events per expression and time, against search.py"""

import json, os, random, subprocess, sys, time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from search import Search

S = Search(sys.argv[1])
r = random.Random(4)
Q = json.load(open(sys.argv[3]))
n = int(sys.argv[5])
plain = [x["q"] for x in Q if x["cls"] == "plain" and x["q"].strip()]
rx = [x for x in Q if x["cls"] == "regex"]
alt = [1 for x in Q if x["cls"] == "alternatives"]
r.shuffle(plain)
r.shuffle(rx)
rows = []
for x in rx:
    if len(rows) >= n:
        break
    try:
        t = time.perf_counter()
        a = S.raw(regex=x["q"], ignore_case=x["ic"], limit=0, count=True)
        d = time.perf_counter() - t
    except Exception:
        continue
    t = time.perf_counter()
    p = subprocess.run(
        [
            "rg",
            "-c",
            "-a",
            "--no-filename",
            "--no-config",
            "-j",
            "128",
            "--",
            "(?-u" + ("i" if x["ic"] else "") + ":" + x["q"] + ")",
            sys.argv[2],
        ],
        capture_output=True,
        text=True,
    )
    e = time.perf_counter() - t
    if p.returncode > 1:
        continue
    rows.append(
        {
            "events": a["events"],
            "rg_events": sum(map(int, p.stdout.split())),
            "s": d,
            "rg_s": e,
            "gave_up": a["regex_gave_up"],
            "plan": a["plan"],
        }
    )
json.dump(rows, open(sys.argv[4], "w"))
m = lambda k: sorted(x[k] for x in rows)[len(rows) // 2]
print(
    len(rows),
    "expressions; same number of events:",
    sum(x["events"] == x["rg_events"] for x in rows),
    "; median count %.4f s, ripgrep %.3f s" % (m("s"), m("rg_s")),
    "; differences",
    [(x["events"], x["rg_events"], x["gave_up"]) for x in rows if x["events"] != x["rg_events"]][:8],
)
