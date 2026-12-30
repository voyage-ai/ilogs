"""check.py ASK.json Q.json TRUTH.json..: the merged counts of events against ripgrep on every node"""
import json, sys
A = json.load(open(sys.argv[1])); Q = json.load(open(sys.argv[2])); T = [json.load(open(f)) for f in sys.argv[3:]]; n = len(T[0]["rows"]) // 2; at = [i for i, x in enumerate(Q) if x["set"] != "test strings"][:n]
ok = bad = 0
for j, i in enumerate(at):
    a = A["rows"][i]; w = [sum(t["rows"][j]["per"].values()) for t in T]
    if a["events_per"] == w and a["events"] == sum(w): ok += 1
    else: bad += 1; print("differs: search", j, a["events_per"], w)
print("events equal to ripgrep on every node:", ok, "of", ok + bad)
