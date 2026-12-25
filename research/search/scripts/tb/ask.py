"""ask.py MODE NODES(comma) Q.json OUT [N] [first]: every search to all nodes at once, answers merged (sum of the counts; newest 10 from the
last node that has them). Times: here, from sending to the merged answer; and inside every node."""
import json, os, select, socket, struct, sys, time
H = os.path.dirname(os.path.abspath(__file__)); mode, nodes, qf, out = sys.argv[1:5]; N = next((int(x) for x in sys.argv[5:] if x.isdigit()), 10**9); first = 8 if "first" in sys.argv else 0; cold = 4 if mode == "cold" else 0
token = open(H + "/token", "rb").read(); C = []
for n in nodes.split(","):
    a = json.load(open(f"{H}/out/addr_{mode}_{n}")); c = socket.create_connection((a["host"], a["port"])); c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1); c.sendall(token); C.append(c)
def read(c, n):
    b = b""
    while len(b) < n: b += c.recv(n - len(b)) or sys.exit("a node went away")
    return b
def ask(op, q):
    m = struct.pack("<BI", op, len(q)) + q
    if op & 4:
        for c in C: c.sendall(m)
        for c in C: read(c, 1)
        m = b"!"
    t = time.perf_counter()
    for c in C: c.sendall(m)
    r = []
    for c in C: n, ns, k = struct.unpack("<QQI", read(c, 20)); r.append((n, ns, struct.unpack(f"<{k}Q", read(c, 8 * k))))
    top = []
    for j in range(len(r) - 1, -1, -1):
        top += [(j, x) for x in sorted(r[j][2], reverse=True)]
        if len(top) >= 10: break
    return sum(x[0] for x in r), top[:10], time.perf_counter() - t, [x[1] / 1e9 for x in r], [x[0] for x in r]
q = json.load(open(qf)); net = sorted(ask(0, b"x")[2] for _ in range(2000)); rows = []
for x in q[:N] if N < len(q) else q:
    e = x["q"].encode(); r = {"set": x["set"]}
    for name, op in (("count", 1), ("events", 2)):
        if (name == "count") != (x["set"] == "test strings") and not cold: continue
        n, top, s, inside, per = ask(op | cold | first, e); r.update({name: n, name + "_s": s, name + "_in": inside, name + "_per": per}); r["top"] = top if name == "events" else r.get("top")
    rows.append(r)
json.dump(dict(mode=mode, nodes=nodes, network_s=net[len(net) // 2], rows=rows), open(out, "w")); p = lambda v, a: sorted(v)[min(len(v) - 1, int(a * len(v)))] * 1e6
print(mode, len(C), "nodes", "network alone %.0f us" % (net[1000] * 1e6))
for k in ("count", "events"):
    v = [r for r in rows if k + "_s" in r]
    if v: print(f"{k}: n {len(v)} | whole search median %.0f us, slowest 1%% %.0f us | slowest node inside: median %.1f, slowest 1%% %.1f us | one node inside: median %.1f us" % (p([r[k + "_s"] for r in v], .5), p([r[k + "_s"] for r in v], .99), p([max(r[k + "_in"]) for r in v], .5), p([max(r[k + "_in"]) for r in v], .99), p([sum(r[k + "_in"]) / len(C) for r in v], .5)))
