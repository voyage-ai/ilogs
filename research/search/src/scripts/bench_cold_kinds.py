"""The searches that the measurements use: real strings of agents, by kind (seed fixed)"""

import json, random

R = "/data20/chandan.singh/fast-search/"


def kinds(S, n, text=None):
    Q = json.load(open(R + "data/alog/queries_grep.json"))
    r = random.Random(4)
    plain = list(dict.fromkeys(x["q"] for x in Q if x["cls"] == "plain" and x["q"].strip()))
    alt = [x["alts"] for x in Q if x["cls"] == "alternatives"]
    r.shuffle(plain)
    r.shuffle(alt)
    N = S.ix.ndocs()
    sess = [json.loads(S.ix.meta_line(r.randrange(N)))["metadata"]["session"] for _ in range(20)]
    # absent: a real identifier with two letters inside changed until it does not occur
    absent = []
    for q in plain:
        if 8 <= len(q) <= 40 and q.isascii():
            for _ in range(20):
                i = r.randrange(1, len(q) - 2)
                x = (
                    q[:i]
                    + r.choice("abcdefghijklmnopqrstuvwxyz0123456789")
                    + r.choice("abcdefghijklmnopqrstuvwxyz0123456789")
                    + q[i + 2 :]
                )
                if not S.ix.count(x.encode()):
                    absent.append(x)
                    break
        if len(absent) >= n:
            break
    t30 = ["time", "Gte", 1796000000 - 30 * 86400]
    p, new, cnt = plain[:n], dict(threads=1), dict(threads=1, limit=0, count=True)
    K = {}
    K["count"] = [dict(text=q, **cnt) for q in p]
    K["newest"] = [dict(text=q, **new) for q in p]
    for w, f in (("tool", ["tool", "Eq", "Bash"]), ("error", ["error", "Eq", "error"]), ("days", t30)):
        K["newest, " + w] = [dict(text=q, where=f, **new) for q in p]
    K["count, tool"] = [dict(text=q, where=["tool", "Eq", "Bash"], **cnt) for q in p]
    K["newest, session"] = [dict(text=q, where=["session", "Eq", r.choice(sess)], **new) for q in p]
    K["absent count"] = [dict(text=q, **cnt) for q in absent]
    K["two"] = [dict(text=[a, b], **new) for a, b in zip(p, plain[n : 2 * n])]
    K["two count"] = [dict(text=[a, b], **cnt) for a, b in zip(p, plain[n : 2 * n])]
    K["any"] = [dict(any=[a for a in x if a], **new) for x in alt[:n]]
    K["any count"] = [dict(any=[a for a in x if a], **cnt) for x in alt[:n]]
    return K
