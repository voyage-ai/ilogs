"""Queries over an index of agent logs.

    s = Search("/path/to/index")
    s.search("connection refused")                                             # newest 10 events with this text
    s.search(["docker", "build"], where=["tool", "Eq", "Bash"], limit=20)       # both strings, in calls of Bash
    s.search(any=["error", "failed"], none=["retry"], ignore_case=True)
    s.search(regex=r"File \\"[^\\"]+\\", line \\d+", count=True)                    # with the exact number of events
    s.count("TimeoutError", by="tool", where=["time", "Gte", 1782864000])       # events per tool
    s.rank("flaky database tests", where=["role", "Eq", "assistant"])           # best matches for words (BM25), whatever the case
    s.like(123456)                                                              # events that share the rarest words and word pairs with event 123456
    s.count("TimeoutError", by="time", step=86400)                              # events per day
    s.search(rank="phishing", where=["tool", "Eq", "Bash"])                      # highest score of a classifier first, with any other condition
    s.search("curl", where=["cyber", "Gte", 0.9])                              # scores are probabilities from 0 to 1
Filters: [field, op, value] with fields source, session, role, tool, error (ok, error), model, time (seconds since 1970), bytes; ops Eq, NotEq, In, NotIn, Lt, Lte, Gt, Gte;
["And", [...]], ["Or", [...]], ["Not", f]. Text is matched as stored (JSON lines: a quote inside a string is stored as \\").
"""
import collections, math, os, re, sys
try:
    import re._parser as sre, re._constants as C
except ImportError:
    import sre_parse as sre, sre_constants as C

MAX = 64  # strings of one clause
B, Z = "\ue000", "\ue001"  # start and end of an event inside such strings: the index can look up "starts with x" (events are separated by the byte 0xFF)


def spell(x):
    """The byte strings that stand for x, which may start with B or end with Z"""
    if B in x[1:] or Z in x[:-1]:  # an anchor in the middle: keep the longest piece without it
        return spell(max(re.split("[" + B + Z + "]", x), key=len))
    a = [b"\xff", b"\n"] if x[:1] == B else [b""]; z = [b"\xff", b"\xfa", b"\n"] if x[-1:] == Z else [b""]
    return [p + x.strip(B + Z).encode() + q for p in a for q in z]


def _lits(p, icase):
    """(clauses, exact): clauses that every match of the parsed expression p must satisfy, each a set of strings of which one must occur; exact: the set of all strings
    p can match, or None when there are too many"""
    clauses, run = [], {""}
    def flush():
        nonlocal run
        if run and min(map(len, run)) > 0: clauses.append(frozenset(run))
        run = {""}
    exact = {""}
    for op, av in p:
        sub = None
        if op is C.LITERAL: sub = {chr(av)}
        elif op is C.IN and all(o is C.LITERAL for o, _ in av) and len(av) <= 8: sub = {chr(v) for _, v in av}
        elif op is C.SUBPATTERN: c, sub = _lits(av[3], icase); clauses += c if sub is None else []
        elif op is C.BRANCH:
            parts = [_lits(b, icase) for b in av[1]]
            if all(e is not None for _, e in parts): sub = set().union(*(e for _, e in parts))
            elif all(c for c, _ in parts):  # one clause of every branch: the one whose shortest string is longest
                best = [max(c, key=lambda s: (min(map(len, s)), -len(s))) for c, _ in parts]; u = frozenset().union(*best)
                if len(u) <= MAX: clauses.append(u)
        elif op in (C.MAX_REPEAT, C.MIN_REPEAT):
            lo, hi, q = av; c, e = _lits(q, icase)
            if lo == hi == 1: sub = e
            elif lo >= 1:
                if e is not None: flush(); clauses.append(frozenset(e)) if min(map(len, e)) > 0 else None
                else: clauses += c
            elif hi == 1 and e is not None: sub = e | {""}
        elif op is C.AT:
            if av in (C.AT_BEGINNING, C.AT_BEGINNING_STRING): sub = {B}
            elif av in (C.AT_END, C.AT_END_STRING): sub = {Z}
            else: exact = None; continue  # a word border: says nothing about the string
        if sub is not None and len(sub) * len(run) <= MAX:
            run = {a + b for a in run for b in sub}; exact = {a + b for a in exact for b in sub} if exact is not None and len(sub) * len(exact) <= MAX else None
        else:
            flush(); exact = None
            if sub is not None and len(sub) <= MAX: run = set(sub)
    flush()
    return clauses, exact


def literals(pattern, flags=0):
    """Strings a match must contain: a list of clauses (lists of alternatives), without those that say nothing"""
    p = sre.parse(pattern, flags); c, e = _lits(p, False); c = {x for x in c if min(map(len, x)) >= 2}
    c = [x for x in c if not any(y is not x and all(any(b in a for b in x) for a in y) and y != x for y in c)]  # implied by a longer one
    return [sorted({z for y in x for z in spell(y)}) for x in c if all(len(z) >= 2 for y in x for z in spell(y))], e is not None and not any(B in y[1:] or Z in y[:-1] for y in e)


SCORES = ("prompt_injection", "jailbreak", "phishing", "cyber", "toxicity", "psych_safety", "high_stakes_advice", "pii", "sexual_minors")


def _where(f):  # probabilities to the bytes of scores.bin (scores.py)
    if f is None: return None
    if f[0] in ("And", "Or"): return [f[0], [_where(x) for x in f[1]]]
    if f[0] == "Not": return ["Not", _where(f[1])]
    if f[0] in SCORES: p = min(max(f[2], 1e-6), 1 - 1e-6); c = (min(max(math.log(p / (1 - p)), -8), 8) + 8) * 255 / 16; return [f[0], f[1], math.ceil(c - 1e-9) if f[1] in ("Gte", "Lt") else math.floor(c + 1e-9)]
    return f


class Search:
    def __init__(self, index, ram=True, threads=16, build=None):
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "fsx", build or os.environ.get("FSX_BUILD", "build_g1")))
        import fsx
        self.ix, self.threads = fsx.Index(index, ram), threads

    def raw(self, text=(), any=(), none=(), regex=None, where=None, limit=10, count=False, by="", step=1, ignore_case=False, threads=None, rank=""):
        enc = lambda x: x.encode() if isinstance(x, str) else x
        text = [text] if isinstance(text, (str, bytes)) else list(text); none = [none] if isinstance(none, (str, bytes)) else list(none)
        cl = [[enc(x)] for x in text] + ([[enc(x) for x in any]] if any else []); implied = False
        if regex is not None:
            c, plain = literals(regex)
            if plain and c: cl += c; regex = None  # nothing but a choice of strings
            else: implied = not cl; cl += c
        return self.ix.query(cl, [enc(x) for x in none], enc(regex) if regex is not None else None, ignore_case, implied, _where(where), limit, count, by, step, threads or self.threads, rank)

    def search(self, text=(), **kw):
        """{"events": their number (None when not counted), "hits": [{"id", "source", "session", "line", "text"}], newest first}"""
        import json
        r = self.raw(text, **kw); hits = []
        for d in r["top"]:
            m = json.loads(self.ix.meta_line(d)); hits.append({"id": d, **m["metadata"], "text": self.ix.doc_text(d).decode("utf-8", "replace")})
        for h, c in zip(hits, r["scores"]): h["score"] = c if kw.get("rank") not in SCORES else round(1 / (1 + math.exp(8 - c * 16 / 255)), 4)
        return {"events": r["events"] if r["events"] >= 0 else None, "hits": hits, "plan": r["plan"]}

    def count(self, text=(), by="", **kw):
        """Exact number of matching events, or their numbers per value of a field"""
        r = self.raw(text, limit=0, count=True, by=by, **kw); return dict(sorted(r["groups"].items(), key=lambda x: -x[1] if isinstance(x[0], str) else x[0])) if by else r["events"]

    def rank_raw(self, words, weights=None, text=(), none=(), where=None, limit=10, k1=1.2, b=0.3, threads=None):
        """words: strings, or lists of spellings that count as one word"""
        enc = lambda x: x.encode() if isinstance(x, str) else x
        text = [text] if isinstance(text, (str, bytes)) else list(text); none = [none] if isinstance(none, (str, bytes)) else list(none)
        f = [[enc(x) for x in (w if isinstance(w, (list, tuple)) else [w])] for w in words]
        return self.ix.words(f, list(weights or [1.0] * len(f)), False, [[enc(x)] for x in text], [enc(x) for x in none], _where(where), limit, k1, b, threads or self.threads)

    def _hits(self, r):
        import json
        return [{"id": d, "score": round(c, 3), **json.loads(self.ix.meta_line(d))["metadata"], "text": self.ix.doc_text(d).decode("utf-8", "replace")} for d, c in zip(r["top"], r["scores"])]

    def rank(self, query, **kw):
        """Best events for the words of a query (BM25, whole words; as typed, lower case, Capitalized and UPPER case)"""
        w = list(dict.fromkeys(re.findall(r"\w+", query)))
        return {"hits": self._hits(self.rank_raw([list(dict.fromkeys([x, x.lower(), x.capitalize(), x.upper()])) for x in w], **kw))}

    def terms(self, event, most=25):
        """The words and pairs of neighboring words that say most about an event: frequent in it, rare in the logs, in at least one other event"""
        t = self.ix.doc_text(event)[:200000]; m = list(re.finditer(rb"[A-Za-z_][A-Za-z0-9_]{2,39}", t)); c = collections.Counter(x.group(0) for x in m)
        c.update(t[a.start():b.end()] for a, b in zip(m, m[1:]) if 1 <= b.start() - a.end() <= 2 and b"\\" not in t[a.end():b.start()]); N = self.ix.ndocs(); v = []
        for w, tf in sorted(c.items(), key=lambda x: (-x[1], x[0]))[:600]:
            n = self.ix.count_il(w)
            if n > tf and n < N / 50: v.append((math.log(N / n) * tf / (tf + 1.2), w))
        return [w for _, w in sorted(v, reverse=True)[:most]]

    def like_raw(self, event, limit=10, **kw):
        w = self.terms(event)
        if not w: return {"top": [], "scores": [], "plan": "nothing rare enough"}
        r = self.rank_raw(w, limit=limit + 1, **kw); keep = [i for i, d in enumerate(r["top"]) if d != event][:limit]
        return {"top": [r["top"][i] for i in keep], "scores": [r["scores"][i] for i in keep], "plan": r["plan"], "terms": w}

    def like(self, event, **kw):
        return {"hits": self._hits(self.like_raw(event, **kw))}
