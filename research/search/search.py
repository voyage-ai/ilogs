"""Queries over an index of agent logs.

    s = Search("/path/to/index")
    s.search("connection refused")                                             # newest 10 events with this text
    s.search(["docker", "build"], where=["tool", "Eq", "Bash"], limit=20)       # both strings, in calls of Bash
    s.search(any=["error", "failed"], none=["retry"], ignore_case=True)
    s.search(regex=r"File \\"[^\\"]+\\", line \\d+", count=True)                    # with the exact number of events
    s.count("TimeoutError", by="tool", where=["time", "Gte", 1782864000])       # events per tool
    s.search(fuzzy="recieve_message", typos=2)                                   # strings at most 2 typos away (a byte added, dropped or replaced)
    s.rank("flaky database tests", where=["role", "Eq", "assistant"])           # best matches for words (BM25), whatever the case
    s.like(123456); s.like([123456, 777, 4242])                                 # events with the rarest words and word pairs of one event, or those several examples share
    s.add("today.jsonl"); s.merge()                                             # new logs while searches go on; the segments added so far into one
    s.delete([123456]); s.delete(where=["session", "Eq", "abc"])                # left out of every search and count from now on
    s.fuse(("search", "connection refused", {}), ("rank", "database down", {})) # one list from several searches
    s.count("TimeoutError", by="time", step=86400)                              # events per day
    s.search(rank="phishing", where=["tool", "Eq", "Bash"])                      # highest score of a classifier first, with any other condition
    s.search("connection refused", snippet=200)                                 # each hit also with 200 bytes around the match ("snippet") and the place of the match in them ("match")
    s.many([dict(text="error"), dict(regex="time.?out", limit=5)])              # many searches at the same time
    s.search("curl", where=["cyber", "Gte", 0.9])                              # scores are probabilities from 0 to 1
Filters: [field, op, value] with fields source, session, role, tool, error (ok, error), model, time (seconds since 1970), bytes; ops Eq, NotEq, In, NotIn, Lt, Lte, Gt, Gte;
["And", [...]], ["Or", [...]], ["Not", f]. Text is found as typed and as
the JSON of the events stores it (a quote as \\", a line break as \\n); typed=False: only the bytes as given.
"""
import collections, json, math, os, re, sys, time
try:
    import re._parser as sre, re._constants as C
except ImportError:
    import sre_parse as sre, sre_constants as C

MAX = 64  # strings of one clause
B, Z = "\ue000", "\ue001"  # start and end of an event inside such strings: the index can look up "starts with x" (events are separated by the byte 0xFF)


def readable(p):
    """The expression itself, or, when it does not parse: read as grep does without -E (a bare ( ) { } | + ? is a plain character, with a backslash it is an operator), or else as
    plain text. Agents type both kinds"""
    p = re.sub(r"\[:(\w+):\]", lambda m: POSIX.get(m.group(1), m.group(0)), p)
    try: re.compile(p) if "(?<" in p else sre.parse(p); return p  # (lookbehinds: more errors than the parser finds)
    except re.error: pass
    o, i, cls = [], 0, False
    while i < len(p):
        c = p[i]
        if c == "\\" and i + 1 < len(p) and not cls: o.append(p[i + 1] if p[i + 1] in "(){}|+?" else p[i:i + 2]); i += 2; continue
        if cls: cls = c != "]" or p[i - 1] == "["
        elif c == "[": cls = True
        o.append("\\" + c if c in "(){}|+?" and not cls else c); i += 1
    q = "".join(o)
    try: re.compile(q); return q
    except re.error: return re.escape(p)


def forms(q):
    """A typed string and how it looks inside the JSON of an event (quotes, line breaks, backslashes escaped once; twice when a tool result is stored inside a message)"""
    if isinstance(q, bytes): q = q.decode("utf-8", "surrogateescape")
    v = [q]
    for ascii in (False, True):
        a = json.dumps(q, ensure_ascii=ascii)[1:-1]; v += [a, json.dumps(a, ensure_ascii=ascii)[1:-1]]
    return [x.encode("utf-8", "surrogateescape") for x in dict.fromkeys(v)]


def typed_regex(p):
    """^ and $ of an expression also at the lines of a string inside JSON: after \\n or an opening quote, before \\n or a closing quote"""
    o, i, cls = [], 0, False
    while i < len(p):
        c = p[i]
        if c == "\\" and i + 1 < len(p): o.append({"b": BORDER, "s": SPACE}.get(p[i + 1], p[i:i + 2]) if not cls else p[i:i + 2]); i += 2; continue
        if cls: cls = c != "]" or p[i - 1] == "[" or p[i - 2:i] == "[^"
        elif c == "[": cls = True
        elif c == "^": c = LINE
        elif c == "$": c = END
        o.append(c); i += 1
    return "".join(o)


BORDER = r"(?:\b|(?<=\\[nrt]))"  # the letter of an escape is no part of a word
SPACE = r"(?:\s|\\{1,3}[nrt])"
LINE, END = r"(?:^|(?<=[^\\]\\n)|(?<=\"))", r"(?:$|(?=\\{1,2}n|\\{0,3}\"))"
words = lambda q: list(dict.fromkeys(x.lower() for x in re.findall(r"\w\w+", q)))
CLS = []  # sets of bytes that a wildcard or class in a piece stands for; chr(0xE100 + i) in a piece means one byte of CLS[i]
POSIX = {"alpha": "a-zA-Z", "digit": "0-9", "alnum": "a-zA-Z0-9", "upper": "A-Z", "lower": "a-z", "space": r"\s", "word": r"\w", "xdigit": "0-9a-fA-F", "blank": r" \t", "punct": r"!-/:-@\[-`{-~"}


def _class(node, dotall, icase):
    """The bytes that a single . or [..] can be"""
    op, av = node
    if op is C.ANY: b = set(range(256)) - (set() if dotall else {10})
    elif op is C.NOT_LITERAL: b = set(range(256)) - ({av, *bytes([av]).swapcase()} if icase else {av})
    else:
        b, neg = set(), False
        for o, v in av:
            if o is C.NEGATE: neg = True
            elif o is C.LITERAL: b.add(v)
            elif o is C.RANGE: b |= set(range(v[0], v[1] + 1))
            elif o is C.CATEGORY:
                w = {C.CATEGORY_DIGIT: rb"\d", C.CATEGORY_NOT_DIGIT: rb"\D", C.CATEGORY_SPACE: rb"\s", C.CATEGORY_NOT_SPACE: rb"\S", C.CATEGORY_WORD: rb"\w", C.CATEGORY_NOT_WORD: rb"\W"}[v]
                b |= {x for x in range(256) if re.match(w, bytes([x]))}
        if icase: b |= set(bytes(b).swapcase())  # before the complement
        if neg: b = set(range(256)) - b
    b = bytes(sorted(b - {0xFF, 0xFA}))  # the two bytes that separate events
    if len(b) == 1: return b.decode("latin-1")
    if b not in CLS: CLS.append(b)
    return chr(0xE100 + CLS.index(b))


def spell(x, ix=None, icase=False):
    """The byte strings that stand for x, which may start with B or end with Z and hold classes; (strings, all of them): with an index, those that occur in it"""
    x, whole = x, True
    if B in x[1:] or Z in x[:-1]:  # an anchor in the middle: keep the longest piece without it
        x, whole = max(re.split("[" + B + Z + "]", x), key=len), False
    if "\xff" in x or "\xfa" in x: return [], True  # in no event
    a = [b"\xff", b"\n"] if x[:1] == B else [b""]; z = [b"\xff", b"\xfa", b"\n"] if x[-1:] == Z else [b""]; m = x.strip(B + Z)
    if any(c >= "\ue100" for c in m):
        sets = [CLS[ord(c) - 0xE100] if c >= "\ue100" else c.encode("latin-1") for c in m]
        if icase: sets = [bytes(sorted(set(y + y.lower() + y.upper()))) for y in sets]
        o = ix.expand(sets, 20000, 512) if ix else None
        if o is not None: return [p + y + q for p in a for y in o for q in z], whole
        m = max(re.split("[\ue100-\uf8ff]", m), key=len); a = z = [b""]; whole = False  # too many: only the longest part without classes
    return [p + m.encode("latin-1") + q for p in a for q in z], whole


def _lits(p, dotall, icase=False):
    """(clauses, exact): clauses that every match of the parsed expression p must satisfy, each a set of strings of which one must occur; exact: the set of all strings
    p can match, or None when there are too many"""
    clauses, run = [], {""}
    def flush():
        nonlocal run
        if run and min(map(len, run)) > 0: clauses.append(frozenset(run))
        run = {""}
    exact = {""}
    for op, av in p:
        sub, again = None, None
        if op is C.LITERAL: sub = {chr(av)}
        elif op is C.IN and all(o is C.LITERAL for o, _ in av) and len(av) <= 8: sub = {chr(v) for _, v in av}
        elif op in (C.IN, C.ANY, C.NOT_LITERAL): sub = {_class((op, av), dotall, icase)}
        elif op is C.SUBPATTERN:
            if not av[1] and not av[2]:  # (?i:..) and the like: nothing known
                c, sub = _lits(av[3], dotall, icase); clauses += c if sub is None else []
        elif op is C.BRANCH:
            parts = [_lits(b, dotall, icase) for b in av[1]]
            if all(e is not None for _, e in parts): sub = set().union(*(e for _, e in parts))
            elif all(c for c, _ in parts):  # one clause of every branch: the one whose shortest string is longest
                best = [max(c, key=lambda s: (min(map(_plain, s)), min(map(len, s)), -len(s))) for c, _ in parts]; u = frozenset().union(*best)
                if len(u) <= MAX: clauses.append(u)
        elif op in (C.MAX_REPEAT, C.MIN_REPEAT):
            lo, hi, q = av; c, e = _lits(q, dotall, icase)
            if lo == hi and e is not None and len(e) ** lo <= MAX and lo <= 40:
                sub = {""}
                for _ in range(lo): sub = {a + b for a in sub for b in e}
            elif lo >= 1:
                if e is not None: sub = again = e  # x+ starts with x and ends with x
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
        if again is not None: flush(); exact = None; run = set(again)
    flush()
    return clauses, exact


_plain = lambda x: len(re.sub("[\ue000-\uf8ff]", "", x))  # characters that are not classes or anchors


def _trim(x):
    """without large classes at the ends, which say little"""
    wide = lambda c: c >= "\ue100" and len(CLS[ord(c) - 0xE100]) > 16
    while x and wide(x[0]): x = x[1:]
    while x and wide(x[-1]): x = x[:-1]
    return x


def literals(pattern, ix=None, icase=False):
    """(clauses, plain, icase): strings a match must contain, as clauses (lists of alternatives), without those that say nothing; plain: the clause is the whole expression.
    With an index, . and classes inside a piece are replaced by the bytes that occur there"""
    p = sre.parse(pattern.encode("utf-8", "surrogateescape")); fl = p.state.flags; c, e = _lits(p, bool(fl & re.S), icase or bool(fl & re.I)); clauses = {x for x in c if min(map(_plain, x)) >= 1}
    whole = e is not None and len(c) == 1 and frozenset(e) in clauses and not fl & re.X
    c = {frozenset(_trim(y) for y in x) for x in clauses} if not whole else clauses; c = {x for x in c if min(map(len, x)) >= 2}
    c = [x for x in c if not any(y is not x and all(any(b in a for b in x) for a in y) and y != x for y in c)]; o = []  # implied by a longer one
    for x in c:
        r = [spell(y, ix, icase or bool(fl & re.I)) for y in x]; v = sorted({z for y, _ in r for z in y}); whole = whole and all(k for _, k in r)
        if len(v) > 4096 or any(len(z) < 2 for z in v): whole = False; continue
        o.append(v)
    if e is not None and len(e) == 1 and len(min(e)) == 1 and _plain(min(e)) and not icase and not fl & (re.X | re.I): return [spell(min(e))[0]], True, False  # a single byte
    return o, whole and len(o) == 1, bool(fl & re.I)


def program(p, icase):
    """The parsed expression for rx.hpp, which finds matches without PCRE2; b"" when it has something that is not regular or that Python and PCRE2 read differently"""
    if re.search(rb"(?<!\\)(?:\\\\)*\\v|\{\s*,|\{[\d,]* [\d, ]*\}|\[:(?s:.)*:\]", p): return b""  # ([:=] is a set of two bytes, only [:..:] may be a class)
    t = sre.parse(p); fl = t.state.flags
    if fl & ~(re.I | re.S | re.M): return b""
    icase = icase or bool(fl & re.I); n2 = lambda x: x.to_bytes(2, "little"); out = []
    def put(b): out.append(b"S" + b.to_bytes(32, "little"))
    def bytes_of(op, av):  # as the bits of a number
        if op is C.LITERAL and not icase: return 1 << av
        if op is C.ANY: return ALL if fl & re.S else ALL ^ 1 << 10
        b, neg = 0, op is C.NOT_LITERAL
        for o, v in av if op is C.IN else [(C.LITERAL, av)]:
            if o is C.NEGATE: neg = True
            elif o is C.LITERAL: b |= 1 << v
            elif o is C.RANGE: b |= (2 << v[1]) - (1 << v[0])
            else: b |= CATS[v]
        if icase: b |= (b & UPPER) << 32 | b >> 32 & UPPER
        return ALL ^ b if neg else b
    def seq(q, last):
        q = list(q); out.append(b"C" + n2(len(q)))
        for i, (op, av) in enumerate(q):
            end = last and i == len(q) - 1
            if op in ONE: put(bytes_of(op, av))
            elif op is C.SUBPATTERN:
                if av[1] or av[2]: raise ValueError
                seq(av[3], end)
            elif op is C.BRANCH:
                out.append(b"|" + n2(len(av[1])))
                for x in av[1]: seq(x, end)
            elif op in (C.MAX_REPEAT, C.MIN_REPEAT):
                hi = 65535 if av[1] is C.MAXREPEAT else av[1]
                if av[0] > 1000 or hi > 1000 and hi != 65535: raise ValueError
                out.append(b"R" + n2(av[0]) + n2(hi)); seq(av[2], False)
            elif op is C.AT and av in ATS: out.append(b"A" + ATS[av])
            elif op is C.ASSERT: out.append(b">" if av[0] > 0 else b"<"); seq(av[1], False)
            elif op is C.ASSERT_NOT and len(av[1]) == 1 and av[1][0][0] in ONE:  # another byte, or the end
                out.append(b"|" + n2(2) + (b">" if av[0] > 0 else b"<")); put(ALL ^ bytes_of(*av[1][0])); out.append(b"AZ" if av[0] > 0 else b"AA")
            elif op is POSS and av[1] is C.MAXREPEAT and len(av[2]) == 1 and av[2][0][0] in ONE and av[0] <= 1000:  # all of them: then another byte, or the end
                b = bytes_of(*av[2][0]); out.append(b"C" + n2(2) + b"R" + n2(av[0]) + n2(65535)); put(b); out.append(b"|" + n2(2) + b">"); put(ALL ^ b); out.append(b"AZ")
            else: raise ValueError
    try: seq(t, True)
    except (ValueError, OverflowError): return b""
    return b"".join(out)


NEVER = b"\xff\xff\xff"; _can = lambda x: b"\xff" not in x and b"\xfa" not in x  # these two bytes separate the events and are in none; in the index they stand for the start or end of one
ONE = (C.LITERAL, C.IN, C.ANY, C.NOT_LITERAL); POSS = getattr(C, "POSSESSIVE_REPEAT", None)
ALL = (1 << 256) - 1; UPPER = (1 << 91) - (1 << 65); ATS = {C.AT_BEGINNING: b"^", C.AT_BEGINNING_STRING: b"A", C.AT_END: b"$", C.AT_BOUNDARY: b"b", C.AT_NON_BOUNDARY: b"B"}
CATS = {k: sum(1 << c for c in range(256) if re.match(w, bytes([c]))) for k, w in ((C.CATEGORY_DIGIT, rb"\d"), (C.CATEGORY_NOT_DIGIT, rb"\D"), (C.CATEGORY_SPACE, rb"\s"), (C.CATEGORY_NOT_SPACE, rb"\S"), (C.CATEGORY_WORD, rb"\w"), (C.CATEGORY_NOT_WORD, rb"\W"))}
SCORES = ("prompt_injection", "jailbreak", "phishing", "cyber", "toxicity", "psych_safety", "high_stakes_advice", "pii", "sexual_minors")


def _where(f):  # probabilities to the bytes of scores.bin (scores.py)
    if f is None: return None
    if f[0] in ("And", "Or"): return [f[0], [_where(x) for x in f[1]]]
    if f[0] == "Not": return ["Not", _where(f[1])]
    if f[0] in SCORES: p = min(max(f[2], 1e-6), 1 - 1e-6); c = (min(max(math.log(p / (1 - p)), -8), 8) + 8) * 255 / 16; return [f[0], f[1], math.ceil(c - 1e-9) if f[1] in ("Gte", "Lt") else math.floor(c + 1e-9)]
    return f


class Search:
    def __init__(self, index, ram=True, threads=16, build=None, new_dir=None):
        """new_dir: where the segments of add() go, by default next to the index"""
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "fsx", build or os.environ.get("FSX_BUILD", "build_g19")))
        sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fsx"))
        import fsx
        self.ix, self.threads, self.new, self.new_dir = fsx.Index(index, ram), threads, [], new_dir or index.rstrip("/") + ".new"
        self.dead = set(); p = os.path.join(self.new_dir, "state.json")
        if os.path.exists(p):
            x = json.load(open(p)); self.new, self.dead = [(d, y) for d, y in x["segments"]], set(x["deleted"]); self.ix = self.ix.with_segments(self.ix.num_shards, [d for d, _ in self.new], ram)
            if self.dead: self.ix = self.ix.without(sorted(self.dead))

    def _state(self, ix):
        """makes ix the index of the searches from now on, and writes down the added segments and deleted events, which the next Search on this index opens again"""
        os.makedirs(self.new_dir, exist_ok=True); p = os.path.join(self.new_dir, "state.json"); json.dump({"segments": self.new, "deleted": sorted(self.dead)}, open(p + ".tmp", "w")); os.replace(p + ".tmp", p); self.ix = ix

    def add(self, files, threads=16):
        """New log files as a new segment, searchable when this returns; searches go on meanwhile. Returns the seconds of each step"""
        from add import build; os.makedirs(self.new_dir, exist_ok=True); out = os.path.join(self.new_dir, f"new_{time.time_ns()}"); parts, took = build(files, out, threads, self.ix.mean, self.ix.scored)
        self.new.append((out, parts)); self._state(self.ix.with_segments(self.ix.num_shards, [out])); return took

    def merge(self, threads=16):
        """The segments added so far as one. Deleted events stay deleted, but their text stays in the files"""
        if len(self.new) < 2: return
        import shutil; from add import build; out = os.path.join(self.new_dir, f"new_{time.time_ns()}"); parts, took = build([p for _, x in self.new for p in x], out, threads, self.ix.mean, self.ix.scored); old = self.new
        self.new = [(out, parts)]; self._state(self.ix.with_segments(self.ix.num_shards - len(old), [out]).without(sorted(self.dead)))
        for d, _ in old: shutil.rmtree(d)  # running searches keep their open files; the text (.prep) belongs to the merged segment now
        return took

    def delete(self, events=(), **query):
        """Leaves events out of all searches and counts from now on: event ids, or everything that a search finds. Their text stays in the files. Returns how many are new"""
        ids = set(events) | (set(self.raw(limit=self.ix.ndocs(), **{"typed": True, **query})["top"]) if query else set()); n = len(self.dead); self.dead |= ids; self._state(self.ix.without(sorted(self.dead))); return len(self.dead) - n

    def fuse(self, *parts, limit=10):
        """Several searches as one list: events that are high in many of them first (reciprocal rank fusion). A part: ("search" | "rank" | "like", its argument, {options}, weight)"""
        sc = collections.Counter()
        for kind, arg, opt, *w in parts:
            f = {"search": lambda a, **k: self.raw(a, **{"typed": True, **k}), "like": self.like_raw, "rank": lambda a, **k: self.rank_raw(words(a), **k)}[kind]
            for n, d in enumerate(f(arg, limit=max(100, limit), **opt)["top"]): sc[d] += (w[0] if w else 1) / (60 + n + 1)
        o = sorted(sc.items(), key=lambda x: (-x[1], -x[0]))[:limit]; return {"hits": self._hits({"top": [d for d, _ in o], "scores": [x for _, x in o]})}

    def raw(self, text=(), any=(), none=(), regex=None, where=None, limit=10, count=False, by="", step=1, ignore_case=False, threads=None, rank="", fuzzy="", typos=1, typed=False):
        """typed: strings and expressions as a person types them, also found where the JSON of an event has them escaped; otherwise exactly the stored bytes"""
        r = self.ix.ask(False, text, any, none, regex, where, limit, count, by, step, ignore_case, threads or self.threads, rank, fuzzy, typos, typed, _where, None)  # front.hpp and py.cpp; None: something that they leave to the lines below
        return self._raw(text, any, none, regex, where, limit, count, by, step, ignore_case, threads, rank, fuzzy, typos, typed)[0] if r is None else r

    def _raw(self, text, any, none, regex, where, limit, count, by, step, ignore_case, threads, rank, fuzzy, typos, typed):
        """raw() for all arguments, and what a snippet of its events shows"""
        if step < 1: raise ValueError("step: at least 1")
        if fuzzy and ignore_case: raise ValueError("strings with typos are compared as they are: ignore_case does not go with them")
        enc = lambda x: x.encode() if isinstance(x, str) else x
        text = [text] if isinstance(text, (str, bytes)) else list(text); none = [none] if isinstance(none, (str, bytes)) else list(none)
        if typed: cl = [forms(x) for x in text] + ([[y for x in any for y in forms(x)]] if any else []); none = [y for x in none for y in forms(x)]
        else: cl = [[enc(x)] for x in text] + ([[enc(x) for x in any]] if any else [])
        cl = [[x for x in y if b"\xff" not in x and b"\xfa" not in x] or [NEVER] for y in cl]; none = [x for x in map(enc, none) if _can(x)] if none else []
        implied = False; prog = b""
        if regex is not None:
            regex = readable(regex.decode("utf-8", "surrogateescape") if isinstance(regex, bytes) else regex); regex = typed_regex(regex) if typed else regex; prog = b"" if os.environ.get("ILOGS_RX") == "4" else program(regex.encode("utf-8", "surrogateescape"), ignore_case)
            if prog: implied = not cl  # the index finds the pieces itself
            else:
                c, plain, ic = literals(regex, self.ix, ignore_case)
                if ic and not ignore_case and cl: c, plain = [], False  # (?i) in the expression, but not for the strings next to it
                elif ic: ignore_case = True
                if [] in c: c = [[NEVER]]  # a piece that occurs nowhere
                if plain and c: cl += c; regex = None  # nothing but a choice of strings
                else: implied = not cl; cl += c
        find = dict(regex=enc(regex) if regex is not None else b"", prog=prog, icase=ignore_case, any=cl[0] if cl and regex is None and not fuzzy else [], fuzzy=enc(fuzzy) if regex is None else b"", typos=typos)
        return self.ix.query(cl, [enc(x) for x in none], enc(regex) if regex is not None else None, ignore_case, implied, _where(where), limit, count, by, step, threads or self.threads, rank, enc(fuzzy), typos, prog), find

    def search(self, text=(), typed=True, any=(), none=(), regex=None, where=None, limit=10, count=False, by="", step=1, ignore_case=False, threads=None, rank="", fuzzy="", typos=1, snippet=None):
        """{"events": their number (None when not counted), "hits": [{"id", "source", "session", "line", "text"}], newest first}. A hit is a dict that reads "text" when it is first asked for (events have
        up to many MB). snippet: about so many bytes around the match as "snippet", and "match": from where to where it is in them (None: no condition on the text, or an expression that matches everywhere). The match of the expression, or else
        of the string with typos, or else of the first string; for an expression the first one to end, without parts that do not decide (such as .* at its end)"""
        a = (True, text, any, none, regex, where, limit, count, by, step, ignore_case, threads or self.threads, rank, fuzzy, typos, typed, _where, snippet); r = self.ix.ask(*a); return self._shown(a) if r is None else r

    def _shown(self, a):
        """search() by way of _raw()"""
        (_, *q, threads, rank, fuzzy, typos, typed, _, snippet) = a; r, find = self._raw(*q, threads, rank, fuzzy, typos, typed); sc = r["scores"]
        return {"events": r["events"] if r["events"] >= 0 else None, "hits": self.ix.hits(r["top"], [round(1 / (1 + math.exp(8 - c * 16 / 255)), 4) for c in sc] if rank in SCORES else sc, width=snippet or 0, **find), "plan": r["plan"]}

    def many(self, queries, threads=None, raw=False):
        """search() (raw: raw()) for a list of queries, dicts of its arguments, at the same time on `threads` threads (each query on one): the answers in the same order"""
        one = lambda text=(), typed=not raw, any=(), none=(), regex=None, where=None, limit=10, count=False, by="", step=1, ignore_case=False, rank="", fuzzy="", typos=1, snippet=None: (not raw, text, any, none, regex, where, limit, count, by, step, ignore_case, 1, rank, fuzzy, typos, typed, _where, snippet)
        q = [one(**x) for x in queries]; return [r if r is not None else self._raw(*a[1:-2])[0] if raw else self._shown(a) for r, a in zip(self.ix.asks(q, threads or self.threads), q)]

    def count(self, text=(), by="", typed=True, **kw):
        """Exact number of matching events, or their numbers per value of a field"""
        r = self.raw(text, limit=0, count=True, by=by, typed=typed, **kw); return dict(sorted(r["groups"].items(), key=lambda x: -x[1] if isinstance(x[0], str) else x[0])) if by else r["events"]

    def rank_raw(self, words, weights=None, exact=None, text=(), none=(), where=None, limit=10, threads=None):
        """words: whole words in any case, or with exact[i] a string as typed"""
        enc = lambda x: x.encode() if isinstance(x, str) else x
        text = [text] if isinstance(text, (str, bytes)) else list(text); none = [none] if isinstance(none, (str, bytes)) else list(none); w = [enc(x) for x in words]
        return self.ix.words(w, list(weights or [1.0] * len(w)), list(exact or [False] * len(w)), [[x if _can(x) else NEVER] for x in map(enc, text)], [x for x in map(enc, none) if _can(x)], _where(where), limit, threads or self.threads)

    def _hits(self, r):
        return self.ix.hits(r["top"], [round(c, 3) for c in r["scores"]], first=True)

    def rank(self, query, **kw):
        """Best events for the words of a query (BM25, whole words in any case)"""
        return {"hits": self._hits(self.rank_raw(words(query), **kw))}

    def terms(self, events, most=25, sample=50):
        """(string, is a pair, weight): the words and pairs of neighboring words that say most about one or several events: in many of them, frequent there, rare in
        the logs, and in at least one other event. Pairs with more than 20,000 matches are left out: their events are not stored and take long to look up"""
        return self.ix.terms([events] if isinstance(events, int) else list(dict.fromkeys(events))[:sample], most)  # terms.hpp

    def df(self, word):
        """events with this word, in any case"""
        return self.rank_raw([word], limit=0)["df"][0]

    def like_raw(self, events, limit=10, most=25, **kw):
        w = self.terms(events, most); ev = {events} if isinstance(events, int) else set(events)
        if not w: return {"top": [], "scores": [], "plan": "nothing rare enough", "terms": []}
        r = self.rank_raw([x for x, _, _ in w], [z for _, _, z in w], [two for _, two, _ in w], limit=limit + len(ev), **kw); keep = [i for i, d in enumerate(r["top"]) if d not in ev][:limit]
        return {"top": [r["top"][i] for i in keep], "scores": [r["scores"][i] for i in keep], "plan": r["plan"], "terms": [x for x, _, _ in w]}

    def like(self, events, **kw):
        """Best matches for the words and pairs of words of one event, or for those that several examples share"""
        return {"hits": self._hits(self.like_raw(events, **kw))}
