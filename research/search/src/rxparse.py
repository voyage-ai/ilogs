"""Expressions and strings as the user types them, made ready for the index.

readable: an expression that does not parse, read as grep would. forms, typed_regex: a string or an expression as typed
and as the JSON of the events stores it. literals: strings that every match of an expression holds, for the lists of
the index. program: the parsed expression for the automata of ilogs_search/query/regex. search.py is the only user.
"""

import json, re

try:
    import re._parser as sre, re._constants as C
except ImportError:
    import sre_parse as sre, sre_constants as C

MAX = 64  # strings of one clause
# start and end of an event inside such strings: the index can look up "starts with x" (events are separated by the
# byte 0xFF)
B, Z = "\ue000", "\ue001"


def readable(p):
    """The expression itself, or, when it does not parse: read as grep does without -E (a bare ( ) { } | + ? is a plain
    character, with a backslash it is an operator), or else as plain text. Agents type both kinds"""
    return read_as(p)[0]


def read_as(p):
    """(expression, how it was read): "regex" as it is, "grep" as grep reads it without -E, or "text": no engine
    accepts it, so it is searched as plain text and the answer has to say so"""
    p = re.sub(r"\[:(\w+):\]", lambda m: POSIX.get(m.group(1), m.group(0)), p)
    try:
        re.compile(p) if "(?<" in p else sre.parse(p)
        return p, "regex"  # (lookbehinds: more errors than the parser finds)
    except re.error:
        pass
    o, i, cls = [], 0, False
    while i < len(p):
        c = p[i]
        if c == "\\" and i + 1 < len(p) and not cls:
            o.append(p[i + 1] if p[i + 1] in "(){}|+?" else p[i : i + 2])
            i += 2
            continue
        if cls:
            cls = c != "]" or p[i - 1] == "["
        elif c == "[":
            cls = True
        o.append("\\" + c if c in "(){}|+?" and not cls else c)
        i += 1
    q = "".join(o)
    try:
        re.compile(q)
        return q, "grep"
    except re.error:
        return re.escape(p), "text"


def forms(q):
    """A typed string and how it looks inside the JSON of an event (quotes, line breaks, backslashes escaped once; twice
    when a tool result is stored inside a message)"""
    if isinstance(q, bytes):
        q = q.decode("utf-8", "surrogateescape")
    v = [q]
    for ascii in (False, True):
        a = json.dumps(q, ensure_ascii=ascii)[1:-1]
        v += [a, json.dumps(a, ensure_ascii=ascii)[1:-1]]
    return [x.encode("utf-8", "surrogateescape") for x in dict.fromkeys(v)]


def typed_regex(p):
    """^ and $ of an expression also at the lines of a string inside JSON: after \\n or an opening quote, before \\n or
    a closing quote"""
    o, i, cls = [], 0, False
    while i < len(p):
        c = p[i]
        if c == "\\" and i + 1 < len(p):
            o.append({"b": BORDER, "s": SPACE}.get(p[i + 1], p[i : i + 2]) if not cls else p[i : i + 2])
            i += 2
            continue
        if cls:
            cls = c != "]" or p[i - 1] == "[" or p[i - 2 : i] == "[^"
        elif c == "[":
            cls = True
        elif c == "^":
            c = LINE
        elif c == "$":
            c = END
        o.append(c)
        i += 1
    return "".join(o)


BORDER = r"(?:\b|(?<=\\[nrt]))"  # the letter of an escape is no part of a word
SPACE = r"(?:\s|\\{1,3}[nrt])"
LINE, END = r"(?:^|(?<=[^\\]\\n)|(?<=\"))", r"(?:$|(?=\\{1,2}n|\\{0,3}\"))"
# sets of bytes that a wildcard or class in a piece stands for; chr(0xE100 + i) in a piece means one byte of CLS[i]
CLS = []
POSIX = {
    "alpha": "a-zA-Z",
    "digit": "0-9",
    "alnum": "a-zA-Z0-9",
    "upper": "A-Z",
    "lower": "a-z",
    "space": r"\s",
    "word": r"\w",
    "xdigit": "0-9a-fA-F",
    "blank": r" \t",
    "punct": r"!-/:-@\[-`{-~",
    "cntrl": r"\x00-\x1f\x7f",
    "print": " -~",
    "graph": "!-~",
}


def _class(node, dotall, icase):
    """The bytes that a single . or [..] can be"""
    op, av = node
    if op is C.ANY:
        b = set(range(256)) - (set() if dotall else {10})
    elif op is C.NOT_LITERAL:
        b = set(range(256)) - ({av, *bytes([av]).swapcase()} if icase else {av})
    else:
        b, neg = set(), False
        for o, v in av:
            if o is C.NEGATE:
                neg = True
            elif o is C.LITERAL:
                b.add(v)
            elif o is C.RANGE:
                b |= set(range(v[0], v[1] + 1))
            elif o is C.CATEGORY:
                w = {
                    C.CATEGORY_DIGIT: rb"\d",
                    C.CATEGORY_NOT_DIGIT: rb"\D",
                    C.CATEGORY_SPACE: rb"\s",
                    C.CATEGORY_NOT_SPACE: rb"\S",
                    C.CATEGORY_WORD: rb"\w",
                    C.CATEGORY_NOT_WORD: rb"\W",
                }[v]
                b |= {x for x in range(256) if re.match(w, bytes([x]))}
        if icase:
            b |= set(bytes(b).swapcase())  # before the complement
        if neg:
            b = set(range(256)) - b
    b = bytes(sorted(b - {0xFF, 0xFA}))  # the two bytes that separate events
    if len(b) == 1:
        return b.decode("latin-1")
    if b not in CLS:
        CLS.append(b)
    return chr(0xE100 + CLS.index(b))


def spell(x, ix=None, icase=False):
    """The byte strings that stand for x, which may start with B or end with Z and hold classes; (strings, all of them):
    with an index, those that occur in it"""
    x, whole = x, True
    if B in x[1:] or Z in x[:-1]:  # an anchor in the middle: keep the longest piece without it
        x, whole = max(re.split("[" + B + Z + "]", x), key=len), False
    if "\xff" in x or "\xfa" in x:
        return [], True  # in no event
    a = [b"\xff", b"\n"] if x[:1] == B else [b""]
    z = [b"\xff", b"\xfa", b"\n"] if x[-1:] == Z else [b""]
    m = x.strip(B + Z)
    if any(c >= "\ue100" for c in m):
        sets = [CLS[ord(c) - 0xE100] if c >= "\ue100" else c.encode("latin-1") for c in m]
        if icase:
            sets = [bytes(sorted(set(y + y.lower() + y.upper()))) for y in sets]
        o = ix.expand(sets, 20000, 512) if ix else None
        if o is not None:
            return [p + y + q for p in a for y in o for q in z], whole
        m = max(re.split("[\ue100-\uf8ff]", m), key=len)
        a = z = [b""]
        whole = False  # too many: only the longest part without classes
    return [p + m.encode("latin-1") + q for p in a for q in z], whole


def _lits(p, dotall, icase=False):
    """(clauses, exact): clauses that every match of the parsed expression p must satisfy, each a set of strings of
    which one must occur; exact: the set of all strings
    p can match, or None when there are too many"""
    clauses, run = [], {""}

    def flush():
        nonlocal run
        if run and min(map(len, run)) > 0:
            clauses.append(frozenset(run))
        run = {""}

    exact, only = {""}, True
    for op, av in p:
        sub, again = None, None
        if op is C.LITERAL:
            sub = {chr(av)}
        elif op is C.IN and all(o is C.LITERAL for o, _ in av) and len(av) <= 8:
            sub = {chr(v) for _, v in av}
        elif op in (C.IN, C.ANY, C.NOT_LITERAL):
            sub = {_class((op, av), dotall, icase)}
        elif op is C.SUBPATTERN:
            if not av[1] and not av[2]:  # (?i:..) and the like: nothing known
                c, sub = _lits(av[3], dotall, icase)
                clauses += c if sub is None else []
        elif op is C.BRANCH:
            parts = [_lits(b, dotall, icase) for b in av[1]]
            if all(e is not None for _, e in parts):
                sub = set().union(*(e for _, e in parts))
            elif all(c for c, _ in parts):  # one clause of every branch: the one whose shortest string is longest
                best = [max(c, key=lambda s: (min(map(_plain, s)), min(map(len, s)), -len(s))) for c, _ in parts]
                u = frozenset().union(*best)
                if len(u) <= MAX:
                    clauses.append(u)
        elif op in (C.MAX_REPEAT, C.MIN_REPEAT):
            lo, hi, q = av
            c, e = _lits(q, dotall, icase)
            if lo == hi and e is not None and len(e) ** lo <= MAX and lo <= 40:
                sub = {""}
                for _ in range(lo):
                    sub = {a + b for a in sub for b in e}
            elif lo >= 1:
                if e is not None:
                    sub = again = e  # x+ starts with x and ends with x
                else:
                    clauses += c
            elif hi == 1 and e is not None:
                sub = e | {""}
        elif op is C.AT:
            # (\A and \Z hold at fewer places than ^ and $, for which B and Z stand: the strings are only necessary)
            only = only and av not in (C.AT_BEGINNING_STRING, C.AT_END_STRING)
            if av in (C.AT_BEGINNING, C.AT_BEGINNING_STRING):
                sub = {B}
            elif av in (C.AT_END, C.AT_END_STRING):
                sub = {Z}
            else:
                exact = None
                continue  # a word border: says nothing about the string
        if sub is not None and len(sub) * len(run) <= MAX:
            run = {a + b for a in run for b in sub}
            exact = {a + b for a in exact for b in sub} if exact is not None and len(sub) * len(exact) <= MAX else None
        else:
            flush()
            exact = None
            if sub is not None and len(sub) <= MAX:
                run = set(sub)
        if again is not None:
            flush()
            exact = None
            run = set(again)
    flush()
    return clauses, exact if only else None


_plain = lambda x: len(re.sub("[\ue000-\uf8ff]", "", x))  # characters that are not classes or anchors


def _trim(x):
    """without large classes at the ends, which say little"""
    wide = lambda c: c >= "\ue100" and len(CLS[ord(c) - 0xE100]) > 16
    while x and wide(x[0]):
        x = x[1:]
    while x and wide(x[-1]):
        x = x[:-1]
    return x


def literals(pattern, ix=None, icase=False):
    """(clauses, plain, icase): strings a match must contain, as clauses (lists of alternatives), without those that say
    nothing; plain: the clause is the whole expression.
    With an index, . and classes inside a piece are replaced by the bytes that occur there"""
    p = sre.parse(pattern.encode("utf-8", "surrogateescape"))
    fl = p.state.flags
    c, e = _lits(p, bool(fl & re.S), icase or bool(fl & re.I))
    clauses = {x for x in c if min(map(_plain, x)) >= 1}
    whole = e is not None and len(c) == 1 and frozenset(e) in clauses and not fl & re.X
    c = {frozenset(_trim(y) for y in x) for x in clauses} if not whole else clauses
    c = {x for x in c if min(map(len, x)) >= 2}
    c = [x for x in c if not any(y is not x and all(any(b in a for b in x) for a in y) and y != x for y in c)]
    o = []  # implied by a longer one
    for x in c:
        r = [spell(y, ix, icase or bool(fl & re.I)) for y in x]
        v = sorted({z for y, _ in r for z in y})
        whole = whole and all(k for _, k in r)
        if len(v) > 4096 or any(len(z) < 2 for z in v):
            whole = False
            continue
        o.append(v)
    if e is not None and len(e) == 1 and len(min(e)) == 1 and _plain(min(e)) and not icase and not fl & (re.X | re.I):
        return [spell(min(e))[0]], True, False  # a single byte
    return o, whole and len(o) == 1, bool(fl & re.I)


def _one_of(op, av, dot, icase):
    """the bytes of a class, . or [^x], in order"""
    if op is C.ANY:
        return [c for c in range(256) if dot or c != 10]
    b, neg = 0, op is C.NOT_LITERAL
    for o, v in av if op is C.IN else [(C.LITERAL, av)]:
        if o is C.NEGATE:
            neg = True
        elif o is C.LITERAL:
            b |= 1 << v
        elif o is C.RANGE:
            b |= (2 << v[1]) - (1 << v[0])
        else:
            b |= CATS[v]
    if icase:
        b |= (b & UPPER) << 32 | b >> 32 & UPPER
    return [c for c in range(256) if (b >> c & 1) != neg]


def _choices(q, most=16, dot=None, icase=False):
    """the strings (tuples of bytes) that q stands for when they are few and it is made of nothing else; None.
    dot: classes too (\\w, ., [^x]: a group of one byte with what refers to it); true: . is also a line break"""
    v = [()]
    for op, av in q:
        if op is C.LITERAL:
            w = [(av,)]
        elif op is C.IN and all(o is C.LITERAL for o, _ in av):
            w = [(x,) for _, x in av]
        elif dot is not None and op in (C.IN, C.ANY, C.NOT_LITERAL):
            w = [(x,) for x in _one_of(op, av, dot, icase)]
        elif op is C.BRANCH:
            w = [_choices(x, most, dot, icase) for x in av[1]]
            w = None if None in w else [y for x in w for y in x]
        elif op is C.SUBPATTERN and not av[1] and not av[2]:
            w = _choices(av[3], most, dot, icase)
        else:
            return None
        if w is None or len(v) * len(w) > most:
            return None
        v = [x + y for x in v for y in w]
    return list(dict.fromkeys(v))


def _size(q):
    """places of the automaton of q, about"""
    n = 0
    for op, av in q:
        if op in (C.MAX_REPEAT, C.MIN_REPEAT, POSS):
            n += _size(av[2]) * max(1, av[0] if av[1] is C.MAXREPEAT else av[1])
        else:
            n += 1 + sum(_size(x) for x in _inner(op, av))
    return n


ONE_BYTE = 256  # choices of a group of one byte that is unrolled
ONE_BYTE_NEWEST = 64  # when only the newest events are asked for: with more, reading back from the newest is quicker
ONE_BYTE_PLACES = 2400  # at most, in all its alternatives


def _unroll(q, most=32, dot=False, wide=ONE_BYTE, icase=False):
    """('|")x\\1 as 'x'|"x": groups that are one of a few strings, with what refers to them. A group of one byte of a
    class ((\\w)\\1\\1 is aaa|bbb|..) may be one of `wide` bytes; dot: . is also a line break; icase: case is ignored"""
    refers = lambda q, k: any(op is C.GROUPREF and av == k or any(refers(x, k) for x in _inner(op, av)) for op, av in q)

    def put(q, k, v):
        o = []
        for op, av in q:
            if op is C.GROUPREF and av == k:
                o += [(C.LITERAL, x) for x in v]
            elif op is C.BRANCH:
                o.append((op, (av[0], [put(x, k, v) for x in av[1]])))
            elif op is C.SUBPATTERN:
                o.append((op, (*av[:3], put(av[3], k, v))))
            elif op in (C.MAX_REPEAT, C.MIN_REPEAT, POSS):
                o.append((op, (*av[:2], put(av[2], k, v))))
            elif op in (C.ASSERT, C.ASSERT_NOT):
                o.append((op, (av[0], put(av[1], k, v))))
            elif op is ATOMIC:
                o.append((op, put(av, k, v)))
            else:
                o.append((op, av))
        return o

    q = list(q)
    for i, (op, av) in enumerate(q):
        if op is C.SUBPATTERN and av[0] and not av[1] and not av[2] and refers(q[i + 1 :], av[0]):
            v = _choices(av[3], most)
            if not v and wide:  # one byte of a class, once in the expression
                v = _choices(av[3], wide, dot, icase)
                v = v if v and all(len(x) == 1 for x in v) and len(v) * _size(q) <= ONE_BYTE_PLACES else None
                if v:
                    return [
                        (
                            C.BRANCH,
                            (
                                None,
                                [
                                    _unroll(
                                        q[:i] + [(C.LITERAL, x[0])] + put(q[i + 1 :], av[0], x), most, dot, 0, icase
                                    )
                                    for x in v
                                ],
                            ),
                        )
                    ]
            if v:
                return [
                    (
                        C.BRANCH,
                        (
                            None,
                            [
                                _unroll(
                                    q[:i] + [(C.LITERAL, c) for c in x] + put(q[i + 1 :], av[0], x),
                                    most // len(v),
                                    dot,
                                    wide // len(v),
                                    icase,
                                )
                                for x in v
                            ],
                        ),
                    )
                ]
    return q


_inner = lambda op, av: (
    av[1]
    if op is C.BRANCH
    else [av[3]]
    if op is C.SUBPATTERN
    else [av[2]]
    if op in (C.MAX_REPEAT, C.MIN_REPEAT, POSS)
    else [av[1]]
    if op in (C.ASSERT, C.ASSERT_NOT)
    else [av]
    if op is ATOMIC
    else av[1:]
    if op is C.GROUPREF_EXISTS and av[2]
    else [av[1]]
    if op is C.GROUPREF_EXISTS
    else ()
)


def _atomic(q):
    """(?>q) is q: strings none of which starts with another one, in any case"""
    v = _choices(q)
    v = v and list(dict.fromkeys(bytes(x).lower() for x in v))
    return bool(v) and not any(a is not b and b.startswith(a) for a in v for b in v)


def _whole(q, icase, dot, bytes_of, out):
    """adds the expression with all that is not regular, for exact.hpp"""
    n2 = lambda x: x.to_bytes(2, "little")
    out.append(b"C" + n2(len(q)))
    if len(out) > 40000:
        raise ValueError
    for op, av in q:
        if op in ONE:
            out.append(b"S" + bytes_of(op, av, icase, dot).to_bytes(32, "little"))
        elif op is C.SUBPATTERN:
            if (av[1] | av[2]) & ~(re.I | re.S):
                raise ValueError
            out.append(b"(" + n2(av[0]) if av[0] else b"C" + n2(1))
            ic, d = (bool((x or av[1] & f) and not av[2] & f) for x, f in ((icase, re.I), (dot, re.S)))
            _whole(av[3], ic, d, bytes_of, out)
        elif op is C.BRANCH:
            out.append(b"|" + n2(len(av[1])))
            for x in av[1]:
                _whole(x, icase, dot, bytes_of, out)
        elif op in (C.MAX_REPEAT, C.MIN_REPEAT, POSS):
            if av[0] >= 65535 or 65535 <= av[1] != C.MAXREPEAT:
                raise ValueError
            out.append(b"*" if op is POSS else b"")
            out.append((b"r" if op is C.MIN_REPEAT else b"R") + n2(av[0]) + n2(min(av[1], 65535)))
            _whole(av[2], icase, dot, bytes_of, out)
        elif op is ATOMIC:
            out.append(b"*")
            _whole(av, icase, dot, bytes_of, out)
        elif op is C.GROUPREF:
            out.append(b"\\" + n2(av) + n2(icase))
        elif op is C.GROUPREF_EXISTS:
            out.append(b":" + n2(av[0]))
            _whole(av[1], icase, dot, bytes_of, out)
            _whole(av[2] or (), icase, dot, bytes_of, out)
        elif op is C.AT and av in ATS:
            out.append(b"A" + ATS[av])
        elif op in (C.ASSERT, C.ASSERT_NOT):
            out.append((b"!" if av[0] > 0 else b"N") if op is C.ASSERT_NOT else b">" if av[0] > 0 else b"<")
            _whole(av[1], icase, dot, bytes_of, out)
        else:
            raise ValueError


def program(p, icase, wide=ONE_BYTE):
    """The parsed expression for rx.hpp, which finds matches without PCRE2; b"" when it has something that Python and
    PCRE2 read differently. wide: a group of one byte is unrolled when its class has at most so many bytes.
    Where something is not regular (a back reference, an atomic group) the program lets more through and says so with
    "?": then the whole expression follows, for exact.hpp, which decides on the events that are left"""
    if re.search(rb"(?<!\\)(?:\\\\)*\\v|\{\s*,|\{[\d,]* [\d, ]*\}|\[:(?s:.)*:\]", p):
        return b""  # ([:=] is a set of two bytes, only [:..:] may be a class)
    t = sre.parse(p)
    fl = t.state.flags
    if fl & ~(re.I | re.S | re.M):
        return b""
    n2 = lambda x: x.to_bytes(2, "little")
    out = []
    groups = {}

    def put(b):
        out.append(b"S" + b.to_bytes(32, "little"))

    def bytes_of(op, av, icase, dot):  # as the bits of a number
        if op is C.LITERAL and not icase:
            return 1 << av
        if op is C.ANY:
            return ALL if dot else ALL ^ 1 << 10
        b, neg = 0, op is C.NOT_LITERAL
        for o, v in av if op is C.IN else [(C.LITERAL, av)]:
            if o is C.NEGATE:
                neg = True
            elif o is C.LITERAL:
                b |= 1 << v
            elif o is C.RANGE:
                b |= (2 << v[1]) - (1 << v[0])
            else:
                b |= CATS[v]
        if icase:
            b |= (b & UPPER) << 32 | b >> 32 & UPPER
        return ALL ^ b if neg else b

    def more(q):  # does the program of q let more through than q?
        return any(
            op in (C.GROUPREF, C.GROUPREF_EXISTS)
            or op is ATOMIC
            and not _atomic(av)
            or op is POSS
            and not (len(av[2]) == 1 and av[2][0][0] in ONE)
            or op in (C.MAX_REPEAT, C.MIN_REPEAT, POSS)
            and (av[0] > 1000 or 1000 < av[1] != C.MAXREPEAT)
            or any(more(x) for x in _inner(op, av))
            for op, av in q
        )

    def seq(q, icase, dot, loose=False):  # loose: without conditions on the text around it
        q = list(q)
        out.append(b"C" + n2(len(q)))
        if len(out) > 20000:
            raise ValueError
        for op, av in q:
            if op in ONE:
                put(bytes_of(op, av, icase, dot))
            elif op is C.SUBPATTERN:
                if (av[1] | av[2]) & ~(re.I | re.S):
                    raise ValueError
                k = (
                    av[3],
                    bool((icase or av[1] & re.I) and not av[2] & re.I),
                    bool((dot or av[1] & re.S) and not av[2] & re.S),
                )
                seq(*k, loose)
                groups[av[0]] = k
            elif op is C.BRANCH:
                out.append(b"|" + n2(len(av[1])))
                for x in av[1]:
                    seq(x, icase, dot, loose)
            elif loose and op in (C.AT, C.ASSERT, C.ASSERT_NOT):
                out.append(b"C" + n2(0))
            elif op is ATOMIC and (loose or _atomic(av)):
                seq(av, icase, dot, loose)
            elif op is ATOMIC:
                out.append(b"C" + n2(2))
                seq(av, icase, dot, loose)
                out.append(b"?")
            elif op is C.GROUPREF:  # a string that the group can match
                out.append(b"C" + n2(2))
                k = groups.get(av)
                out.append(b"?")
                if k:
                    seq(k[0], k[1] or icase, k[2], True)
                else:
                    out.append(b"R" + n2(0) + n2(65535))
                    put(ALL)
            elif op is C.GROUPREF_EXISTS:
                out.extend([b"C" + n2(2), b"?", b"|" + n2(2)])
                seq(av[1], icase, dot, loose)
                seq(av[2] or (), icase, dot, loose)
            elif op in (C.ASSERT, C.ASSERT_NOT) and more(av[1]) and (op is C.ASSERT_NOT or av[0] < 0):
                out.append(b"?")
            elif op in (C.MAX_REPEAT, C.MIN_REPEAT):
                big = av[0] > 1000 or 1000 < av[1] != C.MAXREPEAT
                out.extend([b"C" + n2(2), b"?"] if big else [])
                out.append(b"R" + n2(min(av[0], 1000)) + n2(65535 if big or av[1] is C.MAXREPEAT else av[1]))
                seq(av[2], icase, dot, loose)
            elif op is C.AT and av in ATS:
                out.append(b"A" + ATS[av])
            elif op is C.ASSERT:
                out.append(b">" if av[0] > 0 else b"<")
                seq(av[1], icase, dot)
            elif op is C.ASSERT_NOT and len(av[1]) == 1 and av[1][0][0] in ONE:  # another byte, or the end
                out.append(b"|" + n2(2) + (b">" if av[0] > 0 else b"<"))
                put(ALL ^ bytes_of(*av[1][0], icase, dot))
                out.append(b"AZ" if av[0] > 0 else b"AA")
            elif op is C.ASSERT_NOT:
                out.append(b"!" if av[0] > 0 else b"N")
                seq(av[1], icase, dot)
            elif (
                op is POSS
                and not loose
                and av[1] is C.MAXREPEAT
                and len(av[2]) == 1
                and av[2][0][0] in ONE
                and av[0] <= 1000
            ):  # all of them: then another byte, or the end
                b = bytes_of(*av[2][0], icase, dot)
                out.append(b"C" + n2(2) + b"R" + n2(av[0]) + n2(65535))
                put(b)
                out.append(b"|" + n2(2) + b">")
                put(ALL ^ b)
                out.append(b"AZ")
            elif (
                op is POSS and not loose and av[1] <= 1000 and len(av[2]) == 1 and av[2][0][0] in ONE
            ):  # the most, or fewer and then another byte
                b = bytes_of(*av[2][0], icase, dot)
                m, n = av[:2]
                out.append((b"|" + n2(2) if m < n else b"") + b"R" + n2(n) * 2)
                put(b)
                if m < n:
                    out.append(b"C" + n2(2) + b"R" + n2(m) + n2(n - 1))
                    put(b)
                    out.append(b"|" + n2(2) + b">")
                    put(ALL ^ b)
                    out.append(b"AZ")
            elif op is POSS:
                big = av[0] > 1000 or av[1] > 1000
                out.extend([b"C" + n2(2), b"?", b"R" + n2(min(av[0], 1000)) + n2(65535 if big else av[1])])
                seq(av[2], icase, dot, loose)
            else:
                raise ValueError

    try:
        seq(
            _unroll(t, dot=bool(fl & re.S), wide=wide, icase=icase or bool(fl & re.I)),
            icase or bool(fl & re.I),
            bool(fl & re.S),
        )
    except (ValueError, OverflowError):
        return b""
    if b"?" in out:
        parts = len(out)
        try:
            _whole(t, icase or bool(fl & re.I), bool(fl & re.S), bytes_of, out)
        except (ValueError, OverflowError):  # PCRE2 decides
            del out[parts:]
    return b"".join(out)


NEVER = b"\xff\xfe\xff"
_can = lambda x: (
    b"\xff" not in x and b"\xfa" not in x
)  # these two bytes separate the events and are in none; in the index they stand for the start or end of one
ONE = (C.LITERAL, C.IN, C.ANY, C.NOT_LITERAL)
POSS = getattr(C, "POSSESSIVE_REPEAT", None)
ATOMIC = getattr(C, "ATOMIC_GROUP", None)
ALL = (1 << 256) - 1
UPPER = (1 << 91) - (1 << 65)
ATS = {C.AT_BEGINNING: b"^", C.AT_BEGINNING_STRING: b"A", C.AT_END: b"$", C.AT_BOUNDARY: b"b", C.AT_NON_BOUNDARY: b"B"}
CATS = {
    k: sum(1 << c for c in range(256) if re.match(w, bytes([c])))
    for k, w in (
        (C.CATEGORY_DIGIT, rb"\d"),
        (C.CATEGORY_NOT_DIGIT, rb"\D"),
        (C.CATEGORY_SPACE, rb"\s"),
        (C.CATEGORY_NOT_SPACE, rb"\S"),
        (C.CATEGORY_WORD, rb"\w"),
        (C.CATEGORY_NOT_WORD, rb"\W"),
    )
}
