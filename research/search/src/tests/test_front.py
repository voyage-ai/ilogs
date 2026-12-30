"""What py.cpp does for search.py in C++ against the Python it stands for: expressions and strings as typed (front.hpp), bytes to str, metadata, search() with snippets, many(): test_front.py INDEX QUERIES [n]"""

import json, os, random, re, sys, warnings

import common

warnings.simplefilter("ignore")
from search import Search, SCORES, _where, forms, program, read_as, readable, typed_regex

S = Search(sys.argv[1])
ix = S.ix
r = random.Random(int(os.environ.get("SEED", 1)))
n = int(sys.argv[3]) if len(sys.argv) > 3 else 300
N = ix.ndocs()
import ilogs_search

Q = json.load(open(sys.argv[2]))
docs = common.events(ix)
# expressions: those of agents, and random ones, many of them wrong
P = [
    "a",
    "b",
    "[:=]",
    "[: ]",
    "[[:digit:]]",
    ":]",
    "\\\\",
    "v",
    "\\v",
    "x.y",
    "[a-z]",
    "[^a]",
    '[^"\\\\]',
    "\\w",
    "\\W",
    "\\d+",
    "\\s*",
    "\\S",
    "\\b",
    "\\B",
    "^",
    "$",
    ".*",
    ".+?",
    "(",
    ")",
    "(?:",
    "|",
    "|",
    "{",
    "}",
    "{2}",
    "{1,3}",
    "{,2}",
    "{ 1}",
    "{3,}",
    "*",
    "+",
    "?",
    "*+",
    "\\(",
    "\\|",
    "\\)",
    "\\{",
    "[",
    "]",
    "[]a]",
    "[a-]",
    "[\\d-z]",
    "[\\s\\w]",
    "\\\\",
    "\\",
    "\\x41",
    "\\n",
    "\\t",
    "\\v",
    "-",
    ",",
    " ",
    '"',
    "ab",
    "ac",
    "(?=",
    "(?!",
    "(?<=",
    "(?i)",
    "(?P<x>",
    "\\1",
    "\\Z",
    "\\A",
    "[[:alpha:]]",
    "\u00e9",
    "[A-Za-z_.]",
    "[&|~-]",
    "a{1001}",
    "\\e",
    "[z-a]",
    "/",
    ".",
]


def old(p, ty, ic):
    try:
        q = readable(p)
        q = typed_regex(q) if ty else q
        return q.encode("utf-8", "surrogateescape"), program(q.encode("utf-8", "surrogateescape"), ic)
    except (re.error, OverflowError, RecursionError):
        return None


own = tot = 0
for p in [x["q"] for x in Q] + ["".join(r.choice(P) for _ in range(r.randrange(1, 9))) for _ in range(200 * n)]:
    ty, ic = r.random() < 0.6, r.random() < 0.4
    a = ilogs_search.front(p, ty, ic)
    tot += 1
    if a is not None:
        own += 1
        assert a == old(p, ty, ic), ("expression", p, ty, ic, a, old(p, ty, ic))
# options in the middle, and what else only PCRE2 reads: the expression made of it matches what PCRE2 finds with the first
A = [
    "a",
    "b",
    "B",
    "c",
    "D",
    ".",
    "$",
    "^",
    "|",
    "|",
    "(",
    "(",
    ")",
    ")",
    "(?:",
    "(?=",
    "(?!",
    "*",
    "+",
    "?",
    "[^a]",
    "[b-d]",
]
A += [
    "(?i)",
    "(?-i)",
    "(?-m)",
    "(?s-m)",
    "(?m-s)",
    "(?)",
    "(?^)",
    "(?^i)",
    "(?-i:",
    "(?^s:",
    "(?#x)",
    "\\n",
    "\\)",
    "[(]",
    "\\z",
]
A += ["(?<=a|^)", "(?<=", "(?<!", "(?<!b|cd)", "(?<n>", "\\k<n>", "\\h", "[\\h]", "\\N", "\\Qa|(\\E", "(?|", "{2}"]
T = [
    "",
    "a",
    "b",
    "A",
    "aB",
    "ab",
    "Ab",
    "abc",
    "aBcD",
    "c",
    "C",
    "a\nb",
    "a\n",
    "\n",
    "b\na",
    "A\nB\n",
    "a|(",
    "ad",
    "bd",
    "cd",
    "CD",
    "Bd",
]
T += [a + b + c for a in "aA\n" for b in "bB\n |" for c in "cdD\n"]
known = [
    "a|(?-i)b|c",
    "(a(?-i)b|c)d",
    "a(?-m)$",
    "(?i)a(?-i)b",
    "(?i)a|(?-i)b|c",
    "((?i)a|b)c",
    "(a(?i)b|c)D",
    "(?i)(a(?-i)b|c)D",
    "a(?-m)$|(?m)^b",
]
known += [
    r"(?<=^|\s)a",
    r"(?<=\W|\A)b",
    "(?<!a|bc)[bd]",
    "(?<!^|a)b",
    "(?i)(?<=a|(?-i)bc|^)[bcd]",
    "(?-i)a",
    "(?)a",
    "(?^)a$",
    "(?s-m)a.b$",
    "(?-s)a.b",
    "(?i)a(?s)b.c(?-i)d",
    "(?<n>a)\\k<n>?",
    "(?|(a)|(b))\\1?",
    "a\\z",
    "\\Qa|(\\E",
]
PCRE = ilogs_search.audit.Expression
options = 0
for p in known + ["".join(r.choice(A) for _ in range(r.randrange(1, 9))) for _ in range(100 * n)]:
    for ic in (False, True):
        try:
            want = [x is not None for x in PCRE(p, ic).lines(T, 9)]
        except RuntimeError:  # PCRE2 refuses it
            assert p not in known, p
            continue
        q, how = read_as(p)
        assert how == "regex", ("not read as an expression", p, q, how)
        assert [x is not None for x in PCRE(q, ic).lines(T, 9)] == want, ("options", p, q, ic)
        options += q != p
        try:
            x = re.compile(q, re.M | re.I * ic)
        except re.error:
            assert p not in known or "(?|" in p, ("not for the automata", p, q)
assert [read_as(p) for p in known[:3]] == [
    ("a|(?-i:b)|(?-i:c)", "regex"),
    ("(a(?-i:b)|(?-i:c))d", "regex"),
    ("a(?-m:$)", "regex"),
]
# as before: what no engine reads is read as grep does, or is text; the answer says which
for p, q in (
    ("a\\|b", ("a\\|b", "regex")),
    ("foo(bar", (r"foo\(bar", "grep")),
    ("a(b[c", (r"a\(b\[c", "text")),
    ("f(x|", (r"f\(x\|", "grep")),
):
    assert read_as(p) == q, (p, read_as(p))
assert read_as("(*UTF)a")[1] != "regex" and read_as(r"\N{DASHES}")[1] != "regex"
assert "grep" in S.raw(regex="foo(bar")["regex_as_grep"] and "grep" in S.search(regex="foo(bar")["regex_as_grep"]
assert S.many([dict(regex="foo(bar")])[0]["regex_as_grep"] and "regex_as_text" not in S.raw(regex="foo(bar")
for p in known + [
    "(?-i)the",
    "(?i)THE(?-i) [a-z]+$",
    "(?<w>[a-z]+) \\k<w>",
    "err(?i)OR|(?-i)fail",
    "(?|(x)|(y))\\1",
    "(?-s)a.b(?-m)$",
]:
    a = S.raw(regex=p, count=True, limit=N)
    assert not {"regex_as_text", "regex_as_grep"} & set(a), p
    want = [i for i, x in enumerate(PCRE(p, False).lines(docs, 9)) if x is not None][::-1]
    assert list(map(int, a["top"])) == want and a["events"] == len(want), ("search", p, a["events"], len(want))
real = sum(ilogs_search.front(x["q"], True, x["ic"]) is not None for x in Q if x["cls"] == "regex") / max(
    1, sum(x["cls"] == "regex" for x in Q)
)
for p in [x["q"] for x in Q] + [
    "".join(
        r.choice(["a", '"', "\\", "\n", "\x7f", "\x01", "\t", "/", "\u00e9", "\b", "\f", "\r"])
        for _ in range(r.randrange(0, 6))
    )
    for _ in range(3000)
]:
    a = ilogs_search.forms(p)
    assert a is None or a == forms(p), ("forms", p)
# bytes
U = [
    b"a" * 70,
    b"abc",
    "\u00e9".encode(),
    "\u20ac".encode(),
    "\U0001f600".encode(),
    "\u4e2d\u6587".encode() * 30,
    b"\xff",
    b"\xc3",
    b"\x80",
    b"\xe2\x82",
    b"\xed\xa0\x80",
    b"\xf4\x90\x80\x80",
    b"\xc0\xaf",
    b"x" * 63,
    "\u00ff".encode(),
    "\uffff".encode(),
    b"\xf0\x9f",
]
for i in range(20 * n):
    b = b"".join(r.choice(U if i % 2 else U[:6] + U[13:16]) for _ in range(r.randrange(0, 12)))
    s = ilogs_search.to_str(b)
    t = b.decode("utf-8", "replace")
    assert (
        s == t
        and hash(s) == hash(t)
        and s.encode("utf-8", "surrogatepass") == t.encode("utf-8", "surrogatepass")
        and sys.getsizeof(s) <= sys.getsizeof(t) + 8
    ), ("bytes", b)
for i in range(3 * n):
    m = {
        "path": "x",
        "linenum": r.randrange(9),
        "metadata": {
            k: r.choice([1, 0, -5, "a", "", "b c", 'q"', "\u00e9", 1.5, None, [1], 10**25, 123456789012])
            for k in r.sample(["source", "session", "line", "k", "id"], r.randrange(0, 5))
        },
    }
    s = json.dumps(m, ensure_ascii=r.random() < 0.5, separators=r.choice([(",", ":"), (", ", ": ")])).encode()
    a = ilogs_search.meta(s)
    if a is not None:
        assert {k.decode(): int(v) if z else v.decode() for k, v, z in a} == m["metadata"], ("metadata", s)


# search() against its parts, the C++ way against _raw(), and the place of the match
def ref(d, sc=None, rank=""):
    h = {"id": d, **json.loads(ix.meta_line(d))["metadata"], "text": ix.doc_text(d).decode("utf-8", "replace")}
    if sc is not None:
        h["score"] = sc
    return h


def lit(a, b):
    while True:
        d = r.choice(docs)
        if len(d) > b:
            p = r.randrange(len(d) - b)
            return d[p : p + r.randrange(a, b)]


BIG = 1 << 40
asked = []
places = 0
fast = 0
cols = (
    set(json.load(open(sys.argv[1] + "/cols.json")).get("fields", {}))
    if os.path.exists(sys.argv[1] + "/cols.json")
    else set()
)
for i in range(n):
    kw = {}
    x = r.random()
    q = lit(2, 12)
    if r.random() < 0.5:
        q = q.decode("utf-8", "replace").replace("\ufffd", "e")
    if x < 0.5:
        kw["text"] = q if r.random() < 0.7 else [q, lit(1, 4)]
    elif x < 0.75:
        kw["regex"] = (
            r.choice(
                [
                    lambda: x_["q"],
                    lambda: (
                        re.escape(bytes(c for c in lit(2, 8) if c < 128).decode())
                        + r.choice(["", ".*", r"\w+", "[a-z]", ".{0,5}"])
                    ),
                    lambda: r.choice(
                        [r"\d+", r"\berror\b", "[A-Z]{3,}", "(foo|bar|the) \\w", r"a.*z", r"^\{", r"\}$", r"(?i)Error"]
                    ),
                ]
            )()
            if (x_ := r.choice([y for y in Q if y["cls"] == "regex"]))
            else ""
        )
    elif x < 0.85:
        kw["any"] = [lit(2, 6), lit(3, 8)]
    elif x < 0.92:
        kw["fuzzy"] = lit(12, 16)
    if r.random() < 0.3:
        kw["where"] = r.choice(
            [
                ["tool", "Eq", "Bash"],
                ["Not", ["role", "Eq", "assistant"]],
                ["bytes", "Gt", 200],
                ["And", [["tool", "In", ["Bash", "Read"]], ["bytes", "Lt", 9000]]],
            ]
        )
    if r.random() < 0.2:
        kw["none"] = [lit(2, 5)]
    if r.random() < 0.3 and "fuzzy" not in kw:
        kw["ignore_case"] = True
    if r.random() < 0.2:
        kw["count"] = True
    if r.random() < 0.1 and "regex" not in kw:
        kw["rank"] = "time"
    kw["limit"] = r.choice([1, 3, 10, 40])
    kw["typed"] = r.random() < 0.6
    back = lambda: S._raw(
        kw.get("text", ()),
        kw.get("any", ()),
        kw.get("none", ()),
        kw.get("regex"),
        kw.get("where"),
        kw["limit"],
        kw.get("count", False),
        "",
        1,
        kw.get("ignore_case", False),
        4,
        kw.get("rank", ""),
        kw.get("fuzzy", ""),
        1,
        kw["typed"],
    )
    try:
        w, find = back()
    except (RuntimeError, re.error, OverflowError):
        try:
            S.raw(**kw)
            assert 0, ("no error", kw)
        except (RuntimeError, re.error, OverflowError):
            continue
    a = S.raw(**kw)
    assert all(
        list(a[k]) == list(w[k]) if k in ("top", "scores") else a[k] == w[k]
        for k in ("events", "top", "scores")
        if k != "events" or kw.get("count")
    ), ("raw", kw, a, w)
    asked.append(kw)
    c = S.search(**kw)
    sc = w["scores"] or [None] * len(w["top"])
    want = [ref(d, y) for d, y in zip(w["top"], sc)]
    assert c["hits"] == want and [list(h) for h in c["hits"]] == [list(h) for h in want], ("hits", kw)
    f = S.ix.hits(w["top"], w["scores"], width=BIG, **find)
    g = S.search(snippet=BIG, **kw)["hits"]
    assert [dict(h) for h in f] == [dict(h) for h in g], ("snippets", kw)
    for h in g:
        t = h["text"]
        assert h["snippet"] == t and ix.doc_text(h["id"]).decode("utf-8", "replace") == t
        ic = kw.get("ignore_case")
        lo = (lambda z: z.lower()) if ic else (lambda z: z)
        if "text" in kw or "any" in kw:
            v = [
                z if isinstance(z, bytes) else z.encode()
                for z in (
                    ([kw["text"]] if isinstance(kw["text"], (str, bytes)) else kw["text"][:1])
                    if "text" in kw
                    else kw["any"]
                )
            ]
            v = [z for y in v for z in (forms(y) if kw["typed"] else [y])]
            if not all(z.isascii() for z in v) or not t.isascii():
                continue
            at = min(p for p in (lo(t).find(lo(z.decode())) for z in v) if p >= 0)
            assert h["match"][0] == at and lo(t[slice(*h["match"])]) in [lo(z.decode()) for z in v], (
                "place",
                kw,
                h["match"],
                at,
            )
            places += 1
        elif "regex" in kw and t.isascii() and find["regex"]:
            try:
                R = re.compile(find["regex"].decode(), (re.I if ic else 0) | re.M | re.A)
            except re.error:  # only PCRE2 reads it, as \K
                continue
            if h["match"] is None:
                assert R.search(""), ("no place", kw)
                continue
            y, z = h["match"]
            assert R.search(t), ("no match", kw)
            # parts that do not decide are not shown: of a whole line only what it has to hold
            core = R.pattern
            for line in ("^.*", ".*$"):
                core = core.replace(typed_regex(line), "").replace(line, "")
            assert y <= z <= len(t) and (
                find["prog"] == b""
                or any(k in R.pattern for k in ("(?=", "(?!", "(?<", "$", "\\b", "\\B"))
                and R.match(t, y)
                or R.search(t[:z])
                and not (z and R.search(t[: z - 1]))
                and R.fullmatch(t, y, z)
                or core != R.pattern
                and re.compile(core, R.flags).fullmatch(t, y, z)
            ), ("place", R.pattern, y, z)
            places += 1
        elif "fuzzy" in kw:
            y, z = h["match"]
            assert t.isascii() is False or abs((z - y) - len(kw["fuzzy"])) <= 1, ("place", kw, h["match"])
            places += 1
    for h, u in zip(S.search(snippet=60, **kw)["hits"], g):
        assert (
            h["snippet"] in u["text"]
            and len(h["snippet"]) <= 66
            and (h["match"] is None) == (u["match"] is None)
            and (
                h["match"] is None
                or h["snippet"][slice(*h["match"])] == u["text"][slice(*u["match"])][: h["match"][1] - h["match"][0]]
                and len(h["snippet"][slice(*h["match"])].encode()) >= min(50, u["match"][1] - u["match"][0])  # bytes
            )
        ), ("cut", kw, h["match"], u["match"])
m = S.many(asked, threads=4)
w = [S.search(**x) for x in asked]
assert [x["hits"] for x in m] == [x["hits"] for x in w]
m = S.many(asked, threads=4, raw=True)
w = [S.raw(**x) for x in asked]
assert [list(x["top"]) for x in m] == [list(x["top"]) for x in w] and all(
    x["events"] == y["events"] for x, y, z in zip(m, w, asked) if z.get("count")
)
print(
    "ok",
    len(asked),
    "searches;",
    places,
    "places of matches; expressions made ready in C++:",
    own,
    "of",
    tot,
    "; of those that agents typed: %.1f%%" % (100 * real),
)
