"""Expressions that are not regular (back references, atomic groups, possessive repeats) against Python's re on all
events of a small index: test_backref.py INDEX [n]. Groups of one byte of a class are unrolled (rxparse._unroll), the
others are decided by PCRE2 or exact.hpp (see pcre.hpp), which must know all of these small events; ILOGS_RX_EXACT=0:
PCRE2 alone, which may give up, 2: exact.hpp alone. SEED, DELETE=1 (some events deleted first)"""

import collections, os, random, re, signal, sys

import common
from search import Search, readable

S = Search(sys.argv[1])
ix = S.ix
docs = common.events(ix)
r = random.Random(int(os.environ.get("SEED", 7)))
gone = set()
if os.environ.get("DELETE"):
    gone = set(r.sample(range(len(docs)), len(docs) // 50))
    ix = S.ix = S.ix.without(sorted(gone))  # (not S.delete, which writes them down next to the index)
esc = lambda b: re.escape(b.decode("latin-1"))
WORD = re.compile(rb"\w+")
BYTES = [["tool", "Eq", "Bash"], ["bytes", "Gt", 300]]


def late(*a):
    raise TimeoutError


signal.signal(signal.SIGALRM, late)


def expect(R, ds):
    signal.alarm(20)
    try:
        return [i for i, d in enumerate(ds) if i not in gone and R.search(d)]
    finally:
        signal.alarm(0)


def place():  # a word of an event, with what stands before and after it
    while True:
        d = r.choice(docs)
        w = list(WORD.finditer(d[:20000]))
        if len(w) > 3:
            m = r.choice(w)
            if all(c < 128 for c in d[max(0, m.start() - 6) : m.end() + 6]):
                return d, m


ONE = [r"\w", r"\d", ".", "[a-z]", "[A-F0-9]", r"[^\w\s]", "[=-]", r"\S", r"[^a-z\"]", "[ab]", r"[\\/]", "[a-f]"]
GROUP = [
    r"\w+",
    "[a-z]+",
    r"\d+",
    r"[A-Za-z_]\w*",
    r"\w{2,}",
    r"[a-z]{3}",
    r"\S+?",
    ".{2,4}",
    r"[a-z]+\d*",
    "[A-Z][a-z]+",
]
SEP = [
    " ",
    "=",
    "_",
    ": ",
    r"\s+",
    ",",
    "/",
    r"\.",
    "-",
    '":"',
    r"\W{1,3}",
    ".{0,3}",
    r"[^\n]{0,20}",
    " = ",
    r"\\n",
    "",
]


def one_byte():  # a group of one byte and what refers to it
    g = r.choice(ONE)
    x = r.random()
    if x < 0.3:
        return "(%s)" % g + r"\1" * r.randrange(1, 5)
    if x < 0.5:
        return "(%s)" % g + r"\1{%d}" % r.randrange(1, 9)
    if x < 0.65:
        return "(%s)%s" % (g, r.choice(SEP)) + r"\1"
    if x < 0.8:
        d, m = place()
        return esc(m.group()[:5]) + "(%s)" % g + r.choice(["", ".", r"\w*", ".*"]) + r"\1"
    if x < 0.9:
        return "(%s)(%s)" % (g, r.choice(ONE)) + r.choice([r"\2\1", r"\1\2", r"\2\2\1"])
    return r"(?P<a>%s)\w(?P=a)" % g + r.choice(["", r"\b", "$"])


def words():  # a longer group
    g, s = r.choice(GROUP), r.choice(SEP)
    x = r.random()
    b = r.choice(["", "", r"\b", r"\W", "[a-z(]"])
    if x < 0.3:
        return b + "(%s)%s" % (g, s) + r"\1" + r.choice(["", "", r"\b", r"\W", "$"])
    if x < 0.4:  # with lookarounds, which the automaton of the stretches does not take
        look = r.choice([r"(?<=\W)", r"(?<![a-z])", r"(?=\w{3})", r"(?<=[,:] )", r"(?!\d)"])
        return look + "(%s)%s" % (g, s) + r"\1" + r.choice(["", r"(?!\w)", r"(?=\W\w)", r"(?![a-z\"])"])
    if x < 0.55:
        d, m = place()  # a real word twice, so that there are matches
        w = esc(m.group()[:12])
        return "(%s|%s)%s" % (w, r.choice(GROUP), s) + r"\1"
    if x < 0.7:
        return r"<(\w+)[^<>]{0,9}>[^<]*</\1>" if r.random() < 0.3 else r"(['\"`])(%s)\1%s\1?\2" % (g, s)
    if x < 0.8:
        return "(%s)%s(%s)%s" % (g, s, r.choice(GROUP), r.choice(SEP)) + r.choice([r"\1", r"\2", r"\2\1", r"\1.\2"])
    if x < 0.9:
        d, m = place()
        return esc(d[max(0, m.start() - 4) : m.start()]) + "(%s)" % g + r.choice([".*", ".{0,30}", r"\W+"]) + r"\1"
    return "(%s)%s" % (g, s) + r"(?:\1%s){1,3}" % s


def other():  # atomic groups and possessive repeats
    d, m = place()
    w = esc(m.group()[:8])
    return r.choice(
        [
            lambda: r"(?>\w+)" + r.choice(SEP) + r"\d",
            lambda: r"\w++" + esc(d[m.end() : m.end() + 2]),
            lambda: r"(?>%s|\w{2})\w" % w,
            lambda: r"[a-z]*+[^a-z\s]" + w,
            lambda: w + r"(?>\W+|\d+)\w++$",
            lambda: r"(?>[a-z]+)=(\w+),\1",
        ]
    )()


plans = collections.Counter()
ok = bad = skip = 0
for n in range(int(sys.argv[2]) if len(sys.argv) > 2 else 200):
    p = r.choice([one_byte, one_byte, words, words, words, other])()
    ic = r.random() < 0.25
    kw = {}
    y = r.random()
    if y < 0.15:
        kw["where"] = r.choice(BYTES)
    elif y < 0.22:
        kw["text"] = [re.sub(r"\\(.)", r"\1", esc(place()[1].group()[:4]))]
    try:
        R = re.compile(readable(p).encode(), re.M | (re.I if ic else 0))
        k = r.choice([1, 5, 10, 40])
        a = S.raw(regex=p, ignore_case=ic, limit=k, count=True, threads=r.choice([1, 4]), **kw)
        b = S.raw(regex=p, ignore_case=ic, limit=k, threads=r.choice([1, 4]), **kw)
        m = expect(R, docs)
    except (re.error, RuntimeError, TimeoutError, ValueError) as e:
        skip += 1
        continue
    if kw:
        rest = set(S.raw(limit=len(docs), ignore_case=ic, **kw)["top"])
        m = [i for i in m if i in rest]
    plans[a["plan"].split(";")[-1]] += 1
    plans[b["plan"].split(";")[-1]] += 1
    if a["regex_gave_up"] or b["regex_gave_up"]:
        skip += 1
        bad += os.environ.get("ILOGS_RX_EXACT") != "0"
        print("gave up", a["regex_gave_up"], b["regex_gave_up"], repr(p[:200]))
        continue
    if a["events"] == len(m) and list(a["top"]) == m[::-1][:k] == list(b["top"]):
        ok += 1
    else:
        bad += 1
        tops = list(a["top"])[:3], list(b["top"])[:3], m[::-1][:3]
        print("DIFFERENT", a["events"], len(m), *tops, a["plan"], b["plan"], repr(p[:200]), ic, kw)
print(plans.most_common(12))
print("ok" if not bad else "FAILED", ok, "different", bad, "skipped", skip)
sys.exit(bad > 0)
