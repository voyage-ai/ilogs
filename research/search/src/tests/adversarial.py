"""Hard queries made from the statistics of an index (events per string, shares of the field values), never from printed text: common strings with filters that hardly any event passes, strings that never or
always occur together, old days, many results, 50 alternatives, expressions with gaps or only classes, short strings with typos, many common words, large groups, and combinations of these.
    python tests/adversarial.py check INDEX        small index: every case against brute force. SEED, DELETE=1 (events deleted, the newest too), ILOGS_* switches as in test_query.py
    python tests/adversarial.py time INDEX OUT     full index: minimum and median of 5 runs on 1 and 16 threads, plans, answers as hashes
    python tests/adversarial.py routes INDEX OUT   full index: the same answers through other routes (ROUTES below), compared with those in OUT of `time`; one load of the index for all of them
                                                   CASES=ID,ID..: only these; SKIP="family;family": not those; LIMIT: seconds for one case
    python tests/adversarial.py trace INDEX OUT ID,ID..   ILOGS_TRACE of these cases (TH: only with so many threads)
Output: numbers, lengths and plans only. Every group of runs is a forked process: a case over LIMIT seconds is stopped alone, and switches that are read once can differ. The strings stay in a private file
next to the index for as long as the runs last (OUT.json names cases by number only)"""

import collections, hashlib, json, math, os, pickle, random, re, select, signal, sys, threading, time

H = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [H + "/..", H + "/../ilogs_search/builders"]
from search import Search, SCORES, readable, typed_regex

T = time.perf_counter
SEED = int(os.environ.get("SEED", 1))
LIMIT = float(os.environ.get("LIMIT", 60))
SH = (
    ("huge", 0.2, 1.01),
    ("big", 0.02, 0.2),
    ("mid", 0.002, 0.02),
    ("small", 2e-5, 0.002),
)  # classes of strings by their share of the events


class Cases:
    """(family, what, plausible 1..3, kind, query, measures) for one index"""

    def __init__(self, S, seed):
        self.S, self.r, self.out, self.N, self.seen = S, random.Random(seed), [], S.ix.ndocs(), {}
        self.meta()
        self.pool()
        self.make()

    def n(self, **q):
        k = repr(q)
        if k not in self.seen:
            self.seen[k] = self.S.raw(**{"limit": 0, "count": True, **q})["events"]
        return self.seen[k]

    def meta(self):
        g = lambda f, **k: self.S.raw(by=f, limit=0, **k)["groups"]
        self.g = {
            f: {k: v for k, v in g(f).items() if k} for f in ("tool", "model", "session", "role", "error", "source")
        }
        d = {k: v for k, v in g("time", step=86400).items() if k > 0}
        self.days = sorted(d)
        self.day = d
        self.t0, self.t1 = self.days[0], self.days[-1] + 86400
        run, old, half, tot = 0, None, None, sum(d.values())
        for k in self.days:
            run += d[k]
            if old is None and run >= 0.03 * tot:
                old = k + 86400
            if half is None and run >= 0.5 * tot:
                half = k
        self.old, self.half = old, half
        lo = [k for k in self.days if k < old] or self.days[:1]
        self.oldday = max(lo, key=d.get)
        self.thin = min(self.days[: max(1, len(self.days) // 2)], key=d.get)

    def val(self, f, lo, hi):
        """a value of field f with a share of the events near [lo, hi]"""
        c = [k for k, v in self.g[f].items() if lo <= v / self.N < hi]
        return (
            self.r.choice(sorted(c))
            if c
            else min(sorted(self.g[f]), key=lambda k: abs(math.log(self.g[f][k] / self.N / math.sqrt(lo * hi))))
        )

    def pool(self):
        r, tok, cut, sent = self.r, set(), set(), set()
        self.docs = []
        for _ in range(1500):
            d = self.S.ix.doc_text(r.randrange(self.N))
            self.docs.append(d[:20000])
            m = re.findall(rb"[A-Za-z_][A-Za-z0-9_./-]{2,24}", d[:20000])
            for x in r.sample(m, min(4, len(m))):
                tok.add(x)
            m = re.findall(rb"[A-Za-z]{2,12}(?: [A-Za-z]{2,12}){1,3}", d[:20000])
            for x in r.sample(m, min(2, len(m))):
                sent.add(x)
            for _ in range(3):
                p = r.randrange(max(1, len(d)))
                cut.add(d[p : p + r.randrange(1, 13)])
        self.P = {}
        for name, s in (("tok", tok), ("cut", cut), ("sent", sent)):
            c = collections.defaultdict(list)
            s = sorted(x for x in s if x and b"\xff" not in x)
            r.shuffle(s)
            for x in s:
                n = self.n(text=x) / self.N
                for k, lo, hi in SH:
                    if lo <= n < hi:
                        c[k].append(x)
            self.P[name] = c

    def s(self, cls, kind="tok"):
        for c in (cls, "big", "mid", "small", "huge"):
            for k in (kind, "cut", "tok"):
                if self.P[k][c]:
                    return self.r.choice(self.P[k][c])

    def add(self, fam, what, ok, q, kind="raw", ms=("new", "count")):
        if "rank" in q and kind == "raw":
            ms = ("new",)
        self.out.append(dict(id=len(self.out), fam=fam, what=what, ok=ok, kind=kind, q=q, ms=ms))

    def d(self, *x):
        return " + ".join(f"{len(y)} bytes in {self.n(text=y) / self.N:.2%}" for y in x)

    def pairs(self, cls, want, n, fixed=None):
        """pairs of strings of one class that share no event (want 0) or nearly all of the rarer one (want 1)"""
        got, r = [], self.r
        pool = [x for k in ("tok", "sent", "cut") for c in cls for x in self.P[k][c] if len(x) > 2]
        v = []
        for _ in range(600):
            if len(pool) < 2:
                break
            a, b = r.sample(pool, 2)
            if a in b or b in a:
                continue
            m = min(self.n(text=a), self.n(text=b))
            s = self.S.raw([a, b], limit=0, count=True)["events"] / max(1, m)
            v.append((s if not want else -s, a, b))
        v.sort(key=lambda x: x[0])
        seen = set()
        for s, a, b in v:
            if a in seen or b in seen:
                continue
            seen |= {a, b}
            got.append((abs(s), a, b))
            if len(got) == n:
                break
        return got

    def make(self):
        r, g, N = self.r, self.g, self.N
        day = lambda k: ["And", [["time", "Gte", k], ["time", "Lt", k + 86400]]]
        tools = sorted(g["tool"], key=g["tool"].get, reverse=True)
        top = tools[0]
        F = collections.OrderedDict()
        f = lambda n, w: F.__setitem__(n, w)
        f("rare tool", ["tool", "Eq", self.val("tool", 1e-6, 1e-4)])
        f("rare model", ["model", "Eq", self.val("model", 1e-6, 1e-3)])
        f("small session", ["session", "Eq", self.val("session", 1e-6, 1e-4)])
        f("one old day", day(self.oldday))
        f("a thin old day", day(self.thin))
        f(
            "errors of a mid tool, old",
            [
                "And",
                [["tool", "Eq", self.val("tool", 1e-3, 3e-2)], ["error", "Eq", "error"], ["time", "Lt", self.half]],
            ],
        )
        f("very long events", ["bytes", "Gte", 400000 if N > 1e6 else 20000])
        f(
            "not the common tools",
            ["And", [["Not", ["tool", "In", tools[:8]]], ["tool", "NotEq", ""], ["error", "Eq", "error"]]],
        )
        f("rare tool or rare model", ["Or", [F["rare tool"], F["rare model"]]])
        f("oldest 3%", ["time", "Lt", self.old])
        f("no time", ["time", "Eq", 0])
        f("score", ["cyber", "Gte", 0.99]) if "cyber" in self.ranks() else None
        self.F = F
        ok = {
            "rare tool": 3,
            "small session": 3,
            "one old day": 3,
            "rare model": 2,
            "errors of a mid tool, old": 3,
            "oldest 3%": 2,
            "a thin old day": 2,
        }
        for c, k in (("huge", "tok"), ("big", "tok"), ("mid", "sent")):
            for n, w in F.items():
                x = self.s(c, k)
                self.add("common string, narrow filter", self.d(x) + ", " + n, ok.get(n, 1), dict(text=x, where=w))
        # together: never, always
        for cls in (("huge",), ("big",), ("mid",)):
            for z, a, b in self.pairs(cls, 0, 3):
                self.add("never together", self.d(a, b) + f", shared {z:.4f}", 2, dict(text=[a, b]))
            for z, a, b in self.pairs(cls, 1, 3):
                a, b = sorted((a, b), key=lambda x: self.n(text=x))
                self.add("always together", self.d(a, b) + f", shared {z:.4f}", 2, dict(text=[a, b]))
                self.add(
                    "without one that is always there", self.d(a, b) + f", shared {z:.4f}", 2, dict(text=a, none=[b])
                )
        for _ in range(3):
            x = [self.s("big") for _ in range(4)]
            self.add("four common strings", self.d(*x), 2, dict(text=x))
        for _ in range(2):
            x = [self.s("huge", "cut"), self.s("huge", "cut"), self.s("small")]
            self.add("two very common, one rare", self.d(*x), 2, dict(text=x))
        # old time ranges
        for c in ("huge", "big", "mid", "small"):
            x = self.s(c)
            self.add("time range", self.d(x) + ", oldest 3%", 3, dict(text=x, where=["time", "Lt", self.old]))
            k = r.choice(self.days[: max(1, len(self.days) // 3)])
            self.add("time range", self.d(x) + ", one old day", 3, dict(text=x, where=day(k)))
            self.add(
                "time range", self.d(x) + ", from the middle on", 3, dict(text=x, where=["time", "Gte", self.half])
            )
        a, b = self.s("big"), self.s("mid")
        self.add("time range", self.d(a, b) + ", one old day", 3, dict(text=[a, b], where=day(self.oldday)))
        self.add(
            "time range",
            self.d(a) + " without " + self.d(b) + ", oldest 3%",
            2,
            dict(text=a, none=[b], where=["time", "Lt", self.old]),
        )
        # many results
        for k in (100, 1000, 10000):
            for n, q, p in (
                ("huge", dict(text=self.s("huge")), 2),
                ("mid", dict(text=self.s("mid")), 3),
                ("mid, frequent tool", dict(text=self.s("mid"), where=["tool", "Eq", top]), 3),
                ("two strings", dict(text=[self.s("big"), self.s("mid")]), 3),
                ("regex", dict(regex=r"[A-Z][a-z]+Error: \w+"), 3),
                ("score", dict(text=self.s("big"), rank="cyber" if "cyber" in self.ranks() else "time"), 2),
                ("ignoring case", dict(text=self.s("mid").lower(), ignore_case=True), 2),
                ("filter only", dict(where=F["not the common tools"]), 2),
            ):
                self.add("many results", f"{n}, k = {k}", p, dict(q, limit=k), ms=("new",))
        # alternatives
        for n, cl, m, w in (
            ("50 big", ("big",), 50, None),
            ("50 mixed", ("huge", "big", "mid", "small"), 50, None),
            ("50 small", ("small",), 50, None),
            ("50 mid", ("mid",), 50, None),
            ("50 mid, rare tool", ("mid",), 50, F["rare tool"]),
            ("50 mid, one old day", ("mid",), 50, day(self.oldday)),
            ("50 mixed, frequent tool", ("mid", "small"), 50, ["tool", "Eq", top]),
            ("8 big", ("big",), 8, None),
        ):
            x = list(dict.fromkeys(self.s(r.choice(cl), r.choice(["tok", "sent"])) for _ in range(m)))
            self.add("one of many", n, 2, dict(any=x, **(dict(where=w) if w else {})))
        x = list(dict.fromkeys(self.s("mid") for _ in range(20)))
        self.add(
            "one of many",
            "20 mid with a big one, none of 5",
            1,
            dict(text=self.s("big"), any=x, none=[self.s("mid") for _ in range(5)]),
        )
        # without
        for a, b in (
            ("huge", "huge"),
            ("huge", "big"),
            ("big", "huge"),
            ("big", "big"),
            ("mid", "huge"),
            ("small", "huge"),
        ):
            x, y = self.s(a), self.s(b, "cut")
            self.add("without a common string", self.d(x) + " without " + self.d(y), 2, dict(text=x, none=[y]))
        y = self.s("huge")
        self.add("without a common string", "nothing else, without " + self.d(y), 1, dict(none=[y]))
        self.add(
            "without a common string", "one old day, without " + self.d(y), 2, dict(none=[y], where=day(self.oldday))
        )
        self.add("without a common string", "rare tool, without " + self.d(y), 2, dict(none=[y], where=F["rare tool"]))
        x = [self.s("big") for _ in range(8)]
        self.add("without a common string", "without 8 big ones", 1, dict(text=self.s("huge"), none=x))
        # expressions
        E = lambda x: re.escape(x.decode("latin-1")) if all(32 <= c < 127 for c in x) else "error"

        def gap(cls, n, sep=".*"):
            for _ in range(200):
                m = [x.group(0) for x in re.finditer(rb"[A-Za-z_]{4,16}", r.choice(self.docs))]
                if len(m) < 3 * n:
                    continue
                i = sorted(r.sample(range(len(m)), n))
                x = [m[j] for j in i]
                c = [self.n(text=y) / N for y in x]
                if all(cls[0] <= y < cls[1] for y in c):
                    break
            return x, sep.join(E(y) for y in x)

        for nm, cls, p in (
            ("common pieces", (0.02, 1.01), 2),
            ("mid pieces", (0.002, 0.1), 3),
            ("any pieces", (0, 1.01), 3),
        ):
            for sep in (".*", ".{0,40}", r"[^\"]*", r"\s+\S+\s+"):
                x, e = gap(cls, 4, sep)
                self.add(
                    "expression, 3 gaps",
                    f"{nm}, gaps {sep}: " + self.d(*x),
                    p if sep != r"\s+\S+\s+" else 1,
                    dict(regex=e),
                )
        x, e = gap((0.02, 1.01), 4)
        x.reverse()
        self.add("expression, 3 gaps", "in the wrong order: " + self.d(*x), 2, dict(regex=".*".join(E(y) for y in x)))
        x, e = gap((0.002, 0.3), 2)
        for n in ("rare tool", "one old day", "small session", "errors of a mid tool, old"):
            self.add("expression, filter", f"1 gap, {n}: " + self.d(*x), 3, dict(regex=e, where=F[n]))
        for n, k, p in (("50 mid", "mid", 2), ("50 small", "small", 2)):
            x = list(dict.fromkeys(E(self.s(k)) for _ in range(50)))
            self.add("expression, 50 alternatives", n, p, dict(regex="|".join(x)))
            self.add(
                "expression, 50 alternatives",
                n + r", (..)\s*[:=]\s*\w+",
                p,
                dict(regex="(" + "|".join(x) + r")\s*[:=]\s*\w+"),
            )
            self.add(
                "expression, 50 alternatives",
                n + ", rare tool, ignoring case",
                1,
                dict(regex=r"\b(" + "|".join(x) + r")\b", ignore_case=True, where=F["rare tool"]),
            )
        for n, e, p in (
            ("uuid", r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", 3),
            ("address", r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b", 3),
            ("40 hex", r"\b[0-9a-f]{40}\b", 3),
            ("64 hex", r"[0-9a-f]{64}", 2),
            ("upper case name", r"\b[A-Z]{3,}_[A-Z]{3,}_[A-Z]{3,}\b", 3),
            ("mail", r"[\w.+-]+@[\w-]+\.[\w.]+", 3),
            ("3 capitals 7 digits", r"[A-Z]{3}\d{7}", 1),
            ("20 digits", r"\d{20,}", 2),
            ("20 capitals", r"[A-Z]{20}", 1),
            ("duration", r"\d+\.\d+ ?m?s\b", 3),
            ("percent", r"\b\d{3,}%", 3),
            ("no vowels", r"\b[^aeiouAEIOU\W\d_]{12}\b", 1),
            ("same shape, none", r"[xyz]{3}\d[QXZ]{3}\d", 1),
            ("clock", r"\b[0-2]\d:[0-5]\d:[0-5]\d,\d{3}\b", 3),
        ):
            self.add("expression, only classes", n, p, dict(regex=e))
            if p == 3:
                self.add("expression, only classes", n + ", one old day", 3, dict(regex=e, where=day(self.oldday)))

        # typos
        def bad(x, k):
            for _ in range(k):
                i = r.randrange(1, len(x) - 1)
                x = x[:i] + r.choice([b"", b"x", x[i : i + 1] + b"e"]) + x[i + 1 :]
            return x

        def fz(lo, hi, k, c):
            for _ in range(500):
                x = self.s(r.choice(c))
                x = bad(x, k) if lo - k <= len(x) <= hi + k and len(x) > 4 else b""
                if lo <= len(x) <= hi:
                    return x
            return b"mesage_id"[:hi]

        for k, lo, hi, p in ((1, 6, 8, 3), (2, 9, 9, 3), (2, 10, 12, 3)):
            for c in (("big", "huge"), ("mid",), ("small",)):
                x = fz(lo, hi, k, c)
                self.add("typos", f"{k} in {len(x)} bytes, from a {c[0]} one", p, dict(fuzzy=x, typos=k))
            for n in ("rare tool", "one old day"):
                x = fz(lo, hi, k, ("mid", "big"))
                self.add("typos, filter", f"{k} in {len(x)} bytes, {n}", 2, dict(fuzzy=x, typos=k, where=F[n]))
            x = fz(lo, hi, k, ("mid", "big"))
            y = self.s("huge")
            self.add(
                "typos, more text", f"{k} in {len(x)} bytes, without " + self.d(y), 1, dict(fuzzy=x, typos=k, none=[y])
            )
            self.add("typos, more text", f"{k} in {len(x)} bytes, with " + self.d(y), 2, dict(fuzzy=x, typos=k, text=y))
        # order by score, with other conditions
        R = [x for x in ("cyber", "pii", "toxicity") if x in self.ranks()] or ["time"]
        for n, q, p in (
            ("typos", dict(fuzzy=fz(9, 12, 2, ("mid",)), typos=2), 1),
            ("one typo, rare tool", dict(fuzzy=fz(7, 12, 1, ("mid",)), typos=1, where=F["rare tool"]), 1),
            ("only classes", dict(regex=r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b"), 3),
            ("mail, one old day", dict(regex=r"[\w.+-]+@[\w-]+\.[\w.]+", where=day(self.oldday)), 2),
            ("1 gap", dict(regex=gap((0.002, 0.3), 2)[1]), 2),
            ("no such text", dict(regex=r"[xyz]{3}\d[QXZ]{3}\d"), 1),
            ("rare tool", dict(where=F["rare tool"]), 3),
            ("one old day", dict(where=day(self.oldday)), 3),
            ("big, one old day", dict(text=self.s("big"), where=day(self.oldday)), 3),
            ("big without huge", dict(text=self.s("big"), none=[self.s("huge")]), 2),
            (
                "never together",
                dict(text=list(self.pairs(("big",), 0, 1)[0][1:]) if self.pairs(("big",), 0, 1) else [self.s("big")]),
                1,
            ),
            ("50 of", dict(any=[self.s("mid") for _ in range(50)]), 1),
            ("long events", dict(text=self.s("mid"), where=F["very long events"]), 1),
        ):
            self.add("by score", n, p, dict(q, rank=r.choice(R)))
        # words
        W = lambda c, n: list(
            dict.fromkeys(
                w for w in (self.s(r.choice(c)).lower() for _ in range(40 * n)) if re.fullmatch(rb"[a-z0-9_]{2,30}", w)
            )
        )[:n]
        for n, w, q, p in (
            ("10 common", W(("huge", "big"), 10), {}, 3),
            ("10 mid", W(("mid",), 10), {}, 3),
            ("25 mixed", W(("huge", "big", "mid", "small"), 25), {}, 2),
            ("10 common, rare tool", W(("huge", "big"), 10), dict(where=F["rare tool"]), 2),
            ("10 common, one old day", W(("huge", "big"), 10), dict(where=day(self.oldday)), 3),
            ("10 common, frequent tool", W(("big",), 10), dict(where=["tool", "Eq", top]), 3),
            ("10 common, must hold a small one", W(("huge", "big"), 10), dict(text=self.s("small")), 2),
            ("10 common, without a huge one", W(("big",), 10), dict(none=[self.s("huge")]), 1),
            ("10 common, k = 1000", W(("huge", "big"), 10), dict(limit=1000), 2),
            ("1 huge", W(("huge",), 1), {}, 2),
            (
                "10 common, must hold two that never meet",
                W(("huge", "big"), 10),
                dict(text=list((self.pairs(("mid",), 0, 1) or [(0, b"ab", b"cd")])[0][1:])),
                1,
            ),
        ):
            if w:
                self.add("ranking by words", n, p, dict(words=w, **q), "rank", ("new",))
        ids = sorted(range(len(self.docs)), key=lambda i: -len(self.docs[i]))
        E2 = [r.randrange(N) for _ in range(400)]
        ln = sorted((len(self.S.ix.doc_text(i)), i) for i in E2)
        for n, i in (
            ("a very long event", ln[-1][1]),
            ("a long event", ln[-20][1]),
            ("a short event", ln[5][1]),
            ("the oldest event", 0),
        ):
            self.add("like one event", n, 2, dict(events=i), "like", ("new",))
        self.add("like one event", "30 examples", 2, dict(events=E2[:30]), "like", ("new",))
        # groups
        for by, step in (("session", 1), ("time", 86400), ("time", 3600), ("model", 1), ("tool", 1)):
            for n, q, p in (
                ("huge", dict(text=self.s("huge")), 2),
                ("big", dict(text=self.s("big")), 3),
                ("frequent tool", dict(where=["tool", "Eq", top]), 3),
                ("mid, from the middle on", dict(text=self.s("mid"), where=["time", "Gte", self.half]), 3),
                ("two strings", dict(text=[self.s("big"), self.s("mid")]), 3),
                ("regex", dict(regex=r"[A-Z][a-z]+Error: \w+"), 3),
                ("everything", {}, 2),
            ):
                if by != "time" or step == 86400 or n in ("huge", "big", "regex"):
                    self.add(
                        "groups",
                        f"by {by}" + (f" / {step} s" if step > 1 else "") + ", " + n,
                        p,
                        dict(q, by=by, step=step),
                        ms=("by",),
                    )
        # ignoring case, short strings
        for n, q, p in (
            ("mid, rare tool", dict(text=self.s("mid").lower(), where=F["rare tool"]), 2),
            ("big, one old day", dict(text=self.s("big").lower(), where=day(self.oldday)), 2),
            ("two big", dict(text=[self.s("big").lower(), self.s("big").lower()]), 2),
            ("2 bytes", dict(text=b"ok"), 1),
        ):
            self.add("ignoring case", n, p, dict(q, ignore_case=True))
        for x in (b"e", b"\n", b"{", b"\\", b"  "):
            self.add("one or two bytes", self.d(x), 1, dict(text=x))
            self.add("one or two bytes", self.d(x) + ", rare tool", 1, dict(text=x, where=F["rare tool"]))
        # further expressions: growing choices with something after them, wide gaps, what only PCRE2 can run, and
        # classes with other conditions
        tail = r"\s*[:=]\s*\w+"
        v = list(dict.fromkeys(E(self.s("mid")) for _ in range(80)))
        for n in (2, 5, 10, 20, 30):
            self.add(
                "choice with a tail", f"{n} mid", 3 if n <= 10 else 2, dict(regex="(" + "|".join(v[:n]) + ")" + tail)
            )
            self.add(
                "choice with a tail",
                f"{n} mid, whole words",
                3 if n <= 10 else 2,
                dict(regex=r"\b(?:" + "|".join(v[:n]) + r")\b\s+\w+"),
            )
        self.add(
            "choice with a tail",
            "10 mid, ignoring case",
            3,
            dict(regex="(" + "|".join(v[:10]) + ")" + tail, ignore_case=True),
        )
        self.add(
            "choice with a tail",
            "20 mid, one old day",
            2,
            dict(regex="(" + "|".join(v[:20]) + ")" + tail, where=day(self.oldday)),
        )
        self.add(
            "choice with a tail",
            "20 mid, rare tool",
            2,
            dict(regex="(" + "|".join(v[:20]) + ")" + tail, where=F["rare tool"]),
        )
        self.add("choice with a tail", "20 mid, typed", 2, dict(regex="(" + "|".join(v[:20]) + ")" + tail, typed=True))
        x, y = gap((0.01, 0.3), 2)[0]
        a, b = E(x), E(y)
        for n, e, p in (
            ("up to 200 between", a + ".{0,200}" + b, 3),
            ("up to 500 between", a + ".{0,500}" + b, 2),
            ("300 with line breaks", a + r"[\s\S]{0,300}" + b, 3),
            ("lazy gap", a + ".*?" + b, 3),
            ("either order", f"{a}.*{b}|{b}.*{a}", 3),
            ("not followed by", a + r"(?!\w)", 3),
            ("not before the other", a + "(?!.*" + b + ")", 2),
            ("lookahead for both", f"(?=.*{a})(?=.*{b})", 2),
            ("not preceded by", r"(?<!\w)" + a, 3),
            ("key and value", a + r"\\?\"\s*:\s*\\?\"[^\"]+", 3),
        ):
            self.add("wide or odd expressions", n + ": " + self.d(x, y), p, dict(regex=e))
        for n, e, p in (
            ("same word twice", r"\b(\w{5,}) \1\b", 2),
            ("definition, not of a test", r"def (?!test_)\w+\(", 3),
            ("bare print", r"(?<![\w.])print\(", 3),
            ("exit codes", r"exit(?:ed)?(?: with)?(?: code| status)?[ :=]+[1-9]\d*", 3),
            ("traceback line", r"line \d+, in \w+", 3),
            ("version", r"\bv?\d+\.\d+\.\d+\b", 3),
            ("link", r"https?://[\w./-]+", 3),
            ("date and time", r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d", 3),
            ("size", r"\b\d+(?:\.\d+)? ?(?:KB|MB|GB)\b", 3),
            ("camel case", r"\b[A-Z][a-z]+(?:[A-Z][a-z]+)+\b", 3),
            ("words of 8", r"\b\w{8}\b", 1),
            ("one digit", r"\d", 1),
            ("path", r"/(?:[\w.-]+/){3,}[\w.-]+", 3),
            ("price", r"\$\d+\.\d\d", 3),
            ("no letters", r"[^\w\s]{12,}", 1),
        ):
            self.add("common expressions", n, p, dict(regex=e))
        for n, e in (
            ("address", r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b"),
            ("uuid", r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"),
        ):
            for m, k in (
                ("rare tool", dict(where=F["rare tool"])),
                ("frequent tool", dict(where=["tool", "Eq", top])),
                ("errors", dict(where=["error", "Eq", "error"])),
                ("small session", dict(where=F["small session"])),
                ("with a small string", dict(text=self.s("small"))),
                ("with a big string", dict(text=self.s("big"))),
                ("without a huge string", dict(none=[self.s("huge")])),
            ):
                self.add("classes and more", f"{n}, {m}", 3 if "huge" not in m else 1, dict(k, regex=e))
        for z, a, b in self.pairs(("big",), 1, 3):
            a, b = sorted((a, b), key=lambda x: self.n(text=x))
            self.add(
                "without one that is always there",
                self.d(a, b) + ", frequent tool",
                2,
                dict(text=a, none=[b], where=["tool", "Eq", top]),
            )
        for n, q in (("k = 1000", dict(limit=1000)), ("count", {})):
            self.add(
                "narrow filter only",
                n,
                3,
                dict(q, where=["And", [["error", "Eq", "error"], ["tool", "Eq", self.val("tool", 1e-3, 3e-2)]]]),
            )

    def ranks(self):
        if not hasattr(self, "_r"):
            self._r = []
            for x in SCORES:
                try:
                    self.S.raw(rank=x, limit=1)
                    self._r.append(x)
                except RuntimeError:
                    pass
        return self._r


def run(S, c, m, th):
    q = dict(c["q"])
    if c["kind"] == "rank":
        return S.rank_raw(q.pop("words"), threads=th, **q)
    if c["kind"] == "like":
        return S.like_raw(q.pop("events"), threads=th, **q)
    if m == "count":
        q.update(limit=0, count=True)
    if m == "by":
        q["limit"] = 0
    return S.raw(threads=th, **q)


def answer(c, m, a):
    """the part that must not depend on the route"""
    if c["kind"] != "raw":
        return [list(a["top"]), [round(x, 6) for x in a["scores"]]]
    return (
        [a["events"]]
        if m == "count"
        else [a["events"], sorted((str(k), v) for k, v in a["groups"].items())]
        if m == "by"
        else [list(a["top"]), list(a["scores"])]
    )


sha = lambda x: hashlib.sha1(json.dumps(x).encode()).hexdigest()[:16]


def forked(S, todo, f, env={}, limit=LIMIT):
    """f(x) for every x of todo in forked processes; a call over `limit` seconds is stopped and gives {"stopped":
    limit}, the rest goes on in a new process"""
    out, i = [], 0
    while i < len(todo):
        rd, wr = os.pipe()
        pid = os.fork()
        if not pid:
            try:
                os.close(rd)
                os.environ.update(env)
                with os.fdopen(wr, "w") as o:
                    for x in todo[i:]:
                        try:
                            v = f(x)
                        except Exception as e:
                            v = {"error": type(e).__name__ + ": " + str(e)[:80]}
                        o.write(json.dumps(v) + "\n")
                        o.flush()
            finally:
                os._exit(0)
        os.close(wr)
        buf = b""
        dead = False
        while i < len(todo):
            if b"\n" not in buf:
                ok, _, _ = select.select([rd], [], [], limit)
                b = os.read(rd, 1 << 20) if ok else None
                if b:
                    buf += b
                    continue
                os.kill(pid, signal.SIGKILL)
                out.append({"stopped": limit} if b is None else {"error": "the process died"})
                i += 1
                dead = True
                break
            l, buf = buf.split(b"\n", 1)
            out.append(json.loads(l))
            i += 1
        os.close(rd)
        os.waitpid(pid, 0)
    return out


ROUTES = [dict(ILOGS_PLAN=str(i)) for i in range(1, 9)] + [
    dict(ILOGS_RX="1"),
    dict(ILOGS_RX="2"),
    dict(ILOGS_RX="4"),
    dict(ILOGS_RX_STEPS="5"),
    dict(ILOGS_TYPO_SPLIT="0"),
    dict(ILOGS_TYPO_WAY="1"),
    dict(ILOGS_TYPO_SPLIT="0", ILOGS_TYPO_WAY="1"),
    dict(ILOGS_TYPO_STEPS="0", ILOGS_TYPO_WAY="1"),
    dict(ILOGS_TYPO_ROWS="0"),
    dict(ILOGS_RANK_ROWS="1", ILOGS_RANK_PAR="1"),
    dict(ILOGS_RANK_READ="1", ILOGS_RANK_PAR="1"),
    dict(ILOGS_SMALL="1"),
]


def fits(e, c):
    q = c["q"]
    k = next(iter(e))
    return "regex" in q if "RX" in k else "fuzzy" in q if "TYPO" in k else c["kind"] != "raw" if "RANK" in k else True


def load(p):
    """in a thread of its own: its OpenMP threads belong to it, so forked processes can start their own"""
    b = []
    t = threading.Thread(target=lambda: b.append(Search(p)))
    t.start()
    t.join()
    return b[0]


def main():
    how, p = sys.argv[1:3]
    t = T()
    S = load(p)
    if how == "check":
        return check(S, p)
    out = sys.argv[3]
    keep = os.path.join(os.path.dirname(p.rstrip("/")), f"adversarial_{SEED}.pkl")
    print(f"loaded in {T() - t:.0f} s", flush=True)
    if not os.path.exists(keep):
        t = T()
        os.umask(0o077)
        c = forked(S, [0], lambda _: pickle.dump(Cases(S, SEED).out, open(keep, "wb")), limit=1800)
        print(f"cases made in {T() - t:.0f} s", c, flush=True)
    C = pickle.load(open(keep, "rb"))
    if os.environ.get(
        "SWAP"
    ):  # [:=] turns the fast routes off (program() in search.py sees a POSIX class), [=:] means the same
        for c in C:
            c["q"].update({k: v.replace("[:=]", "[=:]") for k, v in c["q"].items() if k == "regex"})
    if how == "trace":

        def f(i):
            for m in C[i]["ms"]:
                for th in (1, 16) if not os.environ.get("TH") else (int(os.environ["TH"]),):
                    if not os.environ.get("TH"):
                        run(S, C[i], m, th)
                    sys.stderr.write(f"\n[case {i} {m}{th}: {C[i]['what']}] ")
                    t = T()
                    a = run(S, C[i], m, th)
                    sys.stderr.write(f"= {(T() - t) * 1e3:.1f} ms, {a['plan']}\n")
                    sys.stderr.flush()

        forked(S, [int(x) for x in sys.argv[4].split(",")], f, dict(ILOGS_TRACE="1"))
        return
    if how == "time":

        def f(x):
            (c, m, th), v = x, []
            while len(v) < 5 and (len(v) < 2 or sum(v) < 3) and sum(v) < 10:
                t = T()
                a = run(S, c, m, th)
                v.append(T() - t)
            print(c["id"], m, th, f"{min(v) * 1e3:.1f}", a["plan"], file=sys.stderr, flush=True)
            return [
                min(v) * 1e3,
                sorted(v)[len(v) // 2] * 1e3,
                a["plan"],
                sha(answer(c, m, a)),
                a.get("events", -1),
                len(a["top"]),
                a.get("regex_gave_up", 0),
            ]

        only = {int(x) for x in os.environ.get("CASES", "").split(",") if x}
        skip = [x for x in os.environ.get("SKIP", "").split(";") if x]
        todo = [
            (c, m, th)
            for c in C
            if (not only or c["id"] in only) and c["fam"] not in skip
            for m in c["ms"]
            for th in (1, 16)
        ]
        random.Random(SEED).shuffle(todo)
        R = collections.defaultdict(dict)
        for (c, m, th), v in zip(todo, forked(S, todo, f)):
            R[c["id"]][m + str(th)] = v
        o = [dict({k: c[k] for k in ("id", "fam", "what", "ok")}, r=R[c["id"]]) for c in C if c["id"] in R]
        json.dump(o, open(out, "w"))
        for x in o:
            for a, v in list(x["r"].items()):
                if isinstance(v, dict):
                    print(x["id"], x["fam"], "|", x["what"], "|", a, v)
                    del x["r"][a]
                elif v[6]:
                    print("GAVE UP", x["id"], x["fam"], x["what"], a, v[6])
            for a in ("new", "count", "by"):
                if a + "1" in x["r"] and a + "16" in x["r"] and x["r"][a + "1"][3] != x["r"][a + "16"][3]:
                    print("MISMATCH between threads", x["id"], a, x["what"])
        table(o)
        return
    base = {x["id"]: x for x in json.load(open(out))}
    bad = n = 0
    for e in ROUTES[int(os.environ.get("FIRST", 0)) :]:
        todo = [
            (c, m)
            for c in C
            for m in c["ms"]
            if fits(e, c) and c["id"] in base and base[c["id"]]["r"].get(m + "16", [1e9])[0] < 1500
        ]
        t = T()
        R = forked(
            S,
            todo,
            lambda x: (lambda a: [sha(answer(*x, a)), a["plan"]])(run(S, *x, 16)),
            e,
            limit=float(os.environ.get("ROUTE_LIMIT", 5)),
        )
        st = 0
        for (c, m), a in zip(todo, R):
            if isinstance(a, dict):
                st += "stopped" in a
                _ = "error" in a and print("ERROR", e, c["id"], m, a)
                continue
            n += 1
            b = base[c["id"]]["r"][m + "16"]
            if a[0] != b[3]:
                bad += 1
                print("MISMATCH", e, c["id"], m, c["fam"], "|", c["what"], "|", a[1], "|", b[2], flush=True)
        print(f"{e}: {len(todo)} answers, {st} stopped, {T() - t:.0f} s", flush=True)
    print("ok" if not bad else "WRONG", n, "answers compared,", bad, "differ")


def table(o, least=50):
    v = [(x["ok"], max(a[0] for a in x["r"].values()), x) for x in o if x["r"]]
    for ok, t, x in sorted(v, key=lambda y: (-y[0], -y[1])):
        if t >= least:
            print(
                f"{ok} | {x['id']} | {x['fam']} | {x['what']} | "
                + " | ".join(f"{k} {a[0]:.1f} ms ({a[1]:.1f}) {a[2]}" for k, a in x["r"].items() if a[0] >= least / 5)
            )
    print(len(v), "cases,", sum(t >= least for _, t, _ in v), "over", least, "ms")


def check(S, p):
    """every case, and corners that need no statistics, against brute force"""
    import contextlib, io

    N = os.environ.get("DELETE")
    os.environ["DELETE"] = "0"
    argv = sys.argv
    sys.argv = ["", p, "0"]
    ns = {"__file__": os.path.join(H, "test_query.py"), "__name__": "brute"}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(
            compile(open(os.path.join(H, "test_query.py")).read(), "test_query.py", "exec"), ns
        )  # its events, fields, filters (ev) and typos (close)
    sys.argv = argv
    docs, F, ev, close, SC = (ns[k] for k in ("docs", "F", "ev", "close", "SC"))
    n = len(docs)
    for i, x in enumerate(F):
        x.update({k: 1 / (1 + math.exp(8 - v[i] * 16 / 255)) for k, v in SC.items() if k in SCORES})
    r = random.Random(SEED)
    C = Cases(S, SEED)
    gone = set()
    if N and N != "0":
        gone = (
            set(r.sample(range(n), n // 20))
            | set(range(n - 60, n))
            | {i for i in range(n) if F[i]["session"] == F[n // 2]["session"]}
        )
        S.ix = S.ix.without(sorted(gone))

    def corner(what, **q):
        C.add("corner", what, 1, q, ms=("new", "count", "by") if "rank" not in q else ("new",))

    d = docs[n // 3]
    last = max(i for i in range(n) if i not in gone)
    tail = docs[last][-30:]
    corner("k = 0", text=b"e", limit=0)
    corner("more than there are", text=b"error", limit=10**6)
    corner("empty string", text=b"")
    corner("the separator", text=b"\xff")
    corner("the other separator", text=b"\xfa")
    corner("a zero byte", text=b"\0")
    corner("end of the newest", text=tail)
    corner("longer than the index knows", text=docs[last][:3000])
    corner("a whole event", text=d)
    corner("no alternatives", any=[])
    corner("In nothing", where=["tool", "In", []])
    corner("NotIn nothing", where=["tool", "NotIn", []])
    corner("And of nothing", where=["And", []])
    corner("Or of nothing", where=["Or", []])
    corner("no such value", where=["tool", "Eq", "no such tool"])
    corner("not a missing value", where=["tool", "NotEq", "no such tool"])
    corner("empty value", where=["model", "Eq", ""])
    corner("time below 0", where=["time", "Gte", -5])
    corner("time below 0, Lt", where=["time", "Lt", -5])
    corner("empty range", where=["And", [["time", "Gt", 5], ["time", "Lt", 5]]])
    corner("huge time", where=["time", "Lte", 2**40])
    corner("length 0", where=["bytes", "Lt", 1])
    corner("Not Not", text=b"error", where=["Not", ["Not", ["role", "Eq", "user"]]])
    corner("the same twice", text=[b"error", b"error"])
    corner("with and without", text=b"error", none=[b"err"])
    corner("without a longer one", text=b"err", none=[b"error"])
    corner("without a longer one or this", text=b"err", none=[b"error", b"errno"])
    corner("nested", text=[b"error", b"err", b"rror"])
    corner("nested alternatives", any=[b"err", b"error", b"r"])
    corner("200 alternatives", any=[docs[r.randrange(n)][20:29] or b"zz" for _ in range(200)])
    for e in (
        r"",
        r"x*",
        r"(a|)",
        r"^",
        r"$",
        r"^$",
        r"a{0}",
        r"(?i)erroR.*fAil",
        r"(?=error)err",
        r"err(?!or)",
        r"(?<!n)error",
        r"(?<=\\n)error",
        r"(\w)\1\1",
        r"(?:error|fail).*(?:fail|error)",
        r"[^\n]*",
        r"\Aerror",
        r"[^\x00-\x7f]{3}",
        r"\berror\b.*\berror\b.*\berror\b",
        r"error$",
        r"\"$",
        r"(?s).",
        r"(e.*){12}",
        r"\w+ \w+ \w+ \w+: ",
        r"\d{4,}\.\d{4,}",
        r"a.{100,200}b",
        r"[a-c]{6}",
        r"(?:ab?c?){3}\d",
    ):
        corner("expression " + e, regex=e)
    corner("expression, group by session, without", regex=r"\d+ (passed|failed)", none=[b"warning"])
    corner("step 60", text=b"error", by="time", step=60)
    corner("typos at the end", fuzzy=tail[-12:-1] + b"#", typos=1)
    corner("typos in what is not there", fuzzy=b"qzqzqzqzq", typos=2)
    corner("64 bytes, 2 typos", fuzzy=(d + b" " * 64)[10:74], typos=2)
    LO = [x.lower() for x in docs]
    bad = done = 0
    plans = collections.Counter()
    py = lambda x: re.compile(x.encode(), re.M)
    enc = lambda x: [x] if isinstance(x, bytes) else list(x)
    for c in C.out:
        q = c["q"]
        if c["kind"] != "raw":  # words have their own test (test_words.py); here: threads and conditions
            a = run(S, c, "new", 1)
            b = run(S, c, "new", 4)
            lim = 10 if "limit" not in q else q["limit"]
            tx = enc(q.get("text", ()))
            no = enc(q.get("none", ()))
            if c["kind"] == "rank":  # every event that qualifies: those the search gives with a limit above all
                w = {
                    i
                    for i in range(n)
                    if i not in gone
                    and any(
                        re.search(
                            rb"(?i)(?<![A-Za-z0-9_\x80-\xff])" + re.escape(x) + rb"(?![A-Za-z0-9_\x80-\xff])",
                            ns["docs"][i],
                        )
                        for x in q["words"]
                    )
                    and all(x in docs[i] for x in tx)
                    and not any(x in docs[i] for x in no)
                    and ("where" not in q or ev(q["where"], F[i]))
                }
                full = S.rank_raw(
                    q["words"], **{**{k: v for k, v in q.items() if k != "words"}, "limit": n, "threads": 1}
                )
                if (
                    list(full["top"])[:lim] != list(a["top"])
                    or not set(a["top"]) <= set(full["top"])
                    or [i for i in full["top"] if i in gone or (i not in w and not re.search(rb"\\", docs[i]))]
                ):
                    bad += 1
                    print("MISMATCH rank", c["id"], c["what"], a["plan"], len(a["top"]), len(full["top"]), len(w))
            if answer(c, "new", a) != answer(c, "new", b) or gone & set(a["top"]):
                bad += 1
                print("MISMATCH", c["kind"], "threads or deleted", c["id"], c["what"], a["plan"], b["plan"])
            done += 1
            continue
        tx, no, an = enc(q.get("text", ())), enc(q.get("none", ())), enc(q.get("any", ()))
        ic = q.get("ignore_case", False)
        D = LO if ic else docs
        lo = (lambda x: x.lower()) if ic else (lambda x: x)
        R = (
            re.compile(
                (typed_regex(readable(q["regex"])) if q.get("typed") else q["regex"]).encode(),
                re.M | (re.I if ic else 0),
            )
            if "regex" in q
            else None
        )
        w, fz = q.get("where"), q.get("fuzzy")
        m = [
            i
            for i in range(n)
            if i not in gone
            and (w is None or ev(w, F[i]))
            and all(lo(x) in D[i] for x in tx)
            and (not an or any(lo(x) in D[i] for x in an))
            and not any(lo(x) in D[i] for x in no if x)
            and (R is None or R.search(docs[i]))
            and (not fz or close(fz, docs[i], q["typos"]))
        ][::-1]
        for ms in c["ms"]:
            for th in (1, 4):
                qq = (
                    c
                    if ms != "by" or "by" in q
                    else dict(c, q=dict(q, by=r.choice(["session", "tool", "model", "role"])))
                )
                try:
                    a = run(S, qq, ms, th)
                except Exception as e:
                    bad += 1
                    print("ERROR", c["id"], c["fam"], c["what"], ms, type(e).__name__, str(e)[:80])
                    break
                k = q.get("limit", 10)
                plans[a["plan"].split(";")[0]] += 1
                done += 1
                if ms == "count":
                    g, x = a["events"], len(m)
                elif ms == "by":
                    b, st = qq["q"]["by"], qq["q"].get("step", 1)
                    y = collections.Counter(F[i][b] // st * st if b == "time" else F[i][b] for i in m)
                    g, x = [a["events"], dict(a["groups"])], [len(m), dict(y)]
                elif "rank" in q:
                    K = (lambda i: F[i]["time"]) if q["rank"] == "time" else (lambda i: int(SC[q["rank"]][i]))
                    y = sorted(m, key=lambda i: (-K(i), -i))[:k]
                    g, x = [list(a["top"]), list(a["scores"])], [y, [K(i) for i in y]]
                else:
                    g, x = list(a["top"]), m[:k]
                    x, g = (x, g) if a["events"] in (-1, len(m)) else (len(m), a["events"])
                if g != x:
                    bad += 1
                    f = lambda v: v if isinstance(v, int) else [str(z)[:60] for z in v][:4]
                    print(
                        "MISMATCH",
                        c["id"],
                        c["fam"],
                        c["what"],
                        ms,
                        "threads",
                        th,
                        "|",
                        a["plan"],
                        "| got",
                        f(g),
                        "want",
                        f(x),
                        len(m),
                    )
                    break
    print(
        "ok" if not bad else "WRONG",
        len(C.out),
        "cases,",
        done,
        "answers,",
        bad,
        "wrong; plans",
        dict(plans.most_common(8)),
    )


if __name__ == "__main__":
    main()
