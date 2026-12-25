"""Queries over an index of agent logs.

    s = Search("/path/to/index")
    s.search("connection refused")                                         # newest 10 events with this text
    s.search(["docker", "build"], where=["tool", "Eq", "Bash"], limit=20)   # both strings, in calls of Bash
    s.search(any=["error", "failed"], none=["retry"], ignore_case=True)
    s.search(regex=r"File \\"[^\\"]+\\", line \\d+", count=True)                # with the exact number of events
    s.count("TimeoutError", by="tool", where=["time", "Gte", 1782864000])   # events per tool
    s.count("TimeoutError", by="time", step=86400)                          # events per day
    s.search("curl", where=["cyber", "Gte", 0.9])                           # scores are probabilities from 0 to 1
    # strings at most 2 typos away (a byte added, dropped or replaced)
    s.search(fuzzy="recieve_message", typos=2)
    # best matches for words (BM25), whatever the case
    s.rank("flaky database tests", where=["role", "Eq", "assistant"])
    # events with the rarest words and word pairs of one event, or those several examples share
    s.like(123456); s.like([123456, 777, 4242])
    # new logs while searches go on; the segments added so far into one
    s.add("today.jsonl"); s.merge()
    # with many segments: counts of frequent strings from one table instead of every segment
    s.tabulate()
    # left out of every search and count from now on
    s.delete([123456]); s.delete(where=["session", "Eq", "abc"])
    # one list from several searches
    s.fuse(("search", "connection refused", {}), ("rank", "database down", {}))
    # highest score of a classifier first, with any other condition
    s.search(rank="phishing", where=["tool", "Eq", "Bash"])
    # each hit also with 200 bytes around the match ("snippet") and the place of the match in them ("match")
    s.search("connection refused", snippet=200)
    # all events of a query as an ascending array of their numbers; the oldest 5
    s.all_events("connection refused"); s.oldest("connection refused", limit=5)
    # many searches at the same time
    s.many([dict(text="error"), dict(regex="time.?out", limit=5)])

Filters: [field, op, value] with fields source, session, role, tool, error (ok, error), model, time (seconds since
1970), bytes; ops Eq, NotEq, In, NotIn, Lt, Lte, Gt, Gte; ["And", [...]], ["Or", [...]], ["Not", f]. Text is found as
typed and as the JSON of the events stores it (a quote as \\", a line break as \\n); typed=False: only the bytes as
given.
"""

import collections, json, math, os, re, subprocess, sys, time, warnings

from rxparse import MAX, NEVER, _can, forms, literals, program, read_as, readable, spell, typed_regex  # noqa: F401
from rxparse import ONE_BYTE, ONE_BYTE_NEWEST

# the words of a ranking query: two letters or more, in lower case, each once
words = lambda q: list(dict.fromkeys(x.lower() for x in re.findall(r"\w\w+", q)))
SCORES = (
    "prompt_injection",
    "jailbreak",
    "phishing",
    "cyber",
    "toxicity",
    "psych_safety",
    "high_stakes_advice",
    "pii",
    "sexual_minors",
)


def _where(f):  # probabilities to the bytes of scores.bin (scores.py)
    if f is None:
        return None
    if f[0] in ("And", "Or"):
        return [f[0], [_where(x) for x in f[1]]]
    if f[0] == "Not":
        return ["Not", _where(f[1])]
    if f[0] in SCORES:
        p = min(max(f[2], 1e-6), 1 - 1e-6)
        c = (min(max(math.log(p / (1 - p)), -8), 8) + 8) * 255 / 16
        return [f[0], f[1], math.ceil(c - 1e-9) if f[1] in ("Gte", "Lt") else math.floor(c + 1e-9)]
    return f


def _module(build=None):
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ilogs_search")
    sys.path.insert(0, os.path.join(here, build or os.environ.get("ILOGS_BUILD", "build")))
    sys.path.append(here)
    import ilogs_search

    return ilogs_search


def merge_routes(out, files, threads=16):
    """The bits of segments that follow each other (their route.bin, or files made by this) as one file"""
    here = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "ilogs_search", os.environ.get("ILOGS_BIN", "build")
    )
    subprocess.run([here + "/ilogs_route", "merge", out, str(threads), *files], check=True, stdout=subprocess.DEVNULL)


class Catalog:
    """Which segments a query has to ask, from their bits alone: for the machine that receives the queries, while others
    hold the segments. files: of merge_routes, or route.bin of segments, in the order of the segments"""

    def __init__(self, files, ram=True, build=None):
        self.c = _module(build).Catalogs(files, ram)

    def route(self, text=(), any=(), none=(), regex=None, where=None, ignore_case=False, rank="", fuzzy="", typos=1,
              typed=True, **_):  # fmt: skip
        """(the segments to ask, the highest value of `rank` that each can give, seconds). The newest segment is first,
        so a search for the newest events can end with the first segments that have enough; with rank the segment with
        the highest value, so it can end when the k-th best event has a higher value than the next segment can give
        (or the same, and is newer). A segment that is left out has no match; one that is named may have none"""
        enc = lambda x: x.encode() if isinstance(x, str) else x
        spelled = (lambda x: [enc(y) for y in forms(x)]) if typed else (lambda x: [enc(x)])
        text = [text] if isinstance(text, (str, bytes)) else text
        every = [spelled(x) for x in text] + ([[y for x in any for y in spelled(x)]] if any else [])
        prog = b""
        if regex is not None:
            regex = read_as(regex.decode("utf-8", "surrogateescape") if isinstance(regex, bytes) else regex)[0]
            regex = typed_regex(regex) if typed else regex
            prog = program(regex.encode("utf-8", "surrogateescape"), ignore_case, ONE_BYTE)
        return self.c.route(every, regex is not None, ignore_case, False, _where(where), rank, enc(fuzzy), typos, prog)


class Search:
    def __init__(self, index, ram=True, threads=16, build=None, new_dir=None):
        """new_dir: where the segments of add() go, by default next to the index"""
        self.ram = ram
        self.ix = _module(build).Index(index, ram)
        self.threads = threads
        self.new = []  # (folder, prepared parts) of every added segment
        self.new_dir = new_dir or index.rstrip("/") + ".new"
        self.routes = []  # (file, segments): the bits of the first of them, many in one file
        self.dead = set()
        self.table = None  # file of the table of counts (tabulate)
        p = os.path.join(self.new_dir, "state.json")
        if os.path.exists(p):
            x = json.load(open(p))
            self.new, self.dead = [(d, y) for d, y in x["segments"]], set(x["deleted"])
            self.ix = self.ix.with_segments(self.ix.num_shards, [d for d, _ in self.new], ram)
            self.routes = x.get("routes", [])
            self.ix = self.ix.with_routes([f for f, _ in self.routes], ram)
            if self.dead:
                self.ix = self.ix.without(sorted(self.dead))
            self.table = x.get("table")
            if self.table:
                self.ix = self.ix.with_tables([self.table], ram)

    def _state(self, ix):
        """makes ix the index of the searches from now on, and writes down the added segments and deleted events, which
        the next Search on this index opens again"""
        os.makedirs(self.new_dir, exist_ok=True)
        p = os.path.join(self.new_dir, "state.json")
        x = {"segments": self.new, "deleted": sorted(self.dead), "table": self.table, "routes": self.routes}
        json.dump(x, open(p + ".tmp", "w"))
        os.replace(p + ".tmp", p)
        self.ix = ix

    def add(self, files, threads=16):
        """New log files as a new segment, searchable when this returns; searches go on meanwhile. Returns the seconds
        of each step"""
        from add import build

        os.makedirs(self.new_dir, exist_ok=True)
        out = os.path.join(self.new_dir, f"new_{time.time_ns()}")
        parts, took = build(files, out, threads, self.ix.mean, self.ix.scored, several=True)
        self.new.append((out, parts))
        ix, old = self._together(self.ix.with_segments(self.ix.num_shards, [out], self.ram))
        self._state(ix)
        for f in old:  # only now, as the state on disk named them until here
            os.remove(f)
        return took

    def _together(self, ix, many=64):
        """The bits that say which segments a search has to ask: those of every 64 added segments go into one file, and
        every 64 such files into one. A search then reads one place for all of them. Returns the index with them and
        the files that are of no more use"""
        at = sum(n for _, n in self.routes)
        new = [[d + "/route.bin", 1] for d, _ in self.new[at:]]
        if len(new) < many or not all(os.path.exists(f) for f, _ in new):
            return ix, []
        made, files = [f for f, _ in self.routes], self.routes + new[:many]
        while len(files) >= many and len({n for _, n in files[-many:]}) == 1:
            out = os.path.join(self.new_dir, f"routes_{time.time_ns()}.bin")
            merge_routes(out, [f for f, _ in files[-many:]])
            made.append(out)
            files[-many:] = [[out, sum(n for _, n in files[-many:])]]
        ix = ix.with_routes([files[-1][0]], self.ram)
        self.routes = files
        return ix, sorted(set(made) - {f for f, _ in files})

    def merge(self, threads=16, last=0, drop=False):
        """The segments added so far as one, or only the newest `last` of them (small ones often, large ones seldom).
        Events keep their numbers, and deleted ones stay deleted, but their text stays in the files. drop: the text of
        the deleted events among them goes too, and the events after such an event get lower numbers (numbers noted
        before, as in an audit, then mean other events). A table of counts (tabulate) that has one of these segments is
        not used any more"""
        old = self.new[-last:]
        if len(old) < 2:
            return
        import shutil
        from add import build

        out = os.path.join(self.new_dir, f"new_{time.time_ns()}")
        before = [p for _, x in old for p in x]
        first = self.ix.ndocs() - sum(os.path.getsize(p + ".doff") // 8 for p in before)  # their first event
        gone = sorted(d - first for d in self.dead if d >= first) if drop else []
        parts, took, new = [], {"all": 0}, []
        if len(gone) < self.ix.ndocs() - first:
            parts, took = build(before, out, threads, self.ix.mean, self.ix.scored, several=True, gone=gone)
            new = [out]
        self.new = self.new[: -len(old)] + [(d, parts) for d in new]
        if drop:
            self.dead = {d for d in self.dead if d < first}
        kept, routes = 0, self.routes  # the files of bits whose segments all stay
        while kept < len(routes) and sum(n for _, n in routes[: kept + 1]) <= len(self.new) - len(new):
            kept += 1
        self.routes = routes[:kept]
        self._state(self.ix.with_segments(self.ix.num_shards - len(old), new, self.ram).without(sorted(self.dead)))
        # running searches keep their open files; every segment holds its own text (text.bin)
        for d, _ in old:
            shutil.rmtree(d)
        for f, _ in routes[kept:]:
            os.remove(f)
        for p in set(before) - set(parts):  # written again without the deleted events
            for x in (".text", ".meta", ".doff", ".moff"):
                os.remove(p + x)
        return took

    def tabulate(self, threads=16, new=False):
        """Writes a table with the numbers of events of all frequent strings over all segments, per class of events and
        per day. Exact counts then take one look at it instead of work in every segment (python/totals.hpp says for which
        queries). Segments that are added later are counted on their own until the next call, which reads only them;
        the strings stay those of the first call, or are chosen again with new=True"""
        from add import BIN, H, run

        os.makedirs(self.new_dir, exist_ok=True)
        dirs, have = self.ix.dirs, self.ix.tables
        done = have[0][2] if have and have[0][1] == 0 and not new else 0
        if done == len(dirs):
            return
        out = os.path.join(self.new_dir, f"totals_{time.time_ns()}.bin")
        old = self.table
        run(os.path.join(H, BIN, "ilogs_totals"), out, threads, *(["--add", old] if done else []), *dirs[done:])
        self.table = out
        self._state(self.ix.with_tables([out], self.ram))
        if old:
            os.remove(old)  # searches that still read it keep the open file

    def delete(self, events=(), **query):
        """Leaves events out of all searches and counts from now on: event ids, or everything that a search finds. Their
        text stays in the files. Returns how many are new"""
        ids = set(events) | (
            set(self.raw(limit=self.ix.ndocs(), **{"typed": True, **query})["top"]) if query else set()
        )
        n = len(self.dead)
        self.dead |= ids
        self._state(self.ix.without(sorted(self.dead)))
        return len(self.dead) - n

    def fuse(self, *parts, limit=10):
        """Several searches as one list: events that are high in many of them first (reciprocal rank fusion). A part:
        ("search" | "rank" | "like", its argument, {options}, weight)"""
        sc = collections.Counter()
        for kind, arg, opt, *w in parts:
            f = {
                "search": lambda a, **k: self.raw(a, **{"typed": True, **k}),
                "like": self.like_raw,
                "rank": lambda a, **k: self.rank_raw(words(a), **k),
            }[kind]
            for n, d in enumerate(f(arg, limit=max(100, limit), **opt)["top"]):
                sc[d] += (w[0] if w else 1) / (60 + n + 1)
        o = sorted(sc.items(), key=lambda x: (-x[1], -x[0]))[:limit]
        return {"hits": self._hits({"top": [d for d, _ in o], "scores": [x for _, x in o]})}

    def raw(
        self,
        text=(),
        any=(),
        none=(),
        regex=None,
        where=None,
        limit=10,
        count=False,
        by="",
        step=1,
        ignore_case=False,
        threads=None,
        rank="",
        fuzzy="",
        typos=1,
        typed=False,
        least=0,
    ):
        """typed: strings and expressions as a person types them, also found where the JSON of an event has them
        escaped; otherwise exactly the stored bytes. "regex_as_text": True in the answer says that no engine accepts
        the expression (it does not parse, not even as grep reads it), so it was searched as plain text. least: with
        rank, events with a lower value may be left out"""
        r = self.ix.ask(
            False,
            text,
            any,
            none,
            regex,
            where,
            limit,
            count,
            by,
            step,
            ignore_case,
            threads or self.threads,
            rank,
            fuzzy,
            typos,
            typed,
            _where,
            None,
            least,
        )  # front.hpp and py.cpp; None: something that they leave to the lines below
        return (
            self._raw(
                text,
                any,
                none,
                regex,
                where,
                limit,
                count,
                by,
                step,
                ignore_case,
                threads,
                rank,
                fuzzy,
                typos,
                typed,
                least=least,
            )[0]
            if r is None
            else r
        )

    def _raw(
        self,
        text,
        any,
        none,
        regex,
        where,
        limit,
        count,
        by,
        step,
        ignore_case,
        threads,
        rank,
        fuzzy,
        typos,
        typed,
        every=None,
        least=0,
    ):
        """raw() for all arguments, and what a snippet of its events shows. every: all events in ascending order
        (0) or the oldest so many, as {"ids", "regex_gave_up"}"""
        if step < 1:
            raise ValueError("step: at least 1")
        if fuzzy and ignore_case:
            raise ValueError("strings with typos are compared as they are: ignore_case does not go with them")
        enc = lambda x: x.encode() if isinstance(x, str) else x
        text = [text] if isinstance(text, (str, bytes)) else list(text)
        none = [none] if isinstance(none, (str, bytes)) else list(none)
        if typed:
            cl = [forms(x) for x in text] + ([[y for x in any for y in forms(x)]] if any else [])
            none = [y for x in none for y in forms(x)]
        else:
            cl = [[enc(x)] for x in text] + ([[enc(x) for x in any]] if any else [])
        cl = [[x for x in y if b"\xff" not in x and b"\xfa" not in x] or [NEVER] for y in cl]
        none = [x for x in map(enc, none) if _can(x)] if none else []
        implied = False
        prog = b""
        as_text = False
        if regex is not None:
            regex, how = read_as(regex.decode("utf-8", "surrogateescape") if isinstance(regex, bytes) else regex)
            as_text = how == "text"
            regex = typed_regex(regex) if typed else regex
            prog = (
                b""
                if os.environ.get("ILOGS_RX") == "4"
                else program(
                    regex.encode("utf-8", "surrogateescape"),
                    ignore_case,
                    ONE_BYTE if count or by or rank or every is not None else ONE_BYTE_NEWEST,
                )
            )
            if prog:
                implied = not cl  # the index finds the pieces itself
            else:
                c, plain, ic = literals(regex, self.ix, ignore_case)
                if ic and not ignore_case and cl:
                    c, plain = [], False  # (?i) in the expression, but not for the strings next to it
                elif ic:
                    ignore_case = True
                if [] in c:
                    c = [[NEVER]]  # a piece that occurs nowhere
                if plain and c:
                    cl += c
                    regex = None  # nothing but a choice of strings
                else:
                    implied = not cl
                    cl += c
        find = dict(
            regex=enc(regex) if regex is not None else b"",
            prog=prog,
            icase=ignore_case,
            any=cl[0] if cl and regex is None and not fuzzy else [],
            fuzzy=enc(fuzzy) if regex is None else b"",
            typos=typos,
        )
        q = (cl, [enc(x) for x in none], enc(regex) if regex is not None else None, ignore_case, implied, _where(where))
        if every is None:
            r = self.ix.query(*q, limit, count, by, step, threads or self.threads, rank, enc(fuzzy), typos, prog, least)
        else:
            ids, gave_up = self.ix.query_events(*q, threads or self.threads, enc(fuzzy), typos, prog, every)
            r = {"ids": ids, "regex_gave_up": gave_up}
        if as_text:
            r["regex_as_text"] = True  # no engine accepts the expression: it was searched as plain text
        return r, find

    def search(
        self,
        text=(),
        typed=True,
        any=(),
        none=(),
        regex=None,
        where=None,
        limit=10,
        count=False,
        by="",
        step=1,
        ignore_case=False,
        threads=None,
        rank="",
        fuzzy="",
        typos=1,
        snippet=None,
    ):
        """{"events": their number (None when not counted), "hits": [{"id", "source", "session", "line", "text"}],
        newest first}. "regex_as_text": True: the expression does not parse and was searched as plain text (see raw).
        With "regex_gave_up" the answer may lack so many events, which an expression with back
        references or atomic groups could not decide in the time that PCRE2 gets for a query (2 s;
        ILOGS_REGEX_SECONDS). A hit is a dict that reads "text" when it is first asked for (events have up to many
        MB). snippet: about so many bytes around the match as "snippet", and "match": from where to where it is in
        them (None: no condition on the text, or an expression that matches everywhere). The match of the expression,
        or else of the string with typos, or else of the first string; for an expression the first one to end, without
        parts that do not decide (such as .* at its end)"""
        a = (
            True,
            text,
            any,
            none,
            regex,
            where,
            limit,
            count,
            by,
            step,
            ignore_case,
            threads or self.threads,
            rank,
            fuzzy,
            typos,
            typed,
            _where,
            snippet,
        )
        r = self.ix.ask(*a)
        return self._shown(a) if r is None else r

    def _shown(self, a):
        """search() by way of _raw()"""
        (_, *q, threads, rank, fuzzy, typos, typed, _, snippet) = a
        r, find = self._raw(*q, threads, rank, fuzzy, typos, typed)
        sc = r["scores"]
        shown = {
            "events": r["events"] if r["events"] >= 0 else None,
            "hits": self.ix.hits(
                r["top"],
                [round(1 / (1 + math.exp(8 - c * 16 / 255)), 4) for c in sc] if rank in SCORES else sc,
                width=snippet or 0,
                **find,
            ),
            "plan": r["plan"],
        }
        if r["regex_gave_up"]:
            shown["regex_gave_up"] = r["regex_gave_up"]
        if r.get("regex_as_text"):
            shown["regex_as_text"] = True
        return shown

    def many(self, queries, threads=None, raw=False):
        """search() (raw: raw()) for a list of queries, dicts of its arguments, at the same time on `threads` threads
        (each query on one): the answers in the same order"""
        one = (
            lambda text=(), typed=not raw, any=(), none=(), regex=None, where=None, limit=10, count=False, by="", step=1, ignore_case=False, rank="", fuzzy="", typos=1, snippet=None: (
                not raw,
                text,
                any,
                none,
                regex,
                where,
                limit,
                count,
                by,
                step,
                ignore_case,
                1,
                rank,
                fuzzy,
                typos,
                typed,
                _where,
                snippet,
            )
        )
        q = [one(**x) for x in queries]
        return [
            r if r is not None else self._raw(*a[1:-2])[0] if raw else self._shown(a)
            for r, a in zip(self.ix.asks(q, threads or self.threads), q)
        ]

    def count(self, text=(), by="", typed=True, **kw):
        """Exact number of matching events, or their numbers per value of a field. A warning says when an expression
        could not be decided on some events (see search), and when it does not parse and was searched as plain text"""
        r = self.raw(text, limit=0, count=True, by=by, typed=typed, **kw)
        self._warn(r, "which are not counted")
        return (
            dict(sorted(r["groups"].items(), key=lambda x: -x[1] if isinstance(x[0], str) else x[0]))
            if by
            else r["events"]
        )

    @staticmethod
    def _warn(r, missing):
        """warnings for answers that are a bare number or array and so cannot say it themselves"""
        if r["regex_gave_up"]:
            warnings.warn(
                f"the regular expression took too long on {r['regex_gave_up']} events, {missing}",
                RuntimeWarning,
                stacklevel=3,
            )
        if r.get("regex_as_text"):
            warnings.warn(
                "no engine accepts the regular expression: it was searched as plain text", RuntimeWarning, stacklevel=3
            )

    def all_events(
        self,
        text=(),
        typed=True,
        any=(),
        none=(),
        regex=None,
        where=None,
        ignore_case=False,
        threads=None,
        fuzzy="",
        typos=1,
    ):
        """The numbers of all events of a query as one ascending numpy array, by the plan of a count. For tools that
        work on whole sets of events (audits); search() is tuned for the newest few"""
        r = self._raw(text, any, none, regex, where, 0, True, "", 1, ignore_case, threads, "", fuzzy, typos, typed, 0)[
            0
        ]
        self._warn(r, "which are left out")
        return r["ids"]

    def oldest(
        self,
        text=(),
        limit=10,
        typed=True,
        any=(),
        none=(),
        regex=None,
        where=None,
        ignore_case=False,
        threads=None,
        fuzzy="",
        typos=1,
    ):
        """The numbers of the oldest `limit` events of a query, oldest first, as a numpy array. Each segment is
        searched whole, the oldest first, until there are enough"""
        if limit < 1:
            raise ValueError("limit: at least 1")
        r = self._raw(
            text, any, none, regex, where, 0, True, "", 1, ignore_case, threads, "", fuzzy, typos, typed, limit
        )[0]
        self._warn(r, "which are left out")
        return r["ids"]

    def rank_raw(
        self, words, weights=None, exact=None, text=(), none=(), where=None, limit=10, threads=None, idf=(), floor=-1
    ):
        """words: whole words in any case, or with exact[i] a string as typed. idf: of each word, when these logs are
        a part of more (see "df" and "n" of the answer); floor: only higher scores count"""
        enc = lambda x: x.encode() if isinstance(x, str) else x
        text = [text] if isinstance(text, (str, bytes)) else list(text)
        none = [none] if isinstance(none, (str, bytes)) else list(none)
        w = [enc(x) for x in words]
        return self.ix.words(
            w,
            list(weights or [1.0] * len(w)),
            list(exact or [False] * len(w)),
            [[x if _can(x) else NEVER] for x in map(enc, text)],
            [x for x in map(enc, none) if _can(x)],
            _where(where),
            limit,
            threads or self.threads,
            list(idf),
            floor,
        )

    def _hits(self, r):
        return self.ix.hits(r["top"], [round(c, 3) for c in r["scores"]], first=True)

    def rank(self, query, **kw):
        """Best events for the words of a query (BM25, whole words in any case)"""
        return {"hits": self._hits(self.rank_raw(words(query), **kw))}

    def terms(self, events, most=25, sample=50):
        """(string, is a pair, weight): the words and pairs of neighboring words that say most about one or several
        events: in many of them, frequent there, rare in
        the logs, and in at least one other event. Pairs with more than 20,000 matches are left out: their events are
        not stored and take long to look up"""
        return self.ix.terms(
            [events] if isinstance(events, int) else list(dict.fromkeys(events))[:sample], most
        )  # terms.hpp

    def df(self, word):
        """events with this word, in any case"""
        return self.rank_raw([word], limit=0)["df"][0]

    def like_raw(self, events, limit=10, most=25, **kw):
        w = self.terms(events, most)
        ev = {events} if isinstance(events, int) else set(events)
        if not w:
            return {"top": [], "scores": [], "plan": "nothing rare enough", "terms": []}
        r = self.rank_raw(
            [x for x, _, _ in w], [z for _, _, z in w], [two for _, two, _ in w], limit=limit + len(ev), **kw
        )
        keep = [i for i, d in enumerate(r["top"]) if d not in ev][:limit]
        return {
            "top": [r["top"][i] for i in keep],
            "scores": [r["scores"][i] for i in keep],
            "plan": r["plan"],
            "terms": [x for x, _, _ in w],
        }

    def like(self, events, **kw):
        """Best matches for the words and pairs of words of one event, or for those that several examples share"""
        return {"hits": self._hits(self.like_raw(events, **kw))}
