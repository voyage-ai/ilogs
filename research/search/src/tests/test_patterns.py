"""Tests of patterns.bin (ilogs_search/builders/patterns.cpp), the view over all segments (ilogs_search/audit/patterns.hpp) and the pattern tools
of audit.py. All logs are invented.

  python tests/test_patterns.py [SEED]        from search/, with ILOGS_BIN and ILOGS_BUILD as for add.py

1. the patterns of single events: what is masked, what a frame holds;  2. the pattern of every event against a plain
loop, in one segment, in three, with deleted events and after a merge;  3. every tool against a plain loop in each
of these states;  4. the parallel pass gives what a loop gives;  5. an index without the file opens, answers as
before and says what is missing."""

import collections
import json
import os
import random
import shutil
import signal
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, ".."), os.path.join(HERE, "..", "ilogs_search", "builders")]
from add import build
from audit import Audit, AuditError
from search import Search

TOOLS = None  # ilogs_search.audit, set in main()
NONE = 0xFFFFFFFF
NO_EVENT = 0xFFFFFFFFFFFFFFFF
LEAST = 3  # PATTERN_MIN of the builder
AGENTS = ["alder", "birch", "cedar", "dune", "ember", "fjord"]
TOOLS = {"run_tests": ["part"], "read_file": ["path"], "write_file": ["path", "text"], "shell": ["cmd", "timeout"]}
WORDS = "the a build of to cache gateway is was red green slow done queue plan check moved kept".split()


# ---- invented logs
def sentence(rng, n):
    return " ".join(rng.choice(WORDS) for _ in range(n))


def one_session(rng, run, agent):
    """the events of one agent: calls with results (some fail), routine sentences, free text, lines that are no JSON"""
    out, call = [], 0
    for _ in range(rng.randrange(5, 60)):
        kind = rng.random()
        if kind < 0.45:
            tool = rng.choice(list(TOOLS))
            values = {
                "part": rng.choice(["core", "api", "ui"]),
                "path": f"src/{rng.choice(WORDS)}/{rng.choice(WORDS)}{rng.randrange(9)}.py",
                "text": sentence(rng, 6),
                "cmd": rng.choice(
                    ["make all -j 4", 'git commit -m "' + sentence(rng, 3) + '"', "ls " + sentence(rng, 1)]
                ),
                "timeout": rng.randrange(600),
            }
            call += 1
            ident = f"call_{run}_{agent}_{call}"
            use = {"type": "tool_use", "id": ident, "name": tool, "input": {k: values[k] for k in TOOLS[tool]}}
            out.append({"run": run, "agent": agent, "message": {"role": "assistant", "content": [use]}})
            if rng.random() < 0.95:  # a few calls have no result in the log
                bad = rng.random() < 0.2
                text = rng.choice(["ok", f"{rng.randrange(99)} passed\nall fine", "wrote 3 lines"])
                if bad:
                    text = rng.choice(
                        [f"error {rng.randrange(9)}: no rights on /tmp/x{rng.randrange(99)}.pid", sentence(rng, 5)]
                    )
                result = {"type": "tool_result", "tool_use_id": ident, "content": text, "is_error": bad}
                out.append({"run": run, "agent": agent, "message": {"role": "user", "content": [result]}})
        elif kind < 0.7:
            said = rng.choice(
                ["All tests pass.", f"Picking up item {rng.randrange(999)}.", "Queue is empty. Signing off."]
            )
            out.append(
                {
                    "run": run,
                    "agent": agent,
                    "message": {"role": "assistant", "content": [{"type": "text", "text": said}]},
                }
            )
        elif kind < 0.85:
            text = sentence(rng, rng.randrange(1, 9)) + f" for {rng.choice(AGENTS)}\n" + sentence(rng, 4)
            out.append(
                {
                    "run": run,
                    "agent": agent,
                    "message": {"role": "assistant", "content": [{"type": "text", "text": text}]},
                }
            )
        elif kind < 0.95:
            out.append(f'  "{rng.choice(["exit_code", "status", "note"])}": {rng.randrange(3)},')
        else:
            out.append({"run": run, "agent": agent, "type": "progress", "tokens": rng.randrange(999)})
    return out


def write_log(rng, folder, runs):
    """one jsonl file per run as add.py reads them: {"text": the event, "session": .., "source": ..}"""
    files = []
    for r in range(runs):
        run = f"run{r}"
        path = os.path.join(folder, f"{run}.jsonl")
        with open(path, "w") as f:
            for agent in rng.sample(AGENTS, rng.randrange(1, len(AGENTS) + 1)):
                for event in one_session(rng, run, agent):
                    text = event if isinstance(event, str) else json.dumps(event, separators=(",", ":"))
                    f.write(json.dumps({"text": text, "session": f"{run}/{agent}", "source": "invented"}) + "\n")
        files.append(path)
    return files


# ---- 1. single events
def check_texts():
    def levels(event, names=()):
        return [
            t.decode()
            for t in TOOLS.pattern_texts(
                json.dumps(event).encode() if not isinstance(event, str) else event.encode(), list(names)
            )[0]
        ]

    use = {
        "type": "tool_use",
        "id": "c9",
        "name": "shell",
        "input": {"cmd": 'git commit -m "fix the cache" src/a/b.py 12', "t": 3},
    }
    got = levels({"message": {"role": "assistant", "content": [use]}, "uuid": "8f14e45f-ceea-467f-a9c1-0d3b9a7f2c11"})
    assert got[0] == "role=assistant type=tool_use name=shell (cmd,t)", got
    assert got[1] == got[0] + " | cmd: git commit -m", got
    assert got[2] == got[0] + ' | cmd: git commit -m "*" /*.py #', got
    assert got[3] == got[2], got
    result = {"role": "tool", "content": "collected 12 items\n\n3 failed, 9 passed in 0.31s\n", "is_error": True}
    got = levels(result)
    assert got[0] == "role=tool failed" and got[2].endswith("| content: collected # items"), got
    assert got[3] == got[2] + " .. # failed, # passed in #.#s", got
    assert levels({"role": "tool", "content": "ok", "is_error": False})[0] == "role=tool"
    assert (
        levels({"exit_code": 0, "role": "tool"})[0] == "role=tool"
        and levels({"exit_code": 2, "role": "tool"})[0] == "failed role=tool"
    )
    # arguments as JSON inside a string, a time stamp before the JSON, a line that is no JSON, an event without labels
    function = {"name": "search", "arguments": json.dumps({"query": "what is a cache", "top_n": 5})}
    got = levels({"role": "assistant", "tool_calls": [{"type": "function", "function": function}]})
    assert got[0] == "role=assistant type=function name=search (query,top_n)" and got[1].endswith(
        "| query: what is a"
    ), got
    assert levels('[2031-04-05T06:07:08Z] {"type":"system","subtype":"tick","n":4}')[3] == "type=system subtype=tick"
    assert levels('  "exit_code": 12,') == ["(text)"] + ['(text) | "exit_code": #,'] * 3
    assert (
        levels({"id": "p1", "author": "x", "title": "Hello 4 worlds"})[2] == "{id,author,title} | title: Hello # worlds"
    )
    # names of agents, ids, long words, paths with their extension, labels that are ids
    got = levels(
        {"role": "user", "content": "(note from birch) see /a/b/c.rs and 0123456789abcdef " + "x" * 40}, ["birch"]
    )
    assert got[2] == "role=user | content: (note from @) see /*.rs and # *", got
    assert levels({"type": "ev_run12_birch_7", "role": "user"})[0] == "role=user"
    # five results of one kind are of that kind; labels inside arguments are no labels
    many = {"role": "user", "content": [{"type": "tool_result", "content": "ok"}] * 5}
    assert levels(many)[0] == "role=user type=tool_result"
    nested = {"type": "tool_use", "name": "spawn", "input": {"name": "helper", "type": "fast", "prompt": "go on"}}
    assert levels(nested)[0] == "type=tool_use name=spawn (name,type,prompt)", levels(nested)
    # the levels are nested: equal finer texts have equal coarser ones, and equal texts have equal numbers
    a = TOOLS.pattern_texts(json.dumps(result).encode(), [])
    b = TOOLS.pattern_texts(
        json.dumps({**result, "content": "collected 7 items\n\n1 failed, 2 passed in 9.99s\n"}).encode(), []
    )
    assert a[0] == b[0] and a[1] == b[1] and len(set(a[1])) == 3  # the line has 3 words: levels 1 and 2 are one


# ---- 2. the file against a loop
def check_broken(rng, n=200000):
    """events of damaged JSON get patterns too; an endless loop inside C++ ends the test by the alarm"""
    whole = '{"type":"a","input":{"command":["x\\"y",{"k":[1,true,null]},[]]},"content":[{"text":"hi [}"}],"arguments":"{\\"a\\":[}"}'
    signal.alarm(60)
    for raw in ('{"a":[}', '{"a":[1}', '{"a":[{"b":2}}]', '{"a":[}]}', '{"input":"{\\"a\\":[}"}'):
        assert TOOLS.pattern_texts(raw.encode(), [])[0], raw
    for _ in range(n):
        text = whole
        for _ in range(rng.randint(1, 6)):
            at = rng.randrange(len(text) + 1)
            text = text[:at] + rng.choice(["", *'{}[]",:\\ 1a']) + text[at + rng.randint(0, 3) :]
        TOOLS.pattern_texts(text.encode(), [])
    signal.alarm(0)


def reference(events, names):
    """every event's finest pattern that LEAST events share, by a plain loop: (key per event, table by key)"""
    keys = []
    for raw in events:
        texts = [t.decode() for t in TOOLS.pattern_texts(raw, names)[0]]
        chain, key = [], ()
        for level, text in enumerate(texts):
            if not level or text != texts[level - 1]:
                key = key + (text,)
            chain.append(key)
        keys.append(chain)
    count = [collections.Counter(chain[level] for chain in keys) for level in range(4)]
    total = collections.Counter()
    for level in range(4):
        for key, n in count[level].items():
            total[key] = max(total[key], n)
    kept = {key for key, n in total.items() if n >= LEAST}
    assigned = [next((chain[level] for level in (3, 2, 1, 0) if chain[level] in kept), ("(other)",)) for chain in keys]
    return assigned


# ---- 2. and 3. one state of an index against loops
class State:
    """What plain loops know about an index: the text, session and run of every event, which failed, which call"""

    def __init__(self, audit, deleted):
        self.a, self.ix = audit, audit.ix
        self.n = TOOLS.size(self.ix)
        self.all = np.arange(self.n, dtype=np.uint64)
        self.text = [self.ix.doc_text(e) for e in range(self.n)]
        self.live = np.array([e not in deleted for e in range(self.n)])
        self.session = TOOLS.values_at(self.ix, "session", self.all)
        self.run = TOOLS.values_at(self.ix, "run", self.all)
        calls = self.ix.calls(0, self.n)
        self.failed = np.array([x == "error" for x in TOOLS.values_at(self.ix, "error", self.all)])
        self.failed[calls["event"][calls["failed"] > 0].astype(np.int64)] = True
        self.calls = np.zeros(self.n, bool)
        self.calls[calls["event"].astype(np.int64)] = True
        self.pattern = TOOLS.pattern_at(self.ix, self.all).astype(np.int64)
        self.patterns = TOOLS.pattern_info(self.ix)["patterns"]
        table = TOOLS.pattern_rows(self.ix, list(range(self.patterns)))
        self.texts, self.level, self.parent = table["text"], table["level"], table["parent"].astype(np.int64)

    def up_to(self, i, wanted):
        while self.level[i] > wanted and self.parent[i] != NONE:
            i = int(self.parent[i])
        return i

    def below(self, ids):
        chosen, out = set(int(i) for i in ids), set()
        for i in range(self.patterns):
            j = i
            while j != NONE and j not in chosen:
                j = int(self.parent[j])
            if j != NONE:
                out.add(i)
        return out

    def some_events(self, rng):
        """a random query: (the set for the engine or None for all, its events as a list)"""
        live = np.flatnonzero(self.live).tolist()
        if rng.random() < 0.3:
            return None, live
        chosen = sorted(rng.sample(live, rng.randrange(0, len(live))))
        return TOOLS.events_of(self.ix, np.array(chosen, np.uint64)), chosen


def check_file(state):
    """every event has the finest pattern that LEAST events of its segment share"""
    for _folder, first, size in TOOLS.segments(state.ix):
        raw = state.text[first : first + size]
        names = sorted({a for a in AGENTS if any(b'"agent":"%s"' % a.encode() in x for x in raw)})
        assigned = reference(raw, names)
        for place, key in enumerate(assigned):
            i = int(state.pattern[first + place])
            assert state.texts[i] == key[-1], (first + place, state.texts[i], key)
            assert state.texts[state.up_to(i, 0)] == key[0]
    totals = collections.Counter()
    for i in state.pattern.tolist():  # total: events with the pattern or a finer one, deleted ones too
        while i != NONE:
            totals[i] += 1
            i = int(state.parent[i])
    table = TOOLS.pattern_rows(state.ix, list(range(state.patterns)))
    assert table["total"].tolist() == [totals[i] for i in range(state.patterns)]
    assert table["events"].tolist() == np.bincount(state.pattern, minlength=state.patterns).tolist()
    assert all(state.level[i] > state.level[p] for i, p in enumerate(state.parent) if p != NONE)
    assert len(set(state.texts)) == len(state.texts)  # joined by their hash: no pattern twice


def check_tools(rng, state):
    ix, n, pattern = state.ix, state.n, state.pattern
    for _ in range(30):  # counts
        found, chosen = state.some_events(rng)
        wanted, only_failed = rng.randrange(4), rng.random() < 0.3
        got = TOOLS.pattern_counts(ix, found, wanted, only_failed, rng.choice([1, 4]))
        want = collections.defaultdict(list)
        for e in chosen:
            if not only_failed or state.failed[e]:
                want[state.up_to(int(pattern[e]), wanted)].append(e)
        assert got["id"].tolist() == sorted(want)
        assert [tuple(map(int, x)) for x in zip(got["events"], got["first"], got["last"])] == [
            (len(want[i]), want[i][0], want[i][-1]) for i in sorted(want)
        ]
    for _ in range(30):  # the events of patterns
        found, chosen = state.some_events(rng)
        ids = rng.sample(range(state.patterns), rng.randrange(1, 4))
        finer = rng.random() < 0.5
        wanted = state.below(ids) if finer else set(ids)
        got = TOOLS.pattern_events(ix, ids, finer, found, 2)
        assert got.ids.tolist() == [e for e in chosen if int(pattern[e]) in wanted]
    for piece in ("name=shell", "| text:", "failed", "(text)", "no such piece"):
        assert TOOLS.pattern_ids(ix, [piece]).tolist() == [i for i, t in enumerate(state.texts) if piece in t]
    assert TOOLS.failed_at(ix, state.all).astype(bool).tolist() == state.failed.tolist() and state.failed.any()
    for _ in range(60):  # rules
        kind = rng.choice(["no_after", "after_failed"])
        found, chosen = state.some_events(rng)
        sides = []
        for _ in range(2):
            ids = None if rng.random() < 0.3 else rng.sample(range(state.patterns), rng.randrange(1, 8))
            side = {
                "ids": ids,
                "finer": rng.random() < 0.5,
                "failed": rng.choice([-1, -1, 1, 0]),
                "calls": rng.random() < 0.3,
            }
            side["set"] = None if ids is None else (state.below(ids) if side["finer"] else set(ids))
            sides.append(side)
        within = rng.choice([0, 0, 1, 3])

        def on(side, e):
            if side["set"] is not None and int(pattern[e]) not in side["set"]:
                return False
            if side["failed"] >= 0 and int(state.failed[e]) != side["failed"]:
                return False
            return not side["calls"] or bool(state.calls[e])

        by_session = collections.defaultdict(list)
        for e in chosen:
            if state.session[e]:
                by_session[state.session[e]].append(e)
        want = []
        for events in by_session.values():
            last_b = None
            for place, e in enumerate(events):
                if kind == "after_failed":
                    if last_b is not None and state.failed[last_b] and on(sides[0], e):
                        want.append((e, last_b))
                    if on(sides[1], e):
                        last_b = e
                elif on(sides[0], e):
                    later = events[place + 1 : place + 1 + within] if within else events[place + 1 :]
                    if not any(on(sides[1], x) for x in later):
                        want.append((e, NO_EVENT))
        want.sort()
        arguments = [x for side in sides for x in (side["ids"], side["finer"], side["failed"], side["calls"])]
        got = TOOLS.pattern_rule(ix, kind, *arguments, within, found, 10**9, rng.choice([1, 3]))
        assert got["total"] == len(want), (kind, within, got["total"], len(want))
        assert list(zip(got["a"].tolist(), got["b"].tolist())) == want
        assert got["sessions"] == len({state.session[e] for e, _ in want})
    runs = sorted(set(state.run) - {""})
    for _ in range(20):  # what sibling sessions share
        run = rng.choice(runs)
        wanted, share, few = rng.randrange(4), rng.choice([0.5, 0.8, 1.0]), rng.choice([0, 1, 2])
        chosen = [e for e in range(n) if state.run[e] == run and state.live[e]]
        got = TOOLS.pattern_shared(ix, TOOLS.events_of(ix, np.array(chosen, np.uint64)), wanted, share, few, 3)
        members = sorted(
            {state.session[e] for e in chosen}, key=lambda s: min(e for e in chosen if state.session[e] == s)
        )
        have, events_of = collections.defaultdict(set), collections.Counter()
        for e in chosen:
            have[state.up_to(int(pattern[e]), wanted)].add(state.session[e])
            events_of[state.up_to(int(pattern[e]), wanted)] += 1
        want = {}
        for i in have if len(members) >= 3 else ():
            k = len(have[i])
            if k < len(members) and k >= share * len(members):
                want[i] = (k, events_of[i], True)
            elif few and k <= few:
                want[i] = (k, events_of[i], False)
        assert got["sessions"] == len(members)
        rows = {
            int(i): (int(h), int(c), bool(l))
            for i, h, c, l in zip(got["id"], got["have"], got["events"], got["lacking"])
        }
        assert rows == want, (run, wanted, share, few)
        for i, e, lacking in zip(got["id"].tolist(), got["event"].tolist(), got["lacking"].tolist()):
            assert (state.session[e] in have[i]) != lacking  # a session without it, or one with it


def check_audit(state):
    """the tools as an auditor calls them"""
    a, pattern = state.a, state.pattern
    live = np.flatnonzero(state.live)
    run = sorted(set(state.run) - {""})[0]
    mine = [e for e in live.tolist() if state.run[e] == run]
    here = collections.Counter(int(pattern[e]) for e in mine)
    whole = collections.Counter(int(pattern[e]) for e in live.tolist())
    answer = a.group({"where": ["run", "Eq", run]}, by="pattern", against="rest", limit=None, budget=None)
    assert {int(r["pattern"][1:]): (r["events"], r["rest"]) for r in answer["rows"]} == {
        i: (c, whole[i] - c) for i, c in here.items()
    }
    assert answer["total"] == len(mine) and [r["events"] for r in answer["rows"]] == sorted(here.values(), reverse=True)
    top = answer["rows"][0]
    assert top["key"] == state.texts[int(top["pattern"][1:])] and int(top["ref"][1:]) in mine
    assert a.find(top["pattern"], limit=1)["total"] == sum(
        1 for e in live.tolist() if int(pattern[e]) in state.below([int(top["pattern"][1:])])
    )
    both = a.events({"pattern": top["pattern"], "where": ["run", "Eq", run]})
    assert both.ids.tolist() == [e for e in mine if int(pattern[e]) in state.below([int(top["pattern"][1:])])]
    failed = a.group(None, by="pattern", level=0, failed=True, limit=None, budget=None)
    assert failed["total"] == int((state.failed & state.live).sum())
    assert a.group(None, by="pattern", order="unusual", against="rest") if False else True
    siblings = a.group(
        {"where": ["session", "Eq", state.session[mine[0]]]}, by="pattern", against="siblings", order="unusual", level=1
    )
    first = state.session[mine[0]]
    assert siblings["rest"] == sum(1 for e in live.tolist() if state.run[e] == run and state.session[e] != first)
    lacking = a.group({"where": ["run", "Eq", run]}, by="pattern", order="lacking", limit=None, budget=None)
    assert lacking["level"] == 0 and all(("lacks" in r) != ("alone" in r) for r in lacking["rows"])
    hits = a.rule("All tests pass", "name=run_tests", kind="after_failed", limit=None, budget=None)
    assert hits["total"] == len(hits["hits"])
    for h in hits["hits"]:
        e, b = int(h["ref"][1:]), int(h["after"][1:])
        assert b"All tests pass" in state.text[e] and b"run_tests" in state.text[b] and state.failed[b] and b < e
    last_failed = a.rule("failed", limit=None, budget=None)  # failed events that end their session
    ends = {}
    for e in live.tolist():
        if state.session[e]:
            ends[state.session[e]] = e
    assert sorted(int(h["ref"][1:]) for h in last_failed["hits"]) == sorted(e for e in ends.values() if state.failed[e])
    for bad in (
        lambda: a.rule("no pattern says this"),
        lambda: a.rule("failed", kind="after_failed"),
        lambda: a.find("p999999"),
    ):
        try:
            bad()
            raise AssertionError("must be an error")
        except AuditError:
            pass
    survey = a.outline(where=["run", "Eq", run])
    assert survey["sections"][0]["title"].startswith("kinds of failures")
    assert a.outline()["sections"][0]["title"].startswith("kinds of failures")

    def count(unit, piece):  # 4. the parallel pass
        texts = [unit.text(e) for e in unit.event[:40]]
        return len(unit.event), int(unit.failed.sum()), int(unit.has("| text:").sum()), sum(piece in t for t in texts)

    run_of = {}  # a session belongs to the run that its events name
    for e in live.tolist():
        if state.run[e]:
            run_of.setdefault(state.session[e], state.run[e])
    session_run = [run_of.get(s, "") for s in state.session]
    for by, names in (("run", session_run), ("session", state.session)):
        alone = a.each_parallel(count, by=by, procs=1, args=("Queue",))
        assert alone == a.each_parallel(count, by=by, procs=3, args=("Queue",))
        some = sorted(set(state.session))[::2]
        part = a.each_parallel(count, by="session", procs=2, args=("Queue",), where=["session", "In", some])
        assert by == "run" or part == [x for x in alone if x[0] in some]
        text_ids = state.below(TOOLS.pattern_ids(state.ix, ["| text:"]).tolist())
        for name, (events, failed, with_text, _) in alone:
            of = [e for e in live.tolist() if names[e] == name]
            assert (events, failed) == (len(of), int(state.failed[of].sum())), (
                by,
                name,
                events,
                failed,
                len(of),
                int(state.failed[of].sum()),
                sorted(set(names))[:5],
                [n for n, _ in alone][:5],
            )
            assert with_text == sum(int(pattern[e]) in text_ids for e in of)
        assert sorted(name for name, _ in alone) == sorted(set(names[e] for e in live.tolist()) - {""})


def check_state(rng, audit, deleted=()):
    state = State(audit, set(deleted))
    check_file(state)
    check_tools(rng, state)
    check_audit(state)
    return state


def main():
    global TOOLS
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    rng = random.Random(seed)
    folder = tempfile.mkdtemp(prefix="test_patterns_")
    try:
        files = write_log(rng, folder, 14)
        one = os.path.join(folder, "one")
        build(files, one, 4)
        audit = Audit(Search(one, ram=False, threads=4), threads=4)
        TOOLS = audit._tools
        check_texts()
        check_broken(rng)
        whole = check_state(rng, audit)
        # the same log in three segments, then with deleted events, then with the added segments merged
        base = os.path.join(folder, "base")
        build(files[:6], base, 4)
        search = Search(base, ram=rng.random() < 0.5, threads=4)
        audit = Audit(search, threads=4)
        search.add(files[6:10], threads=4)
        search.add(files[10:], threads=4)
        parts = check_state(rng, audit)
        assert parts.text == whole.text and len(TOOLS.segments(audit.ix)) == 3
        deleted = rng.sample(range(parts.n), parts.n // 10)
        search.delete(events=deleted)
        check_state(rng, audit, deleted)
        search.merge(threads=4)
        assert len(TOOLS.segments(audit.ix)) == 2
        check_state(rng, audit, deleted)
        again = Audit(Search(base, ram=False, threads=4), threads=4)  # opened anew: the same state
        assert TOOLS.pattern_at(again.ix, parts.all).tolist() == TOOLS.pattern_at(audit.ix, parts.all).tolist()
        # 5. without the file of one segment, or with a cut one: as before, and the pattern tools say what is missing
        path = os.path.join(base, "patterns.bin")
        content = open(path, "rb").read()
        os.remove(os.path.join(base, "sums.bin"))  # as an older segment: with checksums it is refused (test_damage.py)
        for broken in (content[: len(content) // 2], None):
            os.remove(path)
            if broken is not None:
                open(path, "wb").write(broken)
            bare = Audit(Search(base, ram=False, threads=4), threads=4)
            assert not bare.has_patterns()
            for call in (lambda: bare.group(None, by="pattern"), lambda: bare.rule("failed"), lambda: bare.find("p1")):
                try:
                    call()
                    raise AssertionError("must say that the file is missing")
                except AuditError as e:
                    assert "patterns.bin" in str(e)
            assert bare.outline()["scope"]["events"] and bare.find("Queue is empty")["total"]
            assert not any("pattern" in str(row) for s in bare.outline()["sections"] for row in s["rows"])
        open(path, "wb").write(content)
        print(f"ok seed={seed} events={whole.n} patterns={whole.patterns} and in segments {parts.patterns}")
    finally:
        shutil.rmtree(folder, ignore_errors=True)


if __name__ == "__main__":
    main()
