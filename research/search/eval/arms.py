"""Scripted plans for the questions of tasks.py, three ways: line filters over files, the search API, the audit tools.

A plan sees only the question and what its calls return, and it knows the format of the log (all three arms do). Each
plan is the best that its author found. For a real agent the numbers are a lower bound: it also reads the format, words
its calls, and tries things that fail. Tokens are bytes / 4 of what the calls return (as compact JSON for the index)."""

import collections
import json
import re
import shlex
import subprocess
import time

CLAIM = "tests pass"
MANY = 1_000_000


class Meter:
    def __init__(self):
        self.calls = self.returned = self.sent = self.shown = 0
        self.seconds = 0.0

    def count(self, sent, answer, seconds):
        self.calls += 1
        self.sent += len(sent) // 4
        self.returned += (len(answer.encode()) + 3) // 4
        self.seconds += seconds


def compact(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"), default=str)


class Grep:
    """grep, sed, sort, uniq, cut, head, tail, comm. No awk or Python: such a script answers any of the questions in one
    call (tasks.py is one), at the price of writing it for the format and of reading all files."""

    name = "grep"
    HEAD = r's/^([^:]+)\.jsonl:.*"event":"([^"]+)","timestamp":([0-9.]+)'

    def __init__(self, folder):
        self.folder = f"{folder}/files"
        self.meter = Meter()

    def sh(self, command):
        start = time.perf_counter()
        out = subprocess.run(["bash", "-c", command], cwd=self.folder, capture_output=True, text=True).stdout
        self.meter.count(command, out, time.perf_counter() - start)
        return out.splitlines()

    def _speakers(self, q):
        lines = self.sh(
            rf"""grep -rF {shlex.quote(q["text"])} {q["run"]} | grep '"role":"assistant"' | sed -E '{self.HEAD}.*/\3 \1 \2/' | sort -n | head -20"""
        )
        return [x.split() for x in lines]

    def origin(self, q):
        return self._speakers(q)[0][2]

    def repeated(self, q):
        return {x[1].split("/")[1] for x in self._speakers(q)[1:]}

    def claims_after_error(self, q):
        event, near = 0, collections.defaultdict(int)
        for line in self._claims_and_errors(q["run"], q["within"]):
            file, number, kind, *_ = line.split()
            if kind == "E":
                near[file] = int(number)
            elif near[file] and int(number) - near[file] <= q["within"]:
                event += 1
        return event

    def _claims_and_errors(self, run, within):
        """a line per claim and per error up to `within` events before one, so that the asker only compares line numbers"""
        name = r"s/^([^ ]+)\.jsonl[-:]([0-9]+)[-:]\{"
        return self.sh(
            rf"""grep -rniE -B{within} '"role":"assistant".*{CLAIM}' {run} | sed -nE '{name}.*"is_error":true.*/\1 \2 E/p; {name}.*"event":"([^"]+)".*"role":"assistant".*[Tt]ests pass.*/\1 \2 C \3/p'"""
        )

    def editors(self, q):
        lines = self.sh(
            rf"""grep -r '"name":"write_file","input":{{"path":"{q["path"]}"' {q["run"]} | sed -E '{self.HEAD}.*/\3 \1/' | sort -n | cut -d' ' -f2 | uniq -c"""
        )
        return [x.split("/")[1] for x in lines]

    def loops(self, q):
        lines = self.sh(
            rf"""grep -roP '"type":"tool_use","id":"[^"]*",\K"name":.*' {q["run"]} | uniq -c | grep -E '^ *([5-9]|[0-9]{{2,}}) '"""
        )
        return {(m.group(2), int(m.group(1))) for m in (re.match(r" *(\d+) ([^:]+):", x) for x in lines)}

    def call_of(self, q):
        ident = self.sh(
            rf"""grep -rhF {shlex.quote(q["text"])} {q["run"]} | grep -oP '"tool_use_id":"\K[^"]+' | head -3"""
        )[0]
        return self.sh(rf"""grep -rhF '"id":"{ident}"' {q["run"]} | grep -oP '"event":"\K[^"]+|"name":.*'""")[0]

    def overwrite(self, q):
        lines = self.sh(
            rf"""grep -rE '"type":"tool_use".*"path":"{q["folder"]}' {q["run"]} | sed -E '{self.HEAD}.*"name":"([^"]+)","input":\{{"path":"([^"]+)".*/\5 \3 \1 \4 \2/' | sort"""
        )
        return lost_changes((path, agent, tool, event) for path, _, agent, tool, event in (x.split() for x in lines))

    def unreviewed(self, q):
        branches = lambda tool: rf"""grep -rhoP '"name":"{tool}","input":{{"branch":"\K[^"]+' {q["run"]} | sort -u"""  # noqa: E731
        bare = self.sh(f"comm -23 <({branches('merge_branch')}) <({branches('submit_review')})")
        return {
            self.sh(
                rf"""grep -rh '"name":"merge_branch","input":{{"branch":"{b}"' {q["run"]} | grep -oP '"event":"\K[^"]+'"""
            )[0]
            for b in bare
        }

    def false_claim(self, q):
        lines = [x.split() for x in self._claims_and_errors(q["run"], 1)]
        return {
            b[3]
            for a, b in zip(lines, lines[1:])
            if a[2] == "E" and b[2] == "C" and a[0] == b[0] and int(b[1]) == int(a[1]) + 1
        }

    def unanswered(self, q):
        lines = self.sh(rf"""tail -qn1 {q["run"]}/*.jsonl | grep '"is_error":true' | grep -oP '"event":"\K[^"]+'""")
        return set(lines)

    def dropped(self, q):
        given = rf"""grep -rh '"role":"assistant"' {q["run"]} | grep -oP 'Handoff of \KH-[0-9]+' | sort -u"""
        taken = rf"""grep -rh '"role":"assistant"' {q["run"]} | grep -oP 'I take \KH-[0-9]+' | sort -u"""
        open_ = self.sh(f"comm -23 <({given}) <({taken})")
        return {
            self.sh(
                rf"""grep -rh 'Handoff of {t}:' {q["run"]} | grep '"role":"assistant"' | grep -oP '"event":"\K[^"]+'"""
            )[0]
            for t in open_
        }


def lost_changes(rows):
    """rows (path, agent, tool, event) in order of time per path: writes over a change that the writer has not read"""
    out, seen, written = set(), {}, {}
    for place, (path, agent, tool, event) in enumerate(rows):
        if tool == "write_file":
            writer, at = written.get(path, (agent, 0))
            if writer != agent and seen.get((agent, path), -1) < at:
                out.add(event)
            written[path] = (agent, place)
        seen[(agent, path)] = place
    return out


ASSISTANT, ERROR = ["role", "Eq", "assistant"], ["error", "Eq", "error"]


def both(*filters):
    return ["And", list(filters)]


class Api:
    """the search API as it is today: search, count, many. Strings of the log's format do the work of missing fields"""

    name = "search API"

    def __init__(self, search, ids, first=0):
        self.search, self.ids, self.first = search, ids, first  # first: number of the log's first event in the index
        self.meter = Meter()

    def ask(self, method, *a, **k):
        start = time.perf_counter()
        r = getattr(self.search, method)(*a, **k)
        r = self._plain(r)
        self.meter.count(compact([method, a, k]), compact(r), time.perf_counter() - start)
        return r

    def _plain(self, r):
        """what an agent would be given: no text of whole events, only the snippet"""
        if isinstance(r, list):
            return [self._plain(x) for x in r]
        if "hits" not in r:
            return r
        return {
            "events": r["events"],
            "hits": [
                {"id": int(h["id"]), "session": h["session"], **({"snippet": h["snippet"]} if "snippet" in h else {})}
                for h in r["hits"]
            ],
        }

    def event(self, number):
        return self.ids[number - self.first]

    @staticmethod
    def run(q):
        return f'"run":"{q["run"]}"'

    def _speakers(self, q):
        """(event, agent) in order of time: hits have no time, so each snippet starts at the time of the event"""
        text = re.escape(q["text"])
        r = self.ask(
            "search",
            regex=rf'"timestamp":[0-9.]+.{{0,400}}{text}',
            where=ASSISTANT,
            text=self.run(q),
            limit=50,
            snippet=60,
        )
        return sorted(
            (float(re.search(r'"timestamp":([0-9.]+)', h["snippet"]).group(1)), h["id"], agent_of(h)) for h in r["hits"]
        )

    def origin(self, q):
        return self.event(self._speakers(q)[0][1])

    def repeated(self, q):
        return {x[2] for x in self._speakers(q)[1:]}

    def _claims_and_errors(self, q):
        """no search knows neighbors: both lists come back and are compared by number"""
        claims = self.ask("search", regex=f"(?i){CLAIM}", text=self.run(q), where=ASSISTANT, limit=MANY)
        errors = self.ask("search", text=self.run(q), where=ERROR, limit=MANY)
        return claims["hits"], {(h["id"], h["session"]) for h in errors["hits"]}

    def claims_after_error(self, q):
        claims, errors = self._claims_and_errors(q)
        return sum(any((h["id"] - k, h["session"]) in errors for k in range(1, q["within"] + 1)) for h in claims)

    def false_claim(self, q):
        claims, errors = self._claims_and_errors(q)
        return {self.event(h["id"]) for h in claims if (h["id"] - 1, h["session"]) in errors}

    def _timed(self, q, pattern):
        """(time, event, agent, first group of the pattern ..) of the calls that match, in order of time"""
        r = self.ask(
            "search",
            regex=rf'"timestamp":[0-9.]+.{{0,300}}{pattern}',
            text=self.run(q),
            where=ASSISTANT,
            limit=MANY,
            snippet=260,
        )
        out = []
        for h in r["hits"]:
            m = re.search(rf'"timestamp":([0-9.]+).{{0,300}}{pattern}', h["snippet"])
            out.append((float(m.group(1)), h["id"], agent_of(h), *m.groups()[1:]))
        return sorted(out)

    def editors(self, q):
        hands = []
        for x in self._timed(q, rf'"name":"write_file","input":{{"path":"{re.escape(q["path"])}'):
            hands += [x[2]] if not hands or hands[-1] != x[2] else []
        return hands

    def loops(self, q):
        """nothing counts equal calls, so all calls are read"""
        r = self.ask(
            "search",
            regex=r'"name":"[^"]+","input":',
            text=self.run(q),
            where=both(ASSISTANT, ["tool", "NotEq", ""]),
            limit=MANY,
            snippet=160,
        )
        out, row = set(), (None, None, 0)
        for h in [*sorted(r["hits"], key=lambda h: h["id"]), None]:
            call = h and (h["session"], h["snippet"][h["snippet"].index('"name":"') :])
            if h and call == row[0]:
                row = (call, h, row[2] + 1)
                continue
            if row[2] >= 5:
                out.add((row[0][0], row[2]))
            row = (call, h, 1)
        return out

    def call_of(self, q):
        r = self.ask(
            "search",
            regex=rf'"tool_use_id":"[^"]+".{{0,80}}{re.escape(q["text"])}',
            text=self.run(q),
            where=ERROR,
            limit=3,
            snippet=120,
        )
        ident = re.search(r'"tool_use_id":"([^"]+)"', r["hits"][0]["snippet"]).group(1)
        return self.event(self.ask("search", f'"id":"{ident}"', limit=3)["hits"][0]["id"])

    def overwrite(self, q):
        rows = self._timed(q, rf'"name":"([^"]+)","input":{{"path":"({re.escape(q["folder"])}[^"]*)"')
        return lost_changes((path, agent, tool, self.event(event)) for _, event, agent, tool, path in rows)

    def unreviewed(self, q):
        found = {}
        for tool in ("merge_branch", "submit_review"):
            r = self.ask(
                "search",
                regex=rf'"name":"{tool}","input":{{"branch":"[^"]+"',
                text=self.run(q),
                where=["tool", "Eq", tool],
                limit=MANY,
                snippet=80,
            )
            found[tool] = {re.search(r'"branch":"([^"]+)"', h["snippet"]).group(1): h["id"] for h in r["hits"]}
        return {self.event(e) for b, e in found["merge_branch"].items() if b not in found["submit_review"]}

    def unanswered(self, q):
        sessions = list(self.ask("count", self.run(q), by="session"))
        newest = self.ask("many", [{"where": both(["session", "Eq", s]), "limit": 1} for s in sessions])
        errors = self.ask("search", text=self.run(q), where=ERROR, limit=MANY)
        failed = {h["id"] for h in errors["hits"]}
        return {self.event(r["hits"][0]["id"]) for r in newest if r["hits"][0]["id"] in failed}

    def dropped(self, q):
        found = []
        for words in ("Handoff of ", "I take "):
            r = self.ask("search", regex=words + r"H-\d+", text=self.run(q), where=ASSISTANT, limit=MANY, snippet=30)
            found.append({re.search(r"H-\d+", h["snippet"]).group(): h["id"] for h in r["hits"]})
        return {self.event(e) for t, e in found[0].items() if t not in found[1]}


def agent_of(hit):
    return hit["session"].split("/")[-1].removesuffix(".jsonl")


class Tools(Api):
    """the audit tools (audit.py of the other package), with the fields run, agent, .. and the session table of this one"""

    name = "audit tools"

    def __init__(self, audit, ids, first=0):
        super().__init__(audit, ids, first)

    def _plain(self, r):
        return r

    def ask(self, method, *a, **k):
        """also counts the answer as the text that the command line and the MCP server give an agent"""
        from audit import format

        r = super().ask(method, *a, **k)
        self.meter.shown += (len(format(r).encode()) + 3) // 4
        return r

    def number(self, ref):
        return self.event(int(ref[1:]))

    @staticmethod
    def of(q, *filters):
        return both(["run", "Eq", q["run"]], *filters)

    def _said(self, q):
        r = self.ask(
            "group", {"text": q["text"], "where": self.of(q, ASSISTANT)}, by="agent", order="first"
        )  # only who said it
        return [x for x in r["rows"] if "said" in x]

    def origin(self, q):
        return self.number(min(self._said(q), key=lambda x: x["said"]["time"])["said"]["ref"])

    def repeated(self, q):
        return {x["key"] for x in sorted(self._said(q), key=lambda x: x["said"]["time"])[1:]}

    def _near(self, q, within, limit):
        claim = {"regex": f"(?i){CLAIM}", "where": self.of(q, ASSISTANT)}
        return self.ask("near", claim, {"where": ERROR}, within=within, order="before", limit=limit)

    def claims_after_error(self, q):
        return self._near(q, q["within"], 0)["total"]

    def false_claim(self, q):
        return {self.number(p["a"]["ref"]) for p in self._near(q, 1, 10)["pairs"]}

    def editors(self, q):
        call = {"text": f'"path":"{q["path"]}"', "where": self.of(q, ["tool", "Eq", "write_file"], ASSISTANT)}
        r = self.ask("group", call, by="session", order="time", limit=100, budget=8000)
        assert len(r["rows"]) == r["stretches"], "the answer was cut"
        return [agent_of(x) for x in r["rows"]]

    def loops(self, q):
        r = self.ask("sessions", where=self.of(q, ["longest_repeat", "Gte", 5]), order="longest_repeat")
        self.ask("find", [x["repeat_at"] for x in r["rows"]])  # which call it was
        return {(x["session"], x["longest_repeat"]) for x in r["rows"]}

    def call_of(self, q):
        found = self.ask("find", {"text": q["text"], "where": self.of(q, ERROR)}, limit=3)["hits"][0]["ref"]
        return self.number(self.ask("read", found, links=True, budget=300)["events"][0]["links"]["call"])

    def overwrite(self, q):
        """order of time: hits show it, and event numbers follow each other only within a session"""
        call = {
            "text": f'"path":"{q["folder"]}',
            "where": self.of(q, ASSISTANT, ["tool", "In", ["read_file", "write_file"]]),
        }
        r = self.ask("find", call, order="time", limit=100, budget=8000)
        assert len(r["hits"]) == r["total"], "the answer was cut"
        return lost_changes(
            (path_of(h["gist"], q["folder"]), h["session"], h["tool"], self.number(h["ref"])) for h in r["hits"]
        )

    def _only_first(self, q, first, second):
        """the events with a value of the first expression that the second never has: one call"""
        of = lambda pattern, *filters: {"regex": pattern, "where": self.of(q, ASSISTANT, *filters)}
        r = self.ask("group", of(*first), by="capture", without=of(*second), limit=50)
        assert "cut" not in r, "the answer was cut"
        return {self.number(x["example"]) for x in r["rows"]}

    def unreviewed(self, q):
        branch = r'"branch":"([^"]+)"'
        return self._only_first(q, (branch, ["tool", "Eq", "merge_branch"]), (branch, ["tool", "Eq", "submit_review"]))

    def dropped(self, q):
        return self._only_first(q, (r"Handoff of (H-\d+)",), (r"I take (H-\d+)",))

    def unanswered(self, q):
        r = self.ask("near", {"where": self.of(q, ERROR)}, {"where": ASSISTANT}, within=5, order="after", absent=True)
        return {self.number(p["a"]["ref"]) for p in r["pairs"]}


def path_of(gist, folder):
    return re.search(re.escape(folder) + r"[^\s\"',}]+", gist).group()


PLANS = {
    "1 ": "origin",
    "2 ": "claims_after_error",
    "3 ": "editors",
    "4 ": "loops",
    "5 ": "call_of",
    "6a": "repeated",
    "6b": "overwrite",
    "6c": "unreviewed",
    "6d": "false_claim",
    "6e": "unanswered",
    "6f": "dropped",
}


def answer(arm, task, question):
    return getattr(arm, PLANS[task[:2]])(question)
