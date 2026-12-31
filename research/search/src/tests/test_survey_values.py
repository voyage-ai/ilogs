"""outline(): the two sections on values, on small invented logs whose right answers are written here by hand.

  test_survey_values.py WORK

- an id "that only one session ever states": another session states it far behind the start of an event, behind many
  other values, or beside a command: no row. It has only a longer id, or the id in a field of the log: the row stays.
- a value "that others said after it reached them" in logs without times: judged inside a stretch of sessions that
  overlap, and a note counts what cannot be judged (one session after the other; two parts of the index)."""

import json
import os
import shutil
import sys

H = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [H + "/..", H + "/../ilogs_search/builders"]
from add import build  # noqa: E402
from audit import Audit, format  # noqa: E402
from search import Search  # noqa: E402

FILLER = "several plain words without any number at all "


def event(session, role, text, time=0, command=None, run="r", **fields):
    blocks = [{"type": "text", "text": text}] if text else []
    if command:
        blocks.append({"type": "tool_use", "id": "c1", "name": "shell", "input": {"command": command}})
    d = {"run": run, "agent": session, **fields, "message": {"role": role, "content": blocks}}
    if time:
        d["timestamp"] = f"2030-01-01T{time // 3600:02d}:{time // 60 % 60:02d}:{time % 60:02d}Z"
    return {"text": json.dumps(d), "session": f"{run}/{session}", "source": "made"}


def outline(work, name, *parts, **options):
    folder = f"{work}/{name}"
    os.makedirs(folder + "/new")
    for k, part in enumerate(parts):
        with open(f"{folder}/p{k}.jsonl", "w") as f:
            f.writelines(json.dumps({**e, "line": i}) + "\n" for i, e in enumerate(part))
    build(folder + "/p0.jsonl", folder + "/index", 2)
    search = Search(folder + "/index", new_dir=folder + "/new", threads=2)
    for k in range(1, len(parts)):
        search.add([f"{folder}/p{k}.jsonl"])
    answer = Audit(search, threads=2).outline(budget=10**5, **options)
    format(answer)
    sections = {x["title"][:12]: x for x in answer["sections"]}
    none = {"rows": [], "total": 0}
    return sections.get("a value that", none), sections.get("an id that o", none), answer["scope"].get("note", "")


def tickets(other, run="r", at=0):
    """ten tickets that a names and b takes up, and TICKET-1032, which a names; then what `other` gives"""
    log = []
    for n in [*range(2001, 2011), 1032]:
        at += 10
        log.append(event("a", "assistant", f"please take TICKET-{n} now", at, run=run))
        if n != 1032:
            log.append(event("b", "assistant", f"taking TICKET-{n} now", at + 5, run=run))
    return log + [event(who, role, text, at + 100 + i, command, run, **fields)
                  for i, (who, role, text, command, fields) in enumerate(other)]  # fmt: skip


def check_only_one(work):
    many = " ".join(f"item {n}" for n in range(30001, 30700))
    said = {
        "far": ("b", "assistant", FILLER * 400 + "TICKET-1032 is mine", None, {}),
        "after_many": ("b", "assistant", many + " TICKET-1032 is mine", None, {}),
        "beside_a_command": ("b", "assistant", "TICKET-1032 is mine", "make all", {}),
        "in_a_command": ("b", "assistant", "", FILLER * 400 + "\nTICKET-1032", {}),
        "start_of_line": ("b", "assistant", FILLER * 400 + "\nTICKET-1032.", None, {}),
    }
    for name, other in said.items():
        _, alone, _ = outline(work, "said_" + name, tickets([other]))
        assert not alone["rows"] and not alone["total"], (name, alone)
    not_said = {
        "nobody": [],
        "longer": [("b", "assistant", "TICKET-10321 and TICKET-1032-b, XTICKET-1032 and TICKET-1032_x", None, {})],
        "field": [("b", "assistant", "going on", None, {"gitBranch": "TICKET-1032"})],
        "seen": [("c", "user", "TICKET-1032 is open", None, {}), ("d", "user", "TICKET-1032-b is open", None, {})],
    }
    for name, other in not_said.items():
        _, alone, _ = outline(work, "not_said_" + name, tickets(other))
        rows = {x["key"]: x for x in alone["rows"]}
        row = rows.get("TICKET-1032")
        assert row and row["session"] == "r/a" and row["ref"] == "e20", (name, alone)
        assert row.get("seen_by") == (["r/c"] if name == "seen" else None), (name, row)
    # the same id in another run is another ticket
    taken = [("b", "user", "TICKET-1032", None, {}), ("b", "assistant", "TICKET-1032", None, {})]
    two = tickets([]) + tickets(taken, "s", 300)
    _, alone, _ = outline(work, "two_runs", two)
    rows = [x for x in alone["rows"] if x["key"] == "TICKET-1032"]
    assert [(x["session"], "seen_by" in x) for x in rows] == [("r/a", False)], alone


def check_repeated(work):
    first = lambda t=0: event("a", "assistant", "the limit is 7431 rows", t)
    seen = lambda t=0: event("b", "user", "a says: the limit is 7431 rows", t)
    again = lambda t=0: event("b", "assistant", "with a limit of 7431 rows it works", t)
    tool = lambda t=0: event("a", "user", "limit=7431", t)
    other = lambda who, t=0: event(who, "assistant", "going on", t)
    fields = lambda x: (x["ref"], x["key"], x["then"], x.get("no_source"), x.get("shown_before"))
    row = lambda section: [fields(x) for x in section["rows"]]

    value, _, note = outline(work, "timed", [first(10), seen(20), again(30), other("a", 40)])
    assert row(value) == [("e0", "7431", ["r/b"], True, None)] and "not known" not in note, (value, note)
    value, _, note = outline(work, "mixed", [other("b"), first(), seen(), again(), other("a")])
    assert row(value) == [("e1", "7431", ["r/b"], True, None)] and "not known" not in note, (value, note)
    value, _, note = outline(work, "source", [other("b"), tool(), first(), seen(), again(), other("a")])
    assert row(value) == [("e2", "7431", ["r/b"], None, "e1")], (value, note)
    value, _, note = outline(work, "chain", [other("b"), first(), seen(), other("c"), again(), other("a"), other("c")])
    assert row(value) == [("e1", "7431", ["r/b"], True, None)], (value, note)
    # nobody had it from another: said before it came, or never came
    value, _, note = outline(work, "alike", [other("b"), first(), again(), seen(), other("a")])
    assert not value["rows"] and "not known" not in note, (value, note)
    value, _, note = outline(work, "never_came", [first(), other("a")], [other("b"), again()])
    assert not value["rows"] and "not known" not in note, (value, note)
    # one session after the other; two parts of the index; one event without a time
    value, _, note = outline(work, "files", [first(), other("a"), other("b"), seen(), again()])
    assert not value["rows"] and "of 1 of the 1 values" in note and "no times" in note, (value, note)
    value, _, note = outline(work, "parts", [first(), other("a")], [other("b"), seen(), again()])
    assert not value["rows"] and "of 1 of the 1 values" in note and "no times" in note, (value, note)
    value, _, note = outline(work, "one_untimed", [first(), seen(20), again(30), other("a", 40)])
    assert not value["rows"] and "of 1 of the 1 values" in note and "some events have no time" in note, (value, note)
    # an event without a time lies between its neighbours in its session, whose order counts
    value, _, note = outline(work, "between", [other("a", 5), first(), other("a", 10), seen(20), again(30)])
    assert row(value) == [("e1", "7431", ["r/b"], True, None)] and "not known" not in note, (value, note)
    value, _, note = outline(work, "overlap", [other("a", 5), first(), other("a", 25), seen(20), again(30)])
    assert not value["rows"] and "of 1 of the 1 values" in note, (value, note)
    value, _, note = outline(work, "inside", [first(10), seen(), again(), other("a", 40), other("b", 50)])
    assert not value["rows"] and "of 1 of the 1 values" in note, (value, note)
    value, _, note = outline(work, "inside_after", [first(10), other("b", 15), seen(), again(), other("b", 50)])
    assert row(value) == [("e0", "7431", ["r/b"], True, None)] and "not known" not in note, (value, note)
    # the first statement of a session is the first in its log, also where only a later one has a time
    value, _, note = outline(work, "twice", [other("a", 5), first(), first(10), seen(20), again(30)])
    assert row(value) == [("e1", "7431", ["r/b"], True, None)], (value, note)
    # c may have said it before a
    value, _, note = outline(work, "two_first", [first(10), event("c", "assistant", "7431 rows"), seen(20), again(30)])
    assert not value["rows"] and "of 1 of the 1 values" in note, (value, note)


if __name__ == "__main__":
    shutil.rmtree(sys.argv[1], ignore_errors=True)
    os.makedirs(sys.argv[1])
    check_only_one(sys.argv[1])
    check_repeated(sys.argv[1])
    shutil.rmtree(sys.argv[1])
    print("ok")
