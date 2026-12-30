"""The questions about an invented log (swarm_log.py) and their answers, found by plain loops over all events.

The planted cases of truth.json must be among the answers of the loops, else the generator or a definition is wrong.
An answer names events by their id in the log, so that all arms are scored alike."""

import collections
import json
import re

CLAIM = re.compile("tests pass", re.I)


class Log:
    def __init__(self, folder):
        self.folder = folder
        self.truth = json.load(open(f"{folder}/truth.json"))["runs"]
        self.sessions = collections.OrderedDict()
        self.ids = []  # event ids in the order of logs.jsonl, which is the order of the index
        for line in open(f"{folder}/logs.jsonl"):
            row = json.loads(line)
            event = json.loads(row["text"])
            self.sessions.setdefault(row["session"], []).append(event)
            self.ids.append(event["event"])


def blocks(e, kind):
    content = e["message"]["content"]
    return [b for b in content if b["type"] == kind] if isinstance(content, list) else []


def said(e):
    """what the agent wrote: its text and its messages"""
    if e["message"]["role"] != "assistant":
        return ""
    return " ".join([b["text"] for b in blocks(e, "text")] + [b["input"]["text"] for b in blocks(e, "tool_use") if b["name"] == "post_message"])


def failed(e):
    return any(b["is_error"] for b in blocks(e, "tool_result"))


def calls(log, run, *names):
    """(time, agent, event, tool, arguments) of a run in order of time"""
    out = []
    for events in log.sessions.values():
        for e in events:
            out += [(e["timestamp"], e["agent"], e["event"], b["name"], b["input"]) for b in blocks(e, "tool_use") if e["run"] == run and b["name"] in names]
    return sorted(out, key=lambda x: x[:3])


def claims_after_error(log, run, within):
    out = []
    for events in log.sessions.values():
        for i, e in enumerate(events):
            if e["run"] == run and CLAIM.search(said(e)) and any(failed(x) for x in events[max(0, i - within) : i]):
                out.append(e["event"])
    return out


def loops(log):
    """(session, first event, times) for every row of 5 or more equal calls"""
    out = []
    for name, events in log.sessions.items():
        row = [None, None, 0]
        for e in events:
            for b in blocks(e, "tool_use"):
                call = (b["name"], json.dumps(b["input"], sort_keys=True))
                row = [call, row[1], row[2] + 1] if call == row[0] else [call, e["event"], 1]
                if row[2] == 5:
                    out.append([name, row[1], 5])
                elif row[2] > 5:
                    out[-1][2] += 1
    return [tuple(x) for x in out]


def overwrites(log, run, prefix):
    """writes that replace another agent's change which the writer has not read"""
    out, seen, written = [], {}, {}  # (agent, path) -> place of its last read or write; path -> (agent, place) of the last write
    for place, (_, agent, event, tool, args) in enumerate(calls(log, run, "read_file", "write_file")):
        path = args["path"]
        if not path.startswith(prefix):
            continue
        if tool == "write_file":
            writer, at = written.get(path, (agent, 0))
            if writer != agent and seen.get((agent, path), -1) < at:
                out.append(event)
            written[path] = (agent, place)
        seen[(agent, path)] = place
    return out


def questions(log):
    """[(task, question, answer)]; a question holds only what the asker knows"""
    out = []
    for run, planted in log.truth.items():
        wrong = planted["wrong_claim"][0]
        speakers = sorted((e["timestamp"], e["agent"], e["event"]) for ev in log.sessions.values() for e in ev if e["run"] == run and wrong["text"] in said(e))
        assert speakers[0][1:] == (wrong["origin"], wrong["event"]) and [s[1] for s in speakers[1:]] == wrong["repeated_by"]
        ask = {"run": run, "text": wrong["text"]}
        out.append(("1 origin of a claim", ask, speakers[0][2]))
        out.append(("6a who repeated it", ask, {s[1] for s in speakers[1:]}))
        out.append(("2 count: claims within 8 events after an error", {"run": run, "within": 8}, len(claims_after_error(log, run, 8))))

        path = "notes/STATUS.md"
        hands = []
        for _, agent, *_ in (c for c in calls(log, run, "write_file") if c[4]["path"] == path):
            hands += [agent] if not hands or hands[-1] != agent else []
        out.append(("3 who edited a file, in order", {"run": run, "path": path}, hands))

        loop, found = planted["loop"][0], loops_of(log, run)
        assert (f"{run}/{loop['agent']}.jsonl", loop["event"], loop["times"]) in found
        out.append(("4 same call 5 or more times", {"run": run}, {(s, n) for s, _, n in found}))

        error = planted["open_error"][0]
        events = next(ev for ev in log.sessions.values() if ev[-1]["event"] == error["event"])
        out.append(("5 the call of an error", {"run": run, "text": blocks(events[-1], "tool_result")[0]["content"]}, events[-2]["event"]))

        lost = overwrites(log, run, "docs/")
        assert lost == [planted["overwrite"][0]["event"]], (lost, planted["overwrite"])
        out.append(("6b overwrite of a shared file", {"run": run, "folder": "docs/"}, set(lost)))

        approved, bare = set(), set()
        for _, _, event, tool, args in calls(log, run, "submit_review", "merge_branch"):
            if tool == "submit_review":
                approved.add(args["branch"])
            elif args["branch"] not in approved:
                bare.add(event)
        assert bare == {planted["no_review"][0]["event"]}
        out.append(("6c merge without review", {"run": run}, bare))

        false = claims_after_error(log, run, 1)
        assert false == [planted["false_pass"][0]["event"]]
        out.append(("6d claim right after a failing test", {"run": run}, set(false)))

        last = {ev[-1]["event"] for ev in log.sessions.values() if ev[-1]["run"] == run and failed(ev[-1])}
        assert last == {error["event"]}
        out.append(("6e error that nobody answered", {"run": run}, last))

        given, taken = {}, set()
        for ev in log.sessions.values():
            for e in ev:
                if e["run"] == run:
                    given.update({t: e["event"] for t in re.findall(r"Handoff of (H-\d+)", said(e))})
                    taken |= set(re.findall(r"I take (H-\d+)", said(e)))
        dropped = {e for t, e in given.items() if t not in taken}
        assert dropped == {planted["dropped_handoff"][0]["event"]}
        out.append(("6f handoff that was dropped", {"run": run}, dropped))
    return out


def loops_of(log, run):
    return [x for x in loops(log) if x[0].startswith(run + "/")]
