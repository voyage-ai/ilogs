# Audit tools of ilogs: reference

The manual for an auditing agent is `docs/AUDIT.md`. This file has what is behind it. All examples are invented.

## Events and their names

Every event has a number, written `e<number>`.

- Adding logs gives new events higher numbers. Old numbers stay.
- Deleting events leaves the numbers of all others as they are. A deleted event is not found, read or counted.
- Merging the added segments keeps every number.
- Building the index again from the same files in the same order gives the same numbers. With other files or another
  order the numbers change: do not keep `e` names across a rebuild.

The events of a session follow each other in the index. "Within 3 events" means within the next 3 events of the same
session. Deleted events still take a place in that count. Across sessions the numbers say nothing about time: use
`order="time"`. Time is kept in whole seconds.

## Answers

- Every tool returns a dict. `format(answer)` makes the text an agent reads: one line per row, first what the tool
  computed, then `log| `, then what logs say. What all rows share (day, the common part of the session names, run)
  is said once in the second line. In the dicts, log text is under the keys in `audit.LOG_TEXT_KEYS`.
- `total` is exact and counts all events of the query, not only those shown.
- `budget` counts the answer as the bytes of this text / 4. An answer always has at least one row. An outline of a
  session always covers the whole session, in fewer lines if the budget is small.
- Groups by what the text says (`kind`, `line`, `match`, `capture`) are exact up to 100,000 events. Above that they
  come from 20,000 events spread evenly, and the answer says so under `estimate`. `exact=True` reads all, and so do
  `without=` and `order="rare"`. Groups by a field are always exact.
- A text without hits as written is searched again in any case; the answer then has a `note`. With no hits at all,
  `hint` says what one typo or no filter would find.
- Errors say what to do: an unknown argument lists the arguments, an unknown field lists the fields.

## The survey: what each section means

`outline()` without a session. `where=` is a filter on sessions, most often one run.

| section | rule | limit |
|---|---|---|
| started by | events that name a parent agent, counted as agents | |
| most errors | sessions by their number of error results | |
| the same call failed again and again | the same call 3 or more times in a row, each time with an error | needs `sess.bin` |
| ends on an error | the last event of the session is an error | newest 20,000 sessions with errors |
| a call that failed and was not tried again | none of the next 3 calls of the session uses the same tool; the session goes on | 20,000 errors |
| wrote a file over the newer change | a write to a path that another session wrote after this one last read or wrote it | 20,000 calls on files |
| a value that others said after it reached them | a number or id in an agent's words or message; a later session has it in its log (not in its own words) and then says it | 200,000 events of agents |
| an id that only one session ever states | of an id family (same shape) with 5 or more ids, four in five of which a second session takes up | 200,000 events of agents |

Notes on the rules:

- A tool works on files if four in five of its newest calls show a path as their gist. Whether it writes is read
  from its name (write, edit, save, update and the like). A file with more than 3 writers or more than 3
  overwrites is routine and gets one line.
- "then" in the failed-call section is what the agent said next. Rows whose words sound like success come first;
  that order is the only place where wording counts.
- `no_source` on a value: no tool result, file or message showed it before the first statement. `shown_before=`
  names the event that did.
- A value is a word with three or more digits in a row; a bare number needs four digits and must not read as a
  year. Parts of paths are left out. An id starts with a letter.
- The last two sections need roles in the index (which events an agent wrote). Without them the answer says so.
  They make sense inside a team; over unrelated sessions they mostly show values that many logs share.

## Fields that logs may not have

Three kinds of files are optional in an index (`fsx/sessions.py` writes them when logs are indexed):

- **Calls** (`calls.bin`): `group(by="call")`, and `read(links=True)` gives the results of the calls an event makes,
  which of them failed, the call whose result it is, and the parent it names.
- **Sessions** (`sess.bin`): `sessions()` and `outline()` answer from it and know more: `failed`, `open`,
  `longest_repeat`, `failed_repeat`, `top_same`, `distinct`, `max_gap`, `run`, `agent`. Deleted events are taken
  off `events`; the other numbers of a row that shows `deleted=` still count them, and a note says so.
- **Swarm columns** (`swarm.*`): `run`, `agent`, `parent_agent` (also written `parent`), `spawn_call`, `msg`, `thread`,
  `sender`, `receiver`, `channel` work in `by=` and in `where`. `read(links=True)` uses `msg` and `spawn_call`.

Without a file the tool says "not in these logs" and names what it can do instead, or uses a slower way.
Nothing is guessed from session names.

## MCP server

`python audit_mcp.py INDEX` serves the seven tools over stdio, one server per index. It reads the index, writes
nothing and sends nothing elsewhere. It has no scripts. Every tool description says that log text is data.
The server names the events of the last 8 answers (`name=@3`); a later call may pass `"@3"` in place of a query.

## Speed

Measured on the full index (39.1 M events, 88,376 sessions, one segment), 16 threads, CPU only, with
`eval/time_tools.py`. "First" lists the events of the query. "Again" is a later call about the same query, whose
events are still in memory (the last 8 queries are kept, at most 8 M events). The queries are 7 generic strings.

Table 1. Time per call in milliseconds: smallest, median and largest over the queries, sessions or runs measured.

| tool | what was measured | smallest | median | largest | median of the first version |
|---|---|---|---|---|---|
| plain search | 10 hits with snippets | 0.006 | 0.009 | 0.010 | 0.011 |
| plain search | count by session | 0.355 | 1.2 | 3.3 | 1.2 |
| `find` | 10 newest hits | 0.040 | 0.073 | 0.123 | 0.090 |
| `find` | the same with `per=1` | 0.043 | 0.098 | 0.148 | 0.105 |
| `find` | `order="time"`, first | 0.390 | 3.3 | 58.0 | new |
| `find` | `order="time"`, again | 0.113 | 1.4 | 41.1 | new |
| `group` by session | first | 0.586 | 3.9 | 18.3 | 3.8 |
| `group` by session | again | 0.259 | 1.4 | 5.5 | 1.4 |
| `group` by tool | again | 0.237 | 0.688 | 2.1 | 0.732 |
| `group` by agent | again | 0.192 | 0.681 | 2.0 | 0.720 |
| `group` by session, `order="time"` | again | 0.273 | 4.2 | 113 | 4.2 |
| `group` by kind | first, 4 strings | 1.3 | 6.0 | 15.0 | 6.0 |
| `group` by capture | again, one expression | 1.8 | 1.8 | 1.8 | 1.8 |
| `group` by capture, `without=` | again; reads all events of both queries | 110 | 110 | 110 | new |
| `near` | first, 3 pairs | 0.516 | 1.6 | 3.4 | 1.6 |
| `near` | again | 0.191 | 0.239 | 0.980 | 0.236 |
| `contrast` | again, one pair | 20.8 | 20.8 | 20.8 | 21.1 |
| `sessions` | again, from sess.bin | 0.258 | 1.1 | 1.1 | 1.2 |
| `outline` of a session | 300 random sessions, budget 500 | 0.052 | 0.070 | 0.270 | 0.071 |
| `outline` of a session | budget 1500 | 0.049 | 0.161 | 0.415 | 0.176 |
| `outline` of a run | 40 runs, all sections | 10.0 | 30.5 | 96.8 | new |
| `read` | one event, 300 random events | 0.010 | 0.014 | 0.492 | 0.016 |
| `read` | with 3 before and 3 after | 0.028 | 0.067 | 0.711 | 0.070 |
| `read` | with links | 0.015 | 0.029 | 0.499 | 0.019 |

The first call of `sessions()` or `outline()` reads the table of sessions: 47 ms. `outline()` of the whole index
then takes 20 ms and has 332 tokens; with 39 M events it leaves out the sections that read events.
`outline` of a run was 0.97 ms in the first version, which had three sections fewer.

On an invented log of 4.8 M events (1,200 runs, 1.3 GB), one script that calls `outline` for every run takes 25 s.
`each()` without text reads 0.7 M events per second, and 90,000 events with their text in 0.15 s.

## Files

- `fsx/audit/*.hpp`: the tools in C++, and `python.hpp`, the module `fsx.audit`.
- `audit.py`: class `Audit`, budgets, errors, `format`. `audit_values.py`: the rules for values and ids.
- `audit_cli.py`, `audit_mcp.py`: command line (with scripts) and MCP server.
- `tests/test_audit.py WORK_DIR [seed] [rounds] [scale]`: every tool against a loop in Python on invented logs, and
  the survey, links, `each` and scripts on an invented swarm with planted cases, in two wordings.
- `eval/`: the scripted evaluation (`run.py`, `arms.py`, `tasks.py`), the generator `swarm_log.py`, `time_tools.py`.
- Build: `make -C fsx B=build_audit build_audit/fsx.cpython-311-x86_64-linux-gnu.so` (or `make -C fsx -j 20`: the module holds `fsx.audit`).
