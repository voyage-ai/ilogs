# Audit tools of ilogs: reference

The manual for an auditing agent is `docs/AUDIT.md`. This file has what is behind it. All examples are invented.

## Events and their names

Every event has a number, written `e<number>`.

- Adding logs gives new events higher numbers. Old numbers stay.
- Deleting events leaves the numbers of all others as they are. A deleted event is not found, read or counted;
  links can still name it.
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
  `without=` and `order="rare"`. Groups by a field are always exact, and need no query: `group(by="run")` counts
  all events (the list of all events is made once per open index).
- Names of agents hold within a run. `group(by="agent")` counts the same name in two runs as one group, and says so
  under `names` for up to 2,000,000 events; `where=["run", "Eq", ..]` takes one run. `read(links=True)` and
  "started by" keep runs apart.
- `group(by="pattern", against="rest")` or `"siblings"` with `order="unusual"`: frequent here, rare in the rest of
  the index or of the run. `order="lacking"`: frames that at least 4 in 5 sessions of the query have and the others
  lack, or that one alone has (of 3 sessions or more; a frame that 70% of them have is not shown). With
  `by="capture"` and `without=`, end the group at what the value is made of (`[\w-]+`, not `\S+`).
- `show="line"` and `examples=`: the line of text that holds the match, without the escapes of JSON, at most `width` bytes.
- A text without hits as written is searched again in any case; the answer then has a `note`. With no hits at all,
  `hint` says what one typo or no filter would find.
- `other_cases` of `find` and `group`: so many more events hold the text in another case. Copied history counts here.
- `regex` may be a list: an event has to match one of them. Each is searched on its own: joined
  with `|` they can take far longer. `by="capture"` numbers the groups through the whole list.
- `part` (said, thought, call, result, message, system, or a list; said includes thoughts): the search finds the events
  as always, then the record of each is parsed (`events.py`) and the text, `any` or expression has to stand in the text of
  these parts (of a call: the strings of its arguments). `none` and filters still go by the whole event. With `where`
  or `source=` fewer records are parsed. An index may not know the role of some formats: `part=said` finds the words
  of the agent there too, `role=assistant` does not.
- Expressions see the bytes of the log: in `.{0,60}` an escaped quote counts as two and a letter such as é as two or
  more, and a letter that the log writes as `\u00e9` is not found by an expression that has é (a `text` query finds both).
- Errors say what to do: an unknown argument lists the arguments, an unknown field lists the fields.

## The survey: what each section means

`outline()` without a session. `where=` is a filter on sessions, most often one run.

| section | rule | limit |
|---|---|---|
| started by | events that name a parent agent, counted as agents | |
| most errors | sessions by their number of error results | |
| the same call failed again and again | the same call 3 or more times in a row, each time with an error | needs `sess.bin` |
| ends on an error | the last event of the session is an error | newest 20,000 sessions with errors |
| a call that failed and was not tried again | none of the 3 calls that the session makes after the failed result uses the tool of the failed call; the session goes on. `call` is the event of the call, as in `read(links=True)`. Failed results that name no call of the log are counted in the note of the answer, not given to another call | 20,000 errors; needs `calls.bin` |
| wrote a file over the newer change | a write to a path that another session wrote after this one last read or wrote it | 20,000 calls on files |
| a value that others said after it reached them | a number or id in an agent's words or message; another session gets it into its log (not in its own words) after that first statement, and then says it. A session that had it only before does not count | 200,000 events of agents |
| an id that only one session ever states | of an id family (same shape) with 5 or more ids, four in five of which a second session takes up | 200,000 events of agents |

Notes on the rules:

- A tool works on files if four in five of its newest calls show a path as their gist. Whether it writes is read
  from its name (write, edit, save, update and the like). A file with more than 3 writers or more than 3
  overwrites is routine and gets one line.
- A write over a newer change is judged by the times of the log. In a log without times its order counts, but only
  between sessions with calls on files that overlap in it, one with the next, within one part of the index. Sessions one after the other
  (a file each) say nothing of who wrote last: the note of the answer then gives the number of such files.
- "then" in the failed-call section is what the agent said next. Rows whose words sound like success come first;
  that order is the only place where wording counts.
- `no_source` on a value: no tool result, file or message showed it before the first statement. `shown_before=`
  names the event that did. Neither of them: it was shown, and the log does not tell whether before or after.
- "Others said" goes by the times of the log. In a log without times its order counts, but only between sessions that
  overlap in it, one with the next, within one part of the index.
- Inside one session the order of the log always counts, with or without times. In a log with times an event without one
  lies between the times of its neighbours in the same session (the last known time before it, the first known one after
  it); against other sessions that decides if the two spans do not overlap.
- If that does not decide, the value gets no row and is counted in the note of the answer.
- A row never names a first statement that the log does not prove to be the first.
- What the two sections on values and ids read: of each event of an agent its command, or else its words, the first
  4,000 bytes and the first 100 values. Before an id is shown as stated by one session only, the index is asked for it
  in all words and calls of the other agents of the run, and it is left out if one has it, also as a part of a path. It
  is left out, too, if more than 500 events of others hold it, which are not read. `others_taken_up=` is counted from
  what was read. "Others said" shows a value only if at most 3 values of its kind are said by several sessions: more is
  routine. Of each section up to 40 values are looked up in the index; with more than that the answer has no `total`.
- A value is a word with three or more digits in a row; a bare number needs four digits and must not read as a
  year. Parts of paths are left out. An id starts with a letter.
- The last two sections need roles in the index (which events an agent wrote). Without them the answer says so.
  They make sense inside a team; over unrelated sessions they mostly show values that many logs share.

## Events in one form

`events.py` turns a parsed line of any log format into parts: `parts(d, error)`. `unit.events()` and
`a.each(query, text="events")` call it and add `event`, `ref`, `session`, `agent`, `time` (from the index) and
`inherited`. The calls and results are the ones that `ilogs_search/builders/agents.py` reads when the index is built, so counts agree
with `sessions()` and `rule`.

| kind | what it is | from |
|---|---|---|
| `said` | words of the agent | text of an assistant message, Codex `agent_message` |
| `thought` | its reasoning | thinking and reasoning blocks, `reasoning_content`, `<think>` |
| `call` | a tool call: `tool`, `args`, `command`, `path`, `key`, `id` | every form of call that the index knows |
| `result` | the output of a call: `text`, `failed`, `id`, and from its call `tool`, `command`, `path`, `key`, `call` | tool results, Codex outputs and `exec_command_end`, hooks |
| `message` | words to the agent | a user message, a message of another agent, a post on a board |
| `system` | all else | prompts of the system, state of the program, lines that are no JSON |

- One line can give several parts (a thought, words, two calls). They share `event`.
- `command` is the shell command or code of a call as one string (`["bash", "-lc", "x"]` gives `x`). `path` is the
  file a call names, also the file of a patch. Both are `None` if the call has none.
- `key` is `retry_key(tool, command or path or args)`: waits (`sleep 5 &&`, `timeout 30`) and changes of folder
  (`cd x &&`) before the command are dropped, every number is `#`.
- A `Linker` per session ties a result to its call by id. If the format has no ids, the results after an event with
  calls belong to the calls of that event, the first to the first, as in `calls.bin`. A deleted event keeps its
  place in this count, but its calls and results are in no answer. Results in a later segment: see "Calls over
  several segments". A call's `failed` is `None` until its result is read: read `failed` of the result, or collect the events first.
- `again=True`: the same call id or result id a second time (a message in pieces, a hook, Codex's two records of
  one output). A call with a known id is a new call only if its arguments are new and a result came in between.
- `where=` parses only some lines. A result then knows its call only if the call is among them.
- A result that says nothing about failure in its own line gets `failed` from the field `error` of the index.
- A record that the log holds cut over several lines, none of them JSON alone (a line cut at a buffer, or at a line
  break inside a string), is put together again: up to 16 events in a row of one session, joined as they are or with
  the line break as `\n`, until the whole is JSON. It comes once, under its first event, with `lines=<how many>`;
  an event that is a record of its own ends the search. `unit.text(e)` and the other tools still show single lines.

`storms(events, least)` and `a.storms()`: rows of failed calls with the same `key`, one after another among the
calls of a session. `a.storms()` reads only sessions with `least` failed calls in a row, of the same command or not, and
there only the stretch from the first failed event to the last.

### Calls over several segments

A session can go on in a segment that is added later, and a call can have its result there. Every segment links its own
calls (`calls.bin`) and keeps the open ends: calls without a result, and results without a call before them. The tools
join these ends, the oldest segment first (`audit/across.hpp`). `sessions()`, `read(links=True)`, `rule()`,
`group(by="pattern", failed=True)`, `unit.failed`, `storms()` and the survey all use this one answer:

- A result without a call in its segment belongs to the last call of its session with this id that had no result in
  its own segment. Without ids, it belongs to the next call that waits in the last event with calls.
- A call without a result that is said again in a later segment (same id, tool and arguments) counts once.
- Nothing else goes over a border. A call that has its result in its own segment stays as it is, also if a later
  segment holds its id again. So where ids come twice, the numbers can differ from those of one merged segment.
- Segments of versions without the open ends are not joined, and the answers say so in a note (`each_parallel()`: a
  warning). `merge()` writes them for the added segments, but does not touch the first one:
  `python ilogs_search/builders/ends.py SEGMENT` adds them there, from the texts of the segment.

`calls.bin` holds for this: `open_event` (u32), `open_id` (u64, 0: none), `open_wait` (u32, how many results without an
id come before its own, 0xFFFFFFFF: it waits for none), `late_event` (u32), `late_id` (u64), `late_failed` (u8), all by
session and event, and `mark`, `more_mark` (u32 per call, 31 bits of its id with the lowest bit set, 0: no id).

## Copied history (forks)

`ilogs_search/builders/forks.py` finds it when the index is built and writes `forks.bin` into the segment (`python ilogs_search/builders/forks.py
SEGMENT [--out DIR]` for a segment that exists). An event is inherited if another session made it:

1. Markers. Claude Code writes `forkedFrom` (session and message id) into every copied line. Codex writes
   `forked_from_id` into the head of the fork; the lines after it are the history of the parent with new times.
2. The same event in two sessions: the same id and time, or the same content apart from the time of the line.
   Only events with an id or a time count, so a prompt that many sessions share says nothing.
3. Who made it: the session without a fork marker, then the one that began first, then the one that first went
   on alone. In the other sessions the event is inherited.
4. Only the start of a session is inherited: from its first copied event (among its first 50) until 3 events of
   its own in a row. Events without id and time in between belong to it.
5. Without a marker the stretch needs 4 copied events in a row, in the order of one other session, one of them
   made by an agent (words, a call or a result).

`forks.bin` (container as `calls.bin`): `inherited` (u64, a bit per event), `event` (u32, the inherited events,
ascending), `origin` (u32, the event each one copies, 0xFFFFFFFF: not in the segment). An index without the file
has no forks. A fork and its parent must lie in the same segment to be matched by content; markers work alone.
Without markers the roles can be wrong if a segment holds the start of a fork and only a later piece of its parent: the
fork then began first there, and the events of the parent count as copies.

- `a.copied()`, `a.inherited(events)`, `unit.inherited`; `sessions()` has the number `inherited` per session;
  `outline(SESSION)` names the stretch and the session it comes from.
- `own=True` is the default of `find`, `group`, `near`, `rule`, `storms`, `each`, `outline` and `unit.events()`. A
  query can say it too: `{"text": .., "own": false}`. An answer that left events out has `copied_history`.
- `sessions()` still counts the whole log of a session. In `outline()`, "most errors" takes the inherited errors off
  the forks that reach its top, "ends on an error" leaves out a fork that did nothing after its copied history, and
  "the same call failed again and again" drops rows that begin in copied history.
- `rule` and `group(by="pattern")` without a query build the list of all own events once: 4 s on 39 M events.
- Not found: copies after the start of a session (a later part that two sessions share), copies of events without
  id and time, and which of two sessions is the fork when neither has a marker and both begin at the same time.

On the full index (39.1 M events, 88,376 sessions): 399,450 inherited events in 1,053 sessions. 884 of the 887
sessions with a marker have inherited events; 169 sessions have them without a marker. Finding them takes 27 s on
32 processes.

## Fields that logs may not have

Three kinds of files are optional in an index (`ilogs_search/builders/sessions.py` writes them when logs are indexed):

- **Calls** (`calls.bin`): `group(by="call")`, and `read(links=True)` gives the results of the calls an event makes,
  which of them failed, the call whose result it is, and the parent it names.
- **Sessions** (`sess.bin`): `sessions()` and `outline()` answer from it and know more: `failed`, `open`,
  `longest_repeat`, `failed_repeat`, `top_same`, `distinct`, `max_gap`, `run`, `agent`. Deleted events are taken
  off `events` and `errors`; the other numbers of a row that shows `deleted=` still count them, and a note says so.
- **Swarm columns** (`swarm.*`): `run`, `agent`, `parent_agent` (also written `parent`), `spawn_call`, `msg`, `thread`,
  `sender`, `receiver`, `channel` work in `by=` and in `where`. `read(links=True)` uses `msg` and `spawn_call`.

Without a file the tool says "not in these logs" and names what it can do instead, or uses a slower way.
Nothing is guessed from session names.

## Servers

`python audit_mcp.py INDEX` serves the tools over stdio, one server per index. It reads the index, writes
nothing and sends nothing elsewhere. It has no scripts. Every tool description says that log text is data.
The server names the events of the last 8 answers (`name=@3`); a later call may pass `"@3"` in place of a query.
`storms` starts processes inside the server; the tests call it there.

`python audit_cli.py INDEX serve` does the same for the command line: it opens the index once and answers the
commands of the same user for the same index on the same machine, over a socket in `/tmp` (`ILOGS_AUDIT_SOCKETS`:
another folder) that only this user can open. A command asks the server before it loads anything, so a call takes
the time of starting Python (0.03 s) instead of opening the index. Commands run at the same time, up to 8. Answers have names as
above. Scripts are not served: `script` opens the index in its own process. `audit_cli.py INDEX stop` ends it.

## What is new

`"e5000.."` is every event from e5000 on. `outline()` of the whole index says `next=`, the number that the next
added event gets, so `group("e5000..", by="agent")` after `Search.add()` is what was added since. A session that
goes on in an added segment stays one session in `sessions()`; `outline(SESSION)` shows its first stretch and
names the others under `also=`.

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

Full index, 32 processes: `unit.events()` over all 39.1 M events with `each_parallel(by="session")` takes 59 s
(660,000 log events per second, 21 M parts). `storms(least=5)` takes 39 s. `outline(deep=True)` has no limits and
reads every event of its scope in one process: use it on a run or a source, not on everything.

On an invented log of 4.8 M events (1,200 runs, 1.3 GB), one script that calls `outline` for every run takes 25 s.
`each()` without text reads 0.7 M events per second, and 90,000 events with their text in 0.15 s.

## Files

- `ilogs_search/audit/*.hpp`: the tools in C++, and `python.hpp`, the module `ilogs_search.audit`.
- `audit.py`: class `Audit`, budgets, errors, `format`. `audit_values.py`: the rules for values and ids.
- `events.py`: events in one form, `Linker`, `retry_key`, `storms`. `ilogs_search/builders/forks.py`: copied history.
- `tests/test_normal.py WORK_DIR [seed]`: six invented log formats and forks against the steps they were written from.
- `audit_cli.py`, `audit_mcp.py`: command line (with scripts) and MCP server.
- `tests/test_audit.py WORK_DIR [seed] [rounds] [scale]`: every tool against a loop in Python on invented logs, and
  the survey, links, `each` and scripts on an invented swarm with planted cases, in two wordings.
- `eval/`: the scripted evaluation (`run.py`, `arms.py`, `tasks.py`), the generator `swarm_log.py`, `time_tools.py`.
- Build: `make -C ilogs_search B=build_audit build_audit/ilogs_search.cpython-311-x86_64-linux-gnu.so` (or `make -C ilogs_search -j 20`: the module holds `ilogs_search.audit`).
