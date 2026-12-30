# Search over agent logs

ilogs search: an exact index over the events of AI-agent logs, on CPUs only. It finds any byte string, regular
expressions, strings with typos and whole words, with filters on the fields of an event, and returns the newest
events, their exact number, or numbers per value of a field. `src/search.py` is the API; its docstring lists the queries.
Results: `reports/01_exact_search.html` (written by `src/reports/report_01.py`), the plan `reports/00_plan.html` (`report_00.py`)
and the post `index.html` (`post.md`, `post.py`).

## Layout

All code is in `src/`; the paths below start there. `docs/` (guides), `reports/` (pages) and `results/` (measured numbers) are
next to it. Commands are run in `src/`.

- `search.py`: the Python API (`Search`): arguments, segments, results. `rxparse.py`: strings and expressions as typed
  (the forms of a typed string, an expression to the program of the engine, an expression that does not parse).
- `serve.py`: one search over the segments of many machines: the program that each of them runs, and `Cluster`, which
  answers as `Search` does and names the pieces that no machine answered for. The servers and the merging are in
  `ilogs_search/serve.hpp`, the workers that all segments of a machine share in `ilogs_search/workers.hpp`, what each
  of them does in `ilogs_search/python/work.hpp`; what an
  opened segment needs in memory is in its file `open.bin` (`ilogs_search/index/shelf.hpp`).
  `scripts/bench_serve.py` times up to 1000 servers with simulated searches.
- `audit.py`: tools for an agent that audits logs (`Audit`), with `audit_values.py`, `audit_cli.py` and
  `audit_mcp.py`; `docs/AUDIT.md` is their guide. `events.py` gives
  scripts the same events for every log format; `ilogs_search/builders/forks.py` finds copied history and `ilogs_patterns` groups events by
  message pattern. `eval/` invents the log of a swarm and measures the tools.
- `ilogs_search/`: the engine (C++17, one Python module `ilogs_search`) and, in `builders/`, the programs that make an index.
  - `core/`: what everything uses. `types.hpp`, `switches.hpp` (every `ILOGS_*` switch of the engine, and
    the parameters tests set), `costs.hpp` (the planner's time estimates), `files.hpp` (files in memory), `crew.hpp`
    (the threads of a query), `cache.hpp`.
  - `index/`: one header per index file, each with the layout of its file. `shard.hpp` is the text index of a segment
    (rows of a string, their places and events, text of an event) on top of `header.hpp`, `bwt.hpp`, `marks.hpp`,
    `text.hpp`, `tables.hpp`, `starts.hpp`, `tree.hpp`, `anchors.hpp`, `rows.hpp` and `listed.hpp` (for an index on a disk); `strings.hpp` searches many
    strings at a time. `grams.hpp`, `sets.hpp`, `shapes.hpp`, `near.hpp`, `words.hpp` and `typos.hpp` are the further
    tables of a segment, `catalog.hpp` says which segments a search over many can skip, and `ranks.hpp` the
    highest score that a word can give in each; `fields.hpp`, `names.hpp`, `runs.hpp`, `swarm.hpp` and `sessions.hpp` read the fields of the events and
    the tables of sessions and calls.
  - `query.hpp` and `query/`: queries on one segment. `query.hpp` only includes the parts:
    - `ask.hpp` (`Query`, `Out`), `filter.hpp` (the filter on fields, deleted events), `needle.hpp`, `classes.hpp`
      (numbers of events per class, `counts.bin`), `record.hpp` (what a frequent string has there),
      `scratch.hpp` (memory of a query), `variants.hpp` (spellings), `edits.hpp` (strings one edit away).
    - `runner.hpp`: `Runner`, one query on one segment: its state and the declaration of every step. `run.hpp`: which
      way a query takes, as stages that each may give the answer.
    - `routes/`: ways to the events of the text condition. `rows.hpp` (the rows of the strings), `lists.hpp` with
      `gate.hpp` and `newest.hpp` (the lists of 3-byte pieces, newest first, in turns with the rows), `typos.hpp`
      with `fuzzy.hpp` (strings with typos), `meet.hpp` (the newest events with several strings).
    - `answers/`: ways from events to the answer. `counts.hpp` (exact numbers and numbers per value, from sets and
      classes), `scored.hpp` (highest score first). `rank.hpp` and `terms.hpp` rank by words.
    - `regex/`: expressions. `front.hpp` (as typed), `pcre.hpp` (PCRE2 with a limit in steps), `automata.hpp`,
      `cover.hpp` (the rows of every string an expression can match), `rows.hpp` and `order.hpp` (Runner's steps
      for them), `zones.hpp` and `turns.hpp` (candidates zone by zone, the ways in turns), `looks.hpp`
      (lookarounds), `shapes.hpp` and `scan.hpp` (shapes of words, where a match can start), `literals.hpp`,
      `fixed.hpp`, `exact.hpp` (back references and atomic groups), `local.hpp` (which of the two decides an event).
  - `audit/`: the module `ilogs_search.audit`, the audit tools in C++ (sets of events, groups, outlines, links between
    agents); see `docs/AUDIT_REFERENCE.md`.
  - `python/` and `py.cpp`: the Python module. `index.hpp` (the segments of an index), `strings.hpp` (plain strings),
    `filters.hpp`, `queries.hpp`, `args.hpp`, `results.hpp`, `hits.hpp` (a hit that reads its text when asked),
    `catalogs.hpp` (which segments to ask, without opening them: `Catalog` of `search.py`).
  - `builders/` (`builders.hpp` and `events.hpp` are shared): `build2.cpp` writes the text index and the event of every row
    (`rows_table.hpp`; `rows.cpp` does only that). `phrases.hpp` puts the suffixes of the text in order by sorting its
    distinct phrases only (`strsort.hpp` sorts strings), and what long runs of one byte have in common only once;
    `prefixes.hpp` reads the frequent strings off that order for `heavy` and `starts`. `heavy.cpp` goes through
    the events of all rows once (`row_pass.hpp`) and writes what is counted or listed per frequent string or value of a
    field (`counts_file.hpp`, `sets_file.hpp`, `near_file.hpp`, `listed_file.hpp`). One program per file for the rest: `qtab`, `anchor`,
    `ztext`, `words`, `grams`, `starts`, `shapes`, `patterns`, `peaks`, `route`, `ranks`, `typos`; `scores.cpp` looks up the
    classifiers' n-grams for `scores.py`. `sets.cpp` only checks its file. `compact.cpp` and `embed.cpp` are for
    indexes of before. `totals.cpp` writes the table of counts over many segments (`Search.tabulate`). `add.py` is the
    recipe: it runs the builders on new log files, each as soon as the files it reads are there, with `prepare.py`
    (jsonl to text, offsets and metadata), `fields.py` and `scores.py`. For small batches these three run in a process
    that stays for the next batch (`helper.py`); what the last two find for a prepared part is kept next to it
    (`PART.fields`, `PART.scores`) for later merges. `segments.py` builds a list of segments on one
    machine, one per socket at a time, and goes on after a stop. A segment holds its text (`text.bin`) and can be moved;
    the prepared parts are only read again by a merge. `base.cpp` and `evunique.cpp` are for the report.
- `tests/`: every test compares with brute force over the stored text. `test_query.py`, `test_counts.py`,
  `test_gaps.py` (an answer that lacks something says so), `test_exact.py` (`exact.hpp` against Python's `re`), `test_taken.py` (counts under filters of expressions that are one piece), `test_listed.py`, `test_newest.py`, `test_together_sets.py`, `test_filter.py`, `test_writers.py` (adding and deleting during a merge), `test_odd_logs.py` (unusual log lines), `test_lines.py` (expressions and strings on events with several lines), `test_ends.py` (expressions that match at the end of an event without a byte, or with `\Z`), `test_two_writers.py` (two programs that change one index), `test_stale.py` (nothing kept from before a change is used after it), `test_empty_last.py` (logs whose last event is empty), `test_between.py` (lines that start or end between two pieces of an expression), `test_missing.py`, `test_names.py`, `test_same_shape.py` (fields that some logs lack, odd names, logs that look the same), `test_groups.py` (back references), `test_turns.py`, `test_random.py` (drawn searches and changes against brute force), `test_handover.py` (a search that one thread begins and all threads finish), `test_failed.py` (changes that fail leave all as it was), `test_long.py` (builds of long runs of one byte), `test_words.py`, `test_regex.py`, `test_backref.py`, `test_front.py`, `test_rxorder.py`, `test_break.py`, `test_add.py`, `test_writers.py` (logs added and deleted while a merge runs),
  `test_routes.py` and `test_ranks.py` test the
  API; `test_text_index.py`, `test_anchor.py`, `test_batch.py`, `test_events.py`, `test_htree.py` and `test_typed.py` the
  plain string functions.
- `scripts/`: benchmarks (`bench_*.py`), evaluations (`eval_*.py`, `rx_*.py`), the corpus (`agent_*.py`) and the Slurm
  jobs of the reports (`run_*.sbatch`, `dev_*.sbatch`); the reports name the ones that made each number.
- `reports/`: the programs that write the reports and the post from `results/`. `scripts/old/`: jobs of earlier versions.

## Build, test, format

    make -C ilogs_search -j 20                      # ilogs_search/build: the module and the builders
    ILOGS_BUILD=build ILOGS_BIN=build python tests/test_query.py INDEX 150

An index is opened by the version that built it: after an update that changes the files (v14 does), build the index again from
the logs with `builders/add.py`; a wrong version is refused with a message.
An index of v14 that was built before 30 December 2026 from logs with forks of forks needs its file about copied history again:
`python ilogs_search/builders/forks.py SEGMENT` for every folder with a `hdr.bin`, in the index and in its folder of
new segments.

Segments that are built apart need the same mean of
bytes per event (`--mean` of `segments.py`), as rankings only compare segments with the same value. Servers and their clients
(`serve.py`) must be updated together. Make a plan with `serve.with_states`, and a new one after `add` or `merge` in one of its
folders: servers and clients with different plans do not answer each other. `serve.with_ranks` and `serve.with_routes` make
one file for all segments of a plan.

The Makefile names the checkouts of libsais and zstd it needs. C++ is formatted with `src/ilogs_search/.clang-format`, Python with
`src/ruff.toml` (both 120 columns).
