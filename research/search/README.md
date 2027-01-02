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
  `ilogs_search/board.hpp` is the memory that a server shares with its workers. A segment that is damaged on one machine is
  asked of another one, and `check_days` in the plan (30) says in how many days a server compares all its files with their
  checksums. `scripts/bench_serve.py` times up to 1000 servers with simulated searches.
- `audit.py`: tools for an agent that audits logs (`Audit`), with `audit_values.py`, `audit_cli.py` and
  `audit_mcp.py`; `docs/AUDIT.md` is their guide. `events.py` gives
  scripts the same events for every log format; `ilogs_search/builders/forks.py` finds copied history and `ilogs_patterns` groups events by
  message pattern. `eval/` invents the log of a swarm and measures the tools.
- `ilogs_search/`: the engine (C++17, one Python module `ilogs_search`) and, in `builders/`, the programs that make an index.
  - `core/`: what everything uses. `types.hpp`, `switches.hpp` (every `ILOGS_*` switch of the engine, and
    the parameters tests set), `costs.hpp` (the planner's time estimates), `files.hpp` (files in memory), `crew.hpp`
    (the threads of a query), `cache.hpp`, `format.hpp` (the number of the format of an index, to be raised with every change of
    a file), `sums.hpp` (checksums of all files) and `disk.hpp` (pages read from a disk, compared with them), `ends.hpp` (how a
    program ends after an error), `lock.hpp` (locks that survive a fork), `array.hpp`.
  - `index/`: one header per index file, each with the layout of its file. `shard.hpp` is the text index of a segment
    (rows of a string, their places and events, text of an event) on top of `header.hpp`, `bwt.hpp`, `marks.hpp`,
    `text.hpp`, `tables.hpp`, `starts.hpp`, `tree.hpp`, `anchors.hpp`, `rows.hpp` and `listed.hpp` (the frequent strings, in
    order; `starts.hpp` says where some of them are in it); `strings.hpp` searches many
    strings at a time. `grams.hpp`, `sets.hpp`, `shapes.hpp`, `near.hpp`, `words.hpp` `typos.hpp` and `longest.hpp` (the longest
    run of each kind of byte in an event) are the further tables of a segment, `places.hpp` a short form of their sets, `catalog.hpp` says which segments a search over many can skip, and `ranks.hpp` the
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
      (lookarounds), `reach.hpp` (how far a match can go from one of its pieces), `known.hpp` (pieces in order, without the text),
      `longest.hpp` (long runs of one kind of byte), `best.hpp` (the matches with the highest scores), `texts.hpp` (candidates
      whose texts are on a disk), `shapes.hpp` and `scan.hpp` (shapes of words, where a match can start),
      `gaps.hpp` (repeats with a large count, 64 bytes at a time), `literals.hpp`,
      `fixed.hpp`, `exact.hpp` (back references and atomic groups), `local.hpp` (which of the two decides an event).
  - `audit/`: the module `ilogs_search.audit`, the audit tools in C++ (sets of events, groups, outlines, links between
    agents); see `docs/AUDIT_REFERENCE.md`.
  - `python/` and `py.cpp`: the Python module. `index.hpp` (the segments of an index), `strings.hpp` (plain strings),
    `filters.hpp`, `queries.hpp`, `args.hpp`, `results.hpp`, `hits.hpp` (a hit that reads its text when asked),
    `catalogs.hpp` (which segments to ask, without opening them: `Catalog` of `search.py`).
  - `builders/` (`builders.hpp` and `events.hpp` are shared): `build2.cpp` writes the text index and the event of every row
    (`rows_table.hpp`; `rows.cpp` does only that). `phrases.hpp` puts the suffixes of the text in order by sorting its
    distinct phrases only (`strsort.hpp` sorts strings), and what long runs of one byte have in common only once;
    `prefixes.hpp` reads the frequent strings off that order. `heavy.hpp`, which `build2.cpp` uses while it still
    has the rows in memory (`heavy.cpp` does it alone), goes through the events of all rows once (`row_pass.hpp`) and writes what is counted or listed per frequent string or value of a
    field (`counts_file.hpp`, `sets_file.hpp`, `near_file.hpp`, `listed_file.hpp`,
    `starts_file.hpp`). One program per file for the rest: `qtab`, `anchor`,
    `ztext`, `words`, `grams`, `shapes`, `patterns`, `peaks`, `route`, `ranks`, `typos`; `scores.cpp` looks up the
    classifiers' n-grams for `scores.py`. `sets.cpp` only checks its file. `compact.cpp` and `embed.cpp` are for
    indexes of before. `totals.cpp` writes the table of counts over many segments (`Search.tabulate`). `add.py` is the
    recipe: it runs the builders on new log files, each as soon as the files it reads are there, with `prepare.py`
    (jsonl to text, offsets and metadata), `fields.py` and `scores.py`. `logs.cpp` (the module `ilogs_logs`) reads the log
    lines for the first two, and `forms.py` tells it what lines of each form say; `ends.cpp` is a part of every program. For small batches these three run in a process
    that stays for the next batch (`helper.py`); what the last two find for a prepared part is kept next to it
    (`PART.fields`, `PART.scores`) for later merges. `segments.py` builds a list of segments on one
    machine, one per socket at a time, and goes on after a stop. A segment holds its text (`text.bin`) and can be moved;
    the prepared parts are only read again by a merge. `check.cpp` writes the last file of a
    segment, `sums.bin`: a checksum for every 4096 bytes of all others, and only after all of them are on the disk. A segment
    without it is not finished. Searches compare what they read, and `ilogs_search/build/ilogs_check FOLDER` compares
    everything. `base.cpp` is for the report.
- `tests/`: every test compares with brute force over the stored text. `test_query.py`, `test_counts.py`,
  `test_gaps.py` (an answer that lacks something says so), `test_exact.py` (`exact.hpp` against Python's `re`), `test_taken.py` (counts under filters of expressions that are one piece), `test_listed.py`, `test_newest.py`, `test_together_sets.py`, `test_filter.py`, `test_odd_logs.py` (unusual log lines), `test_lines.py` (expressions and strings on events with several lines), `test_ends.py` (expressions that match at the end of an event without a byte, or with `\Z`), `test_two_writers.py` (two programs that change one index), `test_failed.py` (changes that fail leave all as it was), `test_long.py` (builds of long runs of one byte), `test_words.py`, `test_regex.py`, `test_backref.py`, `test_front.py`, `test_rxorder.py`, `test_break.py`, `test_add.py`, `test_writers.py` (logs added and deleted while a merge runs),
  `test_routes.py` and `test_ranks.py` test the
  API; `test_text_index.py`, `test_anchor.py`, `test_batch.py`, `test_events.py`, `test_htree.py` and `test_typed.py` the
  plain string functions.
  - Expressions: `test_across.py` (alternatives whose pieces lie across each other), `test_beside.py` (with other conditions),
    `test_few.py` (few matches in long or repeated texts), `test_known.py` (counts that need no text), `test_ondisk.py` (from a disk).
  - Damage and stops: `test_damage.py` (a damaged segment never answers wrongly), `test_again.py` and `test_limit.py` (damaged while
    it is open; little address space), `test_power.py` with `power.c` (kills and lost writes while events are added),
    `test_format.py` (an index of another format is refused).
  - Changes: `test_opens.py` (opened while another process adds and merges), `test_stale.py` (one `Search` that stays open),
    `test_forms.py` (log lines by form as one by one), `test_odd_calls.py` (odd arguments end with an answer or an error).
  - Servers: `test_copies.py` (files damaged, servers killed: right as long as one good copy is there), `test_rival.py`,
    `test_share.py`, `test_port.py`, `test_board.py` with `test_board.cpp`. Audit tools: `test_audit.py`, `test_audit_kept.py`.
  - Further ones: `test_all_events.py`, `test_chain.py`, `test_look.py`, `test_skip.py`, `test_runs.cpp`, `test_exact.cpp`, `test_forks.py`,
    `test_moved.py`, `test_normal.py`, `test_patterns.py`, `test_ranked.py`, `test_rare.py`, `test_segments.py`, `test_serve.py`,
    `test_sessions.py`, `test_together.py`, `test_totals.py`; the first lines of each say what it tests.
  - Expressions, more: `test_rare_kinds.py` (kinds of events that a segment has once or twice, in the audit tools),
    `test_states.py` (with `test_states.cpp`: an automaton with very many states), `test_exact2.py` (`exact.hpp` on
    repeats with short cuts), `test_forks_mixed.py` (copied events of sessions that lie between others),
    `test_zeros.py` (0 and odd numbers as options of the audit tools), `test_all_sets.py` (the newest matches, in
    every way to read them), `test_between.py` (line starts and ends between two pieces), `test_floor.py` (nothing is
    left out of a ranking without a word), `test_fuzzy_long.py` (long strings with typos), `test_groups.py` (repeats
    beside each other in a group that is referred to), `test_handover.py` (several strings, when one thread hands over
    to all), `test_interleaved.py` (sessions whose events lie between those of others), `test_long_repeats.py`
    (strings in long copied passages), `test_match_start.py` (`\K`, `\e` and `\cA`), `test_missing.py` (a field that
    only some logs have), `test_near_between.py` (`near()` with events of other sessions between), `test_names.py`
    (names with a byte 0 in the audit tools), `test_repeat.py` (the same search again on 1 to 8 threads),
    `test_turns.py` (ways to search that take turns by the clock).
  - Damage and stops, more: `test_empty_last.py` (logs whose last event is empty), `test_full.py` (a full disk while an
    index is built), `test_helper.py` (a step whose process ends), `test_killed.py` (a worker of a step is killed),
    `test_neighbors.py` (a damaged file is no error of an index whose files lie before it in memory),
    `test_partner.py` (processes of a build that are killed at random), `test_step_fails.py` (each step of a build
    fails), `test_sync.py` (a disk that cannot write).
  - Changes, more: `test_failed_calls.py` (calls that failed and were not tried again, in the audit tools),
    `test_parts.py` (thousands of small files), `test_paths.py` (folders with odd names), `test_random.py` (random
    changes and searches), `test_same_shape.py` (a table of counts and a segment that only looks the same).
  - Servers, more: `test_repaired.py` (files that are repaired while a server runs).
  - Expressions, more: `test_ways.py` (the way that a search chooses against each one that is forced).
- `scripts/`: benchmarks (`bench_*.py`), evaluations (`eval_*.py`, `rx_*.py`), the corpus (`agent_*.py`) and the Slurm
  jobs of the reports (`run_*.sbatch`, `dev_*.sbatch`); the reports name the ones that made each number.
- `reports/`: the programs that write the reports and the post from `results/`. `scripts/old/`: jobs of earlier versions.

## Build, test, format

    make -C ilogs_search -j 20                      # ilogs_search/build: the module and the builders
    ILOGS_BUILD=build ILOGS_BIN=build python tests/test_query.py INDEX 150

v19 uses index format 8. Formats 5, 6 and 7 were used by v16, v17 and v18 respectively. Formats 3 and 4 were reserved for incompatible development builds. Rebuild older indexes from their logs with
`python ilogs_search/builders/add.py NEW_INDEX FILE...` in `src/`. Keep the old index until you have checked the new one.
The reader, append and merge paths reject an incompatible format.

From `src/`, check suffix order, event IDs, postings and anchor selection against independent implementations.
Then run the generated tests for overlapping passages, interrupted builds, checksums and expression counts.

    make -C ilogs_search -f Makefile -f ../tests/test_compact.mk test-builders
    make -C ilogs_search -f Makefile -f ../tests/test_row_packets.mk test-row-packets
    make -C ilogs_search -f Makefile -f ../tests/test_gram_codec.mk test-gram-codec
    python tests/test_build16.py
    python tests/test_counted.py 30

For many read-only Linux workers on one immutable index, a dedicated launcher can verify it once
and then fork workers. For example, run this from `src/` on a machine where every loaded library supports fork.

    PYTHONPATH=. OMP_WAIT_POLICY=passive python scripts/preopen.py INDEX 'error.*test' failed --workers 16 --ram

The example prints the newest event IDs for each expression. Start it before creating other application threads.
Each worker sees the same snapshot. To pick up changes, open the new index in a new launcher and replace the pool.

Segments that are built apart need the same mean of
bytes per event (`--mean` of `segments.py`), as rankings only compare segments with the same value. Servers and their clients
(`serve.py`) must be updated together. Make a plan with `serve.with_states`, and a new one after `add` or `merge` in one of its
folders: servers and clients with different plans do not answer each other. `serve.with_ranks` and `serve.with_routes` make
one file for all segments of a plan.

The Makefile names the checkouts of libsais and zstd it needs. C++ is formatted with `src/ilogs_search/.clang-format`, Python with
`src/ruff.toml` (both 120 columns).
