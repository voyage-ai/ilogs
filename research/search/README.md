# Search over agent logs

ilogs search: an exact index over the events of AI-agent logs, on CPUs only. It finds any byte string, regular
expressions, strings with typos and whole words, with filters on the fields of an event, and returns the newest
events, their exact number, or numbers per value of a field. `search.py` is the API; its docstring lists the queries.
Results: `index.html` (`report_00.py`), `reports/01_exact_search.html` (`report_01.py`) and `post.md` (`post.py`).

## Layout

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
  scripts the same events for every log format; `ilogs_search/forks.py` finds copied history and `ilogs_patterns` groups events by
  message pattern. `eval/` invents the log of a swarm and measures the tools.
- `ilogs_search/`: the engine (C++17, one Python module `ilogs_search`) and the builders.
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
      (numbers of events per class, `counts.bin`), `scratch.hpp` (memory of a query), `variants.hpp` (spellings).
    - `runner.hpp`: `Runner`, one query on one segment: its state and the declaration of every step. `run.hpp`: which
      way a query takes, as stages that each may give the answer.
    - `routes/`: ways to the events of the text condition. `rows.hpp` (the rows of the strings), `lists.hpp` with
      `gate.hpp` and `newest.hpp` (the lists of 3-byte pieces, newest first, in turns with the rows), `typos.hpp`
      with `fuzzy.hpp` (strings with typos).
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
  - Builders (`builders.hpp` and `events.hpp` are shared): `build2.cpp` writes the text index and the event of every row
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
  `test_gaps.py` (an answer that lacks something says so), `test_exact.py` (`exact.hpp` against Python's `re`), `test_taken.py` (counts under filters of expressions that are one piece), `test_listed.py`, `test_long.py` (builds of long runs of one byte), `test_words.py`, `test_regex.py`, `test_backref.py`, `test_front.py`, `test_rxorder.py`, `test_break.py`, `test_add.py`, `test_writers.py` (logs added and deleted while a merge runs),
  `test_routes.py` and `test_ranks.py` test the
  API; `test_text_index.py`, `test_anchor.py`, `test_batch.py`, `test_events.py`, `test_htree.py` and `test_typed.py` the
  plain string functions.
- `scripts/`: benchmarks (`bench_*.py`), evaluations (`eval_*.py`, `rx_*.py`), the corpus (`agent_*.py`) and the Slurm
  jobs of the reports (`run_*.sbatch`, `dev_*.sbatch`); the reports name the ones that made each number.
- `results/`, `reports/`: measured and generated.

## Build, test, format

    make -C ilogs_search -j 20                      # ilogs_search/build: the module and the builders
    ILOGS_BUILD=build ILOGS_BIN=build python tests/test_query.py INDEX 150

Update an index that an older version built. It gives the same answers without this, but it opens slowly, and before v12
some searches are slower and rankings ask every segment. An index of v12 only needs the last command. For every segment, the folder `S`, with `T` threads:

    WD_RANKS=1 ilogs_search/build/ilogs_words S T   # words.bin and ranks.bin (rankings over many segments)
    ilogs_search/build/ilogs_route S T              # route.bin (which segments can be skipped)
    ilogs_search/build/ilogs_typos S T              # typos.bin (searches with typos)
    ilogs_search/build/ilogs_open S T               # open.bin (opens faster, in less memory); always the last

`ilogs_words` needs `WD_MEAN=` the bytes per event that the other segments were built with (`--mean` of `segments.py`), if one was
given: rankings only compare segments with the same value. Servers and their clients (`serve.py`) must be updated together, as
their messages changed. `listed.bin` (fewer reads from a disk, v13) is only made by a new build. `serve.with_ranks` and `serve.with_routes` make one file for all segments of a plan from these.

The Makefile names the checkouts of libsais and zstd it needs. C++ is formatted with `ilogs_search/.clang-format`, Python with
`ruff.toml` (both 120 columns).
