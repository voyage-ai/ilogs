<!--
Source text of the post (research/search/index.html). Edit freely, then rebuild from research/search:
    src/.venv/bin/python src/reports/post.py
Syntax as in research/classify/post.md (rendered by classify's post_md.py): {{name}} is a number from post.py, "::: figure" and
"::: table" place generated graphics with the caption written here, "::: details Summary" is a collapsed section.
Numbers: gb, size, fit_min, seg_fit_min, ev, ev99 (find events: median, 99%), cnt (count), g_ev, rg_ev (grep, ripgrep), vs_grep, vs_rg, events_m, sources,
  n_searches, med_len, alt_pct, word_pct, n_test, cold. All read from results/agent/ through report_01.py, so they match reports/01.
-->

# DRAFT: Way faster exact search over agent logs

<div class="subtitle">WARNING: THERE IS AI-GENERATED TEXT IN HERE STILL</div>

When an agent fails, a useful first question is “Where else did this happen?” We built a CPU index that finds an exact string anywhere in an event, even halfway through a file path, and returns the newest matches first.

- On {{gb:.1f}} GB of logs, a typical search takes **{{ev}}** to count matching events and return the newest ten from memory.
- The {{version}} candidate takes **{{faster:.0f}}% less time to build** and uses **{{smaller:.0f}}% less space** than {{old}} on the same machine.
- The index includes the logs and occupies **{{total_gb:.0f}} GB**, about {{size:.1f}}× the original text.

::: figure fig-1 speed
Search time and index size for exact strings.

Times are medians on {{gb:.1f}} GB of logs in memory, on a log scale. Sizes include the logs. The scan tools count matching events. Hover over a point for details.
:::

## 1. Introduction {#sec-1}

A single stack trace might give you an error message, part of a command or a few characters of a commit hash. Each can lead you back to the same failure in another session. Agents search frequently too. We found {{n_searches:,}} calls to `grep` and similar tools in a sample of the logs.

[Arbitrary substring search](https://infini-gram-mini.io/) is a good fit for this workload. A word index can miss a fragment that cuts through a word. A tool like [ripgrep](https://github.com/BurntSushi/ripgrep) finds it, but scans the logs again on every search. We use an [FM-index](https://en.wikipedia.org/wiki/FM-index) to count occurrences and store extra information to answer two more questions quickly. How many distinct events contain the string? Which ten are the newest?

## 2. Results {#sec-2}

We indexed {{gb:.1f}} GB of logs from {{sources}} agent sources ({{events_m:.0f}} million events) and replayed {{n_test:,}} searches that agents ran.
Table [1](#tab-1) compares `ilogs` with common tools and indexes. The median search took {{ev}}, and 99% finished within {{ev99}}.
Common strings can be especially fast because we store their newest matches in advance.

::: table tab-1 main
Search over {{gb:.1f}} GB of logs in memory. “Find events” counts matching events and returns the newest ten. “Count” counts occurrences. Parentheses show speed relative to grep. Sizes include the logs.
:::

The scan tools only count matching events. For that narrower task, `grep` takes {{g_ev}} and 128-thread ripgrep takes {{rg_ev}}. The indexed searches use one thread. With the index on local disk and its pages evicted, a typical literal count takes {{cold}}.

**What changed in {{version}}.** Building the index now takes {{fit_s:.0f}} seconds and saves {{saved_gb:.1f}} GB per segment compared with {{old}}. Many positions in the sorted text lead to the same sequence of event IDs. We store enough information to recover those IDs in one backward step through the text index. During construction, we check the recovered IDs while building the lists of matching events. We also process related word lists together so we can free their temporary storage earlier.

::: table tab-2 paired
Two builds per version on one machine with 128 CPU threads. Build time is the mean. Peak memory is the higher of the two measured peaks and excludes the filesystem cache.
:::

The trade-off shows up on disk. The median count changed little, but the slowest 1% got slower. Across both rounds, the two versions agreed on every recorded literal count and every ordered list of the newest ten results.

::: details What would 100 TB cost?
At the same event density, storing 100 TB in independent segments of about 50 GB would take roughly **{{projected_size:.0f}} TB** including the text, down from {{projected_old_size:.0f}} TB. Building those segments would require about **{{projected_hours:.0f}} machine-hours**, down from {{projected_old_hours:.0f}}, at the throughput measured on one 128-thread machine.

This is a linear projection. It excludes replicas, transfers, temporary storage and merges. A search spanning about 2,000 segments also has to identify which ones could contain a match and combine their answers. The single-segment times in Table [1](#tab-1) do not measure that work.
:::

**What agents search for.** The searches are short, with a median of {{med_len}} characters. {{alt_pct:.0f}}% ask for one of several strings at once, like `error|failed|timeout`, & {{word_pct:.0f}}% of the strings are a single whole word. Most of these searches look through code rather than logs, so searches by people who audit logs may differ.

**More than strings.** The same index answers other kinds of queries. The index knows how often any string occurs before it looks at a single event, so a query starts with its rarest part & checks the rest on the few events left.
The newest events with a string inside a `Bash` call take {{q_tool}}, a regular expression that an agent typed takes {{q_rx}}, a string with a typo {{q_typo}} & the best matches for three words {{q_bm}} (medians, 1 thread).
Some queries are far slower: 1% of the regular expressions take over {{q_rx99}}, mostly those without any fixed text to look up. In an earlier comparison, ilogs and ripgrep agreed on event counts for {{rx_n}} expressions.

**Finding a kind of event.** Not solved yet. Our [classifiers](../classify/) can score every event while the logs are indexed, but on these logs almost everything they flag is a false alarm, such as progress bars & encoded data: of 507 flagged pieces of events, a language model that read them judged 10 to be right. Real cases are very rare here, and the classifiers were trained on other kinds of text.
What works better is to write three made-up examples of the event & search with their words: a third of the first 10 results were right, against a sixth for a short description. This comes from 30 kinds of event in a sample of the logs, judged by language models that did not know which search found what.

::: details More on the measurements
- *Same answers.* Six other engines for exact strings (the trigram index, the suffix array, a plain scan, ripgrep, grep & DuckDB) found the same number of events for every search they finished. infini-gram mini agreed on all counts of matches, but reported slightly fewer events for {{igd0}} of the {{igd1}} strings it finished. tantivy searches for whole words in any case, so it answers a different question.
- *Strings.* Finding events uses {{n_test:,}} plain searches that agents ran. Counting uses {{n_test:,}} other strings that we did not use for tuning: random pieces of 5 to 1,000 characters, paths, error lines & identifiers.
- *Hardware.* One machine with two Intel Xeon 8468V processors & 944 GB of memory, no GPU. We alternated builds in the order {{version}}, {{old}}, {{old}}, {{version}}. Each query time is the median of two rounds run in opposite orders. The cold-disk comparison used {{n_cold}} queries per round.
- *Data.* Sessions with a detected credential were left out. We do not release the searches because they quote the logs.

- *Baseline limits.* The slowest tools ran fewer searches, including 40 for grep. The trigram index and suffix array are simple implementations. We stopped infini-gram and infini-gram mini after 20 seconds per search. The token index found all matches for {{ig2:.0f}}% of the test strings.
:::

## 3. Methods {#sec-3}

`ilogs` keeps the logs as they are & adds six structures.

- *A text index.* An FM-index finds how often any string occurs, one character at a time. Logs repeat a lot, so we store it as runs of equal characters, which makes it 3x smaller.
- *A table of common strings.* We look up common strings directly. Each entry holds the number of events & sessions with that string & its 10 newest events, so searching for `error` takes a few microseconds however often it occurs.
- *Anchors for long strings.* We pick positions in the text by its content ([minimizers](https://en.wikipedia.org/wiki/Minimizer_(bioinformatics))). A long string always contains the same picks wherever it occurs, so a few lookups lead to all of its matches.
- *Events of rare strings.* Some positions store their event ID directly. Others refer to a range of positions whose IDs we can recover in one step.
- *Sets of events.* Very common strings & every piece of three characters come with compressed lists of their events. Filters, regular expressions & counts combine these lists instead of reading the logs.
- *Fields, words & scores.* Each event has its tool, role, session, time, error status & classifier scores in small columns. Common words have a list of the events that contain them, which is used for ranking.

We can index new logs in a separate segment and merge segments later.

## 4. Conclusion {#sec-4}

An index that spends space on the answers people need makes exact search over agent logs close to instant. This is early work, & much is missing.
An earlier in-memory test on {{tb:.0f}} TB of logs used eight machines. Plain searches stayed fast there ({{tb_ev}} including the network), but ranking & some filters slowed down more than the data grew. A few regular expressions still take seconds, including searches for any word that occurs twice in a row. Search is still experimental.
At 100 TB, our priorities are to store fewer repeated entries, reduce build time and skip segments that cannot contain a match.

::: insert cite
