<!--
Source text of the post (research/search/index.html). Edit freely, then rebuild from research/search:
    .venv/bin/python post.py
Syntax as in research/classify/post.md (rendered by classify's post_md.py): {{name}} is a number from post.py, "::: figure" and
"::: table" place generated graphics with the caption written here, "::: details Summary" is a collapsed section.
Numbers: gb, size, fit_min, seg_fit_min, ev, ev99 (find events: median, 99%), cnt (count), g_ev, rg_ev (grep, ripgrep), vs_grep, vs_rg, events_m, sources,
  n_searches, med_len, alt_pct, word_pct, n_test, cold. All read from results/agent/ through report_01.py, so they match reports/01.
-->

# DRAFT: Way faster exact search over agent logs

<div class="subtitle">WARNING: THERE IS AI-GENERATED TEXT IN HERE STILL</div>

Finding every place a string occurs is a basic step in auditing agent logs, but scanning the logs again for each search is slow.
To remedy this, we are building search into `ilogs`: an index that finds the events containing any string, newest first, in microseconds on a CPU.

- {{ev}} for a typical search over {{gb:.0f}} GB of agent logs, against {{g_ev}} for `grep` & {{rg_ev}} for [ripgrep](https://github.com/BurntSushi/ripgrep) on 128 threads
- Filters, regular expressions, typos & ranking by words run on the same index, typically in {{q_tool}} to {{q_bm}}
- Results are exact & cover any string, not only whole words. The drawback is size: the index takes {{size:.1f}}x the space of the logs & has to fit in memory to be this fast

::: figure fig-1 speed
Time to find the events that contain a string, newest first, against the size of the index (log scale for time).

Median over searches that agents ran, in {{gb:.0f}} GB of agent logs held in memory. Sizes include the logs themselves. Hover over a point for details.
:::

## 1. Introduction {#sec-1}

Auditing agent logs often starts with a simple question: where else did this happen? The answer is a search for an error message, a file path, a commit hash or a command.
Agents search all the time too: we found {{n_searches:,}} calls to `grep` & similar tools inside a sample of the logs we study here.

The usual tools either read everything each time, as `grep` does, or build an index of words, as [tantivy](https://github.com/quickwit-oss/tantivy) does. Word indexes are small & fast, but they miss strings that cut through words, such as part of a path or an id.
[infini-gram mini](https://infini-gram-mini.io/) shows another way: an [FM-index](https://en.wikipedia.org/wiki/FM-index), which counts any string without reading the text. It is very compact, but a search over logs needs more than a count.
It needs the matching events, starting with the newest. We build on the same idea & trade space for speed.

## 2. Results {#sec-2}

We index {{gb:.0f}} GB of logs from {{sources}} agent sources ({{events_m:.0f}} million events) & replay {{n_test:,}} searches that agents ran in them.
Table [1](#tab-1) compares `ilogs` with common tools & indexes. The typical search takes {{ev}}, & 99% take less than {{ev99}}.
Searches with few matches are the slowest.

::: table tab-1 main
Search over {{gb:.0f}} GB of agent logs. Parentheses: speedup over grep (green better). Size: index & logs, relative to the logs. Find events: count the events that contain a string & return the newest 10; grep & ripgrep only count them, & infini-gram mini
& infini-gram were stopped after 20 s per search. infini-gram looks up whole tokens & finds all matches of only {{ig2:.0f}}% of the strings, so its times are for fewer matches. Count: number of matches of a string. Everything is held in memory. ilogs & the indexes use 1 thread.
:::

These numbers come with caveats. The trigram index & the suffix array are our own simple versions, so a polished product would do better. The slow tools ran fewer searches (100, & 40 for grep). `ilogs` stores the newest 10 events of common strings in advance, & asking for the newest 100 takes about {{p100}} instead.
With no logs in memory, counting a string takes {{cold}} from a local disk.

**What agents search for.** The searches are short, with a median of {{med_len}} characters. {{alt_pct:.0f}}% ask for one of several strings at once, like `error|failed|timeout`, & {{word_pct:.0f}}% of the strings are a single whole word. Most of these searches look through code rather than logs, so searches by people who audit logs may differ.

**More than strings.** The same index answers other kinds of queries. The index knows how often any string occurs before it looks at a single event, so a query starts with its rarest part & checks the rest on the few events left.
The newest events with a string inside a `Bash` call take {{q_tool}}, a regular expression that an agent typed takes {{q_rx}}, a string with a typo {{q_typo}} & the best matches for three words {{q_bm}} (medians, 1 thread).
Some queries are far slower: 1% of the regular expressions take over {{q_rx99}}, mostly those without any fixed text to look up. Counting the events that match {{rx_n}} of the expressions gave the same numbers as ripgrep, in {{rx_c}} instead of {{rx_rg}}.

**Finding a kind of event.** Not solved yet. Our [classifiers](../classify/) can score every event while the logs are indexed, but on these logs almost everything they flag is a false alarm, such as progress bars & encoded data: of 507 flagged pieces of events, a language model that read them judged 10 to be right. Real cases are very rare here, and the classifiers were trained on other kinds of text.
What works better is to write three made-up examples of the event & search with their words: a third of the first 10 results were right, against a sixth for a short description. This comes from 30 kinds of event in a sample of the logs, judged by language models that did not know which search found what.

::: details More on the measurements
- *Same answers.* Six other engines for exact strings (the trigram index, the suffix array, a plain scan, ripgrep, grep & DuckDB) found the same number of events for every search they finished. infini-gram mini agreed on all counts of matches, but reported slightly fewer events for {{igd0}} of the {{igd1}} strings it finished. tantivy searches for whole words in any case, so it answers a different question.
- *Strings.* Finding events uses {{n_test:,}} plain searches that agents ran. Counting uses {{n_test:,}} other strings that we did not use for tuning: random pieces of 5 to 1,000 characters, paths, error lines & identifiers.
- *Hardware.* One machine with two Intel Xeon 8468V processors & 944 GB of memory, no GPU. Each index was built once on 128 threads.
- *Data.* Sessions with a detected credential were left out. We do not release the searches because they quote the logs.

All versions & settings are in the [internal report](reports/01_exact_search.html).
:::

## 3. Methods {#sec-3}

`ilogs` keeps the logs as they are & adds six structures.

- *A text index.* An FM-index finds how often any string occurs, one character at a time. Logs repeat a lot, so we store it as runs of equal characters, which makes it 3x smaller.
- *A table of common strings.* Every string with at least 256 matches belongs to one of {{nodes_m:.0f}} million entries, found with a few lookups. Each entry holds the number of events & sessions with that string & its 10 newest events, so searching for `error` takes a few microseconds however often it occurs.
- *Anchors for long strings.* We pick positions in the text by its content ([minimizers](https://en.wikipedia.org/wiki/Minimizer_(bioinformatics))). A long string always contains the same picks wherever it occurs, so a few lookups lead to all of its matches.
- *Events of rare strings.* For every place in the sorted text we store the event it belongs to, so even strings with few matches need no further search.
- *Sets of events.* Very common strings & every piece of three characters come with compressed lists of their events. Filters, regular expressions & counts combine these lists instead of reading the logs.
- *Fields, words & scores.* Each event has its tool, role, session, time, error status & classifier scores in small columns. Common words have a list of the events that contain them, which is used for ranking.

Building the index takes {{fit_min:.0f}} minutes for {{gb:.0f}} GB. New logs are added as a small separate part in seconds, & parts can be merged later.

## 4. Conclusion {#sec-4}

An index that spends space on the answers people need makes exact search over agent logs close to instant. This is early work, & much is missing.
First, everything has to fit in memory: {{tb:.0f}} TB of logs took 8 machines. Plain searches stayed fast there ({{tb_ev}} including the network), but ranking & some filters slowed down more than the data grew. Second, a few regular expressions still take seconds, such as looking for any word that occurs twice in a row. Third, search is not in the `ilogs` package yet.
We plan to work on these next.

::: insert cite
