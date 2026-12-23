<!--
Source text of the post (research/classify/index.html). Edit freely, then rebuild from research/classify:
    .venv/bin/python report_01.py            (add --watch to rebuild on every save)

Syntax, on top of ordinary markdown (raw HTML is allowed too), as compress's reports/00_index.md:
  # Title                        the first line; the byline goes under it
  text before the first "##"     the abstract: first paragraph = summary box, then bullets, Fig. 1
  ## Heading {#id}               section with a link target, e.g. "## 4. Conclusion {#sec-4}" (### for subsections);
                                 the contents list is built from these headings
  {{name}}  {{name:.1f}}         a number from report_01.py (Python format spec after ":"); any Python expression works
  ::: figure fig-1 speed         a figure: the graphic, then its caption up to the closing ":::"; the first
                                 paragraph is the bold main line, later paragraphs the grey sub line
  ::: table tab-0 main           a table: same, the paragraph becomes its caption
  ::: details Summary            a collapsed section, closed by ":::"
  ::: insert name                generated HTML, one line (no closing ":::")
  Links to figures, tables and sections, e.g. Table [1](#tab-0), Fig. [2](#fig-2), Sec. [2.1](#sec-2-1):
  the number you write is ignored and filled in on every build.
Graphics: speed (Fig. 1, the score-speed chart with its scroll animation), anim (Fig. 2, the n-gram dictionary animation),
  ngrams (n-gram bars with a tab per category; sc/ngram_bars.py).
Tables: main (Table 1), safety (Table 2, ilogs safety results), datasets (Table 3). Inserts: cite (citation).
Numbers: main_m, m5, lux_mean (classification scores, 0-1), m_tf, m_ft, m_q; d_sp, dict_speedup1 (speedup over Luxical-Two
  on 12 cores / 1 core); sp_tf, sp_ft (speedup over TF-IDF / fastText, 12 cores); f5, f6 (fit H100-hours over the 8 tasks, 0.6B / 4B);
  n_equal, max_d, paper_mean (check against the paper).
sec_gb1 (our seconds per GB on 1 core), qwen_days1 (days per GB of Qwen3-Embedding-0.6B on 1 core).
Safety numbers (v4, ilogs only): saf_score (half agent logs, half everything else), saf_agent, saf_other;
  each also per category (e.g. saf_score_toxicity).
The development rounds of the safety classifiers are in internal_safety.html (built by safety_dev.py).
-->

# Faster CPU text classification by using LLM embeddings only during training

Effective classification is critical to auditing agent logs, but running it over every document is prohibitively slow/costly.
To remedy this, we built `ilogs` using [Aug-imodels](https://www.nature.com/articles/s41467-023-43713-1), a method that converts LLM embeddings into a dictionary of n-gram coefficients that can be used for fast text classification.

- {{dict_speedup1:.0f}}x faster inference than the newly released [Luxical-Two](https://arxiv.org/abs/2612.17639) with no performance drop (although it has higher training cost & can't be used for vector search)
- To ameliorate this training cost, we release 9 pre-trained ilogs classifiers for common categories, like *toxicity* or *offensive cyber*, and improve them specifically for agent logs

::: figure fig-1 speed
Classification score on the Luxical benchmarks against inference time per GB of text on 1 CPU core (log scale).

Hover over a point for details.
:::

## 1. Introduction {#sec-1}

We’re about to be [swamped](https://x.com/sama/status/2103567198690349362) with agent logs.
Auditing these logs requires finding the important snippets, e.g. a jailbreak or a security incident. For this, we need classifiers cheap enough to run at scale.
People have long classified text quickly with n-grams, for example with [TF-IDF](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html) or
[fastText](https://arxiv.org/abs/1607.01759). These models are fast, but generally underperform predictors built on LLM embeddings that model prior knowledge and relationships between text features.
Recent models like [Luxical 2.0](https://arxiv.org/abs/2612.17639) or [Model2Vec](https://github.com/MinishLab/model2vec) bridge these methods, e.g. by distilling LLM
embeddings into a table of n-gram embeddings, followed by a small neural network.
We take this line of work further using [Aug-imodels](https://www.nature.com/articles/s41467-023-43713-1).
Specifically, an LLM embeds each n-gram seen in training, & a linear model is fit on the average embedding of
each text's n-grams. Because everything after the embedding is linear, each n-gram reduces to a single score which we store in a dictionary.
At inference time, a text is classified by just looking up and then averaging the scores of its n-grams (note that this only allows for classification/regression, while other methods allow for embedding lookups as well).

## 2. Results {#sec-2}

### 2.1. Comparison on the Luxical evaluation {#sec-2-1}

We use the [Luxical 2.0 evaluation](https://arxiv.org/abs/2612.17639), which averages the test scores of 8
tasks such as topic, language & emotion classification. Table [1](#tab-0) shows that `ilogs` is the fastest method at inference time, but also slower than other CPU methods during fit time. Some slower methods score higher: Qwen3-Embedding-0.6B reaches {{m_q06:.1f}} & MiniLM-L6 {{m_mini:.1f}}, against {{m_ours:.1f}} for `ilogs`. The performance slightly increases based on the LLM embeddings used during training `ilogs` (e.g. a 4B model outperforms a 0.6B model), but the fitting time increases as well.

::: table tab-0 main
Classification score on the Luxical benchmarks, inference throughput & fit time per task. Parentheses: difference or speedup against
Luxical-Two (green better, orange worse). Score: mean of 8 test metrics (Gini or F1, x100) over 3 seeds. Throughput: MiB/s of raw text on
100,000 FineWeb documents (fewer for the transformers), all timed in one job on an Intel Xeon 8468V. On 12 cores, each method uses its own
threads or 12 processes, whichever is faster. Fit time does not include the pretraining of
Luxical-Two, Model2Vec, Shimmer & the encoders (which does not need to be rerun for new tasks); fit times come from different jobs, so they are approximate.
:::

### 2.2. Safety classifiers {#sec-2-2}

To alleviate the ilogs training cost across common real-world tasks and also improve performance on agent logs, we train one classifier for each of 9 categories of harmful text (similar to the categories in [Goodfire's Kimi-K3 monitors](https://www.goodfire.com/research/kimi-k3-1-monitors)). Each score is the average of two AUCs: one on agent logs & one on everything else. The mean score is {{saf_score:.1f}} (Table [2](#tab-14)).
Outside agent logs, these classifiers are quite poor for hard settings like phishing and prompt injection. If you have a particular application in mind or have your own labels, you can get better performance by training a classifier yourself.

::: table tab-14 safety
Results of the `ilogs` safety classifiers. Score: the average of the AUC (x100) on agent logs & on everything else.

Sexual content involving minors has no harmful agent-log texts, so it has no score & counts only in the mean of everything else.
:::

**Training data.**

- *Public datasets:* {{saf_n_train}} datasets with open licenses.
- *Agent logs:* {{saf_written:,}} chunks of agent sessions written by Claude, mostly Opus, each labeled for up to 7 categories. We add {{saf_alog_chunks:,}} chunks, mostly from
public agent logs, that Claude Opus labeled, & {{saf_wrapped:,}} public texts that a script placed inside agent logs, for cyber, phishing & jailbreaks.
- *N-gram pairs:* {{saf_pairs:,}} pairs of texts by Claude Sonnet, where a harmful & a benign text share the same words. They target n-grams that an earlier
model wrongly read as signs of a benign text, e.g. names of tools.

**Test data.** No test text is used for training or for choosing a model.

- *Agent logs (half of the score):* {{saf_a_n:,}} chunks written by Claude Opus, in 8 categories. They were written in the same way as most of the agent logs in training,
so this half likely overstates accuracy on real agent logs. The public agent logs hold too few harmful chunks to measure AUC.
- *Everything else (the other half):* {{saf_o_n:,}} texts from {{saf_o_src}} public datasets, in all 9 categories. No category trains on any part of its own test datasets.

::: details Extended data details
::: table tab-15 datasets
<span class="h">**Harmful**</span> & <span class="b">**benign**</span> texts per category; bars show their ratio. A chunk of an agent log counts once in each category it is labeled for.
:::

**Public training datasets,** largest first: {{saf_train_list}}.

**Public test datasets:** {{saf_test_list}}.
Other categories train on parts of two of them, Salad-Data & CyberSecEval.

**Agent logs written by Claude.** Claude Opus wrote nearly all of the chunks, & Claude Sonnet wrote {{saf_written_sonnet}}. Claude Opus then scored every chunk from
1 to 10 for each category without seeing the intended label. We kept a label only where the two agreed; for the categories a chunk was not written for, 7 or more is harmful & 3 or less is benign.
Claude wrote few harmful chunks for phishing & jailbreaks & none for cyber, so for these three a script placed public training texts, harmful & benign, inside agent logs.
For sexual content involving minors we generated no harmful text.

**Download.** The agent logs we trained on are on Hugging Face, with details on how they were made: [ilogs-safety-synthetic](https://huggingface.co/datasets/imodels/ilogs-safety-synthetic).
It has the written, labeled & wrapped chunks; text that is gated or may hold personal data is left out.

**N-gram pairs.** We read the n-grams with the most negative scores in an earlier model & grouped the ones unrelated to the category. Claude Sonnet wrote pairs that use these
words in both a harmful & a benign text, so that the words alone don't give away the label. Claude Opus labeled them again without seeing the intended label. They cover toxicity,
psychological safety, high-stakes advice, prompt injection & personal data.

**Unlabeled texts.** `ilogs` also learns from the scores that a fine-tuned Qwen3-Embedding-0.6B gives to {{saf_pool:,}} unlabeled texts.

**Test texts.** The agent logs come from a separate run of the same kind of prompts, & training chunks that nearly repeat a test chunk were removed. Results are averaged over unseen test datasets and agent logs datasets.
:::

**The model is an n-gram dictionary that can be read directly.** We can easily visualize/audit the learned model, e.g. see Fig. [4](#fig-4). This can help us understand what the model has learned and easily adapt it to any new setting we're working in.

::: figure fig-4 ngrams
N-grams that raise & lower the score of three safety classifiers.

Every 10th n-gram among the 100 highest & 100 lowest scores. A bar is the score of a text with only that n-gram, relative to an empty text;
the scale differs between classifiers. We show n-grams in at least ~1 in 3,000 training texts & leave out slurs, profanity & personal names.
:::

## 3. Methods {#sec-3}

Training has three steps:
(i) we fine-tune the LLM encoder ([Qwen3-Embedding](https://huggingface.co/Qwen/Qwen3-Embedding-4B)) on the task's labeled texts,
representing each text as the average embedding of a sample of its n-grams,
(ii) the encoder embeds every 1- & 2-gram in the training texts,
& (iii) we fit a linear model on the average n-gram embedding of each text & fold it into one score per n-gram & class.
At test time, a Numba kernel splits the text into words & looks up its n-grams in a hash table.
Fitting a task takes {{f6 / 8:.1f}} H100-hours with the 4B encoder, or {{f5 / 8 * 60:.0f}} minutes with the 0.6B one (score
{{100 * m5:.1f}}). Training uses [imodelsX](https://github.com/csinva/imodelsX).

::: details Visualization of building the dictionary
::: figure fig-2 anim
How `ilogs` builds its n-gram dictionary.

(1) The errors on the labeled texts flow back through the weights *w* of a linear model into the LLM, which fine-tunes it. Then the LLM is
frozen & *w* is fit again to the same labels. (2) The LLM embeds each n-gram of the training texts, & the same *w* turns every embedding into
one score. (3) New text is classified with the average of these scores alone, so the LLM, *w* & the embeddings are thrown away. Vectors & scores are illustrative.
:::
:::


## 4. Conclusion {#sec-4}

`ilogs` pushes the Pareto frontier of accurate/fast CPU text classification, helping scale it to the real-world use case of massive agent logs.
It's easy to use with [our code](https://github.com/voyage-ai/ilogs)!

While effective, `ilogs` has clear limits.
First & most important, n-gram dictionaries can't handle long contexts at all. The model sees one or two words at a time & averages their
scores, so it can't connect a request to what came before it, follow a negation across a sentence, or notice an attack
spread over many steps of an agent session.
Second, the model ignores any n-gram that is not in its dictionary, so new slang, typos & other languages can slip past it.
Third, each new task needs labeled data & a GPU for training.
These are major limitations, and therefore `ilogs` is generally best suited as a first pass over short chunks of text, which picks out the small fraction that a slower model with
the full context should read.

::: insert cite
