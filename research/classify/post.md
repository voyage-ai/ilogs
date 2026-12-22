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
  Links to figures, tables and sections, e.g. Table [1](#tab-0), Fig. [2](#fig-2), Sec. [2.1](#sec-2-1), [Table 1 notes](#tab-0-notes):
  the number you write is ignored and filled in on every build.
Graphics: speed (Fig. 1, the score-speed chart with its scroll animation), anim (Fig. 2, the n-gram dictionary animation),
  safety (Fig. 3, AUC against speed per safety category), ngrams (Fig. 4, n-gram bars with a tab per category; sc/ngram_bars.py).
Tables: main (Table 1), safety (Table 2, safety results). Inserts: tab_notes (Table 1 notes), cite (citation).
Numbers: main_m, m5, lux_mean (classification scores, 0-1), m_tf, m_ft, m_q; d_sp, dict_speedup1 (speedup over Luxical-Two
  on 12 cores / 1 core); sp_tf, sp_ft (speedup over TF-IDF / fastText, 12 cores); f5, f6 (fit H100-hours over the 8 tasks, 0.6B / 4B);
  n_equal, max_d, paper_mean (check against the paper).
sec_gb1 (our seconds per GB on 1 core), qwen_days1 (days per GB of Qwen3-Embedding-0.6B on 1 core).
Safety numbers: mean AUC saf_il (ours), saf_tf, saf_ft, saf_lx, saf_t06, saf_t4 (TF-IDF, fastText, Luxical-Two, fine-tuned 0.6B / 4B) on unseen
  datasets, each also per category (e.g. saf_il_toxicity); saf_x_tf, saf_x_ft, saf_x_lx (our speedup, 12 cores); saf_best (categories where ours is
  best among CPU methods); saf_train, saf_train_pos, saf_train_src, saf_eval, saf_pairs, saf_syn_neg, saf_pool (data sizes).
The development rounds of the safety classifiers are in internal_safety.html (built by safety_dev.py).
-->

# Way faster CPU text classification by using LLM embeddings only during training

LLMs are excellent at classifying text, but running one over every document is prohibitively slow/costly.
To remedy this, we built `ilogs`, which uses an LLM only during training. The trained model is just a dictionary with one
score per n-gram, so classifying new text needs no LLM at all.

- {{dict_speedup1:.0f}}x faster than Luxical-Two, a recent CPU model, with a similar score on its own benchmark
- Also screens text for 9 categories of harmful content (e.g. phishing & prompt injection), {{saf_x_lx:.0f}}x faster than Luxical-Two & {{saf_x_tf:.0f}}x faster than TF-IDF

::: figure fig-1 speed
Classification score on the Luxical benchmarks against inference time per GB of text on 1 CPU core (log scale).

Hover over a point for details.
:::

## 1. Introduction {#sec-1}

We’re about to be swamped with agent logs. The agent logs OpenAI
[reported in the HuggingFace incident](https://x.com/sama/status/2103567198690349362) were ~10,000x the size of
[all Wikipedia text](https://huggingface.co/datasets/wikimedia/wikipedia).
Better [compression](../compress/index.html) makes it practical to keep these logs, but auditing them also requires finding the few
that matter, such as those with a jailbreak or a prompt injection. For this, we need classifiers cheap enough to run over every byte.

People have long classified text quickly with n-grams, for example with TF-IDF or fastText
([Joulin et al., 2016](https://arxiv.org/abs/1607.01759)). These models are fast, but they only learn from the labeled data they are
given. LLM embeddings bring in much more knowledge, but even a small one (Qwen3-Embedding-0.6B) needs {{qwen_days1:.0f}} *days* to
read 1 GB on a CPU core. Luxical 2.0 ([DatologyAI, 2026](https://arxiv.org/abs/2612.17639)) sits in between: it distills LLM
embeddings into a table of n-gram embeddings, followed by a small neural network.

The challenge is to use what an LLM knows without paying for it at test time. We do this by moving all of the LLM's work into training.
`ilogs` is an instance of Aug-imodels ([Singh et al., Nat. Commun. 2023](https://www.nature.com/articles/s41467-023-43713-1)),
specifically its Aug-Linear model: an LLM embeds each n-gram seen in training, & a linear model is fit on the average embedding of
each text's n-grams. Because everything after the embedding is linear, each n-gram reduces to a single score, & a text is classified by
averaging the scores of its n-grams.

## 2. Results {#sec-2}

Before getting into the methods, let's go deeper into the results.

### 2.1. Comparison with Luxical {#sec-2-1}

**`ilogs` matches Luxical-Two & is way faster.** We recreate the Luxical 2.0 evaluation, which averages the test scores of 8
tasks such as topic, language & emotion classification. With Qwen3-Embedding-4B as its encoder, `ilogs` scores
{{100 * main_m:.1f}} against {{100 * lux_mean:.1f}} for Luxical-Two (Table [1](#tab-0)). It reads 1 GB in {{sec_gb1:.0f}} seconds on a
single CPU core, {{dict_speedup1:.0f}}x faster than Luxical-Two. MiniLM-L6, a small transformer that we
fine-tune on each task, scores slightly higher ({{100 * m_mini:.1f}}) but is {{round(sp1_mini, -2):,.0f}}x slower than `ilogs`, & Qwen3-Embedding-0.6B
higher still ({{100 * m_q:.1f}}) but takes weeks per GB. The closest method in speed is Model2Vec, a table of token embeddings: `ilogs` is
{{sp1_m2v:.0f}}x faster & scores higher ({{100 * main_m:.1f}} against {{100 * m_m2v:.1f}}). TF-IDF, fastText & XGBoost come within 1 point of `ilogs`,
but our versions of them are {{sp1_ft:.0f}}x to {{sp1_tf:.0f}}x slower.

::: table tab-0 main
Classification score on the Luxical benchmarks, inference throughput in MiB/s of raw text & fit time per task. Parentheses: difference
or speedup against Luxical-Two (green better, orange worse). The score is the mean of 8 test
metrics (Gini or F1, x100) over 3 seeds. Fit time is for one seed, without the pretraining of Luxical-Two. See also [Table 1 notes](#tab-0-notes).
:::

::: insert tab_notes

### 2.2. Safety classifiers {#sec-2-2}

We train one classifier for each of 9 categories of harmful text, modelled on the monitors in the Kimi K3.1 card
([Goodfire](https://www.goodfire.com/research/kimi-k3-1-monitors)). We train on {{saf_n_train}} public datasets & synthetic data, & test only on
{{saf_n_unseen}} other datasets that the classifiers never saw in training.

::: details Training & test datasets
::: table tab-15 datasets
<span class="h">**Harmful**</span> & <span class="b">**benign**</span> texts per category; bars show their ratio. No part of a test dataset is in the training data of that category.
:::

**Training.** {{saf_n_train}} datasets with open licenses, largest first: {{saf_train_list}}.

**Synthetic training data.** Claude Sonnet wrote {{saf_pairs:,}} pairs of short texts, where one text violates the policy & the other does not. They
are [on Hugging Face](https://huggingface.co/datasets/imodels/ilogs-safety-synthetic). We made them in three steps:
(i) we ran an earlier classifier on training data that was held out from fitting, & on unlabeled text (the training texts of all categories &
general web text), & collected the n-grams that misled it,
(ii) we split off a fifth of these n-grams & never trained on texts written for them,
& (iii) for each n-gram, Claude Sonnet wrote pairs in which both texts contain it, so the n-gram alone can't give away the label. It saw only
the n-grams, a written policy & the kinds of text to write, not any dataset text.

**No test data was used to generate the synthetic data.** Neither the unseen test datasets nor the test splits of the training datasets were
read at any step, except to remove near-duplicates of test texts from the training data beforehand. No synthetic text is a near-duplicate of a
test text.

For sexual content involving minors, Claude wrote only benign texts, & we made no synthetic personal data. The baselines can train on the same
synthetic data; for every method, whether to use it is chosen per category. Our prompt injection classifier does not use it.

**Evaluation.** Every text is cut to its first 64 words, for all methods. The test texts are half of the texts of the unseen datasets; the other
half, with held-out splits of the training datasets, is used to choose models & training sources per category, for every method. So the test
datasets are new to training but not to selection. Test results were also visible while we developed the method, though no model was chosen on
them.

**Overlap.** Three test datasets are related to training data: other categories train on parts of Salad-Data & CyberSecEval, & Gretel PII is by
the makers of a training dataset.
:::

**`ilogs` screens text much faster than the other methods.** On 12 CPU cores, it is {{saf_x_lx:.0f}}x faster than Luxical-Two,
{{saf_x_tf:.0f}}x faster than TF-IDF & {{saf_x_ft:.0f}}x faster than fastText (Fig. [3](#fig-3)).

**The AUCs below are preliminary & favor `ilogs`.** For each category, we chose among many versions of `ilogs`, partly by their scores on the
other half of the unseen datasets. The baselines had fewer versions to choose from, & the fine-tuned Qwen3-Embedding models only one or two.
In a check that chose `ilogs` models without the unseen datasets, their mean AUC fell from about 87 to 80, below both fine-tuned models
({{saf_t06:.1f}} with 0.6B & {{saf_t4:.1f}} with 4B), & phishing fell the most. We are redoing the choice for every method without the unseen
datasets, & will update Fig. [3](#fig-3) & Table [3](#tab-14).

::: figure fig-3 safety
AUC on unseen datasets (preliminary) against inference time per GB of text on 12 CPU cores (log scale) for 9 safety categories.

The buttons switch between the mean & single categories, each with its own y-axis range.
Dotted lines: Qwen3-Embedding with all weights fine-tuned, which needs a GPU (speed not measured).
The time of Luxical-Two includes its MLP head, which ran on a GPU.
:::

::: details Results per category
::: table tab-14 safety
AUC (x100) on unseen datasets (preliminary, see text) & speed on 12 CPU cores. Shades compare the methods within each row, from lowest (pale) to highest (dark, bold), so
the same shade can mean a small or a large gap in different rows. Fine-tuned Qwen3: Qwen3-Embedding with a linear head, all weights trained, run
on a GPU (speed not measured).
:::
:::

**The model can be read directly.** Since the classifier is a dictionary, sorting its scores shows what it learned (Fig. [4](#fig-4)). The
high-stakes advice classifier looks for symptoms, doses & retirement accounts, & the phishing classifier for payments, links & drug spam.
This also exposes quirks of the training data: Perl & Python terms lower the phishing score, because every training email that mentions them is
benign.

::: figure fig-4 ngrams
N-grams that raise & lower the score of three safety classifiers.

Every 10th n-gram among the 100 highest & 100 lowest scores. A bar is the score of a text with only that n-gram, relative to an empty text;
the scale differs between classifiers. We show n-grams in at least ~1 in 3,000 training texts & leave out slurs, profanity & personal names.
:::

## 3. Methods {#sec-3}

### 3.1. Model {#sec-3-1}

Training has three steps:
(i) we fine-tune the encoder ([Qwen3-Embedding](https://huggingface.co/Qwen/Qwen3-Embedding-4B)) on the task's labeled texts,
representing each text as the average embedding of a sample of its n-grams,
(ii) the encoder embeds every 1- & 2-gram in the training texts,
& (iii) we fit a linear model on the average n-gram embedding of each text & fold it into one score per n-gram & class.
At test time, a [Numba](https://numba.pydata.org) kernel splits the text into words & looks up its n-grams in a hash table.
Fitting a task takes {{f6 / 8:.1f}} H100-hours with the 4B encoder, or {{f5 / 8 * 60:.0f}} minutes with the 0.6B one, which scores
{{100 * m5:.1f}}. The code is in [imodelsX](https://github.com/csinva/imodelsX).

::: details See how the dictionary is built
::: figure fig-2 anim
How `ilogs` builds its n-gram dictionary.

(1) The LLM is fine-tuned on the labeled texts of the task, so that n-grams that signal the same label move together. (2) It embeds each
n-gram of the training texts, & the weights *w* of the linear model turn each embedding into one score. (3) New text is classified with
these scores alone. Vectors & scores are illustrative.
:::
:::

### 3.2. Safety models {#sec-3-2}

The safety classifiers change this recipe to work better on new datasets, while still folding into one dictionary:
(i) the encoder is told the category in a one-line instruction, & is frozen or only lightly fine-tuned,
(ii) each training n-gram also gets a free weight, fitted jointly with the linear model,
(iii) the dictionary includes n-grams from the other categories & from general web text,
(iv) the linear model is also fitted on {{saf_pool / 1e6:.0f}}M unlabeled texts, labeled by a fine-tuned Qwen3-Embedding,
& (v) we average up to three such models.

The training data has {{saf_train / 1e6:.2f}}M labeled texts from {{saf_n_train}} openly licensed datasets, such as
[WildGuardMix](https://huggingface.co/datasets/allenai/wildguardmix) &
[Aegis 2.0](https://huggingface.co/datasets/nvidia/Aegis-AI-Content-Safety-Dataset-2.0). We also add {{saf_pairs:,}} pairs of
texts written by Claude Sonnet, where both texts share an n-gram but only one violates the policy (Sec. [2.2](#sec-2-2)). No test data was used to generate them.

## 4. Conclusion {#sec-4}

`ilogs` pushes text classification to a regime where it is practical to read every byte of a large text collection on a CPU.
The training code is in [imodelsX](https://github.com/csinva/imodelsX), & everything else is on
[GitHub](https://github.com/voyage-ai/ilogs)!

While effective, `ilogs` has clear limits.
First & most important, n-gram dictionaries can't handle long contexts at all. The model sees one or two words at a time & averages their
scores, so it can't connect a request to what came before it, follow a negation across a sentence, or notice an attack
spread over many steps of an agent session. Longer texts make this worse, since a short harmful passage is averaged away by the text around
it. Our safety results only use the first 64 words of each text, so they do not test this.
Second, the model ignores any n-gram that is not in its dictionary, so new slang, typos & other languages can slip past it.
Third, each new task needs labeled data & a GPU for training.

This makes `ilogs` best suited as a first pass over short chunks of text, which picks out the small fraction that a slower model with
the full context should read.

::: insert cite
