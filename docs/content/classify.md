---
title: Classify
---

# Classify

`ilogs.classify` scores text with a dictionary that holds one score per word and per pair of words. A language model is used
only to train the dictionary, so scoring runs on any CPU: one core scores about 100 MB of text per second per category. How it works and benchmarks:
[Faster CPU text classification](https://voyage-ai.github.io/ilogs/research/classify/) (blog post). Reference:
[command line](cli.html#classify) and [Python API](python.html#classify).

## Quickstart

On the command line, each line of a file is one text:

```bash
ilogs classify messages.txt                        # flagged lines, all nine categories
ilogs classify messages.txt -c phishing,pii        # only these categories
ilogs classify messages.txt -c phishing --top 20   # the 20 highest-scoring lines
ilogs classify messages.txt --json > scores.jsonl  # every score
```

In Python:

```python
import ilogs

ilogs.classify("Verify your card details at the link below.")   # {category: score} for all nine
ilogs.classify(texts, "phishing")["phishing"]                    # one array, one score per text

clf = ilogs.load_classifier("phishing")
clf(texts)                # scores between 0 and 1; 0.5 and above counts as flagged
clf.explain(texts[0])     # the words that moved the score most
```

## Pretrained classifiers

{{categories}}

These are the classifiers of the [blog post](https://voyage-ai.github.io/ilogs/research/classify/), with its test scores (AUC: 100 is perfect,
50 is chance). *Caught* and *flagged* are at the default cutoff of 0.5. *Other text* is public datasets that were not used in training. Real agent
logs are 1,168 chunks of public sessions from sources that were not used in training. There are no harmful agent logs to test
`sexual_minors` on.

**They work best on agent logs.** The harmful agent logs in the test were written by Claude, in the same way as many of the training texts, so expect
less on real ones. On other text, `phishing` and `prompt_injection` are close to chance (AUC 54), and `cyber` and `sexual_minors` are weak.

**Use the scores to rank, not to block.** How much a category catches at 0.5 varies a lot. To catch more, lower `--cutoff`, or read the highest
scores with `--top` and check them with a slower model or by hand. If you have labels of your own, a classifier [trained on them](#train-your-own) will
usually do better.

<details><summary>How long texts are scored</summary>

The pretrained classifiers were trained on texts of up to 64 words. A longer text is cut into chunks of 64 words, and its score is that
of its highest chunk; the command line prints that chunk. Text without spaces, such as compact JSON, is cut after 512 words and symbols. The more chunks a text has, the more likely one is flagged by chance, so use
a higher cutoff for long documents.
</details>

<details><summary>What the classifiers cannot see</summary>

They look at one or two words at a time. They miss anything that depends on context across a text, on word order beyond pairs, or on
words that are not in the dictionary, such as new slang, typos and most languages other than English.
</details>

<details><summary>Training data and licenses</summary>

The classifiers were trained on public datasets with open licenses, on agent logs labeled or written by Claude, and on pairs of texts written by Claude.
The [blog post](https://voyage-ai.github.io/ilogs/research/classify/) lists every dataset, and the agent logs are
[on Hugging Face](https://huggingface.co/datasets/imodels/ilogs-safety-synthetic). The classifier files store hashes and scores, not text.
</details>

<details><summary>Offline machines</summary>

Copy `<category>.safetensors` from [the Hub repository]({{hub}}) to `~/.cache/ilogs/classifiers/` (or `$ILOGS_HOME/classifiers/`).
ilogs then uses those files and downloads nothing.
</details>

## Train your own

Give `train_classifier` a list of texts and a list of labels. A few hundred texts per class are enough to start, and any number of
classes from 2 to 250 works.

```python
import ilogs

texts = ["I was charged twice this month", "The app crashes when I log in", ...]
labels = ["billing", "bug", ...]

clf = ilogs.train_classifier(texts, labels)
clf.predict("My invoice is wrong")      # "billing"
clf.save("support.safetensors")
```

Then use the file anywhere, without a GPU or the training data:

```python
clf = ilogs.load_classifier("support.safetensors")
```

Training takes seconds to a minute. For example, on 20,000 arXiv abstracts with 40 subjects, it takes 8 seconds from words alone (71.0%
accuracy) or 30 seconds with embeddings on one H100 (72.0%); TF-IDF with logistic regression gets 71.3%.

With two classes, the saved file also works on the command line: `ilogs classify messages.txt -c spam.safetensors`.



<details><summary>Getting better accuracy</summary>

- **Add texts like the ones you will score**, above all benign ones. A classifier trained on short messages can misjudge code or logs.
- **Embeddings:** with a GPU or an Apple-silicon Mac, training also embeds the words of your texts with
  [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) (a 1.2 GB download, once), so words with similar meanings share
  what is learned. `instruction="Judge whether this text fragment is about billing"` tells it what to look for. On a CPU-only machine,
  training uses words alone unless you pass `encoder="Qwen/Qwen3-Embedding-0.6B"`; `encoder=None` always does.
- **Long texts with a short telling passage:** `window=64` scores chunks of 64 words and keeps the highest, as the pretrained classifiers do.
- Training holds out a tenth of the texts to choose its settings and reports accuracy on them, also in `clf.info["held_out"]`.
- For the highest accuracy, fine-tune the encoder on your task first, as in the blog post
  ([imodelsX](https://github.com/csinva/imodelsX)).
</details>
