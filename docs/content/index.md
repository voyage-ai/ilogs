---
title: Home
---

# Compress and classify agent logs

ilogs helps you keep and monitor large amounts of text, such as the logs of AI agents. It has two parts that work on their own or together.

<div class="cards">
<a class="card" href="compress.html"><h3>Compress</h3><p class="stat">12.7x smaller</p><p class="what">agent logs and Wikipedia; gzip reaches 3.8x</p>
<p>Lossless compression with a small language model. Files come back byte for byte.</p>
<p class="meta">Runs on an NVIDIA GPU or an Apple-silicon Mac, and slowly on a CPU.</p><p class="go">Compress guide &rarr;</p></a>
<a class="card b" href="classify.html"><h3>Classify</h3><p class="stat">100 MB per second</p><p class="what">of text on one CPU core, for one category</p>
<p>Score text for nine safety categories, or train a classifier on your own labels. Every word is a table lookup.</p>
<p class="meta">Runs on any CPU. No GPU needed.</p><p class="go">Classify guide &rarr;</p></a>
</div>

## Install

```bash
pip install ilogs
```

Needs Python 3.11+ and a C compiler (`gcc` or `clang`; on a Mac, `xcode-select --install`), on Linux or macOS. Model files
download from the Hugging Face Hub the first time each part is used, and are cached.

To work on ilogs itself: `git clone https://github.com/voyage-ai/ilogs && cd ilogs && pip install -e ".[dev]"`.

## Quickstart

<div class="two">
<div markdown="1">

<h3>Compress</h3>

```bash
ilogs app.log          # app.log.ilog
ilogs -d app.log.ilog  # app.log
```

```python
import ilogs

data = open("app.log", "rb").read()
blob = ilogs.compress(data)
assert ilogs.decompress(blob) == data
```

</div>
<div markdown="1">

<h3>Classify</h3>

```bash
# print the flagged lines
ilogs classify messages.txt
```

```python
import ilogs

text = "Verify your card details now"
ilogs.classify(text, "phishing")

clf = ilogs.train_classifier(texts, labels)
clf("a new text")
```

</div>
</div>

## Which part do I need?

| I want to | Use | Runs on |
|---|---|---|
| store logs in less space and get them back exactly | [`ilogs FILE`](compress.html) | GPU, Mac or CPU |
| find messages with phishing, personal data or a prompt injection | [`ilogs classify FILE`](classify.html#pretrained-classifiers) | CPU |
| sort text into my own categories | [`ilogs.train_classifier`](classify.html#train-your-own) | trains on a GPU, Mac or CPU; runs on a CPU |

## How they compare

<figure><img src="assets/fig_overview.svg" alt="Compression ratio and classification score against time per GB of text, for ilogs and other methods">
<figcaption>Up and to the left is better. The blog posts explain how each method was run:
<a href="https://blog.voyageai.com/2026/12/15/way-faster-lossless-compression-with-llms/">compression</a> and
<a href="https://voyage-ai.github.io/ilogs/research/classify/">classification</a>.</figcaption></figure>

## Read more

- Guides: [Compress](compress.html) and [Classify](classify.html). Reference: [command line](cli.html) and [Python](python.html).
- Blog posts: [Way faster lossless compression with LLMs](https://blog.voyageai.com/2026/12/15/way-faster-lossless-compression-with-llms/)
  and [Faster CPU text classification](https://voyage-ai.github.io/ilogs/research/classify/).
- Code: [github.com/voyage-ai/ilogs](https://github.com/voyage-ai/ilogs).
