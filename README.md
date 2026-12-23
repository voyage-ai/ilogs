<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/logo_dark.svg">
  <img src="https://raw.githubusercontent.com/voyage-ai/ilogs/main/.github/logo.svg" width="239" alt="ilogs">
</picture>
</p>
<p align="center">
  <a href="https://voyage-ai.github.io/ilogs/research/">📝 blog posts</a> •
  <a href="https://voyage-ai.github.io/ilogs/docs/">📖 docs</a> •
</p>
<p align="center">
  <a href="https://pypi.org/project/ilogs/"><img src="https://img.shields.io/pypi/v/ilogs?color=blue"></a>
  <img src="https://img.shields.io/badge/license-Apache--2.0-blue">
  <img src="https://img.shields.io/badge/python-%E2%89%A53.11-blue">
  <img src="https://img.shields.io/badge/torch-%E2%89%A52.5-blue">
  <img src="https://img.shields.io/badge/status-Early%20research-023430">
</p>
<p align="center">
  <img src="https://raw.githubusercontent.com/voyage-ai/ilogs/main/.github/fig_overview.svg" width="100%"
    alt="Left: compression ratio against time per GB; ilogs-compress reaches 12.7x at about 20 minutes per GB (zip + unzip), faster than language-model compressors. Right: classification score against time per GB; ilogs-classify scores 77.0 at about 5 seconds per GB on one CPU core, faster than Model2Vec, fastText, TF-IDF, XGBoost and Luxical-Two; only the much slower transformers MiniLM-L6 and Qwen3-Embedding-0.6B score higher.">
</p>

<!-- user-written:start (the user's own text: agents must not edit, reword, move or delete anything up to user-written:end) -->
We will soon be swamped with agent logs, like agent traces recording how swarms built our software or did something sketchy (ex. the HF incident produced [petabytes](https://x.com/sama/status/2103567198690349362) of logs). This project builds monitorability by helping to [(1)](#step-1-compression) compress, [(2)](#step-2-classification) classify, and [(3)](#step-3-search) search those logs. We're pretty early in this project, so still fleshing it out!

# Step 1: Compression
<!-- user-written:end -->

LLMs are great at compressing text but slow. ilogs makes that **way faster** ([blog post](https://blog.voyageai.com/2026/12/15/way-faster-lossless-compression-with-llms/)) & makes it work across machines.


## Quickstart

Needs Python 3.11+ and a C compiler, on Linux or macOS. Runs on an NVIDIA GPU (about 12 GB free), an Apple-silicon Mac's GPU, or the CPU, with byte-identical archives on all three; the CPU is exact but slow.

```bash
pip install ilogs
ilogs app.log                    # writes app.log.ilog, keeps app.log
ilogs --decompress app.log.ilog  # restores app.log byte for byte
ilogs --long app.log             # higher ratio (14.6 vs 12.7), about 7x slower
ilogs --list app.log.ilog        # model, sizes and ratio
```

```python
import ilogs
blob = ilogs.compress(open("app.log", "rb").read())
assert ilogs.decompress(blob) == open("app.log", "rb").read()
ilogs.compress_file("app.log")              # any size, streamed
```

- **Models:** 🤗 [ilogs-lm](https://huggingface.co/imodels/ilogs-lm) (default) and
  🤗 [ilogs-lm-long](https://huggingface.co/imodels/ilogs-lm-long) (`--long`), downloaded on first use. Archives
  record their model, so decompression needs no flags.
- **Safe:** every frame is checked by length and CRC32. `--verify` (always on with `--rm`) decodes each archive before
  writing it, and `ilogs --doctor` checks that a machine reproduces archives exactly.
- **Any input:** text goes to the model; binary or tiny inputs fall back to xz.

The [docs](https://voyage-ai.github.io/ilogs/docs/) cover every option, the Python API, memory use, offline installs and
troubleshooting.

# Step 2: Classification

Flagging text (ex. phishing or prompt injection) needs a classifier cheap enough to run over every byte. ilogs makes that faster
([blog post](https://voyage-ai.github.io/ilogs/research/classify/)) by using an LLM only during training: at run time, every word is just a
dictionary lookup. The drawback is a one-time increased cost for fitting the classifier (or you can use one of our pre-fit classifiers).

## Quickstart

Runs on any CPU, on Linux or macOS. No GPU needed.

```bash
pip install ilogs
ilogs classify messages.txt                   # prints the flagged lines, for 9 safety categories
ilogs classify messages.txt -c phishing,pii   # only these categories
ilogs classify messages.txt --top 20          # the 20 highest-scoring lines per category
```

```python
import ilogs
ilogs.classify("Verify your card details at the link below.", "phishing")   # {"phishing": 0.94}

clf = ilogs.train_classifier(texts, labels)   # your own categories, from a list of texts and labels
clf.predict("a new text")
clf.save("mine.safetensors")                  # ilogs.load_classifier("mine.safetensors") loads it anywhere
```

- **Pretrained categories:** prompt injection, jailbreaks, phishing, offensive cyber, toxicity, self-harm, high-stakes advice, personal data &
  sexual content involving minors (🤗 [ilogs-classifiers](https://huggingface.co/imodels/ilogs-classifiers), about 30 MB each, downloaded on
  first use).
- **Fast:** one CPU core scores about 100 MB of text per second per category, & more cores scale it up. On the Luxical 2.0 benchmark (8 tasks),
  ilogs scores 77.0 at 51x the speed of [Luxical-Two](https://huggingface.co/DatologyAI/luxical-two) (76.8) & 3x that of
  [Model2Vec](https://github.com/MinishLab/model2vec) (75.4).
- **A first pass, not a verdict:** scores rank text well, but the default cutoff catches only the clearest cases, & prompt injection & jailbreaks are
  for messages rather than raw agent logs, where they flag too much. The
  [docs](https://voyage-ai.github.io/ilogs/docs/classify.html) list how much each category catches.

The [docs](https://voyage-ai.github.io/ilogs/docs/classify.html) cover every option, the Python API, training tips and offline installs.

<a id="step-3-search"></a>

# ⏳ Step 3: Search (coming soon!)

This is still very rough, but if you want to look at it, [here is an early write-up of our results on the search](https://voyage-ai.github.io/ilogs/research/search/).

# Research mini projects

- **Further compression speedups** ([`research/compress/`](https://github.com/voyage-ai/ilogs/tree/main/research/compress/)): the finetuning, benchmarks and reports behind ilogs
  (see the [blog post](https://blog.voyageai.com/2026/12/15/way-faster-lossless-compression-with-llms/)).
- **Congruent decoding** ([`research/congruent_decoding/`](https://github.com/voyage-ai/ilogs/tree/main/research/congruent_decoding)): steering an agent's
  generation so its logs come out cheaper to compress.
- **Hutter Prize** ([`research/hutter_prize/`](https://github.com/voyage-ai/ilogs/tree/main/research/hutter_prize/)): ongoing attempt to improve the current best solutions on the hutter prize.
- **Ultra-fast classifiers** ([`research/classify/`](https://github.com/voyage-ai/ilogs/tree/main/research/classify/)): the
  benchmarks and safety classifiers behind [Step 2](#step-2-classification).
- **Fast corpus search** ([`research/search/`](https://github.com/voyage-ai/ilogs/tree/main/research/search/)): groundwork for
  [Step 3](#step-3-search). fsx, an FM-index with GPU suffix-array builds, indexes FineWeb text 9x (CPU) to 38x (GPU)
  faster than [infini-gram mini](https://infini-gram-mini.io/) and 1 TB in 24 min on one node; counts are 6x faster and
  snippets 27x faster, at 3.9x the index size.

# Acknowledgements

- Compression builds on [gptzip](https://github.com/jxmorris12/gptzip)
- Classification builds on [aug-imodels](https://github.com/csinva/imodelsX)
- Search builds on [infini-gram-mini](https://github.com/xuhaoxh/infini-gram-mini)

Please cite ilogs if you use it in an academic work :)

```bibtex
@software{
	voyage2026ilogs,
	title        = {ilogs: A package for interpreting enormous AI logs},
	year         = {2026},
	author       = {{Voyage AI team}},
	organization = {Voyage AI},
	url          = {https://github.com/voyage-ai/ilogs},
}
```
