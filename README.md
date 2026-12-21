<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/logo_dark.svg">
  <img src="https://raw.githubusercontent.com/voyage-ai/ilogs/main/.github/logo.svg" width="239" alt="ilogs">
</picture>
</p>
<p align="center">
  <a href="https://blog.voyageai.com/2026/12/15/way-faster-lossless-compression-with-llms/">📝 blog post</a> •
  <a href="https://voyage-ai.github.io/ilogs/docs/">📖 docs</a> •
  <a href="#quickstart">🚀 quickstart</a>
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
    alt="Left: compression ratio against time per GB; ilogs-compress reaches 12.7x at about 20 minutes per GB (zip + unzip), faster than language-model compressors. Right: classification score against time per GB; ilogs-classifier scores 77.0 at under a second per GB, faster than TF-IDF, fastText and Luxical-Two.">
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

- **Models:** [imodels/ilogs-lm](https://huggingface.co/imodels/ilogs-lm) (default) and
  [imodels/ilogs-lm-long](https://huggingface.co/imodels/ilogs-lm-long) (`--long`), downloaded on first use. Archives
  record their model, so decompression needs no flags.
- **Safe:** every frame is checked by length and CRC32. `--verify` (always on with `--rm`) decodes each archive before
  writing it, and `ilogs --doctor` checks that a machine reproduces archives exactly.
- **Any input:** text goes to the model; binary or tiny inputs fall back to xz.

The [docs](https://voyage-ai.github.io/ilogs/docs/) cover every option, the Python API, memory use, offline installs and
troubleshooting.

# Step 2: Classification

Flagging logs (ex. for jailbreaks or prompt injection) needs a classifier cheap enough to run over every byte. ilogs-classifier
uses an LLM only during training, so at test time it's just a dictionary lookup on the CPU
([blog post](https://voyage-ai.github.io/ilogs/research/classify/)):

1. Fine-tune an LLM embedding model ([Qwen3-Embedding](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)) on the task's labeled texts.
2. Embed every word 1- and 2-gram seen in training and fit a linear model on top, which reduces to one score per n-gram.
3. Classify new text by adding up the scores of its n-grams, with no LLM.

Results on 12 CPU cores:

- **Luxical 2.0 benchmark** ([DatologyAI, 2026](https://arxiv.org/abs/2612.17639), 8 tasks): score 77.0 vs 76.8 for
  [Luxical-Two](https://huggingface.co/DatologyAI/luxical-two), while classifying **41x faster** (1,120 MiB/s, under a
  second per GB). TF-IDF (76.6) and fastText (76.2) run 17x and 8x slower than ilogs-classifier.
- **9 safety categories** (offensive cyber, phishing, jailbreaks, toxicity, prompt injection, personal data, ...):
  AUC 91.9 vs 90.0 for Luxical-Two and 88.9 for TF-IDF, and 86.4 on datasets never seen in training (Luxical-Two 78.2, TF-IDF 79.6),
  scoring text **114x faster** than Luxical-Two and 37x faster than TF-IDF.
- **Tradeoff:** no pretraining, but each task fine-tunes an LLM (13 H100-minutes with the 0.6B encoder, 1.8 H100-hours
  with 4B), and the model only knows n-grams seen in training.

The code is in [imodelsX](https://github.com/csinva/imodelsX), with the experiments in
[`research/classify/`](https://github.com/voyage-ai/ilogs/tree/main/research/classify/).

<a id="step-3-search"></a>

# ⏳ Step 3: Search (coming soon!)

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

ilogs compression builds on [gptzip](https://github.com/jxmorris12/gptzip) (Apache-2.0).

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
