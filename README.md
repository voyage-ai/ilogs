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

<!-- user-written:start (the user's own text: agents must not edit, reword, move or delete anything up to user-written:end) -->
We will soon be swamped with agent logs, like agent traces recording how swarms built our software or did something sketchy (ex. the HF incident produced [petabytes](https://x.com/sama/status/2103567198690349362) of logs). This project aims to help [(1) store](#step-1-compression), [(2) screen](#steps-2-3), and [(3) monitor](#steps-2-3) those logs. We're pretty early in this project, so we're still focusing on step 1: compressing massive text logs!

# Step 1: Compression
<!-- user-written:end -->

LLMs are great at compressing text but slow. ilogs makes that **way faster** ([blog post](https://blog.voyageai.com/2026/12/15/way-faster-lossless-compression-with-llms/)) & makes it work across machines.


## Quickstart

Needs Python 3.11+ and a C compiler, on Linux or macOS. Runs on an NVIDIA GPU (about 12 GB free), an Apple-silicon Mac's GPU, or the CPU, with byte-identical archives on all three; the CPU is exact but very slow.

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

## Research mini projects

- **Further compression speedups** ([`research/compress_v1/`](https://github.com/voyage-ai/ilogs/tree/main/research/compress_v1/)): the finetuning, benchmarks and reports behind ilogs
  (see the [blog post](https://blog.voyageai.com/2026/12/15/way-faster-lossless-compression-with-llms/)).
- **Congruent decoding** ([`research/congruent_decoding/`](https://github.com/voyage-ai/ilogs/tree/main/research/congruent_decoding)): steering an agent's
  generation so its logs come out cheaper to compress.
- **Hutter Prize** ([`research/hutter_prize/`](https://github.com/voyage-ai/ilogs/tree/main/research/hutter_prize/)): ongoing attempt to improve the current best solutions on the hutter prize.

<a id="steps-2-3"></a>

# ⏳ Step 2 & 3 (Screening & Monitoring) coming soon!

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
