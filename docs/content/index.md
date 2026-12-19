---
title: Guide
---

# ilogs

ilogs is a lossless compressor for text and logs. A small language model predicts each next token (on an NVIDIA GPU, an
Apple-silicon Mac or the CPU), and an arithmetic coder spends fewer bits on tokens the model expects. On coding-agent logs and Wikipedia it reaches a
compression ratio of about 12.7, against 3.8 for gzip -9 and 5.4 for xz -9e. Decompression restores the input byte for byte.

Reference: [command line](cli.html) and [Python API](python.html). Background and benchmarks:
[blog post](https://blog.voyageai.com/2026/12/15/way-faster-lossless-compression-with-llms/).

## Install

Requirements: Python 3.11+ and a C compiler, on Linux or macOS, and one of the engines below (ilogs picks the
fastest one present and checks it before it starts).

```bash
pip install ilogs         # builds three small C extensions (needs a C compiler)
ilogs --doctor            # checks the machine, downloads the weights, runs the self-test
```

To work on ilogs itself, install from a clone instead:
`git clone https://github.com/voyage-ai/ilogs && cd ilogs && pip install -e ".[dev]"`.

The weights download from the Hugging Face Hub on first use (a pinned revision, checked by sha256).
<details><summary>Offline machines</summary>

On a machine that has the weights, write a bundle with `python -m ilogs.bundle` and copy it over, then point
`ILOGS_HOME` at it. ilogs then never downloads anything, and archives are byte-identical either way.
</details>

## Hardware

ilogs runs the same integer model on three engines. Archives are byte-identical whichever engine writes them, and any
engine decompresses archives written by any other.

| Engine | Picked when | Speed per GB (default model) |
|---|---|---|
| NVIDIA GPU (CUDA) | an NVIDIA GPU of compute capability 8.0+ (A100, H100 and later) with 12 GB free | about 8 min to compress, 15 min to decompress (H100) |
| Apple-silicon Mac (Metal) | no NVIDIA GPU, on an Apple-silicon Mac | about 1.5-2 h to compress, 2.2-2.7 h to decompress (M5 Max) |
| CPU | neither GPU is present, on Linux or macOS | slower: about 1-2.5 min per MB to compress, 1.5-3.5 min per MB to decompress (16 cores, Xeon 8468V, default model on code to `--long`; similar on an 18-core M5 Max); for small files |

`--long` is several times slower on every engine. Set `ILOGS_DEVICE` to `cuda`, `mps` or `cpu` to choose an engine
yourself. On the CPU the first run checks the machine (about 2 min) and `OMP_NUM_THREADS` sets the number of threads.
`ilogs --doctor` shows which engine this machine uses.


## Quickstart

```bash
ilogs app.log                 # writes app.log.ilog, keeps app.log
ilogs -d app.log.ilog         # restores app.log byte for byte
ilogs -l app.log.ilog         # model, sizes and ratio (no GPU needed)
```

```python
import ilogs
blob = ilogs.compress(open("app.log", "rb").read())
assert ilogs.decompress(blob) == open("app.log", "rb").read()
```

## Models

{{models}}

An archive records which model wrote it, so decompression always picks the right one. Choose the model only when
compressing.

## Speed and compression ratio

On one H100 with 8 CPU cores (16 threads), for a mix of 3/4 coding-agent logs and 1/4 Wikipedia (times estimated from
measured runs, as in the blog post):

| | 1 GB: compress | 1 GB: decompress | compression ratio | 10 MB: compress / decompress |
|---|---|---|---|---|
| `default` | about 8 min | about 12 min | about 12.7 | about 8 s / 27 s |
| `long` | about 26 min | about 1.9 h | about 14.6 | not measured |

The 10 MB times include loading the model.

<details><summary>Memory use</summary>

- GPU: each process checks for 12 GB of free GPU memory before it starts, then sizes its KV cache once: up to 40 GB,
  and at most 60% of the free memory (40% if another process already uses the GPU, 25% in a worker of a process pool).
  `ILOGS_GPU_GB` lowers the cap further. The cache size changes speed, not the archive.
- Host: files of any size are processed in frames of up to 1 GiB, so host memory does not grow with the file size.
</details>

## Input types

<details><summary>Text, nearly-text and binary input</summary>

- **Text** (UTF-8) is coded by the model.
- **Mostly text** with a few invalid bytes (up to 5%: stray binary, Latin-1, text database files) is also coded by the
  model, with each invalid byte carried as a private-use character.
- **Binary** data (executables, already-compressed files, UTF-16, legacy CJK encodings) and **tiny** inputs go to LZMA2
  (as in xz), which codes them better. Text frames are also tried with LZMA2, and the smaller result is kept.

Every frame stores its length and a CRC32, which decompression checks.
</details>

<details><summary>Checks that make deleting the originals safe</summary>

- On first load on each machine, a model must reproduce a known archive exactly (the self-test); otherwise ilogs refuses
  to run.
- `--verify` / `verify=True` decodes each archive before handing it out; `ilogs --rm` always does.
- Archives record the hashes of the weights and tokenizer, so an install with different weights fails at once with
  `CoderMismatch` instead of after a long decode.
- Research flags that would change archive bytes are refused unless `ILOGS_RESEARCH=1`.
</details>

## Environment variables

{{env}}

## Troubleshooting

<details><summary><code>FormatError</code>: not an ilogs archive, or truncated / corrupted</summary>

The file is not an `.ilog` archive, was cut short (an interrupted copy), or was damaged. `ilogs -l FILE` shows whether
the header is readable. Archives written by pre-release ilogs builds are not read by this version.
</details>

<details><summary><code>CoderMismatch</code>: the weights or tokenizer differ</summary>

The archive was written with different weights than the ones installed. `ilogs -l -v FILE` prints the ilogs version and
environment that wrote it; install that version (or its weights bundle) to decompress.
</details>

<details><summary>Out of GPU memory, or several jobs on one GPU</summary>

Each process needs 12 GB free when it starts and then takes part of the free memory for its KV cache (see *Memory use*).
If later processes find less than 12 GB free, set `ILOGS_GPU_GB` (in GB, for example `ILOGS_GPU_GB=8`) for each process
so they fit together. This changes speed, not the archive.
</details>

<details><summary>Weights do not download</summary>

The Hugging Face cache must be writable (set `HF_HOME` to a writable directory). Behind a firewall, use a bundle (see
*Offline machines* above).
</details>

<details><summary>The self-test or <code>--doctor</code> fails</summary>

Run `ilogs --doctor` and read the failing line: it names the package version, compiler, GPU or weights problem. The
self-test failing means this machine would not reproduce archives exactly, so ilogs will not run there.
</details>
