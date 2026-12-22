---
title: Command line
---

# Command line

[`ilogs FILE`](#compress) compresses and [`ilogs classify FILE`](#classify) classifies.

## Compress {#compress}

`ilogs` works like gzip or zstd: it writes `FILE.ilog` next to each `FILE` and keeps the input unless you pass `--rm`.

{{cli_usage}}

### Common tasks

```bash
ilogs app.log                     # compress: app.log -> app.log.ilog
ilogs -d app.log.ilog             # decompress: app.log.ilog -> app.log
ilogs *.log                       # many files, one archive each
ilogs --long app.log              # higher ratio, about 7x slower
ilogs --fast app.log              # for CPUs: less time both ways, ratio 2-13% lower
ilogs --rm *.log                  # compress, check each archive, then delete the inputs
ilogs -c app.log > out.ilog       # to stdout
cat app.log | ilogs > out.ilog    # from stdin
ilogs -d -c out.ilog | less       # decompress to stdout
ilogs -l *.ilog                   # model, sizes and ratio, without a GPU
ilogs -t app.log.ilog             # check an archive decodes, write nothing
ilogs --doctor                    # can this machine run ilogs?
```

### Options

{{cli_options}}

### Details

<details><summary>Output names and overwriting</summary>

- Compressing `FILE` writes `FILE.ilog`; decompressing `FILE.ilog` writes `FILE`. `-o` sets the name for a single input.
- An existing output stops ilogs with an error unless you pass `-f`.
- Output is written to `NAME.part` and renamed when complete, so an interrupted run never leaves a half-written file
  under the final name.
</details>

<details><summary>stdin and stdout</summary>

- With no files, or with `-`, ilogs reads stdin and writes stdout.
- ilogs refuses to write an archive to a terminal; redirect stdout or pipe it on.
- With no files and nothing piped in, ilogs prints an error instead of waiting.
</details>

<details><summary>Exit codes</summary>

| code | meaning |
|---|---|
| 0 | every file succeeded (`--doctor`: every check passed) |
| 1 | at least one file failed; the others are still processed, and each error is printed (`--doctor`: a check failed) |
| 2 | invalid arguments, such as `--long` with a different `--coder`, or `-o` with several inputs |
</details>

<details><summary>Progress bar</summary>

Drawn on stderr only when it is a terminal and a job runs for more than a second. It shows the share done, the bytes
and the estimated time left, measured from the first coded byte (model loading excluded). `-q` turns it off.
</details>

## Classify {#classify}

`ilogs classify` scores each line of text files on the CPU and prints the flagged lines as `file:line`, category, score and the text that
scored highest. See the [guide](classify.html) for what each category means and how far to trust it.

{{classify_usage}}

### Common tasks {#classify-tasks}

```bash
ilogs classify messages.txt                        # flagged lines, all nine categories
ilogs classify messages.txt -c phishing,pii        # only these categories
ilogs classify *.txt -c phishing --cutoff 0.9      # stricter
ilogs classify messages.txt -c phishing --top 20   # the 20 highest-scoring lines
ilogs classify messages.txt --json > scores.jsonl  # every line's scores
ilogs classify mail.txt -c spam.safetensors        # a classifier you trained
cat messages.txt | ilogs classify -c pii           # from stdin
```

### Options {#classify-options}

{{classify_options}}

The exit code is 0 if every file was read, 1 if one could not be read or a classifier could not be loaded, and 2 for invalid arguments.
Flagged lines do not change it. To compress a file named `classify`, write `ilogs ./classify`.
