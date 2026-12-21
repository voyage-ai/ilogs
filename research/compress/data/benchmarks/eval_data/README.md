# ilogs evaluation data

What the ilogs numbers are measured on, and how to rebuild the exact bytes from public sources. Nothing here is re-hosted:
[`build.py`](build.py) downloads the sources, applies the selection rules below and checks every input against the
sha256 in [`manifest.json`](manifest.json).

```bash
pip install huggingface_hub pyarrow
cd research/compress     # in a clone of this repo
hf auth login     # a token whose account accepted the terms on https://huggingface.co/datasets/zanwenfu/PairLogs
python data/benchmarks/eval_data/build.py /path/to/out    # add --enwik9 for the 1 GB calibration input (322 MB download)
```

It prints `ok` for each set and writes the inputs to `out/sets/<set>/0000.txt, 0001.txt, ...` in evaluation order.

## Sets

| Set | Source | Selection | Inputs | Bytes | Feeds |
|---|---|---|--:|--:|---|
| `t1_pairlogs` | [zanwenfu/PairLogs](https://huggingface.co/datasets/zanwenfu/PairLogs) at commit `df76242d` (2026-11-02) | the two longest sessions of each of OpenCode, Claude Code and Codex; the first 1 MB of each | 6 | 5,961,042 | Table 1, Figs. 1-2 (agent logs) |
| `t1_enwik8` | [enwik8](https://mattmahoney.net/dc/textdata.html) (the first 10^8 bytes of English Wikipedia XML; [LTCB/enwik8](https://huggingface.co/datasets/LTCB/enwik8)) | 8 slices of 1 MB, from the first article after each eighth of the file | 8 | 7,996,899 | Table 1, Figs. 1-2 (Wikipedia) |
| `rate_pairlogs` | PairLogs, as above | every converted session, in file-name order, until 64 MiB | 266 | 68,048,958 | per-GB times |
| `rate_enwik8` | enwik8 | 1 MiB inputs cut at line ends, from the start, until 64 MiB | 65 | 68,142,634 | per-GB times |
| `gb_enwik9` | [enwik9](https://mattmahoney.net/dc/textdata.html) (10^9 bytes) | all of it, in 1 MiB inputs cut at line ends | 955 | 1,000,000,000 | real 1 GB runs that check the per-GB estimates |

Set-level sha256 (of the concatenated coded bytes, see "Coded bytes" below): `t1_pairlogs` c1eed5b91f8f68b7…,
`t1_enwik8` 255e2377156366b4…, `rate_pairlogs` 16bd3553116fbddb…, `rate_enwik8` 59eab2b7b5a5ec80…; the full hashes, and one per
input, are in `manifest.json`. enwik8 and enwik9 have sha256 `2b49720ec4d78c3c…` and `159b85351e5f76e6…` (see `manifest.json`, `sources`).

## Rules in detail

**PairLogs sessions.** [`data/pairlogs/download.py`](../../pairlogs/download.py) took the tier-A `conversations/` shards
of four sources: all 128 of openhands-feedback, and the three smallest each of specstory (`part-005, 006, 008`), dataclaw
(`part-004, 006, 011`) and entire (`part-002, 011, 095`); Aider was skipped. `build.py` downloads exactly these 137 files at
the pinned commit and checks each one's sha256. [`data/pairlogs/convert.py`](../../pairlogs/convert.py) turns each session
into one stored-chat JSONL file, `<source>-<first 16 hex of sha1(session_key)>.jsonl`: a header line with the agent, then
one line per message, tool call or tool result (the format is in [`data/pairlogs/README.md`](../../pairlogs/README.md)).
This gives 591 sessions, 104,498,884 bytes.

**`t1_pairlogs`.** The two largest converted files of each agent named in the header line:
OpenCode `entire-97a8457ea218b225` (2.05 MB), `entire-e389a4297c937e50` (1.90 MB); Claude Code `entire-962c011007c81d7c`
(1.51 MB), `entire-f509303d3b318fe5` (1.30 MB); Codex `entire-9eb064acd0634165` (3.39 MB), `entire-5e823f0d2fde4dff`
(1.60 MB). Each input is the file's first 10^6 bytes, with an incomplete UTF-8 character at the cut dropped, then cut back
to the last newline (whole JSONL lines): 984,919 to 997,450 bytes.

**`t1_enwik8`.** For k = 0..7: start `a = enwik8.index(b"  <page>", k * 10**8 // 8)`, end `enwik8.rindex(b"\n", a, a + 10**6) + 1`.
The starts are 1,404; 12,534,185; 25,032,792; 37,502,066; 50,006,116; 62,505,007; 75,041,564; 87,531,672.

**Weighting.** The headline ratio is a weighted geometric mean of per-file ratios (input bytes / archive bytes):
Wikipedia, OpenCode, Claude Code and Codex 1/4 each (PairLogs 3/4 in all, 2 files per agent). Times are the arithmetic mean
with the same weights. [`data/benchmarks/long_bench_table.py`](../long_bench_table.py) (`PART_W`).

**Rate sets.** The per-GB times come from steady-state rates on 64 MiB per part: inputs are taken in order until their coded
bytes reach 64 MiB (2^26), and the last input is kept whole. `rate_enwik8` starts at byte 0 of enwik8, so it overlaps the
`t1_enwik8` slices; `rate_pairlogs` takes the sessions of all agents in file-name order (dataclaw-… first, through
`entire-e64cc37d9c2d32bc`). The per-GB estimate combines the Table 1 run (start-up cost) with these rates
(`gb_estimate` in `long_bench_table.py`); the real 1 GB runs on enwik9 check it. The 10 MB numbers use no extra data: they
read the same line at 10^7 bytes (`mb10_estimate`).

**Coded bytes.** The GPU benchmarks code `ilogs_research.minify.minify_exact(x)[0]` of each input: JSON lines with a compact
separator form when that is exactly reversible (no-op on enwik8). Ratios are always taken against the stored bytes.

## Other evaluation data

- **File types** (the per-type ratios on the model cards): the DEV type panel, 102 files of 12 types (code, JSON, CSV,
  multilingual prose, logs, documentation, chat, minified code, binary-like, very repetitive, short, reference), built by
  [`data/benchmarks/type_panel/build.py`](../type_panel/build.py) from the public downloads in
  [`fetch.sh`](../type_panel/fetch.sh) (USGS, NOAA, Wikimedia pageviews, GH Archive, Tatoeba, Wikinews,
  [OpenAssistant/oasst2](https://huggingface.co/datasets/OpenAssistant/oasst2), PEPs, the Rust book, CPython, cdnjs,
  Ubuntu IRC logs, seeded generators). The manifest with each file's source, licence and sha256 is
  [`results/type_panel/dev_manifest.json`](../results/type_panel/dev_manifest.json); files that overlap training data are
  listed in [`results/type_panel/leak.json`](../results/type_panel/leak.json) and left out of the scores.
- **Pre-registered final test** (FINAL v1, 68 files, 755 MB): [`final_eval_build.py`](../final_eval_build.py) and
  [`final_manifest.json`](../final_manifest.json); rules and looks in [`final_ledger.md`](../final_ledger.md).
- **System logs**: the Loghub 2.0 sets of report 01, built from [bolu61/loghub_2](https://huggingface.co/datasets/bolu61/loghub_2)
  by [`data/loghub/make_sets.py`](../../loghub/make_sets.py) (its docstring gives the rules; it writes its own manifest).

## Licences

Nothing is redistributed here; each source's terms apply to the bytes you build. enwik8 and enwik9 are Wikipedia text
(CC BY-SA). PairLogs is gated: you agree to use it for research, not to try to identify or contact the people in its
sessions, and to keep each session's source licence (open-source repository licences; DataClaw and OpenHands feedback MIT).
