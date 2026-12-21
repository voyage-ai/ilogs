# PairLogs benchmark sample

The 20 real developer and coding-agent sessions in `sample/` are 1,129,603 bytes and 1,169 lines in total: 10 OpenCode sessions (from the entire source) and 10 Cursor sessions (entire and specstory). They are in the same stored-chat JSONL format as `../swe_chat` (defined in `../chat_jsonl.py`). `sample_table.parquet` holds the same sessions with one typed row per line.

## Source and licence
- Dataset: [zanwenfu/PairLogs](https://huggingface.co/datasets/zanwenfu/PairLogs), version 2026-11-02. Access is gated: you accept the terms on the Hugging Face page. The terms say: use the data for research, do not try to identify or contact the people in the sessions, and respect each session's source licence.
- Licences are per source (`raw/LICENSE.md`):
  - Session text from GitHub repositories keeps the repository's licence (tier A holds text only from repositories under a recognised open licence).
  - DataClaw and OpenHands feedback sessions are MIT.
  - The pipeline's labels and layout are CC BY 4.0.
- The publishers masked secrets, emails and names in paths (for example `user_0a329be7`); this masking is imperfect.
- Subset: tier-A `conversations/` shards only, about 30 MB under `/data20/chandan.singh/data/pairlogs/raw/` (`download.py`):
  - openhands-feedback: all 128 shards
  - specstory, dataclaw, entire: the 3 smallest shards each

## Aider filter
Every session in which any row has `source` or `agent` containing "aider" (case-insensitive) is dropped. The Aider shards (5,948 sessions in the full dataset) were not downloaded, and no downloaded row names Aider. So 0 rows were dropped by the filter here.

| source | sessions kept | rows kept | dropped (Aider) |
|---|--:|--:|--:|
| entire | 245 | 71,918 | 0 |
| openhands-feedback | 229 | 20,240 | 0 |
| specstory | 72 | 2,900 | 0 |
| dataclaw | 45 | 4,301 | 0 |
| aider | not downloaded | | all |

Agents among the kept sessions: OpenHands 229, Claude Code 179, Codex 61, unknown 50, OpenCode 25, Cursor 14, Copilot CLI 11, Pi 7, VS Code Copilot 7, others 8.

## Format and mapping
- Line 0 is a header: `{"type": "session", "session_id", "session_key", "agent", "source", "repo", "timestamp"}`.
- Each source row of `conversations` (one per message, tool call or tool result) becomes one line, in shard order. That order was checked to be sorted by `turn_number`, `content_block_index`.
- `type`: `text` is written as `message`, `thinking` as `reasoning`. `tool_call`, `tool_result` and the other kinds (`notice`, `queued`, `command`, `interrupt`, `shell`, `compaction`, `rejection`, `plan`, `annotation`) keep their kind name.
- `role`: `user`, `assistant` (also for `tool_use`), `tool` (for `tool_result`), `system` (for `metadata`).
- `timestamp` is written as ISO UTC with microseconds. `model` appears on assistant lines.
- `tool_call` lines carry `tool_name`, `tool_call_id`, and `tool_input` (the parsed `tool_input_json`). `content` is written only when it differs from `tool_input_json`; it is the same in 97.6% of rows.
- `tool_result` lines carry `tool_output` and `is_error`.
- Dropped:
  - Pipeline labels and bookkeeping: `actor`, `typed_by_developer`, `pushback`, `prompt_*`, `category`, `bash_category`, `language`, `orchestration_kind`, `word_count`, `char_count`, `copy_of`, `content_truncated`, `raw_file`, `raw_line`, `turn_id`, `checkpoint_pk`, turn numbers and other ids.
  - Token counts.
  - `file_path`, `command` and `pattern`, which repeat values from the tool input.
  - Rows with no text at all: `progress` 15,041, `notice` 5,487, `thinking` 1,831, `snapshot` 1,680, `queued` 613, `compaction` 6.
- Rows that `copy_of` marks as repeats are kept, because the agent logged them twice.

`file_id` is `<source>-<first 16 hex of sha1(session_key)>`. In `sample_table.parquet` the columns are `file_id`, `line` and one column per key, with `tool_input` as JSON text. `rebuild(table)` in `convert.py` returns the exact JSONL text.

## Sample selection
`choose_sample` in `../chat_jsonl.py` takes 20 byte targets, spaced logarithmically from 5 KB to 200 KB. Target i takes the closest-sized unused session from the agents in the cycle OpenCode, Cursor (`SAMPLE_AGENTS` in `convert.py`). Ties are broken by id. Sessions that match an obvious credential pattern are excluded. The result is 3,166 to 217,790 bytes; 11 of the 20 are under 32 KB. `data/pick_chat_samples.py` copies one per agent (the one closest to 24 KB) to `data/sample_texts/` for report 01 Tables 5-6. PairLogsLong (`data/benchmarks/datasets.py`) is separate: the two longest OpenCode, Claude Code and Codex sessions (1.3 to 3.4 MB).

| file | source | bytes | lines |
|---|---|--:|--:|
| entire-da28f0eefe9489ef.jsonl | entire | 5,137 | 5 |
| openhands-feedback-9f2e8ce61376fd6b.jsonl | openhands-feedback | 6,335 | 29 |
| specstory-8b5f9ffc56815d26.jsonl | specstory | 7,790 | 23 |
| dataclaw-1e4de37f863d3f1d.jsonl | dataclaw | 10,138 | 15 |
| entire-1b1bc4f39761f40f.jsonl | entire | 10,885 | 26 |
| openhands-feedback-7defe3c1ee6976cf.jsonl | openhands-feedback | 13,190 | 47 |
| specstory-3ed5848a5f1775f0.jsonl | specstory | 16,505 | 16 |
| dataclaw-77bdb4efa0270b15.jsonl | dataclaw | 20,610 | 24 |
| entire-d6ed43c8176cd728.jsonl | entire | 24,620 | 50 |
| openhands-feedback-b6f4ef24475f1305.jsonl | openhands-feedback | 28,682 | 41 |
| specstory-ef84a06fd7bccdd7.jsonl | specstory | 35,719 | 48 |
| dataclaw-48d14018ee7df0b6.jsonl | dataclaw | 39,792 | 41 |
| entire-f3d4f6062337cb0b.jsonl | entire | 53,665 | 32 |
| openhands-feedback-5df441c6d2aa1153.jsonl | openhands-feedback | 61,334 | 84 |
| specstory-8c9ed96430a4f543.jsonl | specstory | 76,605 | 156 |
| dataclaw-6894cb6ca83202fc.jsonl | dataclaw | 93,179 | 4 |
| entire-836daf376cb2ac6f.jsonl | entire | 110,972 | 314 |
| openhands-feedback-e007803679d0d851.jsonl | openhands-feedback | 134,451 | 216 |
| specstory-07872668ebdac16d.jsonl | specstory | 163,251 | 19 |
| dataclaw-8e879d88d00c1210.jsonl | dataclaw | 205,226 | 62 |

`sample_table.parquet` (zstd) is 278,919 bytes.

## Full converted subset
All 591 kept sessions are in `/data20/chandan.singh/data/pairlogs/sessions/`. They total 104.5 MB and 75,292 lines. Bytes per session: min 218, p10 4,634, p25 18,236, median 76,605, p75 212,163, p90 435,217, max 3,387,904. These figures are in `stats.json`.

## Rerun
```
env -u HF_HUB_CACHE HF_HOME=/data20/chandan.singh/.cache/huggingface .venv/bin/python data/pairlogs/download.py   # needs HF_TOKEN with access
.venv/bin/python data/pairlogs/convert.py [RAW_DIR] [OUT_DIR]
.venv/bin/python data/check_chat_samples.py
```
