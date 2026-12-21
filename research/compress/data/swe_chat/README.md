# SWE-chat benchmark sample

The 20 real coding-agent sessions in `sample/` (10 Claude Code, 10 Codex) are 1,614,019 bytes and 944 lines in total. They are stored as JSON Lines, the way a coding agent logs a chat. `sample_table.parquet` holds the same sessions with one typed row per line.

## Source and licence
- Dataset: [SALT-NLP/SWE-chat](https://huggingface.co/datasets/SALT-NLP/SWE-chat). Licence: ODC-By (attribution required). Access is gated: you accept the terms on the Hugging Face page.
- Subset: `sessions.parquet` (17,968 sessions) and 300 of the 10,000 raw transcripts (`transcripts/<id>.jsonl`). Each picked transcript is at most 1 MB, and the picks are spread over size quantiles with seed 0 (`download.py`, list in `raw/picked.json`). That makes 109 MB of raw files under `/data20/chandan.singh/data/swe_chat/raw/`.
- The transcripts are the agents' native log files: Claude Code, Codex CLI, Gemini CLI, OpenCode and a few others. They contain real user paths and repository names. The dataset publishers' own masking shows up as `REDACTED`. Do not try to identify the people in them.

## Format
`../chat_jsonl.py` defines the format, which PairLogs shares. Each file is one session:
- Line 0 is a header: `{"type": "session", "session_id", "agent", "repo", "cwd", "timestamp"}`.
- Each later line is one event, with keys in this fixed order: `type, timestamp, role, model, tool_name, tool_call_id, tool_input, content, tool_output, is_error`.
- Keys with no value are left out. Files are written with `ensure_ascii=False`, so output is deterministic.

Example line:

```
{"type": "reasoning", "timestamp": "2026-03-06T06:20:04.234Z", "role": "assistant", "model": "claude-opus-4-6", "content": "The user wants me to commit and push all changes. Let me first check the git status and recent commits to understand what's changed."}
```

Mapping per harness. All text is copied verbatim from the source; nothing is paraphrased.

| Harness (files) | Kept as lines | Dropped (counts over the 278 converted files in `stats.json`) |
|---|---|---|
| Claude Code (204) | `user`/`assistant` messages split per content block. `text` becomes `message`, `thinking` becomes `reasoning`, `tool_use` becomes `tool_call` (input object), `tool_result` becomes `tool_result` (output text; text-block lists joined by `\n`; `is_error`). Also `system` lines with text, `summary`, `attachment` (JSON text) and `queue-operation` enqueues (`queued`). | UI and state events: `progress` 8,319, `file-history-snapshot` 1,057, `system` without text (hook summaries, turn durations) 781, `last-prompt`, `permission-mode`, `ai-title`, `mode` and similar. Also the `toolUseResult` copy of tool output, thinking signatures, and per-line `uuid`/`parentUuid`/`cwd`/`version`/`gitBranch`. |
| Codex CLI (36) | `session_meta` gives the header plus `base_instructions` as a system message. `response_item` `message` becomes `message` (`developer` role written as `system`). `reasoning` summaries become `reasoning`. `function_call`/`custom_tool_call`/`web_search_call`/`tool_search_call` become `tool_call` (arguments kept as the source string). The matching outputs become `tool_result`. `agent_message` is kept. The model comes from `turn_context`. | All `event_msg` (they repeat `response_item` content; `token_count` 956), encrypted-only reasoning 751, `turn_context`, `ghost_snapshot` |
| Gemini CLI (6) | `user` becomes `message`. `thoughts` become `reasoning` with content `**subject** description`. Reply text becomes `message`. Each `toolCalls` entry becomes a `tool_call` plus a `tool_result` (the `functionResponse.response.output` text). `error`/`info` become system lines. | token counts, `resultDisplay` (a display copy of the output) |
| OpenCode (32) | `text` and `reasoning` parts. Each `tool` part becomes a `tool_call` (`state.input`) plus a `tool_result` (`state.output` or `state.error`). `file` parts are kept. Epoch-ms times are written as ISO UTC. | `step-start` 440, `step-finish` 439, `patch` 60, token and cost fields |
| other (22) | not converted (pi, Copilot CLI, Grok, Kimi and other formats) | |

`sample_table.parquet` has one row per line. Its columns are `file_id`, `line` and one column per key; `tool_input` holds JSON text and `is_error` is a bool. `rebuild(table)` (in `convert.py`, from `chat_jsonl.py`) returns `{file_id: jsonl_text}`, byte-identical to `sample/`.

## Sample selection
`choose_sample` in `chat_jsonl.py` takes 20 byte targets, spaced logarithmically from 5 KB to 200 KB. Target i takes the unused session whose size is closest to it, from the agents in the cycle Claude Code, Codex (`SAMPLE_AGENTS` in `convert.py`). Ties are broken by file id. Sessions that match an obvious credential pattern (`SECRET_PATTERNS`) are excluded rather than redacted. The result is 10 Claude Code and 10 Codex sessions, 4,064 to 205,592 bytes; 5 of them are under 32 KB. `data/pick_chat_samples.py` copies one per agent (the one closest to 24 KB) to `data/sample_texts/` for report 01 Tables 5-6.

| file | format | bytes | lines |
|---|---|--:|--:|
| ses_33eb076deffebLLhaeQ80OY7ML.jsonl | opencode | 3,110 | 6 |
| aa343231-2fc6-4b56-bbc6-c10c8d01c32a.jsonl | gemini | 3,580 | 6 |
| 9265dc4e-fa94-4c08-9932-fca495724501.jsonl | claude | 4,064 | 14 |
| 4347891d-4adf-48ef-b273-248ecf221ca6.jsonl | gemini | 5,532 | 17 |
| d9b09c8f-9f72-4f35-986e-fb422e1b4064.jsonl | claude | 7,157 | 17 |
| 5accf971-6542-4c24-940e-3790534641ed.jsonl | claude | 11,536 | 18 |
| e898dbae-8a37-422a-89ab-1c7e2f6f383a.jsonl | claude | 15,568 | 26 |
| f6f9fa88-f1bd-4604-9690-d134ed55cfc5.jsonl | claude | 24,432 | 41 |
| ses_3188b7ffcffeWafmZLcVZNInrn.jsonl | opencode | 28,161 | 21 |
| 66a75a73-185d-421f-a3ab-9f1430f4367d.jsonl | claude | 35,450 | 68 |
| 019ef099-3063-7763-85d7-45426dd61ce3.jsonl | codex | 41,517 | 20 |
| a607abf7-581b-4c9d-973d-efef7ee37134.jsonl | claude | 52,507 | 39 |
| 0eb870a0-1960-40c0-9b84-719f1088a4ce.jsonl | claude | 75,666 | 63 |
| 019d6381-405f-7fd2-bccd-e7ee2dc83fd8.jsonl | codex | 85,015 | 10 |
| 019d6966-ea6a-7291-935e-e0ff22a19502.jsonl | codex | 86,357 | 10 |
| ses_20b5413bcffeU9tjYsYXWYC3zL.jsonl | opencode | 86,488 | 25 |
| 055625d7-96ce-4967-acf7-123d755e902f.jsonl | claude | 111,000 | 97 |
| d3c029a9-e149-4ea7-be95-6b5487a2303e.jsonl | claude | 136,172 | 67 |
| 0d9384c7-4265-4ef6-a37c-bd0b3ff6dbec.jsonl | claude | 163,908 | 106 |
| 019daa6b-c04e-7f53-be69-e2532b570c94.jsonl | codex | 205,592 | 17 |

`sample_table.parquet` (zstd) is 265,220 bytes.

## Full converted subset
All 278 converted sessions are in `/data20/chandan.singh/data/swe_chat/sessions/`. They total 44.2 MB and 26,110 lines, converted from 108.8 MB of raw transcripts. Bytes per session: min 514, p10 23,290, p25 69,105, median 128,754, p75 219,242, p90 337,140, max 836,721. These figures and the dropped-event counts are in `stats.json`.

## Rerun
```
env -u HF_HUB_CACHE HF_HOME=/data20/chandan.singh/.cache/huggingface .venv/bin/python data/swe_chat/download.py   # needs HF_TOKEN with access
.venv/bin/python data/swe_chat/convert.py [RAW_DIR] [OUT_DIR]   # writes OUT_DIR, sample/, sample_table.parquet, stats.json
.venv/bin/python data/check_chat_samples.py                      # checks: parse, re-serialize, rebuild, counts
```
