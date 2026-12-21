"""Shared stored-chat JSONL format for the SWE-chat and PairLogs benchmark samples.

One session = one .jsonl file. Line 0 is a session header ({"type": "session", ...}); every later line is one
message or event. Keys always appear in the order of KEYS, and a key whose value is None is left out.

  type          session | message | reasoning | tool_call | tool_result | <other event kind from the source>
  session_id, session_key, agent, source, repo, cwd   (header line only)
  timestamp     ISO-8601 string as the source wrote it (epoch values are converted to ISO, UTC)
  role          user | assistant | tool | system
  model         model name, on assistant lines when the source records it
  tool_name, tool_call_id, tool_input   (tool_call lines; tool_input is any JSON value, kept as the source had it)
  content       text of a message / reasoning / event
  tool_output   text returned by the tool (tool_result lines)
  is_error      true/false when the source records it (tool_result lines)

to_table() turns sessions into a typed Arrow table (one row per line); rebuild() turns that table back into the exact
JSONL text, byte for byte.
"""
import json

import pyarrow as pa

KEYS = ["type", "session_id", "session_key", "agent", "source", "repo", "cwd", "timestamp", "role", "model",
        "tool_name", "tool_call_id", "tool_input", "content", "tool_output", "is_error"]
JSON_KEYS = {"tool_input"}  # any JSON value: stored in Parquet as its JSON text
BOOL_KEYS = {"is_error"}
SCHEMA = pa.schema([("file_id", pa.string()), ("line", pa.int32())] +
                   [(k, pa.bool_() if k in BOOL_KEYS else pa.string()) for k in KEYS])


def dumps(rec):
    """One JSONL line (without newline) in the fixed key order; None values are dropped."""
    extra = set(rec) - set(KEYS)
    assert not extra, extra
    return json.dumps({k: rec[k] for k in KEYS if rec.get(k) is not None}, ensure_ascii=False)


def session_text(records):
    return "".join(dumps(r) + "\n" for r in records)


def to_table(texts):
    """texts: {file_id: jsonl_text} -> Arrow table, one row per line, typed columns."""
    cols = {f.name: [] for f in SCHEMA}
    for fid in sorted(texts):
        for i, line in enumerate(texts[fid].splitlines()):
            rec = json.loads(line)
            cols["file_id"].append(fid)
            cols["line"].append(i)
            for k in KEYS:
                v = rec.get(k)
                cols[k].append(json.dumps(v, ensure_ascii=False) if k in JSON_KEYS and k in rec else v)
    return pa.table(cols, schema=SCHEMA)


def rebuild(table):
    """Arrow table from to_table() -> {file_id: jsonl_text}, byte-identical to the input texts."""
    rows = table.sort_by([("file_id", "ascending"), ("line", "ascending")]).to_pylist()
    out = {}
    for r in rows:
        rec = {k: (json.loads(r[k]) if k in JSON_KEYS and r[k] is not None else r[k]) for k in KEYS}
        out.setdefault(r["file_id"], []).append(dumps(rec) + "\n")
    return {k: "".join(v) for k, v in out.items()}


def choose_sample(sizes, groups, n=20, lo=5_000, hi=200_000, cycle=None):
    """Deterministic size-stratified pick: n log-spaced byte targets from lo to hi; target i takes the unused
    session closest in size from group cycle[i % len(cycle)] (ties by id), else from any group.
    sizes: {id: bytes}; groups: {id: group}."""
    cycle = cycle or sorted(set(groups.values()))
    targets = [lo * (hi / lo) ** (i / (n - 1)) for i in range(n)]
    picked = []
    for i, t in enumerate(targets):
        g = cycle[i % len(cycle)]
        pool = [s for s in sizes if s not in picked and groups[s] == g and lo / 2 <= sizes[s] <= hi * 1.25]
        pool = pool or [s for s in sizes if s not in picked and lo / 2 <= sizes[s] <= hi * 1.25]
        picked.append(min(pool, key=lambda s: (abs(sizes[s] - t) / t, s)))
    return picked


# Obvious credential formats; a session that matches any of them is not put in a sample (it is not redacted).
SECRET_PATTERNS = {
    "openai/anthropic key": r"\bsk-(?:ant-|proj-)?[A-Za-z0-9_\-]{20,}",
    "github token": r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}|\bgithub_pat_[A-Za-z0-9_]{40,}",
    "aws access key": r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b",
    "slack token": r"\bxox[abposr]-[A-Za-z0-9-]{10,}",
    "hugging face token": r"\bhf_[A-Za-z0-9]{30,}",
    "google api key": r"\bAIza[0-9A-Za-z_\-]{35}",
    "private key": r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----",
    "jwt": r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}",
}


def find_secrets(text):
    import re
    return sorted({name for name, p in SECRET_PATTERNS.items() if re.search(p, text)})
