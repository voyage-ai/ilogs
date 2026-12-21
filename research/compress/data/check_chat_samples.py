"""Sanity checks for data/{swe_chat,pairlogs}/sample: JSONL parses, lines re-serialize byte-exactly, the Parquet table
rebuilds the files exactly, and message/character counts match the source rows.
Run: .venv/bin/python data/check_chat_samples.py
"""
import collections, hashlib, json, sys
from pathlib import Path

import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "swe_chat"))
from chat_jsonl import dumps, rebuild  # noqa: E402

for ds in ("swe_chat", "pairlogs"):
    files = {p.stem: p.read_text(encoding="utf-8") for p in sorted((HERE / ds / "sample").glob("*.jsonl"))}
    for fid, text in files.items():
        assert text.endswith("\n")
        assert "".join(dumps(json.loads(line)) + "\n" for line in text.splitlines()) == text, fid
    assert rebuild(pq.read_table(HERE / ds / "sample_table.parquet")) == files
    print(f"{ds}: {len(files)} files, {sum(len(t.encode()) for t in files.values()):,} bytes: parse, re-serialize, rebuild OK")

# PairLogs: every source row with text or a tool field is one output line, and its text is carried over
import pyarrow as pa  # noqa: E402
raw = Path("/data20/chandan.singh/data/pairlogs/raw/conversations")
rows = pa.concat_tables([pq.read_table(f, columns=["session_key", "source", "kind", "content", "tool_input_json"])
                         for f in sorted(raw.glob("*/part-*.parquet"))], promote_options="default").to_pylist()
src = collections.defaultdict(list)
for r in rows:
    src[f"{r['source']}-{hashlib.sha1(r['session_key'].encode()).hexdigest()[:16]}"].append(r)
for p in sorted((HERE / "pairlogs" / "sample").glob("*.jsonl")):
    out = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines()][1:]
    rs = [r for r in src[p.stem] if r["content"] is not None or r["kind"] in ("tool_call", "tool_result")]
    assert len(out) == len(rs), p.name
    a = sum(len(r["content"] or "") for r in rs if r["kind"] != "tool_call")
    b = sum(len(o.get("content") or o.get("tool_output") or "") for o in out if o["type"] != "tool_call")
    assert a == b, (p.name, a, b)
print("pairlogs: line counts and text characters match the source rows")

# SWE-chat: per Claude Code / Codex sample file, text characters of messages, reasoning and tool outputs
from convert import convert_file  # noqa: E402
for p in sorted((HERE / "swe_chat" / "sample").glob("*.jsonl")):
    rawf = Path("/data20/chandan.singh/data/swe_chat/raw/transcripts") / p.name
    fmt, _, recs = convert_file(rawf)
    out = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines()][1:]
    assert len(out) == len(recs), p.name
    if fmt == "claude":  # independent count from the raw events
        n = 0
        for line in rawf.read_text(encoding="utf-8").splitlines():
            o = json.loads(line)
            if o.get("type") in ("user", "assistant") and isinstance(o.get("message"), dict):
                c = o["message"].get("content")
                n += len(c) if isinstance(c, str) else sum(len(b.get("text") or b.get("thinking") or "") for b in c or []
                                                            if b.get("type") in ("text", "thinking"))
        m = sum(len(o["content"]) for o in out if o["type"] in ("message", "reasoning") and o["role"] in ("user", "assistant"))
        assert n == m, (p.name, n, m)
print("swe_chat: line counts match; Claude Code message/reasoning characters match the raw transcripts")
