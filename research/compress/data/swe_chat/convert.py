"""Convert SWE-chat transcripts (native agent logs) to the shared stored-chat JSONL format (data/chat_jsonl.py).

Input:  RAW/sessions.parquet and RAW/transcripts/<id>.jsonl (downloaded by data/swe_chat/download.py).
Output: OUT/<id>.jsonl (all convertible sessions), data/swe_chat/sample/<id>.jsonl (20-session sample of Claude Code and
        Codex sessions only, SAMPLE_AGENTS),
        data/swe_chat/sample_table.parquet (the sample, one row per line), data/swe_chat/stats.json.

Run: .venv/bin/python data/swe_chat/convert.py [RAW] [OUT]
Harness formats handled: Claude Code, Codex CLI, Gemini CLI, OpenCode. Others (pi, Copilot CLI, Grok, Kimi) are skipped
and counted. See README.md for the field mapping and what is dropped.
"""
import collections, datetime, json, sys
from pathlib import Path

import pyarrow.parquet as pq

SAMPLE_AGENTS = ("Claude Code", "Codex")  # the sample uses only these agents (the PairLogs sample: Cursor, OpenCode)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from chat_jsonl import choose_sample, find_secrets, rebuild, session_text, to_table  # noqa: E402,F401

RAW = Path(sys.argv[1] if len(sys.argv) > 1 else "/data20/chandan.singh/data/swe_chat/raw")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "/data20/chandan.singh/data/swe_chat/sessions")
DROPPED = collections.Counter()  # (format, event type) -> count of source events not carried over


def text_or_json(x):
    return x if isinstance(x, str) or x is None else json.dumps(x, ensure_ascii=False)


def joined_text(blocks):
    """Tool-result content: a string, or a list of blocks; all-text lists are joined with newlines."""
    if isinstance(blocks, list) and blocks and all(isinstance(b, dict) and set(b) <= {"type", "text"} and
                                                   b.get("type") in ("text", "input_text", "output_text")
                                                   for b in blocks):
        return "\n".join(b["text"] for b in blocks)
    return text_or_json(blocks)


def iso_ms(ms):
    return datetime.datetime.fromtimestamp(ms / 1000, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def R(type, role=None, **kw):
    return dict(type=type, role=role, **kw)


def claude(objs):
    recs, meta = [], {}
    for o in objs:
        t, ts = o.get("type"), o.get("timestamp")
        if o.get("sessionId") and "session_id" not in meta:
            meta.update(session_id=o["sessionId"], cwd=o.get("cwd"))
        if t in ("user", "assistant") and isinstance(o.get("message"), dict):
            m = o["message"]
            role, model = m.get("role", t), m.get("model")
            c = m.get("content")
            if isinstance(c, str):
                recs.append(R("message", role, timestamp=ts, model=model, content=c))
                continue
            for b in c or []:
                bt = b.get("type")
                if bt == "text":
                    recs.append(R("message", role, timestamp=ts, model=model, content=b["text"]))
                elif bt == "thinking":
                    recs.append(R("reasoning", role, timestamp=ts, model=model, content=b["thinking"]))
                elif bt == "tool_use":
                    recs.append(R("tool_call", role, timestamp=ts, model=model, tool_name=b.get("name"),
                                  tool_call_id=b.get("id"), tool_input=b.get("input")))
                elif bt == "tool_result":
                    recs.append(R("tool_result", "tool", timestamp=ts, tool_call_id=b.get("tool_use_id"),
                                  tool_output=joined_text(b.get("content")), is_error=b.get("is_error")))
                elif bt == "redacted_thinking":
                    DROPPED[("claude", "redacted_thinking")] += 1
                else:
                    recs.append(R(bt, role, timestamp=ts, content=text_or_json(b)))
        elif t == "system" and isinstance(o.get("content"), str):
            recs.append(R("message", "system", timestamp=ts, content=o["content"]))
        elif t == "summary":
            recs.append(R("summary", "system", timestamp=ts, content=o.get("summary")))
        elif t == "attachment":
            recs.append(R("attachment", "system", timestamp=ts, content=text_or_json(o.get("attachment"))))
        elif t == "queue-operation" and o.get("content"):
            recs.append(R("queued", "user", timestamp=ts, content=text_or_json(o["content"])))
        else:
            DROPPED[("claude", t)] += 1
    return meta, recs


def codex(objs):
    recs, meta, model = [], {}, None
    for o in objs:
        t, ts, p = o.get("type"), o.get("timestamp"), o.get("payload") or {}
        pt = p.get("type")
        if t == "session_meta":
            meta.update(session_id=p.get("id"), cwd=p.get("cwd"))
            bi = p.get("base_instructions")
            if bi:
                recs.append(R("message", "system", timestamp=ts, content=bi.get("text") if isinstance(bi, dict) else text_or_json(bi)))
            continue
        if t == "turn_context":
            model = p.get("model") or model
            DROPPED[("codex", t)] += 1
            continue
        if t != "response_item":
            DROPPED[("codex", f"{t}/{pt}" if pt else t)] += 1
            continue
        if pt == "message":
            role = {"developer": "system"}.get(p.get("role"), p.get("role"))
            for b in p.get("content") or []:
                if b.get("type") in ("input_text", "output_text", "text"):
                    recs.append(R("message", role, timestamp=ts, model=model if role == "assistant" else None, content=b["text"]))
                else:
                    recs.append(R(b.get("type"), role, timestamp=ts, content=text_or_json(b)))
        elif pt == "reasoning":
            for b in (p.get("summary") or []) + (p.get("content") or []):
                recs.append(R("reasoning", "assistant", timestamp=ts, model=model, content=b.get("text")))
            if not (p.get("summary") or p.get("content")):
                DROPPED[("codex", "reasoning(encrypted only)")] += 1
        elif pt in ("function_call", "custom_tool_call", "tool_search_call", "web_search_call"):
            name = {"web_search_call": "web_search", "tool_search_call": "tool_search"}.get(pt, p.get("name"))
            inp = p.get("arguments", p.get("input", p.get("action")))
            recs.append(R("tool_call", "assistant", timestamp=ts, model=model, tool_name=(p.get("namespace") or "") + name,
                          tool_call_id=p.get("call_id"), tool_input=inp))
        elif pt in ("function_call_output", "custom_tool_call_output", "tool_search_output"):
            out = p.get("output", p.get("tools"))
            recs.append(R("tool_result", "tool", timestamp=ts, tool_call_id=p.get("call_id"), tool_output=joined_text(out)))
        elif pt == "agent_message":
            texts = [b["text"] for b in p.get("content") or [] if b.get("type") == "input_text"]
            recs.append(R("agent_message", "system", timestamp=ts, content="\n".join(texts)))
        else:
            DROPPED[("codex", f"response_item/{pt}")] += 1
    return meta, recs


def gemini(doc):
    recs, meta = [], dict(session_id=doc.get("sessionId"))
    for m in doc["messages"]:
        t, ts = m.get("type"), m.get("timestamp")
        c = m.get("content")
        if t == "user":
            for x in (c if isinstance(c, list) else [c]):
                recs.append(R("message", "user", timestamp=ts, content=x.get("text") if isinstance(x, dict) and "text" in x else text_or_json(x)))
        elif t == "gemini":
            for th in m.get("thoughts") or []:
                recs.append(R("reasoning", "assistant", timestamp=th.get("timestamp", ts), model=m.get("model"),
                              content=f"**{th.get('subject', '')}** {th.get('description', '')}"))
            if c:
                recs.append(R("message", "assistant", timestamp=ts, model=m.get("model"), content=text_or_json(c)))
            for tc in m.get("toolCalls") or []:
                recs.append(R("tool_call", "assistant", timestamp=tc.get("timestamp", ts), model=m.get("model"),
                              tool_name=tc.get("name"), tool_call_id=tc.get("id"), tool_input=tc.get("args")))
                res = tc.get("result")
                try:
                    out = res[0]["functionResponse"]["response"]["output"] if len(res) == 1 else text_or_json(res)
                except (KeyError, TypeError, IndexError):
                    out = text_or_json(res)
                recs.append(R("tool_result", "tool", timestamp=tc.get("timestamp", ts), tool_call_id=tc.get("id"),
                              tool_output=text_or_json(out), is_error=tc.get("status") == "error" if tc.get("status") else None))
        else:
            recs.append(R(t or "event", "system", timestamp=ts, content=text_or_json(c)))
    return meta, recs


def opencode(doc):
    info = doc["info"]
    recs, meta = [], dict(session_id=info.get("id"), cwd=info.get("directory"))
    for m in doc["messages"]:
        mi = m["info"]
        role, model = mi.get("role"), mi.get("modelID")
        mts = (mi.get("time") or {}).get("created")
        for p in m["parts"]:
            pt = p["type"]
            ms = (p.get("time") or {}).get("start") or mts
            ts = iso_ms(ms) if ms else None
            if pt in ("text", "reasoning"):
                recs.append(R("message" if pt == "text" else "reasoning", role, timestamp=ts,
                              model=model if role == "assistant" else None, content=p.get("text")))
            elif pt == "tool":
                st = p.get("state") or {}
                recs.append(R("tool_call", "assistant", timestamp=ts, model=model, tool_name=p.get("tool"),
                              tool_call_id=p.get("callID"), tool_input=st.get("input")))
                ets = (st.get("time") or {}).get("end")
                recs.append(R("tool_result", "tool", timestamp=iso_ms(ets) if ets else ts, tool_call_id=p.get("callID"),
                              tool_output=text_or_json(st.get("output", st.get("error"))),
                              is_error=st.get("status") == "error" if st.get("status") else None))
            elif pt == "file":
                recs.append(R("file", role, timestamp=ts, content=text_or_json({k: p.get(k) for k in ("filename", "mime", "url")})))
            else:
                DROPPED[("opencode", pt)] += 1
    return meta, recs


def convert_file(path):
    """-> (format, meta, records) or (format, None, None) when the harness format is not handled."""
    s = path.read_text(encoding="utf-8")
    try:
        objs = [json.loads(line) for line in s.splitlines() if line.strip()]
    except json.JSONDecodeError:
        doc = json.loads(s)
        if "info" in doc and "messages" in doc:
            return ("opencode", *opencode(doc))
        if "messages" in doc and "sessionId" in doc:
            return ("gemini", *gemini(doc))
        return "other-json", None, None
    types = {o.get("type") for o in objs}
    if types & {"response_item", "session_meta"}:
        return ("codex", *codex(objs))
    if any(o.get("type") in ("user", "assistant") and isinstance(o.get("message"), dict) for o in objs):
        return ("claude", *claude(objs))
    return "other", None, None


def main():
    sess = pq.read_table(RAW / "sessions.parquet", columns=["session_id", "transcript_path", "agent", "model", "repo_id"]).to_pylist()
    by_path = {r["transcript_path"]: r for r in sess}
    OUT.mkdir(parents=True, exist_ok=True)
    texts, fmt_of, agent_of, stats = {}, {}, {}, collections.Counter()
    src_chars = {}
    for path in sorted((RAW / "transcripts").glob("*.jsonl")):
        fid = path.stem
        fmt, meta, recs = convert_file(path)
        stats[f"format:{fmt}"] += 1
        if recs is None:
            continue
        row = by_path.get(f"transcripts/{path.name}", {})
        agent = (row.get("agent") if row.get("agent") not in (None, "", "unknown") else
                 {"claude": "Claude Code", "codex": "Codex", "gemini": "Gemini CLI", "opencode": "OpenCode"}[fmt])
        header = R("session", None, session_id=meta.get("session_id") or row.get("session_id") or fid, agent=agent,
                   repo=row.get("repo_id") or None, cwd=meta.get("cwd"),
                   timestamp=next((r["timestamp"] for r in recs if r.get("timestamp")), None))
        text = session_text([header] + recs)
        (OUT / f"{fid}.jsonl").write_text(text, encoding="utf-8")
        texts[fid], fmt_of[fid], agent_of[fid] = text, fmt, agent
        src_chars[fid] = path.stat().st_size
    # sample: secrets-free, size-stratified, cycling over harness formats
    sizes = {f: len(t.encode()) for f, t in texts.items()}
    flagged = {f: find_secrets(t) for f, t in texts.items()}
    flagged = {f: v for f, v in flagged.items() if v}
    pick = choose_sample({f: s for f, s in sizes.items() if f not in flagged and agent_of[f] in SAMPLE_AGENTS}, agent_of,
                         cycle=list(SAMPLE_AGENTS))
    sample_dir = HERE / "sample"
    sample_dir.mkdir(exist_ok=True)
    for old in sample_dir.glob("*.jsonl"):
        old.unlink()
    for f in pick:
        (sample_dir / f"{f}.jsonl").write_text(texts[f], encoding="utf-8")
    table = to_table({f: texts[f] for f in pick})
    pq.write_table(table, HERE / "sample_table.parquet", compression="zstd")
    assert rebuild(pq.read_table(HERE / "sample_table.parquet")) == {f: texts[f] for f in pick}
    lens = sorted(sizes.values())
    out = dict(
        transcripts=sum(v for k, v in stats.items() if k.startswith("format:")), formats=dict(sorted(stats.items())),
        converted_sessions=len(texts), converted_bytes=sum(lens), source_bytes=sum(src_chars.values()),
        converted_lines=sum(t.count("\n") for t in texts.values()),
        bytes_quantiles={q: lens[min(len(lens) - 1, int(q * len(lens)))] for q in (0, 0.1, 0.25, 0.5, 0.75, 0.9)} | {1: lens[-1]},
        dropped_events={f"{a}:{b}": n for (a, b), n in sorted(DROPPED.items(), key=lambda x: -x[1])},
        secret_flagged={f: v for f, v in sorted(flagged.items())},
        sample_agents=list(SAMPLE_AGENTS),
        sample=[dict(file=f"{f}.jsonl", format=fmt_of[f], agent=agent_of[f], bytes=sizes[f], lines=texts[f].count("\n")) for f in pick],
    )
    (HERE / "stats.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "secret_flagged"}, indent=1)[:4000])
    print("secret-flagged sessions:", len(flagged), collections.Counter(x for v in flagged.values() for x in v))


if __name__ == "__main__":
    main()
