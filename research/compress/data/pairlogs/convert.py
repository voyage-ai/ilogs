"""Convert PairLogs tier-A `conversations` rows to the shared stored-chat JSONL format (data/chat_jsonl.py).

Input:  RAW/conversations/<source>/part-*.parquet (downloaded by data/pairlogs/download.py).
Output: OUT/<file_id>.jsonl (all kept sessions), data/pairlogs/sample/<file_id>.jsonl (20-session sample of Cursor and
        OpenCode sessions only, SAMPLE_AGENTS),
        data/pairlogs/sample_table.parquet (the sample, one row per line), data/pairlogs/stats.json.
file_id = <source>-<first 16 hex of sha1(session_key)>; the full session_key is on the header line.

Rows whose source or agent is Aider are dropped (with every other row of their session). Pipeline labels and
bookkeeping columns are dropped; see README.md.
Run: .venv/bin/python data/pairlogs/convert.py [RAW] [OUT]
"""
import collections, hashlib, json, sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

SAMPLE_AGENTS = ("OpenCode", "Cursor")  # the sample uses only these agents (the SWE-chat sample: Claude Code, Codex)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from chat_jsonl import choose_sample, find_secrets, rebuild, session_text, to_table  # noqa: E402,F401

RAW = Path(sys.argv[1] if len(sys.argv) > 1 else "/data20/chandan.singh/data/pairlogs/raw")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "/data20/chandan.singh/data/pairlogs/sessions")
COLS = ["session_key", "session_id", "source", "agent", "repo_id", "role", "kind", "content", "model", "timestamp",
        "tool_name", "tool_call_id", "tool_input_json", "is_error"]
ROLE = {"user": "user", "assistant": "assistant", "tool_use": "assistant", "tool_result": "tool", "metadata": "system"}
TYPE = {"text": "message", "thinking": "reasoning"}


def is_aider(v):
    return v is not None and "aider" in v.lower()


def iso(ts):
    return None if ts is None else ts.strftime("%Y-%m-%dT%H:%M:%S.%f") + "Z"


def convert_session(rows, empty):
    first = rows[0]
    recs = [dict(type="session", session_id=first["session_id"], session_key=first["session_key"],
                 agent=first["agent"], source=first["source"], repo=first["repo_id"],
                 timestamp=next((iso(r["timestamp"]) for r in rows if r["timestamp"] is not None), None))]
    for r in rows:
        kind, c = r["kind"], r["content"]
        rec = dict(type=TYPE.get(kind, kind), role=ROLE.get(r["role"], r["role"]), timestamp=iso(r["timestamp"]),
                   model=r["model"] if r["role"] in ("assistant", "tool_use") else None)
        if kind == "tool_call":
            raw = r["tool_input_json"]
            try:
                inp = json.loads(raw) if raw is not None else None
            except json.JSONDecodeError:
                inp = raw
            rec.update(tool_name=r["tool_name"], tool_call_id=r["tool_call_id"], tool_input=inp,
                       content=None if c == raw else c)  # content repeats tool_input_json in 97.6% of rows
        elif kind == "tool_result":
            rec.update(tool_name=r["tool_name"], tool_call_id=r["tool_call_id"], tool_output=c, is_error=r["is_error"])
        else:
            if c is None:  # e.g. 'progress' rows: no text at all
                empty[kind] += 1
                continue
            rec.update(content=c, tool_name=r["tool_name"], tool_call_id=r["tool_call_id"])
        recs.append(rec)
    return recs


def main():
    files = sorted((RAW / "conversations").glob("*/part-*.parquet"))
    t = pa.concat_tables([pq.read_table(f, columns=COLS) for f in files], promote_options="default")
    rows = t.to_pylist()  # shard row order is session order (checked: sorted by turn_number, content_block_index)
    by_sess = collections.defaultdict(list)
    for r in rows:
        by_sess[r["session_key"]].append(r)
    counts = collections.defaultdict(collections.Counter)
    empty = collections.Counter()
    OUT.mkdir(parents=True, exist_ok=True)
    texts, src_of, agent_of = {}, {}, {}
    for key in sorted(by_sess):
        rs = by_sess[key]
        src = rs[0]["source"]
        if any(is_aider(r["source"]) or is_aider(r["agent"]) for r in rs):
            counts[src]["sessions_dropped_aider"] += 1
            counts[src]["rows_dropped_aider"] += len(rs)
            continue
        counts[src]["sessions_kept"] += 1
        counts[src]["rows_kept"] += len(rs)
        fid = f"{src}-{hashlib.sha1(key.encode()).hexdigest()[:16]}"
        text = session_text(convert_session(rs, empty))
        (OUT / f"{fid}.jsonl").write_text(text, encoding="utf-8")
        texts[fid], src_of[fid], agent_of[fid] = text, src, rs[0]["agent"]
    sizes = {f: len(x.encode()) for f, x in texts.items()}
    flagged = {f: v for f, x in texts.items() if (v := find_secrets(x))}
    pick = choose_sample({f: s for f, s in sizes.items() if f not in flagged and agent_of[f] in SAMPLE_AGENTS}, agent_of,
                         cycle=list(SAMPLE_AGENTS))
    sample_dir = HERE / "sample"
    sample_dir.mkdir(exist_ok=True)
    for old in sample_dir.glob("*.jsonl"):
        old.unlink()
    for f in pick:
        (sample_dir / f"{f}.jsonl").write_text(texts[f], encoding="utf-8")
    pq.write_table(to_table({f: texts[f] for f in pick}), HERE / "sample_table.parquet", compression="zstd")
    assert rebuild(pq.read_table(HERE / "sample_table.parquet")) == {f: texts[f] for f in pick}
    lens = sorted(sizes.values())
    out = dict(
        shards=[str(f.relative_to(RAW)) for f in files], source_rows=len(rows),
        per_source={s: dict(c) for s, c in sorted(counts.items())},
        agents=dict(collections.Counter(by_sess[k][0]["agent"] for k in by_sess).most_common()),
        empty_rows_dropped=dict(empty), converted_sessions=len(texts), converted_bytes=sum(lens),
        converted_lines=sum(x.count("\n") for x in texts.values()),
        bytes_quantiles={q: lens[min(len(lens) - 1, int(q * len(lens)))] for q in (0, 0.1, 0.25, 0.5, 0.75, 0.9)} | {1: lens[-1]},
        secret_flagged=dict(sorted(flagged.items())),
        sample_agents=list(SAMPLE_AGENTS),
        sample=[dict(file=f"{f}.jsonl", source=src_of[f], agent=agent_of[f], bytes=sizes[f], lines=texts[f].count("\n")) for f in pick],
    )
    (HERE / "stats.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k not in ("sample", "secret_flagged", "shards")}, indent=1, default=str))
    print("secret-flagged:", len(flagged), collections.Counter(x for v in flagged.values() for x in v))
    print("sample bytes", sum(sizes[f] for f in pick), sorted(sizes[f] for f in pick), collections.Counter(src_of[f] for f in pick))


if __name__ == "__main__":
    main()
