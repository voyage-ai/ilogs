"""Licence filter of the agent-log corpus (report 02 Sec. 2): keep only text under licences that allow commercial use
without copyleft (permissive licences, CC-BY, ODC-By, public domain). Used by build.py.

Whole sources are dropped in catalog.EXCLUDED (no licence, or an "other" licence with no grant). Three sources mix
licences per session, and are filtered here by their own per-session licence fields:
  pairlogs     repo_license of the session's repository (PairLogs LICENSE.md: session text keeps that licence; sessions
               with no repository, copied from DataClaw and OpenHands feedback, are MIT)
  swe_chat     license_type of the session's repository (repositories.parquet), joined on sessions.parquet repo_id
  pi_sessions  licence of the upstream Hugging Face dataset each session was copied from (manifest.jsonl source_dataset)
Run as a script to print what is kept and write data/agent_logs/license_audit.json (per source: licences in the metadata,
and the sessions build.py kept and dropped, read from its log): .venv/bin/python data/agent_logs/licenses.py [BUILD_LOG]
"""
import collections, functools, json
from pathlib import Path

import pyarrow.parquet as pq

RAW = Path("/data20/chandan.singh/data/agent_logs/raw")
# SPDX ids and spellings found in the data that allow commercial use without copyleft
PERMISSIVE = {"mit", "mit-0", "apache-2.0", "bsd-2-clause", "bsd-3-clause", "0bsd", "isc", "unlicense", "cc0-1.0", "cc0 1.0 universal",
              "cc-by-4.0", "cc-by-3.0", "odc-by", "bsl-1.0", "blueoak-1.0.0", "wtfpl", "zlib", "python-2.0", "upl-1.0", "artistic-2.0"}
# licences of the pi upstream datasets (Hugging Face card "license" field, read 2026-12-05); "other" with no terms is not a grant
PI_UPSTREAM = {"thomasmustier/pi-for-excel-sessions": "mit", "thomasmustier/pi-extensions-sessions": "mit", "woxQAQ/pi-web": "mit",
               "thomasmustier/pi-mono-sessions": "mit", "thomasmustier/pine-of-glass-sessions": "mit", "thomasmustier/pi-nes-sessions": "mit",
               "thomasmustier/clean-slides-sessions": "mit", "julien-c/pi-sessions": "cc-by-4.0", "thomasmustier/economist-tui-sessions": "mit",
               "lucacorbucci/llm_timeline_deepseek_v4_flash-pi": "mit", "thomasmustier/pi-session-hud-sessions": "mit",
               "badlogicgames/pi-mono": "other", "aaaaliou/pi-synthetic": "other", "LarsEckart/approvaltests-java-sessions": "other",
               "kaofelix/video-scissors-sessions": "other", "badlogicgames/pi-diff-review": "other", "aaaaliou/pi-sessions-viewer": "other",
               "aaaaliou/pi-playdate": "other", "deepflame-bot/pi-publish": "other", "grfwings/pi-session-traces": "other",
               "unknown/moikapy": "unknown (repository not found)"}


def ok(lic):
    return lic is not None and str(lic).strip().lower() in PERMISSIVE


@functools.lru_cache(None)
def pairlogs_licence():
    """session_key -> repo_license (None: no repository; DataClaw / OpenHands copies under MIT)."""
    out = {}
    for f in sorted((RAW / "pairlogs" / "data").glob("**/*.parquet")):
        t = pq.read_table(f, columns=["session_key", "repo_license", "source"])
        for k, lic, s in zip(*(t.column(c).to_pylist() for c in ("session_key", "repo_license", "source"))):
            out[k] = lic if lic is not None else ("mit" if s in ("dataclaw", "openhands-feedback") else None)
    return out


@functools.lru_cache(None)
def swe_chat_licence():
    """session_id -> license_type of its repository."""
    repo = pq.read_table(RAW / "swe_chat" / "repositories.parquet", columns=["repo_id", "license_type"]).to_pydict()
    lic = dict(zip(repo["repo_id"], repo["license_type"]))
    s = pq.read_table(RAW / "swe_chat" / "sessions.parquet", columns=["session_id", "repo_id"]).to_pydict()
    return {sid: lic.get(r) for sid, r in zip(s["session_id"], s["repo_id"])}


@functools.lru_cache(None)
def pi_licence():
    """file stem -> licence of its upstream dataset."""
    out = {}
    for l in open(RAW / "pi_sessions" / "manifest.jsonl"):
        m = json.loads(l)
        out[Path(m["file"]).stem] = PI_UPSTREAM.get(m["source_dataset"], "unknown")
    return out


def licence(src, sid, meta=None):
    """Licence of one session of a mixed source, or None when the source has one licence for everything."""
    if src == "pairlogs":
        return pairlogs_licence().get((meta or {}).get("session_key"), "unknown")
    if src == "swe_chat":
        return swe_chat_licence().get(str(sid).split("__")[0], "unknown")
    if src == "pi_sessions":
        return pi_licence().get(str(sid), "unknown")
    return None


def keep(src, sid, meta=None):
    lic = licence(src, sid, meta)
    return lic is None or ok(lic)


if __name__ == "__main__":
    import re, sys
    log = Path(sys.argv[1] if len(sys.argv) > 1 else "/data20/chandan.singh/data/agent_logs/logs/build_licence.log")
    built = {m[1]: (int(m[2]), int(m[3])) for m in re.finditer(r"^(\w+): \d+ files -> (\d+) sessions .*?(\d+) dropped for their licence", log.read_text(), re.M)}
    out = {}
    for name, m in (("pairlogs", pairlogs_licence()), ("swe_chat", swe_chat_licence()), ("pi_sessions", pi_licence())):
        c = collections.Counter("keep" if ok(v) else f"drop:{v}" for v in m.values())
        print(name, len(m), c.most_common(12))
        out[name] = dict(metadata_rows=len(m), metadata=dict(c.most_common()), built_sessions=built.get(name, (None, None))[0],
                         dropped_sessions=built.get(name, (None, None))[1])
    (Path(__file__).resolve().parent / "license_audit.json").write_text(json.dumps(out, indent=1) + "\n")
