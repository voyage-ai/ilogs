"""Trace audit of the agent-log corpus (report 02): for a seeded sample of sessions per source, check that the text is an
agent trace (tool calls and tool outputs, several turns) and find which models and harnesses produced it.
Per sampled session: size, number of lines, tool-call and tool-result markers, turns (role / type markers), model names
mentioned in metadata fields ("model": ...), harness markers. Writes data/agent_logs/trace_audit.json and, with --show,
prints two short excerpts per source for a manual check.
Run: .venv/bin/python data/agent_logs/audit_traces.py [--n 60] [--show] [--sources S ...]
"""
import argparse, collections, glob, json, random, re
from pathlib import Path

import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
import sys; sys.path.insert(0, str(HERE))
SESS = Path("/data20/chandan.singh/data/agent_logs/sessions")

Q = r'\\*"'  # a quote, possibly escaped (trajectories stored as JSON strings inside JSON)
TOOL_CALL = re.compile(Q + r'(tool_use|tool_uses|tool_calls?|function_call|functionCall|toolCall|tool_name|call_id|tool_call_id)' + Q + '|<tool_call>|'
                       + Q + r'type' + Q + r':\s*' + Q + r'(tool_use|function_call|toolCall)' + Q + '|'
                       + Q + r'tool' + Q + r':\s*' + Q + r'[A-Za-z_]+' + Q + '|' + Q + r'recipient' + Q + r':\s*' + Q + r'(browser|functions|python|container)|'
                       + Q + r'name' + Q + r':\s*' + Q + r'(Bash|Read|Edit|Write|Grep|Glob|bash|shell|exec_command|str_replace_editor|execute_bash|apply_patch|terminal|patch|search|browse|python)' + Q
                       + r'|\] invoke \w+: \{|→ `\w+\(\{|run tool start: \S+ tool=\w+')  # sealed_swarm markdown calls; OpenClaw gateway log
TOOL_RESULT = re.compile(Q + r'(tool_result|toolResult|function_call_output|tool_output|observation|output|exit_code|stdout)' + Q + '|'
                         + Q + r'role' + Q + r':\s*' + Q + r'(tool|function|ipython)' + Q + '|<tool_response>|'
                         + Q + r'type' + Q + r':\s*' + Q + r'(tool_result|function_call_output|toolResult)' + Q + r'|OBSERVATION:|Observation:|' + Q + r'from' + Q + r':\s*' + Q + r'tool' + Q
                         + r'|"result": "|`\w+\(\{[^`\n]*\}\)` →|run tool end: \S+ tool=\w+')
TURN = re.compile(Q + r'(role|from)' + Q + r':\s*' + Q + r'(user|assistant|human|model|system|tool|gpt)' + Q + '|' + Q + r'type' + Q + r':\s*' + Q + r'(user|assistant|message|response_item)' + Q
                  + r'|\[e\d+ r\d+\]|\*\*AGENT:\*\*|run tool start: ')
MODEL = re.compile(r'"(?:model|model_name|modelId|model_id|llm|agent_model)":\s*"([^"]{2,80})"')
HARNESS = {"Claude Code": r'"(cwd|gitBranch|parentUuid|isSidechain)"|claude-code|Claude Code', "Codex": r'"(response_item|turn_context|session_meta)"|codex_cli|codex',
           "OpenHands": r'OpenHands|openhands|CodeActAgent', "SWE-agent": r'SWE-agent|swe-agent|sweagent', "Aider": r'aider|Aider',
           "pi": r'"pi"|pi-coding-agent|pi\.dev', "Cursor": r'cursor|Cursor', "Gemini CLI": r'gemini-cli|Gemini CLI', "OpenCode": r'opencode|OpenCode',
           "Copilot": r'copilot|Copilot', "mini-swe-agent": r'mini-swe-agent|mini_swe_agent', "OTel": r'"(trace_id|span_id|traceId|spanId)"'}
HARNESS = {k: re.compile(v) for k, v in HARNESS.items()}
# frontier = the top closed models of the frontier labs (Claude Sonnet / Opus / Fable 4+, GPT-5+ incl. codex but not mini/nano/oss,
# o3/o4, Gemini 2.5 / 3 Pro); "open" = open-weight models (Qwen, DeepSeek, GLM, Kimi, gpt-oss, ...); everything else counts as other
FRONTIER = re.compile(r"claude[-_ ]?(3[-.]7[-_ ]sonnet|sonnet[-_ ]?[4-9]|opus[-_ ]?[4-9]|fable|[4-9][-.]?\d*[-_ ]?(sonnet|opus))|^(sonnet|opus)$|"
                      r"gpt[-_]?([5-9]|6)(?![\w.-]*(mini|nano|oss))|\bo[34](-pro)?\b|gemini[-_ ]?(2\.5|3(\.\d)?)[-_ ]?pro", re.I)
OPEN = re.compile(r"qwen|deepseek|glm|kimi|gpt-oss|llama|mistral|minimax|mimo|tongyi|nemotron|gemma|hermes|muse|beam|laguna|ornith", re.I)


def sample(src, n, seed=0):
    files = sorted(glob.glob(str(SESS / src / "part-*.parquet")))
    rows = [(f, i) for f in files for i in range(pq.ParquetFile(f).metadata.num_rows)]
    pick = sorted(random.Random(seed).sample(rows, min(n, len(rows))))
    out = []
    for f in sorted({f for f, _ in pick}):
        want = {i for g, i in pick if g == f}
        pf = pq.ParquetFile(f)
        base = 0
        for b in pf.iter_batches(batch_size=4, columns=["text", "meta"]):
            for j, (t, m) in enumerate(zip(b.column("text").to_pylist(), b.column("meta").to_pylist())):
                if base + j in want:
                    out.append((t, m))
            base += b.num_rows
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--sources", nargs="*")
    a = ap.parse_args()
    res = {}
    import catalog as C
    for src in a.sources or [s for s in C.SOURCES if (SESS / s).is_dir()]:
        docs = sample(src, a.n)
        st = collections.Counter(); models = collections.Counter(); harness = collections.Counter()
        for t, m in docs:
            calls, results, turns = len(TOOL_CALL.findall(t)), len(TOOL_RESULT.findall(t)), len(TURN.findall(t))
            st["docs"] += 1
            st["with_tool_calls"] += calls > 0
            st["with_tool_results"] += results > 0
            st["agentic"] += calls > 0 and results > 0 and turns >= 4
            st["calls"] += calls; st["turns"] += turns; st["bytes"] += len(t.encode("utf-8", "replace"))
            seen = set(x.strip() for x in MODEL.findall(t[:2_000_000] + " " + (m or "")))
            models.update(seen)
            st["has_model"] += bool(seen)
            st["frontier"] += any(FRONTIER.search(x) for x in seen)
            st["open"] += any(OPEN.search(x) for x in seen) and not any(FRONTIER.search(x) for x in seen)
            harness.update(k for k, r in HARNESS.items() if r.search(t[:200_000]))
        d = max(1, st["docs"])
        res[src] = dict(docs=st["docs"], agentic_share=st["agentic"] / d, tool_call_share=st["with_tool_calls"] / d,
                        tool_result_share=st["with_tool_results"] / d, mean_calls=st["calls"] / d, mean_turns=st["turns"] / d,
                        mean_kb=st["bytes"] / d / 1e3, model_named_share=st["has_model"] / d, frontier_share=st["frontier"] / d,
                        open_share=st["open"] / d, models=models.most_common(12), harness=harness.most_common(6))
        r = res[src]
        print(f"{src:18s} agentic {r['agentic_share']:.0%} calls {r['tool_call_share']:.0%} results {r['tool_result_share']:.0%} "
              f"frontier {r['frontier_share']:.0%} open {r['open_share']:.0%} named {r['model_named_share']:.0%} calls/doc {r['mean_calls']:.0f} turns/doc {r['mean_turns']:.0f} {r['mean_kb']:.0f} KB | {r['models'][:5]} | {r['harness'][:4]}")
        if a.show:
            for t, _ in docs[:2]:
                mid = len(t) // 2
                print("   HEAD:", t[:400].replace("\n", " | "))
                print("   MID :", t[mid:mid + 400].replace("\n", " | "))
    out = HERE / "trace_audit.json"  # --sources updates those sources in place and drops sources no longer in the catalog
    import catalog as C
    old = json.loads(out.read_text()) if a.sources and out.exists() else {}
    old.update(res)
    out.write_text(json.dumps({k: v for k, v in old.items() if k in C.SOURCES}, indent=1) + "\n")


if __name__ == "__main__":
    main()
