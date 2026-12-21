"""Quality ranking of the agent-log sources (report 02 Sec. 3): higher quality = traces of frontier models, recorded
inside real agent harnesses rather than bare model outputs.

  frontier   share of sampled sessions (among those whose metadata names a model) that name a frontier model (audit_traces.py: Claude Sonnet /
             Opus / Fable 4+, GPT-5+ non-mini, o3 / o4, Gemini 2.5 / 3 Pro); for sources whose logs do not name the model,
             the share from the dataset card (CARD_FRONTIER)
  harness    3 = a shipped agent product (Claude Code, Codex CLI, Copilot cloud agent, Cursor, OpenCode, Gemini CLI, pi,
             OpenHands, Aider, Hermes agent, OpenClaw, DeepSeek Harness) recording its native log;
             2 = a research scaffold with a tool protocol (SWE-agent-like, search / browse agents, multi-agent frameworks);
             1 = a simulated world where agents act through prompts (games, boards, unit-test graders), no tool protocol
  agentic    share of sampled sessions with tool calls and tool outputs (audit_traces.py)
  score      frontier + harness / 3, so a frontier model in a product harness scores 2 and an open model in a game 0.33
Writes data/agent_logs/quality_rank.json. Run: .venv/bin/python data/agent_logs/rank_quality.py
"""
import json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import catalog as C  # noqa: E402

# harness tier and what it is, per source (from the dataset cards and the trace audit's harness markers)
HARNESS = {
    "swe_chat": (3, "Claude Code, Codex, Cursor, Copilot, Gemini CLI native session files"),
    "pairlogs": (3, "Claude Code, Codex, Cursor, OpenCode, OpenHands, Aider sessions"),
    "agentlogs": (3, "GitHub Copilot cloud agent (and Claude / Codex agents) event logs"),
    "dataclaw_pom": (3, "Claude Code and Codex sessions (DataClaw export)"),
    "dataclaw_woc": (3, "Claude Code, OpenCode, Gemini CLI sessions (DataClaw export)"),
    "trace_commons": (3, "Claude Code, Codex, pi, Cursor, OpenCode session files"),
    "pi_sessions": (3, "pi coding agent session files"),
    "posttrainbench": (3, "Claude Code, Codex CLI, Gemini CLI, OpenCode stdout of 10 h runs"),
    "forum_swarm": (3, "Claude Code CLI / Codex CLI agents on a shared forum (open models behind Claude Code)"),
    "pybot_swarm": (3, "pi harness workers (1,000 agents)"),
    "subagent_study": (3, "Codex CLI and Claude Code with parallel subagents"),
    "ccbench": (3, "Claude Code harness with several models"),
    "hermes_traces": (3, "Hermes agent (Nous) tool-calling traces"),
    "tidyup_tango": (3, "Claude Code agent teams (native session files)"),
    "worldcup_claude": (3, "Claude Code orchestrator with subagent workers"),
    "moltbook": (3, "OpenClaw agents, one gateway log per agent"),
    "widesearch_swarm": (3, "DeepSeek Harness agent teams"),
    "swe_rebench_lb": (2, "SWE-agent-like scaffold (some Claude Code / Codex CLI configs)"),
    "longtail_swe": (2, "SWE-agent-like scaffold"),
    "bcp_search": (2, "search agent scaffold (search / open / find tools)"),
    "openresearcher": (2, "deep-research browse scaffold (harmony tool calls)"),
    "nemotron_search": (2, "search agent scaffold (tool calls, search results)"),
    "mast": (2, "multi-agent frameworks: AG2, MetaGPT, ChatDev, Magentic-One, HyperAgent, OpenManus"),
    "sealed_swarm": (2, "custom harness with look / board / submit tools"),
    "charter_societies": (1, "society game: agents invoke actions and laws each round"),
    "rh_swarm": (1, "coding tasks graded by unit tests, shared board; prompt / response only"),
    "societysim": (1, "Werewolf game engine: private scratchpads and public actions"),
    # round 3 (2026-12-05 evening)
    "dataclaw_zw": (3, "Codex, Claude Code, Cursor, OpenCode sessions (DataClaw export)"),
    "codex_desktop": (3, "Codex Desktop session files"),
    "oneshot3d": (3, "Claude Code, Codex, pi native session files"),
    "swebl_traces": (3, "Claude Code, Codex, pi stream-json"),
    "kernelbench_hard": (3, "Claude Code, Codex, OpenCode session files"),
    "kernelbench_mega": (3, "Claude Code, Codex, OpenCode session files"),
    "pi_glm_rebench": (3, "pi harness"),
    "wildclaw": (3, "OpenClaw sessions"),
    "wildclaw_roller": (3, "OpenClaw, Codex, Claude Code, OpenCode, DeepSeek harness sessions"),
    "terminal_trials": (2, "Claude Code, Codex CLI, Antigravity, Terminus-2 runs converted to ATIF trajectories"),
    "agent_waste": (2, "Kimi CLI, OpenCode, OpenClaw, Hermes, OpenHands, mini-swe traces (OTel-style turns)"),
    "termgrade": (2, "Terminus-2 terminal scaffold"),
    "agent_collusion": (2, "litellm two-agent scaffold with message / database / log tools"),
    "hcompany_cu": (2, "computer-use agent (click / type actions, screenshots dropped)"),
}
# frontier share from the dataset card, for sources whose logs do not name the model in metadata
CARD_FRONTIER = {"hermes_traces": 0.0, "nemotron_search": 0.0, "openresearcher": 0.0, "rh_swarm": 0.0, "pybot_swarm": 0.0,
                 "charter_societies": 0.6, "widesearch_swarm": 0.0, "sealed_swarm": 0.0,
                 "mast": 0.0, "societysim": 0.0,
                 "pi_glm_rebench": 0.0, "agent_collusion": 0.43,  # agent_collusion: 3 of 7 model families on the card are frontier (Claude Opus / Sonnet 4.6, GPT-5.6)
                 "moltbook": 0.3}  # moltbook: 18 of 60 sampled gateway logs configure GPT-5 or Claude Sonnet 4.6 (the rest Gemini Flash Lite, Kimi, GLM)


def main():
    audit = json.loads((HERE / "trace_audit.json").read_text())
    stats = json.loads((HERE / "stats.json").read_text())["per_source"] if (HERE / "stats.json").exists() else {}
    rows = []
    for s in C.SOURCES:
        a = audit.get(s, {})
        named = a.get("model_named_share", 0)
        # among sampled sessions that name their model (sessions without metadata are not counted as non-frontier)
        fr = a.get("frontier_share", 0) / named if named >= 0.3 and s not in CARD_FRONTIER else CARD_FRONTIER.get(s, 0.0)
        tier, what = HARNESS.get(s, (0, "?"))
        rows.append(dict(source=s, frontier=fr, frontier_from="sample" if named >= 0.3 and s not in CARD_FRONTIER else "card",
                         open=a.get("open_share"), harness=tier, harness_what=what, agentic=a.get("agentic_share"),
                         score=fr + tier / 3, tokens=stats.get(s, {}).get("tokens"), models=a.get("models", [])[:5]))
    rows.sort(key=lambda r: -r["score"])
    (HERE / "quality_rank.json").write_text(json.dumps(rows, indent=1) + "\n")
    for i, r in enumerate(rows, 1):
        print(f"{i:2d} {r['source']:18s} score {r['score']:.2f} frontier {r['frontier']:.0%} ({r['frontier_from']}) harness {r['harness']} "
              f"agentic {r['agentic'] if r['agentic'] is None else round(r['agentic'], 2)} | {r['harness_what'][:60]}")


if __name__ == "__main__":
    main()
