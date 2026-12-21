"""Blind fresh cohort for report 01c Sec. 6.1 (blind transfer test), chosen without any compression result.

PairLogs has no unused session text: data/agent_logs/download.py fetched every conversations/ shard of zanwenfu/PairLogs on
2026-12-05 for training (the HF repo adds only tier-B pointers/labels and metadata since), so the fresh cohort comes from the
never-trained held-out source researcharena (heldout_eval.AGENT; aisa-group/ResearchArena-Trajectories, Apache-2.0), whose
agent runs use the same three harnesses as PairLogs: Claude Code, Codex and OpenCode.
Rule (fixed before scoring): the agent's own session stream (red_team/solve_out_sanitized.json) of runs whose harness is
claude*, codex* or opencode*; whole sessions of at least 1 MB raw; not secret-flagged; not in the frozen heldout_sets.json
sample; per agent, length bands [1, 2), [2, 4), [4, inf) MB, sessions in seeded order (sha256 of SEED + session id) within a
band, bands taken round-robin until the agent reaches CAP raw bytes; one session per run directory (each run is its own
task snapshot; runs of one task family share only the task prompt).
Writes the texts to /data20/chandan.singh/data/blind_ra/<agent>/<k>_<sha8>.json and the ordered manifest (shard, row, session id,
bytes, sha256) with its own sha256 to data/agent_logs/results/blind_ra_manifest.json.
Run: .venv/bin/python data/agent_logs/blind_select.py
"""
import collections, glob, hashlib, json
from pathlib import Path

import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[2]
SRC = Path("/data20/chandan.singh/data/agent_logs/sessions/researcharena")
OUT = Path("/data20/chandan.singh/data/blind_ra")
MAN = REPO / "data/agent_logs/results/blind_ra_manifest.json"
SEED, CAP, MIN = "01c-blind-2026-12-12", 24_000_000, 1_000_000
BANDS = [(1e6, 2e6), (2e6, 4e6), (4e6, 1e12)]
AGENT = {"claude": "claudecode", "codex": "codex", "opencode": "opencode"}


def main():
    held = {(d["shard"], d["row"]) for d in json.load(open(REPO / "data/agent_logs/results/heldout_sets.json"))["sets"]["heldout_agent"]["docs"]
            if d["source"] == "researcharena"}
    cand = collections.defaultdict(list)
    for f in sorted(glob.glob(str(SRC / "part-*.parquet"))):
        sh = Path(f).stem
        for i, r in enumerate(pq.read_table(f, columns=["session_id", "n_bytes", "secrets"]).to_pylist()):
            p = r["session_id"].split("/")
            if p[-1] != "solve_out_sanitized.json" or int(r["n_bytes"]) < MIN or r["secrets"] or (sh, i) in held:
                continue
            run = p[2].split("__")
            ag = AGENT.get(run[2].split("_")[0]) if len(run) > 2 else None
            if ag:
                cand[ag].append(dict(shard=sh, row=i, session_id=r["session_id"], run="/".join(p[1:3]), raw_bytes=int(r["n_bytes"])))
    picked = {}
    for ag, rows in sorted(cand.items()):
        key = lambda r: hashlib.sha256((SEED + r["session_id"]).encode()).hexdigest()  # noqa: E731
        bands = [sorted([r for r in rows if lo <= r["raw_bytes"] < hi], key=key) for lo, hi in BANDS]
        got, tot, runs = [], 0, set()
        while tot < CAP and any(bands):
            for b in bands:
                if b and tot < CAP:
                    r = b.pop(0)
                    if r["run"] in runs:
                        continue
                    runs.add(r["run"]); got.append(r); tot += r["raw_bytes"]
        picked[ag] = got
    OUT.mkdir(parents=True, exist_ok=True)
    tables = {}
    for ag, rows in picked.items():
        d = OUT / ag
        d.mkdir(exist_ok=True)
        for f in d.glob("*.json"):
            f.unlink()
        for k, r in enumerate(rows):
            if r["shard"] not in tables:
                tables[r["shard"]] = pq.read_table(SRC / f"{r['shard']}.parquet", columns=["text"]).column(0)
            b = tables[r["shard"]][r["row"]].as_py().encode()
            r["sha256"] = hashlib.sha256(b).hexdigest()
            r["file"] = f"{ag}/{k:03d}_{r['sha256'][:8]}.json"
            (OUT / r["file"]).write_bytes(b)
    body = json.dumps(picked, sort_keys=True)
    man = dict(rule=__doc__.split("Rule (fixed before scoring): ")[1].split("Writes")[0].strip(), seed=SEED, cap_bytes_per_agent=CAP,
               source="researcharena (aisa-group/ResearchArena-Trajectories, Apache-2.0; heldout_eval.AGENT, never trained on)",
               candidates={ag: dict(n=len(v), bytes=sum(r["raw_bytes"] for r in v)) for ag, v in cand.items()},
               picked_summary={ag: dict(n=len(v), bytes=sum(r["raw_bytes"] for r in v)) for ag, v in picked.items()},
               manifest_sha256=hashlib.sha256(body.encode()).hexdigest(), sessions=picked)
    MAN.write_text(json.dumps(man, indent=1) + "\n")
    print(json.dumps({k: man[k] for k in ("candidates", "picked_summary", "manifest_sha256")}, indent=1))


if __name__ == "__main__":
    main()
