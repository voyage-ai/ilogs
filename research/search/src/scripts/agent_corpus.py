"""Agent-log corpus for the search benchmark (report 02): one document per event (non-empty line of a session), as jsonl
{"text", "source", "session", "line"} that ilogs and infini-gram mini both read. Whole sessions from the compression
project's data/agent_logs corpus; sessions with a detected credential pattern are dropped; bytes are capped per source.
  python scripts/agent_corpus.py --out DIR [--scale 1.0] [--procs 32]
"""

import argparse, glob, json, os
from multiprocessing import Pool
import orjson
import pyarrow.parquet as pq

SRC = "/data20/chandan.singh/data/agent_logs/sessions"
CAPS = {
    "agentlogs": 9,
    "swe_chat": 9,
    "pairlogs": 4.5,
    "openresearcher": 4,
    "posttrainbench": 3.5,
    "pybot_swarm": 3,
    "forum_swarm": 3,
    "subagent_study": 2.5,
    "terminal_trials": 2,
    "dataclaw_pom": 2,
    "bcp_search": 1.5,
    "swebl_traces": 1.5,
    "hermes_traces": 1.4,
    "wildclaw_roller": 1,
    "dataclaw_zw": 0.9,
    "pi_sessions": 0.6,
    "dataclaw_woc": 0.4,
}  # GB of text


def one(job):
    src, path, out, cap = job
    n = docs = sess = dropped = 0
    with open(out + ".tmp", "wb") as g:
        for b in pq.ParquetFile(path).iter_batches(batch_size=16, columns=["session_id", "secrets", "text"]):
            for r in b.to_pylist():
                if n >= cap:
                    break
                if r["secrets"]:
                    dropped += 1
                    continue
                sess += 1
                for i, l in enumerate(r["text"].split("\n")):
                    if l.strip():
                        g.write(orjson.dumps({"text": l, "source": src, "session": r["session_id"], "line": i}) + b"\n")
                        n += len(l.encode("utf-8", "replace"))
                        docs += 1
            if n >= cap:
                break
    os.replace(out + ".tmp", out)
    return src, n, docs, sess, dropped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--procs", type=int, default=32)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jobs = []
    for src, gb in CAPS.items():
        fs = sorted(glob.glob(f"{SRC}/{src}/part-*.parquet"))
        cap = gb * 1e9 * a.scale
        k = min(len(fs), max(1, round(cap / 0.4e9)))  # files spread over the source, an equal share from each
        for f in [fs[i * len(fs) // k] for i in range(k)]:
            jobs.append((src, f, os.path.join(a.out, f"{src}_{os.path.basename(f)[5:10]}.jsonl"), cap / k))
    per = {}
    with Pool(a.procs) as p:
        for src, *v in p.imap_unordered(one, jobs, chunksize=1):
            per[src] = [x + y for x, y in zip(per.get(src, [0] * 4), v)]
    # infini-gram mini cannot find the smallest byte of its corpus (it takes the role of the terminator). Events have no
    # raw
    # newline, so that byte would be the space; one document with a newline makes it the newline, as in web text.
    with open(os.path.join(a.out, "aaa_newline.jsonl"), "wb") as g:
        g.write(orjson.dumps({"text": "\n", "source": "none", "session": "", "line": 0}) + b"\n")
    st = {
        "per_source": {s: dict(zip(("bytes", "docs", "sessions", "dropped_secret"), v)) for s, v in sorted(per.items())}
    }
    st.update(
        {k: sum(v[k] for v in st["per_source"].values()) for k in ("bytes", "docs", "sessions", "dropped_secret")}
    )
    json.dump(st, open(os.path.join(os.path.dirname(os.path.abspath(a.out)), "stats.json"), "w"), indent=1)
    print(json.dumps(st))


if __name__ == "__main__":
    main()
