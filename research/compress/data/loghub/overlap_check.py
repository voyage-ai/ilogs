"""Never-finetuned check for the Loghub eval sets (data/loghub/make_sets.py): 32-token window fingerprints (sampled 1/16,
data/agent_logs/eval_overlap.fingerprints on Qwen3 tokens, as eval_overlap.py and agent_train_xfilter.py) of every Loghub
system's t1 and rate text, matched against the training documents of the system-log sources of mix v4 and v5
(heldout_eval.SYSLOG_TRAIN_V3: v5 changes only the agent sources). Scanned: each source's training split (split 0, not
secret), a seeded random subset of whole documents up to SCAN_CAP tokens per source (above the v5 per-source caps of
mix.py at 11.8e9 tokens, about 0.14B; smaller sources are scanned whole).
Per Loghub system: the share of its fingerprints found in any scanned training document ("any"), and the share found in
at most BOILER documents of a source ("rare": shared log templates such as kernel or sshd lines recur in many documents,
copied text does not). A system with a rare share above 1% is dropped from the eval sets.
Writes data/loghub/results/overlap.json. Run: .venv/bin/python data/loghub/overlap_check.py [--procs 48]
--sets gb/gb --tag gb: the same check on the 10^9-byte archive of data/loghub/make_gb.py (writes overlap_gb.json).
"""
import argparse, collections, glob, json, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / "data" / "agent_logs"))
from ilogs_research.finetune import heldout_eval as H  # noqa: E402
import eval_overlap as E  # noqa: E402
import general2 as G  # noqa: E402

TOKONLY = Path("/data20/chandan.singh/data/agent_logs/tokens/qwen3_min_tokonly")
LOGHUB = Path("/data20/chandan.singh/data/loghub")
OUT = Path(__file__).resolve().parent / "results" / "overlap.json"
SCAN_CAP, BOILER, DROP = 300_000_000, 20, 0.01


def loghub_fps(f):
    return f.parent.name, f.stem.split("_")[0], G.token_fps(f.read_text(errors="replace"))


_U = None
UNION_PATH = LOGHUB / "fp_union.npy"


def scan(args):
    src, base, rows = args
    global _U
    if _U is None:
        _U = np.load(UNION_PATH)
    t = np.memmap(base + ".bin", dtype=np.uint32, mode="r")
    d = np.load(base + ".docs.npy")
    res, ntok = [], 0
    for r in rows:
        h = E.fingerprints(np.asarray(t[d["offset"][r]:d["offset"][r] + d["ntok"][r]]))[1]
        ntok += int(d["ntok"][r])
        if len(h):
            i = np.minimum(np.searchsorted(_U, h), len(_U) - 1)
            m = np.unique(h[_U[i] == h])
            if len(m):
                res.append(m)
    return src, res, len(rows), ntok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=48)
    ap.add_argument("--sets", default="t1,rate", help="comma-separated dirs under LOGHUB whose *.log files are checked")
    ap.add_argument("--tag", default="", help="suffix of the output and fingerprint-union files (overlap_<tag>.json)")
    a = ap.parse_args()
    sfx = f"_{a.tag}" if a.tag else ""
    out_path, union_path = OUT.with_name(f"overlap{sfx}.json"), LOGHUB / f"fp_union{sfx}.npy"
    global UNION_PATH
    UNION_PATH = union_path
    t0 = time.time()
    with Pool(a.procs) as p:
        lf = p.map(loghub_fps, [f for d in a.sets.split(",") for f in sorted((LOGHUB / d).glob("*.log"))])
    sysfp = collections.defaultdict(list)
    for part, sy, h in lf:
        sysfp[sy].append(h)
    sysfp = {k: np.unique(np.concatenate(v)) for k, v in sysfp.items()}
    union = np.unique(np.concatenate(list(sysfp.values())))
    np.save(union_path, union)
    print(f"loghub fingerprints {len(union):,} ({time.time() - t0:.0f} s)", flush=True)
    rng = np.random.default_rng(0)
    jobs, plan = [], {}
    for s in H.SYSLOG_TRAIN_V3:
        shards = sorted(glob.glob(str(TOKONLY / s / "part-*.docs.npy")))
        if not shards:
            plan[s] = "no token shards"; continue
        cand = []
        for f in shards:
            d = np.load(f)
            ok = np.nonzero((d["split"] == 0) & ~d["secret"] & (d["ntok"] > 0))[0]
            cand += [(f[:-len(".docs.npy")], int(r), int(d["ntok"][r])) for r in ok]
        order = rng.permutation(len(cand))
        keep, tot = collections.defaultdict(list), 0
        for i in order:
            b, r, n = cand[i]
            if tot >= SCAN_CAP:
                break
            keep[b].append(r); tot += n
        plan[s] = dict(train_docs=len(cand), train_tokens=sum(c[2] for c in cand), scanned_docs=sum(map(len, keep.values())), scanned_tokens=tot)
        for b, rows in keep.items():
            rows.sort()
            for k in range(0, len(rows), 2000):
                jobs.append((s, b, rows[k:k + 2000]))
        print(s, plan[s], flush=True)
    hits = collections.defaultdict(list)
    with Pool(a.procs) as p:
        for src, res, n, ntok in p.imap_unordered(scan, jobs, chunksize=1):
            hits[src] += res
    df = {s: collections.Counter(h for m in v for h in m.tolist()) for s, v in hits.items()}
    anyh = set().union(*[set(c) for c in df.values()]) if df else set()
    rare = {h for c in df.values() for h, k in c.items() if k <= BOILER}
    out = dict(rule=f"window hashes of 32 Qwen3 tokens sampled 1/16; rare = found in <= {BOILER} scanned documents of a source; drop a system above {DROP:.0%} rare",
               scan_cap_tokens=SCAN_CAP, sources=plan, systems={}, by_source={})
    for sy, h in sorted(sysfp.items()):
        hs = set(h.tolist())
        out["systems"][sy] = dict(fingerprints=len(hs), any_share=len(hs & anyh) / len(hs), rare_share=len(hs & rare) / len(hs),
                                  drop=len(hs & rare) / len(hs) > DROP)
        print(sy, out["systems"][sy], flush=True)
    for s, c in df.items():
        out["by_source"][s] = dict(docs_with_hit=len(hits[s]), hashes=len(c), rare_hashes=sum(1 for k in c.values() if k <= BOILER))
    u = set(union.tolist())
    out["all"] = dict(fingerprints=len(u), any_share=len(u & anyh) / len(u), rare_share=len(u & rare) / len(u))
    out["seconds"] = round(time.time() - t0)
    print("all", out["all"], flush=True)
    out["sets"] = a.sets
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
