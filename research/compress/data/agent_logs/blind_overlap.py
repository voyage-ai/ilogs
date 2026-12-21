"""Overlap check of the 01c blind fresh cohort (data/agent_logs/blind_select.py) against the training / healing inputs, as
data/loghub/overlap_check.py does for Loghub: sampled 32-token window fingerprints (eval_overlap.fingerprints on Qwen3 tokens,
1/16) of each fresh session, matched against
  train    the training split (split 0, not secret) of every training source of mix v4 and v5: catalog.SOURCES in
           tokens/qwen3_min, plus heldout_eval.AGENT_TRAIN_V5 and SYSLOG_TRAIN_V3 in tokens/qwen3_min_tokonly; per source a
           seeded random subset of whole documents up to SCAN_CAP tokens (smaller sources whole). The heals read the same
           sources, so this covers their inputs.
  eval     every report 01 eval file (heldout_eval.eval_fp: Loghub, SWE-chat, PairLogs samples / sessions, enwik8, ...)
Per session: windows, windows found in any scanned training document, "rare" ones (in at most BOILER documents of a source;
more = shared boilerplate such as tool schemas), eval windows; kept under the held-out rule (rare share < 1% or < 2 windows,
no eval window) and the strict rule (rare share <= 0.1%).
Writes data/agent_logs/results/blind_ra_overlap.json. Run: .venv/bin/python data/agent_logs/blind_overlap.py [--procs 48]
"""
import argparse, collections, glob, json, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

_HERE = str(Path(__file__).resolve().parent)
sys.path[:] = [p for p in sys.path if p and str(Path(p).resolve()) != _HERE]  # its profile.py shadows the stdlib module
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from ilogs_research.finetune import heldout_eval as H  # noqa: E402
from ilogs_research.finetune import data as D  # noqa: E402
sys.path.append(_HERE)
import catalog  # noqa: E402
import eval_overlap as E  # noqa: E402
import general2 as G  # noqa: E402

MAN = REPO / "data/agent_logs/results/blind_ra_manifest.json"
BLIND = Path("/data20/chandan.singh/data/blind_ra")
OUT = REPO / "data/agent_logs/results/blind_ra_overlap.json"
UNION = Path("/data20/chandan.singh/data/blind_ra/fp_union.npy")
SCAN_CAP, BOILER = 300_000_000, 20


def fps(f):
    return f, G.token_fps((BLIND / f).read_text(errors="replace"))


_U = None


def scan(args):
    src, base, rows = args
    global _U
    if _U is None:
        _U = np.load(UNION)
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
    a = ap.parse_args()
    t0 = time.time()
    man = json.load(open(MAN))
    files = [r["file"] for ag in sorted(man["sessions"]) for r in man["sessions"][ag]]
    with Pool(a.procs) as p:
        fp = dict(p.map(fps, files, chunksize=1))
    union = np.unique(np.concatenate(list(fp.values())))
    np.save(UNION, union)
    print(f"fresh fingerprints {len(union):,} ({time.time() - t0:.0f} s)", flush=True)
    roots = [(s, D.TOK_ROOT) for s in sorted(catalog.SOURCES)] + [(s, D.TOKONLY_ROOT) for s in H.AGENT_TRAIN_V5 + H.SYSLOG_TRAIN_V3]
    rng = np.random.default_rng(0)
    jobs, plan = [], {}
    for s, root in roots:
        shards = sorted(glob.glob(str(root / s / "part-*.docs.npy")))
        if not shards:
            plan[s] = "no token shards"; continue
        cand = []
        for f in shards:
            d = np.load(f)
            ok = np.nonzero((d["split"] == 0) & ~d["secret"] & (d["ntok"] > 0))[0]
            cand += [(f[:-len(".docs.npy")], int(r), int(d["ntok"][r])) for r in ok]
        keep, tot = collections.defaultdict(list), 0
        for i in rng.permutation(len(cand)):
            b, r, n = cand[i]
            if tot >= SCAN_CAP:
                break
            keep[b].append(r); tot += n
        plan[s] = dict(root=root.name, train_docs=len(cand), train_tokens=sum(c[2] for c in cand), scanned_docs=sum(map(len, keep.values())), scanned_tokens=tot)
        for b, rows in keep.items():
            rows.sort()
            for k in range(0, len(rows), 2000):
                jobs.append((s, b, rows[k:k + 2000]))
    print(f"{len(roots)} sources, {len(jobs)} scan jobs, {sum(v['scanned_tokens'] for v in plan.values() if isinstance(v, dict)) / 1e9:.1f}B tokens", flush=True)
    hits = collections.defaultdict(list)
    with Pool(a.procs) as p:
        for k, (src, res, n, ntok) in enumerate(p.imap_unordered(scan, jobs, chunksize=1)):
            hits[src] += res
            if k % 200 == 0:
                print(k, len(jobs), f"{time.time() - t0:.0f} s", flush=True)
    df = {s: collections.Counter(h for m in v for h in m.tolist()) for s, v in hits.items()}
    anyh = set().union(*[set(c) for c in df.values()]) if df else set()
    rare = {h for c in df.values() for h, k in c.items() if k <= BOILER}
    ev = set(H.eval_fp(a.procs).tolist())
    out = dict(rule=(f"window hashes of 32 Qwen3 tokens sampled 1/16; rare = found in <= {BOILER} scanned training documents of a source; "
                     "held-out rule: drop at rare share >= 1% (and >= 2 windows) or any report 01 eval window; strict: rare share <= 0.1%"),
               scan_cap_tokens=SCAN_CAP, sources=plan, sessions={}, by_source={})
    for f, h in fp.items():
        hs = set(h.tolist()); n = max(1, len(hs)); nr = len(hs & rare)
        out["sessions"][f] = dict(windows=len(hs), any_share=len(hs & anyh) / n, rare_windows=nr, rare_share=nr / n, eval_windows=len(hs & ev),
                                  heldout_rule_keep=not (nr >= max(2, 0.01 * n) or len(hs & ev)), strict_keep=nr / n <= 0.001)
    for ag in sorted(man["sessions"]):
        ss = [out["sessions"][r["file"]] for r in man["sessions"][ag]]
        out.setdefault("agents", {})[ag] = dict(sessions=len(ss), kept_heldout_rule=sum(s["heldout_rule_keep"] for s in ss),
                                                kept_strict=sum(s["strict_keep"] for s in ss), max_rare_share=max(s["rare_share"] for s in ss),
                                                mean_any_share=sum(s["any_share"] for s in ss) / len(ss))
    for s, c in df.items():
        out["by_source"][s] = dict(docs_with_hit=len(hits[s]), hashes=len(c), rare_hashes=sum(1 for k in c.values() if k <= BOILER))
    u = set(union.tolist())
    out["all"] = dict(fingerprints=len(u), any_share=len(u & anyh) / len(u), rare_share=len(u & rare) / len(u), eval_share=len(u & ev) / len(u))
    out["manifest_sha256"] = man["manifest_sha256"]
    out["seconds"] = round(time.time() - t0)
    print(json.dumps(out["agents"]), out["all"], flush=True)
    OUT.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
