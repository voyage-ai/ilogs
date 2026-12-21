"""Strict eval / held-out filter for the tokenizer-only agent sources promoted to training in mix v5
(research/compress/ilogs_research/finetune/heldout_eval.AGENT_TRAIN_V5, 2026-12-12; user: "a larger corpus ... scaled up ~2x").

Targets (sampled 32-token window hashes, eval_overlap.fingerprints, as eval_overlap.py / general2.py):
  eval_files   general2.eval_fp(): every report 01 eval file (Loghub, SWE-chat, PairLogs samples / sessions, enwik8 at 100 KB / 1 MB)
               and heldout_code / heldout_code2 / heldout_json files, raw and minified
  rate_*       the rate sets of report 01 as the benches feed them (gb_header_probe.docs): rate_pairlogs (all PairLogs sessions),
               gb_enwik9 (all of enwik9 in 1 MB inputs, a superset of rate_enwik8)
  agenttrove64 the 64 AgentTrove eval files (/data20/.../agenttrove64; the source agenttrove itself is never promoted)
  heldout_*    the frozen heldout_agent / heldout_syslog / fineweb_val documents of results/heldout_sets.json (their stored tokens)
Documents scanned: exactly those prepare_zip.choose() picks for tokens/qwen3_zip32 (training budget 600M minified tokens per
source, --val-budget validation tokens), read from tokens/qwen3_min_tokonly. Rule (strict, as eval_overlap.py MIN_HITS = 1):
a document is dropped when it shares any matched hash that is rare in the source (found in at most BOILER = 20 scanned
documents of the source; more is shared boilerplate such as tool schemas or licence headers).
Output: results/agent_train_v5_xfilter.json (per source counts, drops by target; no text) and the excluded sha1s in
/data20/chandan.singh/data/agent_logs/agent_train_v5_exclude.json, which prepare_zip --exclude reads.
Run: .venv/bin/python data/agent_logs/agent_train_xfilter.py [--procs 64] [--sources a b]
Mix v6 (--version v6, 2026-12-13): the sources heldout_eval.AGENT_TRAIN_V6, budget 300M minified training tokens per source
(prepare_zip --train-set v6 --budget 300000000), the v5 targets plus "researcharena": every document of the tokenizer-only
source researcharena (the blind test cohort), so no promoted document shares a rare window with it. Files *_v6_* instead of *_v5_*.
"""
import argparse, collections, glob, json, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

_HERE = str(Path(__file__).resolve().parent)
sys.path[:] = [p for p in sys.path if p and str(Path(p).resolve()) != _HERE]  # the script dir's profile.py would shadow the stdlib module torch imports
from ilogs_research.finetune import heldout_eval as H  # before the data/agent_logs path (its profile.py shadows the stdlib module)
from ilogs_research.finetune import prepare_zip as PZ

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE))
sys.path.append(str(HERE.parents[1] / "data" / "benchmarks"))
import eval_overlap as E  # noqa: E402
import general2 as G  # noqa: E402

ROOT = Path("/data20/chandan.singh/data/agent_logs")
TOKONLY = ROOT / "tokens" / "qwen3_min_tokonly"
CACHE = ROOT / "agent_train_v5_eval_fp.npz"
EXCL = ROOT / "agent_train_v5_exclude.json"
OUT = HERE / "results" / "agent_train_v5_xfilter.json"
BOILER = 20
BUDGET, VAL_BUDGET = 600_000_000, 20_000_000  # as prepare_zip for qwen3_zip32 (il02_data_v5.sbatch)


def _fp_text(t):
    return G.token_fps(t)


def targets(procs):
    """{target: sorted unique hashes}, cached in CACHE."""
    if CACHE.exists():
        z = np.load(CACHE)
        return {str(n): z[f"t{i}"] for i, n in enumerate(z["names"])}
    from ilogs_research.finetune.prepare import pieces
    from minify import minify
    import gb_header_probe as GB
    out = {"eval_files": G.eval_fp()}
    for gset in ("rate_pairlogs", "gb_enwik9"):
        jobs = [p for d in GB.docs(gset, 1 << 40) for p in pieces(d.decode("utf-8", "replace") if isinstance(d, bytes) else d)]
        with Pool(procs) as p:
            out[gset] = np.unique(np.concatenate(p.map(_fp_text, jobs, chunksize=4)))
    jobs = []
    for f in sorted(Path("/data20/chandan.singh/data/agenttrove64").glob("*.txt")):
        t = f.read_text(errors="replace")
        m = minify(t)[0]
        jobs += pieces(t) + (pieces(m) if m != t else [])
    with Pool(procs) as p:
        out["agenttrove64"] = np.unique(np.concatenate(p.map(_fp_text, jobs)))
    sets = json.loads(H.SETS.read_text())["sets"]
    for name in ("heldout_agent", "heldout_syslog", "fineweb_val"):
        fps = []
        for d in sets[name]["docs"]:
            root = ROOT / "tokens" / ("qwen3_min" if d["source"] == "fineweb_edu" else "qwen3_min_tokonly")
            base = root / d["source"] / d["shard"]
            dd = np.load(str(base) + ".docs.npy")
            t = np.memmap(str(base) + ".bin", dtype=np.uint32, mode="r")
            for r in dd[(dd["row"] == d["row"]) & (dd["sha1"] == d["sha1"])]:
                fps.append(E.fingerprints(np.asarray(t[r["offset"]:r["offset"] + r["ntok"]]))[1])
        out[name] = np.unique(np.concatenate(fps))
    names = sorted(out)
    np.savez(CACHE, names=np.array(names), **{f"t{i}": out[n] for i, n in enumerate(names)})
    return out


_U = None


def scan(args):
    """One chosen shard of a source: (source, [(sha1, hashes matched)] of its documents with a match, documents scanned)."""
    src, sess, old = args
    global _U
    if _U is None:
        _U = np.load(str(CACHE) + ".union.npy", mmap_mode="r")  # shared pages across workers
    base = TOKONLY / src / Path(sess).stem
    t = np.memmap(str(base) + ".bin", dtype=np.uint32, mode="r")
    res = []
    for d in old:
        h = E.fingerprints(np.asarray(t[d["offset"]:d["offset"] + d["ntok"]]))[1]
        if len(h):
            i = np.minimum(np.searchsorted(_U, h), len(_U) - 1)
            m = np.unique(h[_U[i] == h])
            if len(m):
                res.append((int(d["sha1"]), m))
    return src, res, len(old)


def _shard_fps(base):
    """Sampled window hashes of every document of one token shard (all splits)."""
    d = np.load(base + ".docs.npy")
    t = np.memmap(base + ".bin", dtype=np.uint32, mode="r")
    fps = [E.fingerprints(np.asarray(t[r["offset"]:r["offset"] + r["ntok"]]))[1] for r in d if r["ntok"] > 0]
    return np.unique(np.concatenate(fps)) if fps else np.zeros(0, np.uint64)


def targets_v6(procs):
    """The v5 targets plus researcharena (all its tokenizer-only documents), cached in CACHE6."""
    if CACHE6.exists():
        z = np.load(CACHE6)
        return {str(n): z[f"t{i}"] for i, n in enumerate(z["names"])}
    out = targets(procs)
    bases = [f[: -len(".docs.npy")] for f in sorted(glob.glob(str(TOKONLY / "researcharena" / "part-*.docs.npy")))]
    assert bases, "researcharena tokens missing"
    with Pool(procs) as p:
        out["researcharena"] = np.unique(np.concatenate(p.map(_shard_fps, bases, chunksize=1)))
    names = sorted(out)
    np.savez(CACHE6, names=np.array(names), **{f"t{i}": out[n] for i, n in enumerate(names)})
    return out


CACHE6, EXCL6, OUT6 = ROOT / "agent_train_v6_eval_fp.npz", ROOT / "agent_train_v6_exclude.json", HERE / "results" / "agent_train_v6_xfilter.json"


def main():
    global CACHE, EXCL, OUT, BUDGET
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=64)
    ap.add_argument("--sources", nargs="*", default=None)
    ap.add_argument("--version", default="v5", choices=["v5", "v6"])
    a = ap.parse_args()
    t0 = time.time()
    if a.version == "v6":
        tg = targets_v6(a.procs)
        CACHE, EXCL, OUT, BUDGET = CACHE6, EXCL6, OUT6, 300_000_000
    else:
        tg = targets(a.procs)
    union = np.unique(np.concatenate(list(tg.values())))
    np.save(str(CACHE) + ".union.npy", union)
    print(f"targets: {', '.join(f'{k} {len(v):,}' for k, v in tg.items())}; union {len(union):,} hashes ({time.time() - t0:.0f} s)", flush=True)
    sources = a.sources or (H.AGENT_TRAIN_V6 if a.version == "v6" else H.AGENT_TRAIN_V5)
    jobs = [(s, sess, old) for s in sources for sess, _, old in PZ.choose(s, BUDGET, VAL_BUDGET, min_root=TOKONLY)]
    hits = collections.defaultdict(list); scanned = collections.Counter()
    with Pool(a.procs) as p:
        for src, res, n in p.imap_unordered(scan, sorted(jobs, key=lambda j: -int(j[2]["ntok"].sum())), chunksize=1):
            hits[src] += res; scanned[src] += n
    matched = np.unique(np.concatenate([m for s in sources for _, m in hits[s]] or [np.zeros(0, np.uint64)]))
    owner = collections.defaultdict(list)  # matched hash -> target names (only the matched ones, not every target hash)
    for k, v in tg.items():
        for h in matched[np.isin(matched, v)].tolist():
            owner[h].append(k)
    stats, excl = {}, {}
    for s in sources:
        df = collections.Counter(h for _, m in hits[s] for h in m.tolist())
        rare = {h for h, c in df.items() if c <= BOILER}
        drop, by_t = [], collections.Counter()
        for sha, m in hits[s]:
            r = [h for h in m.tolist() if h in rare]
            if r:
                drop.append(sha)
                by_t.update({k for h in r for k in owner.get(h, ["?"])})
        excl[s] = sorted(set(drop))
        stats[s] = dict(docs_scanned=scanned[s], docs_with_any_hit=len(hits[s]), docs_dropped=len(excl[s]),
                        matched_hashes=len(df), rare_hashes=len(rare), dropped_by_target=dict(by_t.most_common()))
        print(s, stats[s], flush=True)
    EXCL.write_text(json.dumps(excl))
    OUT.write_text(json.dumps(dict(rule=f"drop a document sharing any matched hash found in <= {BOILER} scanned documents of the source",
                                   budget=BUDGET, val_budget=VAL_BUDGET, targets={k: len(v) for k, v in tg.items()},
                                   exclude_file=str(EXCL), seconds=round(time.time() - t0), sources=stats), indent=1) + "\n")


if __name__ == "__main__":
    main()
