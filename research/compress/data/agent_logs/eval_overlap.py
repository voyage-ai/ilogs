"""Check that the report 01 evaluation data does not overlap the agent-log fine-tuning corpus (report 02), and write the
corpus sessions to exclude. Eval files: every file of every set in data/benchmarks/datasets.py (Loghub, SWE-chat and
PairLogs samples and sessions, PairLogsLong, SWE-chat long, enwik8 at 100 KB and 1 MB).

Method (format independent, on Qwen3 tokens): fingerprints = hashes of all 32-token windows, kept where the hash falls in
a fixed 1/16 bucket (content-defined sampling, so the same text gives the same fingerprints in any document). Every corpus
session's fingerprints are matched against the eval fingerprints. A fingerprint found in more than BOILER corpus sessions
is boilerplate (agent system prompts, tool schemas, licence headers) and ignored. A corpus session is flagged when it shares
at least MIN_HITS rare fingerprints with one eval file, or at least MIN_FRAC of that eval file's rare fingerprints. With MIN_HITS = 1
(strict, the default since 2026-12-05) no kept session shares any rare window with any eval file. General text
(catalog.GENERAL, e.g. web pages that quote Wikipedia) gets no boilerplate exemption: any shared window flags it.
Writes data/agent_logs/eval_overlap.json: per eval file (fingerprints, share found in the corpus before and after the
exclusion) and the flagged sessions (source, sha1, eval file, hits); research/compress/ilogs_research/finetune/data.py and profile.py drop them.
Run: .venv/bin/python data/agent_logs/eval_overlap.py [--procs 64]
"""
import argparse, glob, json, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
TOK = Path("/data20/chandan.singh/data/agent_logs/tokens/qwen3_min")
sys.path.insert(0, str(HERE))
import catalog  # noqa: E402
SESS = Path("/data20/chandan.singh/data/agent_logs/sessions")
N, SAMPLE, BOILER, MIN_HITS, MIN_FRAC = 32, 16, 20, 1, 0.02  # MIN_HITS 1 (strict, 2026-12-05): any shared rare window excludes a session
CHUNK = 1 << 24  # tokens hashed at a time per worker (memory)
K = np.random.default_rng(12345).integers(1, 2**63, size=N, dtype=np.uint64) | np.uint64(1)


def fingerprints(t):
    """uint32 tokens -> (positions, hashes) of sampled 32-token windows."""
    n = len(t) - N + 1
    if n <= 0:
        return np.zeros(0, np.int64), np.zeros(0, np.uint64)
    t = t.astype(np.uint64)
    h = np.zeros(n, np.uint64)
    with np.errstate(over="ignore"):
        for j in range(N):
            h += t[j:j + n] * K[j]
        h ^= h >> np.uint64(29)
        h *= np.uint64(0xBF58476D1CE4E5B9)
        h ^= h >> np.uint64(32)
    keep = (h % np.uint64(SAMPLE)) == 0
    return np.nonzero(keep)[0], h[keep]


def eval_files():
    import datasets as B
    files = {}  # path -> report 01 dataset
    for ds, (_, pat, sess) in B.DATASETS.items():
        if ds in B.MINIFIED:
            continue  # same content as the unminified set
        for f in (pat if isinstance(pat, list) else sorted(B.SAMPLE.glob(pat))):
            files.setdefault(str(f), ds)
        if sess:
            for f in sorted((ROOT / sess).glob("*.jsonl")):
                files.setdefault(str(f), ds + " (sessions)")
    return {f: d for f, d in sorted(files.items()) if Path(f).exists()}


_E = None


def scan(args):
    """One token shard: (shard base, list of (doc row, fingerprint) matches)."""
    base, efp = args
    global _E
    if _E is None:
        _E = np.load(efp)
    docs = np.load(base + ".docs.npy")
    t = np.memmap(base + ".bin", dtype=np.uint32, mode="r")
    P, H = [], []
    for s in range(0, max(1, len(t) - N + 1), CHUNK):  # chunks overlapping by N - 1 tokens: each window seen once
        p, h = fingerprints(np.asarray(t[s:s + CHUNK + N - 1]))
        hit = np.isin(h, _E)
        P.append(p[hit] + s); H.append(h[hit])
    pos, h = np.concatenate(P), np.concatenate(H)
    ends = docs["offset"] + docs["ntok"]
    d = np.searchsorted(ends, pos, side="right")
    ok = (d < len(docs)) & (pos + N <= ends[np.minimum(d, len(docs) - 1)])  # window inside one document
    return base, d[ok].astype(np.int64), h[ok]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=64)
    ap.add_argument("--sources", nargs="*", help="only these corpus sources (test; output goes to eval_overlap_test.json)")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(sorted(glob.glob(
        "/data20/chandan.singh/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base/snapshots/*/"))[0])
    files = eval_files()
    ev = {}
    for f in files:
        ids = np.asarray(tok(open(f, encoding="utf-8", errors="replace").read(), add_special_tokens=False)["input_ids"], np.uint32)
        ev[f] = np.unique(fingerprints(ids)[1])
    allfp = np.unique(np.concatenate(list(ev.values())))
    efp = str(HERE / ".eval_fp.npy")
    np.save(efp, allfp)
    shards = sorted(p[:-len(".docs.npy")] for p in glob.glob(str(TOK / "*" / "part-*.docs.npy"))
                    if (SESS / Path(p).parent.name / (Path(p).name[:-len(".docs.npy")] + ".parquet")).exists()
                    and Path(p).parent.name in {**catalog.SOURCES, **catalog.GENERAL} and (not a.sources or Path(p).parent.name in a.sources))
    with Pool(a.procs) as p:
        res = p.map(scan, [(s, efp) for s in shards], chunksize=1)
    Path(efp).unlink()
    # document frequency of each matched fingerprint over corpus sessions
    pairs = {}  # fp -> set of (shard, doc)
    for base, d, h in res:
        for di, hi in set(zip(d.tolist(), h.tolist())):
            pairs.setdefault(hi, set()).add((base, di))
    rare = {h for h, s in pairs.items() if len(s) <= BOILER}
    per_eval, flagged = {}, {}
    for f, fp in ev.items():
        fps = set(fp.tolist())
        r = [h for h in fps if h in rare]
        found = len(r)
        boiler = sum(1 for h in fps if h in pairs and h not in rare)
        hits = {}
        for h in r:
            for key in pairs[h]:
                hits[key] = hits.get(key, 0) + 1
        for h in fps:  # general text (catalog.GENERAL): no boilerplate exemption, any shared window flags the page
            if h in pairs and h not in rare:
                for key in pairs[h]:
                    if Path(key[0]).parent.name in catalog.GENERAL:
                        hits[key] = hits.get(key, 0) + 1
        nonboiler = len(fps) - boiler
        bad = {k: v for k, v in hits.items() if v >= MIN_HITS or v >= MIN_FRAC * max(1, nonboiler)}
        for k, v in bad.items():
            flagged.setdefault(k, []).append((f, v))
        per_eval[str(Path(f).relative_to(ROOT)) if f.startswith(str(ROOT)) else f] = dict(set=files[f],
            fingerprints=len(fps), boilerplate=boiler, rare_found=found,
            rare_found_share=found / max(1, nonboiler), sessions_flagged=len(bad))
    out_flag = []
    for (base, di), evs in sorted(flagged.items()):
        d = np.load(base + ".docs.npy")[di]
        out_flag.append(dict(source=Path(base).parent.name, shard=Path(base).name, row=int(d["row"]), sha1=int(d["sha1"]),
                             nbytes=int(d["nbytes"]), eval=[(str(Path(f).name), v) for f, v in evs]))
    # residual: rare eval fingerprints still present in sessions that are not flagged
    flagged_keys = set(flagged)
    for f, fp in ev.items():
        k = str(Path(f).relative_to(ROOT)) if f.startswith(str(ROOT)) else f
        per_eval[k]["rare_found_after"] = sum(1 for h in set(fp.tolist()) if h in rare and any(x not in flagged_keys for x in pairs[h]))
    res = dict(params=dict(window=N, sample=SAMPLE, boilerplate_sessions=BOILER, min_hits=MIN_HITS, min_frac=MIN_FRAC),
               eval_files=per_eval, flagged=out_flag, exclude_sha1=sorted({x["sha1"] for x in out_flag}),
               corpus_shards=len(shards))
    (HERE / ("eval_overlap_test.json" if a.sources else "eval_overlap.json")).write_text(json.dumps(res, indent=1) + "\n")
    print(f"{len(files)} eval files, {len(shards)} shards, {len(out_flag)} sessions flagged")
    for k, v in per_eval.items():
        print(f"  {k}: {v['fingerprints']} fps, boiler {v['boilerplate']}, rare found {v['rare_found']} "
              f"({v['rare_found_share']:.1%}), flagged {v['sessions_flagged']}, after {v['rare_found_after']}")


if __name__ == "__main__":
    main()
