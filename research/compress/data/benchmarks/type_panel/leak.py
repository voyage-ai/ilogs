"""Leak check of the DEV type panel and FINAL v1 against every training mix (v2-v6), uncapped. CPU only; counts and hashes only.

Targets: every file of data/benchmarks/results/type_panel/dev_manifest.json and data/benchmarks/final_manifest.json. Per file,
the sampled 32-token window hashes of its raw and minified text (general2.text_fps: Qwen3 tokens, eval_overlap.fingerprints,
1/16 sampling; the same rule as gen_panel_leak.py, overlap_check.py and the v5 / v6 strict filters).
Training side, scanned whole (all splits, no token cap, a superset of what any mix read):
  tokens/qwen3_min/<s>           for s in catalog.SOURCES, GENERAL, GENERAL2 and the domain sources of mix v1-v6
                                 (prune_scan.DOMAINS + code_python2, multiling_fw2b)
  tokens/qwen3_min_tokonly/<s>   for s in heldout_eval.SYSLOG_TRAIN_V6 + AGENT_TRAIN_V5 + AGENT_TRAIN_V6
Each training document's tokens are hashed with a numba copy of eval_overlap.fingerprints (checked equal on a sample); a hash
found in a target is counted once per training document. Per target file: share of its hashes found in any training
document (any_share), and share found in at most BOILER documents (rare_share; shared boilerplate such as agent system prompts
or common log templates is in many documents, copied text is not). A file with rare_share above DROP (0.1%) is marked drop.
FINAL files are also checked against DEV files and the report 01 eval files (sha and hash overlap).
Writes data/benchmarks/results/type_panel/leak.json (per DEV file; FINAL only per-type totals and the list of dropped FINAL
files by manifest path, no per-file shares).
Run: PYTHONPATH=. .venv/bin/python data/benchmarks/type_panel/leak.py --procs 96
"""
import argparse, collections, glob, json, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.append(str(ROOT / "data/agent_logs"))  # appended: its profile.py must not shadow the stdlib
from ilogs_research.finetune import heldout_eval as _H  # noqa: E402,F401  (first: general2 later puts data/agent_logs, whose profile.py
#                                                    shadows the stdlib, at the front of sys.path)
RES = ROOT / "data/benchmarks/results/type_panel"
TOK = Path("/data20/chandan.singh/data/agent_logs/tokens")
UNION = Path("/data20/chandan.singh/runs/type_panel/leak_union.npy")
BOILER, DROP, DROP_ANY, CHUNK = 20, 0.001, 0.005, 1 << 26  # DROP_ANY: the gen_panel_leak_full.py audit rule (> 0.5% of windows)
STATE = Path("/data20/chandan.singh/runs/type_panel/leak_state.pkl")


def target_fps(args):
    """(path, hashes) of one piece (byte range cut at line ends) of a target file; pieces of a file are unioned"""
    path, a, b = args
    import general2 as G
    with open(path, "rb") as f:
        f.seek(a); x = f.read(b - a)
    return path, G.text_fps(x.decode("utf-8", "replace"))


def pieces(path, size=16 << 20):
    """byte ranges of at most about size bytes, cut after a newline when there is one"""
    n = Path(path).stat().st_size
    out, a = [], 0
    with open(path, "rb") as f:
        while a < n:
            b = min(n, a + size)
            if b < n:
                f.seek(b); tail = f.read(1 << 20); k = tail.find(b"\n")
                b = b + k + 1 if k >= 0 else b
            out.append((path, a, b)); a = b
    return out or [(path, 0, 0)]


def training_bins():
    import catalog as C
    from ilogs_research.finetune import heldout_eval as H
    from ilogs_research.finetune.prune_scan import DOMAINS
    gen = set(C.SOURCES) | set(getattr(C, "GENERAL", {})) | set(getattr(C, "GENERAL2", {})) | {"code_python2", "multiling_fw2b"}
    for _, v in DOMAINS.values():
        gen |= set(v) if isinstance(v, list) else set()
    tok = set(H.SYSLOG_TRAIN_V6) | set(H.AGENT_TRAIN_V5) | set(H.AGENT_TRAIN_V6)
    bins, missing = [], []
    for root, srcs in (("qwen3_min", gen), ("qwen3_min_tokonly", tok)):
        for s in sorted(srcs):
            fs = sorted(glob.glob(str(TOK / root / s / "part-*.bin")))
            if not fs:
                missing.append(f"{root}/{s}")
            bins += [(f"{root}/{s}", f) for f in fs]
    return bins, missing


_U = None
_FP = None


def _kernel():
    import numba
    import eval_overlap as E
    K = np.asarray(E.K, np.uint64)
    N, S = int(E.N), np.uint64(E.SAMPLE)

    @numba.njit(cache=True, nogil=True)
    def fp(t, K, N, S):
        n = len(t) - N + 1
        if n <= 0:
            return np.zeros(0, np.int64), np.zeros(0, np.uint64)
        pos = np.empty(n // 8 + 16, np.int64)
        hs = np.empty(n // 8 + 16, np.uint64)
        m = 0
        for i in range(n):
            h = np.uint64(0)
            for j in range(N):
                h += np.uint64(t[i + j]) * K[j]
            h ^= h >> np.uint64(29)
            h *= np.uint64(0xBF58476D1CE4E5B9)
            h ^= h >> np.uint64(32)
            if h % S == 0:
                if m == len(pos):
                    pos2 = np.empty(2 * m, np.int64); hs2 = np.empty(2 * m, np.uint64)
                    pos2[:m] = pos; hs2[:m] = hs; pos = pos2; hs = hs2
                pos[m] = i; hs[m] = h; m += 1
        return pos[:m], hs[:m]

    return lambda t: fp(t, K, N, S)


def scan(args):
    """(source, bin, tokens, [(hash, n docs)]) of the target hashes found in one token file, counted once per document"""
    src, f = args
    global _U, _FP
    if _U is None:
        _U = np.load(UNION); _FP = _kernel()
    t = np.memmap(f, dtype=np.uint32, mode="r")
    d = np.load(f[:-4] + ".docs.npy")
    off = d["offset"].astype(np.int64); nt = d["ntok"].astype(np.int64)
    pairs = []
    a = 0
    while a < len(t):
        b = min(len(t), a + CHUNK)
        pos, h = _FP(np.asarray(t[a:min(len(t), b + 31)]))
        if len(h):
            i = np.minimum(np.searchsorted(_U, h), len(_U) - 1)
            k = _U[i] == h
            if k.any():
                p = pos[k] + a
                doc = np.searchsorted(off, p, side="right") - 1
                inside = p + 32 <= off[doc] + nt[doc]  # windows that cross a document end are not counted
                pairs.append(np.stack([h[k][inside], doc[inside].astype(np.uint64)], 1))
        a = b
    if pairs:
        u = np.unique(np.concatenate(pairs), axis=0)
        hh, c = np.unique(u[:, 0], return_counts=True)
        return src, f, len(t), list(zip(hh.tolist(), c.tolist()))
    return src, f, len(t), []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=48)
    ap.add_argument("--limit-bins", type=int, default=0, help="smoke test: scan only this many token files")
    ap.add_argument("--reduce-only", action="store_true", help="recompute leak.json from the saved scan state (new rules)")
    ap.add_argument("--final-sessions", action="store_true", help="per-session audit of the FINAL candidates (final_eval_build.py cand)")
    ap.add_argument("--reuse", action="store_true", help="--final-sessions: reuse the saved training scan of the candidates")
    a = ap.parse_args()
    if a.final_sessions:
        sys.path.insert(0, str(ROOT / "data/benchmarks"))
        return final_sessions(a)
    t0 = time.time()
    if a.reduce_only:
        import pickle
        st = pickle.loads(STATE.read_bytes())
        dev = json.loads((RES / "dev_manifest.json").read_text())
        fin = json.loads((ROOT / "data/benchmarks/final_manifest.json").read_text())
        return reduce(dev, fin, st["fps"], collections.Counter(st["ndoc"]), {h: set(v) for h, v in st["by_src"].items()}, st["toks"],
                      st["bins"], st["missing"], a, t0)
    import eval_overlap as E
    fp = _kernel()  # check the numba copy against the reference
    x = np.random.default_rng(0).integers(0, 151_000, 200_000).astype(np.uint32)
    r0, r1 = E.fingerprints(x), fp(x)
    assert np.array_equal(r0[0], r1[0]) and np.array_equal(r0[1], r1[1]), "numba fingerprints differ"
    dev = json.loads((RES / "dev_manifest.json").read_text())
    fin_p = ROOT / "data/benchmarks/final_manifest.json"
    fin = json.loads(fin_p.read_text()) if fin_p.exists() else dict(files=[], root="")
    targets = [(str(Path(dev["root"]) / f["file"]),) for f in dev["files"]] + [(str(Path(fin["root"]) / f["file"]),) for f in fin["files"]]
    jobs = [pc for (t,) in targets for pc in pieces(t)]
    fps = collections.defaultdict(list)
    with Pool(a.procs) as p:
        for path, h in p.imap_unordered(target_fps, sorted(jobs, key=lambda j: j[1] - j[2]), chunksize=1):
            fps[path].append(h)
    fps = {k: np.unique(np.concatenate(v)) for k, v in fps.items()}
    print(f"targets {len(fps)} ({time.time() - t0:.0f} s)", flush=True)
    union = np.unique(np.concatenate([v for v in fps.values() if len(v)] or [np.zeros(0, np.uint64)]))
    UNION.parent.mkdir(parents=True, exist_ok=True); np.save(UNION, union)
    bins, missing = training_bins()
    if a.limit_bins:
        bins = bins[:: max(1, len(bins) // a.limit_bins)][: a.limit_bins]
    print(f"union {len(union):,}; training files {len(bins)}, missing {missing}", flush=True)
    ndoc = collections.Counter()
    by_src = collections.defaultdict(set)
    toks = collections.Counter()
    done = 0
    with Pool(a.procs) as p:
        for src, f, n, res in p.imap_unordered(scan, sorted(bins, key=lambda x: -Path(x[1]).stat().st_size), chunksize=1):
            toks[src] += n; done += 1
            for h, c in res:
                ndoc[h] += c; by_src[h].add(src)
            if done % 200 == 0:
                print(f"  {done}/{len(bins)} files, {sum(toks.values()) / 1e9:.1f}B tokens ({time.time() - t0:.0f} s)", flush=True)
    print(f"scan done: {sum(toks.values()) / 1e9:.1f}B tokens ({time.time() - t0:.0f} s)", flush=True)
    import pickle
    STATE.write_bytes(pickle.dumps(dict(fps=fps, ndoc=dict(ndoc), by_src={h: sorted(v) for h, v in by_src.items()}, toks=dict(toks),
                                        bins=len(bins), missing=missing)))
    reduce(dev, fin, fps, ndoc, by_src, toks, len(bins), missing, a, t0)


def reduce(dev, fin, fps, ndoc, by_src, toks, nbins, missing, a, t0):
    bins = range(nbins)

    def row(path):
        h = fps[path]
        if not len(h):
            return dict(fingerprints=0, any_share=0.0, rare_share=0.0, drop=False, top_sources={})
        hit = [x for x in h.tolist() if x in ndoc]
        rare = [x for x in hit if ndoc[x] <= BOILER]
        srcs = collections.Counter(s for x in rare for s in by_src[x])
        rs = len(rare) / len(h)
        ash = len(hit) / len(h)
        return dict(fingerprints=int(len(h)), any_share=round(ash, 6), rare_share=round(rs, 6), drop=rs > DROP or ash > DROP_ANY,
                    top_sources=dict(srcs.most_common(5)))

    out = dict(rule=f"uncapped 32-token window hashes (1/16 sample) of raw + minified text vs every document of the training "
                    f"sources of mixes v2-v6 (all 131 lp03_ft sources of gen_panel_leak_full.py plus 12 v6 agent sources, all splits); "
                    f"rare = found in <= {BOILER} training documents; drop if any_share > {DROP_ANY:.1%} or rare_share > {DROP:.1%} "
                    f"(FINAL also: > {DROP:.1%} of windows shared with DEV or the report 01 eval files, or a DEV sha)",
               training_tokens=dict(toks), training_files=nbins, missing_roots=missing, smoke=bool(a.limit_bins), dev={}, final={})
    for f in dev["files"]:
        out["dev"][f["file"]] = row(str(Path(dev["root"]) / f["file"]))
    # FINAL: also against DEV and the report 01 eval files (sha + hashes); only per-type totals are written
    devh = np.unique(np.concatenate([fps[str(Path(dev["root"]) / f["file"])] for f in dev["files"]] + [np.zeros(0, np.uint64)]))
    devsha = {f["sha256"] for f in dev["files"]}
    try:
        import general2 as G
        evalh = G.eval_fp()
    except Exception as e:  # noqa: BLE001
        print("eval fingerprints unavailable:", e); evalh = np.zeros(0, np.uint64)
    agg = collections.defaultdict(lambda: dict(files=0, dropped=0, dev_overlap_files=0))
    dropped = []
    for f in fin["files"]:
        path = str(Path(fin["root"]) / f["file"])
        r = row(path)
        h = fps[path]
        dv = len(h) and (np.isin(h, devh).mean() > DROP or np.isin(h, evalh).mean() > DROP or f["sha256"] in devsha)
        g = agg[f["type"]]; g["files"] += 1
        if r["drop"] or dv:
            g["dropped"] += 1; dropped.append(f["file"])
        g["dev_overlap_files"] += int(bool(dv))
    out["final"] = dict(by_type=dict(agg), dropped_files=dropped)
    out["seconds"] = round(time.time() - t0)
    name = "leak_smoke.json" if a.limit_bins else "leak.json"
    (RES / name).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k not in ("dev",)}, indent=1)[:3000])
    for k, v in out["dev"].items():
        if v["drop"] or v["rare_share"] > 0.0001:
            print(k, v)


def session_fps(args):
    """[(sid, hashes)] of a batch of sessions (byte ranges) of one candidate file"""
    path, items = args
    import general2 as G
    out = []
    with open(path, "rb") as f:
        for sid, a, b in items:
            f.seek(a)
            out.append((sid, G.text_fps(f.read(b - a).decode("utf-8", "replace"))))
    return out


def final_sessions(a):
    """per-session audit of the FINAL candidates (final_eval_build.py cand): training (uncapped scan as above), DEV files and
    the report 01 eval files; writes FLAGS (per-session drop flags and counts only)"""
    import pickle
    import final_eval_build as F
    t0 = time.time()
    idx = json.loads((F.CAND / "index.json").read_text())
    jobs = []
    for src, rngs in idx["sessions"].items():
        cur, n = [], 0
        for k, (x, y) in enumerate(rngs):
            cur.append(((src, k), x, y)); n += y - x
            if n >= 8 << 20:
                jobs.append((str(F.CAND / f"{src}.txt"), cur)); cur, n = [], 0
        if cur:
            jobs.append((str(F.CAND / f"{src}.txt"), cur))
    fps = {}
    with Pool(a.procs) as p:
        for res in p.imap_unordered(session_fps, jobs, chunksize=1):
            fps.update(res)
    print(f"candidate sessions {len(fps):,} ({time.time() - t0:.0f} s)", flush=True)
    union = np.unique(np.concatenate([v for v in fps.values() if len(v)]))
    np.save(UNION, union)
    SST = STATE.with_name("final_sessions_state.pkl")
    if SST.exists() and getattr(a, "reuse", False):
        ndoc = pickle.loads(SST.read_bytes())
    else:
        bins, missing = training_bins()
        ndoc = collections.Counter()
        with Pool(a.procs) as p:
            for src, f, n, res in p.imap_unordered(scan, sorted(bins, key=lambda x: -Path(x[1]).stat().st_size), chunksize=1):
                for h, c in res:
                    ndoc[h] += c
        SST.write_bytes(pickle.dumps(ndoc))
    print(f"scan done ({time.time() - t0:.0f} s)", flush=True)
    hk = np.array(sorted(ndoc), np.uint64)  # vectorized lookups: sorted keys and their document counts
    hc = np.array([ndoc[x] for x in hk.tolist()], np.int64)

    def member(h, ref):
        if not len(ref):
            return np.zeros(len(h), bool)
        i = np.minimum(np.searchsorted(ref, h), len(ref) - 1)
        return ref[i] == h
    st = pickle.loads(STATE.read_bytes())  # DEV file hashes from the file-level run
    dev = json.loads((RES / "dev_manifest.json").read_text())
    devh = np.unique(np.concatenate([st["fps"][str(Path(dev["root"]) / f["file"])] for f in dev["files"]]))
    import general2 as G
    evalh = np.unique(np.asarray(G.eval_fp(), np.uint64))
    drop = {src: [False] * len(r) for src, r in idx["sessions"].items()}
    cnt = collections.Counter()
    for (src, k), h in fps.items():
        if not len(h):
            continue
        i = np.minimum(np.searchsorted(hk, h), len(hk) - 1)
        m = hk[i] == h
        ash, rs = m.mean(), (m & (hc[i] <= BOILER)).mean()
        dv, ev = member(h, devh).mean(), member(h, evalh).mean()
        why = [w for w, c in (("train_any", ash > DROP_ANY), ("train_rare", rs > DROP), ("dev", dv > DROP), ("eval", ev > DROP)) if c]
        if why:
            drop[src][k] = True
            cnt.update(why)
    per = {src: dict(candidates=len(v), dropped=sum(v)) for src, v in drop.items()}
    FLAGS = F.FLAGS
    FLAGS.write_text(json.dumps(dict(rule=f"per session: drop if > {DROP_ANY:.1%} of its sampled 32-token windows are in any training document "
                                          f"(mixes v2-v6, uncapped), or > {DROP:.1%} in <= {BOILER} training documents, or > {DROP:.1%} "
                                          f"shared with DEV files or the report 01 eval files", reasons=dict(cnt), per_source=per, drop=drop)))
    print(json.dumps(dict(reasons=cnt, per_source=per), indent=1, default=int), flush=True)


if __name__ == "__main__":
    main()
