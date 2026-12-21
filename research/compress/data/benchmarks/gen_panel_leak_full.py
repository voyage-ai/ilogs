"""Uncapped leak audit of the generalization panel (DEV data) (2026-12-13, il02-gen; asked by ilogs-main after the Fable critique,
data/benchmarks/results/fable_overfit_critique.md). CPU only. Counts and hashes only (no text).

Method = gen_panel_leak.py / data/loghub/overlap_check.py: 32-token window hashes sampled 1/16 (eval_overlap.fingerprints) of
exactly the texts the panel scores (rebuilt from manifest.json and checked against its sha256), per domain and source,
matched against the training documents (split 0, not secret) of EVERY source any lp03_ft run read (union of the runs'
args.json sources + tokonly_sources: mixes v2-v6 and earlier), in full: tokens/qwen3_min/<source>, else
tokens/qwen3_min_tokonly/<source> (minified text tokens, as the strict filters scan). The token files are scanned in
contiguous blocks; a window counts only when it lies inside one training document (windows across a document end and in
split-1 / secret documents are dropped), and each hash is counted once per document.

  fps                          panel hashes per (domain, source) -> FP_DIR/panel_fps.npz (+ union)
  scan --part i --nparts N     one worker: its share of (source, shard) units -> FP_DIR/part_<i>.npz (source, hash, docs)
  time --source S [--shards K] throughput probe on K shards of one source (no output file)
  reduce                       -> results/gen_panel/leak_audit_full.json: per domain the overlap share (matched / sampled
                               windows), rare share (hash in <= 20 documents of a source), top 5 sources with counts and
                               whether each is in mix v6; also per source of each domain
Run: slurm_scripts/il02_gen_leak.sbatch (P4, no GPU, one node at most per job)
"""
import argparse, collections, glob, hashlib, json, os, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data/benchmarks")); sys.path.append(str(ROOT / "data/agent_logs"))
OUT = ROOT / "data/benchmarks/results/gen_panel"
FP_DIR = Path("/data20/chandan.singh/results/gen_panel/leak_full")
TOK = Path("/data20/chandan.singh/data/agent_logs/tokens")
RUNS = Path("/data20/chandan.singh/runs/lp03_ft")
V6_RUNS = ["v6_13l", "v6_12l"]
BLOCK, N, BOILER = 1 << 24, 32, 20


def sources():
    """{source: (root, in_v6)} of every source an lp03_ft run read."""
    U, v6 = set(), set()
    for f in RUNS.glob("*/args.json"):
        a = json.loads(f.read_text())
        s = set(a.get("sources") or []) | set(a.get("tokonly_sources") or [])
        U |= s
        if f.parent.name in V6_RUNS:
            v6 |= s
    out = {}
    for s in sorted(U):
        r = next((r for r in ("qwen3_min", "qwen3_min_tokonly") if (TOK / r / s).is_dir()), None)
        if r:
            out[s] = (r, s in v6)
    return out, sorted(U - set(out))


def panel_texts():
    """{(domain, source): [text]} rebuilt from manifest.json, each text's sha256 checked."""
    from ilogs_research.finetune import heldout_eval as H
    import gen_panel as GP
    man = json.loads((OUT / "manifest.json").read_text())
    out = {}
    for dom, srcs in man["domains"].items():
        for src, m in srcs.items():
            its = m["items"]
            if "shard" in its[0] or ("file" in its[0] and "sha1" in its[0]):  # frozen heldout docs / sampled session docs
                name = {"fineweb_val": "fineweb_edu", "multiling": "multiling_fw2b"}.get(dom, src)
                docs = [dict(source=Path(it["file"]).name if "file" in it else name, **{k: it[k] for k in ("file", "shard", "row", "sha1", "max_bytes") if k in it}) for it in its]
                texts = [t for _, t in H.read_docs(docs)]
            elif dom == "ra_blind":
                texts, used = [], 0
                for it in its:
                    t = H.file_text(it["file"], GP.RA_CAP - used)[0]; used += len(t.encode()); texts.append(t)
            else:
                cap = GP.LOGHUB_CAP if dom == "loghub" else GP.ENWIK_CAP
                texts = [H.file_text(it["file"], cap)[0] for it in its]
            got = [hashlib.sha256(t.encode("utf-8")).hexdigest() for t in texts]
            assert got == [it["text_sha256"] for it in its], (dom, src)
            out[(dom, src)] = texts
    return out


def _fps(args):
    import general2 as G
    k, texts = args
    return k, np.unique(np.concatenate([G.token_fps(t) for t in texts]))


def cmd_fps(a):
    FP_DIR.mkdir(parents=True, exist_ok=True)
    pt = panel_texts()
    with Pool(a.procs) as p:
        res = dict(p.map(_fps, list(pt.items())))
    keys = sorted(res)
    np.savez(FP_DIR / "panel_fps.npz", keys=np.array([f"{d}/{s}" for d, s in keys]), **{f"h{i}": res[k] for i, k in enumerate(keys)})
    u = np.unique(np.concatenate(list(res.values())))
    np.save(FP_DIR / "union.npy", u)
    print(f"panel hashes {len(u):,} over {len(keys)} sources", flush=True)


def units():
    S, _ = sources()
    out = []
    for s, (r, _) in S.items():
        for f in sorted(glob.glob(str(TOK / r / s / "part-*.docs.npy"))):
            out.append((s, f[:-len(".docs.npy")], os.path.getsize(f[:-len(".docs.npy")] + ".bin")))
    return out


_U = None


def scan_unit(u):
    """(source, hashes, docs) of the panel hashes found in training documents of one token shard."""
    import eval_overlap as E
    global _U
    if _U is None:
        _U = np.load(FP_DIR / "union.npy")
    s, base, _ = u
    d = np.load(base + ".docs.npy")
    t = np.memmap(base + ".bin", dtype=np.uint32, mode="r")
    off, nt = d["offset"].astype(np.int64), d["ntok"].astype(np.int64)
    order = np.argsort(off); off, nt = off[order], nt[order]
    ok = ((d["split"] == 0) & ~d["secret"])[order]
    end = off + nt
    hh, dd = [], []
    ntok = int(nt[ok].sum())
    lo, hi_all = int(off.min()) if len(off) else 0, int(end.max()) if len(off) else 0
    for a0 in range(lo, hi_all, BLOCK):
        b0 = min(hi_all, a0 + BLOCK + N - 1)
        pos, h = E.fingerprints(np.asarray(t[a0:b0]))
        if not len(h):
            continue
        i = np.minimum(np.searchsorted(_U, h), len(_U) - 1)
        m = _U[i] == h
        if not m.any():
            continue
        p = pos[m] + a0; h = h[m]
        keep = p < a0 + BLOCK  # each window start belongs to one block
        p, h = p[keep], h[keep]
        di = np.searchsorted(off, p, side="right") - 1
        good = (di >= 0) & (p + N <= end[np.maximum(di, 0)]) & ok[np.maximum(di, 0)]
        hh.append(h[good]); dd.append(order[di[good]])
    if hh:
        pr = np.unique(np.stack([np.concatenate(hh), np.concatenate(dd).astype(np.uint64)], 1), axis=0)
    else:
        pr = np.zeros((0, 2), np.uint64)
    return s, pr[:, 0], ntok


def cmd_scan(a):
    U = units()
    U.sort(key=lambda x: -x[2])
    mine = [u for k, u in enumerate(U) if k % a.nparts == a.part]  # size-sorted round robin
    t0 = time.time()
    found = collections.defaultdict(list); ntok = collections.Counter()
    with Pool(a.procs) as p:
        for k, (s, h, n) in enumerate(p.imap_unordered(scan_unit, mine, chunksize=1)):
            found[s].append(h); ntok[s] += n
            if k % 200 == 0:
                print(f"{k}/{len(mine)} units {sum(ntok.values()) / 1e9:.1f}B tokens {time.time() - t0:.0f} s", flush=True)
    src, hs, cnt = [], [], []
    for s, v in found.items():
        x, c = np.unique(np.concatenate(v), return_counts=True)  # docs per hash in this part
        src += [s] * len(x); hs.append(x); cnt.append(c)
    np.savez(FP_DIR / f"part_{a.part}.npz", src=np.array(src), h=np.concatenate(hs) if hs else np.zeros(0, np.uint64),
             c=np.concatenate(cnt) if cnt else np.zeros(0, np.int64), ntok_src=np.array(list(ntok)), ntok=np.array(list(ntok.values())))
    print(f"part {a.part}: {len(mine)} units, {sum(ntok.values()) / 1e9:.2f}B tokens, {time.time() - t0:.0f} s", flush=True)


def cmd_time(a):
    U = [u for u in units() if u[0] == a.source][:a.shards]
    t0 = time.time()
    with Pool(a.procs) as p:
        r = p.map(scan_unit, U, chunksize=1)
    n = sum(x[2] for x in r); dt = time.time() - t0
    print(f"{a.source}: {len(U)} shards, {n / 1e9:.2f}B training tokens, {sum(os.path.getsize(u[1] + '.bin') for u in U) / 1e9:.1f} GB, "
          f"{dt:.0f} s with {a.procs} procs = {n / dt / 1e6:.1f}M tok/s", flush=True)


def cmd_reduce(a):
    S, missing = sources()
    z = np.load(FP_DIR / "panel_fps.npz")
    panel = {k: z[f"h{i}"] for i, k in enumerate(z["keys"])}
    docs = collections.defaultdict(collections.Counter); ntok = collections.Counter()
    for f in sorted(FP_DIR.glob("part_*.npz")):
        p = np.load(f)
        for s, h, c in zip(p["src"], p["h"], p["c"]):
            docs[str(s)][int(h)] += int(c)
        for s, n in zip(p["ntok_src"], p["ntok"]):
            ntok[str(s)] += int(n)
    out = dict(rule="32-token window hashes sampled 1/16 (eval_overlap.fingerprints) of the panel's scored texts vs every training "
               f"document (split 0, not secret) of every lp03_ft source, uncapped; rare = hash in <= {BOILER} documents of a source; "
               "share = panel windows matched / panel windows sampled", label="DEV data (the panel picks checkpoints)",
               sources_scanned=len(S), sources_without_tokens=missing, tokens_scanned=sum(ntok.values()),
               tokens_per_source={s: ntok[s] for s in sorted(ntok)}, domains={})
    byd = collections.defaultdict(dict)
    for k, h in panel.items():
        d, s = k.split("/", 1); byd[d][s] = h
    for d, srcs in byd.items():
        allh = np.unique(np.concatenate(list(srcs.values())))
        hs = set(allh.tolist())
        per, anyh, rare = {}, set(), set()
        seen_all = hs & set().union(*[set(c) for c in docs.values()]) if docs else set()
        for s, c in docs.items():
            m = hs & set(c)
            if m:
                r = {x for x in m if c[x] <= BOILER}
                per[s] = dict(matched=len(m), rare=len(r), in_v6=S[s][1]); anyh |= m; rare |= r
        top = sorted(per.items(), key=lambda kv: -kv[1]["matched"])[:5]
        psrc = {}
        for ps, h in srcs.items():
            hset = set(h.tolist())
            mm = len(hset & seen_all)
            psrc[ps] = dict(sampled=len(hset), matched=mm, share=round(mm / max(1, len(hset)), 6))
        out["domains"][d] = dict(sampled=len(hs), matched=len(anyh), share=round(len(anyh) / len(hs), 6), rare_matched=len(rare),
                                 rare_share=round(len(rare) / len(hs), 6), top5=[dict(source=s, **v) for s, v in top], per_panel_source=psrc)
        print(f"{d:12s} sampled {len(hs):7d} matched {len(anyh):6d} share {100 * len(anyh) / len(hs):6.3f}% rare {100 * len(rare) / len(hs):6.3f}%  top: "
              + ", ".join(f"{s}={v['matched']}{'' if v['in_v6'] else ' (not v6)'}" for s, v in top), flush=True)
    (OUT / "leak_audit_full.json").write_text(json.dumps(out, indent=1) + "\n")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("fps"); p.add_argument("--procs", type=int, default=32)
    p = sub.add_parser("scan"); p.add_argument("--part", type=int, required=True); p.add_argument("--nparts", type=int, required=True)
    p.add_argument("--procs", type=int, default=os.cpu_count())
    p = sub.add_parser("time"); p.add_argument("--source", required=True); p.add_argument("--shards", type=int, default=8)
    p.add_argument("--procs", type=int, default=8)
    sub.add_parser("reduce")
    a = ap.parse_args()
    dict(fps=cmd_fps, scan=cmd_scan, time=cmd_time, reduce=cmd_reduce)[a.cmd](a)


if __name__ == "__main__":
    main()
