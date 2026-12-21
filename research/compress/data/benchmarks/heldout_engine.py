"""Held-out raw input sets for engine timing (layers_time.py, gb_archive_bench.py; 2026-12-09, asked by ilogs-main).

Until now the engine benchmarks read AgentTrove / SWE-smith / CLP sessions (gb_header_probe.SETS). This builds two sets of raw
input files from whole sources that no training mix has used:
  agent   heldout_eval.AGENT  (tokenizer-only agent sources, never trained on)
  syslog  heldout_eval.SYSLOG (held-out system / security log sources; none derived from Loghub)
Checks that every source is outside catalog.SOURCES, the training lists (SYSLOG_TRAIN_V3, AGENT_TRAIN) and the --sources of every
run under /data20/chandan.singh/runs (args.json). Documents of the frozen heldout_eval sample are skipped (sets stay disjoint).
Sampling (seeded, per source): non-secret documents with at least 2,000 tokens, in seeded order; each document's stored text is cut
at CAP bytes (at a line end). Strict overlap test, on the Qwen3 tokens of the minified cut text (as tokens/qwen3_min holds them):
32-token windows sampled 1/16 (eval_overlap.fingerprints), against every token shard of every source any run trained on
(tokens/qwen3_min and qwen3_min_tokonly; the zip / p1 roots hold the same documents). A document is dropped when its sha1 is a
training document's, or when it shares any window with a report 01 eval file, or any rare training window (one found in at most
BOILER = 20 training sessions; more = boilerplate such as system prompts). Zero tolerance; the 1% rule of heldout_eval is reported
for comparison. Kept documents are taken in sampling order, the byte budget water-filled over the sources.
Output: OUT/<set>/<nnnn>_<source>.txt (stored text, UTF-8, as gb_header_probe.docs reads sessions: it minifies on read) and
OUT/manifest.json (per file: source, shard, row, doc sha1 (int64 of the minified full text, as docs.npy), bytes, sha256, windows,
rare training windows); a copy of the manifest goes to data/benchmarks/results/heldout_engine.json. No text is printed.
Run (CPU, one node): .venv/bin/python data/benchmarks/heldout_engine.py [--mb 32] [--procs 96]
"""
import argparse, glob, hashlib, json, os, sys, time, zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ilogs_research.finetune import heldout_eval as H  # noqa: E402  (before data/agent_logs goes on sys.path: its profile.py)
from ilogs_research.finetune import data as D, prepare as P  # noqa: E402
sys.path.insert(0, str(ROOT / "data" / "agent_logs"))
import catalog, eval_overlap as EO  # noqa: E402
from minify import minify  # noqa: E402

OUT = Path("/data20/chandan.singh/data/heldout_engine")
CAP, MIN_TOK, BOILER, SEED = 512 << 10, 2000, 20, 11
SETS = {"agent": H.AGENT, "syslog": H.SYSLOG}


def trained_sources():
    used = set(catalog.SOURCES) | set(H.SYSLOG_TRAIN_V3) | set(H.AGENT_TRAIN)
    for f in glob.glob("/data20/chandan.singh/runs/*/*/args.json"):
        try:
            used |= set(json.loads(Path(f).read_text()).get("sources") or [])
        except (OSError, ValueError):
            pass
    return used


def train_bases(used):
    out = []
    for s in sorted(used):
        for r in (D.TOK_ROOT, D.TOKONLY_ROOT):
            out += [str(r / s / n) for n, _ in H.shards(r, s)]
    return out


def cut_raw(text):
    b = text.encode("utf-8")
    if len(b) <= CAP:
        return b
    b = b[:CAP]
    k = b.rfind(b"\n")
    return b[:k + 1] if k > 0 else b


def candidates(src, per, frozen):
    """(shard, row, sha1) in seeded order until 4 x per capped bytes."""
    rng = np.random.default_rng([SEED, zlib.crc32(src.encode())])
    rows = [(n, int(d["row"][i]), int(d["sha1"][i]), int(d["nbytes_raw"][i])) for n, d in H.shards(D.TOKONLY_ROOT, src)
            for i in np.nonzero(~d["secret"] & (d["ntok"] >= MIN_TOK))[0]]
    out, got = [], 0
    for k in rng.permutation(len(rows)):
        if got >= 4 * per:
            break
        n, row, sha, nb = rows[k]
        if (src, n, row) in frozen:
            continue
        out.append((n, row, sha)); got += min(nb, CAP)
    return out


def read_rows(src, cands):
    import pyarrow.parquet as pq
    texts = {}
    by = {}
    for n, row, _ in cands:
        by.setdefault(n, []).append(row)
    for n, rows in by.items():
        f = pq.ParquetFile(D.SESS_ROOT / src / (n + ".parquet"))
        st = np.cumsum([0] + [f.metadata.row_group(g).num_rows for g in range(f.metadata.num_row_groups)])
        for g in sorted({int(np.searchsorted(st, r, side="right")) - 1 for r in rows}):
            col = f.read_row_group(g, columns=["text"]).column("text")
            for r in rows:
                if st[g] <= r < st[g + 1]:
                    texts[(n, r)] = cut_raw(col[r - int(st[g])].as_py())
    return [texts[(n, r)] for n, r, _ in cands]


def fp_of(raw):
    tok = P.tokenizer(sorted(glob.glob(P.MODEL + "/*/"))[0])
    text = minify(raw.decode("utf-8", "replace"))[0]
    ids = np.concatenate([np.asarray(tok(x, add_special_tokens=False)["input_ids"], np.uint32) for x in P.pieces(text)] or [np.zeros(0, np.uint32)])
    return np.unique(EO.fingerprints(ids)[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mb", type=float, default=32); ap.add_argument("--procs", type=int, default=96)
    a = ap.parse_args()
    t0 = time.time()
    budget = int(a.mb * (1 << 20))
    used = trained_sources()
    for s in SETS["agent"] + SETS["syslog"]:
        assert s in catalog.TOKENIZER_ONLY and s not in used, s
    hs = json.loads((ROOT / "data/agent_logs/results/heldout_sets.json").read_text())["sets"]
    frozen = {(d["source"], d.get("shard"), d.get("row")) for v in hs.values() for d in v["docs"]}
    cand = []  # (set, source, shard, row, sha1, raw bytes)
    for name, srcs in SETS.items():
        srcs = [s for s in srcs if H.shards(D.TOKONLY_ROOT, s)]
        for s in srcs:
            c = candidates(s, budget // len(srcs), frozen)
            cand += [(name, s, n, r, sha, raw) for (n, r, sha), raw in zip(c, read_rows(s, c))]
    print(f"candidates {len(cand)}, {sum(len(x[5]) for x in cand) / 2**20:.0f} MiB, {time.time() - t0:.0f} s", flush=True)
    with Pool(a.procs) as p:
        fps = p.map(fp_of, [x[5] for x in cand], chunksize=4)
    OUT.mkdir(parents=True, exist_ok=True)
    allf = np.unique(np.concatenate(fps))
    bases = train_bases(used)
    key = hashlib.sha1(allf.tobytes() + json.dumps(bases).encode()).hexdigest()[:16]
    cache = OUT / f".scan_{key}.npz"  # the training scan of these candidates (38 min on 96 CPUs), reused by a rerun
    if cache.exists():
        z = np.load(cache); rare, allw, in_train = z["rare"], z["allw"], z["in_train"]
    else:
        efp = str(OUT / f".fp_{os.getpid()}.npy")
        np.save(efp, allf)
        print(f"fingerprints done {time.time() - t0:.0f} s; scanning {len(bases)} training shards", flush=True)
        seen = {}
        with Pool(a.procs) as p:
            for base, d, h in p.imap_unordered(EO.scan, [(b, efp) for b in bases], chunksize=1):
                for di, hi in set(zip(d.tolist(), h.tolist())):
                    v = seen.setdefault(hi, set())
                    if len(v) <= BOILER:  # past BOILER sessions a window is boilerplate; stop counting (memory)
                        v.add((base, di))
        Path(efp).unlink()
        rare = np.array([h for h, v in seen.items() if len(v) <= BOILER], np.uint64)
        allw = np.array(list(seen), np.uint64)
        cs = np.array([x[4] for x in cand], np.int64)
        in_train = np.zeros(len(cs), bool)
        for b in bases:  # candidate sha1s among the training documents', one shard at a time
            in_train |= np.isin(cs, np.load(b + ".docs.npy")["sha1"])
        np.savez(cache, rare=rare, allw=allw, in_train=in_train)
    ev = H.eval_fp(a.procs)
    print(f"scan done {time.time() - t0:.0f} s", flush=True)
    rows = []
    for (name, s, n, r, sha, raw), f, it in zip(cand, fps, in_train):
        x = dict(set=name, source=s, shard=n, row=r, sha1=sha, bytes=len(raw), windows=len(f),
                 train_windows=int(np.isin(f, rare).sum()), boiler_windows=int(np.isin(f, allw).sum()) - int(np.isin(f, rare).sum()),
                 eval_windows=int(np.isin(f, ev).sum()), sha1_in_training=bool(it))
        x["dropped"] = ("sha1" if x["sha1_in_training"] else "eval_window" if x["eval_windows"] else
                        "train_window" if x["train_windows"] else None)
        x["dropped_1pct_rule"] = H.verdict(x)
        rows.append(x)
    man = dict(built=H.now(), params=dict(cap_bytes=CAP, min_tokens=MIN_TOK, boilerplate_sessions=BOILER, seed=SEED, mb=a.mb,
                                          rule="zero tolerance: training sha1, any report 01 eval window, any rare training window"),
               training_sources=sorted(used), training_shards=len(bases), sets={}, training_windows_matched=len(allw), rare_windows_matched=len(rare))
    for k, (name, srcs) in enumerate(SETS.items()):
        d = OUT / name
        if d.exists():
            for f in d.glob("*.txt"):
                f.unlink()
        d.mkdir(parents=True, exist_ok=True)
        ok = {s: [(i, x) for i, x in enumerate(rows) if x["set"] == name and x["source"] == s and not x["dropped"]] for s in srcs}
        avail = {s: sum(x["bytes"] for _, x in v) for s, v in ok.items()}
        left, give = budget, {}
        for j, s in enumerate(sorted(avail, key=avail.get)):  # water-fill: small sources whole, the rest evenly
            give[s] = min(avail[s], left // (len(avail) - j)); left -= give[s]
        files = []
        for s in srcs:
            got = 0
            for i, x in ok[s]:
                if got >= give[s]:
                    break
                raw = cand[i][5]
                fn = d / f"{len(files):04d}_{s}.txt"
                fn.write_bytes(raw); got += len(raw)
                files.append(dict(file=fn.name, source=s, shard=x["shard"], row=x["row"], sha1=x["sha1"], bytes=len(raw),
                                  sha256=hashlib.sha256(raw).hexdigest(), windows=x["windows"], rare_train_windows=x["train_windows"]))
        sc = [x for x in rows if x["set"] == name]
        man["sets"][name] = dict(
            dir=str(d), files=len(files), bytes=sum(f["bytes"] for f in files), sources=sorted({f["source"] for f in files}),
            per_source={s: dict(files=sum(f["source"] == s for f in files), bytes=sum(f["bytes"] for f in files if f["source"] == s)) for s in srcs},
            scan=dict(candidates=len(sc), dropped={r: sum(x["dropped"] == r for x in sc) for r in ("sha1", "eval_window", "train_window")},
                      dropped_1pct_rule=sum(bool(x["dropped_1pct_rule"]) for x in sc),
                      kept_files_rare_windows=sum(f["rare_train_windows"] for f in files),
                      kept_files_boilerplate_windows=sum(x["boiler_windows"] for x in sc if not x["dropped"])),
            manifest=files)
        print(json.dumps({k: v for k, v in man["sets"][name].items() if k != "manifest"}), flush=True)
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    (ROOT / "data/benchmarks/results/heldout_engine.json").write_text(json.dumps(man, indent=1) + "\n")
    print(f"done {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
