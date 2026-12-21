"""heldout_code2: a small held-out set of NON-Python source code (2026-12-08), a guard that the code_python data does not
trade other languages for Python. Eval only, never trained on (research/compress/ilogs_research/finetune/heldout_eval.py set heldout_code2).

Source: common-pile/stackv2 shard general2.HELDOUT_SHARDS (763), which no training source reads (not in STACK_SHARDS or
PY_SHARDS). Per language (LANGS), candidate files in seeded order (sha1 of the blob id), each:
  - licence: every detected licence in general2.LICENCES; not generated, not vendored; extension of the language
  - whole files of MIN_B to MAX_B bytes; no Wikimedia path / text, no held-out package path, no benchmark canary
  - repository not in code_permissive or code_python (repo names from their session meta), at most PER_REPO files a repo
  - zero-tolerance overlap (no boilerplate exemption): any sampled 32-token window (eval_overlap.fingerprints) of the file,
    raw or minified, found in any training document of tokens/qwen3_min (catalog.SOURCES, GENERAL, GENERAL2 and the
    tokenizer-only syslog sources a mix may train on, heldout_eval.SYSLOG_TRAIN) or in a report 01 eval / held-out file
    (general2.eval_fp) drops the file
Kept files, in seeded order until 2 x heldout_eval.MAX_BYTES bytes per language (the bytes heldout_eval scores), are
concatenated as "// file: <repo>/<path>" + text into /data20/chandan.singh/data/heldout/code2_<lang>.txt.
Writes data/agent_logs/results/heldout_code2.json (per language: files, repos, licences, bytes, tokens; drop counts; the
blob ids of the kept files). No text is printed.
Run (CPU node): .venv/bin/python data/agent_logs/heldout_code2.py [--procs 96]
"""
import argparse, collections, glob, gzip, hashlib, json, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path = [p for p in sys.path if Path(p or ".").resolve() != HERE]  # the script's own dir: its profile.py shadows the stdlib one torch needs
sys.path.insert(0, str(HERE.parents[1]))
from ilogs_research.finetune import heldout_eval as H  # noqa: E402  (imports torch) before data/agent_logs goes back on sys.path
sys.path.insert(0, str(HERE))
import general2 as G  # noqa: E402
import catalog  # noqa: E402

ROOT = Path("/data20/chandan.singh/data/agent_logs")
OUT = Path("/data20/chandan.singh/data/heldout")
LANGS = {"JavaScript": ("js",), "TypeScript": ("ts",), "Java": ("java",), "C": ("c", "h"), "C++": ("cpp", "cc", "cxx", "hpp", "hh"),
         "Go": ("go",), "Rust": ("rs",)}
MIN_B, MAX_B, PER_REPO, TARGET = 1_000, 60_000, 2, 512_000  # TARGET = 2 x heldout_eval.MAX_BYTES
OVER = 3  # candidates per language: OVER x TARGET bytes (most survive)


def training_repos():
    out = set()
    for src in ("code_permissive", "code_python"):
        for f in sorted((ROOT / "sessions" / src).glob("part-*.parquet")):
            out.update(json.loads(m).get("repo", "") for m in pq.read_table(f, columns=["meta"]).column("meta").to_pylist())
    return out


def candidates(repos):
    from build import WIKI_TEXT, BENCH_CANARY
    f = ROOT / "raw" / "stackv2_cp" / "documents" / f"{G.HELDOUT_SHARDS[0]:05d}_stackv2.jsonl.gz"
    drops, rows = collections.Counter(), {l: [] for l in LANGS}
    for line in gzip.open(f, "rt", encoding="utf-8"):
        try:
            r = json.loads(line)
        except (RecursionError, ValueError):
            continue
        m = r["metadata"]
        lang = m.get("language")
        if lang not in LANGS:
            continue
        text, repo, path, lic = r["text"], m.get("repo_name") or "", m.get("path") or "", m.get("detected_licenses") or []
        why = ("generated" if m.get("is_generated") else "vendored" if m.get("is_vendor") else
               "extension" if (m.get("extension") or "").lower() not in LANGS[lang] else
               "size" if not MIN_B <= len(text.encode("utf-8")) <= MAX_B else
               "licence" if not lic or not set(lic) <= G.LICENCES else
               "wikipedia" if G.WIKI_PATH.search(repo) or G.WIKI_PATH.search(path) or WIKI_TEXT.search(text) or G.WIKI_LINKS.search(text) else
               G.heldout_path(repo, path) or ("canary" if BENCH_CANARY.search(text) else None) or
               ("repo_in_training" if repo in repos else None))
        if why:
            drops[why] += 1; continue
        rows[lang].append((hashlib.sha1(m["blob_id"].encode()).hexdigest(), repo, path, m["blob_id"], ",".join(lic), text))
    out = {}
    for lang, rs in rows.items():  # seeded order, at most PER_REPO files a repo, until OVER x TARGET bytes
        per, got, keep = collections.Counter(), 0, []
        for x in sorted(rs):
            if per[x[1]] >= PER_REPO or got >= OVER * TARGET:
                continue
            per[x[1]] += 1; got += len(x[5].encode("utf-8")); keep.append(x)
        out[lang] = keep
    return out, drops


def inside(h, sorted_fp):
    """Any of the hashes h in the sorted unique array sorted_fp (np.isin re-sorts the big array on every call)."""
    if not len(h) or not len(sorted_fp):
        return False
    i = np.minimum(np.searchsorted(sorted_fp, h), len(sorted_fp) - 1)
    return bool((sorted_fp[i] == h).any())


def _fps(text):
    return G.text_fps(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=96)
    a = ap.parse_args()
    import eval_overlap as EO
    repos = training_repos()
    print(f"training repos (code_permissive + code_python): {len(repos):,}", flush=True)
    cands, drops = candidates(repos)
    flat = [(lang, x) for lang, xs in cands.items() for x in xs]
    print("candidates:", {l: len(x) for l, x in cands.items()}, "drops:", dict(drops), flush=True)
    G.eval_fp()  # build / load the eval cache once before the pool forks
    with Pool(a.procs) as p:
        fps = p.map(_fps, [x[5] for _, x in flat], chunksize=8)
    ev = G.eval_fp()
    allfp = np.unique(np.concatenate(fps))
    efp = str(ROOT / "logs" / ".heldout_code2_fp.npy")
    np.save(efp, allfp)
    srcs = sorted(set(catalog.SOURCES) | set(catalog.GENERAL) | set(catalog.GENERAL2))
    bases = [f[:-len(".docs.npy")] for s in srcs for f in sorted(glob.glob(str(ROOT / "tokens" / "qwen3_min" / s / "part-*.docs.npy")))]
    bases += [f[:-len(".docs.npy")] for s in H.SYSLOG_TRAIN for f in sorted(glob.glob(str(ROOT / "tokens" / "qwen3_min_tokonly" / s / "part-*.docs.npy")))]
    with Pool(a.procs) as p:
        res = p.map(EO.scan, [(b, efp) for b in bases], chunksize=1)
    Path(efp).unlink()
    train = np.unique(np.concatenate([h for _, _, h in res] or [np.zeros(0, np.uint64)]))
    print(f"scanned {len(bases)} training shards of {len(srcs)} + {len(H.SYSLOG_TRAIN)} sources: {len(train)} candidate windows found", flush=True)
    tok = G.tokenizer()
    summary, overlap = {}, collections.Counter()
    for lang in LANGS:
        got, parts, kept = 0, [], []
        for (l, x), fp in zip(flat, fps):
            if l != lang or got >= TARGET:
                continue
            if inside(fp, ev):
                overlap[f"{lang}:eval"] += 1; continue
            if inside(fp, train):
                overlap[f"{lang}:train"] += 1; continue
            _, repo, path, blob, lic, text = x
            part = f"// file: {repo}{'' if path.startswith('/') else '/'}{path}\n{text}{'' if text.endswith(chr(10)) else chr(10)}"
            parts.append(part); got += len(part.encode("utf-8")); kept.append(dict(repo=repo, path=path, blob_id=blob, license=lic))
        body = "".join(parts)
        name = "code2_" + lang.lower().replace("++", "pp").replace("#", "sharp") + ".txt"
        if len(body.encode("utf-8")) < H.MIN_FILE:  # too little of this language in the shard: no file (heldout_eval needs MIN_FILE)
            print(f"{lang}: only {len(kept)} files, {len(body.encode('utf-8')):,} bytes: skipped", flush=True)
            continue
        (OUT / name).write_text(body, encoding="utf-8")
        nb = len(body.encode("utf-8"))
        summary[lang] = dict(file=str(OUT / name), files=len(kept), repos=len({k["repo"] for k in kept}), bytes=nb,
                             tokens=len(tok(body, add_special_tokens=False)["input_ids"]),
                             licences=dict(collections.Counter(k["license"] for k in kept).most_common()), kept=kept)
        print(f"{lang}: {len(kept)} files, {summary[lang]['repos']} repos, {nb:,} bytes, {summary[lang]['tokens']:,} tokens -> {name}", flush=True)
    res = dict(shard=G.HELDOUT_SHARDS[0], rule="any sampled window in training (qwen3_min) or eval files drops a file", drops=dict(drops),
               overlap_dropped=dict(overlap), training_shards=len(bases), training_sources=srcs + list(H.SYSLOG_TRAIN),
               total=dict(files=sum(v["files"] for v in summary.values()), bytes=sum(v["bytes"] for v in summary.values()),
                          tokens=sum(v["tokens"] for v in summary.values())), languages=summary)
    (HERE / "results" / "heldout_code2.json").write_text(json.dumps(res, indent=1) + "\n")
    print("total", res["total"], "overlap dropped", dict(overlap), flush=True)


if __name__ == "__main__":
    main()
