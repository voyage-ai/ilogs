"""Tokenize the agent-log corpus as the coder sees it (report 02 Sec. 7, ilogs-lm-0.03): the LM input of ilogs-gpu-v6/v7
is not the minified text but its hoisted form with long repeats removed (ilogs/engine/vllm_coder.py compress_many).

  sessions/<source>/part-*.parquet -> tokens/qwen3_zip/<source>/part-NNNNN.{bin,docs.npy}     (same layout as prepare.py)
Per document: minify (data/agent_logs/minify.py, as prepare.py) -> hoist(text, 64) (ilogs/archive/hoist.py) -> tokenize ->
dedup (ilogs/archive/dedup.py) on the whole document; .bin holds the RESIDUAL tokens (what the LM codes), and the copies are only
counted (n_copies, copy_bytes = len(encode_copies_cols)). As in the coder, a document keeps all its tokens when dedup
would remove less than 5% of them.
  sha1, split, nbytes are those of the minified text BEFORE hoist (identical to tokens/qwen3_min: same train/val split,
  same cross-source dedupe, same eval_overlap.json exclusions, same byte denominator).
  Dedup setting per document, from bytes 12:16 of the text's sha1 (so thresholds, a zip parameter, are not baked into
  the weights): 50% S=8192 M=48/192 (ilogs-gpu-v6/v7), 20% S=16384 M=48/192, 15% S=8192 M=96/384, 15% no dedup
  (--settings long, root tokens/qwen3_zip32: 35% S=8192, 20% S=16384, 25% S=32768, all M=48/192; 10% S=16384 M=96/384; 10% none).
  Validation documents (split 1) always get the v6 setting, so validation bits per byte are those of one fixed coder.
Selection: only catalog.SOURCES (no TOKENIZER_ONLY, no GENERAL: FineWeb-Edu is not JSON lines and has no long repeats, so
  data.Corpus reads its tokens/qwen3_min shards unchanged). Per source, shards in seeded order and their training documents
  in seeded order until --budget tokens (minified, before dedup; 600M = 4x the 150M training cap) are taken, plus every
  validation document of the source (all shards; --val-budget limits them). Secret-flagged documents are skipped.
Run: .venv/bin/python -m ilogs_research.finetune.prepare_zip [--sources a b] [--procs 64] [--budget 600000000] [--out-name qwen3_zip]
"""
import argparse, glob, hashlib, json, os, sys, time, zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from ilogs_research.finetune import prepare as P
from ilogs_research.finetune.data import ZDOC
from ilogs.archive import dedup as dedup_mod
from ilogs.archive import hoist as hoist_mod

ROOT = P.ROOT
HOIST_T = 64
DEDUP_MIN = 0.05  # VllmCoder dedup_min
V6 = (8192, 48, 192)
SETTINGS = [(50, V6), (70, (16384, 48, 192)), (85, (8192, 96, 384)), (100, (8192, 0, 0))]  # cumulative %, (S, m_far, m_near)
# --settings long (tokens/qwen3_zip32, 2026-12-07): a model fine-tuned on units of at most 8,192 tokens loses Qwen3's long
# context (ilogs-main ctx_probe: 5.0-7.5 bits per token at positions 16-32K against 1.4-2.9 for the base), and the coder
# moves to longer segments. 25% of documents get S = 32,768 and 30% S = 16,384, so about 12% of training tokens sit at
# positions past 16,384 and about 30% past 8,192, at about 1.4x the attention-inclusive cost per token of the default table.
SETTINGS_LONG = [(35, V6), (55, (16384, 48, 192)), (80, (32768, 48, 192)), (90, (16384, 96, 384)), (100, (8192, 0, 0))]
TABLES = {"v1": SETTINGS, "long": SETTINGS_LONG}


def setting(digest, split, table="v1"):
    """(S, m_far, m_near) of a document; m_far = 0: no dedup."""
    if split == 1:
        return V6
    v = int.from_bytes(digest[12:16], "little") % 100
    return next(s for c, s in TABLES[table] if v < c)


def zip_tokens(tok, text, S, m_far, m_near, hoist_t=HOIST_T):
    """Hoisted, dedup'd token stream of an already minified text, as VllmCoder.compress_many builds it.
    Returns (residual uint32 tokens, tokens before dedup, hoisted?, copies, copy blob bytes)."""
    h, ok = hoist_mod.hoist(text, hoist_t) if hoist_t else (text, False)
    ids = np.concatenate([np.asarray(tok(p, add_special_tokens=False)["input_ids"], dtype=np.int32) for p in P.pieces(h)] or
                         [np.zeros(0, np.int32)])
    n = len(ids)
    if not m_far or n == 0:
        return ids.astype(np.uint32), n, ok, 0, 0
    res, copies = dedup_mod.dedup(ids, S, m_far, m_near)
    if len(res) > (1 - DEDUP_MIN) * n:  # the coder keeps every token (no copies)
        return ids.astype(np.uint32), n, ok, 0, 0
    return res.astype(np.uint32), n, ok, len(copies), len(dedup_mod.encode_copies_cols(copies))


import re
_WIKI = re.compile(r"From Wikipedia, the free encyclopedia|(uses|contains) material from the Wikipedia article|Retrieved from \"?https?://\w+\.wikipedia\.org|"
                   r"content from Wikipedia|from the Wikipedia article|Wikipedia contributors", re.I)  # data/agent_logs/audit_wikipedia.py MARKERS
_WLINK = re.compile(r"\bwikipedia\.org/wiki/", re.I)
_CANARY = re.compile(r"BENCHMARK DATA SHOULD NEVER APPEAR|canary GUID|canary string", re.I)


def DROP_TEXT(text):
    """Mix v5 rule for promoted tokenizer-only sources: Wikipedia markers, more than 3 Wikipedia links, or a canary."""
    return bool(_WIKI.search(text) or _CANARY.search(text)) or len(_WLINK.findall(text)) > 3


def work(args):
    src_file, out_base, model, rows, old, table, table_drop = args  # rows: sorted parquet row indices to keep; old: their tokens/qwen3_min records
    tok = P.tokenizer(model)
    f = pq.ParquetFile(src_file)
    md = f.metadata
    starts = np.cumsum([0] + [md.row_group(g).num_rows for g in range(md.num_row_groups)])
    docs = np.zeros(len(rows), ZDOC)
    os.makedirs(os.path.dirname(out_base), exist_ok=True)
    off, i, bad = 0, 0, 0
    want = {int(r): k for k, r in enumerate(rows)}
    with open(out_base + ".bin.part", "wb") as out:
        for g in range(md.num_row_groups):
            rr = [r for r in range(int(starts[g]), int(starts[g + 1])) if r in want]
            if not rr:
                continue
            col = f.read_row_group(g, columns=["text"]).column("text")
            for r in rr:
                text = P.minify(col[r - int(starts[g])].as_py())[0]
                o = old[want[r]]
                h = hashlib.sha1(text.encode("utf-8", "replace")).digest()
                sha = int.from_bytes(h[:8], "little", signed=True)
                bad += sha != int(o["sha1"])
                split = 1 if int.from_bytes(h[8:12], "little") % 1000 < 5 else 0
                S, mf, mn = setting(h, split, table)
                if table_drop and DROP_TEXT(text):  # promoted tokenizer-only source: Wikipedia text or a benchmark canary
                    res, n_full, hoisted, ncp, cpb = np.zeros(0, np.uint32), 0, False, 0, 0  # ntok 0: data.Corpus drops it
                else:
                    res, n_full, hoisted, ncp, cpb = zip_tokens(tok, text, S, mf, mn)
                res.tofile(out)
                d = docs[i]
                d["offset"], d["ntok"], d["nbytes"], d["sha1"], d["secret"], d["split"], d["row"] = off, len(res), len(text.encode("utf-8")), sha, bool(o["secret"]), split, r
                d["nbytes_raw"], d["agentic"] = o["nbytes_raw"], o["agentic"]
                d["ntok_full"], d["ntok_min"], d["hoisted"], d["n_copies"], d["copy_bytes"], d["seg"], d["m_far"], d["m_near"] = n_full, o["ntok"], hoisted, ncp, cpb, S, mf, mn
                off += len(res); i += 1
    assert i == len(rows), (src_file, i, len(rows))
    os.replace(out_base + ".bin.part", out_base + ".bin")
    np.save(out_base + ".docs.tmp.npy", docs)
    os.replace(out_base + ".docs.tmp.npy", out_base + ".docs.npy")
    return out_base, docs, bad


def choose(source, budget, val_budget, seed=0, min_root=None, exclude=()):
    """[(session shard, rows, old records)] of a source: shards in seeded order, training documents in seeded order until
    `budget` minified tokens, plus the validation documents of every shard (val_budget > 0: until that many tokens)."""
    rng = np.random.default_rng([seed, zlib.crc32(source.encode())])
    files = sorted(glob.glob(str((min_root or ROOT / "tokens" / "qwen3_min") / source / "part-*.docs.npy")))
    exclude = np.asarray(sorted(exclude), np.int64)
    out, left, vleft = [], budget, val_budget
    for k in rng.permutation(len(files)):
        name = Path(files[k]).name[: -len(".docs.npy")]
        sess = ROOT / "sessions" / source / (name + ".parquet")
        if not sess.exists():
            continue  # stale token shard of a rebuilt source
        d = np.load(files[k])
        ok = ~d["secret"] & (d["ntok"] > 0)
        tr = np.nonzero(ok & (d["split"] == 0))[0][:0]
        if left > 0:
            tr = np.nonzero(ok & (d["split"] == 0))[0]; tr = tr[rng.permutation(len(tr))]
            tr = tr[: int(np.searchsorted(np.cumsum(d["ntok"][tr]), left)) + 1]; left -= int(d["ntok"][tr].sum())
        va = np.nonzero(ok & (d["split"] == 1))[0]  # validation documents come from every shard
        if val_budget:
            va = va[: int(np.searchsorted(np.cumsum(d["ntok"][va]), vleft)) + 1] if vleft > 0 else va[:0]
            vleft -= int(d["ntok"][va].sum())
        keep = np.sort(np.concatenate([tr, va]))
        if len(exclude):  # agent_train_xfilter.py drops (applied after the choice, so the scanned and built sets agree)
            keep = keep[~np.isin(d["sha1"][keep], exclude)]
        if len(keep):
            out.append((str(sess), d["row"][keep].astype(np.int64), d[keep]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="*")
    ap.add_argument("--procs", type=int, default=64)
    ap.add_argument("--model", default=None)
    ap.add_argument("--budget", type=int, default=600_000_000, help="training tokens per source before dedup (minified)")
    ap.add_argument("--val-budget", type=int, default=0, help="validation tokens per source; 0 = every validation document, "
                    "so train.py's validation selection is the one it makes on tokens/qwen3_min")
    ap.add_argument("--out-name", default="qwen3_zip", help="token root under tokens/ (smoke tests: another name)")
    ap.add_argument("--force", action="store_true", help="redo shards that already have output")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--settings", default="v1", choices=list(TABLES), help="dedup / segment table per document; long: tokens/qwen3_zip32 "
                    "(pass --out-name qwen3_zip32)")
    ap.add_argument("--tokonly-train", action="store_true", help="mix v5: build catalog.TRAIN_V5 (= heldout_eval.AGENT_TRAIN_V5) sources (tokenizer-only, "
                    "promoted) from tokens/qwen3_min_tokonly, with DROP_TEXT and --exclude")
    ap.add_argument("--train-set", default="v5", choices=["v5", "v6"], help="--tokonly-train: catalog.TRAIN_V5 (mix v5) or TRAIN_V6 (mix v6)")
    ap.add_argument("--exclude", default=None, help="JSON {source: [sha1, ...]} of documents to leave out (agent_train_xfilter.py)")
    ap.add_argument("--summary-only", action="store_true", help="only rewrite prepare_zip.json from the shards on disk")
    a = ap.parse_args()
    sys.path.insert(0, str(P.REPO / "data" / "agent_logs"))
    import catalog
    model = a.model or sorted(glob.glob(P.MODEL + "/*/"))[0]
    sources = a.sources or sorted(s for s in catalog.SOURCES if (ROOT / "tokens" / "qwen3_min" / s).is_dir())
    promoted = set()
    if a.tokonly_train:
        tset = catalog.TRAIN_V6 if a.train_set == "v6" else catalog.TRAIN_V5  # = heldout_eval.AGENT_TRAIN_V5 / _V6 (not imported here: torch)
        promoted = set(tset)
        sources = a.sources or list(tset)
    skip = [s for s in sources if s not in promoted and (s in catalog.TOKENIZER_ONLY or s in catalog.GENERAL or s not in catalog.SOURCES)]
    if skip:
        raise SystemExit(f"not agent training sources: {skip}")
    excl = json.loads(Path(a.exclude).read_text()) if a.exclude else {}
    if promoted and not excl:
        raise SystemExit("--tokonly-train needs --exclude (agent_train_xfilter.py output)")
    jobs = []
    for s in sources:
        mr = ROOT / "tokens" / "qwen3_min_tokonly" if s in promoted else None
        for sess, rows, old in choose(s, a.budget, a.val_budget, a.seed, min_root=mr, exclude=excl.get(s, ())):
            base = str(ROOT / "tokens" / a.out_name / s / Path(sess).stem)
            if a.force or not os.path.exists(base + ".docs.npy"):
                jobs.append((sess, base, model, rows, old, a.settings, s in promoted))
    print(f"{len(sources)} sources, {len(jobs)} shards to do, {sum(len(j[3]) for j in jobs):,} documents, "
          f"{sum(int(j[4]['ntok'].sum()) for j in jobs) / 1e9:.2f}B minified tokens", flush=True)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    t0, bad = time.time(), 0
    if jobs and not a.summary_only:
        with ProcessPoolExecutor(min(a.procs, len(jobs)), max_tasks_per_child=1) as ex:
            futs = [ex.submit(work, j) for j in sorted(jobs, key=lambda j: -int(j[4]["ntok"].sum()))]  # largest first
            for fu in as_completed(futs):
                bad += fu.result()[2]
        print(f"sha1 mismatches against tokens/qwen3_min: {bad}; {time.time() - t0:.0f} s", flush=True)
    res = summary(ROOT / "tokens" / a.out_name)
    for s, r in res.items():
        print(f"{s}: {r['docs']:,} docs ({r['docs_hoisted']:,} hoisted), train tokens {r['train_tokens_minified']:,} -> hoist "
              f"{r['train_tokens_hoisted']:,} -> residual {r['train_tokens_residual']:,} "
              f"({r['train_tokens_residual'] / max(1, r['train_tokens_minified']):.3f}), val residual {r['val_tokens_residual']:,}", flush=True)
    (ROOT / "tokens" / a.out_name / "prepare_zip.json").write_text(json.dumps(res, indent=1))


def summary(root):
    """Per source, from every shard's docs.npy: document and token counts before and after hoist and dedup."""
    res = {}
    for sdir in sorted(p for p in Path(root).iterdir() if p.is_dir()):
        d = np.concatenate([np.load(f) for f in sorted(sdir.glob("part-*.docs.npy"))] or [np.zeros(0, ZDOC)])
        tr = d["split"] == 0
        res[sdir.name] = dict(docs=len(d), docs_hoisted=int(d["hoisted"].sum()), train_docs=int(tr.sum()),
                              train_tokens_minified=int(d["ntok_min"][tr].sum()), train_tokens_hoisted=int(d["ntok_full"][tr].sum()),
                              train_tokens_residual=int(d["ntok"][tr].sum()), train_copy_bytes=int(d["copy_bytes"][tr].sum()),
                              train_bytes=int(d["nbytes"][tr].sum()), val_docs=int((~tr).sum()), val_tokens_residual=int(d["ntok"][~tr].sum()))
    return res


if __name__ == "__main__":
    main()
