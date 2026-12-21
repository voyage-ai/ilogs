"""Retokenize token roots for a pruned vocabulary (v14 heal; research/compress/ilogs_research/vocab_prune.py, policy p1: 151,669 -> 110,760 ids).

  tokens/qwen3_zip32/<s>        -> tokens/p1_zip32/<s>         (prepare_zip.py --settings long layout, ZDOC records)
  tokens/qwen3_min/<s>          -> tokens/p1_min/<s>           (prepare.py layout, DOC records)
  tokens/qwen3_min_tokonly/<s>  -> tokens/p1_min_tokonly/<s>
Same shards, same documents in the same order, same sha1 / split / secret / row / bytes; only the token ids (and counts) change.

Method (exact): a pruned tokenizer keeps every token a kept token is merged from (BPE closure), so a text whose old encoding
has no pruned id encodes to the same tokens under the new vocabulary (a merge that is never applied can be removed; one
that is applied makes a token that is in the output or a part of one, so it is kept). Such documents are mapped through
the inverse of keep.npy. A document with a pruned id is re-encoded from its session text with the pipeline that made it:
prepare.py (minify, 4 MB newline-aligned pieces) or prepare_zip.zip_tokens (minify, hoist 64, tokenize, dedup with the
document's own (seg, m_far, m_near)). For zip documents the test is on the residual tokens: every copied token repeats an
earlier token of the document, so a residual without pruned ids means a full stream without them; ntok_min is recomputed
when the document's tokens/qwen3_min record has a pruned id.

Verification per shard (--verify k): k random unaffected and k random re-encoded documents (at most 2M tokens each):
  fresh: a fresh run of the pipeline with the pruned tokenizer gives exactly the stored ids;
  bytes: the bytes of the new ids (new vocabulary) equal the bytes of the old ids (old vocabulary); for re-encoded zip
         documents the full hoisted streams (before dedup) are compared, since dedup cuts differ.
Each verified shard gets <shard>.retok.json (its counts; a shard without one is redone, so several jobs may share a root).
Writes <dst>/retok.json (per source: documents, re-encoded documents, old / new tokens by split, verification counts) and,
for zip roots, prepare_zip.json (prepare_zip.summary). No text is printed or stored.
Run: .venv/bin/python -m ilogs_research.finetune.retok --src qwen3_zip32 --dst p1_zip32 --sources a b [--procs 64] [--verify 4]
     .venv/bin/python -m ilogs_research.finetune.retok --check p1_zip32 qwen3_zip32     (whole-shard check of every shard: check_shard)
     .venv/bin/python -m ilogs_research.finetune.retok --report p1                      (data/agent_logs/results/retok_p1.json)
"""
import argparse, glob, hashlib, json, os, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from ilogs_research.finetune import prepare as P
from ilogs_research.finetune import prepare_zip as PZ
from ilogs_research.vocab_prune import _byte_decoder

TOKDIR = "/data20/chandan.singh/models/ilogs-tok-p1"
TOKENS = P.ROOT / "tokens"
SESS = P.ROOT / "sessions"
MAXV = 2_000_000  # verified documents have at most this many tokens
_tok = {}


def tokenizer(path):
    if path not in _tok:
        from transformers import AutoTokenizer
        _tok[path] = AutoTokenizer.from_pretrained(path)
    return _tok[path]


def byte_table(tok_dir):
    """id -> bytes of a byte-level BPE tokenizer: tokenizer.json vocab plus every added token (tokenizer.json and
    tokenizer_config.json, e.g. Qwen3's <think>) as its content."""
    t = json.load(open(os.path.join(tok_dir, "tokenizer.json")))
    bd = _byte_decoder()
    tab = {i: bytes(bd[c] for c in s) for s, i in t["model"]["vocab"].items()}
    tab.update({i: str(a).encode() for i, a in tokenizer(tok_dir).added_tokens_decoder.items()})
    return tab


def to_bytes(tab, ids):
    return b"".join(tab[int(i)] for i in ids)


def encode(tok, text):
    """prepare.work's encoding of an already minified text."""
    return np.concatenate([np.asarray(tok(p, add_special_tokens=False)["input_ids"], np.uint32) for p in P.pieces(text)] or
                          [np.zeros(0, np.uint32)])


def texts(sess, rows):
    """{row: minified text} of the given parquet rows."""
    f = pq.ParquetFile(sess)
    md = f.metadata
    starts = np.cumsum([0] + [md.row_group(g).num_rows for g in range(md.num_row_groups)])
    want, out = set(int(r) for r in rows), {}
    for g in range(md.num_row_groups):
        rr = [r for r in range(int(starts[g]), int(starts[g + 1])) if r in want]
        if rr:
            col = f.read_row_group(g, columns=["text"]).column("text")
            for r in rr:
                out[r] = P.minify(col[r - int(starts[g])].as_py())[0]
    return out


def doc_bad(bad, off, n):
    """Per document: number of pruned ids in [off, off + n) of the bool array bad."""
    c = np.zeros(len(bad) + 1, np.int32); np.cumsum(bad, dtype=np.int32, out=c[1:])
    return c[off + n] - c[off]


def work(job):
    try:
        return _work(job)
    except Exception:  # reported per shard (lock kept), so one bad shard does not silently stop the log of the others
        import traceback
        return dict(error=traceback.format_exc(), shard=job[2])


def _work(job):
    kind, src, base_in, base_out, inv_path, old_model, k, seed = job
    t0 = time.time()
    os.makedirs(os.path.dirname(base_out), exist_ok=True)
    try:  # one writer per shard when several jobs share a root (a crashed job leaves <shard>.lock: delete it to redo)
        fd = os.open(base_out + ".lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, os.environ.get("SLURM_JOB_ID", "0").encode()); os.close(fd)
    except FileExistsError:
        return None
    if os.path.exists(base_out + ".retok.json"):  # done by another job since this one listed it
        os.remove(base_out + ".lock")
        return None
    inv = np.load(inv_path)
    old = np.load(base_in + ".docs.npy")
    ids = np.fromfile(base_in + ".bin", np.uint32)
    new = inv[ids]  # int32, -1 = pruned
    del ids
    aff = doc_bad(new < 0, old["offset"], old["ntok"]) > 0
    min_aff = np.zeros(len(old), bool)
    if kind == "zip":  # ntok_min: does the document's tokens/qwen3_min record have a pruned id?
        mb = str(TOKENS / "qwen3_min" / src / Path(base_in).name)
        md = np.load(mb + ".docs.npy")
        mm = inv[np.fromfile(mb + ".bin", np.uint32)] < 0
        mbad = doc_bad(mm, md["offset"], md["ntok"]) > 0
        del mm
        pos = {int(r): i for i, r in enumerate(md["row"])}
        mi = np.array([pos[int(r)] for r in old["row"]], np.int64)
        assert (md["sha1"][mi] == old["sha1"]).all(), base_in
        min_aff = mbad[mi]
    sess = str(SESS / src / (Path(base_in).name + ".parquet"))
    need = np.nonzero(aff | min_aff)[0]
    tx = texts(sess, old["row"][need]) if len(need) else {}
    tok = tokenizer(TOKDIR)
    docs = old.copy()
    os.makedirs(os.path.dirname(base_out), exist_ok=True)
    sha_bad, ntok = 0, old["ntok"].copy()
    O, N = old["offset"], old["ntok"]
    contig = bool((O[1:] == O[:-1] + N[:-1]).all())
    with open(base_out + ".bin.part", "wb") as out:
        prev = 0
        for i in need.tolist() + [len(old)]:  # unaffected runs are written in one piece, special documents one by one
            if i > prev:
                if contig:
                    new[O[prev]:O[i - 1] + N[i - 1]].astype(np.uint32).tofile(out)
                else:
                    for j in range(prev, i):
                        new[O[j]:O[j] + N[j]].astype(np.uint32).tofile(out)
            prev = i + 1
            if i == len(old):
                break
            text = tx[int(old["row"][i])]
            sha_bad += int.from_bytes(hashlib.sha1(text.encode("utf-8", "replace")).digest()[:8], "little", signed=True) != int(old["sha1"][i])
            if aff[i]:
                if kind == "zip":
                    S, mf, mn = int(old["seg"][i]), int(old["m_far"][i]), int(old["m_near"][i])
                    res, n_full, hoisted, ncp, cpb = PZ.zip_tokens(tok, text, S, mf, mn)
                    docs["ntok_full"][i], docs["hoisted"][i], docs["n_copies"][i], docs["copy_bytes"][i] = n_full, hoisted, ncp, cpb
                    a = res.astype(np.uint32)
                else:
                    a = encode(tok, text)
            else:
                a = new[O[i]:O[i] + N[i]].astype(np.uint32)
            if kind == "zip" and min_aff[i]:
                docs["ntok_min"][i] = len(encode(tok, text))
            a.tofile(out)
            ntok[i] = len(a)
    assert os.path.getsize(base_out + ".bin.part") == 4 * int(ntok.sum()), base_out
    docs["ntok"] = ntok
    docs["offset"] = np.concatenate([[0], np.cumsum(ntok)[:-1]]) if len(ntok) else ntok
    t_write = time.time() - t0
    os.replace(base_out + ".bin.part", base_out + ".bin")
    np.save(base_out + ".docs.tmp.npy", docs)
    os.replace(base_out + ".docs.tmp.npy", base_out + ".docs.npy")

    # verification
    rng = np.random.default_rng([seed, int.from_bytes(hashlib.sha1(base_in.encode()).digest()[:4], "little")])
    small = (old["ntok"] > 0) & (old["ntok"] <= MAXV)
    pick = []
    for m in (~aff, aff):
        c = np.nonzero(m & small)[0]
        if not len(c) and m.any():  # only documents over MAXV tokens: verify the shortest one
            c = np.nonzero(m)[0]; c = c[np.argsort(old["ntok"][c])[:1]]
        pick += [(int(i), bool(aff[i])) for i in rng.permutation(c)[:k]]
    vt = texts(sess, [old["row"][i] for i, _ in pick]) if pick else {}
    newb = np.memmap(base_out + ".bin", np.uint32, mode="r")
    oldb = np.memmap(base_in + ".bin", np.uint32, mode="r")
    otab, ntab = byte_table(old_model), byte_table(TOKDIR)
    otok = tokenizer(old_model)
    v = dict(fresh_ok=0, fresh_bad=0, bytes_ok=0, bytes_bad=0, docs_aff=0, docs_unaff=0)
    for i, a in pick:
        text = vt[int(old["row"][i])]
        nid = np.asarray(newb[docs["offset"][i]:docs["offset"][i] + docs["ntok"][i]])
        oid = np.asarray(oldb[old["offset"][i]:old["offset"][i] + old["ntok"][i]])
        if kind == "zip":
            S, mf, mn = int(old["seg"][i]), int(old["m_far"][i]), int(old["m_near"][i])
            fresh = PZ.zip_tokens(tok, text, S, mf, mn)[0]
        else:
            fresh = encode(tok, text)
        ok = np.array_equal(fresh.astype(np.uint32), nid)
        v["fresh_ok" if ok else "fresh_bad"] += 1
        if kind == "zip" and a:  # dedup cuts differ: compare the full hoisted streams of the two vocabularies
            from ilogs.archive import hoist as H
            h = H.hoist(text, PZ.HOIST_T)[0]
            ob, nb = to_bytes(otab, encode(otok, h)), to_bytes(ntab, encode(tok, h))
            ok = ob == nb and len(encode(otok, h)) == int(old["ntok_full"][i]) and len(encode(tok, h)) == int(docs["ntok_full"][i])
        else:
            ok = to_bytes(otab, oid) == to_bytes(ntab, nid)
        v["bytes_ok" if ok else "bytes_bad"] += 1
        v["docs_aff" if a else "docs_unaff"] += 1
    tr = old["split"] == 0
    r = dict(source=src, shard=Path(base_in).name, docs=len(old), reencoded=int(aff.sum()), ntok_min_recomputed=int(min_aff.sum()),
             sha1_mismatch=sha_bad, old_train=int(old["ntok"][tr].sum()), new_train=int(docs["ntok"][tr].sum()),
             old_val=int(old["ntok"][~tr].sum()), new_val=int(docs["ntok"][~tr].sum()),
             old_reenc=int(old["ntok"][aff].sum()), new_reenc=int(docs["ntok"][aff].sum()), sec=round(time.time() - t0, 1),
             sec_write=round(t_write, 1), **v)
    Path(base_out + ".retok.json").write_text(json.dumps(r))  # the shard is done and verified
    os.remove(base_out + ".lock")
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="source root under tokens/ (qwen3_zip32, qwen3_min, qwen3_min_tokonly)")
    ap.add_argument("--dst", required=True, help="new root under tokens/ (p1_zip32, p1_min, p1_min_tokonly)")
    ap.add_argument("--sources", nargs="+", required=True)
    ap.add_argument("--procs", type=int, default=64)
    ap.add_argument("--verify", type=int, default=4, help="documents per shard and kind (unaffected / re-encoded) to verify")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    assert a.src != a.dst and not a.dst.startswith("qwen3"), "never write into a qwen3 root"
    kind = "zip" if "zip" in a.src else "min"
    keep = np.load(os.path.join(TOKDIR, "keep.npy"))
    inv = np.full(int(keep.max()) + 1, -1, np.int32); inv[keep] = np.arange(len(keep), dtype=np.int32)
    dst = TOKENS / a.dst
    dst.mkdir(parents=True, exist_ok=True)
    inv_path = str(dst / "inv_keep.npy"); np.save(inv_path, inv)  # old id -> new id (-1: pruned)
    old_model = sorted(glob.glob(P.MODEL + "/*/"))[0]
    import subprocess
    live = set(subprocess.run(["squeue", "-h", "-o", "%i", "-u", os.environ.get("USER", "")], capture_output=True, text=True).stdout.split())
    for f in dst.glob("*/*.lock"):  # a lock of a job that is gone (killed or crashed): its shard is redone
        if f.read_text().strip() not in live:
            f.unlink(missing_ok=True)
    jobs = []
    for s in a.sources:
        for f in sorted(glob.glob(str(TOKENS / a.src / s / "part-*.docs.npy"))):
            base = f[: -len(".docs.npy")]
            if not (SESS / s / (Path(base).name + ".parquet")).exists():
                continue  # stale token shard of a rebuilt source (data.Corpus skips it too)
            out = str(dst / s / Path(base).name)
            if a.force or not (os.path.exists(out + ".retok.json") or os.path.exists(out + ".lock")):
                jobs.append((kind, s, base, out, inv_path, old_model, a.verify, 0))
    print(f"{a.src} -> {a.dst}: {len(a.sources)} sources, {len(jobs)} shards", flush=True)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    t0, nerr = time.time(), 0
    if jobs:
        with ProcessPoolExecutor(min(a.procs, len(jobs)), max_tasks_per_child=1) as ex:
            futs = [ex.submit(work, j) for j in sorted(jobs, key=lambda j: -os.path.getsize(j[2] + ".bin"))]
            for fu in as_completed(futs):
                r = fu.result()
                if r is None:
                    continue  # another job has this shard
                if "error" in r:
                    print(f"ERROR {r['shard']}:\n{r['error']}", flush=True); nerr += 1
                    continue
                print(f"{r['source']}/{r['shard']}: {r['reencoded']}/{r['docs']} re-encoded, {r['old_train'] + r['old_val']:,} -> "
                      f"{r['new_train'] + r['new_val']:,} tokens, verify fresh {r['fresh_ok']}/{r['fresh_ok'] + r['fresh_bad']} "
                      f"bytes {r['bytes_ok']}/{r['bytes_ok'] + r['bytes_bad']}, sha1 bad {r['sha1_mismatch']}, {r['sec']} s", flush=True)
    print(f"done in {time.time() - t0:.0f} s, {nerr} shards failed", flush=True)
    summarize(dst)


def summarize(dst):
    """<dst>/retok.json from the shard records (<source>/<shard>.retok.json); zip roots also get prepare_zip.json."""
    recs = {}
    for f in sorted(dst.glob("*/*.retok.json")):
        r = json.loads(f.read_text()); recs[(r["source"], r["shard"])] = r
    out = {}
    for (s, _), r in sorted(recs.items()):
        o = out.setdefault(s, {})
        for key, val in r.items():
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                o[key] = o.get(key, 0) + val
        o["shards"] = o.get("shards", 0) + 1
    for o in out.values():
        o["sec"] = round(o["sec"], 1)
        o["train_change_pct"] = round(100 * (o["new_train"] / max(1, o["old_train"]) - 1), 4)
        o["total_change_pct"] = round(100 * ((o["new_train"] + o["new_val"]) / max(1, o["old_train"] + o["old_val"]) - 1), 4)
    (dst / "retok.json").write_text(json.dumps(out, indent=1))
    if "zip" in dst.name:
        (dst / "prepare_zip.json").write_text(json.dumps(PZ.summary(dst), indent=1))


def check_shard(args):
    """Whole-shard check of a finished shard: same documents and fields as the old shard (except token counts and the zip
    fields of re-encoded documents), .bin size = sum(ntok), every id < the new vocabulary size, and every document with no
    pruned id has exactly the old ids mapped through inv_keep."""
    base_in, base_out, inv_path, nvocab = args
    inv = np.load(inv_path)
    old, new = np.load(base_in + ".docs.npy"), np.load(base_out + ".docs.npy")
    oid, nid = np.fromfile(base_in + ".bin", np.uint32), np.fromfile(base_out + ".bin", np.uint32)
    m = inv[oid]; del oid
    aff = doc_bad(m < 0, old["offset"], old["ntok"]) > 0
    same = [k for k in old.dtype.names if k not in ("offset", "ntok", "ntok_full", "ntok_min", "hoisted", "n_copies", "copy_bytes")]
    ok = dict(docs=len(old), fields=all(np.array_equal(old[k], new[k]) for k in same) and len(old) == len(new),
              size=len(nid) == int(new["ntok"].sum()) and bool((new["offset"] == np.concatenate([[0], np.cumsum(new["ntok"])[:-1]])).all()),
              ids=bool(len(nid) == 0 or int(nid.max()) < nvocab), unaffected_same_len=bool((old["ntok"][~aff] == new["ntok"][~aff]).all()))
    bad = 0
    O, N, NO = old["offset"], old["ntok"], new["offset"]
    # unaffected documents: their token ranges in both shards, as masks
    if (~aff).any():
        idx = np.nonzero(~aff)[0]
        so, eo = O[idx], O[idx] + N[idx]; sn = NO[idx]
        d = np.zeros(len(m) + 1, np.int32); np.add.at(d, so, 1); np.add.at(d, eo, -1); mo = np.cumsum(d[:-1]) > 0
        d = np.zeros(len(nid) + 1, np.int32); np.add.at(d, sn, 1); np.add.at(d, sn + N[idx], -1); mn = np.cumsum(d[:-1]) > 0
        bad = int(mo.sum() != mn.sum()) or int(not np.array_equal(m[mo].astype(np.uint32), nid[mn]))
    ok["unaffected_ids_equal"] = bad == 0
    ok["pass"] = all(v for k, v in ok.items() if k != "docs")
    return base_out, ok


def check(dst_name, src_name, procs=64):
    dst, src = TOKENS / dst_name, TOKENS / src_name
    nvocab = len(np.load(os.path.join(TOKDIR, "keep.npy")))
    jobs, missing = [], []
    for f in sorted(src.glob("*/part-*.docs.npy")):
        s, name = f.parent.name, f.name[: -len(".docs.npy")]
        if not (dst / s).is_dir() or not (SESS / s / (name + ".parquet")).exists():
            continue
        out = dst / s / name
        if not Path(str(out) + ".retok.json").exists() or Path(str(out) + ".lock").exists():
            missing.append(f"{s}/{name}"); continue
        jobs.append((str(f)[: -len(".docs.npy")], str(out), str(dst / "inv_keep.npy"), nvocab))
    res = {}
    with ProcessPoolExecutor(min(procs, max(1, len(jobs))), max_tasks_per_child=1) as ex:
        for base, ok in ex.map(check_shard, sorted(jobs, key=lambda j: -os.path.getsize(j[0] + ".bin"))):
            res[base] = ok
            if not ok["pass"]:
                print("FAIL", base, ok, flush=True)
    stray = [str(p) for p in dst.glob("*/*") if p.name.endswith((".lock", ".part", ".tmp.npy"))]
    summ = dict(shards=len(res), failed=sum(not o["pass"] for o in res.values()), missing=missing, stray_files=stray)
    (dst / "retok_check.json").write_text(json.dumps(summ, indent=1))
    print(dst_name, summ, flush=True)


def report(prefix="p1"):
    """data/agent_logs/results/retok_<prefix>.json: per source and per mix domain (mix.py), tokens before / after, from the
    shard logs of the three roots (re-summarized, so several jobs may have written them)."""
    doms = {"code": ["code_python", "code_permissive"], "prose": ["fineweb_edu"], "multilingual": ["multiling_fw2"],
            "structured": ["struct_json", "struct_yaml", "struct_xml", "struct_csv"]}
    out, per = {}, {}
    for r in ("zip32", "min", "min_tokonly"):
        d = TOKENS / f"{prefix}_{r}"
        summarize(d)
        for s, o in json.loads((d / "retok.json").read_text()).items():
            dom = "agent" if r == "zip32" else "syslog" if r == "min_tokonly" else next(k for k, v in doms.items() if s in v)
            per[s] = dict(o, root=d.name, domain=dom)
            g = out.setdefault(dom, {k: 0 for k in ("docs", "reencoded", "old_train", "new_train", "old_val", "new_val", "fresh_ok", "fresh_bad", "bytes_ok", "bytes_bad", "sec", "shards")})
            for k in g:
                g[k] += o[k]
    for g in list(out.values()) + list(per.values()):
        g["train_change_pct"] = round(100 * (g["new_train"] / max(1, g["old_train"]) - 1), 4)
        g["total_change_pct"] = round(100 * ((g["new_train"] + g["new_val"]) / max(1, g["old_train"] + g["old_val"]) - 1), 4)
    res = dict(tokenizer=TOKDIR, domains=out, sources=per)
    f = P.REPO / "data" / "agent_logs" / "results" / f"retok_{prefix}.json"
    f.write_text(json.dumps(res, indent=1))
    for k, g in out.items():
        print(f"{k}: {g['shards']} shards, {g['docs']:,} docs ({g['reencoded']:,} re-encoded), train {g['old_train']:,} -> {g['new_train']:,} "
              f"({g['train_change_pct']:+.3f}%), verify fresh {g['fresh_ok']}/{g['fresh_ok'] + g['fresh_bad']} bytes {g['bytes_ok']}/{g['bytes_ok'] + g['bytes_bad']}")


if __name__ == "__main__":
    import sys
    if sys.argv[1:2] == ["--report"]:
        report(sys.argv[2] if len(sys.argv) > 2 else "p1")
    elif sys.argv[1:2] == ["--check"]:  # --check <dst root> <src root>
        check(sys.argv[2], sys.argv[3])
    else:
        main()
