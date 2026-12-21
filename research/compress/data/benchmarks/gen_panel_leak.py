"""Leak check for the generalization panel's Loghub domain (2026-12-13, il02-gen; asked after OpenSSH -10% at v6 step 7.5K).
CPU only. Two parts, counts and hashes only (no text):
fps   32-token window fingerprints (eval_overlap.fingerprints, sampled 1/16, as data/loghub/overlap_check.py and the v5 / v6
      strict filters) of exactly the texts the panel scores per Loghub source (manifest.json items: minified prefix of each
      rate file; clp_hadoop_part1 frozen docs), matched against the training split (split 0, not secret) of every system-log
      source of mix v6 (heldout_eval.SYSLOG_TRAIN_V6, 20 sources, tokens/qwen3_min_tokonly as train.py --tokonly-sources).
      The three v6 additions (clp_mongodb, secrepo_logs, splunk_attack_data) are scanned whole; the 17 older sources up to
      OLD_CAP tokens each (seeded documents; overlap_check.py used 300M). Per Loghub source and training source: hashes
      found, rare ones (in <= 20 scanned docs of that source), share of the panel sample's hashes.
ssh   per v6 system-log source, lines matching sshd-style patterns in the session text (pyarrow count_substring on the
      parquet text column, whole source up to TEXT_CAP bytes of text), and the token estimate of the matching lines
      (matched bytes x the source's tokens / byte).
Writes data/benchmarks/results/gen_panel/leak_check.json. Run: .venv/bin/python data/benchmarks/gen_panel_leak.py [--procs 48]
"""
import argparse, collections, glob, json, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data/loghub")); sys.path.append(str(ROOT / "data/agent_logs"))
from ilogs_research.finetune import heldout_eval as H  # noqa: E402
import overlap_check as OC  # noqa: E402
import general2 as G  # noqa: E402

OUT = ROOT / "data/benchmarks/results/gen_panel"
NEW = ["clp_mongodb", "secrepo_logs", "splunk_attack_data"]
OLD_CAP, TEXT_CAP, BOILER = 1_000_000_000, 3_000_000_000, 20
UNION = Path("/data20/chandan.singh/results/gen_panel/loghub_fp_union.npy")
PATTERNS = ["sshd[", "sshd:", "Failed password", "Accepted publickey", "Accepted password", "Invalid user", "pam_unix(sshd",
            "Received disconnect from", "authentication failure"]


def panel_fps(args):
    src, texts = args
    return src, G.token_fps("".join(texts))


def ssh_counts(src):
    import pyarrow.compute as pc, pyarrow.parquet as pq
    files = sorted(glob.glob(str(H.D.SESS_ROOT / src / "part-*.parquet")))
    c = collections.Counter(); nbytes = rows = rows_all = mbytes = docs_hit = 0
    for f in files:
        rows_all += pq.ParquetFile(f).metadata.num_rows
    for f in files:
        if nbytes >= TEXT_CAP:
            break
        t = pq.read_table(f, columns=["text"]).column("text")
        rows += len(t); nbytes += int(pc.sum(pc.binary_length(t)).as_py() or 0)
        anym = None
        for p in PATTERNS:
            m = pc.match_substring(t, p)
            c[p] += int(pc.sum(pc.count_substring(t, p)).as_py() or 0)
            anym = m if anym is None else pc.or_(anym, m)
        hit = pc.filter(t, anym)
        docs_hit += len(hit)
        for x in hit.to_pylist():  # bytes of the matching lines (counts only)
            mbytes += sum(len(ln.encode("utf-8", "replace")) + 1 for ln in x.split("\n") if any(p in ln for p in PATTERNS))
    toks = byts = 0
    for d in glob.glob(str(H.TOKONLY / src / "part-*.docs.npy")):
        dd = np.load(d); toks += int(dd["ntok"].sum()); byts += int(dd["nbytes"].sum())
    return src, dict(parquet_rows=rows_all, rows_scanned=rows, text_bytes_scanned=nbytes, docs_with_match=docs_hit,
                     pattern_counts=dict(c), matched_line_bytes=mbytes,
                     matched_tokens_est=int(mbytes * toks / byts) if byts else None, source_tokens=toks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=48)
    a = ap.parse_args()
    t0 = time.time()
    man = json.loads((OUT / "manifest.json").read_text())
    # the panel's texts, rebuilt from the manifest and checked against its sha256
    import hashlib
    jobs = []
    for src, m in man["domains"]["loghub"].items():
        texts = []
        if src == "clp_hadoop_part1":
            for s, t, it in __import__("gen_panel").doc_items(H, [dict(source=src, **{k: it[k] for k in ("shard", "row", "sha1", "max_bytes")}) for it in m["items"]]):
                texts.append(t)
        else:
            for it in m["items"]:
                texts.append(H.file_text(it["file"], __import__("gen_panel").LOGHUB_CAP)[0])
        assert [hashlib.sha256(t.encode()).hexdigest() for t in texts] == [it["text_sha256"] for it in m["items"]], src
        jobs.append((src, texts))
    with Pool(min(a.procs, len(jobs))) as p:
        fps = dict(p.map(panel_fps, jobs))
    union = np.unique(np.concatenate(list(fps.values())))
    UNION.parent.mkdir(parents=True, exist_ok=True); np.save(UNION, union)
    OC.UNION_PATH = UNION
    print(f"panel loghub fingerprints {len(union):,} ({time.time() - t0:.0f} s)", flush=True)
    rng = np.random.default_rng(0)
    scan_jobs, plan = [], {}
    for s in H.SYSLOG_TRAIN_V6:
        cand = []
        for f in sorted(glob.glob(str(H.TOKONLY / s / "part-*.docs.npy"))):
            d = np.load(f)
            ok = np.nonzero((d["split"] == 0) & ~d["secret"] & (d["ntok"] > 0))[0]
            cand += [(f[:-len(".docs.npy")], int(r), int(d["ntok"][r])) for r in ok]
        cap = None if s in NEW else OLD_CAP
        keep, tot = collections.defaultdict(list), 0
        for i in rng.permutation(len(cand)):
            if cap and tot >= cap:
                break
            b, r, n = cand[i]; keep[b].append(r); tot += n
        plan[s] = dict(new_in_v6=s in NEW, train_docs=len(cand), train_tokens=sum(c[2] for c in cand), scanned_docs=sum(map(len, keep.values())),
                       scanned_tokens=tot)
        for b, rows in keep.items():
            rows.sort()
            for k in range(0, len(rows), 2000):
                scan_jobs.append((s, b, rows[k:k + 2000]))
        print(s, plan[s], flush=True)
    hits = collections.defaultdict(list)
    with Pool(a.procs) as p:
        for src, res, n, ntok in p.imap_unordered(OC.scan, scan_jobs, chunksize=1):
            hits[src] += res
    df = {s: collections.Counter(h for m in v for h in m.tolist()) for s, v in hits.items()}
    out = dict(rule=f"32-token window hashes sampled 1/16 (eval_overlap.fingerprints); rare = in <= {BOILER} scanned docs of a source",
               panel_sample="manifest.json loghub items (texts the panel scores)", sources=plan, by_system={})
    for sy, h in fps.items():
        hs = set(h.tolist())
        row = dict(fingerprints=len(hs), by_source={})
        anyh, rare = set(), set()
        for s, c in df.items():
            hh = hs & set(c); rr = {x for x in hh if c[x] <= BOILER}
            anyh |= hh; rare |= rr
            if hh:
                row["by_source"][s] = dict(hashes=len(hh), rare=len(rr), share=round(len(hh) / len(hs), 5))
        row.update(any_share=round(len(anyh) / len(hs), 5), rare_share=round(len(rare) / len(hs), 5))
        out["by_system"][sy] = row
        print(sy, {k: v for k, v in row.items() if k != "by_source"}, row["by_source"], flush=True)
    print(f"fps done ({time.time() - t0:.0f} s)", flush=True)
    with Pool(8) as p:
        out["ssh_patterns"] = dict(p.map(ssh_counts, H.SYSLOG_TRAIN_V6))
    for s, v in out["ssh_patterns"].items():
        print(s, v, flush=True)
    out["seconds"] = round(time.time() - t0)
    (OUT / "leak_check.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
