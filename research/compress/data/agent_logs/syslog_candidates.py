"""Audit of classic system-log candidates for the training mix (2026-12-08; results/syslog_candidates.md). Audit only: nothing
here adds a source to catalog.py, build.py or research/compress/ilogs_research/finetune/mix.py.

Per candidate that is on disk (raw/<source> or raw_syslog_candidates/<source>), one CPU job (--source NAME):
  inventory  archive / file members streamed: count, raw (decompressed) bytes, extension histogram, sha1 of each input file
  sample     reservoir of member heads (HEAD bytes each, SAMPLE bytes in all), seeded; Qwen3 tokens per byte on it
  overlap    32-token window fingerprints of the sample (eval_overlap.fingerprints, 1/16 sampled) against
             (a) every report 01 eval file (eval_overlap.eval_files(): Loghub, SWE-chat, PairLogs, enwik8 samples) and
             (b) the frozen heldout_syslog documents (results/heldout_sets.json, tokens of tokens/qwen3_min_tokonly)
Sources that are already tokenized (tokens/qwen3_min_tokonly/<source>) skip the raw pass: inventory from the docs index,
sample = the first SAMPLE bytes worth of tokens of seeded documents.
Writes results/syslog_candidates/<source>.json (no text; counts, sizes, hashes). --merge writes results/syslog_candidates.json
(the audit table AUDIT below plus every per-source file). No log text is printed.
Run: .venv/bin/python data/agent_logs/syslog_candidates.py --source clp_openstack   |   --merge
"""
import argparse, collections, glob, hashlib, io, json, os, random, sys, tarfile, gzip, zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
RES = HERE / "results" / "syslog_candidates"
DATA = Path("/data20/chandan.singh/data/agent_logs")
TOKONLY = DATA / "tokens" / "qwen3_min_tokonly"
HEAD, SAMPLE = 256 << 10, 32 << 20  # bytes kept per sampled member head; sample bytes per source

# on-disk inputs per candidate (globs under DATA)
INPUTS = {
    "clp_openstack": ["raw/clp_openstack/*.tar.gz"],
    "clp_mongodb": ["raw/clp_mongodb/*.tar.gz"],
    "clp_hadoop_part1": ["raw/clp_hadoop_part1/*.tar"],
    "pkgforge_logs": ["raw/pkgforge_logs/*/*.7z", "raw/pkgforge_logs/*/*.xz"],
    "nasa_http": ["raw_syslog_candidates/nasa_http/*.gz"],
    "clarknet_http": ["raw_syslog_candidates/clarknet_http/*.gz"],
    "beats_fixtures": ["raw_syslog_candidates/beats_fixtures/repo/filebeat/module/**/test/*"],
    "ctu_hornet65": ["raw/ctu_hornet65/*.zip"],
}
TOKENIZED = ["witfoo_syslog", "zeek_iscx2017", "security_small"]  # built tokenizer-only sources in neither syslog list


def _stream(name, fh):
    """(name, size, head) of a file object read in chunks (huge members are never held in memory)."""
    head, n = fh.read(HEAD), 0
    n = len(head)
    for b in iter(lambda: fh.read(1 << 24), b""):
        n += len(b)
    return name, n, head


def members(path):
    """(member name, raw size, first HEAD bytes) of one input file: tar(.gz) / zip / 7z members, .gz / .xz decompressed,
    else the file itself."""
    low = path.lower()
    if low.endswith((".tar", ".tar.gz", ".tgz")):
        with tarfile.open(path, "r|*") as t:
            for m in t:
                if m.isfile() and m.name.lower().endswith(".gz"):  # nested gzip (Hadoop daily logs): decompressed size
                    yield _stream(m.name[:-3], gzip.GzipFile(fileobj=t.extractfile(m)))
                elif m.isfile():
                    yield m.name, m.size, t.extractfile(m).read(HEAD)
    elif low.endswith(".zip"):
        with zipfile.ZipFile(path) as z:
            for m in z.infolist():
                if not m.is_dir() and "__MACOSX/" not in m.filename:  # Hornet65 zips carry macOS resource forks
                    with z.open(m) as fh:
                        if m.filename.lower().endswith(".gz"):  # nested gzip (Hornet65 daily Zeek logs)
                            yield _stream(m.filename[:-3], gzip.GzipFile(fileobj=fh))
                        else:
                            yield m.filename, m.file_size, fh.read(HEAD)
    elif low.endswith(".7z") or open(path, "rb").read(6) == b"7z\xbc\xaf\x27\x1c":  # pkgforge: some .xz files are 7z
        import py7zr
        from py7zr.io import BytesIOFactory
        with py7zr.SevenZipFile(path) as z:
            f = BytesIOFactory(1 << 34)
            z.extractall(factory=f)
            for k, v in f.products.items():
                b = v.read()
                yield k, len(b), b[:HEAD]
    elif low.endswith(".gz"):
        with gzip.open(path) as fh:
            yield _stream(os.path.basename(path)[:-3], fh)
    elif low.endswith(".xz"):
        import lzma
        with lzma.open(path) as fh:
            yield _stream(os.path.basename(path)[:-3], fh)
    else:
        with open(path, "rb") as fh:
            yield _stream(os.path.basename(path), fh)


def ext(name):
    b = os.path.basename(name).lower()
    parts = b.split(".")
    e = next((p for p in reversed(parts[1:]) if not p.isdigit()), "") if len(parts) > 1 else ""
    return e[:12] or "(none)"


def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(sorted(glob.glob(
        "/data20/chandan.singh/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base/snapshots/*/"))[0])


def eval_targets(tok):
    """{target name: unique fingerprints}: report 01 eval files and the frozen heldout_syslog documents."""
    import eval_overlap as E
    out = {}
    for f, ds in E.eval_files().items():
        ids = np.asarray(tok(open(f, encoding="utf-8", errors="replace").read(), add_special_tokens=False)["input_ids"], np.uint32)
        out[f"report01:{ds}:{Path(f).name}"] = np.unique(E.fingerprints(ids)[1])
    sets = json.loads((HERE / "results" / "heldout_sets.json").read_text())["sets"]["heldout_syslog"]["docs"]
    per = collections.defaultdict(list)
    for d in sets:
        base = TOKONLY / d["source"] / d["shard"]
        docs = np.load(str(base) + ".docs.npy")
        t = np.memmap(str(base) + ".bin", dtype=np.uint32, mode="r")
        for r in docs[(docs["row"] == d["row"]) & (docs["sha1"] == d["sha1"])][:1]:  # the frozen document; the eval scores its first max_bytes
            n = min(int(r["ntok"]), d["max_bytes"] // 2)
            per[d["source"]].append(E.fingerprints(np.asarray(t[r["offset"]:r["offset"] + n]))[1])
    for s, v in per.items():
        out[f"heldout_syslog:{s}"] = np.unique(np.concatenate(v))
    return out


def raw_pass(name, max_files=None):
    files = sorted({p for g in INPUTS[name] for p in glob.glob(str(DATA / g), recursive=True) if os.path.isfile(p)})
    all_bytes = sum(os.path.getsize(p) for p in files)
    if max_files and len(files) > max_files:  # seeded subset of files; raw bytes scaled up by compressed bytes
        files = sorted(random.Random(f"files:{name}").sample(files, max_files))
    rng = random.Random(f"syslog_candidates:{name}")
    k = SAMPLE // HEAD
    res, seen = [], 0
    inv = dict(files=len(files), compressed_bytes=0, members=0, raw_bytes=0, binary_members=0, ext=collections.Counter(),
               ext_bytes=collections.Counter(), largest_member=0, sha1={})
    for p in files:
        inv["compressed_bytes"] += os.path.getsize(p)
        h = hashlib.sha1()
        with open(p, "rb") as fh:
            for b in iter(lambda: fh.read(1 << 24), b""):
                h.update(b)
        inv["sha1"][os.path.relpath(p, DATA)] = h.hexdigest()
        try:
            for m, size, head in members(p):
                inv["members"] += 1; inv["raw_bytes"] += size; inv["largest_member"] = max(inv["largest_member"], size)
                e = ext(m); inv["ext"][e] += 1; inv["ext_bytes"][e] += size
                if b"\x00" in head[:8192]:
                    inv["binary_members"] += 1; continue
                seen += 1
                if len(res) < k:
                    res.append(head)
                else:
                    j = rng.randrange(seen)
                    if j < k:
                        res[j] = head
        except Exception as e:  # noqa: BLE001
            inv.setdefault("errors", []).append(f"{os.path.basename(p)}: {type(e).__name__}: {str(e)[:100]}")
    if inv["compressed_bytes"] < all_bytes:
        inv.update(subset_files=len(files), all_compressed_bytes=all_bytes, raw_bytes_measured=inv["raw_bytes"],
                   raw_bytes=int(inv["raw_bytes"] * all_bytes / inv["compressed_bytes"]))
    inv["ext"] = dict(inv["ext"].most_common(15)); inv["ext_bytes"] = dict(inv["ext_bytes"].most_common(15))
    if len(inv["sha1"]) > 50:  # many small files (pkgforge): one hash over the sorted per-file hashes
        inv["sha1"] = {"files": len(inv["sha1"]), "sha1_of_sha1s": hashlib.sha1("".join(sorted(inv["sha1"].values())).encode()).hexdigest()}
    return inv, [b.decode("utf-8", "replace") for b in res]


def tokenized_pass(name):
    docs_f = sorted(glob.glob(str(TOKONLY / name / "part-*.docs.npy")))
    inv = dict(tokenized=True, shards=len(docs_f), docs=0, train_tokens=0, minified_bytes=0, raw_bytes=0)
    rows = []
    for f in docs_f:
        d = np.load(f)
        inv["docs"] += len(d); inv["train_tokens"] += int(d["ntok"][(d["split"] == 0) & ~d["secret"]].sum())
        inv["minified_bytes"] += int(d["nbytes"].sum()); inv["raw_bytes"] += int(d["nbytes_raw"].sum())
        rows += [(f, i) for i in range(len(d))]
    random.Random(f"syslog_candidates:{name}").shuffle(rows)
    ids, nb, cache = [], 0, {}
    for f, i in rows:
        if nb >= SAMPLE:
            break
        if f not in cache:
            cache[f] = (np.load(f), np.memmap(f.replace(".docs.npy", ".bin"), dtype=np.uint32, mode="r"))
        r, t = cache[f][0][i], cache[f][1]
        n = min(int(r["ntok"]), HEAD // 2)
        ids.append(np.asarray(t[r["offset"]:r["offset"] + n])); nb += int(r["nbytes"]) * n / max(1, int(r["ntok"]))
    inv["bytes_per_token"] = inv["minified_bytes"] / max(1, int(sum(np.load(f)["ntok"].sum() for f in docs_f)))
    return inv, ids


def compare_build(a, b):
    """Regression check of a build.py change: (session_id, sha1 of text) sets of two session directories of one source."""
    import pyarrow.parquet as pq
    def rows(d):
        out = set()
        for f in sorted(Path(d).glob("part-*.parquet")):
            t = pq.read_table(f, columns=["session_id", "text"])
            out |= {(i, hashlib.sha1(x.encode()).hexdigest()) for i, x in zip(t.column("session_id").to_pylist(), t.column("text").to_pylist())}
        return out
    ra, rb = rows(a), rows(b)
    r = dict(a=str(a), b=str(b), docs_a=len(ra), docs_b=len(rb), only_a=len(ra - rb), only_b=len(rb - ra), identical=ra == rb,
             digest=hashlib.sha1("".join(sorted(h for _, h in ra)).encode()).hexdigest())
    print(json.dumps(r))
    return r


def post_check(src):
    """After build + prepare: match every document's sampled 32-token windows (tokens/qwen3_min_tokonly/<src>) against the
    build filter's fingerprints (general2.syslog_eval cache): documents with any hit per target, and how many of the matched
    hashes are rare (in at most 20 documents). Writes results/syslog_build/<src>_tokens_check.json; no text."""
    import eval_overlap as E
    z = np.load(DATA / "syslog_eval_fp.npz")
    names = [str(n) for n in z["names"]]
    allh = np.unique(np.concatenate([z[f"t{i}"] for i in range(len(names))]))
    hit_docs, dfc = [], collections.Counter()
    for f in sorted(glob.glob(str(TOKONLY / src / "part-*.docs.npy"))):
        d = np.load(f); t = np.memmap(f.replace(".docs.npy", ".bin"), dtype=np.uint32, mode="r")
        for r in d:
            h = E.fingerprints(np.asarray(t[r["offset"]:r["offset"] + r["ntok"]]))[1]
            i = np.minimum(np.searchsorted(allh, h), len(allh) - 1)  # allh is sorted unique
            m = set(h[allh[i] == h].tolist())
            if m:
                hit_docs.append(m); dfc.update(m)
    matched = np.array(sorted(dfc), np.uint64)
    owner = collections.defaultdict(set)  # matched hash -> targets
    for i, n in enumerate(names):
        for h in np.intersect1d(z[f"t{i}"], matched).tolist():
            owner[h].add(n)
    per = collections.Counter()
    for m in hit_docs:
        per.update({n for h in m for n in owner[h]})
    r = dict(source=src, docs_with_hit=len(hit_docs), matched_hashes=len(dfc), rare_hashes=sum(1 for c in dfc.values() if c <= 20),
             docs_with_rare_hit=sum(1 for m in hit_docs if any(dfc[h] <= 20 for h in m)), docs_by_target=dict(per.most_common()))
    out = HERE / "results" / "syslog_build" / f"{src}_tokens_check.json"
    out.write_text(json.dumps(r, indent=1) + "\n")
    print(json.dumps(r))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--post-check", metavar="SRC", help="token-level eval match of a built source (after prepare)")
    ap.add_argument("--compare-build", nargs=2, metavar=("DIR_A", "DIR_B"), help="regression check of two session dirs")
    ap.add_argument("--max-files", type=int, help="seeded subset of input files (raw size scaled by compressed bytes)")
    a = ap.parse_args()
    if a.merge:
        return merge()
    if a.post_check:
        return post_check(a.post_check)
    if a.compare_build:
        r = compare_build(*a.compare_build)
        out = HERE / "results" / "syslog_build" / "regression.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        old = json.loads(out.read_text()) if out.exists() else {}
        old[Path(a.compare_build[0]).name] = r
        out.write_text(json.dumps(old, indent=1) + "\n")
        return
    import eval_overlap as E
    RES.mkdir(parents=True, exist_ok=True)
    tok = tokenizer()
    if a.source in TOKENIZED:
        inv, ids = tokenized_pass(a.source)
        sample_bytes = None
    else:
        inv, texts = raw_pass(a.source, a.max_files)
        ids = [np.asarray(tok(t, add_special_tokens=False)["input_ids"], np.uint32) for t in texts]
        sample_bytes = sum(len(t.encode()) for t in texts)
        ntok = sum(len(i) for i in ids)
        inv["sample_bytes"], inv["sample_tokens"] = sample_bytes, ntok
        inv["bytes_per_token"] = sample_bytes / max(1, ntok)
        inv["est_tokens_raw"] = int(inv["raw_bytes"] / max(1e-9, inv["bytes_per_token"]))
    fp = np.unique(np.concatenate([E.fingerprints(i)[1] for i in ids if len(i) >= E.N] or [np.zeros(0, np.uint64)]))
    tg = eval_targets(tok)
    ov = {k: int(np.isin(v, fp).sum()) for k, v in tg.items()}
    inv["overlap"] = dict(sample_fingerprints=int(len(fp)), hits={k: v for k, v in ov.items() if v},
                          targets=len(tg), note="shared sampled 32-token windows (no boilerplate exemption)")
    (RES / f"{a.source}.json").write_text(json.dumps(inv, indent=1, default=int) + "\n")
    print(a.source, {k: v for k, v in inv.items() if k not in ("sha1",)})


# ------------------------------------------------------------------ audit table (licence evidence checked 2026-12-08)
# name: (url, licence, evidence (short quote / where read), compressed GB, raw GB, kind, realism / diversity, overlap risk,
#        recommendation, rank (1 = best; 0 = not ranked, excluded))
A = lambda *v: dict(zip(("url", "licence", "evidence", "gb_comp", "gb_raw", "kind", "realism", "overlap", "rec", "rank"), v))
AUDIT = {
    "clp_openstack": A("https://zenodo.org/records/7094972", "CC-BY-4.0", "Zenodo record rights field (round 6 audit, catalog.R6)", 2.21, 33.0,
                       "OpenStack text logs, 24 h (nova, neutron, ... services)", "real deployment run by YScope; one system, many services",
                       "low: report 01 has no OpenStack file; not a heldout_syslog source", "include", 1),
    "clp_hadoop_part1": A("https://zenodo.org/records/7114847", "CC-BY-4.0", "Zenodo record rights field (catalog.R6)", 21.8, 428.9,
                          "Hadoop / HDFS / YARN text logs of 5 data nodes (HiBench)", "real cluster; few templates per daemon, very repetitive",
                          "medium: same log type as the report 01 Loghub HDFS_2k file (HDFS DataNode); text overlap checked", "include (capped)", 3),
    "pkgforge_logs": A("https://huggingface.co/datasets/pkgforge/build-logs", "MIT", "card tag license:mit on pkgforge/, pkgforge-cargo/, pkgforge-go/ build-logs", 15.7, None,
                       "CI package build logs (cargo, go, generic packages)", "real builds of thousands of packages; compiler / package-manager output",
                       "low: CI type also in logdx_ci (held out) and logchunks (training)", "include", 2),
    "cam_lds": A("https://zenodo.org/records/18390560", "CC-BY-4.0", "Zenodo record: 'Creative Commons Attribution 4.0 International'", 7.4, None,
                 "Linux testbed logs: syslog, auth, Apache access / error, cron, apt, Docker, Puppet, mail, Nextcloud, FTP; Wazuh / Suricata alerts",
                 "simulated users and attacks on real services (AIT); many classic Linux log types", "medium: audit.log and AttackMate files are the held-out types of attackmate_robotdog (same AIT group): drop them",
                 "include (without audit / attackmate files; download 7.4 GB)", 4),
    "multisource_openstack": A("https://zenodo.org/records/3549604", "CC-BY-4.0", "Zenodo record: 'Creative Commons Attribution 4.0 International'", 0.65, None,
                               "OpenStack application logs + traces + metrics (TU Berlin, Nedelkoski et al.)", "real OpenStack testbed with injected faults",
                               "low", "include (download 0.65 GB)", 5),
    "witfoo_syslog": A("https://huggingface.co/datasets/witfoo/syslog-to-artifact", "Apache-2.0", "card tag license:apache-2.0", 0.03, 0.03,
                       "syslog messages of 150+ device / product families (Cisco ASA, PAN, Windows, ...)", "real-format messages, one per document; very diverse, small",
                       "low", "include (already tokenized)", 6),
    "beats_fixtures": A("https://github.com/elastic/beats/tree/main/filebeat/module", "Apache-2.0 (files outside x-pack/)",
                        "LICENSE.txt: 'Outside of the \"x-pack\" folder, source code ... is licensed under the Apache License Version 2.0'", 0.009, 0.02,
                        "test log files of 20 Filebeat modules (apache, nginx, mysql, postgresql, redis, kafka, haproxy, iis, traefik, system syslog/auth, ...)",
                        "real sample lines collected by Elastic; very diverse, tiny", "medium: Elastic sample data, as elastic_examples_logs (held out); drop module auditd; overlap checked",
                        "include (tiny)", 7),
    "nasa_http": A("https://ita.ee.lbl.gov/html/contrib/NASA-HTTP.html", "redistribution grant (no SPDX licence); US government server",
                   "ITA trace page: the traces 'may be freely redistributed'", 0.037, 0.37, "Apache Common Log Format access logs, NASA KSC, Jul-Aug 1995",
                   "real; one format, 1995 URLs", "low (report 01 Apache_2k is an error log)", "include (small; licence is a grant, not SPDX: confirm)", 8),
    "clp_mongodb": A("https://zenodo.org/records/11075361", "CC-BY-4.0", "Zenodo record rights field (catalog.R6)", 1.59, 64.8,
                     "MongoDB JSON server logs (YCSB workloads A-E)", "real server, synthetic workload; JSON like the CLP JSON trio already in training",
                     "low (heldout_json is MongoDB sample documents, not logs)", "maybe (small cap)", 9),
    "zeek_iscx2017": A("https://huggingface.co/datasets/Zenodo-ML/Zeek-Flows-ISCX-IDS-2017", "CC-BY-4.0 (mirror of Zenodo 21469685); upstream CIC-IDS2017 has no licence text",
                       "card: 'Original License: cc-by-4.0'; unb.ca/cic: data 'publicly available for researchers'", 0.11, 1.2,
                       "Zeek conn / http / dns / ssl logs from CIC-IDS2017 pcaps", "real lab traffic; TSV, very repetitive (1.12M of 3.24M docs duplicate)",
                       "low (Zeek also in held-out otrf_security)", "maybe (upstream terms)", 10),
    "splunk_attack_data": A("https://github.com/splunk/attack_data", "Apache-2.0", "GitHub licence Apache-2.0; README 'Licensed under the Apache License, Version 2.0'", 9.0, None,
                            "Sysmon, Windows Security, CrowdStrike, cloud logs per ATT&CK technique (Git LFS)", "real lab attack simulations; Windows-heavy",
                            "medium: Windows / Sysmon also in held-out otrf_security", "maybe (subset <= 2 GB)", 11),
    "ctu_hornet65": A("https://zenodo.org/records/13920267", "CC-BY-4.0", "Zenodo record rights field (catalog.R6)", 2.11, None,
                      "Zeek logs of 9 SSH honeypots, 65 days", "real internet traffic; Zeek TSV only", "low-medium: honeypot type held out (but these are Zeek, not shell sessions)",
                      "maybe", 12),
    "clarknet_http": A("https://ita.ee.lbl.gov/html/contrib/ClarkNet-HTTP.html", "redistribution grant (no SPDX licence)", "ITA trace page: 'may be freely redistributed'", 0.042, 0.33,
                       "Common Log Format access logs of an ISP, Aug-Sep 1995", "real; same format as NASA-HTTP", "low", "maybe", 13),
    "lanl_unified_2017": A("https://csr.lanl.gov/data/2017/", "CC0-1.0", "page: 'Los Alamos National Laboratory has waived all copyright ...'", None, None,
                           "Windows host event logs (JSON, 90 days) + netflow (CSV)", "real enterprise network, anonymised ids", "low",
                           "maybe (download form asks for an email and intended use: needs the user)", 14),
    "lanl_cyber1_2015": A("https://csr.lanl.gov/data/cyber1/", "CC0-1.0", "page: 'Los Alamos National Laboratory has waived all copyright'", 12.0, None,
                          "auth / process / flow / DNS events as CSV, 58 days", "real but anonymised CSV tuples; little format diversity", "low",
                          "maybe (same download form)", 15),
    "zanbil_access": A("https://doi.org/10.7910/DVN/3QBYB5", "CC0-1.0", "Dataverse API latestVersion.license = 'CC0 1.0'", 0.27, 3.3,
                       "nginx access logs of an Iranian e-commerce site, Jan 2019", "real; client IPs not anonymised (PII)", "low",
                       "maybe (guestbook download; real IPs)", 16),
    "security_small": A("catalog.R6 (6 HF repos)", "mixed: CC-BY-4.0 / Apache-2.0 / CC-BY-SA-4.0 / MIT per repo", "card tags per repo", 0.017, 0.07,
                        "Cowrie, CloudTrail, nginx attack logs, strace", "small mix", "Cowrie = held-out honeypot type", "exclude as is (only its permissive non-Cowrie repos could go in)", 0),
    "synthetic_oss": A("local runs of Apache / BSD / PostgreSQL-licensed servers", "our own output", "n/a", None, None,
                       "Hadoop / Spark / ZooKeeper / Kafka / Postgres / nginx / OpenSearch / kind k8s logs under test workloads",
                       "real software, synthetic workloads; few hundred templates per system; failures only if injected", "low",
                       "maybe later (2-4 days of work; see the report)", 0),
    "loghub": A("https://github.com/logpai/loghub ; https://zenodo.org/records/8196385", "research / academic only (Zenodo field says CC-BY-4.0, LICENSE file restricts)",
                "LICENSE: 'freely available for research or academic work'", 6.0, 77.0, "16 systems (HDFS, BGL, Linux, Apache, OpenSSH, ...)", "real",
                "high: report 01 benchmark (Apache_2k, HDFS_2k, Linux_2k, OpenSSH_2k)", "exclude", 0),
    "loghub_2": A("https://github.com/logpai/loghub-2.0", "research / academic only", "LICENSE: 'freely available for research or academic work'", None, None,
                  "14 Loghub systems, labelled", "real", "high (Loghub)", "exclude", 0),
    "loghub_hf_reuploads": A("e.g. huggingface.co/datasets/YvanCarre/Loghub_dataset (MIT tag), vaibhav2507/hdfs-logs, vaibhav2507/bgl-logs (Apache tag)",
                             "re-tagged copies of Loghub", "the uploader cannot relicense Loghub", None, None, "Loghub HDFS / BGL", "real", "high", "exclude", 0),
    "loghub_upstreams": A("usenix.org/cfdr-data (BGL, Thunderbird, Spirit, Liberty), usrc.lanl.gov (LANL HPC)", "no licence", "CFDR: access for 'CFDR users', acknowledgement requested",
                          None, None, "HPC RAS / syslog", "real", "high (Loghub sources)", "exclude", 0),
    "ait_lds": A("https://zenodo.org/records/4264796 ; https://zenodo.org/records/5789064", "CC-BY-NC-SA-4.0", "Zenodo record rights field", 137.0, None,
                 "Apache, auth, syslog, audit, DNS, VPN, Suricata, exim", "realistic testbed", "medium", "exclude (non-commercial)", 0),
    "ghalogs": A("https://zenodo.org/records/10154920", "CC-BY-SA-4.0", "Zenodo record rights field", 143.0, None, "GitHub Actions run logs, 513k runs",
                 "real CI", "low", "exclude (share-alike; licenses.py PERMISSIVE has no cc-by-sa; logs of third-party repos)", 0),
    "elastic_integrations": A("https://github.com/elastic/integrations", "Elastic License 2.0", "GitHub licence NOASSERTION; repo LICENSE.txt is Elastic License 2.0", None, None,
                              "sample logs of hundreds of products", "real samples", "medium", "exclude (not permissive)", 0),
    "vector_tests": A("https://github.com/vectordotdev/vector", "MPL-2.0", "GitHub licence", None, None, "test fixtures", "-", "-", "exclude (MPL not in PERMISSIVE)", 0),
    "evtx_attack_samples": A("https://github.com/sbousseaden/EVTX-ATTACK-SAMPLES", "GPL-3.0", "GitHub licence", None, None, "Windows EVTX", "real", "medium", "exclude", 0),
    "synthetic_syslog_1b": A("https://huggingface.co/datasets/vulcansiem/synthetic-syslog-1B", "MIT", "card license field", 14.9, None,
                             "programmatic RFC 5424 syslog (sshd, kernel, nginx, cron, sudo)", "generator output: low realism, few templates", "low",
                             "exclude (low value)", 0),
    "small_fixtures": A("open-telemetry/opentelemetry-collector-contrib (Apache-2.0), tstack/lnav (BSD-2-Clause), fluent/fluent-bit (Apache-2.0)",
                        "Apache-2.0 / BSD-2-Clause", "GitHub licences", 0.003, 0.003, "receiver / parser test logs", "real-format samples", "low",
                        "maybe (under 3 MB in all: negligible)", 0),
}


# existing SYSLOG_TRAIN tokens (training split, tokens/qwen3_min_tokonly, counted 2026-12-08) for the mix arithmetic
CURRENT_TRAIN_TOKENS = {"rcaeval": 24.61e9, "freellms_honeypot": 22.86e9, "clp_cockroachdb": 3.91e9, "lo2v2_logs": 3.70e9,
                        "clp_elasticsearch": 2.82e9, "anomod": 1.18e9, "clp_spark_events": 0.66e9, "otel_demo": 0.51e9,
                        "trainticket_anomalies": 0.42e9, "azure_sentinel_samples": 0.20e9, "logchunks": 0.069e9,
                        "webserver_logs_id": 0.061e9, "edr_telemetry": 0.029e9}
HEAL_TOKENS, SYSLOG_SHARE, NEW_SHARE = 4.0e9, 0.10, 0.14  # v14-size heal; current and proposed syslog share
PROPOSED = ["clp_openstack", "pkgforge_logs", "clp_hadoop_part1", "cam_lds", "multisource_openstack", "witfoo_syslog", "beats_fixtures", "nasa_http"]


def merge():
    out = {"audit": AUDIT, "measured": {}}
    for f in sorted(RES.glob("*.json")):
        out["measured"][f.stem] = json.loads(f.read_text())
    m = out["measured"]
    n_old, n_new = len(CURRENT_TRAIN_TOKENS), len(CURRENT_TRAIN_TOKENS) + len(PROPOSED)
    per_old = HEAL_TOKENS * SYSLOG_SHARE / n_old
    per_new = HEAL_TOKENS * NEW_SHARE / n_new
    est = {}
    for s in PROPOSED:
        r = m.get(s, {})
        est[s] = r.get("train_tokens") or r.get("est_tokens_raw")
    out["mix"] = dict(heal_tokens=HEAL_TOKENS, syslog_share_now=SYSLOG_SHARE, syslog_share_proposed=NEW_SHARE, per_source_now=per_old,
                      per_source_proposed=per_new, proposed_sources=PROPOSED, est_tokens=est,
                      new_sources_tokens_in_heal=sum(min(per_new, e or per_new) for e in est.values()))
    (HERE / "results" / "syslog_candidates.json").write_text(json.dumps(out, indent=1, default=int) + "\n")
    rows = ["| Source | Files / members | Compressed GB | Raw GB | bytes/tok | Tokens (B) | Sample fingerprints | Overlap hits |",
            "|---|---|---|---|---|---|---|---|"]
    for s, r in sorted(m.items(), key=lambda kv: -(kv[1].get("train_tokens") or kv[1].get("est_tokens_raw") or 0)):
        tokn = r.get("train_tokens") or r.get("est_tokens_raw") or 0
        files = f"{r['docs']:,} docs (tokenized)" if r.get("tokenized") else f"{r['files']:,} / {r['members']:,}"
        comp = f"{r['compressed_bytes'] / 1e9:.2f}" if "compressed_bytes" in r else "-"
        hits = ", ".join(f"{k.split(':', 1)[1] if k.startswith('heldout') else k.split(':')[-1]} {v}" for k, v in r["overlap"]["hits"].items()) or "none"
        rows.append(f"| {s} | {files} | {comp} | {r['raw_bytes'] / 1e9:.2f} | {r['bytes_per_token']:.2f} | {tokn / 1e9:.3f} | "
                    f"{r['overlap']['sample_fingerprints']:,} | {hits} |")
    md = HERE / "results" / "syslog_candidates.md"
    t = md.read_text()
    a, b = t.index("<!-- measured:start -->"), t.index("<!-- measured:end -->")
    md.write_text(t[:a] + "<!-- measured:start -->\n" + "\n".join(rows) + "\n" + t[b:])
    print("merged", len(m), "measured sources,", len(AUDIT), "audited")
    print(json.dumps(out["mix"], indent=1, default=int))


if __name__ == "__main__":
    main()
