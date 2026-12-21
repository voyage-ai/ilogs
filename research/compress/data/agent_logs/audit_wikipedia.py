"""Audit: is there Wikipedia text in the FineWeb-Edu training source (report 02 Sec. 3.6)? enwik8, a report 01 test set, is Wikipedia.

Reads the kept pages (sessions/fineweb_edu, after build.py's URL filter) and counts
  - pages whose URL host contains "wiki" or "pedia" (by host), and whether build.WIKI_URL would drop them (it should have);
  - pages whose text carries Wikipedia markers: "From Wikipedia, the free encyclopedia", "This article uses material from the
    Wikipedia article", "Retrieved from https://en.wikipedia", links to wikipedia.org/wiki/, or Wikipedia's CC BY-SA licence note;
  - for every flagged page, whether it is still in the training data (not dropped by eval_overlap.py as overlapping enwik8 or
    another report 01 evaluation file), via the docs index of tokens/qwen3_min (flag eval_overlap in data.py).
Output: data/agent_logs/results/wikipedia_audit.json (counts, top hosts, up to 20 flagged URLs per kind; no page text).
Run: .venv/bin/python data/agent_logs/audit_wikipedia.py [--procs 32] [--v6]
--v6 (mix v6, 2026-12-13): also scans the sources new in mix v6 (catalog.TRAIN_V6 agent sources, whose training documents are those
with tokens in tokens/qwen3_zip32; code_python2 and multiling_fw2b in tokens/qwen3_min) for the same markers and writes per source
counts by marker and training status under "v6_sources" (the FineWeb-Edu keys above are unchanged).
"""
import argparse, collections, glob, json, re, sys
from multiprocessing import Pool
from pathlib import Path

import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build import WIKI_URL  # noqa: E402

SESS = Path("/data20/chandan.singh/data/agent_logs/sessions/fineweb_edu")
OUT = HERE / "results" / "wikipedia_audit.json"
HOST = re.compile(r"^https?://([^/]+)", re.I)
MARKERS = {
    "from_wikipedia": re.compile(r"From Wikipedia, the free encyclopedia", re.I),
    "uses_material": re.compile(r"(uses|contains) material from the Wikipedia article", re.I),
    "retrieved_from": re.compile(r"Retrieved from \"?https?://\w+\.wikipedia\.org", re.I),
    "wiki_link": re.compile(r"\bwikipedia\.org/wiki/", re.I),
    "other_attribution": re.compile(r"content from Wikipedia|from the Wikipedia article|Wikipedia contributors", re.I),
    "licence_note": re.compile(r"Wikipedia[^.\n]{0,80}Creative Commons Attribution-ShareAlike|licensed under CC BY-SA[^.\n]{0,60}Wikipedia", re.I),
}


def scan(f):
    hosts, flagged = collections.Counter(), []
    n, stem = 0, Path(f).stem
    for b in pq.ParquetFile(f).iter_batches(batch_size=2048, columns=["session_id", "text", "meta"]):
        for sid, text, meta in zip(*(b.column(c).to_pylist() for c in ("session_id", "text", "meta"))):
            row = n; n += 1
            url = json.loads(meta).get("url") or ""
            m = HOST.match(url); host = m.group(1).lower() if m else ""
            kinds = [k for k, rx in MARKERS.items() if rx.search(text)]
            if "wiki" in host or "pedia" in host:
                hosts[host] += 1
                kinds.append("host")
            if WIKI_URL.search(url):
                kinds.append("url_filter_miss")
            if kinds:
                flagged.append(((stem, row), url, kinds))
    return n, hosts, flagged


TOK = Path("/data20/chandan.singh/data/agent_logs/tokens")
V6_GENERAL = ["code_python2", "multiling_fw2b"]


def scan_v6(args):
    """One session shard of a mix v6 source: {marker: Counter(status)} with status train / validation / dropped / not_built."""
    import numpy as np
    src, f = args
    root = TOK / ("qwen3_min" if src in V6_GENERAL else "qwen3_zip32") / src
    dfile = root / (Path(f).stem + ".docs.npy")
    st = {}
    if dfile.exists():
        d = np.load(dfile)
        st = {int(r): ("train" if sp == 0 else "validation") if n > 0 else "dropped" for r, n, sp in zip(d["row"], d["ntok"], d["split"])}
    out, n = collections.defaultdict(collections.Counter), 0
    for b in pq.ParquetFile(f).iter_batches(batch_size=256, columns=["text"]):
        for text in b.column("text").to_pylist():
            row = n; n += 1
            if row not in st:
                continue  # not chosen for the build
            for k, rx in MARKERS.items():
                if rx.search(text or ""):
                    out[k][st[row]] += 1
            out["docs"][st[row]] += 1
    return src, {k: dict(v) for k, v in out.items()}


def audit_v6(procs):
    import catalog
    srcs = list(catalog.TRAIN_V6) + V6_GENERAL
    jobs = [(s, f) for s in srcs for f in sorted(glob.glob(str(SESS.parent / s / "part-*.parquet")))]
    res = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    with Pool(procs) as p:
        for src, o in p.imap_unordered(scan_v6, sorted(jobs, key=lambda j: -Path(j[1]).stat().st_size)):
            for k, v in o.items():
                res[src][k].update(v)
    res = {s: {k: dict(v) for k, v in res[s].items()} for s in srcs}
    strong = [k for k in MARKERS if k != "wiki_link"]
    tot = {k: sum(r.get(k, {}).get("train", 0) for r in res.values()) for k in MARKERS}
    return dict(rule="markers as for FineWeb-Edu; train = document with tokens in the mix v6 build; wiki_link counts pages with any "
                     "wikipedia.org/wiki/ link (prepare_zip.DROP_TEXT drops agent documents with more than 3)",
                train_by_marker=tot, strong_marker_train_docs=sum(tot[k] for k in strong), sources=res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=32)
    ap.add_argument("--v6", action="store_true")
    a = ap.parse_args()
    files = sorted(glob.glob(str(SESS / "part-*.parquet")))
    n, hosts, flagged = 0, collections.Counter(), []
    with Pool(a.procs) as p:
        for k, h, fl in p.imap_unordered(scan, files):
            n += k; hosts.update(h); flagged += fl
    # which flagged pages are still in training: docs index row of the same shard, minus eval-overlap exclusions and duplicates
    import numpy as np
    tok = Path("/data20/chandan.singh/data/agent_logs/tokens/qwen3_min/fineweb_edu")
    excl = set(json.loads((HERE / "eval_overlap.json").read_text())["exclude_sha1"])
    idx = {}
    for d_f in sorted(tok.glob("part-*.docs.npy")):
        d = np.load(d_f)
        idx[d_f.name[:-len(".docs.npy")]] = {int(r): (int(h), int(sp)) for r, h, sp in zip(d["row"], d["sha1"], d["split"])}
    def status(key):
        h, sp = idx.get(key[0], {}).get(key[1], (None, None))
        if h is None:
            return "not_tokenized"
        if h in excl:
            return "dropped_eval_overlap"
        return "train" if sp == 0 else "validation"
    by_kind = collections.defaultdict(list)
    for key, url, kinds in flagged:
        st = status(key)
        for k in kinds:
            by_kind[k].append((key, url, st))
    res = dict(pages=n, flagged_pages=len(flagged), counts={k: len(v) for k, v in by_kind.items()},
               status_by_kind={k: dict(collections.Counter(st for _, _, st in v)) for k, v in by_kind.items()},
               wiki_hosts_top=hosts.most_common(300),
               examples_in_training={k: [u for _, u, st in v if st == "train"][:20] for k, v in by_kind.items()})
    if a.v6:
        res["v6_sources"] = audit_v6(a.procs)
        print("v6 sources, training documents by marker:", res["v6_sources"]["train_by_marker"])
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("pages", "flagged_pages", "counts", "status_by_kind")}, indent=1))
    print("top wiki-like hosts:", hosts.most_common(25))


if __name__ == "__main__":
    main()
