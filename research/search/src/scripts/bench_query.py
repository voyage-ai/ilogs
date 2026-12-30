"""Query latency benchmark, same queries (results/queries.json) for every engine, index and mode.

Engines: igm (infini-gram mini's pybind engine, sdsl csa_wt<wt_huff<rrr_vector<127>>,32,64>) and ilogs (ours, ilogs_search/).
Modes:   ram  = index loaded into process memory (igm load_to_ram=True; ilogs reads its files into RAM)
         mmap = index mmapped from local NVMe, page cache warm (after one untimed pass over the queries)
         cold = index mmapped, every index file unmapped (madvise DONTNEED on its mappings) and dropped from the page cache
                (posix_fadvise DONTNEED) before each timed call,
                so every page touched is read from the NVMe; this is the setting of the infini-gram mini paper (index on SSD)
Measured per query (wall time of the engine call from Python, seconds; one call per query, mean and median over 100 queries):
  count(q); snippet(q, ctx) = find the occurrence range, then document id, metadata and +-ctx bytes around the first occurrence;
  snip10(q) = snippets (ctx 100) of up to 10 occurrences (the first rows of each shard's range).
With --fast (ilogs v2), count = count_fast and the snippet calls go through snippets(q, k, ctx): backward search that
stops once few rows remain and checks the rest of the query against the stored text.
Writes results/query/<engine>_<set>_<mode>.json.
"""

import argparse, ctypes, glob, json, os, statistics, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
IGM_ENGINE = "/data20/chandan.singh/fast-search/src/infini-gram-mini/engine/src"
COUNT_LENS = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]
SNIP_LENS = [5, 10, 20, 50, 100]
CTX = [50, 500]


class IGM:
    def __init__(self, index_dir, mode):
        sys.path.insert(0, IGM_ENGINE)
        import cpp_engine

        self.e = cpp_engine.Engine([index_dir], mode == "ram", True)
        self.files = [os.path.join(index_dir, f) for f in ("data.fm9", "meta.fm9", "data_offset", "meta_offset")]

    def count(self, q):
        return self.e.count(q).count

    def find(self, q):
        return [tuple(x) for x in self.e.find(q).segment_by_shard]

    def snippet(self, s, rank, qlen, ctx):
        d = self.e.get_doc_by_rank(s, rank, qlen, ctx)
        # pybind decodes to str; a window that cuts a UTF-8 character fails here, after the C++ work (as engine.py)
        try:
            text = d.text
        except UnicodeDecodeError:
            text = None
        return d.doc_ix, text, d.needle_offset, d.metadata


class InfiniGram:
    """infini-gram (the pip package as it is, GPT-2 tokens): finds a string where the logs have the tokens it has alone.
    The tokens of the queries are made by prepare(), so that they are not in the times."""

    def __init__(self, index_dir, mode):
        from infini_gram.engine import InfiniGramEngine
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained("gpt2", add_bos_token=False, add_eos_token=False)
        self.e = InfiniGramEngine(
            index_dir=index_dir, eos_token_id=50256, version=4, token_dtype="u16", load_to_ram=mode == "ram"
        )
        self.files = [os.path.join(index_dir, f) for f in ("tokenized.0", "table.0", "offset.0")]

    def prepare(self, qs):
        self.ids = {q: self.tok.encode(q) for q in qs}

    def count(self, q):
        return self.e.count(self.ids[q])["count"]

    def find(self, q):
        return [tuple(x) for x in self.e.find(self.ids[q])["segment_by_shard"]]

    def snippet(self, s, rank, qlen, ctx):  # ctx in bytes: about 4 a token
        d = self.e.engine.get_doc_by_rank_2(s, rank, 1, ctx // 4)
        return d.doc_ix, d.token_ids, d.needle_offset, d.metadata


class Ilogs:
    fast = False

    def __init__(self, index_dir, mode):
        sys.path.insert(0, os.path.join(HERE, "..", "ilogs_search", os.environ.get("ILOGS_BUILD", "build")))
        import ilogs_search

        self.e = ilogs_search.Index(index_dir, mode == "ram")
        self.files = (
            self.e.files()
            if hasattr(self.e, "files")
            else sorted(glob.glob(os.path.join(index_dir, "**", "*.bin"), recursive=True))
        )

    def count(self, q):
        if not self.fast:
            return self.e.count(q.encode())
        f = (
            getattr(self.e, "count_il", None) or self.e.count_fast
        )  # v3: interleaved shards; v2: early verification only
        return f(q.encode())

    def find(self, q):
        return self.e.find(q.encode())

    def snippets(self, q, k, ctx):  # early-verification search, then up to k snippets (ilogs >= v2)
        return self.e.snippets(q.encode(), k, ctx)[1]

    def snippet(self, s, rank, qlen, ctx):
        doc, text, off, meta = self.e.snippet(s, rank, qlen, ctx)
        return doc, text, off, meta


_LIBC = ctypes.CDLL("libc.so.6", use_errno=True)
_LIBC.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
MADV_DONTNEED = 4


def evict(files):
    """Drop the index from memory: unmap the pages of every mapping of these files in this process (fadvise alone cannot
    drop pages that are mapped), then drop them from the page cache."""
    real = {os.path.realpath(f) for f in files}
    with open("/proc/self/maps") as m:
        for line in m:
            parts = line.split()
            if len(parts) >= 6 and parts[5] in real:
                lo, hi = (int(x, 16) for x in parts[0].split("-"))
                _LIBC.madvise(lo, hi - lo, MADV_DONTNEED)
    for f in files:
        fd = os.open(f, os.O_RDONLY)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd)


def timed(fn, files, cold):
    if cold:
        evict(files)
    t = time.perf_counter()
    r = fn()
    return time.perf_counter() - t, r


def summary(ts):
    return {
        "mean": statistics.mean(ts),
        "median": statistics.median(ts),
        "p90": sorted(ts)[int(0.9 * len(ts))],
        "n": len(ts),
    }


def run(eng, queries, cold, nq=100, squeries=None):
    queries = {L: qs[:nq] for L, qs in queries.items()}
    squeries = {
        L: qs[:nq] for L, qs in (squeries or queries).items()
    }  # snippets: other queries, so counts warm nothing
    out = {"count": {}, "snippet": {}, "snip10": {}, "counts": {}}
    for L in COUNT_LENS:
        qs = queries[str(L)]
        ts, cs = [], []
        for q in qs:
            t, c = timed(lambda: eng.count(q), eng.files, cold)
            ts.append(t)
            cs.append(c)
        out["count"][L] = summary(ts)
        out["counts"][L] = cs
    for ctx in CTX:
        for L in SNIP_LENS:
            ts = []
            for q in squeries[str(L)]:

                def f():
                    if getattr(eng, "fast", False):
                        return eng.snippets(q, 1, ctx)
                    segs = eng.find(q)
                    s = next((i for i, (lo, hi) in enumerate(segs) if hi > lo), None)
                    return None if s is None else eng.snippet(s, segs[s][0], len(q.encode()), ctx)

                t, _ = timed(f, eng.files, cold)
                ts.append(t)
            out["snippet"][f"{L}_{ctx}"] = summary(ts)
    for L in SNIP_LENS:
        ts = []
        for q in squeries[str(L)]:

            def f():
                if getattr(eng, "fast", False):
                    return eng.snippets(q, 10, 100)
                rows = [(s, r) for s, (lo, hi) in enumerate(eng.find(q)) for r in range(lo, min(hi, lo + 10))]
                pick = rows[:: max(1, len(rows) // 10)][:10]  # first rows of every shard, up to 10 occurrences
                return [eng.snippet(s, r, len(q.encode()), 100) for s, r in pick]

            t, _ = timed(f, eng.files, cold)
            ts.append(t)
        out["snip10"][L] = summary(ts)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["igm", "ilogs"], required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--set", required=True)
    ap.add_argument("--mode", choices=["ram", "mmap", "cold"], required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--queries", default=os.path.join(HERE, "..", "results", "queries.json"))
    ap.add_argument("--snip_queries", default="", help="separate queries for the snippet timings (default: --queries)")
    ap.add_argument("--nq", type=int, default=100, help="first N queries per length (fewer for slow cold runs)")
    ap.add_argument(
        "--fast", action="store_true", help="ilogs: count_fast and snippets() (early verification in the text)"
    )
    a = ap.parse_args()
    queries = json.load(open(a.queries))
    sq = json.load(open(a.snip_queries)) if a.snip_queries else None
    t = time.perf_counter()
    eng = (IGM if a.engine == "igm" else Ilogs)(a.index, a.mode)
    eng.fast = a.fast
    load_s = time.perf_counter() - t
    if a.mode == "mmap":
        run(eng, queries, False, a.nq, sq)  # warm the page cache
    res = run(eng, queries, a.mode == "cold", a.nq, sq)
    res.update(
        engine=a.engine + a.tag,
        set=a.set,
        mode=a.mode,
        nq=a.nq,
        load_s=load_s,
        host=os.uname().nodename,
        index_bytes=sum(os.path.getsize(f) for f in eng.files),
        date=time.strftime("%Y-%m-%d %H:%M"),
    )
    os.makedirs(os.path.join(HERE, "..", "results", "query"), exist_ok=True)
    p = os.path.join(HERE, "..", "results", "query", f"{a.engine}{a.tag}_{a.set}_{a.mode}.json")
    json.dump(res, open(p, "w"), indent=1)
    print(
        p,
        "load",
        round(load_s, 2),
        {L: round(v["mean"] * 1e3, 3) for L, v in res["count"].items()},
        {k: round(v["mean"] * 1e3, 3) for k, v in res["snippet"].items()},
    )


if __name__ == "__main__":
    main()
