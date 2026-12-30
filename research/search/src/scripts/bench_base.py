"""Baselines on the agent logs: the same strings asked of every engine (results/agent/base/<engine>.json; no query text in the results).
  bench_base.py queries OUTDIR                     1,000 plain searches of agents and 1,000 strings of queries_report.json -> OUTDIR/q.bin, q.json
  bench_base.py lines PREP OUTDIR N                the events, one per line, in N files (order = document order) for rg and duckdb
  bench_base.py ilogs INDEX OUTDIR OUT | rg LINES OUTDIR OUT NQ | duckdb LINES OUTDIR OUT NQ | tantivy LINES OUTDIR OUT DIR"""
import glob, json, os, random, struct, subprocess, sys, time
H = os.path.dirname(os.path.abspath(__file__)); D = "/data20/chandan.singh/fast-search/data/alog/"
T = time.perf_counter


def qs(d):
    return [x["q"] for x in json.load(open(d + "/q.json"))]


def save(out, meta, rows):
    json.dump({**meta, "rows": rows}, open(out, "w")); v = sorted(r["events_s"] for r in rows if r.get("events_s") is not None)
    print(meta["engine"], len(v), "queries, events + newest 10: median %.6f s p99 %.6f s" % (v[len(v) // 2], v[int(.99 * len(v))]), {k: v for k, v in meta.items() if k not in ("engine", "cold_s")}, flush=True)


def cold(files, run, qs, n=20):  # seconds per query with the files dropped from memory before each
    sys.path.insert(0, H); from bench_query import evict
    v = []
    for q in qs[:n]: evict(files); t = T(); run(q); v.append(T() - t)
    return v


def lines_table(f):
    import pyarrow as pa
    L = [x.decode("utf-8", "replace") for x in open(f, "rb").read().split(b"\n")[:-1]]
    return pa.table({"i": pa.array(range(len(L)), pa.int64()), "t": pa.array(L, pa.large_string())})


def main():
    m = sys.argv[1]
    if m == "queries":
        r = random.Random(9); g = [x for x in json.load(open(D + "queries_grep.json")) if x["cls"] == "plain" and "\n" not in x["q"] and x["q"].strip()]; s = [x for x in json.load(open(D + "queries_report.json")) if x["cls"] != "miss"]
        o = [{"set": "agent searches", "q": x["q"]} for x in r.sample(g, 1000)] + [{"set": "test strings", "q": x["q"]} for x in r.sample(s, 1000)]; r.shuffle(o)
        json.dump(o, open(sys.argv[2] + "/q.json", "w"))
        with open(sys.argv[2] + "/q.bin", "wb") as f:
            for x in o: b = x["q"].encode(); f.write(struct.pack("<I", len(b)) + b)
    # DIR OUT: place of every test string in queries_report.json, in order (no text), so that counts of all engines are
    # over the same strings
    elif m == "index":
        at = {}
        for i, x in enumerate(json.load(open(D + "queries_report.json"))): at.setdefault(x["q"], i) if x["cls"] != "miss" else None
        json.dump([at[x["q"]] for x in json.load(open(sys.argv[2] + "/q.json")) if x["set"] == "test strings"], open(sys.argv[3], "w"))
    elif m == "lines":
        fs = sorted(glob.glob(sys.argv[2] + "/*.text")); n = int(sys.argv[4]); tot = sum(map(os.path.getsize, fs)); per = tot // n + 1; k = 0; o = open(f"{sys.argv[3]}/l{k:03d}.txt", "wb"); w = 0
        for f in fs:
            for p in open(f, "rb").read().split(b"\xff")[1:]:
                if w > per: o.close(); k += 1; w = 0; o = open(f"{sys.argv[3]}/l{k:03d}.txt", "wb")
                o.write(p.replace(b"\n", b" ") + b"\n"); w += len(p) + 1
        o.close(); print("files", k + 1)
    elif m == "ilogs":
        sys.path.insert(0, os.path.join(H, "..", "ilogs_search", os.environ["ILOGS_BUILD"])); import ilogs_search
        ix = ilogs_search.Index(sys.argv[2], True); rows = []
        for q in qs(sys.argv[3]):
            q = q.encode(); t = T(); c = ix.count_il(q); a = T(); e = ix.events(q, 1000000, 10); b = T(); rows.append({"count_s": a - t, "events_s": b - a, "events": int(e[1]), "top": [int(x) for x in e[2]], "occ": int(c)})
        save(sys.argv[4], {"engine": "ilogs", "bytes": sum(map(os.path.getsize, ix.files()))}, rows)
    # INDEX OUTDIR OUT NQ: count; then every match fetched to learn its event (the engine has no other way), at most 20
    # s per string
    elif m in ("igm", "infinigram"):
        sys.path.insert(0, H); from bench_query import IGM, InfiniGram
        e = (IGM if m == "igm" else InfiniGram)(sys.argv[2], "ram"); rows = []
        if m == "infinigram": e.prepare(qs(sys.argv[3]))
        for i, q in enumerate(qs(sys.argv[3])):
            t = T(); c = e.count(q); a = T() - t; r = {"count_s": a, "events_s": None, "events": None, "occ": int(c)}
            if i < int(sys.argv[5]):
                t = T(); d, done, L = set(), True, len(q.encode())
                for s, (lo, hi) in enumerate(e.find(q)):
                    for k in range(lo, hi):
                        d.add(e.snippet(s, k, L, 0)[0])
                        if T() - t > 20: done = False; break
                top = sorted(d, reverse=True)[:10]; r.update(events_s=T() - t, events=len(d) if done else -1)
            rows.append(r)
        save(sys.argv[4], {"engine": m, "bytes": sum(map(os.path.getsize, e.files))}, rows)
    # LINES OUTDIR OUT: rg and grep on files dropped from memory before each search, the first 20 and 5 test strings
    elif m == "cold":
        fs = sorted(glob.glob(sys.argv[2] + "/*")); st = [x["q"] for x in json.load(open(sys.argv[3] + "/q.json")) if x["set"] == "test strings"]; os.sync(); env = {**os.environ, "LC_ALL": "C"}
        r = {"rg": cold(fs, lambda q: subprocess.run(["rg", "-c", "-F", "-a", "--no-filename", "--no-config", "-j", "128", "--", q, sys.argv[2]], capture_output=True), st),
             "grep": cold(fs, lambda q: subprocess.run(["grep", "-c", "-F", "-a", "-h", "--", q] + fs, capture_output=True, env=env), st, 5)}
        json.dump(r, open(sys.argv[4], "w")); print({k: sorted(v)[len(v) // 2] for k, v in r.items()})
    elif m == "rg":
        rows = []
        for q in qs(sys.argv[3])[:int(sys.argv[5])]:
            t = T(); r = subprocess.run(["rg", "-c", "-F", "-a", "--no-filename", "--no-config", "-j", "128", "--", q, sys.argv[2]], capture_output=True, text=True); rows.append({"events_s": T() - t, "events": sum(map(int, r.stdout.split()))})
        save(sys.argv[4], {"engine": "ripgrep", "build_s": 0, "bytes": sum(map(os.path.getsize, glob.glob(sys.argv[2] + "/*")))}, rows)
    # one process of GNU grep, as typed on a command line: matching events only (grep has no newest first)
    elif m == "grep":
        rows, fs, env = [], sorted(glob.glob(sys.argv[2] + "/*")), {**os.environ, "LC_ALL": "C"}
        for q in qs(sys.argv[3])[:int(sys.argv[5])]:
            t = T(); r = subprocess.run(["grep", "-c", "-F", "-a", "-h", "--", q] + fs, capture_output=True, text=True, env=env); rows.append({"events_s": T() - t, "events": sum(map(int, r.stdout.split()))})
        save(sys.argv[4], {"engine": "grep", "build_s": 0, "bytes": sum(map(os.path.getsize, fs))}, rows)
    elif m == "duckdb":
        import duckdb
        t = T(); c = duckdb.connect(); c.execute("set threads=128"); c.execute("set preserve_insertion_order=true")
        fs = sorted(glob.glob(sys.argv[2] + "/*")); c.execute("create table e (id bigint, t varchar)"); import pyarrow as pa; from concurrent.futures import ProcessPoolExecutor
        off = 0
        # lines split outside the engine, handed over as Arrow tables, in document order
        with ProcessPoolExecutor(32) as ex:
            for a in ex.map(lines_table, fs): c.register("a", a); c.execute("insert into e select i + ?, t from a", [off]); c.unregister("a"); off += a.num_rows; b = T() - t
        rows = []
        for q in qs(sys.argv[3])[:int(sys.argv[5])]:
            t = T(); n = c.execute("select count(*) from e where contains(t, ?)", [q]).fetchone()[0]; a = T(); c.execute("select id from e where contains(t, ?) order by id desc limit 10", [q]).fetchall(); rows.append({"count_s": a - t, "events_s": T() - t, "newest_s": T() - a, "events": n})
        save(sys.argv[4], {"engine": "duckdb", "build_s": b, "bytes": int(c.execute("select sum(memory_usage_bytes) from duckdb_memory()").fetchone()[0])}, rows)
    elif m == "tantivy":
        import tantivy, re
        os.makedirs(sys.argv[5], exist_ok=True); sb = tantivy.SchemaBuilder(); sb.add_text_field("t", stored=False, index_option="position"); sb.add_integer_field("id", stored=True, fast=True, indexed=False); ix = tantivy.Index(sb.build(), path=sys.argv[5])
        t = T(); w = ix.writer(heap_size=64_000_000_000, num_threads=64); i = 0
        for f in sorted(glob.glob(sys.argv[2] + "/*")):
            for l in open(f, "rb"): w.add_document(tantivy.Document(t=l[:-1].decode("utf-8", "replace"), id=i)); i += 1
        w.commit(); w.wait_merging_threads(); b = T() - t; ix.reload(); s = ix.searcher(); rows = []
        sz = sum(os.path.getsize(os.path.join(p, f)) for p, _, fs in os.walk(sys.argv[5]) for f in fs); subprocess.run(f"cat {sys.argv[5]}/* > /dev/null", shell=True)
        for q in qs(sys.argv[3]):
            k = " ".join(re.findall(r"[^\W_]+", q))
            if not k: rows.append({"events_s": None, "events": None}); continue
            p = ix.parse_query('"' + k + '"', ["t"]); t = T(); r = s.search(p, 10, count=True, order_by_field="id"); top = [s.doc(a)["id"][0] for _, a in r.hits]; rows.append({"events_s": T() - t, "events": r.count, "top": top})
        os.sync(); fl = [os.path.join(p, f) for p, _, fs in os.walk(sys.argv[5]) for f in fs]
        def one(q):
            k = " ".join(re.findall(r"[^\W_]+", q))
            if k: s.search(ix.parse_query('"' + k + '"', ["t"]), 10, count=True, order_by_field="id")
        cs = cold(fl, one, [x["q"] for x in json.load(open(sys.argv[3] + "/q.json")) if x["set"] == "test strings"], 100)
        save(sys.argv[4], {"engine": "tantivy", "build_s": b, "bytes": sz, "segments": s.num_segments, "cold_s": cs}, rows)


main()
