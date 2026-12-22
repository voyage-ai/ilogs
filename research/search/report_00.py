"""Render research/search/reports/00_plan.html: the plan for a search engine for agent logs with the features of turbopuffer
and much lower latency. Measured numbers come from results/ (report 01 runs); the rest is design. Rebuilds the reports index.
  .venv/bin/python report_00.py
"""
import html, json, os, subprocess, sys
from datetime import datetime
from zoneinfo import ZoneInfo

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from report_01 import green, number_links  # noqa: E402

RES = os.path.join(HERE, "results")
OUT = os.path.join(HERE, "reports", "00_plan.html")
ET = ZoneInfo("America/New_York")
E = html.escape
LENS = ["5", "10", "20", "50", "100", "200", "500", "1000"]


def jl(p):
    p = os.path.join(RES, p)
    return json.load(open(p)) if os.path.exists(p) else None


def count_ms(eng, mode):
    q = jl(f"query/{eng}_fwe_{mode}.json")
    if not q:
        return None
    ls = [L for L in LENS if L in q["count"]]
    return sum(q["count"][L]["mean"] for L in ls) / len(ls) * 1e3


def evidence():
    ev = {}
    ref = "igm_fin" if count_ms("igm_fin", "ram") else "igm"
    best = next((e for e in ("fsx_it5", "fsx_it4", "fsx_s2g") if count_ms(e, "ram")), None)
    ev["igm_ram"], ev["igm_cold"] = count_ms(ref, "ram"), count_ms(ref, "cold")
    ev["best"], ev["best_ram"], ev["best_cold"] = best, count_ms(best, "ram"), count_ms(best, "cold")
    lab = {m: jl(f"label/fwe_lab1g_{m}.json") for m in ("ram", "cold")}
    if lab["cold"]:
        t = lab["cold"]["time"]
        ev["lab_cold"] = sum(t[L]["all"]["mean"] for L in t) / sum(t[L]["sel"]["mean"] for L in t)
        ev["lab_frac"] = lab["cold"]["n_sel"] / lab["cold"]["n"]
        ev["lab_shards"] = (lab["cold"]["shards_sel"], lab["cold"]["shards"])
    z = jl("ztext/fwe_lab1g6.json") or {}
    if "3:16384:64" in z:
        e = z["3:16384:64"]
        ev["z_text"], ev["z_total"], ev["z_raw_total"] = e["text"]["ratio"], e["index_total"] / e["text"]["raw"], e["index_total_raw"] / e["text"]["raw"]
    return ev


# turbopuffer feature -> how this design provides it -> component -> phase (Sec. 5)
FEATURES = [
    ("Namespaces; documents with an id and typed attributes; schema inferred or declared",
     "Same model. A namespace is a prefix on object storage with a manifest listing its segments and schema.", "manifest", "P1"),
    ("upsert, patch, delete by id", "Appended to the namespace WAL; a segment keeps a deletion bitmap, and a patch writes a new attribute "
     "version that shadows the old one until compaction.", "WAL, segments", "P1"),
    ("delete_by_filter, patch_by_filter, conditional writes", "Filter evaluated at commit; one writer per namespace with group commit "
     "gives compare-and-set.", "WAL", "P2"),
    ("Copy and branch a namespace", "Segments are immutable, so a branch is a new manifest that points at the same files (constant time).",
     "manifest", "P2"),
    ("Attribute filters: Eq, In, Lt/Gt, And/Or/Not, array Contains", "Columnar attributes, roaring bitmaps for values with few distinct "
     "values, min/max per block for numbers and times; segments partitioned by tenant, time and labels are skipped whole.", "columns", "P1"),
    ("Glob, Regex, ContainsTokenSequence (phrase)", "Byte-level FM-index: exact count and positions of any byte string, no tokenizer, "
     "so code, paths, hashes and JSON keys match exactly. Regex: count each literal in the FM-index, start from the rarest, verify "
     "candidates in the text.", "FM-index", "P1"),
    ("Highlight", "Positions from the FM-index, text window read from the block store (report 01: tens of microseconds in RAM).",
     "FM-index, text blocks", "P1"),
    ("BM25 full text: tokenizer, stemming, stop words, k1/b", "Token inverted index per segment with block-max WAND (as in Lucene and "
     "tantivy; reusing tantivy is an option).", "inverted index", "P2"),
    ("Fuzzy (edit distance 1-2), ContainsAnyToken with prefix", "Levenshtein automaton over the segment's token dictionary (FST).",
     "inverted index", "P3"),
    ("Order by attribute, top_k, offset", "Sort keys in columns; time order comes from time-partitioned segments.", "columns", "P1"),
    ("aggregate_by, group_by (Count, Sum, Avg, Min, Max, percentiles, Distinct)", "Vectorized over the filtered bitmap of each segment, "
     "merged across segments. String counts per group from the FM-index when groups are partitions.", "columns, FM-index", "P2"),
    ("Multi-query with RRF; rerank", "Planner runs sub-queries on one manifest snapshot and fuses ranks.", "planner", "P2"),
    ("Vector ANN, exact kNN, several vector columns, sparse vectors", "Optional for logs: centroid index (IVF) with 1-bit codes on NVMe "
     "and an int8 rerank; exact kNN over a filtered bitmap; sparse vectors as weighted postings.", "vectors", "P3"),
    ("Strong and eventual consistency", "Strong: scan the unindexed WAL tail at memory speed (SIMD substring search) besides the segments. "
     "Eventual: the last manifest only.", "WAL tail scan", "P1"),
    ("Object storage as truth, NVMe and RAM caches", "Same: query nodes are stateless caches. Tier per segment: RAM (FM-index), NVMe "
     "(FM-index pages), object storage (block n-gram index and compressed blocks, Table 3).", "tiers", "P1-P2"),
    ("Export; encryption; self-hosting", "Segments use documented formats (columns as Parquet, text as zstd blocks); server-side "
     "encryption of the bucket; self-hosted by design.", "formats", "P2"),
]

TRADEOFFS = [
    ("Text and JSON only", "No images, audio or arbitrary binary blobs; tool outputs that are binary are stored as references. Every "
     "byte is UTF-8 text, so a byte-level index and byte compression fit."),
    ("Append-only, arriving in time order", "Logs are rarely edited; deletes are retention or privacy deletes, by filter. Segments can be "
     "immutable and time-partitioned, and most queries carry a time range that prunes segments."),
    ("Heavy repetition", "Every session repeats the system prompt and tool schemas; agents read the same files and get the same command "
     "output many times. Indexing each distinct block of content once, with reference counts, shrinks index and build."),
    ("Exact strings matter more than semantics", "Typical queries are error messages, file paths, function names, commit hashes, tool names "
     "and ids. Exact substring and regex search come first; BM25 second; vectors are optional."),
    ("Structure is known", "Sessions, events, roles, tool names, repos, agents and timestamps are fields, not free text. They become "
     "columns and partitions, so filters and group-bys never touch the text."),
    ("Seconds of staleness are fine", "Logs are queried after the fact; a new event searchable within a few seconds is enough, so writes "
     "can be batched (group commit) and indexes built in bulk."),
]

DECISIONS = [
    ("Source of truth", "Object storage (S3, GCS, MinIO, or a local directory) holding a WAL and immutable segments per namespace",
     "Local disks with replication", "Cheap and durable; query nodes become caches that can be added or lost (turbopuffer's design)."),
    ("Unit of indexing", "Segments partitioned by namespace, time and a few labels; 1-50 GB of distinct text each; small segments merged "
     "as they age (LSM)", "One index per namespace", "Time and label filters skip whole segments; builds are minutes per segment on CPU "
     "(report 01) and run in parallel."),
    ("Exact text index (hot)", "Byte-level FM-index: 4-ary wavelet tree, positions sampled in text order, 3-byte start table (report 01)",
     "Suffix array (8 bytes per text byte); trigram index plus scan", "Counts any string in microseconds whatever its frequency, gives "
     "positions for snippets, and needs no tokenizer."),
    ("Exact text index (cold, on object storage)", "Block n-gram index: for every 64 KB compressed block, which n-grams it contains; "
     "query = fetch posting lists, then fetch and scan candidate blocks", "FM-index read over object storage",
     "An FM-index query makes 50-100 dependent random reads; at 60-100 ms per object-storage GET that is seconds. The block index needs 2 "
     "rounds of parallel GETs (about 150-250 ms)."),
    ("Text storage", "Distinct content blocks stored once (content hash), zstd with trained dictionaries per field on 16-64 KB blocks; "
     "the ilogs LM coder for the archive only", "Raw text; whole-file zstd", "Snippets need random access; agent logs compress 4.3-8.1x "
     "with zstd as one stream but only 2.8-3.2x in 16 KB blocks without a dictionary (PairLogs and SWE-chat samples)."),
    ("Document granularity", "One document per event (message, tool call, tool result), session id as an attribute; counts reported "
     "per occurrence, per event and per session", "One document per session", "Events are the unit users filter and read; sessions are "
     "too long to return whole."),
    ("Attributes", "Columnar, per segment: roaring bitmaps, min/max per block, dictionary encoding", "Row store",
     "Filters and aggregations read only the columns they use."),
    ("Labels", "ilogs-classifier at ingest (931 MiB/s on 12 cores) writes labels as attributes; the most used labels partition segments",
     "Labels at query time", "A label filter then costs nothing: with 14% of FineWeb-Edu selected by quality score, counts were 2.4x faster cold."),
    ("Vectors", "Optional, small: 256 dimensions, 1-bit codes searched first, int8 rerank, centroid lists on NVMe", "Float32 HNSW in RAM",
     "Semantic search is secondary for logs; 1-bit codes are 32x smaller than float32."),
    ("Freshness", "Group commit to the WAL every ~100 ms; the unindexed tail is scanned (SIMD substring search, GB/s per core); segments "
     "built in bulk", "Index every write", "Building in bulk is far cheaper; the tail stays small."),
    ("API", "turbopuffer-shaped JSON over HTTP (write, query, filters, rank_by, aggregate_by), plus substring, regex, count and snippet "
     "operators", "A new API", "Clients port by changing a URL; the extra operators are what logs need."),
    ("Language", "Engine in Rust (server, write path, BM25 via tantivy, bitmaps via roaring-rs, columns and aggregations via arrow-rs / "
     "DataFusion, object storage via object_store, io_uring for cold reads), Python bindings with PyO3 and maturin; the FM-index core "
     "stays C++ behind a small FFI layer until a Rust port is measured to match it", "All C++ with pybind11; or a full Rust rewrite now",
     "Query time is memory and disk latency, not instructions: the same rank and popcount loops compile to near-identical code in either "
     "language, and a Python call costs ~0.2 microseconds with pybind11 or PyO3. Rust pays off in the parts not yet built (libraries "
     "exist for each), in a thread pool we control (sleeping OpenMP threads cost 0.1-0.3 ms per query in report 01), and in safe "
     "concurrency for a server. Porting the 1,500-line core is cheap if a measurement favors it."),
]

LEVERS = [
    ("Do less work: index each distinct block once", "Content hashing of large fields (tool outputs, file reads, prompts) before the "
     "segment build; reference counts keep per-event counts exact", "Index and build shrink by the repetition factor (to be measured on "
     "agent logs; system prompts and tool schemas repeat in every session)", "P1"),
    ("Do less work: skip segments", "Partitions by tenant, time and labels; min/max and bloom summaries per segment",
     "Proportional to selectivity: {lab}", "P1"),
    ("Fewer, larger segments in RAM", "One search per segment, no threads per query", "20-byte counts 32 to 13 microseconds on fresh queries (24 shards to 1)", "P1"),
    ("Fewer memory misses per query byte", "4-ary wavelet tree, text-order samples, delayed text check, 3-byte start table",
     "{best}", "done"),
    ("Huge pages for the RAM tier", "2 MB pages remove most TLB misses on random access over 50 GB", "Not measurable here (needs root); "
     "commonly 1.3-2x for random access", "P1"),
    ("Batch and interleave queries", "Many searches in flight per thread so their misses overlap", "fsx 270k counts/s on 128 threads vs "
     "29k for infini-gram mini (report 01 runs)", "done"),
    ("Cold from NVMe: parallel reads", "Request the pages of the next tree level for all open searches at once (io_uring)",
     "Up to 2x on wide ranges; plus the 2x fewer levels of the 4-ary tree", "P2"),
    ("Cold from object storage: 2 rounds", "Block n-gram index, parallel GETs, scan candidate blocks", "About 150-250 ms against 316 ms "
     "p50 published for turbopuffer's cold BM25 on 1M documents", "P2"),
    ("Plan regex by literal counts", "FM-index counts of each literal pick the rarest; only its matches are verified", "Avoids scans for "
     "most log regexes (they contain a literal)", "P1"),
    ("Cache answers", "Counts of frequent strings and recent queries per segment", "Microseconds to nanoseconds for repeated queries", "P2"),
    ("Faster builds", "Parallel suffix array or merging the suffix arrays of parts; dedupe first", "Single 46 GB segment from 22 min "
     "toward 5 min on 128 hardware threads", "P2"),
    ("Smaller text", "zstd blocks with dictionaries; LM coding for the archive", "{zstd}", "P1"),
]

def cite(text, q):
    return f'<a href="https://scholar.google.com/scholar?q={q.replace(" ", "+")}">{text}</a>'


SEM_ROWS = [
    ("Query vector from n-grams", "Mean of the stored embeddings of the query's dictionary n-grams (ilogs-classifier): microseconds, "
     "no model at query time", "Same; weight n-grams by IDF or center the means, or frequent n-grams dominate (hubness, " +
     cite("Radovanovi&cacute; et al., JMLR 2010", "Radovanovic hubs in space JMLR 2010") + ")", "keep"),
    ("Layer A: vocabulary graph", "Not in the first draft", "Nodes = the ~8M dictionary n-grams, edges = 16-32 embedding neighbors filtered "
     "by co-occurrence; global, 1-2 GB, in RAM. Expand the query to its 50-200 nearest n-grams, run WAND over the token postings with "
     "those weights, rerank 1-4k candidates with the exact score. The classifier score is linear in the mean of n-gram embeddings, so it "
     "is a sparse model and runs on the inverted index (as learned sparse retrieval: " + cite("SPLADE, Formal et al., SIGIR 2021",
     "SPLADE sparse lexical and expansion model SIGIR 2021") + "; " + cite("Seismic, Bruch et al., SIGIR 2024",
     "Efficient inverted indexes for approximate retrieval over learned sparse representations") + ")", "build first"),
    ("Layer B: document graph", "Seeds from the FM-index or BM25, then a precomputed event-to-event similarity graph, rescoring only the "
     "visited events (as " + cite("LADR, Kulkarni et al., SIGIR 2023", "Lexically accelerated dense retrieval") + "; " +
     cite("GAR, MacAvaney et al., CIKM 2022", "Adaptive re-ranking with a corpus graph") + ")", "Only if Layer A falls short. Nodes must "
     "be deduplicated event templates (otherwise an event's neighbors are its own copies); 1 hop, at most 2, read in one batch; built per "
     "segment with " + cite("NN-Descent (Dong et al., WWW 2011)", "Efficient k-nearest neighbor graph construction for generic similarity "
     "measures") + ", rebuilt at compaction; no edges across segments", "test"),
    ("Edges from log structure", "Tool call to its result, previous and next event, the same error string across sessions (exact, from the "
     "FM-index): free, and meaningful for agents", "Add a few such edges to Layer B", "test with B"),
    ("More like this event", "The event's neighbor list is stored at build time, so the answer is a lookup, with no search", "Agrees "
     "(this is the strongest use of a document graph)", "keep"),
    ("Baseline to beat", "HNSW, IVF with 1-bit codes", "A brute-force scan of 1-bit codes (" + cite("RaBitQ, Gao and Long, SIGMOD 2024",
     "RaBitQ quantizing high-dimensional vectors SIGMOD 2024") + ") after attribute filters: sequential, no build, may win at this scale; "
     "and IVF, whose cold cost is 1-2 rounds of reads whatever the query", "include"),
]

# brainstorm with a Fable 5.2 agent (Sec. 4.3): idea, mechanism, metric and estimated gain, engineering days, verdict
IDEAS = [
    ("1. NUMA binding", "The 100 GB index fits one of the two sockets' memory; bind query threads and memory to it (numactl); a "
     "replica per socket for throughput", "RAM latency 1.2-1.4x if half the lines are now remote", "&lt; 1", "done: count 28.9 to 22.9 &micro;s (report 01, it6)"),
    ("2. Page-cache hints on the cold path", "madvise(WILLNEED) on the pages of lo, hi and of every interleaved chunk before reading "
     "them: a CPU prefetch does nothing on a page that is not in memory, so cold reads now run one after another",
     "cold 1.3-1.8x at 5-20 bytes; cold parallelism for chunked search without threads", "0.5", "done: cold 5/10/20 bytes 1.7/1.7/1.3x faster (it6)"),
    ("3. Sampled k-gram hash table", "hash of the 16 (or 32) bytes at every 16th (32nd) text position, to that position; a pattern "
     "of at least K+s-1 bytes probes its s offsets at once, takes the smallest bucket and checks the text; large buckets fall back "
     "to the FM-index", "50-1000 bytes: RAM 42 to 1-2 &micro;s, cold 9-13 to 0.2-0.4 ms; +0.19-0.37x size. Same structure as "
     "the block n-gram index of the cold tier", "3-4", "done at 24 bytes (16 bytes: too many candidates on web text): 50-1000 bytes RAM 30-37 to 9-14 &micro;s, cold 9-13 to 0.5-1.0 ms; +0.38x size (it6). Exact counts check the candidates of all K probes, not only the smallest bucket"),
    ("4. Marks in the root line; 4-byte samples", "LF reads the root line of a row anyway: store its sampled bit and rank there; "
     "samples as position/32", "locate about 25% faster; -1.4 GB", "1.5", "after 3"),
    ("5. Skip table of frequent k-grams", "[lo, hi) of every 4- to 8-gram with at least 65,536 rows (about 90 MB, pinned): skips the "
     "widest backward steps, where lo and hi are on different pages", "5-20 bytes: 20-30% in RAM, 30-40% cold", "2", "done (v8): 376k strings, 32 MB, 1 s; 5/10 bytes 35% faster in RAM, 25-30% cold; down to 256 rows (v10, 21.9M strings, 2.1 GB): 5/10 bytes 1.3/2.3 &micro;s"),
    ("6. 16-ary wavelet tree", "4-bit digits in 128- or 256-byte blocks, SIMD rank; about 1.35 levels per byte instead of 2.6",
     "per-byte cost about 1.9x lower, RAM and cold, at equal or smaller size", "3-4", "done (report 01, v7): cold 10/20-byte counts 1.54/3.31 to 0.93/1.87 ms, RAM 20 bytes 12 to 8 &micro;s; tree 4% larger"),
    ("7. Segment pruning summaries", "per segment a bitmap of present 3-grams or a Bloom filter of 5-grams, tested before the "
     "segment is searched", "an identifier lives in few segments: fan-out about 30x lower; makes small segments cheap",
     "1-2", "with segments (P1)"),
    ("8. Dedupe with binary weight tiers", "content with reference count w is indexed in tier j for every set bit j of w; count = "
     "sum of 2^j count_j, exact without locates; plus storing only the new suffix of each turn when logs repeat the history",
     "size and build by the repetition factor of agent logs", "3-4", "needs the agent-log corpus (P0)"),
    ("9. Case-insensitive and character-class search", "backward search that branches over the class; most branches die in a "
     "few bytes", "feature (logs need it); feeds the regex planner", "1-2", "P1"),
    ("10. Thread-per-core server, batch endpoint", "searches of many queries interleaved per core (4.5x per thread measured); "
     "binary batch API so HTTP and JSON (5-20 &micro;s) do not dominate", "served throughput", "2-3", "P1"),
    ("11. Fix the throughput benchmark", "10,000 queries at 128 threads last about 45 ms, so start-up dominates; use 1M+ queries and "
     "a warm pool", "a correct number (linear scaling would be about 1.4M counts/s)", "&lt; 1", "next"),
    ("12. Page-sized BWT blocks for NVMe", "one 4 KB page holds about 12K symbols and their counts; superblock counts pinned",
     "cold 2-2.5x", "4-5", "only if the NVMe tier matters after 2 and 3"),
    ("r-index (run-length BWT)", "size proportional to runs, good for repetitive text", "predecessor searches cost 1-2 &micro;s per "
     "step, slower than now; dedupe gives the size win without that", "", "no"),
    ("Suffix array + LCP", "binary search on the suffix array", "5x the text, two misses per step", "", "no (except seconds-fresh "
     "small segments)"),
    ("Token-level FM-index", "words and punctuation as symbols: 5 steps for 20 bytes, about 3x smaller", "unaligned patterns need "
     "dictionary expansion; hashes and numbers blow up the vocabulary", "", "research bet; measure on agent logs"),
    ("Readahead, larger disk pages", "", "successive ranks are not adjacent: wasted device time", "", "no"),
    ("Rust port of the core", "", "latency is memory misses, not instructions", "", "no (Rust for the server only)"),
]

ROADMAP = [
    ("P0", "Agent-log benchmark", "A 20-50 GB corpus of agent sessions from the ilogs agent_logs data (several agents and sources), "
     "a query set from real use (error strings, paths, tool names, regexes, filters by agent, repo and time, group-bys), and baselines on "
     "one CPU node: ripgrep scan, zoekt, tantivy, infini-gram mini, fsx.", "size, fit time, latency warm and cold, freshness lag", "1-2"),
    ("P1", "Single-node engine (Rust, PyO3)", "Segments on disk or object storage, WAL with tail scan, FM-index with snippets, columns "
     "and filters, dedupe, zstd blocks, regex planner, turbopuffer-shaped API for write and query; the backward-search core ported to "
     "Rust and timed against the C++ core on the same index.", "same, plus filter selectivity sweep and Rust vs C++ core latency", "2-4"),
    ("P2", "Feature parity for text", "BM25, aggregations, delete and patch by filter, branch and copy, multi-query, cold tier on object "
     "storage, parallel NVMe reads, faster builds.", "same, plus cold from object storage", "2-4"),
    ("P2b", "Semantic search experiment", "2-5M deduplicated events; about 500 queries of each kind: exact strings, held-out events "
     "(more like this) and paraphrases written by an LLM, bucketed by word overlap; ground truth from exhaustive search and from full "
     "Qwen3-Embedding run offline; compare BM25, BM25 with RM3 expansion, brute-force 1-bit scan, IVF, HNSW, Layer A, Layer A + B. Drop "
     "the semantic layer if n-gram embeddings are within a few nDCG points of BM25 while the Qwen oracle is far above; drop Layer B if it "
     "adds under 3-5 recall@10 points over Layer A on low-overlap queries at equal cost; drop both if brute force or IVF match them at "
     "equal cold reads.", "recall@10/100 against vectors scored, nDCG@10, p50/p99 latency, cold rounds of reads, bytes per event, build "
     "core-hours", "4-8"),
    ("P3", "Vectors and scale-out", "1-bit vector index, fuzzy, sparse vectors, classifier labels, many query nodes.", "recall and "
     "latency of vector search; scaling", "4"),
]

ARCH = [  # (x, y, w, h, title, lines, tooltip)
    (10, 40, 150, 70, "Agents", ["JSONL events"], "Agent runs write events (messages, tool calls, tool results) to the write API."),
    (190, 40, 170, 70, "Write path", ["group commit to WAL", "dedupe, labels"], "Writes are batched every ~100 ms into the namespace WAL; "
     "large fields are hashed so repeated content is stored once; ilogs-classifier adds labels."),
    (390, 10, 200, 130, "Object storage", ["WAL", "manifests", "segments:", "  FM-index, n-gram blocks,", "  columns, text blocks"],
     "Source of truth. Immutable segments per namespace, time and label partition; a manifest lists them."),
    (620, 40, 160, 70, "Segment builder", ["minutes per segment", "on CPU"], "Builds segments from the WAL in bulk and merges small ones (LSM)."),
    (390, 190, 200, 110, "Query nodes", ["RAM: FM-index, columns", "NVMe: segment pages", "S3: n-gram blocks", "+ WAL tail scan"],
     "Stateless caches. Hot segments answer from RAM in microseconds; cold ones from NVMe or object storage."),
    (190, 210, 170, 70, "Query API", ["substring, regex, BM25,", "filters, aggregations"], "turbopuffer-shaped JSON plus count, substring, "
     "regex and snippet operators."),
    (10, 210, 150, 70, "Users, agents", ["search, count,", "read context"], "People and agents query the logs."),
]
ARROWS = [(160, 75, 190, 75), (360, 75, 390, 75), (590, 60, 620, 60), (620, 90, 590, 90), (490, 140, 490, 190), (360, 245, 390, 245),
          (160, 245, 190, 245)]


def arch_svg():
    o = ['<svg viewBox="0 0 790 310" width="100%" role="img" aria-label="Architecture" style="max-width:790px;font:11px system-ui,sans-serif">',
         '<defs><marker id=ah viewBox="0 0 10 10" refX=9 refY=5 markerWidth=6 markerHeight=6 orient=auto>'
         '<path d="M0,0L10,5L0,10z" fill="var(--text-3)"/></marker></defs>']
    for x1, y1, x2, y2 in ARROWS:
        o.append(f'<line x1={x1} y1={y1} x2={x2} y2={y2} stroke="var(--text-3)" stroke-width=1.5 marker-end="url(#ah)"/>')
    for x, y, w, h, t, lines, tip in ARCH:
        o.append(f'<g><title>{E(tip)}</title><rect x={x} y={y} width={w} height={h} rx=6 fill="var(--surface-1)" stroke="var(--border)"/>'
                 f'<text x={x + 8} y={y + 17} font-weight=600 fill="var(--text-1)">{E(t)}</text>' +
                 "".join(f'<text x={x + 8} y={y + 33 + 14 * i} fill="var(--text-2)" xml:space="preserve">{E(l)}</text>' for i, l in enumerate(lines)) + "</g>")
    o.append("</svg>")
    return "".join(o)


def table(tid, cap, head, rows):
    th = "".join(f"<th class=l>{h}</th>" for h in head)
    tr = "".join("<tr>" + "".join(f"<td class=l>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table id={tid} class=plan><caption>{cap}</caption><tr>{th}</tr>{tr}</table>"


def render():
    ev = evidence()
    now = datetime.now(ET).strftime("%Y-%m-%d %H:%M")
    f = lambda x, d=3: "&ndash;" if x is None else f"{x:.{d}f}"
    lab = (f"measured {ev['lab_cold']:.1f}x faster cold counts when {ev['lab_frac'] * 100:.0f}% of FineWeb-Edu was selected by quality "
           f"score ({ev['lab_shards'][0]} of {ev['lab_shards'][1]} shards)") if "lab_cold" in ev else "to be measured"
    best = (f"report 01: mean count {f(ev['best_ram'])} ms in RAM and {f(ev['best_cold'], 1)} ms cold, against {f(ev['igm_ram'])} and "
            f"{f(ev['igm_cold'], 0)} ms for infini-gram mini") if ev.get("best_ram") else "report 01"
    zst = (f"FineWeb-Edu: index {ev['z_raw_total']:.2f}x to {ev['z_total']:.2f}x the text with zstd blocks, no latency cost"
           if "z_total" in ev else "to be measured")
    levers = [(a, b, c.format(lab=lab, best=best, zstd=zst), d) for a, b, c, d in LEVERS]
    t1 = table("tab-1", '<b>Table 1.</b> turbopuffer features (from its docs, December 2026) and how this design provides them; '
               'component and phase (<a href="#sec-5">Sec. 5</a>).', ["turbopuffer feature", "this design", "component", "phase"], FEATURES)
    sem = table("tab-5", "<b>Table 5.</b> Semantic search from n-grams: each part, the first draft's view, the view after review by a "
                "Fable agent, and the decision.", ["part", "first draft", "after review", "decision"], SEM_ROWS)
    ideas = table("tab-7", "<b>Table 7.</b> Ideas from the brainstorm, ranked by expected gain per engineering day (numbered), then "
                  "those advised against. Gains are estimates from report 01's numbers.", ["idea", "mechanism", "metric and expected "
                  "gain", "days", "verdict"], IDEAS)
    summary = (f"A plan for a search engine for agent logs that offers what turbopuffer offers (namespaces, writes, attribute filters, "
               f"BM25, vectors, aggregations, object storage as the source of truth) plus exact substring and regex search, and answers "
               f"text queries in microseconds from RAM. It builds on report 01, where an FM-index on CPU counts any string in "
               f"{f(ev['best_ram'])} ms on average over 46 GB, against {f(ev['igm_ram'])} ms for infini-gram mini and 13 ms (p50, "
               f"warm, BM25 on 1M documents) published by turbopuffer. Agent logs allow trade-offs that make this faster: text only, "
               f"append-only in time order, heavy repetition, exact strings more than semantics, known structure "
               f"(<a href=\"#tab-2\">Table 2</a>). The largest planned gains come from doing less work (index each distinct block of "
               f"content once; skip segments by tenant, time and label), keeping hot segments in RAM as FM-indexes, and a cold tier on "
               f"object storage that needs two rounds of reads. For semantic "
               f"search, the query is embedded by n-gram lookups (no model) and expanded over a graph of n-grams to drive the inverted "
               f"index; a graph over events is tested but probably not needed (<a href=\"#sec-4-2\">Sec. 4.2</a>). First step: an agent-log benchmark with baselines (P0, 1-2 node-hours). "
               f"Generated {now} ET.")
    return f"""<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Plan: fast search for agent logs</title><link rel=stylesheet href="../../compress/reports/theme.css">
<style>table.plan td{{white-space:normal;vertical-align:top}} table.plan td:first-child{{font-weight:600;min-width:150px}} td.l,th.l{{text-align:left}}
.dd{{font-size:.68rem}} pre{{white-space:pre-wrap}}</style>
<script>function openTo(h){{const el=h&&document.getElementById(h.slice(1));if(!el)return;for(let d=el.closest("details");d;d=d.parentElement.closest("details"))d.open=true;el.scrollIntoView();}}
addEventListener("hashchange",()=>openTo(location.hash));addEventListener("DOMContentLoaded",()=>openTo(location.hash));</script></head><body>
<nav class=topnav><a href="../../compress/reports/index.html">&larr; All reports</a></nav>
<h1>00. Plan: fast search for agent logs</h1>
<p class=box><b>Summary.</b> {summary}</p>
<ul class=lead>
<li><b>Goal:</b> an engine with turbopuffer's features (<a href="https://turbopuffer.com/docs">docs</a>) whose code is open, tailored to agent logs, and much faster for the queries logs need.</li>
<li><b>Basis:</b> <a href="01_infinigram_mini_fsx.html">report 01</a> (FM-index on CPU, 46 GB of FineWeb-Edu) and the ilogs compression and classifier projects.</li>
<li><b>Layout:</b> features (<a href="#tab-1">Table 1</a>), trade-offs of agent logs (<a href="#tab-2">Table 2</a>), design (<a href="#fig-1">Fig. 1</a>, <a href="#tab-3">Table 3</a>), speed levers (<a href="#tab-4">Table 4</a>), semantic search from n-grams (<a href="#sec-4-2">Sec. 4.2</a>, <a href="#tab-5">Table 5</a>), brainstorm and revised order (<a href="#sec-4-3">Sec. 4.3</a>, <a href="#tab-7">Table 7</a>), roadmap (<a href="#tab-6">Table 6</a>).</li>
</ul>

<h2 id=sec-1>1. Background</h2>
<p>turbopuffer keeps each namespace on object storage (a WAL plus indexes) and caches it on the NVMe and RAM of query nodes. It publishes
warm p50 latencies of 13-14 ms (BM25 on 1M documents, vectors on 10M) and cold p50 of 316-874 ms, with writes committed in up to 200 ms.
Its time goes to object-storage round trips (60-100 ms per GET) when cold, and to network and request handling when warm (a ~10 ms floor
for consistent reads). Report 01 showed that an in-memory FM-index answers exact text counts in microseconds, so for text the warm floor
can be far lower. <a href="#tab-1">Table 1</a> lists turbopuffer's features and how this design provides each.</p>
{t1}

<h2 id=sec-2>2. The workload: agent logs</h2>
<p>An agent log is a session of JSON events: a header (agent, repo, source), then user and assistant messages and tool calls with
their inputs and outputs (a PairLogs sample session: 115 events, 215 KB, 70 of them tool calls). Three quarters of the ilogs compression
evaluation set is such logs. <a href="#tab-2">Table 2</a> lists what this workload lets the design give up.</p>
{table("tab-2", "<b>Table 2.</b> Properties of agent logs and the trade-offs they allow.", ["property", "trade-off it allows"], TRADEOFFS)}

<h2 id=sec-3>3. Design</h2>
<figure id=fig-1>{arch_svg()}<figcaption><b>Fig. 1.</b> Architecture: writes go through a WAL on object storage; a builder turns the WAL
into immutable segments; stateless query nodes cache segments in RAM and on NVMe and scan the unindexed tail. <span class=sub>Hover a box
for details.</span></figcaption></figure>
{table("tab-3", "<b>Table 3.</b> Design decisions: the choice, the main alternative, and why.", ["decision", "choice", "alternative", "why"], DECISIONS)}

<h2 id=sec-4>4. How to make it much faster</h2>
<h3 id=sec-4-1>4.1 Speed levers</h3>
<p>Latency comes from three places: how much data a query touches, how many dependent memory or disk reads it makes, and how far the
data is (RAM ~100 ns, NVMe ~100 &micro;s, object storage ~60-100 ms per read). <a href="#tab-4">Table 4</a> lists the levers in that
order; "done" marks those measured in report 01.</p>
{table("tab-4", "<b>Table 4.</b> Speed levers: mechanism, expected or measured gain, phase.", ["lever", "mechanism", "gain (evidence)", "phase"], levers)}

<h3 id=sec-4-2>4.2 Semantic search seeded by n-grams (discussed with Fable)</h3>
<p>Idea: spend more at indexing time (embeddings and a similarity graph) so that a semantic query needs no vector index scan and no
model: start from the query's n-grams, found exactly by the FM-index or the token index, and walk a precomputed graph to similar
events. The first draft of this section was checked by a separate Fable agent, which was given the problem and the idea but not the
draft. Its main change is to put the graph over the vocabulary rather than over documents.
<a href="#tab-5">Table 5</a> lists each part, the two views and the decision.</p>
{sem}
<p>Agreed: seeding from exact n-gram hits suits this system (no GPU at query time, lexical indexes already built), and "more like this
event" is best answered from stored neighbor lists. Main risks: queries that share no words with their targets (seeds land in the wrong
place, and 1-2 hops rarely recover), and whether embeddings trained for a classifier retrieve well at all. That last risk is independent
of any index, so the experiment (P2b in <a href="#tab-6">Table 6</a>) measures it first. Expected outcome: Layer A is kept, Layer B
probably not. Citations were given from memory and are linked to a search.</p>

<h3 id=sec-4-3>4.3 Brainstorm and revised order</h3>
<p>A Fable 5.2 agent read the engine code, this plan and the measurements of report 01, and listed 39 ideas with estimates; 
<a href="#tab-7">Table 7</a> keeps the ranked ones and those it advises against. Two facts it checked change the picture: every
random access costs about two dependent misses (the 36 GB tree spans 9M pages of 4 KB, far more than the TLB covers, and huge pages
are off on these nodes), and the index is not bound to one of the two sockets. Estimates are back-of-envelope until measured.</p>
{ideas}
<p>Measured so far (report 01, rows v6-v10): with one socket, the 24-byte table, sampled-row snippets, page-cache hints, the 16-ary
tree, the skip table and probing the rarest aligned block, counts average 6 &micro;s in RAM and 0.65 ms cold at v10 (from 29
&micro;s and 7.4 ms at v5), at 2.68x the text and a 16.4 min fit. The chunked search was dropped (slower
than the serial search). Revised order of work: finish the chunked search, sampled-row snippets and document table now being measured; then NUMA binding
and the throughput benchmark (hours), page-cache hints for cold queries (half a day), a prototype of the sampled k-gram table on
4 GB (go if the median query checks 4 or fewer positions and under 5% fall back), then the skip table and the 16-ary tree. The
agent-log corpus (P0) is still needed before dedupe and field-specific indexes can be judged.</p>

<h2 id=sec-5>5. Roadmap</h2>
{table("tab-6", "<b>Table 6.</b> Phases: deliverable, what is measured, and the compute it needs (node-hours, CPU only).", ["phase", "deliverable", "contents", "measured", "node-hours"], ROADMAP)}
<p>Open questions to settle in P0: how much agent logs repeat (sets the gain of dedupe), which queries users run most (substring,
regex, BM25 or semantic), and the size range of a namespace (sets when a segment fits in RAM).</p>

<details id=sec-cost><summary>Computational cost</summary>
<p>This plan used no Slurm jobs: it reuses the measurements of report 01 and reads turbopuffer's public docs. The zstd ratios of agent
logs come from the 20-session PairLogs and SWE-chat samples of the compression project, compressed on the login node.</p>
</details>
<details id=sec-repro><summary>Reproducibility</summary>
<pre>{E('''In ~/misc/ilogs/research/search, write a plan (reports/00_plan.html via report_00.py) for a search engine for agent logs with
turbopuffer's features (read https://turbopuffer.com/docs: write, query, filtering, schema, tradeoffs pages) but open code and much lower
latency. Ground it in report 01 (results/query/*_fwe_*.json: infini-gram mini and fsx count latency on 46 GB of FineWeb-Edu;
results/label/fwe_lab1g_cold.json: label-partitioned search; results/ztext/fwe_lab1g6.json: zstd text blocks) and in agent-log samples
(research/compress/data/pairlogs/sample, swe_chat/sample: zstd -3/-19 on the whole stream and on 16 KB blocks). Cover: feature map,
trade-offs agent logs allow, design decisions with alternatives, speed levers with evidence, and a phased roadmap with compute.''')}</pre>
</details>
</body></html>"""


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w").write(green(number_links(render())))
    print("wrote", OUT)
    subprocess.run([sys.executable, os.path.join(HERE, "..", "compress", "reports", "make_index.py")], check=True)


if __name__ == "__main__":
    main()
