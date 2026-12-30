"""extract.py SEGMENT OUT [MAX_BYTES]: the events of a segment as jsonl, as scripts/agent_corpus.py; at most 50 GB of text and 250 M events."""
import json, os, sys; from multiprocessing import Pool
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, "/data/chandan.singh/misc/ilogs/research/search/src/scripts"); from agent_corpus import one
k, out = int(sys.argv[1]), sys.argv[2]; top = float(sys.argv[3]) if len(sys.argv) > 3 else 50e9; os.makedirs(out, exist_ok=True); st = dict(bytes=0, docs=0, sessions=0, dropped_secret=0, sources={})
jobs = [(p.split("/")[-2], p, f"{out}/{i:03d}_{p.split('/')[-2]}.jsonl", 1e18 if top > 1e9 else top / 4) for i, p in enumerate(json.load(open(H + "/segs.json"))[k - 1][: None if top > 1e9 else 4])]
done = []
with Pool(48) as pool:
    for j, (src, n, d, s, x) in zip(jobs, pool.imap(one, jobs, chunksize=1)): done.append((j[2], src, n, d, s, x))
for f, src, n, d, s, x in done:
    if st["bytes"] >= top or st["docs"] + d > 250e6 or n == 0: os.remove(f); continue
    st["bytes"] += n; st["docs"] += d; st["sessions"] += s; st["dropped_secret"] += x; st["sources"][src] = st["sources"].get(src, 0) + n
json.dump(st, open(out + ".json", "w")); print(k, {a: b for a, b in st.items() if a != "sources"}, len(st["sources"]), "sources", flush=True)
