"""Which files of the local agent-log corpus go into segments 1 to 20 (segment 0: the 50 GB of the report). Only sources that are
logs of agents; no source gives more than CAP; none of the files that segment 0 was drawn from; files shuffled over the segments."""
import glob, os, json, random, sys, pyarrow.parquet as pq
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, "/data/chandan.singh/misc/ilogs/research/search/src/scripts"); from agent_corpus import SRC, CAPS
NOT = """anomod azure_sentinel_samples beats_fixtures clp_ code_ cowrie ctu_ edr_ elastic_ fineweb multiling freellms_honeypot attackmate logchunks logdx nezha otel otrf proxy_http
rcaeval secrepo security_small snmp splunk struct_ trainticket webserver witfoo zeek entity_native mimir ocel agent_small distdebug freeinference toucan harness_gen""".split()
N, SEG, CAP = 20, 57e9, 48e9
used = set()
for s, gb in CAPS.items():
    fs = sorted(glob.glob(f"{SRC}/{s}/part-*.parquet")); k = min(len(fs), max(1, round(gb * 1e9 / 0.4e9))); used |= {fs[i * len(fs) // k] for i in range(k)}
def size(p):
    m = pq.ParquetFile(p).metadata; i = [k for k in range(m.num_columns) if m.row_group(0).column(k).path_in_schema == "text"][0]
    return sum(m.row_group(r).column(i).total_uncompressed_size for r in range(m.num_row_groups))
rng = random.Random(20261224); files, per = [], {}
for s in sorted(os.listdir(SRC)):
    if any(s.startswith(x) for x in NOT): continue
    fs = [p for p in sorted(glob.glob(f"{SRC}/{s}/part-*.parquet")) if p not in used]; rng.shuffle(fs)
    with ThreadPoolExecutor(32) as ex: z = list(ex.map(size, fs))
    for p, b in zip(fs, z):
        if per.get(s, 0) < CAP: files.append((p, b)); per[s] = per.get(s, 0) + b
rng.shuffle(files); segs = [[] for _ in range(N)]; w = [0] * N
for p, b in files:
    i = w.index(min(w))
    if w[i] < SEG: segs[i].append(p); w[i] += b
json.dump(segs, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "segs.json"), "w"))
print(len(per), "sources", round(sum(per.values()) / 1e9), "GB eligible;", "segments", min(w) / 1e9, max(w) / 1e9, "files", sum(map(len, segs)), "sources per segment", [len({p.split('/')[-2] for p in s}) for s in segs][:5])
