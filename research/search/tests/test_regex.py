"""Every regular expression that agents typed (queries_grep.json, not in the repository) against Python's re on all events of a small index: test_regex.py INDEX QUERIES [n]"""
import json, os, random, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
from search import Search, literals, readable
S = Search(sys.argv[1]); ix = S.ix; docs = [d for s in range(ix.num_shards) for d in ix.text_slice(s, 0, ix.shard_n(s) - 1).split(b"\xff")[1:]]; Q = [x for x in json.load(open(sys.argv[2])) if x["cls"] == "regex"]; random.Random(1).shuffle(Q); ok = bad = skip = 0
for x in Q[:int(sys.argv[3]) if len(sys.argv) > 3 else 300]:
    p = readable(x["q"])
    try: R = re.compile(p.encode(), re.M | (re.I if x["ic"] else 0)); a = S.raw(regex=x["q"], ignore_case=x["ic"], limit=5, count=True)
    except (re.error, RuntimeError) as e: skip += 1; print("skipped", str(e)[:90]); continue
    m = [i for i, d in enumerate(docs) if R.search(d)]
    if a["events"] == len(m) and list(a["top"]) == m[::-1][:5]: ok += 1
    else: bad += 1; print("DIFFERENT", a["events"], len(m), repr(p[:80]), literals(p, ix, x["ic"])[1:])
print("ok" if not bad else "FAILED", ok, "different", bad, "skipped", skip); sys.exit(bad > 0)
